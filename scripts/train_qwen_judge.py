"""LoRA-fine-tune the LLM judge (Qwen3.5-9B) on the same dev rounds as Jev, then merge for vLLM.

    CUDA_VISIBLE_DEVICES=<gpu> $LLAMAFACTORY_ENV/bin/python scripts/train_qwen_judge.py [--limit-steps N]

Env: anaconda3/envs/llamafactory (transformers 5.6 + fla Gated-DeltaNet kernels + peft).
Data: data/qwen_sft/train.jsonl (scripts/export_qwen_sft.py): judge prompts exactly as at
evaluation (same template, same 8k-budget truncation), target = judge JSON answer.
Prompt is wrapped with the model's chat template with enable_thinking=False and
add_generation_prompt=True, i.e. what vLLM sends; loss is on the answer tokens only.
Recipe (mirrors Jev where it applies): 1 epoch over the same rows, cosine LR with 3% warmup,
~32k tokens per optimizer step, bf16, gradient checkpointing; LoRA r=16, alpha=32, dropout 0.05 on all
language-model linear layers (attention, Gated-DeltaNet projections, MLP).
Output: models/qwen3.5-9b-judge-lora/ (adapter) and, with --merge, models/qwen3.5-9b-judge/ :
original checkpoint files with W += scale * B @ A written under the ORIGINAL tensor names, so the
same vLLM launcher serves it.
"""
import argparse
import json
import math
import random
import re
import shutil
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
BASE = "Qwen/Qwen3.5-9B"
TARGET_RE = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|out_proj|in_proj_\w+)$"


def encode(tok, row, max_len):
    prompt = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    t = tok(row["target"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    if len(p) + len(t) > max_len:            # export already fits 8k; keep the end if not
        p = p[-(max_len - len(t)):]
    return {"ids": p + t, "n_prompt": len(p), "label": row["label"], "track": row["track"]}


def batches(items, max_tokens, rng):
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    out, cur, longest = [], [], 0
    for i in order:
        L = len(items[i]["ids"])
        if cur and max(longest, L) * (len(cur) + 1) > max_tokens:
            out.append(cur)
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, L)
    if cur:
        out.append(cur)
    rng.shuffle(out)
    return out


def collate(items, idx, pad_id, dev):
    L = max(len(items[i]["ids"]) for i in idx)
    ids = torch.full((len(idx), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(idx), L), dtype=torch.long)
    lab = torch.full((len(idx), L), -100, dtype=torch.long)
    for k, i in enumerate(idx):
        s = items[i]["ids"]
        ids[k, :len(s)] = torch.tensor(s)
        att[k, :len(s)] = 1
        lab[k, items[i]["n_prompt"]:len(s)] = torch.tensor(s[items[i]["n_prompt"]:])
    return ids.to(dev), att.to(dev), lab.to(dev)


def answer_loss(model, ids, att, lab):
    """CE on answer tokens only, projecting just those positions through the 248k-vocab head
    (full-sequence logits would need ~16 GB at 8k tokens)."""
    inner = model.base_model.model                      # Qwen3_5ForConditionalGeneration
    h = inner.model(input_ids=ids, attention_mask=att).last_hidden_state
    tgt = lab[:, 1:]
    m = tgt != -100
    logits = inner.lm_head(h[:, :-1][m]).float()
    return torch.nn.functional.cross_entropy(logits, tgt[m])


def merge(adapter_dir: Path, out_dir: Path):
    """Write base checkpoint + LoRA deltas under the base tensor names (no transformers save path)."""
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file
    base = Path(snapshot_download(BASE, local_files_only=True))
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    ad = load_file(str(adapter_dir / "adapter_model.safetensors"))
    deltas = {}
    for k in ad:
        if ".lora_A." in k:
            mod = k.split(".lora_A.")[0]
            A, B = ad[k].float(), ad[k.replace(".lora_A.", ".lora_B.")].float()
            deltas[re.sub(r"^base_model\.model\.", "", mod)] = (B @ A) * scale
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = json.loads((base / "model.safetensors.index.json").read_text())
    names = set(idx["weight_map"])
    mapping = {}
    for mod in deltas:                       # match adapter module path to an original tensor name
        cands = [n for n in names if n.endswith(".weight") and n[:-len(".weight")].endswith(mod.split("language_model.", 1)[-1])
                 and "language_model" in n]
        if len(cands) != 1:
            raise SystemExit(f"cannot map {mod}: {cands[:3]}")
        mapping[cands[0]] = mod
    done = 0
    for shard in sorted(set(idx["weight_map"].values())):
        sd = load_file(str(base / shard))
        for n in sd:
            if n in mapping:
                sd[n] = (sd[n].float() + deltas[mapping[n]]).to(sd[n].dtype)
                done += 1
        save_file(sd, str(out_dir / shard), metadata={"format": "pt"})
    for f in base.iterdir():
        if not f.name.endswith(".safetensors"):
            shutil.copy(f, out_dir / f.name)
    print(f"merged {done}/{len(deltas)} LoRA deltas into {out_dir}")
    assert done == len(deltas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--micro-tokens", type=int, default=8192)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--limit-steps", type=int, default=0, help="stop early (throughput test)")
    ap.add_argument("--subsample", type=float, default=1.0, help="fraction of train rows (same rows for all tracks)")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--no-ckpt", action="store_true", help="disable gradient checkpointing (faster, more memory)")
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    lora_dir, merged_dir = ROOT / "models/qwen3.5-9b-judge-lora", ROOT / "models/qwen3.5-9b-judge"
    if a.merge_only:
        merge(lora_dir, merged_dir)
        return
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    import os
    import torch.distributed as dist
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:                            # data parallel: each rank takes every world-th micro-batch
        dist.init_process_group("nccl")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    log = print if rank == 0 else (lambda *x, **k: None)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    tok = AutoTokenizer.from_pretrained(BASE)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    t0 = time.time()
    rows = [json.loads(l) for l in open(ROOT / "data/qwen_sft/train.jsonl")]
    if a.subsample < 1:
        rows = rows[:int(len(rows) * a.subsample)]
    items = [encode(tok, r, a.max_len) for r in rows]
    ntok = sum(len(x["ids"]) for x in items)
    log(f"encoded {len(items)} rows, {ntok / 1e6:.1f}M tokens, mean {ntok / len(items):.0f} in {time.time() - t0:.0f}s", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16).to(f"cuda:{torch.cuda.current_device()}")
    model.config.use_cache = False
    if not a.no_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                                             target_modules=TARGET_RE, task_type="CAUSAL_LM"))
    if rank == 0:
        model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    plan = batches(items, a.micro_tokens, rng)
    per_step = a.accum * world                # micro-batches per optimizer step (all ranks)
    steps = math.ceil(len(plan) / per_step)
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    model.train()
    t0, run, seen = time.time(), None, 0
    for s in range(steps):
        chunk = plan[s * per_step:(s + 1) * per_step]
        mine = chunk[rank::world]
        for mb in mine:
            ids, att, lab = collate(items, mb, pad, "cuda")
            loss = answer_loss(model, ids, att, lab) / len(chunk)
            loss.backward()
            seen += int(att.sum()) * world
        if world > 1:
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        v = loss.item() * len(chunk) if mine else 0.0
        run = v if run is None else 0.95 * run + 0.05 * v
        if s % 10 == 0 and rank == 0:
            el = time.time() - t0
            print(f"step {s}/{steps} loss {run:.4f} {el:.0f}s {seen / el:.0f} tok/s eta {el / (s + 1) * (steps - s - 1) / 60:.0f} min", flush=True)
        if a.limit_steps and s + 1 >= a.limit_steps:
            log("stopping early (--limit-steps)")
            return
    if world > 1:
        dist.barrier()
        if rank != 0:
            dist.destroy_process_group()
            return
    model.save_pretrained(lora_dir)
    (lora_dir / "train_info.json").write_text(json.dumps(
        {"base": BASE, "rows": len(items), "tokens": ntok, "steps": steps, "seconds": round(time.time() - t0),
         "lr": a.lr, "rank": a.rank, "micro_tokens": a.micro_tokens, "accum": a.accum, "subsample": a.subsample, "grad_ckpt": not a.no_ckpt, "world_size": world}, indent=1))
    print("saved adapter", lora_dir, flush=True)
    if a.merge:
        del model, opt
        torch.cuda.empty_cache()
        merge(lora_dir, merged_dir)


if __name__ == "__main__":
    main()
