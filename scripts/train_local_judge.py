"""LoRA-fine-tune a native SDPA/GQA LLM judge (e.g. Qwen/Qwen3-4B) on data/qwen_sft/train.jsonl.

Follows the exact SFT recipe of `scripts/train_qwen_judge.py` (chat template with
enable_thinking=False, answer-token-only cross-entropy projecting only answer positions through
lm_head so 8k-token sequences fit comfortably in 32 GB VRAM, LoRA r=16 alpha=32), while using
standard AutoModelForCausalLM + SDPA for full Tensor Core speed on Windows RTX 5090.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def encode(tok, row, max_len: int):
    msgs = row["messages"]
    if len(msgs) >= 2 and len(msgs[1]["content"]) > max_len * 8:
        msgs = [msgs[0], {**msgs[1], "content": msgs[1]["content"][-(max_len * 8) :]}]
    try:
        prompt = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    t = tok(row["target"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    if len(p) + len(t) > max_len:
        p = p[-(max_len - len(t)) :]
    return {"ids": p + t, "n_prompt": len(p), "label": row["label"], "track": row["track"]}


def batches(items, max_tokens: int, rng: random.Random):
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


def collate(items, idx, pad_id: int, dev: str):
    L = max(len(items[i]["ids"]) for i in idx)
    ids = torch.full((len(idx), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(idx), L), dtype=torch.long)
    lab = torch.full((len(idx), L), -100, dtype=torch.long)
    for k, i in enumerate(idx):
        s = items[i]["ids"]
        ids[k, : len(s)] = torch.tensor(s)
        att[k, : len(s)] = 1
        lab[k, items[i]["n_prompt"] : len(s)] = torch.tensor(s[items[i]["n_prompt"] :])
    return ids.to(dev), att.to(dev), lab.to(dev)


def answer_loss(model, ids, att, lab):
    """Cross-entropy on answer tokens only, projecting solely answer positions through lm_head."""
    inner = model.base_model.model
    h = inner.model(input_ids=ids, attention_mask=att).last_hidden_state
    tgt = lab[:, 1:]
    m = tgt != -100
    logits = inner.lm_head(h[:, :-1][m]).float()
    return torch.nn.functional.cross_entropy(logits, tgt[m])


def stratified_subsample(rows: list[dict], frac: float, seed: int) -> list[dict]:
    if frac >= 1.0:
        return rows
    rng = random.Random(seed)
    by = defaultdict(list)
    for r in rows:
        by[(r["track"], r["label"])].append(r)
    out = []
    for k in sorted(by):
        grp = list(by[k])
        rng.shuffle(grp)
        take = max(1, int(round(len(grp) * frac)))
        out.extend(grp[:take])
    rng.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-4B")
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--micro-tokens", type=int, default=8192)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--subsample", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    tag = a.base.split("/")[-1].lower()
    lora_dir = Path(a.out) if a.out else (ROOT / f"models/{tag}-judge-lora")

    tok = AutoTokenizer.from_pretrained(a.base)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    t0 = time.time()
    raw_rows = [json.loads(l) for l in open(ROOT / "data/qwen_sft/train.jsonl", encoding="utf-8")]
    rows = stratified_subsample(raw_rows, a.subsample, a.seed)
    items = [encode(tok, r, a.max_len) for r in rows]
    ntok = sum(len(x["ids"]) for x in items)
    print(
        f"encoded {len(items)} rows ({a.subsample:.0%} stratified), {ntok / 1e6:.2f}M tokens, "
        f"mean {ntok / len(items):.0f} in {time.time() - t0:.1f}s",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        a.base, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    model = get_peft_model(
        model,
        LoraConfig(
            r=a.rank,
            lora_alpha=2 * a.rank,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    plan = batches(items, a.micro_tokens, rng)
    steps = math.ceil(len(plan) / a.accum)
    warm = max(1, int(0.04 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / max(1, steps)))),
    )

    model.train()
    t0, run, seen = time.time(), None, 0
    for s in range(steps):
        chunk = plan[s * a.accum : (s + 1) * a.accum]
        last_v = 0.0
        for mb in chunk:
            ids, att, lab = collate(items, mb, pad, "cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = answer_loss(model, ids, att, lab) / len(chunk)
            loss.backward()
            last_v += loss.item()
            seen += int(att.sum())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        run = last_v if run is None else 0.95 * run + 0.05 * last_v
        if s % 20 == 0 or s == steps - 1:
            el = max(1e-3, time.time() - t0)
            eta = el / (s + 1) * (steps - s - 1) / 60
            print(
                f"step {s}/{steps} loss {run:.4f} {el:.0f}s {seen / el:.0f} tok/s eta {eta:.1f} min",
                flush=True,
            )

    lora_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(lora_dir)
    tok.save_pretrained(lora_dir)
    info = {
        "base": a.base,
        "rows": len(items),
        "tokens": ntok,
        "steps": steps,
        "seconds": round(time.time() - t0, 1),
        "lr": a.lr,
        "rank": a.rank,
        "max_len": a.max_len,
        "subsample": a.subsample,
    }
    (lora_dir / "train_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print("saved adapter:", lora_dir)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
