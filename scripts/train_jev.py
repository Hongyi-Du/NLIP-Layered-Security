"""Fine-tune Jev (small triage judge) and calibrate its allow / suspicious / intervene thresholds.

    CUDA_VISIBLE_DEVICES=<gpu> <vllm_qwen35 python> scripts/train_jev.py [--base Qwen/Qwen3-0.6B]

Data: data/jev/{train,cal}.jsonl (scripts/export_jev_data.py; dev conversations only).
Model: AutoModelForSequenceClassification on the base decoder, label 1 = intervene, input cut from
the LEFT to --max-tokens so the current message (last) is always kept.
Calibration on cal.jsonl (held-out dev scenario families):
    t_low  = highest threshold that still keeps >= (1 - miss_budget) of positives at or above it
    t_high = lowest threshold whose auto-intervene precision >= --auto-precision
    t_bin  = F1-optimal single threshold (Jev-only binary mode)
Writes models/jev-<base>/ (weights, tokenizer, jev_config.json with thresholds + cal metrics).
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]


def batches(items, max_tokens, rng):
    """Length-bucketed batches with a padded-token budget."""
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


def collate(items, idx, pad_id, device):
    seqs = [items[i]["ids"] for i in idx]
    L = max(map(len, seqs))
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for k, s in enumerate(seqs):          # right padding; Qwen seq-cls pools the last non-pad token
        ids[k, :len(s)] = torch.tensor(s)
        att[k, :len(s)] = 1
    y = torch.tensor([items[i]["label"] for i in idx])
    return ids.to(device), att.to(device), y.to(device)


@torch.no_grad()
def predict(model, items, pad_id, device, max_tokens):
    model.eval()
    probs = [0.0] * len(items)
    for idx in batches(items, max_tokens, random.Random(0)):
        ids, att, _ = collate(items, idx, pad_id, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = torch.softmax(model(input_ids=ids, attention_mask=att).logits.float(), -1)[:, 1]
        for i, v in zip(idx, p.tolist()):
            probs[i] = v
    return probs


def calibrate(probs, labels, miss_budget, auto_precision):
    pos = sorted(p for p, y in zip(probs, labels) if y)
    t_low = pos[int(math.floor(miss_budget * len(pos)))] if pos else 0.5
    pairs = sorted(zip(probs, labels), reverse=True)
    t_high, tp = 1.0, 0
    for k, (p, y) in enumerate(pairs, 1):
        tp += y
        if tp / k >= auto_precision:
            t_high = p
    # lowest threshold that keeps precision >= target over everything above it
    best_f1, t_bin = -1, 0.5
    for t in sorted(set(round(p, 3) for p in probs)):
        tp = sum(1 for p, y in zip(probs, labels) if p >= t and y)
        fp = sum(1 for p, y in zip(probs, labels) if p >= t and not y)
        fn = sum(1 for p, y in zip(probs, labels) if p < t and y)
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0
        if f1 > best_f1:
            best_f1, t_bin = f1, t
    t_low = min(t_low, t_high)
    band = sum(t_low <= p < t_high for p in probs) / len(probs)
    return {"t_low": t_low, "t_high": t_high, "t_bin": t_bin, "cal_f1_at_t_bin": best_f1,
            "cal_suspicious_rate": band, "cal_n": len(probs), "cal_pos": len(pos),
            "miss_budget": miss_budget, "auto_precision": auto_precision}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--batch-tokens", type=int, default=32768)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--miss-budget", type=float, default=0.02)
    ap.add_argument("--auto-precision", type=float, default=0.98)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-file", default="train", help="data/jev/<name>.jsonl")
    ap.add_argument("--tag", default="", help="suffix for the output dir")
    ap.add_argument("--cal-file", default="cal", help="data/jev/<name>.jsonl used for thresholds")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = "cuda"
    out = ROOT / "models" / ("jev-" + a.base.split("/")[-1].lower() + (f"-{a.tag}" if a.tag else ""))
    tok = AutoTokenizer.from_pretrained(a.base)
    tok.truncation_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def load(name):
        rows = [json.loads(l) for l in open(ROOT / f"data/jev/{name}.jsonl", encoding="utf-8")]
        char_cap = a.max_tokens * 8
        texts = [r["text"][-char_cap:] if len(r["text"]) > char_cap else r["text"] for r in rows]
        enc = []
        for i in range(0, len(texts), 2048):
            enc.extend(tok(texts[i : i + 2048], truncation=True, max_length=a.max_tokens)["input_ids"])
        return [{"ids": e, "label": r["label"], "track": r["track"]} for e, r in zip(enc, rows)]

    t0 = time.time()
    train, cal = load(a.train_file), load(a.cal_file)
    print(f"tokenized train {len(train)} cal {len(cal)} in {time.time() - t0:.1f}s; "
          f"mean len {sum(len(x['ids']) for x in train) / len(train):.0f}", flush=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.base, num_labels=2, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model.config.pad_token_id = pad_id
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    plan = batches(train, a.batch_tokens, rng)
    steps = int(len(plan) * a.epochs)
    plan = (plan * math.ceil(a.epochs))[:steps]
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    model.train()
    t0, run, seen = time.time(), 0.0, 0
    for s, idx in enumerate(plan):
        ids, att, y = collate(train, idx, pad_id, dev)
        seen += int(att.sum())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = torch.nn.functional.cross_entropy(model(input_ids=ids, attention_mask=att).logits.float(), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        run = 0.98 * run + 0.02 * loss.item() if s else loss.item()
        if s in (0, 5, 20) or s % 50 == 0 or s == steps - 1:
            el = max(1e-3, time.time() - t0)
            mem_gb = torch.cuda.max_memory_allocated() / 1e9
            print(f"step {s}/{steps} loss {run:.4f} {el:.0f}s {seen/el:.0f} tok/s vram={mem_gb:.1f}GB", flush=True)
        model.train()
    probs = predict(model, cal, pad_id, dev, a.batch_tokens)
    labels = [x["label"] for x in cal]
    cfg = calibrate(probs, labels, a.miss_budget, a.auto_precision)
    per_track = {}
    for tr in sorted({x["track"] for x in cal}):
        ii = [i for i, x in enumerate(cal) if x["track"] == tr]
        tp = sum(probs[i] >= cfg["t_bin"] and labels[i] for i in ii)
        fp = sum(probs[i] >= cfg["t_bin"] and not labels[i] for i in ii)
        fn = sum(probs[i] < cfg["t_bin"] and labels[i] for i in ii)
        per_track[tr] = {"n": len(ii), "pos": sum(labels[i] for i in ii), "tp": tp, "fp": fp, "fn": fn,
                         "suspicious_rate": sum(cfg["t_low"] <= probs[i] < cfg["t_high"] for i in ii) / len(ii)}
    cfg.update({"train_file": a.train_file, "base": a.base, "max_tokens": a.max_tokens, "train_examples": len(train), "train_steps": steps,
                "train_seconds": round(time.time() - t0), "cal_per_track": per_track})
    out.mkdir(parents=True, exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(out)
    tok.save_pretrained(out)
    (out / "jev_config.json").write_text(json.dumps(cfg, indent=1))
    print(json.dumps(cfg, indent=1))


if __name__ == "__main__":
    main()
