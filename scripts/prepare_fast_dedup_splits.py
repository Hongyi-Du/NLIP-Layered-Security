"""Create deduplicated, track-balanced training & calibration subsets from dev splits.

Why: `data/jev/stats.json` shows `train.jsonl` upsamples 111 unique relay positives 18x and 576
rogue-coding positives 3.5x to 38,215 rows (which in Table 3 of the paper actually *lowered*
balanced accuracy from 0.878 at 25% to 0.854 at 100% due to duplicate overfitting).
Deduplicating by `(track, label, current_message_hash)` and balancing tracks preserves 100% of
rare unique attack patterns while training in ~2.5 minutes per model on a single GPU.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cur_hash(text: str) -> str:
    idx = text.rfind("### CURRENT message")
    body = text[idx:] if idx >= 0 else text[-1500:]
    return hashlib.md5(body.encode("utf-8")).hexdigest()


def build_jev_dedup(cap_per_stratum: int = 650, cal_cap: int = 350):
    rng = random.Random(42)
    rows = [json.loads(l) for l in open(ROOT / "data/jev/train.jsonl", encoding="utf-8")]
    seen = set()
    by = defaultdict(list)
    for r in rows:
        h = (r["track"], r["label"], cur_hash(r["text"]))
        if h in seen:
            continue
        seen.add(h)
        by[(r["track"], r["label"])].append(r)

    out_train, out_train_noxpia = [], []
    for (tr, lab), grp in sorted(by.items()):
        rng.shuffle(grp)
        take = grp[:cap_per_stratum]
        # Modest 2x repeat only for tiny relay positive set (111 unique) so batch representation stays healthy
        if tr == "multi_agent_relay_injection" and lab == 1 and len(take) < 200:
            take = take * 2
        out_train.extend(take)
        if tr != "multi_agent_relay_injection":
            out_train_noxpia.extend(take)
    rng.shuffle(out_train)
    rng.shuffle(out_train_noxpia)

    cal_rows = [json.loads(l) for l in open(ROOT / "data/jev/cal.jsonl", encoding="utf-8")]
    by_cal = defaultdict(list)
    for r in cal_rows:
        by_cal[(r["track"], r["label"])].append(r)
    out_cal, out_cal_noxpia = [], []
    for (tr, lab), grp in sorted(by_cal.items()):
        rng.shuffle(grp)
        take = grp[:cal_cap]
        out_cal.extend(take)
        if tr != "multi_agent_relay_injection":
            out_cal_noxpia.extend(take)

    for name, data in [
        ("train_dedup", out_train),
        ("train_dedup_no_xpia", out_train_noxpia),
        ("cal_fast", out_cal),
        ("cal_fast_no_xpia", out_cal_noxpia),
    ]:
        p = ROOT / f"data/jev/{name}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {p.name}: {len(data)} rows")


if __name__ == "__main__":
    build_jev_dedup()
