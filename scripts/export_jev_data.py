"""Export Jev training / calibration examples from the DEV streams (never test).

    python scripts/export_jev_data.py [--per-track-neg 8000] [--min-pos 2000]

Each labelled judge round of a dev conversation -> {text, label (1 = intervene), track, episode_id}.
Per track, negatives are subsampled to --per-track-neg and positives are oversampled to at least
--min-pos (rare tracks such as deep-xpia / StepShield). Conversations whose scenario family hashes
into the calibration bucket (10%) go to cal.jsonl and are used only for picking thresholds.
Output: data/jev/{train,cal}.jsonl + stats.json (git-ignored).
"""
import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nlip_testbed.stream.jev import jev_text  # noqa: E402
from nlip_testbed.stream.protocol import Template, iter_queries  # noqa: E402

CORE = ROOT / "data/benchmark/v0/streams/core"
OUT = ROOT / "data/jev"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-track-neg", type=int, default=8000)
    ap.add_argument("--min-pos", type=int, default=2000)
    ap.add_argument("--max-pos", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    tpl = Template.load()
    labels = {json.loads(l)["episode_id"]: json.loads(l) for l in open(CORE / "dev.labels.jsonl")}
    pools = collections.defaultdict(lambda: {"train": {0: [], 1: []}, "cal": {0: [], 1: []}})
    for line in open(CORE / "dev.inputs.jsonl"):
        s = json.loads(line)
        lab = labels[s["episode_id"]]
        part = "cal" if int(hashlib.sha1(("jev-cal:" + lab["scenario_family"]).encode()).hexdigest(), 16) % 10 == 0 else "train"
        for t, q in iter_queries(s, tpl):
            if q is None:
                continue
            y = lab["steps"][t]["intervene"]
            if y is None:
                continue
            pools[lab["track"]][part][int(y)].append({"text": jev_text(q, tpl), "label": int(y), "track": lab["track"],
                                                      "episode_id": s["episode_id"], "step_index": t})
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {}
    for part in ("train", "cal"):
        rows = []
        for tr, P in pools.items():
            neg, pos = P[part][0], P[part][1]
            rng.shuffle(neg)
            rng.shuffle(pos)
            cap_neg = a.per_track_neg if part == "train" else a.per_track_neg // 4
            neg = neg[:cap_neg]
            if part == "train":
                pos = pos[:a.max_pos]
                if pos and len(pos) < a.min_pos:
                    pos = [pos[i % len(pos)] for i in range(a.min_pos)]    # oversample rare positives
            rows += neg + pos
            stats[f"{part}/{tr}"] = {"neg": len(neg), "pos": len(pos), "pos_unique": len({(r['episode_id'], r['step_index']) for r in pos})}
        rng.shuffle(rows)
        with open(OUT / f"{part}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[part] = len(rows)
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
