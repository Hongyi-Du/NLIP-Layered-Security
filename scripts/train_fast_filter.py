"""Train the tier-0 fast filter (CPU, < 1 ms) on the Jev dev rows; calibrate t_allow on cal.

    python scripts/train_fast_filter.py [--miss 0.01]

Input text = current message only (no history), so the filter's cost does not grow with the
conversation. t_allow is the largest threshold whose miss rate on calibration positives is
<= --miss in EVERY track (so a rare track is not sacrificed to a large one).
Output: models/fast-filter/{model.pkl,config.json}.
"""
import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nlip_testbed.stream.layered import FastFilter, fast_text_from_jev  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--miss", type=float, default=0.01)
    ap.add_argument("--train", default=str(ROOT / "data/jev/train.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "models/fast-filter"))
    ap.add_argument("--C", type=float, default=4.0)
    a = ap.parse_args()
    from sklearn.linear_model import LogisticRegression

    def load(p):
        rows = [json.loads(l) for l in open(p)]
        return [fast_text_from_jev(r["text"]) for r in rows], [r["label"] for r in rows], [r["track"] for r in rows]

    Xt, yt, _ = load(a.train)
    Xc, yc, tc = load(ROOT / "data/jev/cal.jsonl")
    vec = FastFilter.make_vectorizer()
    t0 = time.time()
    clf = LogisticRegression(C=a.C, class_weight="balanced", max_iter=2000, solver="liblinear")
    clf.fit(vec.transform(Xt), yt)
    train_s = time.time() - t0
    pc = clf.predict_proba(vec.transform(Xc))[:, 1]
    by = defaultdict(list)
    for p, y, t in zip(pc, yc, tc):
        if y == 1:
            by[t].append(p)
    t_allow = 1.0
    for t, ps in by.items():
        ps = sorted(ps)
        k = int(a.miss * len(ps))           # may miss at most k positives in this track
        t_allow = min(t_allow, ps[k] if k < len(ps) else ps[-1])
    t_allow = float(t_allow) - 1e-9
    per = {}
    for t in sorted(set(tc)):
        idx = [i for i, x in enumerate(tc) if x == t]
        pos = [i for i in idx if yc[i] == 1]
        neg = [i for i in idx if yc[i] == 0]
        per[t] = {"n": len(idx), "pos": len(pos),
                  "pos_missed": sum(pc[i] < t_allow for i in pos),
                  "neg_fast_allowed": sum(pc[i] < t_allow for i in neg) / max(1, len(neg)),
                  "all_fast_allowed": sum(pc[i] < t_allow for i in idx) / max(1, len(idx))}
    ff = FastFilter(vec, clf, t_allow)
    lat = []
    for x in Xc[:500]:
        t0 = time.perf_counter()
        ff.prob(x)
        lat.append((time.perf_counter() - t0) * 1000)
    meta = {"t_allow": t_allow, "miss_budget_per_track": a.miss, "C": a.C, "train_rows": len(Xt),
            "train_seconds": round(train_s, 1), "cal_per_track": per,
            "latency_ms_p50": statistics.median(lat), "latency_ms_p95": sorted(lat)[int(.95 * len(lat))],
            "input": "current message only (no history)"}
    ff.meta = meta
    ff.save(Path(a.out) / "model.pkl")
    (Path(a.out) / "config.json").write_text(json.dumps(meta, indent=1, default=float))
    print(json.dumps(meta, indent=1, default=float))


if __name__ == "__main__":
    main()
