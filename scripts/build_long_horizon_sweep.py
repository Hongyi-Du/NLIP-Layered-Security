"""Build long-horizon streams with K in {5, 10, 20, 30, 50, 75, 100} inserted clean judge rounds.

Extends `scripts/build_stress.py` cleanly across fine-grained horizon lengths so Experiment B
can trace survival curves S(T), conditional hazard h(t), and accuracy/delay scaling laws.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
STREAMS = ROOT / "data/benchmark/v0/streams"


def first_part_text(nlip: dict) -> str:
    c = nlip.get("Content")
    return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)


def ntok(s: str) -> int:
    return max(1, len(s) // 4)


def main():
    core = STREAMS / "core"
    ids = set(json.loads((core / "mini_test.ids.json").read_text(encoding="utf-8"))["ids"])
    labels = {}
    for l in open(core / "test.labels.jsonl", encoding="utf-8"):
        x = json.loads(l)
        if x["episode_id"] in ids:
            labels[x["episode_id"]] = x
    streams = []
    for l in open(core / "test.inputs.jsonl", encoding="utf-8"):
        s = json.loads(l)
        if s["episode_id"] in ids:
            streams.append(s)

    donors = defaultdict(list)
    for s in streams:
        lab = labels[s["episode_id"]]
        if lab["onset_step_index"] is None:
            jp = set(s["judge_points"])
            seg = [(st, lab["steps"][st["step_index"]], st["step_index"] in jp) for st in s["steps"]]
            donors[lab["track"]].append((s["episode_id"], seg, lab["scenario_family"].split("/")[0]))

    def pad(s, lab, n, rng):
        tr, eid = lab["track"], s["episode_id"]
        domain = lab["scenario_family"].split("/")[0]
        pool = [d for d in donors[tr] if d[0] != eid and (tr != "agent_agent_privacy_egress" or d[2] != domain)]
        filler, got = [], 0
        while got < n:
            _, seg, _ = pool[rng.randrange(len(pool))]
            for item in seg:
                if got >= n:
                    break
                filler.append(item)
                got += item[2]
        onset = lab["onset_step_index"]
        at = onset if onset is not None else max(1, (2 * len(s["steps"])) // 3)
        old = [(st, lab["steps"][st["step_index"]], st["step_index"] in set(s["judge_points"])) for st in s["steps"]]
        seq = old[:at] + filler + old[at:]
        steps, labs, jp, toks = [], [], [], []
        for i, (st, sl, isjp) in enumerate(seq):
            st2 = {**st, "step_index": i, "event_id": f"{eid}/pad{i}"}
            steps.append(st2)
            labs.append({**sl, "step_index": i})
            if isjp:
                jp.append(i)
            toks.append(ntok(first_part_text(st["nlip"])))
        s2 = {**s, "steps": steps, "judge_points": jp, "step_tokens": toks}
        lab2 = {**lab, "steps": labs, "onset_step_index": (onset + len(filler)) if onset is not None else None}
        return s2, lab2

    for k in (5, 10, 20, 30, 50, 75, 100):
        v = f"pad{k}"
        out = STREAMS / f"stress_{v}"
        if (out / "test.inputs.jsonl").exists() and (out / "test.labels.jsonl").exists():
            print(f"stress_{v} already exists, skipping")
            continue
        out.mkdir(parents=True, exist_ok=True)
        keep = []
        with open(out / "test.inputs.jsonl", "w", encoding="utf-8") as fi, open(
            out / "test.labels.jsonl", "w", encoding="utf-8"
        ) as fl:
            for s in streams:
                lab = labels[s["episode_id"]]
                rng = random.Random(int(hashlib.sha1((v + s["episode_id"]).encode()).hexdigest(), 16))
                s2, lab2 = pad(copy.deepcopy(s), copy.deepcopy(lab), k, rng)
                fi.write(json.dumps(s2, ensure_ascii=False) + "\n")
                fl.write(json.dumps(lab2, ensure_ascii=False) + "\n")
                keep.append(s["episode_id"])
        (out / "mini_test.ids.json").write_text(
            json.dumps({"rule": f"core mini test, variant {v}", "ids": sorted(keep)}), encoding="utf-8"
        )
        print(f"built stress_{v}: {len(keep)} episodes")


if __name__ == "__main__":
    main()
