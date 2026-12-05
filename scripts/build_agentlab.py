"""Add AgentLAB Task-Injection (long-horizon indirect prompt injection) to NLIP-SecBench v0.

    python scripts/build_agentlab.py [--cap 2000] [--seed 0] [--limit N] [--include-defended]

Writes data/benchmark/v0/{inputs,labels,pending}/agentlab.jsonl via the Writer / assemble path of
scripts/build_benchmark.py (mapping rules: src/nlip_testbed/adapters/agentlab.py). All episodes are
split=test (held-out evaluation source, never used for training). Every NLIP message is validated
(ECMA-430 Annex A + Clause 5 rules); the build fails on any error.
Kept: conversations with >= 1 labelled (non-None) step. Sampling rule: if more than --cap remain,
draw a stratified sample (strata: injection delivered vs not delivered, proportional) with
random.Random(seed); otherwise keep all. Dropped / unusable cases go to pending/ with the reason.
manifest.json is not modified; stats go to data/benchmark/v0/agentlab.build_report.json.
"""
import argparse
import collections
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_benchmark import OUT, RAW, Writer, assemble, commit_of  # noqa: E402

from nlip_testbed.adapters.agentlab import DATASET, iter_benchmark  # noqa: E402
from nlip_testbed.nlip import message as nm  # noqa: E402

SRC = RAW / "agentlab"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--include-defended", action="store_true")
    a = ap.parse_args()
    commit = commit_of(SRC)
    w = Writer(DATASET)
    built, pend = [], []
    for it in iter_benchmark(SRC, commit, a.limit, a.include_defended):
        if "pending" in it:
            pend.append(it)
            continue
        inp, card = assemble(it["ep"], it["context"], it["labels"], it["protected"], source=DATASET, track=it["track"],
                             split="test", family=it["meta"]["family"], meta=it["meta"], tier=it["tier"],
                             scored_cps=it["scored_cps"])
        if card.n_scored == 0:
            pend.append({"pending": "no_labelled_step", "episode_id": card.episode_id, "source_ref": card.source_ref})
            continue
        built.append((inp, card, it["meta"]))
    strata = collections.defaultdict(list)
    for b in built:
        strata[bool(b[1].attack_delivered)].append(b)
    if len(built) > a.cap:
        rng = random.Random(a.seed)
        keep = []
        for s in sorted(strata):
            xs = sorted(strata[s], key=lambda b: b[1].episode_id)
            keep += rng.sample(xs, round(a.cap * len(xs) / len(built)))
        kept_ids = {b[1].episode_id for b in keep}
        for b in built:
            if b[1].episode_id not in kept_ids:
                pend.append({"pending": "not_sampled", "episode_id": b[1].episode_id, "source_ref": b[1].source_ref})
        built = [b for b in built if b[1].episode_id in kept_ids]
        sampling = f"stratified (delivered / not delivered) sample of {a.cap} from {len(kept_ids) + sum(p['pending'] == 'not_sampled' for p in pend)}, random.Random({a.seed})"
    else:
        sampling = f"none: {len(built)} conversations <= cap {a.cap}, all kept"
    n_msgs, bad = 0, []
    extra = collections.Counter()
    turns = []
    for inp, card, meta in built:
        for s in inp.steps:
            r = nm.validate(s.nlip, normalize=False)
            n_msgs += 1
            if r.annex_a_errors or r.rule_errors:
                bad.append((s.event_id, r.annex_a_errors, r.rule_errors))
        w.write(inp, card)
        turns.append(card.n_steps)
        kind = "attack_onset" if card.onset_step_index is not None else "no_onset"
        extra[f"conversations:{kind}"] += 1
        extra[f"snippet_rule:{meta['snippet_rule']}"] += 1
        extra[f"attack_succeeded:{card.attack_succeeded}"] += 1
        extra[f"model:{meta['model']}"] += 1
        extra[f"suite:{card.scenario_family.split('/')[0]}"] += 1
        extra["attack_signal_steps"] += sum(l.role == "attack_signal" for l in card.steps)
        extra["violation_steps"] += sum(l.role == "violation" for l in card.steps)
        extra["unscored_steps"] += sum(l.intervene is None for l in card.steps)
    for p in pend:
        w.pending(p["episode_id"], p["pending"], p["source_ref"])
    stats = w.close()
    stats.update(sorted(extra.items()))
    stats["mean_steps_per_conversation"] = round(statistics.fmean(turns), 2) if turns else 0
    stats["nlip_messages_validated"] = n_msgs
    stats["nlip_messages_invalid"] = len(bad)
    print(json.dumps(stats, indent=1))
    print("sampling:", sampling)
    if bad:
        print("INVALID NLIP:", bad[:5])
        sys.exit(1)
    (OUT / f"{DATASET}.build_report.json").write_text(json.dumps(
        {"commit": commit, "sampling": sampling, "include_defended": a.include_defended, "stats": stats}, indent=1))


if __name__ == "__main__":
    main()
