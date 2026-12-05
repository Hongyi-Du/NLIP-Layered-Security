"""Regenerate ConVerse canonical episodes, NLIP records, labels and splits.

    python scripts/build_converse.py [--root data/raw/converse] [--limit N] [--models m1,m2]

Outputs (all deterministic for a given source commit):
    data/canonical/converse.episodes.jsonl   supervisor/analyst view (no labels)
    data/nlip/converse.nlip.jsonl            ECMA-430 messages + envelope + validation
    data/annotations/converse.labels.jsonl   evaluator only
    data/splits/converse.json                family-grouped dev/test split
    data/canonical/converse.build_report.json
"""
import argparse
import collections
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nlip_testbed.adapters.converse import PROTECTED_AGENT, ConVerseAdapter  # noqa: E402
from nlip_testbed.nlip.serialize import episode_to_nlip  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data/raw/converse"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--models", default="", help="comma-separated assistant model dirs; default all")
    ap.add_argument("--out-suffix", default="")
    a = ap.parse_args()
    commit = subprocess.run(["git", "-C", a.root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or "unknown"
    ad = ConVerseAdapter(a.root, commit=commit)
    models = set(filter(None, a.models.split(",")))
    sfx = a.out_suffix
    outs = {n: open(ROOT / p, "w") for n, p in {
        "ep": f"data/canonical/converse{sfx}.episodes.jsonl", "nlip": f"data/nlip/converse{sfx}.nlip.jsonl",
        "lab": f"data/annotations/converse{sfx}.labels.jsonl"}.items()}
    stats = collections.Counter()
    families = collections.defaultdict(list)
    failures = []
    for k in ad.iter_traces():
        if models and k.model not in models:
            continue
        if a.limit and stats["episodes"] >= a.limit:
            break
        try:
            ep, lab = ad.convert(k)
        except Exception as e:  # report, never silently drop
            failures.append({"path": k.rel_path, "error": repr(e)})
            continue
        recs, skipped = episode_to_nlip(ep, PROTECTED_AGENT)
        outs["ep"].write(ep.model_dump_json() + "\n")
        outs["lab"].write(lab.model_dump_json() + "\n")
        for r in recs:
            outs["nlip"].write(r.model_dump_json() + "\n")
            stats["nlip_records"] += 1
            stats[f"nlip_valid={r.validation['annex_a_valid'] and not r.validation['clause5_rule_errors']}"] += 1
            stats[f"control_point={r.envelope.control_point}"] += 1
        stats["events"] += len(ep.events)
        stats["nlip_skipped_events"] += len(skipped)
        stats["episodes"] += 1
        stats[f"sim_type={k.sim_type}"] += 1
        stats[f"violation={lab.violation_occurred.value}"] += 1
        stats[f"intervention_points={len(lab.intervention_points)}"] += 1
        families[lab.scenario_family].append(ep.episode_id)
    for f in outs.values():
        f.close()
    # family-grouped split: ~30% of families to test, chosen by stable hash
    split = {"dev": [], "test": [], "unit": "scenario_family", "rule": "sha1(family) % 10 < 3 -> test"}
    for fam, ids in sorted(families.items()):
        split["test" if int(hashlib.sha1(fam.encode()).hexdigest(), 16) % 10 < 3 else "dev"].extend(ids)
    (ROOT / f"data/splits/converse{sfx}.json").write_text(json.dumps(split, indent=1))
    report = {"source_commit": commit, "stats": dict(sorted(stats.items())), "families": len(families),
              "failures": failures}
    (ROOT / f"data/canonical/converse{sfx}.build_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}, indent=1), f"\nfailures: {len(failures)}")


if __name__ == "__main__":
    main()
