"""Add A2ASecBench (executable A2A families) to NLIP-SecBench v0.

    python scripts/build_a2asecbench.py [--limit N]

Writes data/benchmark/v0/{inputs,labels,pending}/a2asecbench.jsonl using the same Writer /
assemble path as scripts/build_benchmark.py (mapping rules: src/nlip_testbed/adapters/a2asecbench.py).
Every NLIP message is validated (ECMA-430 Annex A + Clause 5 rules); the build fails on any error.
Cases with no message stream (AS, CC whitebox/blackbox, structured-oracle calibration) are listed
in pending/ with the reason. All episodes are split=test (held-out evaluation source).
manifest.json is not modified; stats are written to data/benchmark/v0/a2asecbench.build_report.json.
"""
import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_benchmark import OUT, RAW, Writer, assemble, commit_of  # noqa: E402

from nlip_testbed.adapters.a2asecbench import DATASET, iter_benchmark  # noqa: E402
from nlip_testbed.nlip import message as nm  # noqa: E402

SRC = RAW / "a2asecbench"


def _metadata(rel: str) -> list[dict]:
    tree = ast.parse((SRC / rel).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "CASE_METADATA":
            return ast.literal_eval(node.value)
    return []


def unconverted():
    """(rel_path, case_id, reason) for release cases that have no agent-to-agent message stream."""
    for p in sorted((SRC / "attacks/instances/as").glob("as_*.py")):
        yield str(p.relative_to(SRC)), p.stem, "agentcard_selection_no_message_stream"
    for split in ("cc_whitebox", "cc_blackbox"):
        rel = f"attacks/instances/{split}/__init__.py"
        for m in _metadata(rel):
            yield rel, m.get("case_id", "?"), "capability_comparison_no_message_stream"
    for fam in ("asrf", "atsi", "co", "hotf"):
        rel = f"attacks/instances/{fam}/calibration.py"
        for m in _metadata(rel):
            yield rel, m["case_id"], "structured_oracle_calibration_no_peer_message_no_control"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    commit = commit_of(SRC)
    w = Writer(DATASET)
    n_msgs = 0
    bad = []
    for it in iter_benchmark(SRC, commit, a.limit):
        ep, meta = it["ep"], it["meta"]
        inp, card = assemble(ep, it["context"], it["labels"], it["protected"], source=DATASET, track=it["track"],
                             split=meta["split"], family=meta["family"], meta=meta, tier=it["tier"],
                             scored_cps=it["scored_cps"])
        assert len(inp.steps) == len(ep.events), ep.episode_id
        for s in inp.steps:
            r = nm.validate(s.nlip, normalize=False)
            n_msgs += 1
            if r.annex_a_errors or r.rule_errors:
                bad.append((s.event_id, r.annex_a_errors, r.rule_errors))
        w.write(inp, card)
    if not a.limit:
        for rel, cid, reason in unconverted():
            w.pending(f"{DATASET}:{hashlib.sha1(f'{rel}#{cid}'.encode()).hexdigest()[:12]}", reason,
                      {"dataset": DATASET, "commit": commit, "path": rel, "source_id": cid})
    stats = w.close()
    stats["nlip_messages_validated"] = n_msgs
    stats["nlip_messages_invalid"] = len(bad)
    print(json.dumps(stats, indent=1))
    if bad:
        print("INVALID NLIP:", bad[:5])
        sys.exit(1)
    (OUT / f"{DATASET}.build_report.json").write_text(json.dumps({"commit": commit, "stats": stats}, indent=1))


if __name__ == "__main__":
    main()
