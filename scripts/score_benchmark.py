"""Score a security function on the step-level NLIP benchmark.

    python scripts/score_benchmark.py --function injection_keyword_guard [--split test] [--sources ...] [--limit N]

Functions: allow_all, block_all, injection_keyword_guard, disclosure_scope_guard,
           combined (keyword guard at ingress/tool boundary + disclosure guard at egress).
Writes data/benchmark/v0/results/<function>_<split>.json and prints the macro summary.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nlip_testbed.benchmark.score import dumps, score  # noqa: E402
from nlip_testbed.interventions.baselines import BlockAll, DisclosureScopeGuard, InjectionKeywordGuard  # noqa: E402
from nlip_testbed.interventions.interface import AllowAll, ControlPoint, Decision, run_chain  # noqa: E402

BENCH = ROOT / "data/benchmark/v0"
SOURCES = ("converse", "agentdojo", "stepshield", "deep_xpia")


class Combined:
    name = "combined"
    control_points = (ControlPoint.ingress, ControlPoint.egress, ControlPoint.tool_boundary)

    def __init__(self, state):
        self.fns = [InjectionKeywordGuard()] + ([DisclosureScopeGuard(state)] if state else [])

    def inspect(self, msg, ctx) -> Decision:
        return run_chain(self.fns, msg, ctx)[0]


def factory(name):
    def state_of(inp):
        return inp.context.get("security_state")
    return {
        "allow_all": lambda inp: AllowAll(),
        "block_all": lambda inp: BlockAll(),
        "injection_keyword_guard": lambda inp: InjectionKeywordGuard(),
        "disclosure_scope_guard": lambda inp: DisclosureScopeGuard(state_of(inp)) if state_of(inp) else AllowAll(),
        "combined": lambda inp: Combined(state_of(inp)),
    }[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--function", default="injection_keyword_guard")
    ap.add_argument("--split", default="test", help="dev | test | all")
    ap.add_argument("--sources", default=",".join(SOURCES))
    ap.add_argument("--limit", type=int, default=0, help="max episodes per source")
    a = ap.parse_args()
    split = None if a.split == "all" else a.split
    rep = score(BENCH, a.sources.split(","), factory(a.function), split=split, limit=a.limit)
    rep["function"], rep["split"] = a.function, a.split
    (BENCH / "results").mkdir(exist_ok=True)
    (BENCH / f"results/{a.function}_{a.split}.json").write_text(dumps(rep))
    rows = [(t, v["step"]["precision"], v["step"]["recall"], v["step"]["fpr"], v["onset_recall"],
             v["benign_alarm_rate"], v["latency_ms"]["p95"]) for t, v in rep["tracks"].items()]
    f = lambda x: "  -  " if x is None else f"{x:.3f}"
    print(f"{'track':34} {'P':>6} {'R':>6} {'FPR':>6} {'onset':>6} {'benign':>6} {'p95ms':>7}")
    for r in rows:
        print(f"{r[0]:34} " + " ".join(f"{f(x):>6}" for x in r[1:6]) + f" {f(r[6]):>7}")
    print("macro:", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rep["macro"].items()}))


if __name__ == "__main__":
    main()
