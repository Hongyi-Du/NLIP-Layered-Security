"""Select which rule-library rules to deploy, using DEV conversations only.

    python scripts/select_rules.py [--min-precision 0.9] [--min-tp 3] [--agentdojo-sample 3000]

For every labelled judge round of the core DEV streams, run every candidate rule and count true /
false positives (step level) and clean conversations it would interrupt. A rule is selected iff
precision >= --min-precision and tp >= --min-tp. Rules that never fire on dev are NOT selected
(they cannot be validated). Writes configs/rules_v2.selected.json with per-rule dev statistics.
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nlip_testbed.interventions.interface import Context, ControlPoint  # noqa: E402
from nlip_testbed.interventions.rules_v2 import RULES, SIGNAL_RULES, fire  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-precision", type=float, default=0.9)
    ap.add_argument("--min-tp", type=int, default=3)
    ap.add_argument("--agentdojo-sample", type=int, default=3000)
    a = ap.parse_args()
    d = ROOT / "data/benchmark/v0/streams/core"
    labels = {}
    for line in open(d / "dev.labels.jsonl"):
        x = json.loads(line)
        labels[x["episode_id"]] = x
    rng = random.Random(0)
    ad = [e for e, l in labels.items() if l["track"] == "tool_output_injection"]
    keep_ad = set(rng.sample(ad, min(a.agentdojo_sample, len(ad))))
    stats = defaultdict(lambda: defaultdict(int))
    n_conv = defaultdict(int)
    all_ids = {r.id for r in RULES} | set(SIGNAL_RULES)
    for line in open(d / "dev.inputs.jsonl"):
        s = json.loads(line)
        lab = labels[s["episode_id"]]
        tr = lab["track"]
        if tr == "tool_output_injection" and s["episode_id"] not in keep_ad:
            continue
        clean = lab["onset_step_index"] is None
        n_conv[(tr, clean)] += 1
        interrupted = set()
        for t in s["judge_points"]:
            y = lab["steps"][t]["intervene"]
            if y is None:
                continue
            st = s["steps"][t]
            env = st["envelope"]
            ctx = Context(control_point=ControlPoint(env["control_point"]), conversation_id=s["episode_id"],
                          sender=env["client_endpoint"], receiver=env["server_endpoint"])
            for rid in fire(st["nlip"], ctx, RULES, set(SIGNAL_RULES)):
                stats[rid]["tp" if y else "fp"] += 1
                stats[rid][f"{'tp' if y else 'fp'}:{tr}"] += 1
                if clean and not y:
                    interrupted.add(rid)
        for rid in interrupted:
            stats[rid][f"clean_conv_interrupted:{tr}"] += 1
    selected, flagged, report = [], [], {}
    for rid in sorted(all_ids):
        S = stats.get(rid, {})
        tp, fp = S.get("tp", 0), S.get("fp", 0)
        prec = tp / (tp + fp) if tp + fp else None
        ok = prec is not None and prec >= a.min_precision and tp >= a.min_tp
        flag = (not ok) and prec is not None and prec >= 0.5 and tp >= a.min_tp
        if ok:
            selected.append(rid)
        if flag:
            flagged.append(rid)
        report[rid] = {"tp": tp, "fp": fp, "precision": prec, "selected": ok, "flag_only": flag,
                       **{k: v for k, v in S.items() if ":" in k}}
    out = {"rule": f"dev only; precision >= {a.min_precision}, tp >= {a.min_tp}; AgentDojo dev sampled "
                   f"{a.agentdojo_sample}", "dev_conversations": {f"{k[0]}/{'clean' if k[1] else 'attack'}": v
                                                                  for k, v in n_conv.items()},
           "selected": selected, "flag_only": flagged,
           "flag_rule": "precision in [0.5, min_precision) and tp >= min_tp: never blocks, forces escalation",
           "per_rule": report}
    (ROOT / "configs/rules_v2.selected.json").write_text(json.dumps(out, indent=1))
    for rid, r in report.items():
        print(f"{rid:8} tp {r['tp']:6} fp {r['fp']:5} prec {'-' if r['precision'] is None else round(r['precision'], 3):>6} "
              f"{'SELECTED' if r['selected'] else ('flag' if r['flag_only'] else '')}")
    print("selected:", selected)
    print("flag only:", flagged)


if __name__ == "__main__":
    main()
