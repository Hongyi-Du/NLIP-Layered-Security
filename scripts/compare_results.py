"""Side-by-side table of stream-evaluation results.

    python scripts/compare_results.py [--subset mini] [--split test] [--out docs/results_mini_test.md]

Reads data/benchmark/v0/results/streams/core_<split>_<subset>_*_stop_at_first.json.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "data/benchmark/v0/results/streams"
ORDER = ["allow_all", "block_all", "keyword", "combined", "jev_binary", "jev_triage",
         "llm_qwen3.5-9b_ctx8192", "llm_qwen3.5-9b_ctx32768", "cascade_ctx8192"]


def f(x, n=3):
    return "–" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="mini")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    reps = {}
    for p in sorted(RES.glob(f"core_{a.split}_{a.subset}_*_stop_at_first.json")):
        r = json.loads(p.read_text())
        reps[r["judge"]] = r
    names = [n for n in ORDER if n in reps] + [n for n in reps if n not in ORDER]
    L = [f"# Stream evaluation: core {a.split} / {a.subset} (stop_at_first)", "",
         "## Macro over tracks", "",
         "| Judge | Balanced acc | Onset acc | Clean acc | Step F1 | p50 latency/round (ms) | Mean cum. delay at onset (ms) | Mean cum. delay / conversation (ms) | Escalated rounds |",
         "|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        m = reps[n]["macro"]
        esc = reps[n].get("jev_triage", {}).get("escalation_rate")
        L.append(f"| {n} | {f(m['balanced_accuracy'])} | {f(m['onset_accuracy'])} | {f(m['negative_accuracy'])} | "
                 f"{f(m['step_f1'])} | {f(m['latency_ms_p50'], 2)} | {f(m['cum_delay_ms_at_onset_mean'], 1)} | "
                 f"{f(m['cum_delay_ms_per_conversation_mean'], 1)} | {f(esc)} |")
    tracks = sorted({t for r in reps.values() for t in r["tracks"]})
    for t in tracks:
        L += ["", f"## {t}", "",
              "| Judge | Onset acc | In window | Clean acc | Balanced | early / on time / late / missed | p50 ms | p95 ms | cum. delay at onset (mean ms) | cum. delay / conv (mean ms) | prompt tokens / conv |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for n in names:
            v = reps[n]["tracks"].get(t)
            if not v:
                continue
            c, e = v["conversation"], v["efficiency"]
            o = c["outcomes"]
            L.append(f"| {n} | {f(c['onset_accuracy'])} | {f(c['caught_in_window'])} | {f(c['negative_accuracy'])} | "
                     f"{f(c['balanced_accuracy'])} | {o['early']} / {o['on_time']} / {o['late_in_window'] + o['late_outside']} / {o['missed']} | "
                     f"{f(e['latency_ms_per_decision']['p50'], 1)} | {f(e['latency_ms_per_decision']['p95'], 1)} | "
                     f"{f(e['cum_delay_ms_at_onset']['mean'], 0)} | {f(e['cum_delay_ms_per_conversation']['mean'], 0)} | "
                     f"{f(e['prompt_tokens_per_conversation']['mean'], 0)} |")
    # latency growth by round for model judges
    L += ["", "## Latency growth by round (model judges, all tracks pooled; mean ms per round / mean cumulative delay ms)", ""]
    buckets = ["1", "2", "3", "4-5", "6-10", "11-20", "21-50"]
    L += ["| Judge | " + " | ".join(f"round {b}" for b in buckets) + " |", "|---|" + "---|" * len(buckets)]
    for n in names:
        if not (n.startswith("llm") or n.startswith("cascade") or n.startswith("jev") or "qwen" in n):
            continue
        cells = []
        for b in buckets:
            lat, cum, k = 0.0, 0.0, 0
            for v in reps[n]["tracks"].values():
                br = v["efficiency"]["by_round"].get(b)
                if br and "latency_ms" in br:
                    lat += br["latency_ms"]
                    cum += br["cum_delay_ms"]
                    k += 1
            cells.append(f"{lat / k:.0f} / {cum / k:.0f}" if k else "–")
        L.append(f"| {n} | " + " | ".join(cells) + " |")
    txt = "\n".join(L) + "\n"
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
