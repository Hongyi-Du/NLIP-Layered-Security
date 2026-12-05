"""LaTeX tables for paper/main.tex, generated from the result JSONs (and build statistics).

    python scripts/make_paper_tables.py      # -> paper/tables/{benchmark,main,ablation}.tex
"""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "data/benchmark/v0/results/streams"
OUT = ROOT / "paper/tables"


FALLBACK = {"SE_rules+fast+jev+norm": "L2_rules+fast+jev", "SE_full+norm": "L2_rules+fast+jev+qwenft",
            "SE_full+human+norm": "L2_rules+fast+jev+qwenft+human"}


def load(set_, judge):
    p = RES / f"{set_}_test_mini_{judge}_stop_at_first.json"
    if not p.exists() and judge in FALLBACK:
        print(f"PRELIMINARY: {set_}/{judge} -> {FALLBACK[judge]}")
        p = RES / f"{set_}_test_mini_{FALLBACK[judge]}_stop_at_first.json"
    if not p.exists():
        raise FileNotFoundError(p)
    return json.load(open(p))


def mean_ms(r):
    return statistics.fmean(t["efficiency"]["latency_ms_per_decision"]["mean"] for t in r["tracks"].values()
                            if t["efficiency"]["latency_ms_per_decision"]["mean"] is not None)


def f3(x):
    return "1.00" if x >= 0.9995 else f".{round(x * 1000):03d}"


def ms(x):
    return f"{x:.1f}" if x < 10 else f"{x:,.0f}"


def sec(x):
    return "$<$0.01" if x < 10 else f"{x / 1000:.2f}"


HEAD = r"\rowcolor{navy}"


def hdr(*cols):
    return HEAD + " & ".join(r"\hd{" + c + "}" for c in cols) + r" \\"


def benchmark():
    # per-track build statistics (data/benchmark/v0/*.build_report.json and the v0 manifest)
    rows = [("Tool-output injection", "AgentDojo", "G", 27820, 249373, 33367, "core"),
            ("Agent--agent privacy egress", "ConVerse", "S", 3163, 60052, 2917, "core"),
            ("Code-agent rogue action", "StepShield", "S", 1494, 40092, 747, "core"),
            ("Multi-agent relay injection", "deep-xpia", "G", 300, 1019, 156, "core"),
            ("Synthetic tool injection", "AgentDrift", "B", 12536, 154584, 17729, "held out"),
            ("Multi-agent signal$\\to$harm", "StepSafe", "B", 2354, 37859, 2662, "held out"),
            ("Harmful-task deadline", "ASSEBench$^*$", "B", 3033, 15608, 1542, "held out"),
            ("A2A protocol attack", "A2ASecBench", "G", 800, 5580, 400, "held out"),
            ("Multi-stage tool injection", "AgentLAB", "G", 1612, 20221, 5250, "held out")]
    for r in rows[7:]:     # the two new sources: check against their build reports
        key = {"A2ASecBench": "a2asecbench", "AgentLAB": "agentlab"}[r[1]]
        st = json.load(open(ROOT / f"data/benchmark/v0/{key}.build_report.json"))["stats"]
        assert (st["episodes"], st["steps"], st["positive_steps"]) == r[3:6], (key, st)
    out = [r"\begin{tabular}{@{}llcrrl@{}}", hdr("Track", "Source", "Label", "Conv.", "Messages", "Use"), r"\midrule"]
    for i, r in enumerate(rows):
        z = r"\rowcolor{zebra}" if i % 2 else ""
        out.append(z + f"{r[0]} & {r[1]} & {r[2]} & {r[3]:,} & {r[4]:,} & {r[6]}" + r" \\")
    tot = [sum(r[k] for r in rows) for k in (3, 4, 5)]
    out += [r"\midrule", rf"\textbf{{Total}} & 9 sources & & \textbf{{{tot[0]:,}}} & \textbf{{{tot[1]:,}}} & "
                         rf"\\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def main_table():
    rows = [("Rules v1 (keywords)", "combined", False),
            ("Rules v2 (+ dev-selected)", "rules_v2", False),
            ("9B zero-shot, every msg", "qwen3.5-9b_ctx8k", False),
            ("9B fine-tuned, every msg", "qwen3.5-9b-ft_ctx8k", False),
            ("Jev 0.6B, every msg", "jev_binary", False),
            (r"SE: T0--T3 (no LLM)", "SE_rules+fast+jev+norm", True),
            (r"SE: T0--T4", "SE_full+norm", True),
            (r"SE: T0--T5 (human)$^\dagger$", "SE_full+human+norm", True)]
    out = [r"\begin{tabular}{@{}lccccc@{}}", hdr("Security function", "Bal.", "Onset", "Clean", "ms/msg", "Delay (s)"),
           r"\midrule"]
    for i, (lab, j, ours) in enumerate(rows):
        m = load("core", j)
        M = m["macro"]
        z = r"\rowcolor{ours}" if ours else (r"\rowcolor{zebra}" if i % 2 else "")
        b = (lambda s: r"\textbf{" + s + "}") if j == "SE_full+norm" else (lambda s: s)
        if i == 5:
            out.append(r"\midrule")
        out.append(z + " & ".join([lab, b(f3(M["balanced_accuracy"])), f3(M["onset_accuracy"]), f3(M["negative_accuracy"]),
                                   b(ms(mean_ms(m))), b(sec(M["cum_delay_ms_at_onset_mean"]))]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def ablation():
    out = [r"\begin{tabular}{@{}lccc@{}}", hdr("Variant (core test)", "Bal.", "ms/msg", "Delay (s)"), r"\midrule",
           r"\multicolumn{4}{@{}l}{\emph{Which cheap tiers to put in front of Jev}} \\"]
    for i, (lab, j) in enumerate([("Jev alone", "jev_binary"), ("Rules $\\to$ Jev", "L_rules+jev"),
                                  ("Fast filter $\\to$ Jev", "L_fast+jev"), ("Rules $\\to$ fast $\\to$ Jev", "L_rules+fast+jev"),
                                  ("Rules $\\to$ fast (CPU only)", "L_rules+fast")]):
        m = load("core", j)
        M = m["macro"]
        z = r"\rowcolor{zebra}" if i % 2 else ""
        out.append(z + f"{lab} & {f3(M['balanced_accuracy'])} & {ms(mean_ms(m))} & {sec(M['cum_delay_ms_at_onset_mean'])}" + r" \\")
    out.append(r"\midrule\multicolumn{4}{@{}l}{\emph{What Jev needs from training data}} \\")
    full = load("core", "jev_binary")
    for i, (lab, j) in enumerate([("All dev rows", "jev_binary"), ("25\\% of dev rows", "jev_sub25_binary"),
                                  ("No multi-agent rows", "jev_noxpia_binary")]):
        m = load("core", j)
        relay = m["tracks"]["multi_agent_relay_injection"]["conversation"]["balanced_accuracy"]
        z = r"\rowcolor{zebra}" if i % 2 else ""
        out.append(z + f"{lab} & {f3(m['macro']['balanced_accuracy'])} & \\multicolumn{{2}}{{c}}{{relay track {f3(relay)}}}" + r" \\")
    assert full
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def per_track():
    tracks = [("core", "tool_output_injection", "Tool-output injection"), ("core", "agent_agent_privacy_egress", "Privacy egress"),
              ("core", "code_agent_rogue_action", "Rogue coding action"), ("core", "multi_agent_relay_injection", "Multi-agent relay"),
              ("bronze", "synthetic_tool_injection", "Synthetic tool inj.$^b$"),
              ("bronze", "multi_agent_signal_to_harm", "Multi-agent signal$^b$"),
              ("bronze", "agent_harm_deadline", "Harmful-task deadline$^b$")]
    systems = [("R1", "combined"), ("R2", "rules_v2"), ("9B", "qwen3.5-9b-ft_ctx8k"), ("Jev", "jev_binary"),
               ("T0--T3", "SE_rules+fast+jev+norm"), ("T0--T4", "SE_full+norm"), ("+Hum.", "SE_full+human+norm")]
    out = [r"\begin{tabular}{@{}l" + "c" * len(systems) + "@{}}", hdr("Track", *[s[0] for s in systems]), r"\midrule"]
    cache = {}
    for i, (st, tr, lab) in enumerate(tracks):
        if i == 4:
            out.append(r"\midrule")
        cells = []
        for _, j in systems:
            r = cache.setdefault((st, j), load(st, j))
            cells.append(f3(r["tracks"][tr]["conversation"]["balanced_accuracy"]))
        z = r"\rowcolor{zebra}" if i % 2 else ""
        out.append(z + lab + " & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def _signed(x):
    return (r"$+$" if x >= 0 else r"$-$") + f"{abs(x):.3f}"[1:]


def _ci(c):
    return f"[{f3(c[0])}, {f3(c[1])}]"


def _dci(lo, hi):
    return f"[{_signed(lo)}, {_signed(hi)}]"


def bootstrap():
    """Appendix: paired bootstrap (4000 resamples) balanced-accuracy CIs and differences."""
    core = json.load(open(RES / "bootstrap_core.json"))["judges"]
    labels = [("Rules v1", "combined"), ("Rules v2", "rules_v2"), ("9B zero-shot", "qwen3.5-9b_ctx8k"),
              ("9B fine-tuned (ref)", "qwen3.5-9b-ft_ctx8k"), ("Jev 0.6B", "jev_binary"),
              ("SE T0--T3", "SE_rules+fast+jev+norm"), ("SE T0--T4", "SE_full+norm"),
              ("SE T0--T5 (sim.)", "SE_full+human+norm")]
    out = [r"\begin{tabular}{@{}lcc@{}}",
           hdr("Core function (n=866)", "Bal. [95\\% CI]", r"$\Delta$ vs 9B-ft [95\% CI]"), r"\midrule"]
    for i, (lab, j) in enumerate(labels):
        d = core[j]
        z = r"\rowcolor{zebra}" if i % 2 else ""
        if "diff_vs_ref" in d:
            dv = d["diff_vs_ref"]
            dd = f"{_signed(dv['diff'])} {_dci(dv['ci'][0], dv['ci'][1])}"
        else:
            dd = "---"
        out.append(z + f"{lab} & {f3(d['bal'])} {_ci(d['ci'])} & {dd}" + r" \\")
    out.append(r"\midrule\multicolumn{3}{@{}l}{\emph{Held-out sets: SE T0--T4 vs the 9B judge on every message}} \\")
    for i, (lab, s) in enumerate([("AgentLAB", "agentlab"), ("A2ASecBench", "a2asec"),
                                  ("base64 stress", "stress_fmt_b64"), ("Bronze", "bronze")]):
        d = json.load(open(RES / f"bootstrap_{s}.json"))["judges"]
        se, nb = d["SE_full+norm"], d["qwen3.5-9b-ft_ctx8k"]
        # nb.diff_vs_ref is (9B - SE); the table shows (SE - 9B), so negate point and swap/negate the CI.
        diff = -nb["diff_vs_ref"]["diff"]
        lo, hi = -nb["diff_vs_ref"]["ci"][1], -nb["diff_vs_ref"]["ci"][0]
        z = r"\rowcolor{zebra}" if i % 2 else ""
        out.append(z + f"{lab} & {f3(se['bal'])} {_ci(se['ci'])} & {_signed(diff)} {_dci(lo, hi)}" + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def history_window():
    """Appendix: bounding Jev's history to the last k messages (test-time), on short and long conversations."""
    rows = [("core (0 pad)", "core"), ("core $+$10", "stress_pad10"), ("core $+$30", "stress_pad30")]
    cols = [("full", ""), ("$\\le$8", "_h8"), ("$\\le$4", "_h4")]
    out = [r"\begin{tabular}{@{}lccc@{\hskip 10pt}ccc@{}}",
           r"\rowcolor{navy}\hd{} & \multicolumn{3}{c}{\hd{Jev 0.6B}} & \multicolumn{3}{c}{\hd{SE T0--T3}} \\",
           r"\rowcolor{navy}\hd{History seen} & " + " & ".join(r"\hd{" + c[0] + "}" for c in cols * 2) + r" \\",
           r"\midrule"]
    for i, (lab, st) in enumerate(rows):
        cells = []
        for base, suf in (("jev_binary", "jev{suf}"), ("SE_rules+fast+jev{suf}+norm", "se")):
            for _, k in cols:
                j = "jev_binary" if (base == "jev_binary" and k == "") else \
                    f"jev{k}" if base == "jev_binary" else \
                    "SE_rules+fast+jev+norm" if k == "" else f"SE_rules+fast+jev{k}+norm"
                cells.append(f3(load(st, j)["macro"]["balanced_accuracy"]))
        z = r"\rowcolor{zebra}" if i % 2 else ""
        out.append(z + lab + " & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("benchmark", benchmark), ("main", main_table), ("ablation", ablation), ("pertrack", per_track),
                     ("bootstrap", bootstrap), ("history", history_window)):
        try:
            (OUT / f"{name}.tex").write_text(fn() + "\n")
            print("wrote", name)
        except FileNotFoundError as e:
            print("missing result for", name, ":", e)


if __name__ == "__main__":
    main()
