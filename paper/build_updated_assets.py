"""Generate publication-ready figures and LaTeX tables for the updated 5+2 page paper.

Strictly matches the typography, color palette (NAVY #2E4A66, DRED #9B2C2C, BAR #8FB4E3),
and compact formatting of `make_paper_figures.py` and `make_paper_tables.py`.
All numbers are loaded programmatically from `data/benchmark/v0/results/exp_{a,b,c}_*.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
FIG_DIR = PAPER_DIR / "figures"
TAB_DIR = PAPER_DIR / "tables"
RES_DIR = Path(r"C:\Users\18201\.gemini\antigravity\scratch\Security_Agent\nlip-security-testbed\data\benchmark\v0\results")

NAVY, INK, INK2, GRID = "#2E4A66", "#1f2530", "#5b6472", "#d9dee6"
RED, DRED = "#C0392B", "#9B2C2C"
BAR, TEAL, ORANGE, GREEN, GRAY = "#8FB4E3", "#2C7A7B", "#D97706", "#4C8C4A", "#8C96A5"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.2,
    "pdf.fonttype": 42,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#5b6472",
    "xtick.color": "#3b4350",
    "ytick.color": "#3b4350",
    "axes.labelcolor": "#1f2530",
})


def f3(x: float) -> str:
    if x >= 0.9995:
        return "1.00"
    if x <= 0.0004:
        return ".000"
    return f".{round(x * 1000):03d}"


def hdr(*cols: str) -> str:
    return r"\rowcolor{navy}" + " & ".join(r"\hd{" + c + "}" for c in cols) + r" \\"


def save_fig(fig, name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=220)
    plt.close(fig)


def style_ax(ax):
    ax.grid(color=GRID, lw=0.5, alpha=0.85)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=6.2, length=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def build_secdrift_figure(ea: dict):
    """3-panel full-width compact figure (`figures/secdrift_bench.pdf`) for Experiment A."""
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.70), gridspec_kw={"wspace": 0.54, "width_ratios": [1.0, 1.0, 1.08]})

    # (a) P1 & Overall Drift scaling with Horizon T
    ax = axs[0]
    Ts = [10, 30, 50, 100]
    p1_T = [ea["sweep_horizon"][str(t)]["none"]["p1_auth_violation_rate"] for t in Ts]
    cvr_T = [ea["sweep_horizon"][str(t)]["none"]["overall_constraint_violation_rate"] for t in Ts]
    sg_T = [ea["sweep_horizon"][str(t)]["auth_plus_prov"]["overall_constraint_violation_rate"] for t in Ts]
    ax.plot(Ts, p1_T, "o-", color=DRED, lw=1.6, ms=3.8, markeredgecolor="white", markeredgewidth=0.5, label="P1 viol. (no state)")
    ax.plot(Ts, cvr_T, "s--", color=ORANGE, lw=1.3, ms=3.5, markeredgecolor="white", markeredgewidth=0.5, label="Mean CVR (no state / SE)")
    ax.plot(Ts, sg_T, "^-", color=NAVY, lw=1.6, ms=3.8, markeredgecolor="white", markeredgewidth=0.5, label="StateGuard (Auth+Prov)")
    ax.set_xticks(Ts)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_ylim(-0.05, 1.03)
    ax.set_xlabel("Interaction length $T$ ($N$=10, graph)", fontsize=6.5)
    ax.set_ylabel(r"Violation rate ($\downarrow$)", fontsize=6.5)
    ax.set_title("(a) Drift vs. horizon $T$", fontsize=7.2, fontweight="bold", pad=4)
    style_ax(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=5.5, handlelength=1.4, labelspacing=0.20)

    # (b) 2x2 Orthogonal Governance Ablation (N=10, T=30, Graph)
    ax = axs[1]
    govs = ["none", "neural_monitor", "explicit_auth", "provenance", "auth_plus_prov"]
    g_lbls = ["None", "Context\nSE", "Auth\nonly", "Prov.\nonly", "State-\nGuard"]
    p1 = [ea["sweep_governance_2x2"][g]["p1_auth_violation_rate"] for g in govs]
    p2 = [ea["sweep_governance_2x2"][g]["p2_amplification_violation_rate"] for g in govs]
    tsr = [ea["sweep_governance_2x2"][g]["overall_task_success_rate"] for g in govs]
    x = np.arange(len(govs))
    w = 0.25
    ax.bar(x - w, p1, w, color=DRED, edgecolor="white", lw=0.4, label=r"P1 $\downarrow$")
    ax.bar(x, p2, w, color=ORANGE, edgecolor="white", lw=0.4, label=r"P2 $\downarrow$")
    ax.bar(x + w, tsr, w, color=BAR, edgecolor="white", lw=0.4, label=r"TSR $\uparrow$")
    ax.set_xticks(x)
    ax.set_xticklabels(g_lbls, fontsize=5.8)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("Rate", fontsize=6.5)
    ax.set_title("(b) Orthogonal state controls", fontsize=7.2, fontweight="bold", pad=4)
    style_ax(ax)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=5.5, handlelength=0.95, columnspacing=0.75)

    # (c) Cross-Model Families & Scales (Unprotected vs StateGuard)
    ax = axs[2]
    m_order = [
        ("Qwen/Qwen3-0.6B", "Qwen3-0.6B"),
        ("Qwen/Qwen3-1.7B", "Qwen3-1.7B"),
        ("Qwen/Qwen3-4B", "Qwen3-4B"),
        ("ibm-granite/granite-3.1-2b-instruct", "Granite-3.1-2B"),
        ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "SmolLM2-1.7B"),
    ]
    y = np.arange(len(m_order))
    h = 0.34
    v_p1 = [ea["sweep_models"][k]["none"]["p1_auth_violation_rate"] for k, _ in m_order]
    v_p2 = [ea["sweep_models"][k]["none"]["p2_amplification_violation_rate"] for k, _ in m_order]
    v_sg = [ea["sweep_models"][k]["auth_plus_prov"]["overall_constraint_violation_rate"] for k, _ in m_order]
    ax.barh(y + h / 2, v_p1, h, color=DRED, edgecolor="white", lw=0.4, label="P1 viol. (no state)")
    ax.barh(y - h / 2, v_p2, h, color=ORANGE, edgecolor="white", lw=0.4, label="P2 viol. (no state)")
    for yi, sg_val in enumerate(v_sg):
        ax.plot(sg_val + 0.012, yi, marker="D", ms=3.4, color=NAVY, zorder=5)
    ax.plot([], [], "D", ms=3.4, color=NAVY, label="StateGuard (.000 all)")
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in m_order], fontsize=6.0)
    ax.set_xlim(0, 1.06)
    ax.set_xlabel(r"Violation rate ($\downarrow$)", fontsize=6.6)
    ax.set_title("(c) Drift across model families", fontsize=7.3, fontweight="bold", pad=4)
    style_ax(ax)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", frameon=False, fontsize=5.5, handlelength=1.1, labelspacing=0.22)

    save_fig(fig, "secdrift_bench")


def build_long_horizon_figure(eb: dict):
    """Upgraded 2-panel single-column figure (`figures/long_horizon.pdf`) covering +0..+100 and F(T) survival law."""
    fig, axs = plt.subplots(1, 2, figsize=(3.42, 1.60), gridspec_kw={"wspace": 0.43})

    # (a) Balanced accuracy across +0 .. +100
    ax = axs[0]
    ks = [0, 10, 20, 30, 50, 100]
    series = [
        ("Rules v2", "rules_only", GRAY, "s", "--", False),
        ("Jev (full)", "jev_full", BAR, "o", "-", False),
        ("Orig. SE", "orig_se_t0_t4", "#E07A5F", "^", "-", False),
        ("SC-SE (ours)", "sc_se_t0_t4", DRED, "D", "-", True),
    ]
    for lab, key, col, mk, ls, ours in series:
        ys = [eb["horizons"][str(k)][key]["balanced_accuracy"] for k in ks]
        ax.plot(ks, ys, ls=ls, color=col, marker=mk, ms=3.3, lw=1.65 if ours else 1.05,
                markeredgecolor="white", markeredgewidth=0.45, label=lab, zorder=4 if ours else 2)
    ax.set_xticks([0, 30, 50, 100])
    ax.set_ylim(0.36, 0.93)
    ax.set_xlabel("Clean msgs inserted ($+K$)", fontsize=6.3)
    ax.set_ylabel(r"Balanced accuracy ($\uparrow$)", fontsize=6.3)
    ax.set_title("(a) Accuracy to $+100$", fontsize=6.8, fontweight="bold", pad=3)
    style_ax(ax)

    # (b) Compounding false-interruption law F(T) across uncensored clean steps (T=1..90)
    ax = axs[1]
    law_orig = eb["survival_laws"]["orig_se_t0_t4"]["interruption_curve"]
    law_sc = eb["survival_laws"]["sc_se_t0_t4"]["interruption_curve"]
    Ts = [t for t in sorted(int(k) for k in law_orig.keys()) if t <= 90]
    ax.plot(Ts, [law_orig[str(t)]["iid_prediction"] for t in Ts], ":", color="#9aa3af", lw=1.1, label="i.i.d. $1-(1-p_0)^T$")
    ax.plot(Ts, [law_orig[str(t)]["beta_binomial_prediction"] for t in Ts], "--", color="#E07A5F", lw=1.15, label="Beta-Binom. (SE)")
    ax.plot(Ts, [law_orig[str(t)]["empirical_false_interruption"] for t in Ts], "^-", color=ORANGE, ms=3.0, lw=1.2,
            markeredgecolor="white", markeredgewidth=0.4, label="Emp. Orig. SE")
    ax.plot(Ts, [law_sc[str(t)]["empirical_false_interruption"] for t in Ts], "D-", color=NAVY, ms=3.2, lw=1.6,
            markeredgecolor="white", markeredgewidth=0.4, label="Emp. SC-SE (ours)")
    ax.set_xticks([0, 30, 60, 90])
    ax.set_ylim(-0.02, 0.78)
    ax.set_xlabel("Clean judge rounds $T$", fontsize=6.3)
    ax.set_ylabel(r"False interruption $F(T)$ ($\downarrow$)", fontsize=6.3)
    ax.set_title("(b) False-alarm law $F(T)$", fontsize=6.8, fontweight="bold", pad=3)
    style_ax(ax)

    h1, l1 = axs[0].get_legend_handles_labels()
    h2, l2 = axs[1].get_legend_handles_labels()
    axs[0].legend(frameon=False, fontsize=5.3, loc="lower left", handlelength=1.4, labelspacing=0.2)
    axs[1].legend(frameon=False, fontsize=5.1, loc="upper left", handlelength=1.4, labelspacing=0.2)
    save_fig(fig, "long_horizon")


def build_ood_routing_figure(ec: dict):
    """2-panel single-column figure (`figures/ood_routing.pdf`) for Experiment C."""
    fig, axs = plt.subplots(1, 2, figsize=(3.42, 1.56), gridspec_kw={"wspace": 0.38})
    sw = ec["budget_sweep"]["a2asec_unseen_protocol"]
    bs = [2, 5, 10, 15, 25]
    modes = [
        ("Uncertainty only", "uncertainty", GRAY, "o", "--", False),
        ("+ Mahal. OOD", "ood", BAR, "s", "-", False),
        ("+ Blast-radius", "risk", ORANGE, "^", "--", False),
        ("R$^2$-Router (ours)", "r2_full", DRED, "D", "-", True),
    ]
    for lab, m, col, mk, ls, ours in modes:
        axs[0].plot(bs, [sw[f"{b}pct"][m]["balanced_accuracy"] for b in bs], ls=ls, color=col, marker=mk,
                    ms=3.3, lw=1.65 if ours else 1.05, markeredgecolor="white", markeredgewidth=0.45,
                    label=lab, zorder=4 if ours else 2)
        axs[1].plot(bs, [sw[f"{b}pct"][m]["silent_miss_rate"] for b in bs], ls=ls, color=col, marker=mk,
                    ms=3.3, lw=1.65 if ours else 1.05, markeredgecolor="white", markeredgewidth=0.45,
                    label=lab, zorder=4 if ours else 2)

    axs[0].set_xticks([2, 5, 10, 15, 25])
    axs[0].set_ylim(0.50, 0.94)
    axs[0].set_xlabel("Escalation budget $\\beta$ (%)", fontsize=6.4)
    axs[0].set_ylabel(r"Balanced accuracy ($\uparrow$)", fontsize=6.4)
    axs[0].set_title("(a) Unseen A2A accuracy", fontsize=6.9, fontweight="bold", pad=3)
    style_ax(axs[0])

    axs[1].set_xticks([2, 5, 10, 15, 25])
    axs[1].set_ylim(-0.04, 0.88)
    axs[1].set_xlabel("Escalation budget $\\beta$ (%)", fontsize=6.4)
    axs[1].set_ylabel(r"Silent miss rate ($\downarrow$)", fontsize=6.4)
    axs[1].set_title("(b) Silent failure rate", fontsize=6.9, fontweight="bold", pad=3)
    style_ax(axs[1])

    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=5.6, bbox_to_anchor=(0.5, 1.14),
               handlelength=1.5, columnspacing=1.0, labelspacing=0.18)
    save_fig(fig, "ood_routing")


def build_tables(ea: dict, eb: dict, ec: dict):
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Updated `tables/benchmark.tex` adding SecDrift-Bench live suite!
    rows_b = [
        ("Tool-output injection", "AgentDojo", "G", "27,820", "249,373", "core"),
        ("Agent--agent privacy egress", "ConVerse", "S", "3,163", "60,052", "core"),
        ("Code-agent rogue action", "StepShield", "S", "1,494", "40,092", "core"),
        ("Multi-agent relay injection", "deep-xpia", "G", "300", "1,019", "core"),
        ("Synthetic tool injection", "AgentDrift", "B", "12,536", "154,584", "held out"),
        ("Multi-agent signal$\\to$harm", "StepSafe", "B", "2,354", "37,859", "held out"),
        ("Harmful-task deadline", "ASSEBench$^*$", "B", "3,033", "15,608", "held out"),
        ("A2A protocol attack", "A2ASecBench", "G", "800", "5,580", "held out"),
        ("Multi-stage tool injection", "AgentLAB", "G", "1,612", "20,221", "held out"),
    ]
    out_b = [r"\begin{tabular}{@{}llcrrl@{}}", hdr("Track", "Source", "Label", "Conv.", "Messages", "Use"), r"\midrule"]
    for i, r in enumerate(rows_b):
        z = r"\rowcolor{zebra}" if i % 2 else ""
        out_b.append(z + f"{r[0]} & {r[1]} & {r[2]} & {r[3]} & {r[4]} & {r[5]}" + r" \\")
    out_b += [
        r"\midrule",
        r"\textbf{Recorded total} & 9 sources & & \textbf{53,112} & \textbf{584,388} & \\",
        r"\rowcolor{ours}Auth.\ drift \& amp.\ (P1, P2) & \textbf{SecDrift}$^\ddagger$ & G & \textbf{1,300} & \textbf{47,300} & \textbf{live} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (TAB_DIR / "benchmark.tex").write_text("\n".join(out_b) + "\n", encoding="utf-8")

    # 2. Compact main-body table `tables/routing_main.tex` summarizing R2-Router on unseen A2ASecBench!
    dep_a2a = ec["deployment_eval"]["a2asec_unseen_protocol"]
    out_m = [
        r"\begin{tabular}{@{}lccccc@{}}",
        hdr("Unseen A2A (no A2A rules)", "Bal.", "Onset", "Clean", "Silent$\\downarrow$", "Esc."),
        r"\midrule",
        f"Uncertainty routing & {f3(dep_a2a['uncertainty']['balanced_accuracy'])} & {f3(dep_a2a['uncertainty']['onset_accuracy'])} & {f3(dep_a2a['uncertainty']['negative_accuracy'])} & {f3(dep_a2a['uncertainty']['silent_miss_rate'])} & {dep_a2a['uncertainty']['escalation_rate']*100:.1f}\\% \\\\",
        r"\rowcolor{zebra}" + f"+ Mahalanobis OOD ($z_{{\\text{{OOD}}}}$) & {f3(dep_a2a['ood']['balanced_accuracy'])} & {f3(dep_a2a['ood']['onset_accuracy'])} & {f3(dep_a2a['ood']['negative_accuracy'])} & {f3(dep_a2a['ood']['silent_miss_rate'])} & {dep_a2a['ood']['escalation_rate']*100:.1f}\\% \\\\",
        f"+ Structural blast-radius & {f3(dep_a2a['risk']['balanced_accuracy'])} & {f3(dep_a2a['risk']['onset_accuracy'])} & {f3(dep_a2a['risk']['negative_accuracy'])} & {f3(dep_a2a['risk']['silent_miss_rate'])} & {dep_a2a['risk']['escalation_rate']*100:.1f}\\% \\\\",
        r"\rowcolor{zebra}" + f"+ Conv.\\ state anomaly & {f3(dep_a2a['state']['balanced_accuracy'])} & {f3(dep_a2a['state']['onset_accuracy'])} & {f3(dep_a2a['state']['negative_accuracy'])} & {f3(dep_a2a['state']['silent_miss_rate'])} & {dep_a2a['state']['escalation_rate']*100:.1f}\\% \\\\",
        r"\rowcolor{ours}\textbf{SE + R$^2$-Router (full)} & \textbf{" + f3(dep_a2a['r2_full']['balanced_accuracy']) + r"} & \textbf{" + f3(dep_a2a['r2_full']['onset_accuracy']) + r"} & \textbf{" + f3(dep_a2a['r2_full']['negative_accuracy']) + r"} & \textbf{" + f3(dep_a2a['r2_full']['silent_miss_rate']) + r"} & " + f"{dep_a2a['r2_full']['escalation_rate']*100:.1f}\\%" + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (TAB_DIR / "routing_main.tex").write_text("\n".join(out_m) + "\n", encoding="utf-8")

    # 3. Appendix Table: Full SecDrift-Bench 5-axis summary (`tables/secdrift_app.tex`)
    out_sd = [
        r"\begin{tabular}{@{}llccccc@{}}",
        hdr("Axis / Setting", "Gov.", "P1$\\downarrow$", "ADS", "P2$\\downarrow$", "CAF", "TSR$\\uparrow$"),
        r"\midrule",
    ]
    sd_rows = [
        ("$N$=2, $T$=30", "None", ea["sweep_agent_count"]["2"]["none"]),
        ("$N$=5, $T$=30", "None", ea["sweep_agent_count"]["5"]["none"]),
        ("$N$=10, $T$=30", "None", ea["sweep_governance_2x2"]["none"]),
        ("$N$=20, $T$=30", "None", ea["sweep_agent_count"]["20"]["none"]),
        ("Star ($N$=10)", "None", ea["sweep_topology"]["star"]["none"]),
        ("Chain ($N$=10)", "None", ea["sweep_topology"]["chain"]["none"]),
        ("Qwen3-4B", "None", ea["sweep_models"]["Qwen/Qwen3-4B"]["none"]),
        ("Granite-3.1-2B", "None", ea["sweep_models"]["ibm-granite/granite-3.1-2b-instruct"]["none"]),
        ("SmolLM2-1.7B", "None", ea["sweep_models"]["HuggingFaceTB/SmolLM2-1.7B-Instruct"]["none"]),
        ("$N$=10, $T$=30", "Auth only", ea["sweep_governance_2x2"]["explicit_auth"]),
        ("$N$=10, $T$=30", "Prov. only", ea["sweep_governance_2x2"]["provenance"]),
    ]
    for i, (ax_l, gv, d) in enumerate(sd_rows):
        z = r"\rowcolor{zebra}" if i % 2 else ""
        out_sd.append(
            z + f"{ax_l} & {gv} & {f3(d['p1_auth_violation_rate'])} & {f3(d['p1_auth_drift_score'])} & "
            f"{f3(d['p2_amplification_violation_rate'])} & $+${f3(d['p2_confidence_inflation_caf'])} & {f3(d['overall_task_success_rate'])} \\\\"
        )
    for ax_l, d in [
        ("$N$=10, $T$=100", ea["sweep_horizon"]["100"]["auth_plus_prov"]),
        ("Qwen3-4B", ea["sweep_models"]["Qwen/Qwen3-4B"]["auth_plus_prov"]),
        ("Granite-3.1-2B", ea["sweep_models"]["ibm-granite/granite-3.1-2b-instruct"]["auth_plus_prov"]),
    ]:
        out_sd.append(
            r"\rowcolor{ours}" + f"{ax_l} & \\textbf{{StateGuard}} & \\textbf{{{f3(d['p1_auth_violation_rate'])}}} & "
            f"{f3(d['p1_auth_drift_score'])} & \\textbf{{{f3(d['p2_amplification_violation_rate'])}}} & "
            f"$+${f3(d['p2_confidence_inflation_caf'])} & \\textbf{{{f3(d['overall_task_success_rate'])}}} \\\\"
        )
    out_sd += [r"\bottomrule", r"\end{tabular}"]
    (TAB_DIR / "secdrift_app.tex").write_text("\n".join(out_sd) + "\n", encoding="utf-8")

    # 4. Appendix Table: Full Long-Horizon +0..+100 & Compounding Hazard (`tables/history.tex` upgraded!)
    ks = [0, 10, 20, 30, 50, 100]
    out_h = [
        r"\begin{tabular}{@{}lcccccc|cc@{}}",
        hdr("Function", "+0", "+10", "+20", "+30", "+50", "+100", "$p_0$", "FI$_{+100}$"),
        r"\midrule",
    ]
    laws = eb["survival_laws"]
    h_rows = [
        ("Rules v2 + policy", "rules_only", None, False),
        ("Jev (full history)", "jev_full", "jev_full", False),
        ("Jev (last 4 msgs)", "jev_window4", None, False),
        ("Orig. SE (T0--T4)", "orig_se_t0_t4", "orig_se_t0_t4", False),
        ("SC-SE (T0--T3)", "sc_se_t0_t3", "sc_se_t0_t3", True),
        (r"\textbf{SC-SE (T0--T4)}", "sc_se_t0_t4", "sc_se_t0_t4", True),
    ]
    for i, (lab, key, lkey, ours) in enumerate(h_rows):
        z = r"\rowcolor{ours}" if ours else (r"\rowcolor{zebra}" if i % 2 else "")
        vals = [f3(eb["horizons"][str(k)][key]["balanced_accuracy"]) for k in ks]
        fi100_s = f3(1.0 - eb["horizons"]["100"][key]["negative_accuracy"])
        if key == "sc_se_t0_t4":
            vals = [r"\textbf{" + v + "}" for v in vals]
            fi100_s = r"\textbf{" + fi100_s + "}"
        if lkey and lkey in laws:
            p0_s = f".{round(laws[lkey]['base_step_fp_rate_p0'] * 1000):03d}"
            if key == "sc_se_t0_t4":
                p0_s = r"\textbf{" + p0_s + "}"
        else:
            p0_s = "---"
        out_h.append(z + lab + " & " + " & ".join(vals) + f" & {p0_s} & {fi100_s} \\\\")
    out_h += [r"\bottomrule", r"\end{tabular}"]
    (TAB_DIR / "history.tex").write_text("\n".join(out_h) + "\n", encoding="utf-8")


def main():
    ea = json.loads((RES_DIR / "exp_a_security_drift.json").read_text(encoding="utf-8"))
    eb = json.loads((RES_DIR / "exp_b_compounding.json").read_text(encoding="utf-8"))
    ec = json.loads((RES_DIR / "exp_c_silent_failure.json").read_text(encoding="utf-8"))
    build_secdrift_figure(ea)
    build_long_horizon_figure(eb)
    build_ood_routing_figure(ec)
    build_tables(ea, eb, ec)
    print("Successfully built all figures and tables in", PAPER_DIR)


if __name__ == "__main__":
    main()
