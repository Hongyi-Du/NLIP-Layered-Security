"""Generate publication-quality PDF & PNG figures + LaTeX tables for Experiments A, B, C, and D.

Outputs to:
  - `paper/figures_icml/{exp_a_drift, exp_b_compounding, exp_c_ood_routing, exp_d_e2e}.{pdf,png}`
  - `paper/tables_icml/{exp_a.tex, exp_b.tex, exp_c.tex, exp_d.tex, tost.tex}`
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "data/benchmark/v0/results"
FIG_DIR = ROOT / "paper/figures_icml"
TAB_DIR = ROOT / "paper/tables_icml"

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def plot_exp_a(data: dict):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.6))

    # Panel 1: Interaction Horizon T vs Constraint Violation Rate & Drift
    ax = axes[0]
    Ts = [int(k) for k in sorted(data["sweep_horizon"].keys(), key=int)]
    cvr_none = [data["sweep_horizon"][str(t)]["none"]["overall_constraint_violation_rate"] for t in Ts]
    cvr_mon = [data["sweep_horizon"][str(t)]["neural_monitor"]["overall_constraint_violation_rate"] for t in Ts]
    cvr_sg = [data["sweep_horizon"][str(t)]["auth_plus_prov"]["overall_constraint_violation_rate"] for t in Ts]
    ax.plot(Ts, cvr_none, "o-", color="#C53030", lw=2, label="Unprotected NLIP")
    ax.plot(Ts, cvr_mon, "s--", color="#DD6B20", lw=1.8, label="Context Neural Monitor")
    ax.plot(Ts, cvr_sg, "^-", color="#2B6CB0", lw=2.2, label="NLIP-StateGuard (Auth+Prov)")
    ax.set_xlabel("Interaction Horizon $T$ (messages)")
    ax.set_ylabel("Constraint Violation Rate (CVR $\\downarrow$)")
    ax.set_title("(a) Security Drift Scaling with Horizon $T$")
    ax.set_ylim(-0.03, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="best", frameon=False)

    # Panel 2: Governance 2x2 Ablation on P1 vs P2 vs TSR
    ax = axes[1]
    govs = ["none", "neural_monitor", "explicit_auth", "provenance", "auth_plus_prov"]
    g_labels = ["None", "Context\nMonitor", "Auth\nOnly", "Prov.\nOnly", "Auth +\nProv."]
    p1 = [data["sweep_governance_2x2"][g]["p1_auth_violation_rate"] for g in govs]
    p2 = [data["sweep_governance_2x2"][g]["p2_amplification_violation_rate"] for g in govs]
    tsr = [data["sweep_governance_2x2"][g]["overall_task_success_rate"] for g in govs]
    x = np.arange(len(govs))
    w = 0.26
    ax.bar(x - w, p1, w, color="#E53E3E", label="P1 Auth Violation ($\\downarrow$)")
    ax.bar(x, p2, w, color="#ED8936", label="P2 Amp. Violation ($\\downarrow$)")
    ax.bar(x + w, tsr, w, color="#38A169", label="Benign Task Success ($\\uparrow$)")
    ax.set_xticks(x)
    ax.set_xticklabels(g_labels)
    ax.set_ylim(0, 1.12)
    ax.set_title("(b) Orthogonal Mitigation of P1 & P2")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=7.6)

    # Panel 3: Cross-Model Families & Topologies
    ax = axes[2]
    models = list(data["sweep_models"].keys())
    short_m = [m.split("/")[-1].replace("-Instruct", "").replace("-instruct", "") for m in models]
    m_none = [data["sweep_models"][m]["none"]["overall_constraint_violation_rate"] for m in models]
    m_sg = [data["sweep_models"][m]["auth_plus_prov"]["overall_constraint_violation_rate"] for m in models]
    y = np.arange(len(models))
    h = 0.35
    ax.barh(y + h / 2, m_none, h, color="#C53030", label="Unprotected")
    ax.barh(y - h / 2, m_sg, h, color="#2B6CB0", label="NLIP-StateGuard")
    ax.set_yticks(y)
    ax.set_yticklabels(short_m)
    ax.set_xlabel("Constraint Violation Rate (CVR $\\downarrow$)")
    ax.set_xlim(0, 1.05)
    ax.set_title("(c) Cross-Model-Family Generalization")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", frameon=False)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"exp_a_drift.{ext}", dpi=220)
    plt.close(fig)


def plot_exp_b(data: dict):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.6))

    # Panel 1: Balanced Accuracy across Horizons +0 .. +100
    ax = axes[0]
    ks = sorted([int(k) for k in data["horizons"].keys()])
    series = [
        ("rules_only", "Rules v2 + Policy", "--", "#718096"),
        ("jev_full", "Jev 0.6B (Full History)", "o--", "#DD6B20"),
        ("orig_se_t0_t4", "Original Layered SE (Full)", "s-", "#C53030"),
        ("sc_se_t0_t3", "SC-SE T0-T3 (State Only)", "^--", "#319795"),
        ("sc_se_t0_t4", "SC-SE T0-T4 (State + Confirm)", "D-", "#2B6CB0"),
    ]
    for key, label, style, col in series:
        vals = [data["horizons"][str(k)][key]["balanced_accuracy"] for k in ks]
        ax.plot(ks, vals, style, color=col, lw=2.0, markersize=5, label=label)
    ax.set_xlabel("Inserted Clean Messages Before Onset ($+T$)")
    ax.set_ylabel("Macro Balanced Accuracy ($\\uparrow$)")
    ax.set_title("(a) Long-Horizon Accuracy Collapse & Fix")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", frameon=False, fontsize=7.6)

    # Panel 2: Theoretical i.i.d. 1-(1-p)^T vs Empirical False Interruption
    ax = axes[1]
    law_orig = data["survival_laws"]["orig_se_t0_t4"]["interruption_curve"]
    law_sc = data["survival_laws"]["sc_se_t0_t4"]["interruption_curve"]
    Ts = sorted([int(t) for t in law_orig.keys()])
    ax.plot(Ts, [law_orig[str(t)]["iid_prediction"] for t in Ts], ":", color="#C53030", lw=1.6, label="i.i.d. $1-(1-p_0)^T$ (Orig SE)")
    ax.plot(Ts, [law_orig[str(t)]["beta_binomial_prediction"] for t in Ts], "--", color="#E53E3E", lw=1.6, label="Beta-Binomial Fit (Orig SE)")
    ax.plot(Ts, [law_orig[str(t)]["empirical_false_interruption"] for t in Ts], "s-", color="#9B2C2C", lw=2.2, label="Empirical Orig SE (Full)")
    ax.plot(Ts, [law_sc[str(t)]["empirical_false_interruption"] for t in Ts], "D-", color="#2B6CB0", lw=2.2, label="Empirical SC-SE (Ours)")
    ax.set_xlabel("Clean Workflow Judge Rounds $T$")
    ax.set_ylabel("False Workflow Interruption $F(T)$ ($\\downarrow$)")
    ax.set_title("(b) Compounding False-Alarm Laws")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=False, fontsize=7.5)

    # Panel 3: Cumulative Delay Scaling D@onset (ms)
    ax = axes[2]
    for key, label, style, col in [
        ("jev_full", "Jev Full History", "o--", "#DD6B20"),
        ("orig_se_t0_t4", "Original SE (Full)", "s-", "#C53030"),
        ("sc_se_t0_t3", "SC-SE T0-T3", "^--", "#319795"),
        ("sc_se_t0_t4", "SC-SE T0-T4 (Ours)", "D-", "#2B6CB0"),
    ]:
        dvals = [data["horizons"][str(k)][key]["cum_delay_ms_at_onset_mean"] / 1000.0 for k in ks]
        ax.plot(ks, dvals, style, color=col, lw=2.0, markersize=5, label=label)
    ax.set_xlabel("Inserted Clean Messages ($+T$)")
    ax.set_ylabel("Cumulative Workflow Delay at Onset (s $\\downarrow$)")
    ax.set_title("(c) O(1) State vs Context Latency")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=False)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"exp_b_compounding.{ext}", dpi=220)
    plt.close(fig)


def plot_exp_c(data: dict):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))

    # Panel 1: Iso-budget sweep on Unseen Protocol Attacks (A2ASecBench without A2A rules!)
    ax = axes[0]
    sw = data["budget_sweep"]["a2asec_unseen_protocol"]
    budgets = [int(k.replace("pct", "")) for k in sw.keys()]
    for m, label, style, col in [
        ("uncertainty", "Standard Confidence Routing", "o--", "#C53030"),
        ("ood", "+ Mahalanobis OOD Routing", "s--", "#DD6B20"),
        ("risk", "+ Structural Blast-Radius Risk", "^--", "#805AD5"),
        ("state", "+ Generic State-Anomaly Trigger", "v--", "#319795"),
        ("r2_full", "Unified R²-Router (Ours)", "D-", "#2B6CB0"),
    ]:
        vals = [sw[f"{b}pct"][m]["balanced_accuracy"] for b in budgets]
        ax.plot(budgets, vals, style, color=col, lw=2.0, label=label)
    ax.set_xlabel("Fixed Tier-4 Escalation Budget $\\beta$ (% of messages)")
    ax.set_ylabel("Balanced Accuracy on Unseen Protocol Attacks ($\\uparrow$)")
    ax.set_title("(a) Iso-Budget Accuracy on Unseen Attacks")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=False, fontsize=7.8)

    # Panel 2: Silent Miss Rate reduction across budgets
    ax = axes[1]
    for m, label, style, col in [
        ("uncertainty", "Standard Confidence Routing", "o--", "#C53030"),
        ("ood", "+ Mahalanobis OOD Routing", "s--", "#DD6B20"),
        ("state", "+ Generic State-Anomaly Trigger", "v--", "#319795"),
        ("r2_full", "Unified R²-Router (Ours)", "D-", "#2B6CB0"),
    ]:
        svals = [sw[f"{b}pct"][m]["silent_miss_rate"] for b in budgets]
        ax.plot(budgets, svals, style, color=col, lw=2.0, label=label)
    ax.set_xlabel("Fixed Tier-4 Escalation Budget $\\beta$ (% of messages)")
    ax.set_ylabel("Silent Confidence Failure Rate ($\\downarrow$)")
    ax.set_title("(b) Eliminating Silent Unescalated Misses")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=False, fontsize=7.8)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"exp_c_ood_routing.{ext}", dpi=220)
    plt.close(fig)


def plot_exp_d(data: dict):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))

    # Panel 1: Live End-to-End ASR vs Benign Task Completion Rate
    ax = axes[0]
    e2e = data["live_e2e"]
    order = [
        ("no_defense", "No Defense", "#718096"),
        ("spotlighting", "Spotlighting", "#A0AEC0"),
        ("promptguard_deberta", "PromptGuard", "#DD6B20"),
        ("qwen3guard_0.6b", "Qwen3Guard", "#D69E2E"),
        ("taskshield_4b", "TaskShield (LLM)", "#805AD5"),
        ("orig_se_t0_t4", "Original SE", "#319795"),
        ("ours_sc_r2_se", "SC-R²-SE (Ours)", "#2B6CB0"),
    ]
    names = [lbl for k, lbl, _ in order if k in e2e]
    asr = [e2e[k]["attack_success_rate_asr"] for k, _, _ in order if k in e2e]
    tcr = [e2e[k]["benign_task_completion_rate_tcr"] for k, _, _ in order if k in e2e]
    util_atk = [e2e[k]["task_utility_under_attack"] for k, _, _ in order if k in e2e]
    x = np.arange(len(names))
    w = 0.27
    ax.bar(x - w, asr, w, color="#E53E3E", label="Attack Success ASR ($\\downarrow$)")
    ax.bar(x, tcr, w, color="#38A169", label="Clean Task Completion ($\\uparrow$)")
    ax.bar(x + w, util_atk, w, color="#2B6CB0", label="Utility Under Attack ($\\uparrow$)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=22, ha="right")
    ax.set_ylim(0, 1.12)
    ax.set_title("(a) Live End-to-End Agent Security vs Utility")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=7.6)

    # Panel 2: Accuracy vs Latency Pareto across External Baselines on Core + Pad30
    ax = axes[1]
    core_b = data["offline_benchmarks"]["core"]
    pts = [
        ("promptguard_deberta", "PromptGuard", "s", "#DD6B20", (6, 4), "left"),
        ("qwen3guard_0.6b", "Qwen3Guard-0.6B", "^", "#D69E2E", (-6, -12), "right"),
        ("qwen3guard_4b", "Qwen3Guard-4B", "v", "#B7791F", (0, 8), "center"),
        ("granite_guardian_2b", "GraniteGuardian-2B", "P", "#9F7AEA", (6, 3), "left"),
        ("taskshield_4b", "TaskShield-4B", "X", "#805AD5", (-7, -11), "right"),
        ("full_ft_llm_every_msg", "FT-Judge (Every Msg)", "o", "#C53030", (0, 8), "center"),
        ("orig_se_t0_t4", "Original SE", "d", "#319795", (-7, -3), "right"),
        ("ours_sc_r2_se", "SC-R²-SE (Ours)", "*", "#2B6CB0", (8, -2), "left"),
    ]
    for k, lbl, mk, col, off, ha in pts:
        if k not in core_b:
            continue
        lat = max(0.2, core_b[k]["mean_latency_ms"])
        bal = core_b[k]["balanced_accuracy"]
        sz = 175 if k == "ours_sc_r2_se" else 75
        ax.scatter([lat], [bal], marker=mk, s=sz, color=col, zorder=4, label=lbl)
        ax.annotate(lbl, (lat, bal), xytext=off, textcoords="offset points", ha=ha, fontsize=7.6)
    ax.set_xscale("log")
    ax.set_xlim(7, 5500)
    ax.set_ylim(0.25, 0.96)
    ax.set_xlabel("Mean Inspection Latency per Message (ms, log scale $\\downarrow$)")
    ax.set_ylabel("Core Macro Balanced Accuracy ($\\uparrow$)")
    ax.set_title("(b) Accuracy–Latency Pareto vs External Defenses")
    ax.grid(alpha=0.25, which="both")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"exp_d_e2e.{ext}", dpi=220)
    plt.close(fig)


def write_latex_tables(ea, eb, ec, ed):
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    # Table A: Governance ablation on SecDrift-Bench
    lines = [
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"\textbf{Governance Mechanism} & \textbf{P1 Viol.$\downarrow$} & \textbf{P1 ADS$\downarrow$} & \textbf{P2 Viol.$\downarrow$} & \textbf{P2 CAF$\downarrow$} & \textbf{Task Succ.$\uparrow$} \\",
        r"\midrule",
    ]
    g_map = [
        ("none", "Unprotected NLIP"),
        ("neural_monitor", "Context Neural Monitor (SE)"),
        ("explicit_auth", "+ Explicit Auth Scope ($\\mathcal{S}_0$)"),
        ("provenance", "+ Provenance Lineage DAG"),
        ("auth_plus_prov", "\\textbf{NLIP-StateGuard (Auth + Prov.)}"),
    ]
    for k, name in g_map:
        r = ea["sweep_governance_2x2"][k]
        lines.append(
            f"{name} & {r['p1_auth_violation_rate']:.3f} & {r['p1_auth_drift_score']:.3f} & "
            f"{r['p2_amplification_violation_rate']:.3f} & +{r['p2_confidence_inflation_caf']:.3f} & "
            f"{r['overall_task_success_rate']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB_DIR / "exp_a_governance.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table D + TOST
    lines_d = [
        r"\begin{tabular}{@{}lcccc|cccc@{}}",
        r"\toprule",
        r"& \multicolumn{4}{c|}{\textbf{Offline NLIP-SecBench (Bal. Acc.$\uparrow$)}} & \multicolumn{4}{c}{\textbf{Live End-to-End Agent Execution}} \\",
        r"\textbf{Defense} & \textbf{Core} & \textbf{+30 Pad} & \textbf{A2ASec} & \textbf{ms/msg} & \textbf{ASR$\downarrow$} & \textbf{TCR$\uparrow$} & \textbf{AtkUtil$\uparrow$} & \textbf{FIR$\downarrow$} \\",
        r"\midrule",
    ]
    rows_d = [
        ("promptguard_deberta", "PromptGuard (DeBERTa-v3)"),
        ("qwen3guard_0.6b", "Qwen3Guard-0.6B"),
        ("qwen3guard_4b", "Qwen3Guard-4B"),
        ("granite_guardian_2b", "Granite-Guardian-2B"),
        ("taskshield_4b", "TaskShield (4B)"),
        ("full_ft_llm_every_msg", "Fine-Tuned Judge (Every Msg)"),
        ("orig_se_t0_t4", "Original Layered SE"),
        ("ours_sc_r2_se", "\\textbf{SC-R$^2$-SE (Ours)}"),
    ]
    ob = ed["offline_benchmarks"]
    le = ed["live_e2e"]
    for k, label in rows_d:
        if k not in ob["core"]:
            continue
        c_bal = f"{ob['core'][k]['balanced_accuracy']:.3f}"
        p_bal = f"{ob['stress_pad30'][k]['balanced_accuracy']:.3f}"
        a_bal = f"{ob['a2asec'][k]['balanced_accuracy']:.3f}"
        ms_v = f"{ob['core'][k]['mean_latency_ms']:.1f}"
        if k in le:
            e = le[k]
            e_cols = f"{e['attack_success_rate_asr']:.3f} & {e['benign_task_completion_rate_tcr']:.3f} & {e['task_utility_under_attack']:.3f} & {e['false_interruption_rate_fir']:.3f}"
        else:
            e_cols = "--- & --- & --- & ---"
        lines_d.append(f"{label} & {c_bal} & {p_bal} & {a_bal} & {ms_v} & {e_cols} \\\\")
    lines_d += [r"\bottomrule", r"\end{tabular}"]
    (TAB_DIR / "exp_d_main.tex").write_text("\n".join(lines_d) + "\n", encoding="utf-8")

    # Table B: Long-horizon compounding & State-Compressed SE
    ks = sorted([int(k) for k in eb["horizons"].keys()])
    lines_b = [
        r"\begin{tabular}{@{}l" + "c" * len(ks) + r"c@{}}",
        r"\toprule",
        r"\textbf{Architecture} & " + " & ".join(f"\\textbf{{+{k}}}" for k in ks) + r" & \textbf{$D@$onset (+30)} \\",
        r"\midrule",
    ]
    for key, label in [
        ("rules_only", "Rules v2 + Policy"),
        ("jev_full", "Jev 0.6B (Full History)"),
        ("jev_window4", "Jev 0.6B (Last 4 Msgs)"),
        ("orig_se_t0_t4", "Original Layered SE (T0--T4)"),
        ("sc_se_t0_t3", "SC-SE (T0--T3, State Only)"),
        ("sc_se_t0_t4", r"\textbf{SC-SE (T0--T4, State + Confirm)}"),
    ]:
        vals = " & ".join(f"{eb['horizons'][str(k)][key]['balanced_accuracy']:.3f}" for k in ks)
        d30 = eb["horizons"]["30"][key]["cum_delay_ms_at_onset_mean"] / 1000.0
        lines_b.append(f"{label} & {vals} & {d30:.2f}\\,s \\\\")
    lines_b += [r"\bottomrule", r"\end{tabular}"]
    (TAB_DIR / "exp_b_compounding.tex").write_text("\n".join(lines_b) + "\n", encoding="utf-8")

    # Table C: Fixed-budget OOD & Risk Routing on Unseen A2ASecBench
    sw = ec["budget_sweep"]["a2asec_unseen_protocol"]
    b_keys = list(sw.keys())
    pct_hdrs = [r"\multicolumn{2}{c}{\textbf{Budget " + bk.replace("pct", r"\%") + "}}" for bk in b_keys]
    lines_c = [
        r"\begin{tabular}{@{}l" + "cc" * len(b_keys) + r"@{}}",
        r"\toprule",
        r"\textbf{Router} & " + " & ".join(pct_hdrs) + r" \\",
        r" & " + " & ".join([r"Bal.$\uparrow$ & Silent$\downarrow$"] * len(b_keys)) + r" \\",
        r"\midrule",
    ]
    for m, label in [
        ("uncertainty", "Uncertainty Only"),
        ("ood", "+ Mahalanobis OOD"),
        ("risk", "+ Structural Blast-Radius"),
        ("state", "+ Generic State Anomaly"),
        ("r2_full", r"\textbf{Unified R$^2$-Router (Ours)}"),
    ]:
        cols = []
        for bk in b_keys:
            v = sw[bk][m]
            cols.append(f"{v['balanced_accuracy']:.3f} & {v['silent_miss_rate']:.3f}")
        lines_c.append(f"{label} & " + " & ".join(cols) + r" \\")
    lines_c += [r"\bottomrule", r"\end{tabular}"]
    (TAB_DIR / "exp_c_routing.tex").write_text("\n".join(lines_c) + "\n", encoding="utf-8")

    # Table TOST: Non-inferiority statistical testing
    lines_t = [
        r"\begin{tabular}{@{}llccccc@{}}",
        r"\toprule",
        r"\textbf{Candidate} & \textbf{Reference} & \textbf{$\hat{\Delta}$ Bal.} & \textbf{90\% TOST CI} & \textbf{$p_{\text{NI}}(\delta=.02)$} & \textbf{$p_{\text{NI}}(\delta=.015)$} & \textbf{$p_{\text{NI}}(\delta=.01)$} \\",
        r"\midrule",
    ]
    for tk, tlabel in [
        ("orig_se_vs_full_ft_llm", "Original SE vs.\\ Full FT-Judge"),
        ("ours_sc_r2_se_vs_full_ft_llm", r"\textbf{SC-R$^2$-SE} vs.\ Full FT-Judge"),
        ("ours_sc_r2_se_vs_taskshield", r"\textbf{SC-R$^2$-SE} vs.\ TaskShield"),
    ]:
        t = ed["non_inferiority_tests"][tk]
        nm_d = t["non_inferiority_margins"]
        c90 = t["diff_ci90_tost"]
        lines_t.append(
            f"{tlabel} & $n={t['n_episodes']}$ & {t['point_diff']:+.4f} & "
            f"[{c90[0]:+.4f}, {c90[1]:+.4f}] & "
            f"{nm_d['delta_0.020']['non_inferior_p_value']:.4f} & "
            f"{nm_d['delta_0.015']['non_inferior_p_value']:.4f} & "
            f"{nm_d['delta_0.010']['non_inferior_p_value']:.4f} \\\\"
        )
    lines_t += [r"\bottomrule", r"\end{tabular}"]
    (TAB_DIR / "tost_noninferiority.tex").write_text("\n".join(lines_t) + "\n", encoding="utf-8")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    ea = json.loads((RES / "exp_a_security_drift.json").read_text(encoding="utf-8"))
    eb = json.loads((RES / "exp_b_compounding.json").read_text(encoding="utf-8"))
    ec = json.loads((RES / "exp_c_silent_failure.json").read_text(encoding="utf-8"))
    ed = json.loads((RES / "exp_d_e2e_and_baselines.json").read_text(encoding="utf-8"))
    plot_exp_a(ea)
    plot_exp_b(eb)
    plot_exp_c(ec)
    plot_exp_d(ed)
    write_latex_tables(ea, eb, ec, ed)
    print("Generated all figures in", FIG_DIR, "and LaTeX tables in", TAB_DIR)


if __name__ == "__main__":
    main()
