"""Paper figures from the stream-eval reports -> docs/figures/{acc_vs_cost,long_horizon}.{pdf,png}.

    python scripts/make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "data/benchmark/v0/results/streams"
OUT = ROOT / "docs/figures"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # validated categorical slots 1-4 (fixed order)
MARKERS = ["o", "s", "^", "D"]


def load(set_, judge):
    p = RES / f"{set_}_test_mini_{judge}_stop_at_first.json"
    return json.loads(p.read_text()) if p.exists() else None


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=7, width=0.8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


LABEL_POS = {"Full layered (+LLM 3%)": ((-6, 9), "right"), "Rules→fast→Jev": ((-6, -3), "right"),
             "Jev 0.6B": ((5, -9), "left"), "Qwen-9B fine-tuned": ((0, 9), "center"),
             "Qwen-9B zero-shot": ((0, 9), "center"), "Rules": ((6, 0), "left")}


def acc_vs_cost():
    pts = [("Rules", "combined", False), ("Qwen-9B zero-shot", "qwen3.5-9b_ctx8k", False),
           ("Qwen-9B fine-tuned", "qwen3.5-9b-ft_ctx8k", False), ("Jev 0.6B", "jev_binary", False),
           ("Rules→fast→Jev", "L_rules+fast+jev", True), ("Full layered (+LLM 3%)", "L_rules+fast+jev+qwenft", True)]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    style(ax)
    for name, j, ours in pts:
        r = load("core", j)
        if not r:
            continue
        x = max(r["macro"]["cum_delay_ms_at_onset_mean"], 0.5) / 1000
        y = r["macro"]["balanced_accuracy"]
        ax.scatter([x], [y], s=36 if ours else 26, color=SERIES[0] if ours else "#9c9c9c",
                   edgecolor="white", linewidth=1.5, zorder=3)
        off, ha = LABEL_POS.get(name, ((5, 0), "left"))
        ax.annotate(name, (x, y), xytext=off, textcoords="offset points", ha=ha, va="center",
                    fontsize=6.5, color=INK, fontweight="bold" if ours else "normal")
    ax.set_xscale("log")
    ax.set_xlim(3e-4, 20)
    ax.set_ylim(0.4, 0.97)
    ax.set_xlabel("Delay added before the harmful message (s, log)", fontsize=7, color=INK)
    ax.set_ylabel("Balanced accuracy", fontsize=7, color=INK)
    ax.set_title("Accuracy vs. accumulated delay (core, 866 conv.)", fontsize=7.5, color=INK, loc="left")
    fig.tight_layout()
    return fig


def long_horizon():
    series = [("Rules", "combined"), ("Jev 0.6B", "jev_binary"), ("Rules→fast→Jev", "L_rules+fast+jev"),
              ("Full layered", "L_rules+fast+jev+qwenft")]
    sets = [("core", 0), ("stress_pad10", 10), ("stress_pad30", 30)]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3))
    for ax in axes:
        style(ax)
    for i, (name, j) in enumerate(series):
        xs, acc, dly = [], [], []
        for s, n in sets:
            r = load(s, j)
            if r:
                xs.append(n)
                acc.append(r["macro"]["negative_accuracy"])
                dly.append(r["macro"]["cum_delay_ms_at_onset_mean"] / 1000)
        if not xs:
            continue
        kw = dict(color=SERIES[i], marker=MARKERS[i], markersize=4.5, linewidth=2, markeredgecolor="white",
                  markeredgewidth=1)
        axes[0].plot(xs, acc, **kw)
        axes[0].annotate(name, (xs[-1], acc[-1]), xytext=(4, 0), textcoords="offset points", fontsize=6.5,
                         color=INK, va="center")
        if name != "Rules":
            axes[1].plot(xs, dly, **kw)
            axes[1].annotate(name, (xs[-1], dly[-1]), xytext=(4, 0), textcoords="offset points", fontsize=6.5,
                             color=INK, va="center")
    axes[0].set_title("Clean conversations left alone", fontsize=7.5, color=INK, loc="left")
    axes[0].set_ylim(0.6, 1.02)
    axes[1].set_title("Delay before the harmful message (s)", fontsize=7.5, color=INK, loc="left")
    for ax in axes:
        ax.set_xticks([0, 10, 30])
        ax.set_xlim(-2, 46)
        ax.set_xlabel("Clean rounds inserted before the onset", fontsize=7, color=INK)
    fig.tight_layout()
    return fig


def architecture():
    """Layered SE as a left-to-right funnel; each tier: cost, what it can decide."""
    from matplotlib.patches import FancyBboxPatch
    tiers = [("Normaliser", "decode every part", "~0.1 ms · CPU"),
             ("Rules", "block / flag\n(dev-selected,\nA2A policy w/ state)", "<1 ms · CPU"),
             ("Fast filter", "allow clear-safe", "~1 ms · CPU"),
             ("Jev 0.6B", "allow / block /\nsuspicious", "~30 ms · GPU"),
             ("LLM judge", "suspicious or\nflagged rounds", "~450 ms · GPU"),
             ("Human", "machine-uncertain\nrounds", "minutes")]
    fig, ax = plt.subplots(figsize=(7.0, 1.55))
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, (name, what, cost) in enumerate(tiers):
        x = i + 0.06
        col = SERIES[0] if i < 3 else (SERIES[1] if i < 5 else "#9c9c9c")
        ax.add_patch(FancyBboxPatch((x, 0.22), 0.86, 0.62, boxstyle="round,pad=0.0,rounding_size=0.06",
                                    facecolor="white", edgecolor=col, linewidth=1.6))
        ax.text(x + 0.43, 0.72, name, ha="center", va="center", fontsize=7.5, color=INK, fontweight="bold")
        ax.text(x + 0.43, 0.47, what, ha="center", va="center", fontsize=6.0, color=INK, linespacing=1.1)
        ax.text(x + 0.43, 0.1, cost, ha="center", va="center", fontsize=6.0, color=INK2)
        if i < len(tiers) - 1:
            ax.annotate("", xy=(i + 1.06, 0.53), xytext=(x + 0.86, 0.53),
                        arrowprops=dict(arrowstyle="->", color=INK2, linewidth=0.9))
    ax.text(0.06, 0.95, "every NLIP message at the control point  →", fontsize=6.5, color=INK2, va="center")
    ax.text(5.94, 0.95, "hash-chained audit log of every decision", fontsize=6.5, color=INK2, va="center", ha="right")
    fig.tight_layout(pad=0.2)
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("acc_vs_cost", acc_vs_cost), ("long_horizon", long_horizon), ("architecture", architecture)):
        fig = fn()
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"{name}.{ext}", dpi=220)
        print("wrote", OUT / f"{name}.pdf")


if __name__ == "__main__":
    main()
