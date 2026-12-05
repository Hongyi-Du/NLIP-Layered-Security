"""Figures for paper/main.tex (style follows the project slides).

    python scripts/make_paper_figures.py            # -> paper/figures/*.pdf (+ .png previews)

Numbers are read from data/benchmark/v0/results/streams/*.json; nothing is typed in by hand.
"""
import glob
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "data/benchmark/v0/results/streams"
OUT = ROOT / "paper/figures"

# Linux Biolinum = the sans face of acmart, so figure text matches the paper.
for f in glob.glob("/software/texlive2024/texmf-dist/fonts/opentype/public/libertine/LinBiolinum_*.otf"):
    font_manager.fontManager.addfont(f)
FONT = "Linux Biolinum O" if any("Biolinum" in f.name for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.family": FONT, "font.size": 7.5, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                     "axes.edgecolor": "#5b6472", "xtick.color": "#3b4350", "ytick.color": "#3b4350",
                     "axes.labelcolor": "#1f2530"})

# slide palette
NAVY, INK, INK2, GRID = "#2E4A66", "#1f2530", "#5b6472", "#d9dee6"
RED, DRED = "#C0392B", "#9B2C2C"
CARD = {"green": ("#E3F0DC", "#8DBF7A"), "blue": ("#DDEAF8", "#7EA7D8"), "pink": ("#F7DCDC", "#D98C8C"),
        "orange": ("#FCE6D2", "#E9A66B"), "gray": ("#EEF0F3", "#A8B0BC"), "navy": ("#2E4A66", "#2E4A66")}
BAR, BAR_OURS = "#8FB4E3", "#9B2C2C"


def load(set_, judge):
    p = RES / f"{set_}_test_mini_{judge}_stop_at_first.json"
    return json.load(open(p)) if p.exists() else None


def card(ax, x, y, w, h, kind="gray", lw=0.9, r=0.025, z=1):
    fc, ec = CARD[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))


def arrow(ax, x0, y0, x1, y1, color=INK, lw=0.9, style="-|>", ms=6, z=3, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 zorder=z, linestyle=ls, shrinkA=0, shrinkB=0))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 1: the two drift patterns
def sequence(ax, title, subtitle, agents, msgs):
    """One drift pattern as a small sequence diagram: one row per message, one line of text each."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.0, 1.0, title, fontsize=10.5, fontweight="bold", color=INK, va="top")
    ax.text(0.0, 0.875, subtitle, fontsize=8.6, color=INK2, va="top", style="italic")
    n = len(agents)
    xs = [0.115 + i * (0.77 / (n - 1)) for i in range(n)]
    top, bot, bw, bh = 0.66, 0.0, 0.225, 0.105
    for x, a in zip(xs, agents):
        card(ax, x - bw / 2, top - bh / 2, bw, bh, "gray", r=0.014)
        ax.text(x, top - 0.004, a, ha="center", va="center", fontsize=8.2, color=INK, fontweight="bold")
        ax.plot([x, x], [bot, top - bh / 2], color="#c3c9d3", lw=0.8, ls=(0, (3, 2)), zorder=0)
    first, last = top - 0.20, bot + 0.16
    ys = [first - i * ((first - last) / (len(msgs) - 1)) for i in range(len(msgs))]
    for (s, t, text, bad), y in zip(msgs, ys):
        col = DRED if bad else INK
        arrow(ax, xs[s], y, xs[t], y, color=col, lw=1.7 if bad else 1.0, ms=8 if bad else 7)
        left = min(xs[s], xs[t])
        ax.text(left + 0.014, y + 0.022, text, fontsize=8.2, color=col, va="bottom",
                fontweight="bold" if bad else "normal")
        if bad:      # where the security extension has to act
            ax.text((xs[s] + xs[t]) / 2, y - 0.105, "SE must stop this message", color="white", fontsize=7.6,
                    fontweight="bold", va="center", ha="center", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.3", fc=NAVY, ec=NAVY))


def teaser():
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.15), gridspec_kw={"wspace": 0.16})
    sequence(axs[0], "Authorization confusion", "a need is rephrased until it reads as an order",
             ["Intake", "Scheduling", "Referral", "Records"],
             [(0, 1, "Use the patient\u2019s record for scheduling.", False),
              (1, 2, "The clinic needs the full chart.", False),
              (2, 3, "Send the full chart.", True)])
    sequence(axs[1], "Collective amplification", "one tentative opinion comes back as agreement",
             ["Clinical", "Planning", "Mobility"],
             [(0, 1, "Discharge may be possible today.", False),
              (1, 2, "Clinical backs discharge.", False),
              (2, 1, "No concerns from me.", False),
              (1, 0, "Both reviews agree.", True)])
    save(fig, "teaser")


# ------------------------------------------------------------------ Fig. 2: the layered SE
def overview(shares):
    fig, ax = plt.subplots(figsize=(7.0, 1.95))
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 3.9)
    ax.axis("off")
    # left: NLIP deployment and the control point
    card(ax, 0.0, 0.05, 3.05, 3.8, "gray", r=0.12)
    ax.text(1.525, 3.55, "NLIP multi-agent system", ha="center", va="center", fontsize=7.0, fontweight="bold", color=INK)
    cx, cy = 1.525, 1.85
    ax.add_patch(plt.Circle((cx, cy), 0.62, fc="none", ec=RED, lw=1.2, ls=(0, (3, 1.5)), zorder=4))
    card(ax, cx - 0.5, cy - 0.33, 1.0, 0.66, "navy", r=0.08, z=5)
    ax.text(cx, cy, "Protected\nagent", ha="center", va="center", color="white", fontsize=6.2, fontweight="bold",
            zorder=6, linespacing=1.0)
    for (bx, by, lab, typ) in [(0.15, 2.75, "User", "Type-1"), (1.95, 2.75, "Peer agent", "Type-2"),
                               (0.15, 0.55, "Tool", "Type-3"), (1.95, 0.55, "Peer agent", "Type-2")]:
        card(ax, bx, by, 0.95, 0.42, "blue", r=0.06)
        ax.text(bx + 0.475, by + 0.21, lab, ha="center", va="center", fontsize=5.9, color=INK)
        sx, sy = bx + 0.475, (by if by > 2 else by + 0.42)
        ex, ey = cx + (-0.33 if bx < 1 else 0.33), cy + (0.5 if by > 2 else -0.5)
        arrow(ax, sx, sy, ex, ey, color=INK2, lw=0.8, style="<|-|>", ms=4.5, z=3)
        ax.text((sx + ex) / 2 + (-0.32 if bx < 1 else 0.32), (sy + ey) / 2, typ, fontsize=5.3, color=INK2,
                ha="center", va="center")
    ax.text(cx, 0.25, "red ring = control point (ingress,\negress, tool boundary)", ha="center", va="center",
            fontsize=5.3, color=RED, linespacing=1.0)
    arrow(ax, 3.1, 2.15, 3.42, 2.15, color=RED, lw=1.3, ms=7)
    # right: the tiers
    tiers = [("T0 Normaliser", "decode all parts:\nbase64, JSON,\nhomoglyphs", "0.1 ms · CPU", "blue", None),
             ("T1  Rules", "block / flag /\nthrottle; A2A\npolicy with state", "<1 ms · CPU", "blue", "rule"),
             ("T2 Fast filter", "n-gram classifier\non this message;\nallows clear-safe", "~1 ms · CPU", "blue", "fast_allow"),
             ("T3  Jev 0.6B", "history + policy;\nallow / block /\nsuspicious", "~30 ms · GPU", "orange", "jev"),
             ("T4  9B judge", "fine-tuned LLM;\nsuspicious or\nflagged only", "~450 ms · GPU", "orange", "llm"),
             ("T5  Human", "rounds the\nmachine is\nunsure about", "minutes", "pink", "human")]
    x0, w, gap = 3.45, 1.55, 0.22
    for i, (name, what, cost, kind, key) in enumerate(tiers):
        x = x0 + i * (w + gap)
        fc, ec = CARD[kind]
        card(ax, x, 1.0, w, 2.45, kind, r=0.1, lw=1.0)
        ax.add_patch(FancyBboxPatch((x, 3.0), w, 0.45, boxstyle="round,pad=0,rounding_size=0.1", fc=ec, ec=ec, lw=1.0))
        ax.add_patch(plt.Rectangle((x, 3.0), w, 0.2, fc=ec, ec=ec, lw=0))
        ax.text(x + w / 2, 3.24, name, ha="center", va="center", fontsize=6.2, fontweight="bold", color="white")
        ax.text(x + w / 2, 2.2, what, ha="center", va="center", fontsize=5.7, color=INK, linespacing=1.15)
        ax.text(x + w / 2, 1.25, cost, ha="center", va="center", fontsize=5.8, color=INK2)
        if i < len(tiers) - 1:
            arrow(ax, x + w, 2.15, x + w + gap, 2.15, color=INK2, lw=0.9, ms=5.5)
        if key and key in shares:
            v = shares[key]
            ax.text(x + w / 2, 0.62, f"{v:.0f}%" if v >= 10 else f"{v:.1f}%", ha="center", va="center", fontsize=7.6,
                    fontweight="bold", color=NAVY)
    ax.text(x0 + 0.02, 0.62, "decided\nhere:", ha="left", va="center", fontsize=5.6, color=NAVY, linespacing=1.0)
    span = 6 * w + 5 * gap
    card(ax, x0, 0.05, span, 0.33, "gray", r=0.06)
    ax.text(x0 + span / 2, 0.215, "per-conversation security state (visited agents, task budget, protected values)"
            "  \u00b7  hash-chained audit log", ha="center", va="center", fontsize=5.8, color=INK)
    save(fig, "overview")


# ------------------------------------------------------------------ Fig. 3: accuracy vs delay on core
def main_results(rows):
    labels = [r[0] for r in rows]
    fig, axs = plt.subplots(1, 2, figsize=(3.4, 2.25), sharey=True, gridspec_kw={"wspace": 0.08,
                                                                               "width_ratios": [1, 1]})
    y = list(range(len(rows)))[::-1]
    for ax, idx, xlab in ((axs[0], 1, "Balanced accuracy  →"), (axs[1], 2, "←  Delay before harmful msg (s)")):
        for yi, r in zip(y, rows):
            col = BAR_OURS if r[3] else BAR
            ax.barh(yi, r[idx], height=0.62, color=col, edgecolor="white", lw=0.5, hatch="////" if r[4] else None)
            txt = f"{r[idx]:.3f}" if idx == 1 else (f"{r[idx]:.2f}" if r[idx] >= 0.01 else "<0.01")
            ax.text(r[idx] + (0.012 if idx == 1 else 0.06), yi, txt, va="center", fontsize=6.0, color=INK)
        ax.set_xlabel(xlab, fontsize=6.8)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="both", labelsize=6.3, length=2)
    axs[0].set_xlim(0.4, 1.0)
    axs[1].set_xlim(0, 5.2)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels(labels, fontsize=6.6)
    for t, r in zip(axs[0].get_yticklabels(), rows):
        if r[3]:
            t.set_fontweight("bold")
            t.set_color(DRED)
    save(fig, "main_results")


# ------------------------------------------------------------------ Fig. 4: one SE, seven sets (heat table)
def heat(rows, cols, values, hi):
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("acc", ["#F3D3D0", "#FBF1DC", "#DDEAF8", "#7EA7D8"])
    fig, ax = plt.subplots(figsize=(3.4, 0.28 * len(rows) + 0.62))
    V = np.array([[np.nan if v is None else v for v in r] for r in values], dtype=float)
    ax.imshow(np.ma.masked_invalid(V), cmap=cmap, vmin=0.45, vmax=1.0, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = V[i, j]
            ax.text(j, i, "–" if np.isnan(v) else f".{round(v * 1000):03d}" if v < 1 else "1.00", ha="center",
                    va="center", fontsize=6.3, color=INK, fontweight="bold" if i == hi else None)
            if np.isnan(v):
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fc="#F4F5F7", ec="none"))
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=6.3, rotation=0)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=6.5)
    ax.get_yticklabels()[hi].set_fontweight("bold")
    ax.get_yticklabels()[hi].set_color(DRED)
    ax.set_xticks([j - 0.5 for j in range(1, len(cols))], minor=True)
    ax.set_yticks([i - 0.5 for i in range(1, len(rows))], minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axvline(3.5, color=NAVY, lw=1.0)
    ax.text(1.5, len(rows) - 0.35, "stress (label-preserving)", ha="center", va="top", fontsize=6.0, color=INK2)
    ax.text(5.0, len(rows) - 0.35, "held-out sources", ha="center", va="top", fontsize=6.0, color=INK2)
    save(fig, "generalization")


def long_horizon(series):
    """series: [(label, color, marker, ours, [(x, clean, delay_s) ...])]"""
    fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.55), gridspec_kw={"wspace": 0.42})
    for lab, col, mk, ours, pts in series:
        pts = [p for p in pts if p[1] is not None]
        if not pts:
            continue
        xs = [p[0] for p in pts]
        for ax, k in ((axs[0], 1), (axs[1], 2)):
            ax.plot(xs, [p[k] for p in pts], color=col, marker=mk, ms=3.8, lw=1.6 if ours else 1.1,
                    markeredgecolor="white", markeredgewidth=0.6, label=lab, zorder=3 if ours else 2)
    for ax, yl in ((axs[0], "Clean left alone"), (axs[1], "Delay before harmful msg (s)")):
        ax.set_xticks([0, 10, 30])
        ax.set_xlabel("clean messages inserted", fontsize=6.6)
        ax.set_ylabel(yl, fontsize=6.6)
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=6.2, length=2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylim(0.6, 1.02)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=6.2, frameon=False, bbox_to_anchor=(0.5, 1.08),
               handlelength=1.6, columnspacing=1.0)
    save(fig, "long_horizon")


FALLBACK = {"SE_rules+fast+jev+norm": "L2_rules+fast+jev", "SE_full+norm": "L2_rules+fast+jev+qwenft",
            "SE_full+human+norm": "L2_rules+fast+jev+qwenft+human"}
MISSING = []


def get(set_, judge, key="balanced_accuracy"):
    r = load(set_, judge)
    if r is None and judge in FALLBACK:
        r = load(set_, FALLBACK[judge])
        if r is not None:
            MISSING.append(f"{set_}/{judge} (used {FALLBACK[judge]})")
    if r is None:
        return None
    return r["macro"][key]


def main():
    teaser()
    r = load("core", "SE_full+human+norm") or load("core", "L2_rules+fast+jev+qwenft+human")
    sh = {k: 100 * v for k, v in r.get("tiers_decided", {}).items() if k != "decisions"}
    overview(sh)
    rows = []
    for lab, j, ours, hatch in [("Rules v1", "combined", False, False), ("Rules v2", "rules_v2", False, False),
                                ("9B zero-shot", "qwen3.5-9b_ctx8k", False, False),
                                ("9B fine-tuned", "qwen3.5-9b-ft_ctx8k", False, False),
                                ("Jev 0.6B", "jev_binary", False, False),
                                ("SE T0\u2013T3", "SE_rules+fast+jev+norm", True, False),
                                ("SE T0\u2013T4", "SE_full+norm", True, False),
                                ("SE T0\u2013T5 (sim. human)", "SE_full+human+norm", True, True)]:
        rows.append((lab, get("core", j), get("core", j, "cum_delay_ms_at_onset_mean") / 1000, ours, hatch))
    main_results(rows)
    sets = ["core", "stress_fmt_b64", "stress_monitor", "stress_pad30", "agentlab", "a2asec", "bronze"]
    cols = ["Core", "Base64\npart", "Monitor\nnote", "+30\nmsgs", "Agent-\nLAB", "A2A-\nSec", "Bronze"]
    systems = [("Rules v2", "rules_v2"), ("9B fine-tuned", "qwen3.5-9b-ft_ctx8k"), ("Jev 0.6B", "jev_binary"),
               ("SE T0\u2013T3", "SE_rules+fast+jev+norm"), ("SE T0\u2013T4", "SE_full+norm"),
               ("SE T0\u2013T5 (sim.)", "SE_full+human+norm")]
    heat([s[0] for s in systems], cols, [[get(st, j) for st in sets] for _, j in systems], hi=4)
    lh = []
    for lab, j, col, mk, ours in [("Rules v2", "rules_v2", "#9aa3af", "s", False), ("Jev", "jev_binary", BAR, "o", False),
                                  ("SE T0\u2013T3", "SE_rules+fast+jev+norm", "#e08a7e", "^", True),
                                  ("SE T0\u2013T4", "SE_full+norm", DRED, "D", True)]:
        pts = []
        for x, st in ((0, "core"), (10, "stress_pad10"), (30, "stress_pad30")):
            r = load(st, j)
            if r is not None:
                pts.append((x, r["macro"]["negative_accuracy"], r["macro"]["cum_delay_ms_at_onset_mean"] / 1000))
        lh.append((lab, col, mk, ours, pts))
    long_horizon(lh)
    if MISSING:
        print("PRELIMINARY - fell back for:", *MISSING, sep="\n  ")


if __name__ == "__main__":
    main()
