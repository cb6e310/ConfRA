#!/usr/bin/env python3
"""Render the 3:1 budget comparison figure from a summary.json produced by summarize.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif", "serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

FILL_OURS, EDGE_OURS = "#927DB4", "#76668F"
FILL_PAIR, EDGE_PAIR = "#B2655B", "#8E534C"
C_LINE, C_TEXT = "#8E72AA", "#6E568E"

BUDGETS = [0.25, 0.5, 0.75, 1.0]
DS_LABELS = [("zuco1", "(a) ZuCo 1.0"), ("zuco2", "(b) ZuCo 2.0")]


def draw_bars(ax, cell_list, is_left: bool) -> None:
    x = np.arange(len(BUDGETS), dtype=float)
    offset, width = 0.145, 0.26
    ours_m = np.array([c["Ours (Full)"]["r1"][0] for c in cell_list])
    ours_sd = np.array([c["Ours (Full)"]["r1"][1] for c in cell_list])
    pw_m = np.array([c["Ours (Pairwise only)"]["r1"][0] for c in cell_list])
    pw_sd = np.array([c["Ours (Pairwise only)"]["r1"][1] for c in cell_list])

    ax.set_xlim(-0.56, len(BUDGETS) - 1 + 0.56)
    ax.set_ylim(4.0, 26.0)
    ax.set_yticks([5, 10, 15, 20])
    ax.set_xticks(x)
    ax.set_xticklabels(["25%", "50%", "75%", "100%"], fontsize=12.3)
    ax.tick_params(axis="x", width=0.8, length=3.2, color="#000000")
    ax.tick_params(axis="y", labelsize=12.0, width=0.8, length=3.2, color="#000000")
    ax.grid(axis="y", color="#e8e8e8", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

    ax.bar(x - offset, pw_m, yerr=pw_sd, color=FILL_PAIR, edgecolor=EDGE_PAIR,
           width=width, linewidth=0.75, zorder=3, capsize=2.2,
           error_kw=dict(elinewidth=0.75, capthick=0.75, ecolor="#555555", zorder=4))
    ax.bar(x + offset, ours_m, yerr=ours_sd, color=FILL_OURS, edgecolor=EDGE_OURS,
           width=width, linewidth=0.75, zorder=3, capsize=2.2,
           error_kw=dict(elinewidth=0.75, capthick=0.75, ecolor="#555555", zorder=4))

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_linewidth(0.9)
        ax.spines[spine].set_color("#000000")

    for i in range(len(BUDGETS)):
        left_inner = x[i] - offset + width / 2
        right_inner = x[i] + offset - width / 2
        ax.fill_between([left_inner, right_inner], pw_m[i], ours_m[i],
                        color=C_LINE, alpha=0.16, linewidth=0, zorder=4)
        ax.plot([left_inner, right_inner], [pw_m[i], pw_m[i]],
                color=C_TEXT, linewidth=0.8, linestyle=(0, (2.0, 1.8)), zorder=5)

    ax.set_xlabel("Pair budget", fontsize=17.7, labelpad=3.5)
    if is_left:
        ax.set_ylabel("R@1 (%)", fontsize=17.7, labelpad=3)


def draw_delta(ax, cell_list, show_x: bool) -> None:
    x = np.arange(len(BUDGETS), dtype=float)
    f_seeds = np.array([c["Ours (Full)"]["r1_seeds"] for c in cell_list], dtype=float)
    p_seeds = np.array([c["Ours (Pairwise only)"]["r1_seeds"] for c in cell_list], dtype=float)
    d_rel = (f_seeds - p_seeds) / p_seeds * 100.0
    m = d_rel.mean(axis=1)
    sd = d_rel.std(axis=1, ddof=1)
    ci = 2.093 * sd / np.sqrt(d_rel.shape[1])

    ax.axhline(0.0, color="#999999", linewidth=0.85, linestyle=(0, (2.5, 2.2)), zorder=1)
    ax.fill_between(x, m - ci, m + ci, color=C_LINE, alpha=0.14, linewidth=0, zorder=2)
    ax.plot(x, m, color=C_LINE, linewidth=1.5, marker="o", markersize=3.8,
            markerfacecolor="white", markeredgecolor=C_LINE, markeredgewidth=1.2, zorder=5)
    ax.errorbar(x, m, yerr=ci, fmt="none", ecolor=C_LINE, elinewidth=0.85,
                capthick=0.85, capsize=2.4, alpha=0.85, zorder=4)

    ax.set_xlim(len(BUDGETS) - 1 + 0.56, -0.56)
    ax.set_ylim(-5.0, 55.0)
    ax.set_yticks([0, 15, 30, 45])
    ax.set_xticks(x)
    if show_x:
        ax.set_xticklabels(["25%", "50%", "75%", "100%"], fontsize=11.5)
        ax.set_xlabel("Pair budget", fontsize=16.9, labelpad=3)
        ax.tick_params(axis="x", width=0.75, length=3.2, color="#000000")
    else:
        ax.tick_params(axis="x", length=0, labelbottom=False)
    ax.tick_params(axis="y", labelsize=11.2, width=0.75, length=3.2, color="#000000")

    ax.grid(axis="y", color="#ececec", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_linewidth(0.85)
        ax.spines[spine].set_color("#000000")

    for i, v in enumerate(m):
        ax.text(x[i], m[i] + ci[i] + 1.4, f"{v:.1f}",
                ha="center", va="baseline", fontsize=10.6, fontweight="normal", color=C_TEXT, zorder=6)
    ax.set_ylabel("Gain (%)", fontsize=14.0, labelpad=3)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--summary", default="outputs/summary.json")
    p.add_argument("--out-dir", default="outputs/figures")
    args = p.parse_args()

    data = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    res = data["results"]
    w, h = 600.0, 200.0
    fig = plt.figure(figsize=(w / 72, h / 72), dpi=600, facecolor="white")

    b_bot, b_h, b_w = 40.0 / h, 114.0 / h, 150.0 / w
    ax_b1 = fig.add_axes([38.0 / w, b_bot, b_w, b_h])
    ax_b2 = fig.add_axes([214.0 / w, b_bot, b_w, b_h])
    ax_b1.text(0.5, 1.0 + 6.0 / 114.0, "(a) ZuCo 1.0", transform=ax_b1.transAxes,
               ha="center", va="baseline", fontsize=18.8, fontweight="normal", color="#000000")
    ax_b2.text(0.5, 1.0 + 6.0 / 114.0, "(b) ZuCo 2.0", transform=ax_b2.transAxes,
               ha="center", va="baseline", fontsize=18.8, fontweight="normal", color="#000000")

    d_left, d_w = 418.0 / w, 166.0 / w
    ax_d1 = fig.add_axes([d_left, 110.0 / h, d_w, 44.0 / h])
    ax_d2 = fig.add_axes([d_left, 40.0 / h, d_w, 45.0 / h])
    ax_d1.text(0.5, 1.0 + 6.0 / 44.0, "(c) ZuCo 1.0 Δ", transform=ax_d1.transAxes,
               ha="center", va="baseline", fontsize=16.4, fontweight="normal", color="#000000")
    ax_d2.text(0.5, 1.0 + 5.0 / 45.0, "(d) ZuCo 2.0 Δ", transform=ax_d2.transAxes,
               ha="center", va="baseline", fontsize=16.4, fontweight="normal", color="#000000")

    for ds, axb, axd, is_l, show_x in (("zuco1", ax_b1, ax_d1, True, False), ("zuco2", ax_b2, ax_d2, False, True)):
        cells = [res[ds][f"{f:g}"] for f in BUDGETS]
        draw_bars(axb, cells, is_l)
        draw_delta(axd, cells, show_x)

    handles = [
        Patch(facecolor=FILL_PAIR, edgecolor=EDGE_PAIR, linewidth=0.8),
        Patch(facecolor=FILL_OURS, edgecolor=EDGE_OURS, linewidth=0.8),
    ]
    ax_b1.legend(handles, ["Ours (Pairwise only)", "Ours (Full)"],
                 loc="upper left", bbox_to_anchor=(0.01, 0.99), ncol=1, frameon=False,
                 fontsize=14.3, handlelength=1.1, handleheight=0.72, handletextpad=0.45,
                 labelspacing=0.25, borderaxespad=0.2, borderpad=0.1, labelcolor="#1A1A1A")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / "budget_comparison"
    fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.png/.pdf/.svg")


if __name__ == "__main__":
    main()
