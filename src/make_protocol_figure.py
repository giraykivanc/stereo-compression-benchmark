"""Benchmark protocol schematic -> paper/figures/fig_protocol.{pdf,png}.

Same visual language as make_paper_assets.py: serif text, muted ink, method marker
shapes as in Figs. 1-2 (pruning = circle, INT8 = star, KD = diamond).

    python -m src.make_protocol_figure
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, MUTED, EDGE = "#1f1f1e", "#6b6a64", "#9a988f"
ACCENT = "#2a78d6"  # categorical slot 1 — marks the baseline/teacher


def box(ax, x, y, w, h, title, lines=(), accent=False, marker=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                linewidth=1.6 if accent else 0.9,
                                edgecolor=ACCENT if accent else EDGE,
                                facecolor=(0.165, 0.47, 0.84, 0.10) if accent else "none"))
    tx = x + 1.6 + (3.2 if marker else 0)
    if marker:
        ax.plot(x + 2.9, y + h - 2.6, marker=marker, markersize=9 if marker == "*" else 5.5,
                color=MUTED, markeredgecolor=INK, markeredgewidth=0.5, linestyle="none")
    ax.text(tx, y + h - 2.6, title, fontsize=8, fontweight="bold", color=INK, va="center")
    for i, line in enumerate(lines):
        ax.text(x + 1.6, y + h - 6.0 - 3.1 * i, line, fontsize=7, color=MUTED, va="center")


def arrow(ax, xy0, xy1, dashed=False):
    ax.annotate("", xy=xy1, xytext=xy0,
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.9, mutation_scale=8,
                                linestyle=(0, (3, 2)) if dashed else "-",
                                shrinkA=0, shrinkB=0))


def main():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.2, 3.05))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 43)
    ax.axis("off")

    ax.text(1, 41.5, "3 networks: AnyNet (35K)  ·  StereoNet-X (400K)  ·  MSNet2D (2.35M)"
            "      repeated runs: 5 seeds (AnyNet, StereoNet-X), 3 (MSNet2D)",
            fontsize=7, color=MUTED, va="center")

    # 1) pretraining  2) baseline
    box(ax, 1, 15.5, 17, 15, "SceneFlow", ["synthetic", "pretraining,", "21,818 pairs"])
    box(ax, 22, 15.5, 19, 15, "KITTI 2015", ["fine-tuned on 160", "scenes = baseline", "and KD teacher"], accent=True)
    arrow(ax, (18, 23), (22, 23))

    # 3) compression families
    rows = {"prune": 30.0, "int8": 17.5, "kd": 5.0}
    h = 10.0
    box(ax, 45.5, rows["prune"], 28, h, "L1 pruning", ["r = 0.3, 0.5, 0.7 + recovery"], marker="o")
    box(ax, 45.5, rows["int8"], 28, h, "INT8 quantization", ["PTQ and QAT"], marker="*")
    box(ax, 45.5, rows["kd"], 28, h, "Distillation (KD)", ["~4× smaller student"], marker="D")
    for y in rows.values():
        arrow(ax, (41, 23), (45.5, y + h / 2))
    # KD student gets its own SceneFlow pretraining
    ax.plot([9.5, 9.5, 59.5], [15.5, 1.8, 1.8], color=MUTED, lw=0.9, linestyle=(0, (3, 2)))
    arrow(ax, (59.5, 1.8), (59.5, rows["kd"]), dashed=True)
    ax.text(30, 2.9, "student pretraining", fontsize=6.5, color=MUTED, ha="center", va="center")

    # 4) evaluation domains (every model, baselines included)
    ax.add_patch(FancyBboxPatch((78, 4.5), 21.5, 34, boxstyle="round,pad=0,rounding_size=1.2",
                                linewidth=0.9, edgecolor=EDGE, facecolor="#f2f1ec"))
    ax.text(88.75, 36.3, "every model on", fontsize=7, color=MUTED, ha="center", va="center")
    box(ax, 79.5, 25.5, 18.5, 8, "KITTI-val", ["in-domain"])
    box(ax, 79.5, 16.0, 18.5, 8, "ETH3D", ["zero-shot"])
    box(ax, 79.5, 6.5, 18.5, 8, "Middlebury", ["zero-shot"])
    for y in rows.values():
        arrow(ax, (73.5, y + h / 2), (78, y + h / 2))
    ax.text(88.75, 2.4, r"$\bar G$,  $\Delta\bar G$,  $\rho$", fontsize=8, color=INK, ha="center", va="center")

    out = Path("paper/figures")
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_protocol.{ext}", dpi=300, bbox_inches="tight")
    print("wrote paper/figures/fig_protocol.{pdf,png}")


if __name__ == "__main__":
    main()
