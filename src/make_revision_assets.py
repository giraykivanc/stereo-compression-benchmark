"""Revised paper tables and figures, generated from experiments/per_scene.csv (5 seeds).

Primary protocol (experiments/revision_prereg.md): D1 on all valid pixels for KITTI-val,
ETH3D and Middlebury (quarter resolution), mean over images; gap shifts paired within
seed. Bootstrap intervals are read from experiments/revision_stats.csv, so run
`python -m src.analyze_revision` first.

Writes paper/tables/{main,mechanism,ptq}.tex and paper/figures/fig_{tradeoff,signature}.pdf.

    python -m src.make_revision_assets
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from scipy import stats

from src.analyze_revision import cell_arrays, per_seed, scene_table
from src.make_paper_assets import COLOR, GRID, INK, LABEL, MUTED, NETS

FIG, TAB = Path("paper/figures"), Path("paper/tables")
RES = pd.read_csv("experiments/results.csv")
D = scene_table("all", "mid_q")
ST = pd.read_csv("experiments/revision_stats.csv")

CFG_LABEL = {"baseline": "Baseline", "prune30": "Pruning $r{=}0.3$", "prune50": "Pruning $r{=}0.5$",
             "prune70": "Pruning $r{=}0.7$", "ptq-w8a8": "INT8 PTQ", "int8-qat": "INT8 QAT",
             "distill": "KD", "ft40": "FT-40 (control)", "ft150": "FT-150 (control)",
             "kd-l0": "KD-$\\lambda_0$ (control)", "ptq-w8a8-pct": "W8A8, percentile, signed",
             "ptq-w8a8-pct-u": "W8A8, percentile, unsigned",
             "ptq-w6a8": "W6A8", "ptq-w4a8": "W4A8"}
CONTROL = {"int8-qat": "ft40", "prune30": "ft150", "prune50": "ft150", "prune70": "ft150", "distill": "kd-l0"}
FAMILY = {"prune30": "prune", "prune50": "prune", "prune70": "prune", "ptq-w8a8": "int8", "int8-qat": "int8",
          "distill": "distill", "ft40": "control", "ft150": "control", "kd-l0": "control"}
MARK = {"prune": "o", "int8": "*", "distill": "D", "control": "s"}


# ---------------------------------------------------------------- data
def dataset_means(m, cfg):
    """seed -> {dataset: mean D1}"""
    x = D[(D.model == m) & (D.cfg == cfg)]
    return {s: g.groupby("dataset").d1.mean().to_dict() for s, g in x.groupby("seed")}


def seed_shifts(m, cfg, scale="add"):
    arr = cell_arrays(D, m, cfg, "d1")
    if not arr:
        return {}, np.empty((0, 3))
    return arr, per_seed(arr, "d1", scale)


def tci(x):
    if len(x) < 2:
        return np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
    return np.mean(x) - h, np.mean(x) + h


def sizes(m):
    """storage (MiB) per configuration, from the seed-0 evaluation records."""
    r = RES[(RES.model == m) & (RES.dataset == "kitti_val")].drop_duplicates("tag", keep="last").set_index("tag")
    s32, s8 = r.loc["baseline", "size_mb"], r.loc["int8-qat", "size_mb"]
    q = (s32 - s8) / 3                      # quantized-weight bytes at INT8
    out = {"baseline": s32, "int8-qat": s8, "ptq-w8a8": s8, "ptq-w8a8-pct": s8, "ptq-w8a8-pct-u": s8,
           "ptq-w6a8": q * 6 / 8 + (s8 - q), "ptq-w4a8": q * 4 / 8 + (s8 - q),
           "ft40": s32, "ft150": s32}
    for t in ("prune30", "prune50", "prune70", "distill"):
        out[t] = r.loc[t, "size_mb"]
    out["kd-l0"] = out["distill"]
    return out


def fmt(v, nd=2):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    return f"{v:.{nd}f}".replace("-", "$-$")


def fmt_ci(lo, hi, nd=2):
    if np.isnan(lo):
        return ""
    return f"\\,[{fmt(lo, nd)}, {fmt(hi, nd)}]"


def seed0_gap(m):
    """Generalization gap of the first-seed baseline (reference of the single-run rows)."""
    x = D[(D.model == m) & (D.cfg == "baseline") & (D.seed == 0)].groupby("dataset").d1.mean()
    return (x["eth3d"] + x["mid"]) / 2 - x["kitti_val"]


# ---------------------------------------------------------------- tables
def table_main():
    cfgs = ["baseline", "prune30", "prune50", "prune70", "ptq-w8a8", "int8-qat", "distill"]
    lines = []
    for m in NETS:
        sz = sizes(m)
        lines.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{LABEL[m]}}}}} \\\\")
        for c in cfgs:
            dm = dataset_means(m, c)
            if not dm:
                continue
            k = np.mean([v["kitti_val"] for v in dm.values()])
            e = np.mean([v["eth3d"] for v in dm.values()])
            mi = np.mean([v["mid"] for v in dm.values()])
            g = (e + mi) / 2 - k
            if c == "baseline":
                sh = ""
            else:
                _, ps = seed_shifts(m, c)
                lo, hi = tci(ps[:, 2])
                sh = fmt(ps[:, 2].mean()) + fmt_ci(lo, hi)
            ratio = sz["baseline"] / sz[c]
            lines.append(f"\\quad {CFG_LABEL[c]} & {len(dm)} & {ratio:.1f}$\\times$ & {fmt(k)} & {fmt(e)} & "
                         f"{fmt(mi)} & {fmt(g)} & {sh} \\\\")
        lines.append("\\addlinespace")
    body = "\n".join(lines[:-1])
    g0 = seed0_gap("mobilestereonet2d")
    tex = rf"""\begin{{table*}}[t]
\centering
\caption{{Accuracy of every configuration (D1 error in \%, all valid pixels; mean over $n$ seeds).
Storage is the compression ratio of the stored model. $\bar G$ is the generalization gap
(Eq.~\ref{{eq:gap}}) and $\Delta\bar G$ its shift relative to the baseline of the same seed, with
95\% $t$-interval over seeds; single runs have no interval and are paired with the first-seed
baseline (MSNet2D: $\bar G = {g0:.2f}$, against the three-seed mean shown).}}
\label{{tab:main}}
\small
\begin{{adjustbox}}{{max width=\linewidth}}
\begin{{tabular}}{{@{{}}lrrrrrrl@{{}}}}
\toprule
Configuration & $n$ & Storage & KITTI-val & ETH3D & Middlebury & $\bar G$ & $\Delta\bar G$ [95\% CI] \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table*}}
"""
    (TAB / "main.tex").write_text(tex, encoding="utf-8")


def paired_vs_control(m, c):
    ctl = CONTROL.get(c)
    if not ctl:
        return None
    a, pa = seed_shifts(m, c)
    b, pb = seed_shifts(m, ctl)
    x, y = dict(zip(a, pa[:, 2])), dict(zip(b, pb[:, 2]))
    k = sorted(set(x) & set(y))
    if len(k) < 3:
        return None
    diff = np.array([x[i] - y[i] for i in k])
    return diff.mean(), stats.ttest_1samp(diff, 0).pvalue


def table_mechanism():
    cfgs = ["ptq-w8a8", "int8-qat", "ft40", "prune30", "prune50", "prune70", "ft150", "distill", "kd-l0"]
    lines = []
    for m in ("anynet", "stereonet"):
        lines.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{LABEL[m]}}}}} \\\\")
        for c in cfgs:
            _, ps = seed_shifts(m, c)
            _, pr = seed_shifts(m, c, "log")
            if len(ps) == 0:
                continue
            din, dout, sh = ps[:, 0].mean(), ps[:, 1].mean(), ps[:, 2].mean()
            rho = dout / din if din > 0.3 else np.nan
            lo, hi = tci(ps[:, 2])
            rl, rh = tci(pr[:, 2])
            pv = paired_vs_control(m, c)
            pvs = "" if pv is None else f"{fmt(pv[0])} ({'$<$0.001' if pv[1] < 0.001 else f'{pv[1]:.3f}'})"
            lines.append(f"\\quad {CFG_LABEL[c]} & {fmt(din)} & {fmt(dout)} & {fmt(rho, 1)} & "
                         f"{fmt(sh)}{fmt_ci(lo, hi)} & {fmt(pr[:, 2].mean())}{fmt_ci(rl, rh)} & {pvs} \\\\")
        lines.append("\\addlinespace")
    body = "\n".join(lines[:-1])
    tex = rf"""\begin{{table*}}[t]
\centering
\caption{{Decomposition of the gap shift for the two networks with five seeds. $\delta_{{\mathrm{{in}}}}$
and $\delta_{{\mathrm{{out}}}}$ are the increases of the in-domain and mean out-of-domain D1 error
(points), $\rho$ the ratio of their seed means (omitted when $\delta_{{\mathrm{{in}}}}<0.3$, where a ratio
to a near-zero denominator is unstable), $\Delta\bar G$ the
absolute and $\Delta\bar G_{{\mathrm{{rel}}}}$ the relative gap shift (Eq.~\ref{{eq:relgap}}), each with
95\% $t$-interval. The last column is the mean paired difference of $\Delta\bar G$ to the method's
recipe control (Sect.~\ref{{sec:controls}}), with the $p$-value of a paired $t$-test.}}
\label{{tab:mechanism}}
\small
\begin{{adjustbox}}{{max width=\linewidth}}
\begin{{tabular}}{{@{{}}lrrrlll@{{}}}}
\toprule
Configuration & $\delta_{{\mathrm{{in}}}}$ & $\delta_{{\mathrm{{out}}}}$ & $\rho$ & $\Delta\bar G$ [95\% CI] &
$\Delta\bar G_{{\mathrm{{rel}}}}$ [95\% CI] & vs.\ control ($p$) \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table*}}
"""
    (TAB / "mechanism.tex").write_text(tex, encoding="utf-8")


def table_ptq():
    cfgs = ["ptq-w8a8", "ptq-w8a8-pct", "ptq-w8a8-pct-u", "ptq-w6a8", "ptq-w4a8"]
    lines = []
    for m in NETS:
        sz = sizes(m)
        lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{LABEL[m]}}}}} \\\\")
        for c in cfgs:
            dm = dataset_means(m, c)
            if not dm:
                continue
            _, ps = seed_shifts(m, c)
            _, pr = seed_shifts(m, c, "log")
            lo, hi = tci(ps[:, 2])
            lab = "W8A8, max (main)" if c == "ptq-w8a8" else CFG_LABEL[c]
            lines.append(f"\\quad {lab} & {len(ps)} & {sz['baseline'] / sz[c]:.1f}$\\times$ & "
                         f"{fmt(ps[:, 0].mean())} & {fmt(ps[:, 2].mean())}{fmt_ci(lo, hi)} & "
                         f"{fmt(pr[:, 2].mean())} \\\\")
        lines.append("\\addlinespace")
    body = "\n".join(lines[:-1])
    tex = rf"""\begin{{table}}[t]
\centering
\caption{{Post-training quantization variants: calibration method and weight bit-width.
$\delta_{{\mathrm{{in}}}}$ is the in-domain D1 increase, $\Delta\bar G$ and $\Delta\bar G_{{\mathrm{{rel}}}}$
the absolute and relative gap shifts (mean over $n$ seeds, 95\% $t$-interval). The unsigned
grid applies only to quantizer inputs that are non-negative during calibration: all of AnyNet's,
74\% of MSNet2D's, and none of StereoNet-X's, whose activations are LeakyReLU.}}
\label{{tab:ptq}}
\small
\begin{{adjustbox}}{{max width=\linewidth}}
\begin{{tabular}}{{@{{}}lrrrlr@{{}}}}
\toprule
Quantizer & $n$ & Storage & $\delta_{{\mathrm{{in}}}}$ & $\Delta\bar G$ [95\% CI] & $\Delta\bar G_{{\mathrm{{rel}}}}$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table}}
"""
    (TAB / "ptq.tex").write_text(tex, encoding="utf-8")


def table_robust():
    """Supplementary Table S1: mean gap shift under every evaluation protocol."""
    protos = [("D1", "all", "mid_q", "d1", "add"), ("D1 noc", "noc", "mid_q", "d1", "add"),
              ("D1, Mid.\\ half", "all", "mid_h", "d1", "add"), ("bad-1.0 / bad-2.0", "all", "mid_h", "bad", "add"),
              ("EPE", "all", "mid_q", "epe", "add"), ("Relative", "all", "mid_q", "d1", "log")]
    tabs = {(mask, mid): scene_table(mask, mid) for _, mask, mid, _, _ in protos}
    cfgs = ["ptq-w8a8", "int8-qat", "prune30", "prune50", "prune70", "distill"]
    lines = []
    for m in NETS:
        lines.append(f"\\multicolumn{{{len(protos) + 2}}}{{@{{}}l}}{{\\textit{{{LABEL[m]}}}}} \\\\")
        for c in cfgs:
            row, n = [], 0
            for _, mask, mid, metric, scale in protos:
                arr = cell_arrays(tabs[(mask, mid)], m, c, metric)
                if not arr:
                    row.append("--")
                    continue
                v = per_seed(arr, metric, scale)[:, 2]
                n = max(n, len(v))
                row.append(fmt(v.mean(), 2))
            lines.append(f"\\quad {CFG_LABEL[c]} & {n} & " + " & ".join(row) + " \\\\")
        lines.append("\\addlinespace")
    body = "\n".join(lines[:-1])
    head = " & ".join(p[0] for p in protos)
    tex = rf"""\begin{{table}}[h]
\centering
\caption{{Mean gap shift under alternative evaluation protocols (mean over $n$ seeds). D1: main
protocol (all valid pixels, Middlebury quarter resolution). D1 noc: non-occluded pixels only. D1, Mid.\
half: Middlebury at half resolution. bad-1.0 / bad-2.0: the thresholds customary for each zero-shot
dataset (bad-1.0 on ETH3D, bad-2.0 on half-resolution Middlebury; D1 on KITTI). EPE: end-point error in
pixels. Relative: $\Delta\bar G_{{\mathrm{{rel}}}}$ of Eq.~(4) in the main paper.}}
\label{{tab:robust}}
\small
\begin{{tabular}}{{@{{}}lr{"r" * len(protos)}@{{}}}}
\toprule
Configuration & $n$ & {head} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    (TAB / "robust.tex").write_text(tex, encoding="utf-8")


# ---------------------------------------------------------------- figures
def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=7.5)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_tradeoff():
    """In-domain cost vs storage compression: what in-domain validation shows."""
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for m in NETS:
        sz = sizes(m)
        for fam, cfgs in (("prune", ["prune30", "prune50", "prune70"]), ("int8", ["ptq-w8a8", "int8-qat"]),
                          ("distill", ["distill"])):
            for c in cfgs:
                _, ps = seed_shifts(m, c)
                if len(ps) == 0:
                    continue
                x = sz["baseline"] / sz[c]
                y = ps[:, 0].mean()
                lo, hi = tci(ps[:, 0])
                if not np.isnan(lo):
                    ax.plot([x, x], [lo, hi], color=COLOR[m], linewidth=1, alpha=0.6)
                filled = c != "ptq-w8a8"
                ax.plot(x, y, MARK[fam], color=COLOR[m], markersize=8 if fam == "int8" else 5.5,
                        markerfacecolor=COLOR[m] if filled else "white", markeredgecolor=COLOR[m],
                        markeredgewidth=0.9, linestyle="none", zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(1.4, 7.5)
    ax.set_xticks([1.5, 2, 3, 4, 6])
    ax.set_xticklabels(["1.5", "2", "3", "4", "6"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("Storage compression ($\\times$)", fontsize=8, color=INK)
    ax.set_ylabel("In-domain damage $\\delta_{\\mathrm{in}}$ (D1 points)", fontsize=8, color=INK)
    style(ax)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COLOR[m], marker="s", linestyle="none", markersize=5, label=LABEL[m]) for m in NETS]
    h += [Line2D([], [], color=MUTED, marker=MARK[f], linestyle="none", markersize=6 if f != "int8" else 8,
                 markerfacecolor=MUTED, label=l) for f, l in (("prune", "Pruning"), ("int8", "INT8 (open: PTQ)"),
                                                              ("distill", "KD"))]
    ax.legend(handles=h, fontsize=6.5, frameon=False, loc="upper left", ncol=2, handletextpad=0.3, columnspacing=0.8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_tradeoff.{ext}", dpi=300)
    plt.close(fig)


def fig_signature():
    """Gap shift per configuration on the absolute and the relative scale; seed points + 95% CI."""
    groups = [("int8", ["ptq-w8a8", "int8-qat", "ft40"]),
              ("prune", ["prune30", "prune50", "prune70", "ft150"]),
              ("distill", ["distill", "kd-l0"])]
    xt = {"ptq-w8a8": "PTQ", "int8-qat": "QAT", "ft40": "FT-40", "prune30": "0.3", "prune50": "0.5",
          "prune70": "0.7", "ft150": "FT-150", "distill": "KD", "kd-l0": "KD-$\\lambda_0$"}
    order, pos, x = [], {}, 0.0
    for _, cs in groups:
        for c in cs:
            pos[c] = x
            order.append(c)
            x += 1.3
        x += 0.5
    off = {"anynet": -0.22, "stereonet": 0.0, "mobilestereonet2d": 0.22}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, scale, ylab in ((axes[0], "add", "Gap shift $\\Delta\\bar G$ (D1 points)"),
                            (axes[1], "log", "Relative gap shift $\\Delta\\bar G_{\\mathrm{rel}}$")):
        for m in NETS:
            for c in order:
                _, ps = seed_shifts(m, c, scale)
                if len(ps) == 0:
                    continue
                v = ps[:, 2]
                xx = pos[c] + off[m]
                fam = FAMILY[c]
                ctrl = fam == "control" or c == "kd-l0"
                if len(v) > 1:
                    ax.scatter(np.full(len(v), xx), v, s=5, color=COLOR[m], alpha=0.35, linewidths=0, zorder=2)
                    lo, hi = tci(v)
                    ax.plot([xx, xx], [lo, hi], color=COLOR[m], linewidth=1.2, zorder=3)
                ax.plot(xx, v.mean(), MARK[fam], color=COLOR[m], markersize=7 if fam == "int8" else 4.5,
                        markerfacecolor="white" if ctrl or len(v) == 1 else COLOR[m], markeredgecolor=COLOR[m],
                        markeredgewidth=0.9, linestyle="none", zorder=4)
        ax.axhline(0, color=MUTED, linewidth=0.8, linestyle="--", zorder=1)
        ax.set_xticks([pos[c] for c in order])
        ax.set_xticklabels([xt[c] for c in order], fontsize=6.3, rotation=0)
        ax.set_ylabel(ylab, fontsize=8, color=INK)
        style(ax)
        for name, cs in (("INT8", groups[0][1]), ("Pruning", groups[1][1]), ("Distillation", groups[2][1])):
            ax.text(np.mean([pos[c] for c in cs]), -0.2, name, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7.5, color=INK)
    lim = axes[0].get_ylim()
    axes[0].set_ylim(min(lim[0], -4.5), max(lim[1], 6))
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COLOR[m], marker="s", linestyle="none", markersize=5, label=LABEL[m]) for m in NETS]
    fig.legend(handles=h, fontsize=7, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_signature.{ext}", dpi=300)
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42, "mathtext.fontset": "dejavuserif"})
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    table_main()
    table_mechanism()
    table_ptq()
    table_robust()
    fig_tradeoff()
    fig_signature()
    print("wrote tables main/mechanism/ptq and figures fig_tradeoff/fig_signature")


if __name__ == "__main__":
    main()
