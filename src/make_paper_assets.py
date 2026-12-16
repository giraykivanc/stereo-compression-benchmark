"""Paper figures + LaTeX tables, generated from experiments/{results,efficiency}.csv.

No number in the manuscript is typed by hand — everything flows from here into
paper/figures/*.pdf and paper/tables/*.tex.

Seeds: the original runs are seed 0 (plain tags); repeat runs carry `_s1`, `_s2`
suffixes. Gap shifts are PAIRED within a seed (method_s vs baseline_s). Cells with
>1 seed report mean ± std; single-run cells (MSNet, prune30/70) report the value.

    python -m src.make_paper_assets
"""

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = pd.read_csv("experiments/results.csv")
EFF = pd.read_csv("experiments/efficiency.csv").drop_duplicates(["model", "tag"], keep="last")
FIG, TAB = Path("paper/figures"), Path("paper/tables")

NETS = ["anynet", "stereonet", "mobilestereonet2d"]
LABEL = {"anynet": "AnyNet", "stereonet": "StereoNet-X", "mobilestereonet2d": "MSNet2D"}
# categorical slots 1-3 (validated: CVD ΔE 9.2, normal 27.6); method = marker shape
COLOR = {"anynet": "#2a78d6", "stereonet": "#eb6834", "mobilestereonet2d": "#1baf7a"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"
MARK = {"prune": "o", "int8": "*", "distill": "D"}
METHOD_LABEL = {"prune": "L1 pruning", "int8": "INT8 quantization", "distill": "Knowledge distillation"}
DS = ["kitti_val", "eth3d", "middlebury"]


def int8_tag(net):
    return "int8-qat" if ((RES.model == net) & (RES.tag == "int8-qat")).any() else "int8-ptq"


def method_of(tag):
    return "prune" if tag.startswith("prune") else "int8" if tag.startswith("int8") else "distill"


# ---------------------------------------------------------------- data access
def cell(net, tag, seed=0):
    """D1/EPE per dataset + size for one (net, tag, seed); None if incomplete."""
    t = tag if seed == 0 else f"{tag}_s{seed}"
    r = RES[(RES.model == net) & (RES.tag == t)].drop_duplicates("dataset", keep="last")
    r = r.set_index("dataset")
    if not set(DS) <= set(r.index):
        return None
    d1 = {d: r.loc[d, "d1_all"] for d in DS}
    return dict(d1=d1, epe=r.loc["kitti_val", "epe"],
                gap=(d1["eth3d"] + d1["middlebury"]) / 2 - d1["kitti_val"],
                size=r.loc["kitti_val", "size_mb"], params=int(r.loc["kitti_val", "params"]))


def seeds(net, tag):
    """All seeds for which both this tag AND its paired baseline are complete."""
    out = []
    for s in (0, 1, 2):
        c, b = cell(net, tag, s), cell(net, "baseline", s)
        if c and b:
            out.append((s, c, b))
    return out


def stat(xs):
    xs = np.asarray(xs, float)
    return xs.mean(), (xs.std(ddof=1) if len(xs) > 1 else np.nan), len(xs)


def summary(net, tag):
    ss = seeds(net, tag)
    if not ss:
        return None
    _, c0, b0 = ss[0]
    return dict(
        n=len(ss),
        kitti=stat([c["d1"]["kitti_val"] for _, c, _ in ss]),
        eth3d=stat([c["d1"]["eth3d"] for _, c, _ in ss]),
        mid=stat([c["d1"]["middlebury"] for _, c, _ in ss]),
        epe=stat([c["epe"] for _, c, _ in ss]),
        gap=stat([c["gap"] for _, c, _ in ss]),
        shift=stat([c["gap"] - b["gap"] for _, c, b in ss]),
        size_ratio=b0["size"] / c0["size"], param_ratio=b0["params"] / c0["params"],
        size=c0["size"], params=c0["params"])


def eff(net, tag):
    e = EFF[(EFF.model == net) & (EFF.tag == ("baseline" if tag.startswith("int8") else tag))]
    return e.iloc[0] if len(e) else None


def method_tags(net):
    return ["prune30", "prune50", "prune70", int8_tag(net), "distill"]


# ---------------------------------------------------------------- figures
def style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)


def errbar(ax, x, m, sd, **kw):
    ax.errorbar(x, m, yerr=None if np.isnan(sd) else sd, capsize=2.5,
                elinewidth=1, ecolor=MUTED, linestyle="none", zorder=3, **kw)


def fig_tradeoff():
    """(a) storage compression vs in-domain error, (b) vs gap shift."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    for net in NETS:
        c = COLOR[net]
        base = summary(net, "baseline")
        if base is None:  # e.g. MSNet while its re-baseline runs
            continue
        for ax, key in zip(axes, ("kitti", "shift")):
            y0 = base["kitti"][0] if key == "kitti" else 0.0
            pr = [summary(net, t) for t in ("prune30", "prune50", "prune70")]
            pr = [p for p in pr if p]
            xs = [1.0] + [p["size_ratio"] for p in pr]
            ys = [y0] + [p[key][0] for p in pr]
            ax.plot(xs, ys, "-", color=c, linewidth=1.5, zorder=2)
            ax.plot(1.0, y0, "o", color="white", markeredgecolor=c, markersize=6, zorder=4)
            for p in pr:
                errbar(ax, p["size_ratio"], *p[key][:2], marker="o", color=c,
                       markersize=5.5, markeredgecolor=INK, markeredgewidth=0.5)
            for tag, mk, ms in ((int8_tag(net), "*", 11), ("distill", "D", 5.5)):
                s = summary(net, tag)
                if s:
                    errbar(ax, s["size_ratio"], *s[key][:2], marker=mk, color=c,
                           markersize=ms, markeredgecolor=INK, markeredgewidth=0.5)
    axes[0].set_ylabel("KITTI-val D1-all (%)", fontsize=9, color=INK)
    axes[1].set_ylabel(r"Gap shift  $\Delta\bar{G}$ (pts)", fontsize=9, color=INK)
    axes[1].axhline(0, color=MUTED, linewidth=0.8, linestyle="--", zorder=1)
    for ax, letter in zip(axes, "ab"):
        style(ax)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 3, 4, 6])
        ax.set_xticklabels(["1×", "2×", "3×", "4×", "6×"])
        ax.set_xlabel("Storage compression (baseline size / compressed size)", fontsize=8, color=INK)
        ax.set_title(f"({letter})", loc="left", fontsize=9, color=INK)
    # legend: networks by colour, methods by shape
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COLOR[n], linewidth=1.5, label=LABEL[n]) for n in NETS]
    h += [Line2D([], [], color=MUTED, marker=MARK[m], linestyle="none",
                 markersize=9 if m == "int8" else 5.5, markeredgecolor=INK,
                 markeredgewidth=0.5, label=METHOD_LABEL[m]) for m in MARK]
    fig.legend(handles=h, loc="lower center", ncol=6, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, -0.02), handletextpad=0.4, columnspacing=1.1)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def fig_signature():
    """Gap shift per method family: the three mechanism signatures."""
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    cols = [("prune", ["prune30", "prune50", "prune70"]), ("int8", None), ("distill", ["distill"])]
    off = {"anynet": -0.22, "stereonet": 0.0, "mobilestereonet2d": 0.22}
    for xi, (m, tags) in enumerate(cols):
        for net in NETS:
            ts = tags or [int8_tag(net)]
            for j, t in enumerate(ts):
                s = summary(net, t)
                if not s:
                    continue
                x = xi + off[net] + (j - (len(ts) - 1) / 2) * 0.06
                errbar(ax, x, *s["shift"][:2], marker=MARK[m], color=COLOR[net],
                       markersize=10 if m == "int8" else 5,
                       markeredgecolor=INK, markeredgewidth=0.5)
    ax.axhline(0, color=MUTED, linewidth=0.8, linestyle="--", zorder=1)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Pruning\n(30/50/70%)", "INT8", "KD"], fontsize=8)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel(r"Gap shift  $\Delta\bar{G}$ (pts)", fontsize=9, color=INK)
    style(ax)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=COLOR[n], marker="s", linestyle="none",
                              markersize=6, label=LABEL[n]) for n in NETS],
              fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- tables
def fmt(st, nd=2):
    m, sd, n = st
    v = f"{m:.{nd}f}"
    if v.startswith("-"):  # typographic minus, not a hyphen
        v = "$-$" + v[1:]
    return v if n < 2 else f"{v}$\\pm${sd:.{nd}f}"


def pretty_params(p):
    return f"{p/1e6:.2f}M" if p >= 1e6 else f"{p/1e3:.1f}K"


def tag_label(tag):
    if tag == "baseline":
        return "Baseline"
    if tag.startswith("prune"):
        return f"Prune {tag[5:]}\\%"
    if tag.startswith("int8"):
        return "INT8 " + ("QAT" if tag.endswith("qat") else "PTQ")
    return "KD student"


def table_main():
    rows = []
    for i, net in enumerate(NETS):
        tags = ["baseline"] + method_tags(net)
        rows.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{LABEL[net]}}}}} \\\\")
        for t in tags:
            s = summary(net, t)
            if not s:
                continue
            shift = "--" if t == "baseline" else fmt(s["shift"])
            rows.append(" & ".join([
                tag_label(t), pretty_params(s["params"]), f"{s['size']:.2f}",
                fmt(s["epe"]), fmt(s["kitti"]), fmt(s["eth3d"]), fmt(s["mid"]),
                fmt(s["gap"]), shift]) + " \\\\")
        if i < len(NETS) - 1:
            rows.append("\\midrule")
    body = "\n".join(rows)
    return rf"""\begin{{table*}}[t]
\centering
\caption{{Accuracy and cross-domain generalization of every compressed configuration.
D1-all (\%) on KITTI-val (in-domain), ETH3D and Middlebury-2014 (out-of-domain).
$\bar G$ = mean OOD D1 $-$ KITTI D1; $\Delta\bar G$ = shift of $\bar G$ relative to
the paired baseline. Mean$\pm$std over 3 seeds where available, otherwise a single run.}}
\label{{tab:main}}
\footnotesize\setlength{{\tabcolsep}}{{2pt}}
\begin{{adjustbox}}{{max width=\linewidth}}
\begin{{tabular}}{{lrrrrrrrr}}
\toprule
Config & Params & Size (MiB) & EPE & KITTI & ETH3D & Middlebury & $\bar G$ & $\Delta\bar G$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table*}}
"""


def table_efficiency():
    rows = []
    for i, net in enumerate(NETS):
        for t in ["baseline", "prune30", "prune50", "prune70", "distill"]:
            e, s = eff(net, t), summary(net, t)
            if e is None or s is None:
                continue
            rows.append(" & ".join([
                LABEL[net] if t == "baseline" else "", tag_label(t),
                pretty_params(int(e.params)), f"{s['param_ratio']:.1f}$\\times$",
                f"{e.gmacs:.2f}", f"{e.gpu_ms:.1f}", f"{e.cpu_ms:.0f}"]) + " \\\\")
        if i < len(NETS) - 1:
            rows.append("\\midrule")
    body = "\n".join(rows)
    return rf"""\begin{{table*}}[t]
\centering
\caption{{Compute cost at a fixed $384\times1248$ input (median latency over 50 GPU / 10 CPU
runs, averaged over three independent measurement sessions; laptop RTX 3060, CPU with
{int(EFF.cpu_threads.iloc[0])} threads; per-session values in
Supplementary Table~S3). INT8 is simulated and has the baseline's MACs, so it is omitted.}}
\label{{tab:efficiency}}
\small
\begin{{adjustbox}}{{max width=\linewidth}}
\begin{{tabular}}{{llrrrrr}}
\toprule
Network & Config & Params & Param.\ ratio & GMACs & GPU (ms) & CPU (ms) \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table*}}
"""


def mechanism_stats(net, tag):
    """Paired degradation in-domain vs out-of-domain, and seed spread of each domain."""
    ss = seeds(net, tag)
    if not ss:
        return None
    dk = [c["d1"]["kitti_val"] - b["d1"]["kitti_val"] for _, c, b in ss]
    ood = lambda x: (x["d1"]["eth3d"] + x["d1"]["middlebury"]) / 2
    do = [ood(c) - ood(b) for _, c, b in ss]
    sd = lambda xs: np.std(xs, ddof=1) if len(xs) > 1 else np.nan
    return dict(n=len(ss), dk=stat(dk), dood=stat(do),
                rho=stat([o / k for o, k in zip(do, dk)]),
                sd_kitti=sd([c["d1"]["kitti_val"] for _, c, _ in ss]),
                sd_eth3d=sd([c["d1"]["eth3d"] for _, c, _ in ss]),
                sd_mid=sd([c["d1"]["middlebury"] for _, c, _ in ss]))


def table_mechanism():
    """Seeded cells only: how each method splits its damage between domains."""
    rows = []
    for i, net in enumerate(n for n in NETS if (summary(n, "baseline") or {"n": 0})["n"] > 1):
        if i:
            rows.append("\\midrule")
        for t in ["baseline", "prune50", "int8-qat", "distill"]:
            s = mechanism_stats(net, t)
            if not s or s["n"] < 2:
                continue
            sp = " & ".join(f"{s[k]:.2f}" for k in ("sd_kitti", "sd_eth3d", "sd_mid"))
            if t == "baseline":
                rows.append(f"{LABEL[net]} & {tag_label(t)} & -- & -- & -- & {sp} \\\\")
            else:
                rows.append(f" & {tag_label(t)} & {fmt(s['dk'])} & {fmt(s['dood'])} & "
                            f"{fmt(s['rho'])} & {sp} \\\\")
    body = "\n".join(rows)
    return rf"""\begin{{table*}}[t]
\centering
\caption{{How each method distributes its damage (3 seeds, paired within seed).
$\delta_{{\mathrm{{in}}}}$ / $\delta_{{\mathrm{{out}}}}$: increase of KITTI D1 / mean
out-of-domain D1 over the baseline; $\rho=\delta_{{\mathrm{{out}}}}/\delta_{{\mathrm{{in}}}}$
($\rho\approx1$: uniform degradation). Right: standard deviation of D1 across seeds.}}
\label{{tab:mechanism}}
\footnotesize\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{adjustbox}}{{max width=\linewidth}}
\begin{{tabular}}{{llrrrrrr}}
\toprule
 & & & & & \multicolumn{{3}}{{c}}{{Seed std of D1}} \\
\cmidrule(lr){{6-8}}
Network & Config & $\delta_{{\mathrm{{in}}}}$ & $\delta_{{\mathrm{{out}}}}$ & $\rho$ & KITTI & ETH3D & Middlebury \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table*}}
"""


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42})
    for name, f in (("fig_tradeoff", fig_tradeoff), ("fig_signature", fig_signature)):
        fig = f()
        for ext in ("pdf", "png"):
            fig.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)
    (TAB / "main.tex").write_text(table_main(), encoding="utf-8")
    (TAB / "efficiency.tex").write_text(table_efficiency(), encoding="utf-8")
    (TAB / "mechanism.tex").write_text(table_mechanism(), encoding="utf-8")
    # console digest of the paper's headline numbers
    for net in NETS:
        for t in method_tags(net):
            s = summary(net, t)
            if s:
                print(f"{net:18s} {t:9s} n={s['n']} shift={fmt(s['shift'])} "
                      f"size×{s['size_ratio']:.1f} params×{s['param_ratio']:.1f}")
    print("wrote", *sorted(p.as_posix() for p in list(FIG.glob('*')) + list(TAB.glob('*'))))


if __name__ == "__main__":
    main()
