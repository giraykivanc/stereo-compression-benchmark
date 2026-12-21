"""Supplementary table: sensitivity of the KD equivalence result (Astra v3 review, M2).

For the two networks with five KD runs, the gap shift of the distilled student against its
own seed's baseline is recomputed
  - with the Middlebury weight w in the target average varied (w = 0: ETH3D only,
    w = 1: Middlebury only; the paper uses w = 0.5),
  - with KITTI 2012 instead of KITTI-val as the source reference (w = 0.5),
each with a 90% t-interval over seeds (the TOST interval), a 90% crossed bootstrap over
seeds and scenes (as in src.analyze_revision.boot), and the smallest symmetric margin the
90% t-interval satisfies.

    python -m src.make_kd_sensitivity      (writes paper/tables/kd_sens.tex)
"""

import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PS = "experiments/per_scene.csv"
OUT = Path("paper/tables/kd_sens.tex")
NETS = {"anynet": "AnyNet", "stereonet": "StereoNet-X"}
SETS = ("kitti_val", "kitti12", "eth3d", "mid")
B = 2000
MARGIN = 1.0


def load():
    d = pd.read_csv(PS)
    d = d[d["mask"] == "all"].drop_duplicates(["model", "cfg", "seed", "dataset", "mask", "frame"], keep="last")
    d = d[d.dataset.isin(["kitti_val", "kitti12", "eth3d", "mid_q"])].copy()
    d["dataset"] = d.dataset.replace({"mid_q": "mid"})
    d["d1"] = 100 * d.d1 / d.n.clip(lower=1)
    return d


def pairs(d, m, cfg):
    """Per seed: dataset -> (student scene D1, baseline scene D1), paired by frame."""
    out = {}
    for s in sorted(d[(d.model == m) & (d.cfg == cfg)].seed.unique()):
        cs, rs = (d[(d.model == m) & (d.cfg == c) & (d.seed == s)] for c in (cfg, "baseline"))
        p = {}
        for ds in SETS:
            a = cs[cs.dataset == ds].set_index("frame").d1
            b = rs[rs.dataset == ds].set_index("frame").d1
            idx = a.index.intersection(b.index).sort_values()
            p[ds] = (a[idx].to_numpy(), b[idx].to_numpy())
        out[s] = p
    return out


def shift(delta, src, w):
    return (1 - w) * delta["eth3d"] + w * delta["mid"] - delta[src]


def tci(x, level):
    h = stats.t.ppf(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def row(arr, src, w, rng):
    sh = np.array([shift({k: v[0].mean() - v[1].mean() for k, v in p.items()}, src, w) for p in arr.values()])
    lo, hi = tci(sh, 0.90)
    seeds, sizes = list(arr), {k: len(v[0]) for k, v in arr[next(iter(arr))].items()}
    res = np.empty(B)
    for i in range(B):
        js = {k: rng.integers(0, n, n) for k, n in sizes.items()}
        res[i] = np.mean([shift({k: x[js[k]].mean() - y[js[k]].mean() for k, (x, y) in arr[s].items()}, src, w)
                          for s in rng.choice(seeds, len(seeds))])
    blo, bhi = np.percentile(res, [5, 95])
    return sh.mean(), lo, hi, blo, bhi, max(abs(lo), abs(hi))


def f(x):
    return f"$-${abs(x):.2f}" if x < 0 else f"+{x:.2f}"


def main():
    d = load()
    body = []
    for m, name in NETS.items():
        arr = pairs(d, m, "distill")
        cases = [("KITTI-val", "kitti_val", w) for w in (0.0, 0.25, 0.5, 0.75, 1.0)] + [("KITTI 2012", "kitti12", 0.5)]
        for j, (sname, src, w) in enumerate(cases):
            rng = np.random.default_rng(zlib.crc32(f"kdsens|{m}|{src}|{w}".encode()))
            mu, lo, hi, blo, bhi, mm = row(arr, src, w, rng)
            print(f"{m:10s} {src:9s} w={w:.2f}  shift {mu:+.2f}  t90 [{lo:+.2f}, {hi:+.2f}]  "
                  f"boot90 [{blo:+.2f}, {bhi:+.2f}]  min margin {mm:.2f}")
            lead = name if j == 0 else ""
            main_mark = r"$^{\ast}$" if (src == "kitti_val" and w == 0.5) else ""
            body.append(f"{lead} & {sname} & {w:.2f}{main_mark} & {f(mu)} & [{f(lo)}, {f(hi)}] & "
                        f"[{f(blo)}, {f(bhi)}] & {mm:.2f} & {'yes' if mm < MARGIN else 'no'} \\\\")
        body.append(r"\addlinespace")
    tex = r"""\begin{table}[ht]
\centering
\caption{Sensitivity of the distillation result (Sect.~5.4 of the main paper). Gap shift
$\Delta\bar G$ (D1 points) of the KD student against its own seed's baseline, five seeds, with
the Middlebury weight $w$ in the out-of-domain average varied ($w=0$: ETH3D only; $w=1$:
Middlebury only) and with KITTI 2012 instead of KITTI-val as the source reference. Intervals
are 90\%: over seeds ($t$, the TOST interval) and crossed over seeds and scenes (bootstrap).
``Margin'' is the smallest symmetric equivalence margin the 90\% $t$-interval meets;
``$\pm1$'' states whether the pre-specified margin is met. $^{\ast}$Main analysis.}
\label{tab:kdsens}
\small
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{@{}llrrllrl@{}}
\toprule
Network & Source & $w$ & $\Delta\bar G$ & 90\% $t$-interval & 90\% bootstrap & Margin & $\pm1$ \\
\midrule
""" + "\n".join(body[:-1]) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(tex, encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
