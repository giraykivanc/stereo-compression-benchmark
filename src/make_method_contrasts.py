"""Supplementary table: direct paired comparison of compression methods (Astra v4 review, M3).

For the two networks with five seeds, method A is compared with method B within each
training seed (both are derived from that seed's baseline, so the baseline cancels):
  - in-domain D1 (KITTI-val), ETH3D D1, Middlebury D1 and their mean (target D1),
  - the gap (mean target minus in-domain D1), whose difference equals the difference of
    the two gap shifts.
Each difference is given as mean over seeds with a 95% t-interval over seeds and a 95%
crossed bootstrap interval over seeds and scenes (one scene draw per dataset and replicate,
shared by both methods and all seeds, as in src.analyze_revision.boot).

    python -m src.make_method_contrasts     (writes paper/tables/contrasts.tex)
"""

import zlib
from pathlib import Path

import numpy as np
from scipy import stats

from src.analyze_revision import scene_table

OUT = Path("paper/tables/contrasts.tex")
NETS = {"anynet": "AnyNet", "stereonet": "StereoNet-X"}
BEST_PTQ = {"anynet": "ptq-w8a8-pct-u", "stereonet": "ptq-w8a8-pct"}   # Table 5's better-fitted quantizer
SETS = ("kitti_val", "eth3d", "mid")
B = 2000


def scenes(d, m, cfg):
    """seed -> dataset -> scene D1 array (fixed frame order)."""
    x = d[(d.model == m) & (d.cfg == cfg)]
    return {s: {k: g[g.dataset == k].sort_values("frame").d1.to_numpy() for k in SETS}
            for s, g in x.groupby("seed")}


def quantities(v):
    """dataset -> mean D1  ->  (KITTI, ETH3D, Mid, target, gap)"""
    t = (v["eth3d"] + v["mid"]) / 2
    return np.array([v["kitti_val"], v["eth3d"], v["mid"], t, t - v["kitti_val"]])


def contrast(d, m, a, b):
    A, Bm = scenes(d, m, a), scenes(d, m, b)
    seeds = sorted(set(A) & set(Bm))
    assert len(seeds) == 5
    n = {k: len(A[seeds[0]][k]) for k in SETS}
    assert all(len(X[s][k]) == n[k] for X in (A, Bm) for s in seeds for k in SETS)
    diff = np.array([quantities({k: A[s][k].mean() for k in SETS})
                     - quantities({k: Bm[s][k].mean() for k in SETS}) for s in seeds])
    mean = diff.mean(0)
    h = stats.t.ppf(0.975, len(seeds) - 1) * diff.std(0, ddof=1) / np.sqrt(len(seeds))
    rng = np.random.default_rng(zlib.crc32(f"{m}|{a}|{b}".encode()))
    res = np.empty((B, 5))
    for i in range(B):
        js = {k: rng.integers(0, n[k], n[k]) for k in SETS}
        vals = [quantities({k: A[s][k][js[k]].mean() for k in SETS})
                - quantities({k: Bm[s][k][js[k]].mean() for k in SETS})
                for s in rng.choice(seeds, len(seeds))]
        res[i] = np.mean(vals, 0)
    blo, bhi = np.percentile(res, [2.5, 97.5], axis=0)
    return mean, mean - h, mean + h, blo, bhi


def f(v):
    return f"{v:.2f}".replace("-", "$-$")


def main():
    d = scene_table("all", "mid_q")
    lines = []
    for m, lab in NETS.items():
        lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{lab}}}}} \\\\")
        for a, b, name in (("int8-qat", "distill", "INT8 QAT $-$ KD"),
                           ("ptq-w8a8", "distill", "INT8 PTQ $-$ KD"),
                           (BEST_PTQ[m], "distill", "Better-fitted PTQ $-$ KD"),
                           ("int8-qat", "ptq-w8a8", "INT8 QAT $-$ INT8 PTQ")):
            mean, lo, hi, blo, bhi = contrast(d, m, a, b)
            lines.append(f"\\quad {name} & " + " & ".join(f"{f(mean[j])}\\,[{f(lo[j])}, {f(hi[j])}]"
                                                         for j in range(5)) + " \\\\")
            lines.append("\\quad\\quad \\textit{crossed} & " + " & ".join(f"[{f(blo[j])}, {f(bhi[j])}]"
                                                                         for j in range(5)) + " \\\\")
        lines.append("\\addlinespace")
    body = "\n".join(lines[:-1])
    tex = rf"""\begin{{table*}}[t]
\centering
\caption{{Direct paired comparison of the compression methods on the two networks with five seeds
(supplement to Table~4). Each entry is the mean difference A $-$ B of D1 (points) over the five seeds, in
which both models derive from the same seed's baseline, with a 95\% $t$-interval over seeds; the row below
gives the 95\% crossed bootstrap interval over seeds and scenes. ``Target'' is the mean of ETH3D and
Middlebury; the difference in the gap equals the difference of the two gap shifts. Storage compression is
$3.2\times$ (AnyNet) and $3.9\times$ (StereoNet-X) for INT8, $4.3\times$ and $3.9\times$ for KD. The better-fitted
quantizer is the unsigned-percentile grid for AnyNet and the signed-percentile grid for StereoNet-X (Table~5).
Negative values favor A.}}
\label{{tab:contrasts}}
\small
\begin{{adjustbox}}{{max width=\linewidth}}
\begin{{tabular}}{{@{{}}llllll@{{}}}}
\toprule
Contrast (A $-$ B) & KITTI-val & ETH3D & Middlebury & Target & Gap \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table*}}
"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(tex, encoding="utf-8")
    print(tex)


if __name__ == "__main__":
    main()
