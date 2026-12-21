"""Revision statistics from experiments/per_scene.csv (rules: experiments/revision_prereg.md).

For every (network, configuration) paired with its own seed's reference model:
  - in-/out-of-domain damage, gap shift and damage ratio on four scales
    (additive D1, relative log-ratio D1, additive EPE, literature thresholds),
  - t-interval over seeds, hierarchical bootstrap CI (seeds x scenes, paired),
  - TOST equivalence of the gap shift within +-1.0 D1 point,
  - Levene test of ETH3D D1 across seeds against the baseline,
  - nested family/ratio decomposition of the gap-shift variance.
Writes experiments/revision_stats.csv and prints a summary.

    python -m src.analyze_revision [--mask all] [--mid mid_q]
"""

import argparse
import itertools
import zlib

import numpy as np
import pandas as pd
from scipy import stats

PS = "experiments/per_scene.csv"
OUT = "experiments/revision_stats.csv"
MARGIN = 1.0          # TOST equivalence margin (D1 points), fixed in revision_prereg.md
B = 2000
FAMILY = {"prune30": ("pruning", 30), "prune50": ("pruning", 50), "prune70": ("pruning", 70),
          "ptq-w8a8": ("ptq", 8), "ptq-w6a8": ("ptq", 6), "ptq-w4a8": ("ptq", 4),
          "int8-qat": ("qat", 8), "distill": ("kd", 4)}


def reference(cfg):
    return "sf-fp32" if cfg.startswith("sf-") else "baseline"


def scene_table(mask, mid):
    d = pd.read_csv(PS)
    d = d[d["mask"] == mask].drop_duplicates(["model", "cfg", "seed", "dataset", "mask", "frame"], keep="last")
    d = d[d.dataset.isin(["kitti_val", "eth3d", mid])].copy()
    d["dataset"] = d.dataset.replace({mid: "mid"})
    n = d.n.clip(lower=1)
    d["d1"], d["epe"] = 100 * d.d1 / n, d.sum_ae / n
    d["bad"] = np.where(d.dataset == "eth3d", 100 * d.bad1 / n,
                        np.where(d.dataset == "mid", 100 * d.bad2 / n, d["d1"]))   # literature metric per set
    return d


def shift(c, b, metric, scale):
    """Gap shift from per-dataset means c[ds], b[ds] (dicts)."""
    if scale == "log":
        r = {k: np.log(c[k] / b[k]) for k in c}
    else:
        r = {k: c[k] - b[k] for k in c}
    d_in, d_out = r["kitti_val"], (r["eth3d"] + r["mid"]) / 2
    return d_in, d_out, d_out - d_in


def cell_arrays(d, m, cfg, metric):
    """Per seed: dict dataset -> (compressed scene values, reference scene values), paired by frame."""
    ref = reference(cfg)
    out = {}
    for s in sorted(d[(d.model == m) & (d.cfg == cfg)].seed.unique()):
        cs = d[(d.model == m) & (d.cfg == cfg) & (d.seed == s)]
        rs = d[(d.model == m) & (d.cfg == ref) & (d.seed == (0 if ref == "sf-fp32" else s))]
        pair = {}
        for ds in ("kitti_val", "eth3d", "mid"):
            a = cs[cs.dataset == ds].set_index("frame")[metric]
            b = rs[rs.dataset == ds].set_index("frame")[metric]
            idx = a.index.intersection(b.index).sort_values()   # same scene order in every seed
            if len(idx) == 0:
                break
            pair[ds] = (a[idx].to_numpy(), b[idx].to_numpy())
        else:
            out[s] = pair
    return out


def per_seed(arr, metric, scale):
    rows = []
    for s, pair in arr.items():
        c = {k: v[0].mean() for k, v in pair.items()}
        b = {k: v[1].mean() for k, v in pair.items()}
        rows.append(shift(c, b, metric, scale))
    return np.array(rows)          # seeds x (d_in, d_out, shift)


def boot(arr, metric, scale, rng):
    """Crossed bootstrap: seeds and scenes are resampled independently, and one draw of
    scene indices per dataset is shared by every seed of the replicate (the same test
    scenes occur under every seed)."""
    seeds = list(arr)
    sizes = {k: len(arr[seeds[0]][k][0]) for k in arr[seeds[0]]}
    assert all(len(arr[s][k][0]) == n for s in seeds for k, n in sizes.items()), "scene sets differ across seeds"
    res = np.empty(B)
    for i in range(B):
        js = {k: rng.integers(0, n, n) for k, n in sizes.items()}
        vals = []
        for s in rng.choice(seeds, len(seeds)):
            c, b = {}, {}
            for k, (x, y) in arr[s].items():
                c[k], b[k] = x[js[k]].mean(), y[js[k]].mean()
            vals.append(shift(c, b, metric, scale)[2])
        res[i] = np.mean(vals)
    return np.percentile(res, [2.5, 97.5])


def tci(x, level=0.95):
    if len(x) < 2:
        return (np.nan, np.nan)
    h = stats.t.ppf(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return (x.mean() - h, x.mean() + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask", default="all")
    ap.add_argument("--mid", default="mid_q")
    args = ap.parse_args()
    d = scene_table(args.mask, args.mid)
    # one generator per cell, seeded from its name: intervals do not depend on which other
    # configurations exist or on their order
    rows = []
    for m in d.model.unique():
        for cfg in sorted(c for c in d[d.model == m].cfg.unique() if c not in ("baseline", "sf-fp32")):
            for metric, scale in (("d1", "add"), ("d1", "log"), ("epe", "add"), ("bad", "add")):
                arr = cell_arrays(d, m, cfg, metric)
                if not arr:
                    continue
                ps = per_seed(arr, metric, scale)
                sh = ps[:, 2]
                lo, hi = tci(sh)
                rng = np.random.default_rng(zlib.crc32(f"{m}|{cfg}|{metric}|{scale}".encode()))
                blo, bhi = boot(arr, metric, scale, rng)
                r = {"model": m, "cfg": cfg, "metric": metric, "scale": scale, "n_seeds": len(sh),
                     "d_in": ps[:, 0].mean(), "d_out": ps[:, 1].mean(),
                     "rho": ps[:, 1].mean() / ps[:, 0].mean() if scale == "add" else np.nan,
                     "shift": sh.mean(), "shift_sd": sh.std(ddof=1) if len(sh) > 1 else np.nan,
                     "t_lo": lo, "t_hi": hi, "boot_lo": blo, "boot_hi": bhi}
                if metric == "d1" and scale == "add" and len(sh) > 1:
                    lo90, hi90 = tci(sh, 0.90)
                    r["tost_equiv"] = bool(lo90 > -MARGIN and hi90 < MARGIN)
                    eth_c = [np.mean(v["eth3d"][0]) for v in arr.values()]
                    eth_b = [np.mean(v["eth3d"][1]) for v in arr.values()]
                    r["levene_p_eth3d"] = stats.levene(eth_c, eth_b).pvalue if len(eth_c) > 2 else np.nan
                rows.append(r)
    st = pd.DataFrame(rows)
    st.to_csv(OUT, index=False)

    main = st[(st.metric == "d1") & (st.scale == "add")]
    pd.set_option("display.width", 200)
    print(main[["model", "cfg", "n_seeds", "d_in", "d_out", "rho", "shift", "t_lo", "t_hi", "boot_lo", "boot_hi",
                "tost_equiv", "levene_p_eth3d"]].round(2).to_string(index=False))
    # scale robustness: sign of the shift on every scale
    sg = st.pivot_table(index=["model", "cfg"], columns=["metric", "scale"], values="shift")
    print("\nshift on each scale (D1 add / D1 log / EPE add / literature-threshold add):")
    print(sg.round(3).to_string())

    # nested decomposition: family vs ratio within family (per network, per-seed shifts)
    print("\nvariance of the gap shift: family vs ratio-within-family (D1 additive)")
    for m in d.model.unique():
        vals = []
        for cfg, (fam, ratio) in FAMILY.items():
            arr = cell_arrays(d, m, cfg, "d1")
            for s, v in zip(arr, per_seed(arr, "d1", "add")[:, 2] if arr else []):
                vals.append((fam, ratio, v))
        if not vals:
            continue
        v = pd.DataFrame(vals, columns=["family", "ratio", "dg"])
        g = v.dg.mean()
        fam_m = v.groupby("family").dg.transform("mean")
        cell_m = v.groupby(["family", "ratio"]).dg.transform("mean")
        ss_f = ((fam_m - g) ** 2).sum()
        ss_r = ((cell_m - fam_m) ** 2).sum()
        ss_e = ((v.dg - cell_m) ** 2).sum()
        tot = ss_f + ss_r + ss_e
        print(f"  {m}: family {ss_f / tot:.2f}  ratio-in-family {ss_r / tot:.2f}  seed residual {ss_e / tot:.2f}"
              f"  (n={len(v)})")


if __name__ == "__main__":
    main()
