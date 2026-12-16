"""Qualitative figure: disparity and error maps of one network's baseline and its three
compressed variants on one scene per domain -> paper/figures/<name>.{pdf,png}.

Protocol and models are those of the paper (src.eval_full: all valid GT pixels, Middlebury at
quarter resolution, seed-0 checkpoints). Per-frame D1 is read from experiments/per_scene.csv,
so the numbers printed on the panels are exactly the evaluated ones.

Scene selection is NOT cherry-picked: for each dataset we show the frame whose D1 vector over
the four configurations is closest (L2) to the dataset's mean D1 vector -- the most typical
frame. The rule is stated in the caption. Each dataset takes two rows: left image and
predictions (disparity colour bar), ground truth and absolute-error maps (error colour bar).

    python -m src.make_qualitative_figure [--model stereonet] [--frames 000175_10 forest_1s Vintage]
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.eval_full import EvalSet, build

INK = "#1f1f1e"
CONFIGS = ["baseline", "prune50", "int8-qat", "distill"]
TITLES = {"baseline": "Baseline", "prune50": "L1 pruning 50%", "int8-qat": "INT8 QAT", "distill": "KD student"}
DATASETS = [("kitti_val", "KITTI-val"), ("eth3d", "ETH3D"), ("mid_q", "Middlebury")]
ERR_MAX = 6.0          # px; the D1 threshold (3 px) sits mid-scale


def frame_d1(model):
    """dataset -> DataFrame(frame x cfg) of per-frame D1 (%), seed 0, all valid pixels."""
    d = pd.read_csv("experiments/per_scene.csv")
    d = d[(d.model == model) & (d.seed == 0) & (d["mask"] == "all") & d.cfg.isin(CONFIGS)]
    d = d.drop_duplicates(["cfg", "dataset", "frame"], keep="last")
    d = d.assign(v=100 * d.d1 / d.n.clip(lower=1))
    return {ds: d[d.dataset == ds].pivot(index="frame", columns="cfg", values="v")[CONFIGS]
            for ds, _ in DATASETS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="stereonet")
    ap.add_argument("--name", default="fig_qualitative", help="output file stem in paper/figures")
    ap.add_argument("--frames", nargs=3, default=None,
                    help="fixed frame name per dataset (KITTI ETH3D Middlebury) instead of the most "
                         "typical one, e.g. the main figure's frames so all networks show the same scenes")
    args = ap.parse_args()
    d1 = frame_d1(args.model)
    models = {c: build(args.model, c, 0) for c in CONFIGS}   # pruning traces need autograd
    torch.set_grad_enabled(False)

    picks = []
    for k, (key, label) in enumerate(DATASETS):
        t = d1[key]
        f = args.frames[k] if args.frames else ((t - t.mean()) ** 2).sum(axis=1).idxmin()
        ds = EvalSet(key)
        b = ds[[it[0] for it in ds.items].index(f)]
        L, R = b["left"][None].cuda(), b["right"][None].cuda()
        preds = {}
        for c in CONFIGS:
            p = models[c](L, R)
            preds[c] = (p.squeeze(1) if p.dim() == 4 else p)[0].cpu().numpy()
        picks.append(dict(label=label, left=b["left"].permute(1, 2, 0).numpy(), gt=b["disp"].numpy(),
                          preds=preds, d1=t.loc[f].to_dict(), mean=t.mean().to_dict()))
        print(f"{label}: {f} | " + " ".join(f"{c} {t.loc[f, c]:.1f} (mean {t[c].mean():.1f})" for c in CONFIGS))

    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42})
    ncol, W = 1 + len(CONFIGS), 7.2
    ratios = []
    for p in picks:
        r = p["gt"].shape[0] / p["gt"].shape[1]
        ratios += [r, r]
    panel_w = (W - 0.45) / ncol
    fig = plt.figure(figsize=(W, panel_w * sum(ratios) * 1.08 + 0.25 * len(picks)))
    gs = fig.add_gridspec(len(ratios), ncol + 1, width_ratios=[1] * ncol + [0.045],
                          height_ratios=ratios, wspace=0.03, hspace=0.06)
    dcmap = plt.get_cmap("magma").copy(); dcmap.set_bad("black")
    ecmap = plt.get_cmap("YlOrRd").copy(); ecmap.set_bad("#d9d9d9")
    for r, p in enumerate(picks):
        gt = p["gt"]
        valid = (gt > 0) & np.isfinite(gt)
        vmax = np.percentile(gt[valid], 98)
        for sub in (0, 1):
            row = 2 * r + sub
            for col in range(ncol):
                ax = fig.add_subplot(gs[row, col])
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                c = CONFIGS[col - 1] if col else None
                if sub == 0 and col == 0:
                    ax.imshow(p["left"], aspect="auto")
                    ax.set_ylabel(p["label"], fontsize=8, color=INK)
                elif sub == 1 and col == 0:
                    im_d = ax.imshow(np.ma.masked_where(~valid, gt), cmap=dcmap, vmin=0, vmax=vmax,
                                     interpolation="nearest", aspect="auto")
                elif sub == 0:
                    im_d = ax.imshow(p["preds"][c], cmap=dcmap, vmin=0, vmax=vmax, aspect="auto")
                    ax.text(0.03, 0.05, f"D1 {p['d1'][c]:.1f}%", transform=ax.transAxes, fontsize=6,
                            color="white", va="bottom",
                            bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.55))
                else:
                    err = np.ma.masked_where(~valid, np.abs(p["preds"][c] - gt))
                    im_e = ax.imshow(err, cmap=ecmap, vmin=0, vmax=ERR_MAX, interpolation="nearest",
                                     aspect="auto")
                if r == 0 and sub == 0:
                    ax.set_title("Left image" if col == 0 else TITLES[c], fontsize=8, color=INK, pad=3)
            cax = fig.add_subplot(gs[row, ncol])
            if sub == 0:
                cb = fig.colorbar(im_d, cax=cax)   # units (px) are given in the caption
            else:
                cb = fig.colorbar(im_e, cax=cax, extend="max", ticks=[0, 3, 6])
            cb.ax.tick_params(labelsize=5.5, length=2, pad=1)
            cb.outline.set_linewidth(0.4)
    out = Path("paper/figures")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{args.name}.{ext}", dpi=300, bbox_inches="tight")
    print(f"wrote paper/figures/{args.name}.(pdf,png)")


if __name__ == "__main__":
    main()
