"""Qualitative figure: disparity maps of one network's baseline and its three compressed
variants on one scene per domain -> paper/figures/fig_qualitative.{pdf,png}.

Scene selection is NOT cherry-picked: for each dataset we compute every frame's D1 for
all four configurations and show the frame whose D1 vector is closest (L2) to the
dataset's mean D1 vector — the most typical frame. The rule is stated in the caption.

    python -m src.make_qualitative_figure [--model stereonet]
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.compression import quantization as Q
from src.compression.distill import build_student
from src.compression.prune_finetune import prune
from src.datasets.eth3d import ETH3DLowRes
from src.datasets.kitti2015 import Kitti2015
from src.datasets.middlebury import Middlebury2014Q
from src.models.adapters import build_model, load_weights
from src.utils.metrics import d1_all, valid_mask

INK, MUTED = "#1f1f1e", "#6b6a64"
CONFIGS = ["baseline", "prune50", "int8-qat", "distill"]
TITLES = {"baseline": "Baseline", "prune50": "L1 pruning 50%", "int8-qat": "INT8 QAT", "distill": "KD student"}
DATASETS = [("kitti_val", "KITTI-val", lambda: Kitti2015(split="val")),
            ("eth3d", "ETH3D", ETH3DLowRes), ("middlebury", "Middlebury", Middlebury2014Q)]


def load_config(name, cfg, dev):
    ck = f"checkpoints/{name}"
    if cfg == "distill":
        m = build_student(name).to(dev)
        load_weights(m, name, f"{ck}/distill.pth")
        return m.eval()
    m = build_model(name).to(dev)
    load_weights(m, name, f"{ck}/kitti.pth")
    if cfg == "prune50":
        prune(name, m.net, 0.5)
        load_weights(m, name, f"{ck}/prune50.pth")
    elif cfg == "int8-qat":
        # rebuild the QAT graph exactly as qat_finetune saved it: wrapped convs + act ranges
        Q.wrap_convs(m.net)
        sd = torch.load(f"{ck}/int8_qat.pth", map_location="cpu", weights_only=False)["model"]
        m.net.load_state_dict(sd, strict=True)
        Q.set_quant(m.net, True)
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="stereonet")
    ap.add_argument("--name", default="fig_qualitative", help="output file stem in paper/figures")
    ap.add_argument("--frames", type=int, nargs=3, default=None,
                    help="fixed frame per dataset (KITTI ETH3D Middlebury) instead of the most typical "
                         "one, e.g. the main figure's frames so all networks show the same scenes")
    args = ap.parse_args()
    dev = "cuda"
    models = {c: load_config(args.model, c, dev) for c in CONFIGS}  # pruning traces with autograd
    torch.set_grad_enabled(False)

    picks = []
    for key, label, mk in DATASETS:
        ds = mk()
        d1 = np.zeros((len(ds), len(CONFIGS)))
        for i, b in enumerate(DataLoader(ds, batch_size=1)):
            L, R, gt = b["left"].to(dev), b["right"].to(dev), b["disp"].to(dev)
            msk = valid_mask(gt)
            for j, c in enumerate(CONFIGS):
                d1[i, j] = d1_all(models[c](L, R), gt, msk)
        i_typ = (args.frames[len(picks)] if args.frames
                 else int(np.argmin(((d1 - d1.mean(0)) ** 2).sum(1))))
        b = ds[i_typ]
        L, R = b["left"][None].to(dev), b["right"][None].to(dev)
        preds = {c: models[c](L, R)[0].cpu().numpy() for c in CONFIGS}
        picks.append(dict(label=label, idx=i_typ, left=b["left"].permute(1, 2, 0).numpy(),
                          gt=b["disp"].numpy(), preds=preds, d1=dict(zip(CONFIGS, d1[i_typ])),
                          mean=dict(zip(CONFIGS, d1.mean(0)))))
        print(f"{label}: frame {i_typ} | " + " ".join(f"{c} {d1[i_typ, j]:.1f} (mean {d1[:, j].mean():.1f})"
                                                     for j, c in enumerate(CONFIGS)))

    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42})
    ncol = 2 + len(CONFIGS)
    ratios = [p["gt"].shape[0] / p["gt"].shape[1] for p in picks]  # row height follows image shape
    panel_w = 7.2 / ncol
    fig, axes = plt.subplots(len(picks), ncol, figsize=(7.2, panel_w * sum(ratios) * 1.12 + 0.3),
                             gridspec_kw=dict(wspace=0.04, hspace=0.08, height_ratios=ratios))
    for r, p in enumerate(picks):
        gt = p["gt"]
        vmax = np.percentile(gt[gt > 0], 98) if (gt > 0).any() else 1
        cmap = plt.get_cmap("magma").copy()
        cmap.set_bad("black")
        panels = [("Left image", None), ("Ground truth", None)] + [(TITLES[c], c) for c in CONFIGS]
        for col, (title, c) in enumerate(panels):
            ax = axes[r, col]
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if col == 0:
                ax.imshow(p["left"], aspect="auto")
                ax.set_ylabel(p["label"], fontsize=8, color=INK)
            elif col == 1:
                ax.imshow(np.ma.masked_where(gt <= 0, gt), cmap=cmap, vmin=0, vmax=vmax,
                          interpolation="nearest", aspect="auto")
            else:
                ax.imshow(p["preds"][c], cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
                ax.text(0.03, 0.05, f"D1 {p['d1'][c]:.1f}%", transform=ax.transAxes, fontsize=5.5,
                        color="white", va="bottom",
                        bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.55))
            if r == 0:
                ax.set_title(title, fontsize=7.5, color=INK, pad=3)
    out = Path("paper/figures")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{args.name}.{ext}", dpi=300, bbox_inches="tight")
    print(f"wrote paper/figures/{args.name}.(pdf,png)")


if __name__ == "__main__":
    main()
