"""Evaluate a stereo model on KITTI-val or Middlebury and append to results.csv.

Usage:
    python -m src.evaluate --model anynet --ckpt checkpoints/anynet_baseline.pth \
        --dataset kitti_val --tag baseline
"""

import argparse
import csv
import gc
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.datasets.eth3d import ETH3DLowRes
from src.datasets.kitti2015 import Kitti2015
from src.datasets.middlebury import Middlebury2014Q
from src.models.adapters import build_model, load_weights
from src.utils.metrics import (count_params, d1_all, epe, model_size_mb,
                               valid_mask)

RESULTS = Path("experiments/results.csv")
FIELDS = ["date", "model", "tag", "dataset", "epe", "d1_all", "params",
          "size_mb", "latency_ms", "peak_vram_mb", "ckpt"]


def evaluate(model, dataset, device="cuda"):
    model.eval().to(device)
    tot_epe, tot_d1, n, lat = 0.0, 0.0, 0, []
    # Release any tensors retained during model construction (e.g. the torch-pruning
    # dependency-graph trace in the --prune_ratio path) so the VRAM peak reflects
    # only this model's forward pass, not construction leftovers.
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=1, num_workers=2):
            left = batch["left"].to(device)
            right = batch["right"].to(device)
            gt = batch["disp"].to(device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred = model(left, right)
            torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1000)
            m = valid_mask(gt)
            tot_epe += epe(pred.squeeze(1) if pred.dim() == 4 else pred, gt, m)
            tot_d1 += d1_all(pred.squeeze(1) if pred.dim() == 4 else pred, gt, m)
            n += 1
    return {"epe": tot_epe / n, "d1_all": tot_d1 / n,
            "latency_ms": sum(lat[3:]) / max(len(lat) - 3, 1),  # skip warmup
            "peak_vram_mb": torch.cuda.max_memory_allocated(device) / 1024**2}


def append_result(row: dict):
    new = not RESULTS.exists()
    RESULTS.parent.mkdir(exist_ok=True)
    with open(RESULTS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["anynet", "stereonet", "mobilestereonet2d"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True,
                    choices=["kitti_val", "middlebury", "eth3d"])
    ap.add_argument("--tag", default="baseline",
                    help="experiment cell, e.g. baseline / prune50 / int8-ptq")
    ap.add_argument("--prune_ratio", type=float, default=None,
                    help="if set, --ckpt is a pruned model: rebuild the pruned "
                         "architecture (load baseline + re-prune deterministically) "
                         "before loading these weights")
    ap.add_argument("--prune_base", default=None,
                    help="baseline the pruned model was derived from "
                         "(default checkpoints/<model>/kitti.pth)")
    ap.add_argument("--quant", choices=["none", "int8"], default="none",
                    help="int8: simulated INT8 fake-quant (PTQ) — wrap convs, "
                         "calibrate on KITTI-train, quantize before eval")
    args = ap.parse_args()

    model = build_model(args.model)
    if args.prune_ratio is not None:
        # Structured pruning changed channel counts. Recreate the exact pruned
        # architecture by re-running the deterministic L1 prune on the baseline,
        # then load the fine-tuned pruned weights. Must run on CUDA (StereoNet's
        # forward hardcodes .cuda() in its cost-volume construction).
        from src.compression.prune_finetune import prune
        model.cuda()
        load_weights(model, args.model, args.prune_base or f"checkpoints/{args.model}/kitti.pth")
        prune(args.model, model.net, args.prune_ratio)  # device inferred (CUDA)
    load_weights(model, args.model, args.ckpt)

    size_mb = model_size_mb(model)
    if args.quant == "int8":
        from torch.utils.data import DataLoader
        from src.compression import quantization as Q
        model.cuda()
        Q.wrap_convs(model.net)
        calib = DataLoader(Kitti2015(split="train", crop=(256, 512)), batch_size=2,
                           shuffle=True, num_workers=0)
        Q.calibrate(model, calib, n_batches=25)
        Q.set_quant(model, True)
        size_mb = Q.quantized_size_mb(model.net)

    ds = {"kitti_val": lambda: Kitti2015(split="val"),
          "middlebury": Middlebury2014Q,
          "eth3d": ETH3DLowRes}[args.dataset]()

    res = evaluate(model, ds)
    row = {"date": datetime.now().strftime("%Y-%m-%d %H:%M"),
           "model": args.model, "tag": args.tag, "dataset": args.dataset,
           **{k: round(v, 3) for k, v in res.items()},
           "params": count_params(model), "size_mb": round(size_mb, 2),
           "ckpt": args.ckpt}
    append_result(row)
    print(row)


if __name__ == "__main__":
    main()
