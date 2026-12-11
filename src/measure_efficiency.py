"""Efficiency columns for the paper tables: MACs, GPU + CPU latency at a fixed input.

results.csv latency is averaged over KITTI-val frames on GPU only; this adds MACs and
CPU latency, measured for every config at one fixed padded KITTI resolution
(384x1248) so all cells are directly comparable. Writes experiments/efficiency.csv.

MACs come from thop (conv / linear / norm layers); cost-volume construction and
soft-argmin are elementwise and not counted, identically for every config.

INT8 is simulated fake-quant on this hardware, so its latency is not a deployment
number and is not measured; its MACs equal the baseline's (same architecture).

One process per network (AnyNet and MSNet both import a top-level `models` package):
    python -m src.measure_efficiency --model anynet
    python -m src.measure_efficiency --model stereonet
    python -m src.measure_efficiency --model mobilestereonet2d
"""

import argparse
import copy
import csv
import time
from pathlib import Path

import torch
from thop import profile

from src.models.adapters import build_model, load_weights
from src.utils.metrics import count_params

OUT = Path("experiments/efficiency.csv")
FIELDS = ["model", "tag", "params", "gmacs", "gpu_ms", "cpu_ms", "cpu_threads", "input"]
H, W = 384, 1248


def build(name, tag):
    ck = Path(f"checkpoints/{name}")
    if tag == "baseline":
        m = build_model(name).cuda()
        load_weights(m, name, str(ck / "kitti.pth"))
    elif tag.startswith("prune"):
        from src.compression.prune_finetune import prune
        m = build_model(name).cuda()
        load_weights(m, name, str(ck / "kitti.pth"))
        prune(name, m.net, int(tag[5:]) / 100)
        load_weights(m, name, str(ck / f"{tag}.pth"))
    elif tag == "distill":
        from src.compression.distill import build_student
        m = build_student(name).cuda()
        load_weights(m, name, str(ck / "distill.pth"))
    else:
        raise ValueError(tag)
    return m.eval()


@torch.no_grad()
def latency_ms(model, device, n, warmup):
    model.to(device)
    L = torch.rand(1, 3, H, W, device=device)
    R = torch.rand(1, 3, H, W, device=device)
    for _ in range(warmup):
        model(L, R)
    ts = []
    for _ in range(n):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(L, R)
        if device == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return ts[len(ts) // 2]  # median: robust to OS jitter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["anynet", "stereonet", "mobilestereonet2d"])
    ap.add_argument("--tags", nargs="+",
                    default=["baseline", "prune30", "prune50", "prune70", "distill"])
    ap.add_argument("--gpu_iters", type=int, default=50)
    ap.add_argument("--cpu_iters", type=int, default=10)
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = True

    new = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for tag in args.tags:
            if tag != "baseline" and not Path(f"checkpoints/{args.model}/{tag}.pth").exists():
                print(f"skip {args.model}/{tag}: no checkpoint")
                continue
            m = build(args.model, tag)
            probe = copy.deepcopy(m)
            x = torch.rand(1, 3, H, W, device="cuda")
            macs, _ = profile(probe, inputs=(x, x), verbose=False)
            del probe
            row = {"model": args.model, "tag": tag, "params": count_params(m),
                   "gmacs": round(macs / 1e9, 3),
                   "gpu_ms": round(latency_ms(m, "cuda", args.gpu_iters, 10), 2),
                   "cpu_ms": round(latency_ms(m, "cpu", args.cpu_iters, 2), 1),
                   "cpu_threads": torch.get_num_threads(), "input": f"{H}x{W}"}
            w.writerow(row)
            f.flush()
            print(row)
            del m
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
