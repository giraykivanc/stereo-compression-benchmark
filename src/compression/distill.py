"""Knowledge distillation as a compression method: train a slimmed same-architecture
student under a frozen full-size teacher (the baseline kitti.pth), targeting ~4x fewer
params. Third method family alongside pruning and INT8 quantization.

Student width knobs (chosen so total params land near 1/4 of the baseline):
  - anynet:            reduce post_3dconvs via (layers_3d, channels_3d)
  - stereonet:         global feature/cost width 32 -> 16
  - mobilestereonet2d: cost-aggregation hg_size 48 -> 8 (backbone kept -> ~3.8x floor)

Run one model per process (anynet/mobilestereonet share a top-level `models` package).
"""

import os
import sys
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.adapters import StereoAdapter

_HERE = os.path.dirname(os.path.dirname(__file__))  # src/

# Student configs — tuned to ~4x compression (see param search in runs.md).
STUDENT_CFG = {
    "anynet": dict(layers_3d=3, channels_3d=2),
    "stereonet": dict(width=16),
    "mobilestereonet2d": dict(hg_size=8),  # backbone floor caps this at ~3.8x
}


def build_student_net(name: str) -> nn.Module:
    cfg = STUDENT_CFG[name]
    if name == "anynet":
        any_dir = os.path.join(_HERE, "models", "anynet")
        if any_dir not in sys.path:
            sys.path.insert(0, any_dir)
        from models.anynet import AnyNet
        args = SimpleNamespace(
            init_channels=1, maxdisplist=[12, 3, 3], spn_init_channels=8, nblocks=2,
            layers_3d=cfg["layers_3d"], channels_3d=cfg["channels_3d"],
            growth_rate=[4, 1, 1], with_spn=False)
        return AnyNet(args)
    if name == "stereonet":
        sn_dir = os.path.join(_HERE, "models", "stereonet-x", "disparity", "models")
        if sn_dir not in sys.path:
            sys.path.insert(0, sn_dir)
        from stereonet_disp import StereoNet
        return StereoNet(k=3, r=3, maxdisp=192, width=cfg["width"])
    if name == "mobilestereonet2d":
        msn_dir = os.path.join(_HERE, "models", "mobilestereonet")
        if msn_dir not in sys.path:
            sys.path.insert(0, msn_dir)
        from models.MSNet2D import MSNet2D
        return MSNet2D(192, hg_size=cfg["hg_size"])
    raise ValueError(name)


def build_student(name: str) -> StereoAdapter:
    return StereoAdapter(build_student_net(name), divisor=32)


if __name__ == "__main__":
    # Config search / smoke: build student, report params vs 4x target, forward shape.
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--baseline_params", type=int, required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    student = build_student(args.model).to(device)
    n = sum(p.numel() for p in student.net.parameters())
    tgt = args.baseline_params // 4
    print(f"{args.model} student: {n:,} params | 4x target {tgt:,} | "
          f"ratio {args.baseline_params / n:.2f}x")
    # forward on a /32 crop (StereoNet/AnyNet hardcode .cuda(); need real spatial size)
    L = torch.rand(1, 3, 256, 512, device=device)
    R = torch.rand(1, 3, 256, 512, device=device)
    student.net.train()
    out = student.net(L, R)
    outs = out if isinstance(out, (list, tuple)) else [out]
    print(f"  forward ok: {len(outs)} outputs, last shape {tuple(outs[-1].shape)}")
