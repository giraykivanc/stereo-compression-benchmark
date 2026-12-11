"""Self-pretrain a stereo net on the FlyingThings3D_subset (SceneFlow).

Shared recipe for AnyNet and StereoNet-X (both need SF pretraining; their official
weights are gone / never existed). MobileStereoNet-2D keeps its provided weights but
can be pretrained here too for recipe uniformity.

Usage:
    python -m src.train_sceneflow --model anynet   --epochs 20
    python -m src.train_sceneflow --model stereonet --epochs 20

Design:
- crop 256x512 (divisible by 32 -> no padding needed at train time),
- ImageNet-normalized inputs (matches StereoAdapter used at eval),
- masked (0<disp<192) smooth-L1 with each net's deep-supervision weights,
- AMP, per-epoch val-EPE on the subset val split (via the eval adapter, which pads),
- checkpoints to checkpoints/<model>/sceneflow.pth ({'model','model_name','epoch'}).
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.datasets.sceneflow_subset import FlyingThings3DSubset
from src.models.adapters import (LOSS_WEIGHTS, StereoAdapter, build_model,
                                  imagenet_normalize)
from src.utils.metrics import epe, valid_mask


def _as_bhw(t):
    """Coerce a net output [B,1,H,W] or [B,H,W] to [B,H,W]."""
    return t.squeeze(1) if t.dim() == 4 else t


def multiscale_loss(outputs, gt, mask, weights):
    outs = outputs if isinstance(outputs, (list, tuple)) else [outputs]
    if len(weights) != len(outs):  # fall back to equal weights on mismatch
        weights = [1.0] * len(outs)
    total = gt.new_zeros(())
    for o, w in zip(outs, weights):
        total = total + w * F.smooth_l1_loss(_as_bhw(o)[mask], gt[mask],
                                             reduction="mean")
    return total


@torch.no_grad()
def val_epe(adapter, ds, device, max_frames=50):
    adapter.eval()
    tot, n = 0.0, 0
    for i in range(min(max_frames, len(ds))):
        s = ds[i]
        L = s["left"].unsqueeze(0).to(device)
        R = s["right"].unsqueeze(0).to(device)
        gt = s["disp"].unsqueeze(0).to(device)
        m = valid_mask(gt)
        if m.sum() == 0:
            continue
        pred = adapter(L, R)
        tot += epe(pred, gt, m)
        n += 1
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["anynet", "stereonet", "mobilestereonet2d"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lr_decay_epochs", type=int, nargs="+", default=[10, 12, 14, 16])
    ap.add_argument("--lr_decay_gamma", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--maxdisp", type=int, default=192)
    ap.add_argument("--out", default=None, help="checkpoint path (default checkpoints/<model>/sceneflow[_student].pth)")
    ap.add_argument("--student", action="store_true",
                    help="pretrain the ~4x slimmed KD student instead of the full net")
    ap.add_argument("--smoke", action="store_true", help="one fwd+bwd step then exit")
    args = ap.parse_args()

    device = "cuda"
    torch.backends.cudnn.benchmark = True

    if args.student:
        from src.compression.distill import build_student
        adapter: StereoAdapter = build_student(args.model).to(device)
    else:
        adapter = build_model(args.model, args.maxdisp).to(device)
    net = adapter.net
    weights = LOSS_WEIGHTS.get(args.model, [1.0])

    train_ds = FlyingThings3DSubset(split="train", crop=(256, 512))
    val_ds = FlyingThings3DSubset(split="val")
    train_ld = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=args.workers, drop_last=True, pin_memory=True)

    opt = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.MultiStepLR(
        opt, milestones=args.lr_decay_epochs, gamma=args.lr_decay_gamma)
    scaler = torch.cuda.amp.GradScaler()

    _default_out = f"checkpoints/{args.model}/sceneflow{'_student' if args.student else ''}.pth"
    out = Path(args.out) if args.out else Path(_default_out)
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"[{args.model}] train={len(train_ds)} val={len(val_ds)} "
          f"batch={args.batch} weights={weights} -> {out}")

    for epoch in range(args.epochs):
        net.train()
        t0, running, seen = time.time(), 0.0, 0
        for it, batch in enumerate(train_ld):
            L = imagenet_normalize(batch["left"].to(device, non_blocking=True))
            R = imagenet_normalize(batch["right"].to(device, non_blocking=True))
            gt = batch["disp"].to(device, non_blocking=True)
            m = valid_mask(gt)
            if m.sum() == 0:
                continue
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                out_list = net(L, R)
                loss = multiscale_loss(out_list, gt, m, weights)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += loss.item()
            seen += 1

            if args.smoke:
                print(f"  SMOKE ok: loss={loss.item():.3f}  "
                      f"n_outputs={len(out_list) if isinstance(out_list,(list,tuple)) else 1}  "
                      f"valid_px={int(m.sum().item())}")
                return
            if it % 100 == 0:
                print(f"  e{epoch} it{it}/{len(train_ld)} "
                      f"loss {running/max(seen,1):.3f} "
                      f"({(time.time()-t0)/max(seen,1)*1000:.0f} ms/it)")
        sched.step()

        ve = val_epe(adapter, val_ds, device)
        print(f"[e{epoch}] train_loss {running/max(seen,1):.3f}  val_EPE {ve:.3f}  "
              f"lr {opt.param_groups[0]['lr']:.2e}  ({time.time()-t0:.0f}s)")
        torch.save({"model": net.state_dict(), "model_name": args.model,
                    "epoch": epoch, "val_epe": ve}, out)

    print(f"done -> {out}")


if __name__ == "__main__":
    main()
