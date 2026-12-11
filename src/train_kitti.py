"""Fine-tune a stereo net on KITTI 2015, initialized from its SceneFlow prior.

Usage:
    python -m src.train_kitti --model anynet    --epochs 300
    python -m src.train_kitti --model stereonet  --epochs 300

KITTI has only 160 training images (scenes 000-159; 160-199 held out for val), so we
run many epochs over random 256x512 crops. Init from checkpoints/<model>/sceneflow.pth
by default. Reuses the loss / val-EPE / normalization from src.train_sceneflow.
"""

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.datasets.kitti2015 import Kitti2015
from src.models.adapters import (LOSS_WEIGHTS, StereoAdapter, build_model,
                                  imagenet_normalize, load_weights)
from src.train_sceneflow import multiscale_loss, val_epe
from src.utils.metrics import valid_mask
from src.utils.seed import set_seed
from src.utils import resume as ckpt_resume


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["anynet", "stereonet", "mobilestereonet2d"])
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lr_decay_epochs", type=int, nargs="+", default=[200])
    ap.add_argument("--lr_decay_gamma", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--maxdisp", type=int, default=192)
    ap.add_argument("--init_from", default=None,
                    help="prior weights (default checkpoints/<model>/sceneflow.pth)")
    ap.add_argument("--out", default=None,
                    help="checkpoint path (default checkpoints/<model>/kitti.pth)")
    ap.add_argument("--val_every", type=int, default=10, help="epochs between val-EPE")
    ap.add_argument("--smoke", action="store_true", help="one fwd+bwd step then exit")
    ap.add_argument("--seed", type=int, default=None, help="repeat-run seed (seed-0 runs were unseeded)")
    args = ap.parse_args()
    set_seed(args.seed)

    device = "cuda"
    torch.backends.cudnn.benchmark = True

    adapter: StereoAdapter = build_model(args.model, args.maxdisp).to(device)
    net = adapter.net
    weights = LOSS_WEIGHTS.get(args.model, [1.0])

    init = Path(args.init_from) if args.init_from else Path(f"checkpoints/{args.model}/sceneflow.pth")
    if init.exists():
        load_weights(adapter, args.model, str(init))
        print(f"[{args.model}] init from {init}")
    else:
        print(f"[{args.model}] WARNING: no prior at {init} — training KITTI from scratch")

    train_ds = Kitti2015(split="train", crop=(256, 512))
    val_ds = Kitti2015(split="val")
    train_ld = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=args.workers, drop_last=True, pin_memory=True)

    opt = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.MultiStepLR(
        opt, milestones=args.lr_decay_epochs, gamma=args.lr_decay_gamma)
    scaler = torch.cuda.amp.GradScaler()

    out = Path(args.out) if args.out else Path(f"checkpoints/{args.model}/kitti.pth")
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"[{args.model}] train={len(train_ds)} val={len(val_ds)} "
          f"batch={args.batch} weights={weights} -> {out}")

    best = float("inf")
    start, best = ckpt_resume.resume(out, net, opt, sched, scaler, best)
    for epoch in range(start, args.epochs):
        net.train()
        t0, running, seen = time.time(), 0.0, 0
        for batch in train_ld:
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
        sched.step()

        if epoch % args.val_every == 0 or epoch == args.epochs - 1:
            ve = val_epe(adapter, val_ds, device, max_frames=len(val_ds))
            flag = "  *best" if ve < best else ""
            if ve < best:
                best = ve
                torch.save({"model": net.state_dict(), "model_name": args.model,
                            "epoch": epoch, "val_epe": ve}, out)
            print(f"[e{epoch}] train_loss {running/max(seen,1):.3f}  val_EPE {ve:.3f}  "
                  f"lr {opt.param_groups[0]['lr']:.2e}  ({time.time()-t0:.0f}s){flag}")

        ckpt_resume.save(out, epoch, net, opt, sched, scaler, best)

    ckpt_resume.finish(out)
    print(f"done -> {out}  (best val_EPE {best:.3f})")


if __name__ == "__main__":
    main()
