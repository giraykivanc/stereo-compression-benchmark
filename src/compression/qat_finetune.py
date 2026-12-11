"""INT8 QAT: fine-tune with fake-quant active to recover PTQ accuracy loss.

For cells where PTQ costs real accuracy (AnyNet, StereoNet). Wrap convs -> calibrate
(init activation scales) -> set_quant(True) -> fine-tune weights through the STE round.
Activation scales stay fixed from calibration; per-channel weight scales are recomputed
each step so weights adapt to the INT8 grid. In-process eval writes int8-qat rows.
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.compression import quantization as Q
from src.datasets.kitti2015 import Kitti2015
from src.datasets.middlebury import Middlebury2014Q
from src.evaluate import append_result, evaluate
from src.models.adapters import (LOSS_WEIGHTS, build_model, imagenet_normalize,
                                  load_weights)
from src.train_sceneflow import multiscale_loss, val_epe
from src.utils.metrics import count_params, valid_mask
from src.utils.seed import set_seed
from src.utils import resume as ckpt_resume


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["anynet", "stereonet", "mobilestereonet2d"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_decay_epochs", type=int, nargs="+", default=[30])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--calib_batches", type=int, default=25)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--baseline", default=None, help="KITTI baseline to quantize (default checkpoints/<model>/kitti.pth)")
    ap.add_argument("--out", default=None, help="checkpoint path (default checkpoints/<model>/int8_qat.pth)")
    ap.add_argument("--tag", default="int8-qat", help="results.csv tag")
    ap.add_argument("--seed", type=int, default=None, help="repeat-run seed (seed-0 runs were unseeded)")
    args = ap.parse_args()
    set_seed(args.seed)

    device = "cuda"
    torch.backends.cudnn.benchmark = True

    adapter = build_model(args.model).to(device)
    load_weights(adapter, args.model, args.baseline or f"checkpoints/{args.model}/kitti.pth")
    net = adapter.net
    weights = LOSS_WEIGHTS[args.model]

    train_ds = Kitti2015(split="train", crop=(256, 512))
    val_ds = Kitti2015(split="val")
    train_ld = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=args.workers, drop_last=True, pin_memory=True)

    nw = Q.wrap_convs(net)
    Q.calibrate(adapter, DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=0),
                n_batches=args.calib_batches)
    Q.set_quant(net, True)
    print(f"[{args.model} int8-qat] wrapped {nw} convs, "
          f"pre-QAT val_EPE {val_epe(adapter, val_ds, device, len(val_ds)):.3f}")

    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=args.lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=args.lr_decay_epochs, gamma=0.1)
    scaler = torch.cuda.amp.GradScaler()
    best = float("inf")
    out = Path(args.out) if args.out else Path(f"checkpoints/{args.model}/int8_qat.pth")
    start, best = ckpt_resume.resume(out, net, opt, sched, scaler, best)

    for epoch in range(start, args.epochs):
        net.train()
        t0, run, seen = time.time(), 0.0, 0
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
            run += loss.item(); seen += 1
            if args.smoke:
                print(f"  SMOKE qat: loss={loss.item():.3f}"); return
        sched.step()
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            ve = val_epe(adapter, val_ds, device, len(val_ds))
            if ve < best:
                best = ve
                torch.save({"model": net.state_dict(), "model_name": args.model}, out)
            print(f"[e{epoch}] loss {run/max(seen,1):.3f} val_EPE {ve:.3f} "
                  f"lr {opt.param_groups[0]['lr']:.1e} ({time.time()-t0:.0f}s)")

        ckpt_resume.save(out, epoch, net, opt, sched, scaler, best)

    ckpt_resume.finish(out)
    print(f"done -> {out} (best val_EPE {best:.3f})")

    if args.eval:
        # evaluate the BEST checkpoint (as pruning/KD do), not the last-epoch weights in memory
        # (bug until 2026-12-11; see runs.md and src/reeval_qat.py)
        net.load_state_dict(torch.load(out, map_location="cpu", weights_only=False)["model"])
        evals = [("kitti_val", val_ds), ("middlebury", Middlebury2014Q())]
        if Path("data/ETH3D/two_view_training").exists():
            from src.datasets.eth3d import ETH3DLowRes
            evals.append(("eth3d", ETH3DLowRes()))
        for dsname, ds in evals:
            res = evaluate(adapter, ds)
            row = {"date": datetime.now().strftime("%Y-%m-%d %H:%M"),
                   "model": args.model, "tag": args.tag, "dataset": dsname,
                   **{k: round(v, 3) for k, v in res.items()},
                   "params": count_params(net), "size_mb": round(Q.quantized_size_mb(net), 2),
                   "ckpt": str(out)}
            append_result(row)
            print(row)


if __name__ == "__main__":
    main()
