"""Prune -> fine-tune -> (eval separately) for one (model, ratio) cell.

Protocol:
  1. build model, load KITTI baseline (checkpoints/<model>/kitti.pth),
  2. one-shot L1 structured prune at --ratio (disparity heads ignored),
  3. fine-tune on KITTI to recover (init = pruned weights, lower lr),
  4. save best-val checkpoint to checkpoints/<model>/prune<pct>.pth.
Then evaluate with:  python -m src.evaluate --model <m> --ckpt <ckpt> --dataset ... --tag prune<pct>

Structured pruning changes channel counts, so the pruned net is a genuinely smaller
architecture (fewer params/MACs), not a masked one.
"""

import argparse
import time
from pathlib import Path

import torch
import torch_pruning as tp
from torch.utils.data import DataLoader

from src.datasets.kitti2015 import Kitti2015
from src.models.adapters import (LOSS_WEIGHTS, build_model, imagenet_normalize,
                                  load_weights)
from src.train_sceneflow import multiscale_loss, val_epe
from src.utils.metrics import count_params, valid_mask
from src.utils.seed import set_seed
from src.utils import resume as ckpt_resume


def ignored_layers_for(name, net):
    """Layers whose output channels are structurally fixed (disparity heads /
    cost-volume shaping) and must not be pruned."""
    if name == "stereonet":
        return [net.conv3d_alone, net.edge_aware_refinements[0].conv2d_out]
    if name == "anynet":
        # final conv of each 3D cost-postprocess stage produces the cost volume
        return [net.volume_postprocess[i][-1] for i in range(len(net.volume_postprocess))]
    if name == "mobilestereonet2d":
        return [net.classif0[-1], net.classif1[-1], net.classif2[-1], net.classif3[-1]]
    return []


def prune(name, net, ratio, device=None):
    net.eval()
    device = device or next(net.parameters()).device
    L = torch.rand(1, 3, 256, 512, device=device)
    R = torch.rand(1, 3, 256, 512, device=device)
    imp = tp.importance.MagnitudeImportance(p=1)
    pruner = tp.pruner.MagnitudePruner(
        net, example_inputs=(L, R), importance=imp, pruning_ratio=ratio,
        ignored_layers=ignored_layers_for(name, net))
    pruner.step()
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["anynet", "stereonet", "mobilestereonet2d"])
    ap.add_argument("--ratio", type=float, required=True, help="channel fraction removed, e.g. 0.5")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4, help="recovery lr (< baseline)")
    ap.add_argument("--lr_decay_epochs", type=int, nargs="+", default=[200])
    ap.add_argument("--lr_decay_gamma", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--maxdisp", type=int, default=192)
    ap.add_argument("--val_every", type=int, default=10)
    ap.add_argument("--smoke", action="store_true", help="prune + one fwd/bwd step then exit")
    ap.add_argument("--baseline", default=None, help="KITTI baseline to prune (default checkpoints/<model>/kitti.pth)")
    ap.add_argument("--out", default=None, help="checkpoint path (default checkpoints/<model>/prune<pct>.pth)")
    ap.add_argument("--seed", type=int, default=None, help="repeat-run seed (seed-0 runs were unseeded)")
    args = ap.parse_args()
    set_seed(args.seed)

    device = "cuda"
    torch.backends.cudnn.benchmark = True
    pct = int(round(args.ratio * 100))

    adapter = build_model(args.model, args.maxdisp).to(device)
    load_weights(adapter, args.model, args.baseline or f"checkpoints/{args.model}/kitti.pth")
    net = adapter.net
    p0 = count_params(net)

    prune(args.model, net, args.ratio, device)
    p1 = count_params(net)
    print(f"[{args.model} prune{pct}] params {p0} -> {p1} ({100*p1/p0:.1f}% kept)")

    weights = LOSS_WEIGHTS.get(args.model, [1.0])
    train_ds = Kitti2015(split="train", crop=(256, 512))
    val_ds = Kitti2015(split="val")
    train_ld = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=args.workers, drop_last=True, pin_memory=True)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=args.lr_decay_epochs,
                                                 gamma=args.lr_decay_gamma)
    scaler = torch.cuda.amp.GradScaler()
    out = Path(args.out) if args.out else Path(f"checkpoints/{args.model}/prune{pct}.pth")
    out.parent.mkdir(parents=True, exist_ok=True)

    # pruned-model val-EPE BEFORE recovery (how much the prune hurt)
    print(f"[{args.model} prune{pct}] pre-recovery val_EPE {val_epe(adapter, val_ds, device, len(val_ds)):.3f}")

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
            running += loss.item(); seen += 1
            if args.smoke:
                print(f"  SMOKE ok: pruned-net train step loss={loss.item():.3f} "
                      f"n_outputs={len(out_list) if isinstance(out_list,(list,tuple)) else 1}")
                return
        sched.step()
        if epoch % args.val_every == 0 or epoch == args.epochs - 1:
            ve = val_epe(adapter, val_ds, device, len(val_ds))
            flag = "  *best" if ve < best else ""
            if ve < best:
                best = ve
                # save the whole pruned module (arch changed) + state for eval reload
                torch.save({"model": net.state_dict(), "model_name": args.model,
                            "epoch": epoch, "val_epe": ve, "ratio": args.ratio}, out)
            print(f"[e{epoch}] train_loss {running/max(seen,1):.3f}  val_EPE {ve:.3f}  "
                  f"lr {opt.param_groups[0]['lr']:.2e}  ({time.time()-t0:.0f}s){flag}")
        ckpt_resume.save(out, epoch, net, opt, sched, scaler, best)

    ckpt_resume.finish(out)
    print(f"done -> {out}  (best val_EPE {best:.3f})")


if __name__ == "__main__":
    main()
