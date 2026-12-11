"""Stage 2 of KD compression: fine-tune the SceneFlow-pretrained student on KITTI
under a frozen full-size teacher (baseline kitti.pth).

Loss = hard-GT multiscale loss (sparse KITTI LiDAR pixels)
     + lambda_kd * smooth_l1(student_final, teacher_disp) over teacher-valid pixels.
The distillation term supplies DENSE supervision where KITTI GT is missing — the
whole point of KD here. Teacher runs frozen in eval mode (its final disparity only).

Student and teacher are the same architecture (same vendored `models` package), so
both load in one process. In-process --eval writes tag=distill rows to results.csv
for kitti_val + middlebury (+ eth3d if downloaded).

Usage:
    python -m src.compression.distill_kitti --model anynet    --epochs 300 --eval
    python -m src.compression.distill_kitti --model stereonet  --epochs 300 --eval
    python -m src.compression.distill_kitti --model mobilestereonet2d --epochs 300 --eval
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.compression.distill import build_student
from src.datasets.kitti2015 import Kitti2015
from src.datasets.middlebury import Middlebury2014Q
from src.evaluate import append_result, evaluate
from src.models.adapters import (LOSS_WEIGHTS, build_model, imagenet_normalize,
                                  load_weights)
from src.train_sceneflow import _as_bhw, multiscale_loss, val_epe
from src.utils.metrics import count_params, model_size_mb, valid_mask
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
    ap.add_argument("--lambda_kd", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--init", default=None,
                    help="student prior (default checkpoints/<model>/sceneflow_student.pth)")
    ap.add_argument("--teacher", default=None,
                    help="teacher weights (default checkpoints/<model>/kitti.pth)")
    ap.add_argument("--out", default=None,
                    help="checkpoint path (default checkpoints/<model>/distill.pth)")
    ap.add_argument("--val_every", type=int, default=10)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="one fwd+bwd step then exit")
    ap.add_argument("--tag", default="distill", help="results.csv tag")
    ap.add_argument("--seed", type=int, default=None, help="repeat-run seed (seed-0 runs were unseeded)")
    args = ap.parse_args()
    set_seed(args.seed)

    device = "cuda"
    torch.backends.cudnn.benchmark = True
    weights = LOSS_WEIGHTS[args.model]

    # student (trainable) initialized from its SceneFlow pretrain
    student = build_student(args.model).to(device)
    init = Path(args.init) if args.init else Path(f"checkpoints/{args.model}/sceneflow_student.pth")
    if init.exists():
        load_weights(student, args.model, str(init))
        print(f"[{args.model}] student init from {init}")
    else:
        print(f"[{args.model}] WARNING: no student prior at {init} — training from scratch")
    net = student.net

    # teacher (frozen, eval) — full-size baseline
    teacher = build_model(args.model).to(device)
    tpath = Path(args.teacher) if args.teacher else Path(f"checkpoints/{args.model}/kitti.pth")
    load_weights(teacher, args.model, str(tpath))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(f"[{args.model}] teacher from {tpath} "
          f"(student {count_params(net):,} params vs teacher {count_params(teacher.net):,})")

    train_ds = Kitti2015(split="train", crop=(256, 512))
    val_ds = Kitti2015(split="val")
    train_ld = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=args.workers, drop_last=True, pin_memory=True)

    opt = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.MultiStepLR(
        opt, milestones=args.lr_decay_epochs, gamma=args.lr_decay_gamma)
    scaler = torch.cuda.amp.GradScaler()

    out = Path(args.out) if args.out else Path(f"checkpoints/{args.model}/distill.pth")
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{args.model}] train={len(train_ds)} val={len(val_ds)} "
          f"lambda_kd={args.lambda_kd} -> {out}")

    best = float("inf")
    start, best = ckpt_resume.resume(out, net, opt, sched, scaler, best)
    for epoch in range(start, args.epochs):
        net.train()
        t0, run, run_kd, seen = time.time(), 0.0, 0.0, 0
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
                hard = multiscale_loss(out_list, gt, m, weights)
                with torch.no_grad():
                    t_out = teacher.net(L, R)
                    t_disp = _as_bhw(t_out[-1] if isinstance(t_out, (list, tuple)) else t_out)
                mt = valid_mask(t_disp)
                s_final = _as_bhw(out_list[-1] if isinstance(out_list, (list, tuple)) else out_list)
                kd = torch.nn.functional.smooth_l1_loss(s_final[mt], t_disp[mt]) \
                    if mt.sum() > 0 else hard.new_zeros(())
                loss = hard + args.lambda_kd * kd
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run += hard.item(); run_kd += float(kd); seen += 1
            if args.smoke:
                print(f"  SMOKE ok: hard={hard.item():.3f} kd={float(kd):.3f} "
                      f"n_out={len(out_list) if isinstance(out_list,(list,tuple)) else 1} "
                      f"teacher_valid_px={int(mt.sum().item())}")
                return
        sched.step()

        if epoch % args.val_every == 0 or epoch == args.epochs - 1:
            ve = val_epe(student, val_ds, device, max_frames=len(val_ds))
            flag = "  *best" if ve < best else ""
            if ve < best:
                best = ve
                torch.save({"model": net.state_dict(), "model_name": args.model,
                            "epoch": epoch, "val_epe": ve}, out)
            print(f"[e{epoch}] hard {run/max(seen,1):.3f} kd {run_kd/max(seen,1):.3f} "
                  f"val_EPE {ve:.3f} lr {opt.param_groups[0]['lr']:.2e} "
                  f"({time.time()-t0:.0f}s){flag}")

        ckpt_resume.save(out, epoch, net, opt, sched, scaler, best)

    ckpt_resume.finish(out)
    print(f"done -> {out}  (best val_EPE {best:.3f})")

    if args.eval:
        load_weights(student, args.model, str(out))  # best checkpoint
        evals = [("kitti_val", Kitti2015(split="val")), ("middlebury", Middlebury2014Q())]
        if Path("data/ETH3D/two_view_training").exists():
            from src.datasets.eth3d import ETH3DLowRes
            evals.append(("eth3d", ETH3DLowRes()))
        for dsname, ds in evals:
            res = evaluate(student, ds)
            row = {"date": datetime.now().strftime("%Y-%m-%d %H:%M"),
                   "model": args.model, "tag": args.tag, "dataset": dsname,
                   **{k: round(v, 3) for k, v in res.items()},
                   "params": count_params(net), "size_mb": round(model_size_mb(student), 2),
                   "ckpt": str(out)}
            append_result(row)
            print(row)


if __name__ == "__main__":
    main()
