"""Mid-training resume for the KITTI-stage training scripts.

Every epoch, the full training state (weights, optimizer, LR scheduler, AMP scaler,
epoch, best val-EPE, RNG states) is written atomically to `<out>.last`. If that file
exists when a script starts, training resumes from the next epoch automatically, so an
interrupted step loses at most one epoch. The file is deleted when the step finishes,
so a later fresh run with the same --out never picks up stale state.
"""

import os
import random
from pathlib import Path

import numpy as np
import torch


def _last(out):
    return Path(f"{out}.last")


def resume(out, net, opt, sched, scaler, best):
    """Load `<out>.last` if present. Returns (start_epoch, best)."""
    p = _last(out)
    if not p.exists():
        return 0, best
    s = torch.load(p, map_location="cpu", weights_only=False)
    net.load_state_dict(s["net"])
    opt.load_state_dict(s["opt"])
    sched.load_state_dict(s["sched"])
    scaler.load_state_dict(s["scaler"])
    torch.set_rng_state(s["rng_torch"])
    if torch.cuda.is_available() and s.get("rng_cuda") is not None:
        torch.cuda.set_rng_state_all(s["rng_cuda"])
    np.random.set_state(s["rng_np"])
    random.setstate(s["rng_py"])
    print(f"RESUMED from {p} at epoch {s['epoch'] + 1} (best val_EPE {s['best']:.3f})")
    return s["epoch"] + 1, s["best"]


def save(out, epoch, net, opt, sched, scaler, best):
    """Atomically write the training state after `epoch` completed."""
    p = _last(out)
    tmp = Path(f"{p}.tmp")
    torch.save({"epoch": epoch, "best": best, "net": net.state_dict(),
                "opt": opt.state_dict(), "sched": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "rng_torch": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "rng_np": np.random.get_state(), "rng_py": random.getstate()}, tmp)
    os.replace(tmp, p)  # atomic: a kill mid-write never corrupts the last good state


def finish(out):
    """Training step completed: keep the final-epoch weights as `<out stem>_final.pth`
    (to measure checkpoint-selection bias against the best-val checkpoint), then drop the
    resume state."""
    p = _last(out)
    if p.exists():
        s = torch.load(p, map_location="cpu", weights_only=False)
        out = Path(out)
        torch.save({"model": s["net"], "epoch": s["epoch"]}, out.with_name(f"{out.stem}_final{out.suffix}"))
    p.unlink(missing_ok=True)
