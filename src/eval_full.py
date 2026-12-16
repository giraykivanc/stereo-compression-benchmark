"""Unified re-evaluation of every model with per-scene metrics (revision, review items
C2/C3/M7/M10/m15).

For each (network, configuration, seed) it evaluates every dataset under two masks
(all valid pixels / non-occluded pixels) and stores per-scene COUNTS, so any aggregate
(mean over images, pooled over pixels, bad-tau, EPE, D1) can be recomputed later:

    experiments/per_scene.csv : model, cfg, seed, dataset, mask, frame,
                                n, sum_ae, bad1, bad2, bad3, d1

Configurations: the paper's models (baseline, prune*, int8-qat, distill, all seeds),
post-training quantization variants built from every baseline (bit-width, calibration
method, calibration draw), the SceneFlow-only models (synthetic -> real) in FP32 and
PTQ, and the recipe controls (ft40, ft150, kd-l0) once their checkpoints exist.

Datasets: kitti_val, kitti_val_gray (grayscale-converted KITTI-val), kitti12 (KITTI 2012
training, near domain), eth3d, mid_q
(Middlebury 2014 quarter), mid_h (half). Resumable: finished (cfg, seed, dataset)
triples are skipped. One process per network (shared `models` package).

    python -m src.eval_full --model anynet [--cfg ptq-w8a8 ...] [--datasets eth3d ...]
"""

import argparse
import csv
import gc
import itertools
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.compression import quantization as Q
from src.datasets.kitti2015 import Kitti2015, load_disp
from src.datasets.middlebury import read_pfm
from src.models.adapters import build_model, load_weights
from src.utils.metrics import valid_mask

OUT = Path("experiments/per_scene.csv")
FIELDS = ["model", "cfg", "seed", "dataset", "mask", "frame", "n", "sum_ae", "bad1", "bad2", "bad3", "d1"]
DATASETS = ["kitti_val", "kitti_val_gray", "kitti12", "eth3d", "mid_q", "mid_h"]
# final-epoch weights (selection-bias analysis) are evaluated on the main sets only
FINAL_DATASETS = ["kitti_val", "kitti12", "eth3d", "mid_q"]
TRAINED = ("baseline", "prune30", "prune50", "prune70", "int8-qat", "distill", "ft40", "ft150", "kd-l0")


def final_path(path):
    """Final-epoch weights kept by src.utils.resume.finish next to the best checkpoint."""
    path = Path(path)
    return path.with_name(f"{path.stem}_final{path.suffix}")
SEEDS = {"anynet": [0, 1, 2, 3, 4], "stereonet": [0, 1, 2, 3, 4], "mobilestereonet2d": [0, 1, 2]}
SF_CKPT = {"anynet": "checkpoints/anynet/sceneflow.pth", "stereonet": "checkpoints/stereonet/sceneflow.pth",
           "mobilestereonet2d": "checkpoints/mobilestereonet/MSNet2D_SF.ckpt"}
# calibration-sample study: W8A8 max calibration, 10 draws at each calibration-set size (crops)
CAL_MODELS, CAL_SIZES = ("anynet", "stereonet"), (50, 200)
# post-training quantization variants: name -> (w_bits, a_bits, calib, unsigned)
PTQ = {"ptq-w8a8": (8, 8, "max", False), "ptq-w8a8-pct": (8, 8, "pct", False),
       "ptq-w8a8-pct-u": (8, 8, "pct", True), "ptq-w6a8": (6, 8, "max", False),
       "ptq-w4a8": (4, 8, "max", False), "ptq-w4a8-pct-u": (4, 8, "pct", True)}


# ------------------------------------------------------------------ evaluation sets
def _rgb(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


class EvalSet(Dataset):
    """Returns left, right, disparity (all valid GT) and a non-occluded mask."""

    def __init__(self, name):
        self.name, self.items = name, []
        if name.startswith("kitti_val"):
            root = Path("data/kitti2015/training")
            for i in range(160, 200):
                f = f"{i:06d}_10"
                self.items.append((f, root / "image_2" / f"{f}.png", root / "image_3" / f"{f}.png",
                                   root / "disp_occ_0" / f"{f}.png", root / "disp_noc_0" / f"{f}.png"))
        elif name == "kitti12":
            # KITTI 2012 training set (194 scenes): same sensor family, never used for training
            # or selection -> near-domain test and untouched in-domain-like check
            root = Path("data/kitti2012/training")
            for i in range(194):
                f = f"{i:06d}_10"
                self.items.append((f, root / "colored_0" / f"{f}.png", root / "colored_1" / f"{f}.png",
                                   root / "disp_occ" / f"{f}.png", root / "disp_noc" / f"{f}.png"))
        else:
            root = Path({"eth3d": "data/ETH3D/two_view_training", "mid_q": "data/middlebury2014Q",
                         "mid_h": "data/middlebury2014H"}[name])
            for s in sorted(p for p in root.iterdir() if p.is_dir() and (p / "disp0GT.pfm").exists()):
                self.items.append((s.name, s / "im0.png", s / "im1.png", s / "disp0GT.pfm", s / "mask0nocc.png"))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        f, l, r, d, nm = self.items[i]
        left, right = _rgb(l), _rgb(r)
        if self.name == "kitti_val_gray":
            g = lambda im: np.repeat(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2)
            left, right = g(left), g(right)
        if self.name.startswith("kitti"):
            disp, noc = load_disp(str(d)), load_disp(str(nm)) > 0
        else:
            disp = read_pfm(str(d))
            noc = cv2.imread(str(nm), cv2.IMREAD_GRAYSCALE) == 255
        t = lambda im: torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float() / 255.0
        return {"left": t(left), "right": t(right), "disp": torch.from_numpy(disp),
                "noc": torch.from_numpy(noc), "frame": f}


def scene_counts(pred, gt, noc):
    out = {}
    for mname, m in (("all", valid_mask(gt)), ("noc", valid_mask(gt) & noc)):
        e = (pred[m] - gt[m]).abs()
        out[mname] = {"n": int(m.sum()), "sum_ae": float(e.sum()),
                      "bad1": int((e > 1).sum()), "bad2": int((e > 2).sum()), "bad3": int((e > 3).sum()),
                      "d1": int(((e > 3) & (e > 0.05 * gt[m].abs())).sum())}
    return out


# ------------------------------------------------------------------ model configurations
def paths(m, s):
    """Checkpoint paths of training seed s (seed 0 = the original runs)."""
    if s == 0:
        b = f"checkpoints/{m}"
        return {"base": f"{b}/kitti.pth", "prune30": f"{b}/prune30.pth", "prune50": f"{b}/prune50.pth",
                "prune70": f"{b}/prune70.pth", "int8-qat": f"{b}/int8_qat.pth", "distill": f"{b}/distill.pth",
                "ft40": f"{b}/controls/ft40.pth", "ft150": f"{b}/controls/ft150.pth",
                "kd-l0": f"{b}/controls/kd_l0.pth"}
    b = f"checkpoints/{m}/seeds"
    return {"base": f"{b}/kitti_s{s}.pth", "prune30": f"{b}/prune30_s{s}.pth", "prune50": f"{b}/prune50_s{s}.pth",
            "prune70": f"{b}/prune70_s{s}.pth", "int8-qat": f"{b}/int8_qat_s{s}.pth",
            "distill": f"{b}/distill_s{s}.pth", "ft40": f"checkpoints/{m}/controls/ft40_s{s}.pth",
            "ft150": f"checkpoints/{m}/controls/ft150_s{s}.pth", "kd-l0": f"checkpoints/{m}/controls/kd_l0_s{s}.pth"}


def configs(m):
    """All (cfg, seed) pairs whose checkpoints exist."""
    out = []
    for s in SEEDS[m]:
        p = paths(m, s)
        if not Path(p["base"]).exists():
            continue
        out.append(("baseline", s))
        out += [(c, s) for c in ("prune30", "prune50", "prune70", "int8-qat", "distill", "ft40", "ft150", "kd-l0")
                if Path(p[c]).exists()]
        out += [(c, s) for c in PTQ]
        if s == 0:
            out += [("ptq-w8a8-c1", 0), ("ptq-w8a8-c2", 0)]   # calibration-draw variance
            if m in CAL_MODELS:                               # calibration study (round-2 review)
                out += [(f"ptq-cal{n}-s{k}", 0) for n in CAL_SIZES for k in range(10)]
        out += [(f"{c}-final", s) for c in TRAINED
                if final_path(p["base"] if c == "baseline" else p[c]).exists()]
    if Path(SF_CKPT[m]).exists():
        out += [("sf-fp32", 0), ("sf-ptq-w8a8", 0)]
    return out


def calib_loader(source, seed):
    """25 batches of 2 random 256x512 crops, reproducible per calibration seed."""
    np.random.seed(seed)
    g = torch.Generator().manual_seed(seed)
    if source == "kitti":
        ds = Kitti2015(split="train", crop=(256, 512))
    else:
        from src.datasets.sceneflow_subset import FlyingThings3DSubset
        ds = FlyingThings3DSubset(split="train", crop=(256, 512))
    return DataLoader(ds, batch_size=2, shuffle=True, num_workers=0, generator=g)


def ptq(model, spec, source="kitti", seed=0, crops=50):
    w, a, calib, uns = spec
    Q.wrap_convs(model.net)
    Q.configure(model.net, w_bits=w, a_bits=a, calib=calib, unsigned=uns)
    loader, nb = calib_loader(source, seed), crops // 2
    # more crops than one pass over the training set: continue into further shuffled passes
    batches = itertools.chain.from_iterable(itertools.repeat(loader, -(-nb // len(loader))))
    Q.calibrate(model, batches, n_batches=nb)
    Q.set_quant(model.net, True)
    return model


def build(m, cfg, s, dev="cuda"):
    from src.compression.distill import build_student
    from src.compression.prune_finetune import prune
    p = paths(m, s)
    final = cfg.endswith("-final")
    if final:                                   # same model, final-epoch instead of best weights
        cfg = cfg[: -len("-final")]
        own = final_path(p["base"] if cfg == "baseline" else p[cfg])
        if cfg == "baseline":
            p = {**p, "base": own}
        else:
            p = {**p, cfg: own}
    if cfg in ("distill", "kd-l0"):
        net = build_student(m).to(dev)
        load_weights(net, m, p[cfg])
        return net.eval()
    net = build_model(m).to(dev)
    if cfg.startswith("sf-"):
        load_weights(net, m, SF_CKPT[m])
        return (ptq(net, PTQ["ptq-w8a8"], source="sceneflow") if cfg == "sf-ptq-w8a8" else net).eval()
    load_weights(net, m, p["base"])
    if cfg.startswith("prune"):
        prune(m, net.net, int(cfg[5:]) / 100)
        load_weights(net, m, p[cfg])
    elif cfg == "int8-qat":
        Q.wrap_convs(net.net)
        net.net.load_state_dict(torch.load(p[cfg], map_location="cpu", weights_only=False)["model"], strict=True)
        Q.set_quant(net.net, True)
    elif cfg in ("ft40", "ft150"):
        load_weights(net, m, p[cfg])
    elif cfg.startswith("ptq-cal"):
        n, k = map(int, re.fullmatch(r"ptq-cal(\d+)-s(\d+)", cfg).groups())
        ptq(net, PTQ["ptq-w8a8"], seed=k, crops=n)
    elif cfg.startswith("ptq-"):
        mm = re.fullmatch(r"(ptq-w8a8)-c(\d)", cfg)
        ptq(net, PTQ[mm.group(1)] if mm else PTQ[cfg], seed=int(mm.group(2)) if mm else 0)
    return net.eval()


# ------------------------------------------------------------------ main
def done_keys():
    if not OUT.exists():
        return set()
    with open(OUT, newline="", encoding="utf-8") as f:
        return {(r["model"], r["cfg"], r["seed"], r["dataset"]) for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(SEEDS))
    ap.add_argument("--cfg", nargs="*", default=None, help="restrict to these configurations")
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--list", action="store_true", help="print the configurations and exit")
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="restrict to these training seeds (e.g. skip a seed still training)")
    args = ap.parse_args()
    m = args.model
    todo = [(c, s) for c, s in configs(m) if (not args.cfg or c in args.cfg)
            and (args.seeds is None or s in args.seeds)]
    if args.list:
        print("\n".join(f"{c} s{s}" for c, s in todo)); return
    sets = {d: EvalSet(d) for d in args.datasets if (d != "mid_h" or Path("data/middlebury2014H").exists())
            and (d != "kitti12" or Path("data/kitti2012/training").exists())}
    new = not OUT.exists()
    torch.set_grad_enabled(True)   # pruning traces need autograd; disabled around inference
    for cfg, s in todo:
        done = done_keys()
        dsets = [d for d in sets if (m, cfg, str(s), d) not in done
                 and (not cfg.endswith("-final") or d in FINAL_DATASETS)]
        if not dsets:
            continue
        torch.manual_seed(0)
        net = build(m, cfg, s)
        for d in dsets:
            rows = []
            with torch.no_grad():
                for b in DataLoader(sets[d], batch_size=1, num_workers=2):
                    pred = net(b["left"].cuda(), b["right"].cuda())
                    pred = pred.squeeze(1) if pred.dim() == 4 else pred
                    c = scene_counts(pred[0], b["disp"][0].cuda(), b["noc"][0].cuda())
                    for mask, v in c.items():
                        rows.append({"model": m, "cfg": cfg, "seed": s, "dataset": d, "mask": mask,
                                     "frame": b["frame"][0], **v})
            with open(OUT, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                if new:
                    w.writeheader(); new = False
                w.writerows(rows)
            a = [r for r in rows if r["mask"] == "all"]
            d1 = 100 * np.mean([r["d1"] / max(r["n"], 1) for r in a])
            epe = np.mean([r["sum_ae"] / max(r["n"], 1) for r in a])
            print(f"{m} {cfg} s{s} {d}: D1 {d1:.2f}  EPE {epe:.3f}", flush=True)
        del net
        gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
