"""Middlebury 2014 (quarter resolution) — EVALUATION ONLY.

Never train on this set: it is the cross-domain generalization benchmark.
Expects data/middlebury2014Q/<scene>/{im0.png, im1.png, disp0GT.pfm, mask0nocc.png}.
"""

import re
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def read_pfm(path: str) -> np.ndarray:
    """Minimal PFM reader (Middlebury GT format). Returns float32 HxW."""
    with open(path, "rb") as f:
        header = f.readline().decode().rstrip()
        if header not in ("Pf", "PF"):
            raise ValueError(f"Not a PFM file: {path}")
        dims = f.readline().decode()
        while dims.startswith("#"):
            dims = f.readline().decode()
        w, h = map(int, re.findall(r"\d+", dims))
        scale = float(f.readline().decode().rstrip())
        data = np.fromfile(f, "<f" if scale < 0 else ">f")
    channels = 3 if header == "PF" else 1
    img = data.reshape(h, w, channels) if channels == 3 else data.reshape(h, w)
    img = np.flipud(img).astype(np.float32)  # PFM stores bottom-up
    img[~np.isfinite(img)] = 0.0             # inf = invalid in Middlebury GT
    return np.ascontiguousarray(img)


class Middlebury2014Q(Dataset):
    def __init__(self, root="data/middlebury2014Q"):
        self.scenes = sorted(p for p in Path(root).iterdir() if p.is_dir())

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, idx):
        s = self.scenes[idx]
        left = cv2.cvtColor(cv2.imread(str(s / "im0.png")), cv2.COLOR_BGR2RGB)
        right = cv2.cvtColor(cv2.imread(str(s / "im1.png")), cv2.COLOR_BGR2RGB)
        disp = read_pfm(str(s / "disp0GT.pfm"))

        to_t = lambda im: torch.from_numpy(im).permute(2, 0, 1).float() / 255.0
        return {"left": to_t(left), "right": to_t(right),
                "disp": torch.from_numpy(disp), "frame": s.name}
