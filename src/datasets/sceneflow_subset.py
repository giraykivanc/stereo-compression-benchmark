"""FlyingThings3D_subset loader — SceneFlow self-pretraining set.

Layout (both tars extracted into data/, merged under one tree):
    data/FlyingThings3D_subset/<split>/image_clean/{left,right}/<id>.png
    data/FlyingThings3D_subset/<split>/disparity/{left,right}/<id>.pfm
where <split> is 'train' or 'val' and <id> is a 7-digit frame number.

Cleanpass, normal baseline (disparity range compatible with KITTI's 0-192 px).
Images are .png (any internal byte encoding decodes fine). We train on the LEFT
disparity, the standard convention. Returns raw [0,1] RGB tensors — model-specific
normalization is applied by src/models/adapters.StereoAdapter, not here.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.datasets.middlebury import read_pfm


class FlyingThings3DSubset(Dataset):
    def __init__(self, root="data/FlyingThings3D_subset", split="train",
                 crop=(256, 512)):
        base = Path(root) / split
        self.img_dir = base / "image_clean"
        self.disp_dir = base / "disparity"
        # Pair on frames that have left image + right image + left disparity.
        left_imgs = {p.stem for p in (self.img_dir / "left").glob("*.png")}
        right_imgs = {p.stem for p in (self.img_dir / "right").glob("*.png")}
        left_disp = {p.stem for p in (self.disp_dir / "left").glob("*.pfm")}
        self.ids = sorted(left_imgs & right_imgs & left_disp)
        if not self.ids:
            raise RuntimeError(
                f"No paired frames found under {base}. Is the subset extracted? "
                f"(images={len(left_imgs)}, disp={len(left_disp)})")
        self.crop = crop if split == "train" else None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        fid = self.ids[idx]
        left = cv2.cvtColor(cv2.imread(str(self.img_dir / "left" / f"{fid}.png")),
                            cv2.COLOR_BGR2RGB)
        right = cv2.cvtColor(cv2.imread(str(self.img_dir / "right" / f"{fid}.png")),
                             cv2.COLOR_BGR2RGB)
        # FlyingThings3D_subset stores LEFT disparity negative-signed (true
        # disparity is the magnitude, ~1-152 px). Negate to match the positive
        # 0-192 convention used everywhere else (KITTI, Middlebury, valid_mask).
        disp = -read_pfm(str(self.disp_dir / "left" / f"{fid}.pfm"))

        if self.crop is not None:
            ch, cw = self.crop
            h, w = disp.shape
            y = np.random.randint(0, h - ch + 1)
            x = np.random.randint(0, w - cw + 1)
            left, right = left[y:y+ch, x:x+cw], right[y:y+ch, x:x+cw]
            disp = disp[y:y+ch, x:x+cw]

        to_t = lambda im: torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float() / 255.0
        return {"left": to_t(left), "right": to_t(right),
                "disp": torch.from_numpy(disp.copy()), "frame": fid}
