"""KITTI 2015 stereo dataset loader.

Expects the standard layout under data/kitti2015/training/:
    image_2/  image_3/  disp_occ_0/
Uses a fixed train/val split: scenes 0-159 train, 160-199 val
(common practice since the official test server limits submissions).
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def load_disp(path: str) -> np.ndarray:
    """KITTI disparity PNGs are uint16, disparity = value / 256; 0 = invalid."""
    d = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32)
    return d / 256.0


class Kitti2015(Dataset):
    def __init__(self, root="data/kitti2015", split="train",
                 crop=(256, 512), augment=True):
        self.root = Path(root) / "training"
        ids = range(0, 160) if split == "train" else range(160, 200)
        self.frames = [f"{i:06d}_10" for i in ids]
        self.crop = crop if split == "train" else None
        self.augment = augment and split == "train"

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        f = self.frames[idx]
        left = cv2.cvtColor(cv2.imread(str(self.root / "image_2" / f"{f}.png")),
                            cv2.COLOR_BGR2RGB)
        right = cv2.cvtColor(cv2.imread(str(self.root / "image_3" / f"{f}.png")),
                             cv2.COLOR_BGR2RGB)
        disp = load_disp(str(self.root / "disp_occ_0" / f"{f}.png"))

        if self.crop is not None:
            ch, cw = self.crop
            h, w = disp.shape
            y = np.random.randint(0, h - ch + 1)
            x = np.random.randint(0, w - cw + 1)
            left, right = left[y:y+ch, x:x+cw], right[y:y+ch, x:x+cw]
            disp = disp[y:y+ch, x:x+cw]

        to_t = lambda im: torch.from_numpy(im).permute(2, 0, 1).float() / 255.0
        return {"left": to_t(left), "right": to_t(right),
                "disp": torch.from_numpy(disp), "frame": f}
