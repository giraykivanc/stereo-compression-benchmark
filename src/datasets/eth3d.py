"""ETH3D two-view (low-res) stereo — EVALUATION ONLY (third generalization domain).

Never train on this set. ETH3D adopts the Middlebury GT layout, so each scene folder
has {im0.png, im1.png, disp0GT.pfm, mask0nocc.png}. mask0nocc marks non-occluded
valid pixels (255); GT uses inf for invalid (zeroed by read_pfm). We additionally
zero out occluded/invalid pixels via the nocc mask so valid_mask() ignores them.

Expects data/ETH3D/two_view_training/<scene>/{im0.png, im1.png, disp0GT.pfm, mask0nocc.png}.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.datasets.middlebury import read_pfm


class ETH3DLowRes(Dataset):
    def __init__(self, root="data/ETH3D/two_view_training"):
        self.scenes = sorted(
            p for p in Path(root).iterdir()
            if p.is_dir() and (p / "disp0GT.pfm").exists())

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, idx):
        s = self.scenes[idx]
        left = cv2.cvtColor(cv2.imread(str(s / "im0.png")), cv2.COLOR_BGR2RGB)
        right = cv2.cvtColor(cv2.imread(str(s / "im1.png")), cv2.COLOR_BGR2RGB)
        disp = read_pfm(str(s / "disp0GT.pfm"))

        mask_path = s / "mask0nocc.png"
        if mask_path.exists():
            nocc = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            disp = np.where(nocc == 255, disp, 0.0).astype(np.float32)

        to_t = lambda im: torch.from_numpy(im).permute(2, 0, 1).float() / 255.0
        return {"left": to_t(left), "right": to_t(right),
                "disp": torch.from_numpy(np.ascontiguousarray(disp)), "frame": s.name}
