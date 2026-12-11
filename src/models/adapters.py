"""Model factory + preprocessing adapters.

Each vendored net has its own input conventions (normalization, spatial-divisibility
padding, multi-scale list outputs). We keep the eval harness generic by wrapping every
net in a `StereoAdapter` that takes raw [0,1] RGB tensors and returns a single
[B, H, W] disparity map at the original resolution.
"""

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(__file__)

# ImageNet stats — the MobileStereoNet checkpoint (and AnyNet/StereoNet by convention)
# were trained on inputs normalized with these.
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]

# Per-model deep-supervision weights (finest/last output = 1.0). AnyNet & MSNet
# match their repos; StereoNet-X ships no loss, so [coarse, refined].
LOSS_WEIGHTS = {
    "anynet": [0.25, 0.5, 1.0],           # 3 outputs (SPN off)
    "stereonet": [0.7, 1.0],              # coarse, edge-refined
    "mobilestereonet2d": [0.5, 0.5, 0.7, 1.0],
}


def imagenet_normalize(x):
    """Match the StereoAdapter's normalization for raw-net (training) calls."""
    mean = x.new_tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(_IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


class StereoAdapter(nn.Module):
    """Wrap a raw stereo net with its required preprocessing.

    - normalize [0,1] RGB with ImageNet mean/std (optional),
    - pad top+right so H,W are multiples of `divisor` (nets downsample internally),
    - run, take the last element if the net returns a multi-scale list,
    - crop the padding back off.
    Returns a [B, H, W] disparity tensor at the original input resolution.
    """

    def __init__(self, net: nn.Module, divisor: int = 32, imagenet_norm: bool = True):
        super().__init__()
        self.net = net
        self.divisor = divisor
        self.imagenet_norm = imagenet_norm
        self.register_buffer("mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1))

    def _pad(self, x):
        _, _, h, w = x.shape
        d = self.divisor
        H = ((h + d - 1) // d) * d
        W = ((w + d - 1) // d) * d
        top, right = H - h, W - w
        # F.pad order is (left, right, top, bottom) — pad top and right, matching
        # MobileStereoNet's test convention so weights see the same alignment.
        return F.pad(x, (0, right, top, 0)), top, right

    def forward(self, left, right):
        if self.imagenet_norm:
            left = (left - self.mean) / self.std
            right = (right - self.mean) / self.std
        left, top, right_pad = self._pad(left)
        right, _, _ = self._pad(right)

        out = self.net(left, right)
        if isinstance(out, (list, tuple)):
            out = out[-1]
        if out.dim() == 4:  # [B,1,H,W] -> [B,H,W]
            out = out.squeeze(1)

        # crop the padding: top rows off the top, right_pad cols off the right
        w = out.shape[-1]
        return out[:, top:, : w - right_pad] if right_pad > 0 else out[:, top:, :]


def _load_mobilestereonet2d(maxdisp: int = 192) -> nn.Module:
    """Import the vendored MSNet2D (uses top-level `from models...` imports)."""
    msn_dir = os.path.join(_HERE, "mobilestereonet")
    if msn_dir not in sys.path:
        sys.path.insert(0, msn_dir)
    from models.MSNet2D import MSNet2D  # resolves to mobilestereonet/models/
    return MSNet2D(maxdisp)


def _load_anynet(maxdisp: int = 192) -> nn.Module:
    """Import the vendored AnyNet. SPN refinement OFF (custom CUDA ext won't build
    on Windows); disparity range is set by maxdisplist, so `maxdisp` is unused here.

    NOTE: AnyNet and MobileStereoNet both expose a top-level `models` package, so
    only one may be imported per process. Each runs in its own CLI invocation.
    """
    from types import SimpleNamespace
    any_dir = os.path.join(_HERE, "anynet")
    if any_dir not in sys.path:
        sys.path.insert(0, any_dir)
    from models.anynet import AnyNet  # resolves to anynet/models/
    args = SimpleNamespace(
        init_channels=1, maxdisplist=[12, 3, 3], spn_init_channels=8, nblocks=2,
        layers_3d=4, channels_3d=4, growth_rate=[4, 1, 1], with_spn=False)
    return AnyNet(args)


def _load_stereonet(maxdisp: int = 192) -> nn.Module:
    """Import the vendored StereoNet-X reimplementation (k=3 → /8 downsample)."""
    sn_dir = os.path.join(_HERE, "stereonet-x", "disparity", "models")
    if sn_dir not in sys.path:
        sys.path.insert(0, sn_dir)
    from stereonet_disp import StereoNet
    return StereoNet(k=3, r=3, maxdisp=maxdisp)


_LOADERS = {
    "mobilestereonet2d": _load_mobilestereonet2d,
    "anynet": _load_anynet,
    "stereonet": _load_stereonet,
}


def build_model(name: str, maxdisp: int = 192) -> StereoAdapter:
    """Return an eval-ready, preprocessing-wrapped model."""
    if name not in _LOADERS:
        raise NotImplementedError(
            f"'{name}' not wired yet — add it to _LOADERS in src/models/adapters.py "
            "(see src/models/README.md).")
    return StereoAdapter(_LOADERS[name](maxdisp), divisor=32)


def load_weights(model: StereoAdapter, name: str, ckpt_path: str) -> None:
    """Load a checkpoint into `model.net`, handling every format we produce/consume:

    - MobileStereoNet provided ckpts: {'epoch','model','optimizer'}, DataParallel
      'module.' prefix.
    - our self-trained ckpts: {'model': state_dict, 'model_name', 'epoch'} or a plain
      state_dict.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict) and isinstance(ckpt.get("model"), dict):
        sd = ckpt["model"]
    elif isinstance(ckpt, dict) and isinstance(ckpt.get("state_dict"), dict):
        sd = ckpt["state_dict"]
    else:
        sd = ckpt  # plain state_dict
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    model.net.load_state_dict(sd, strict=True)
