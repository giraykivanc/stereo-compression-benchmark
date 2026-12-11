"""Stereo accuracy metrics: EPE and D1-all, computed on valid-disparity pixels."""

import torch


def epe(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> float:
    """Mean end-point error over valid pixels.

    pred, gt: (B, H, W) disparity maps. mask: (B, H, W) bool, True = valid GT.
    """
    if mask.sum() == 0:
        return float("nan")
    return (pred[mask] - gt[mask]).abs().mean().item()


def d1_all(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor,
           abs_thresh: float = 3.0, rel_thresh: float = 0.05) -> float:
    """KITTI D1-all: fraction of valid pixels whose error exceeds BOTH
    abs_thresh pixels and rel_thresh * |gt|. Returned as percentage."""
    if mask.sum() == 0:
        return float("nan")
    err = (pred[mask] - gt[mask]).abs()
    bad = (err > abs_thresh) & (err > rel_thresh * gt[mask].abs())
    return 100.0 * bad.float().mean().item()


def valid_mask(gt: torch.Tensor, max_disp: float = 192.0) -> torch.Tensor:
    """Valid GT pixels: disparity in (0, max_disp)."""
    return (gt > 0) & (gt < max_disp)


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model: torch.nn.Module) -> float:
    """Size of parameters + buffers in MB (as stored, respects dtype)."""
    size = sum(p.numel() * p.element_size() for p in model.parameters())
    size += sum(b.numel() * b.element_size() for b in model.buffers())
    return size / 1024**2
