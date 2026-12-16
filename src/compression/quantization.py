"""Simulated INT8 quantization (fake-quant) for the stereo nets.

Why simulated: these nets' custom cost-volume construction and 3D convs don't export
cleanly to fbgemm (CPU) or TensorRT (GPU) graph-mode quantization. Fake-quant runs in
FP32 on GPU but rounds weights/activations to the INT8 grid, so it faithfully measures
the ACCURACY and cross-domain generalization impact of INT8, plus the 4x SIZE reduction
(analytical). It does NOT give real INT8 latency (documented limitation).

Scheme:
  - weights: per-output-channel symmetric INT8 (scale = max|W_c| / 127),
  - activations: per-tensor symmetric INT8, calibrated (running max over calib batches),
  - disparity head (out_channels == 1 convs) kept in FP32 (precision-sensitive),
  - STE round -> supports both PTQ (calibrate only) and QAT (fine-tune).

Usage: wrap_convs(model) -> calibrate(model, loader, n) -> set_quant(model, True) -> eval.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class _RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):
        return g                      # straight-through estimator


def _fake_quant(x, scale, qmax):
    if scale is None:
        return x
    scale = scale.clamp_min(1e-12)
    return torch.clamp(_RoundSTE.apply(x / scale), -qmax - 1, qmax) * scale


_CONV_TYPES = (nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d, nn.ConvTranspose3d)


class QuantConv(nn.Module):
    """Wrap a (transposed) Conv2d/3d: fake-quant its input activation (per-tensor) and
    weight (per-out-channel). Modes: calibrating (record act range), quant (apply)."""

    def __init__(self, conv, n_bits=8):
        super().__init__()
        self.conv = conv
        self.qmax = 2 ** (n_bits - 1) - 1          # 127 (weights and activations)
        self.w_bits = self.a_bits = n_bits
        # optional calibration variants (configure()); plain attributes, not buffers, so
        # QAT checkpoints keep loading strictly. Defaults = the paper's main scheme.
        self.a_qmax = self.qmax
        self.calib = "max"                         # "max" | "pct" (percentile of |x|)
        self.pct = 99.99
        self.unsigned = False                      # unsigned act grid if calibrated min >= 0
        self.act_min = None
        self.act_pct = None
        self.transpose = isinstance(conv, (nn.ConvTranspose2d, nn.ConvTranspose3d))
        self.is3d = isinstance(conv, (nn.Conv3d, nn.ConvTranspose3d))
        # weight layout: normal conv [out, in, *k] -> out=dim0; transpose [in, out, *k]
        # -> out=dim1. Per-out-channel scale reduces all other dims.
        nd = conv.weight.dim()
        self.scale_dims = [d for d in range(nd) if d != (1 if self.transpose else 0)]
        self.calibrating = False
        self.quant = False
        self.register_buffer("act_max", torch.zeros(()))

    def _weight_scale(self):
        w = self.conv.weight.detach()
        return w.abs().amax(dim=self.scale_dims, keepdim=True) / self.qmax

    def forward(self, x):
        if self.calibrating:
            self.act_max = torch.maximum(self.act_max, x.detach().abs().max())
            mn = x.detach().min()
            self.act_min = mn if self.act_min is None else torch.minimum(self.act_min, mn)
            if self.calib == "pct":
                v = x.detach().abs().flatten()
                if v.numel() > 2 ** 22:            # subsample for the quantile
                    v = v[torch.randint(v.numel(), (2 ** 22,), device=v.device)]
                q = torch.quantile(v.float(), self.pct / 100)
                self.act_pct = q if self.act_pct is None else torch.maximum(self.act_pct, q)
        if self.quant:
            c = self.conv
            rng = self.act_pct if (self.calib == "pct" and self.act_pct is not None) else self.act_max
            if self.unsigned and self.act_min is not None and self.act_min >= 0:
                levels = 2 * self.a_qmax + 1       # e.g. 255 for 8 bits
                sc = (rng / levels).clamp_min(1e-12)
                x = torch.clamp(_RoundSTE.apply(x / sc), 0, levels) * sc
            else:
                x = _fake_quant(x, rng / self.a_qmax, self.a_qmax)
            wq = _fake_quant(c.weight, self._weight_scale(), self.qmax)
            if self.transpose:
                fn = F.conv_transpose3d if self.is3d else F.conv_transpose2d
                return fn(x, wq, c.bias, c.stride, c.padding, c.output_padding,
                          c.groups, c.dilation)
            fn = F.conv3d if self.is3d else F.conv2d
            return fn(x, wq, c.bias, c.stride, c.padding, c.dilation, c.groups)
        return self.conv(x)


def wrap_convs(model, skip_head=True):
    """Replace every (transposed) conv with a QuantConv, except out_channels==1 convs
    (the disparity heads) when skip_head. Returns the number wrapped."""
    n = 0
    for name, child in list(model.named_children()):
        if isinstance(child, _CONV_TYPES):
            if skip_head and child.out_channels == 1:
                continue
            setattr(model, name, QuantConv(child))
            n += 1
        else:
            n += wrap_convs(child, skip_head)
    return n


def configure(model, w_bits=8, a_bits=8, calib="max", pct=99.99, unsigned=False):
    """Post-training variants (call after wrap_convs, before calibrate): weight/activation
    bit-widths, max or percentile activation calibration, unsigned activation grid."""
    for m in model.modules():
        if isinstance(m, QuantConv):
            m.w_bits, m.a_bits = w_bits, a_bits
            m.qmax = 2 ** (w_bits - 1) - 1
            m.a_qmax = 2 ** (a_bits - 1) - 1
            m.calib, m.pct, m.unsigned = calib, pct, unsigned


def _set_flag(model, attr, val):
    for m in model.modules():
        if isinstance(m, QuantConv):
            setattr(m, attr, val)


def calibrate(adapter, loader, device="cuda", n_batches=25):
    """Record activation ranges over a few batches (no quant applied yet)."""
    _set_flag(adapter, "calibrating", True)
    _set_flag(adapter, "quant", False)
    adapter.eval()
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= n_batches:
                break
            adapter(batch["left"].to(device), batch["right"].to(device))
    _set_flag(adapter, "calibrating", False)


def set_quant(model, on=True):
    _set_flag(model, "quant", on)


def quantized_size_mb(model):
    """Analytical size: quantized-conv weights at w_bits/8 bytes, everything else FP32."""
    q_bytes = {}
    bytes_ = 0
    for m in model.modules():
        if isinstance(m, QuantConv):
            q_bytes[id(m.conv.weight)] = m.w_bits / 8
    for p in model.parameters():
        bytes_ += p.numel() * q_bytes.get(id(p), 4)
    return bytes_ / 1024 ** 2
