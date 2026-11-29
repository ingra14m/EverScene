#!/usr/bin/env python3
"""Per-frame image metrics (PSNR, SSIM, LPIPS) shared by the streaming runner and the
baseline evaluators, with optional DyCheck covisibility masks."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def png8(tensor: torch.Tensor) -> torch.Tensor:
    """Match torchvision.save_image's half-up uint8 path before metric computation."""
    return torch.floor(tensor.clamp(0, 1) * 255.0 + 0.5) / 255.0


def frame_psnr(pred: torch.Tensor, target: torch.Tensor,
               masks: torch.Tensor | None = None) -> list[float]:
    """Per-frame PSNR, with DyCheck masks applied before the pixel mean."""
    pixel_mse = (pred - target).square().mean(dim=1)
    values = []
    for i in range(pred.shape[0]):
        if masks is None:
            mse = pixel_mse[i].mean()
        else:
            if not bool(masks[i].any()):
                values.append(float("nan"))
                continue
            mse = pixel_mse[i][masks[i]].mean()
        values.append(float(-10.0 * torch.log10(mse.clamp_min(1e-12))))
    return values


def frame_lpips(pred: torch.Tensor, target: torch.Tensor, network,
                masks: torch.Tensor | None = None) -> list[float]:
    """Per-frame LPIPS; DyCheck blacks out pixels outside the covisibility mask.

    Inputs are [0, 1] and are mapped to [-1, 1] here: that is the convention the
    LPIPS weights were calibrated for. Note 3DGS's ``metrics.py`` feeds its
    ``lpipsPyTorch`` (same Zhang v0.1 weights) raw [0, 1], which shifts the score by
    roughly +.007 (alex) / -.010 (vgg); these numbers are therefore not directly
    comparable to 3DGS-family tables.
    """
    if masks is not None:
        mask = masks[:, None].to(dtype=pred.dtype)
        pred, target = pred * mask, target * mask
    values = network(pred * 2.0 - 1.0, target * 2.0 - 1.0)
    return [float(v) for v in values.reshape(-1)]


def frame_ssim(pred: torch.Tensor, target: torch.Tensor,
               masks: torch.Tensor | None = None) -> list[float]:
    """Per-frame SSIM, numerically identical to 3DGS ``utils/loss_utils.ssim``.

    Verified bit-exact against `third_party/gaussian-splatting` (11x11 Gaussian
    window, sigma 1.5, C1=.01^2, C2=.03^2, padding win//2, per-channel groups,
    inputs in [0, 1]).

    Masked variant averages the SSIM *map* over covisible pixels. Masking the
    inputs instead — the trick that works for PSNR and LPIPS — would corrupt the
    local windowed statistics at the mask boundary, so it is not used here.
    """
    from memento.training.losses import _gaussian_window  # lazy: torch import cost

    window = _gaussian_window(11, 1.5).to(dtype=pred.dtype, device=pred.device)
    c = pred.shape[1]
    win = window[None, None].expand(c, 1, *window.shape).contiguous()
    pad = window.shape[-1] // 2
    mu_x = F.conv2d(pred, win, padding=pad, groups=c)
    mu_y = F.conv2d(target, win, padding=pad, groups=c)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sigma_x2 = F.conv2d(pred * pred, win, padding=pad, groups=c) - mu_x2
    sigma_y2 = F.conv2d(target * target, win, padding=pad, groups=c) - mu_y2
    sigma_xy = F.conv2d(pred * target, win, padding=pad, groups=c) - mu_xy
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2))
    values = []
    for i in range(pred.shape[0]):
        if masks is None:
            values.append(float(ssim_map[i].mean()))
        elif not bool(masks[i].any()):
            values.append(float("nan"))
        else:
            values.append(float(ssim_map[i].mean(dim=0)[masks[i]].mean()))
    return values


# Every appearance metric a record may carry. Missing keys are skipped per scope, so
# records with only psnr + lpips still summarize.
METRIC_KEYS = ("psnr", "ssim", "lpips", "lpips_alex", "lpips_vgg")
