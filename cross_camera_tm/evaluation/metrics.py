from __future__ import annotations

import dataclasses
from typing import Any, Callable

import torch
from torch import Tensor
from torch.nn import functional as F


def luminance(image: Tensor) -> Tensor:
    if image.ndim != 4 or image.shape[1] != 3:
        raise ValueError("Metrics expect BCHW RGB tensors.")
    weights = image.new_tensor([0.2126, 0.7152, 0.0722])[None, :, None, None]
    return (image * weights).sum(1, keepdim=True)


def _masked_mean(value: Tensor, mask: Tensor | None) -> Tensor:
    if mask is None:
        return value.flatten(1).mean(1)
    if mask.ndim == 3:
        mask = mask[:, None]
    mask = mask.to(value).clamp(0, 1)
    if mask.shape[1] == 1 and value.shape[1] != 1:
        mask = mask.expand(-1, value.shape[1], -1, -1)
    return (value * mask).flatten(1).sum(1) / mask.flatten(1).sum(1).clamp_min(1.0)


def windowed_ssim(
    first: Tensor,
    second: Tensor,
    *,
    window_size: int = 7,
    data_range: float = 1.0,
    eps: float = 1e-8,
) -> Tensor:
    """Differentiable local-window SSIM, returned per sample."""
    if first.shape != second.shape or first.ndim != 4:
        raise ValueError("SSIM inputs must be same-shaped BCHW tensors.")
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer.")
    kernel = min(window_size, 2 * min(first.shape[-2:]) - 1)
    kernel = max(1, kernel if kernel % 2 else kernel - 1)
    padding = kernel // 2
    mu_x = F.avg_pool2d(first, kernel, stride=1, padding=padding)
    mu_y = F.avg_pool2d(second, kernel, stride=1, padding=padding)
    sigma_x = F.avg_pool2d(first * first, kernel, 1, padding) - mu_x.square()
    sigma_y = F.avg_pool2d(second * second, kernel, 1, padding) - mu_y.square()
    sigma_xy = F.avg_pool2d(first * second, kernel, 1, padding) - mu_x * mu_y
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    score = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2) + eps
    )
    return score.flatten(1).mean(1).clamp(-1.0, 1.0)


def local_contrast(image: Tensor) -> Tensor:
    lum = luminance(image)
    local_mean = F.avg_pool2d(lum, 5, 1, 2)
    return (lum - local_mean).abs().flatten(1).mean(1)


def halo_proxy(image: Tensor, reference: Tensor | None = None) -> Tensor:
    lum = luminance(image)
    laplace = lum - F.avg_pool2d(lum, 3, 1, 1)
    if reference is None:
        return laplace.abs().flatten(1).mean(1)
    ref_laplace = luminance(reference) - F.avg_pool2d(luminance(reference), 3, 1, 1)
    return F.relu(laplace.abs() - ref_laplace.abs()).flatten(1).mean(1)


def banding_proxy(image: Tensor, bins: int = 64) -> Tensor:
    lum = luminance(image)
    # Repeated near-zero gradients in smooth regions are a deterministic proxy;
    # this is not presented as a learned banding detector.
    dx = (lum[..., 1:] - lum[..., :-1]).abs()
    dy = (lum[..., 1:, :] - lum[..., :-1, :]).abs()
    return 0.5 * ((dx < 1.0 / bins).float().flatten(1).mean(1) + (dy < 1.0 / bins).float().flatten(1).mean(1))


def chroma_drift(image: Tensor, reference: Tensor, eps: float = 1e-6) -> Tensor:
    chroma = image / image.sum(1, keepdim=True).clamp_min(eps)
    ref = reference / reference.sum(1, keepdim=True).clamp_min(eps)
    return (chroma - ref).abs().flatten(1).mean(1)


@dataclasses.dataclass
class ImageMetrics:
    global_luminance: float
    face_luminance: float | None
    clipping_ratio: float
    shadow_ratio: float
    chroma_drift: float
    local_contrast: float
    halo_proxy: float
    banding_proxy: float
    ssim_preservation: float
    lpips_preservation: float | None
    failure_severity: float
    hard_defect_rate: float
    compound_hard_defect_rate: float
    primary_iqa: float


def compute_image_metrics(
    image: Tensor,
    *,
    reference: Tensor | None = None,
    face_mask: Tensor | None = None,
    lpips_model: Callable[[Tensor, Tensor], Tensor] | None = None,
    target_midtone: float = 0.35,
    clipping_threshold: float = 0.99,
    shadow_threshold: float = 0.03,
    hard_thresholds: dict[str, float] | None = None,
) -> ImageMetrics:
    lum = luminance(image)
    global_lum = _masked_mean(lum, None)
    face_lum = _masked_mean(lum, face_mask) if face_mask is not None else None
    clip = (image.max(1, keepdim=True).values >= clipping_threshold).float().flatten(1).mean(1)
    shadow = (lum <= shadow_threshold).float().flatten(1).mean(1)
    local = local_contrast(image)
    halo = halo_proxy(image, reference)
    banding = banding_proxy(image)
    if reference is None:
        drift = image.new_zeros(image.shape[0])
        ssim = image.new_ones(image.shape[0])
        lpips_value = None
    else:
        drift = chroma_drift(image, reference)
        ssim = windowed_ssim(image, reference)
        lpips_value = None
        if lpips_model is not None:
            with torch.no_grad():
                result = lpips_model(image * 2 - 1, reference * 2 - 1)
            lpips_value = float(result.reshape(result.shape[0], -1).mean())
    severity_lum = face_lum if face_lum is not None else global_lum
    severity = (float(target_midtone) - severity_lum).clamp_min(0.0) / max(float(target_midtone), 1e-6)
    thresholds = {
        "clipping": 0.02,
        "shadow": 0.15,
        "chroma": 0.03,
        "halo": 0.03,
        "banding": 0.98,
        **(hard_thresholds or {}),
    }
    defect_flags = torch.stack(
        [
            clip > thresholds["clipping"],
            shadow > thresholds["shadow"],
            drift > thresholds["chroma"],
            halo > thresholds["halo"],
            banding > thresholds["banding"],
        ],
        dim=1,
    )
    hard_rate = defect_flags.float().mean(1)
    compound = defect_flags.any(1).float()
    # Transparent deterministic proxy; an independent arbiter remains separate.
    primary = 1.0 - (0.45 * severity + 0.25 * compound + 0.15 * drift.clamp_max(1) + 0.15 * (1 - ssim).clamp(0, 1))
    return ImageMetrics(
        global_luminance=float(global_lum.mean()),
        face_luminance=float(face_lum.mean()) if face_lum is not None else None,
        clipping_ratio=float(clip.mean()),
        shadow_ratio=float(shadow.mean()),
        chroma_drift=float(drift.mean()),
        local_contrast=float(local.mean()),
        halo_proxy=float(halo.mean()),
        banding_proxy=float(banding.mean()),
        ssim_preservation=float(ssim.mean()),
        lpips_preservation=lpips_value,
        failure_severity=float(severity.mean()),
        hard_defect_rate=float(hard_rate.mean()),
        compound_hard_defect_rate=float(compound.mean()),
        primary_iqa=float(primary.mean()),
    )
