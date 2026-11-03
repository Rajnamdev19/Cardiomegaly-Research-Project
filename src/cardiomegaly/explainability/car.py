"""Cardiac Attention Ratio on a normalized Grad-CAM and binary ROI mask."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def calculate_cardiac_attention_ratio(
    normalized_activation: Tensor,
    binary_mask: Tensor,
    *,
    epsilon: float = 1e-8,
) -> float:
    """Return masked activation energy divided by total activation energy."""
    if not isinstance(normalized_activation, Tensor) or normalized_activation.ndim != 2:
        raise ValueError("normalized_activation must be a two-dimensional tensor")
    if not isinstance(binary_mask, Tensor) or binary_mask.ndim != 2:
        raise ValueError("binary_mask must be a two-dimensional tensor")
    if normalized_activation.shape != binary_mask.shape:
        raise ValueError("activation and mask must have the same shape")
    if normalized_activation.numel() == 0:
        raise ValueError("activation and mask must be non-empty")
    if not torch.isfinite(normalized_activation).all():
        raise ValueError("activation values must be finite")
    if torch.any(normalized_activation < 0) or torch.any(normalized_activation > 1):
        raise ValueError("normalized activation values must be within [0, 1]")
    if not torch.all((binary_mask == 0) | (binary_mask == 1)):
        raise ValueError("ROI mask values must be binary")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")

    activation = normalized_activation.to(dtype=torch.float64)
    mask = binary_mask.to(device=activation.device, dtype=torch.float64)
    total_energy = activation.sum()
    if total_energy.item() == 0 or mask.sum().item() == 0:
        return 0.0
    value = (activation * mask).sum() / (total_energy + epsilon)
    return min(1.0, max(0.0, float(value.item())))
