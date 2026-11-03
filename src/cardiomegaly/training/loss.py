"""Unweighted binary cross-entropy loss for raw model logits."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class BCEWithLogitsLossManager:
    """Validate labels/logits and calculate float32 BCEWithLogitsLoss."""

    def __init__(self) -> None:
        self._loss = nn.BCEWithLogitsLoss()

    def compute(self, logits: Tensor, targets: Tensor) -> Tensor:
        if logits.ndim != 2 or logits.shape[1] != 1:
            raise ValueError(
                f"Expected logits with shape (batch_size, 1), got {tuple(logits.shape)}"
            )
        if targets.numel() != logits.shape[0]:
            raise ValueError(
                "Target shape must contain exactly one label per logit; "
                f"got {tuple(targets.shape)} for logits {tuple(logits.shape)}"
            )
        normalized_targets = targets.to(
            device=logits.device, dtype=torch.float32
        ).reshape(logits.shape)
        if not torch.isfinite(normalized_targets).all() or not torch.all(
            (normalized_targets == 0) | (normalized_targets == 1)
        ):
            raise ValueError("Binary targets must be finite values in {0, 1}")
        loss = self._loss(logits, normalized_targets)
        if not isinstance(loss, Tensor):
            raise TypeError("BCEWithLogitsLoss did not return a tensor")
        return loss

    def __call__(self, logits: Tensor, targets: Tensor) -> Tensor:
        return self.compute(logits, targets)


def validate_logits(logits: Tensor, batch_size: int) -> None:
    """Reject malformed or non-finite classifier output before loss evaluation."""
    if logits.ndim != 2 or tuple(logits.shape) != (batch_size, 1):
        raise ValueError(
            f"Expected logits shape ({batch_size}, 1), got {tuple(logits.shape)}"
        )
    if not torch.isfinite(logits).all():
        raise ValueError("Model produced non-finite logits")
