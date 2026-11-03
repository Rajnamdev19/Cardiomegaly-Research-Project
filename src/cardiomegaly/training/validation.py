"""Gradient-free validation, finite-output checks, and ROC-AUC calculation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from cardiomegaly.models.base import TransferLearningModel
from cardiomegaly.training.loss import BCEWithLogitsLossManager, validate_logits


@dataclass(frozen=True)
class ValidationResult:
    """Validation loss, optional ROC-AUC, and collected raw predictions."""

    loss: float
    roc_auc: float | None
    roc_auc_status: str
    logits: Tensor
    labels: Tensor


class ValidationEngine:
    """Run deterministic, gradient-free evaluation on validation data only."""

    def __init__(self, device: str | torch.device) -> None:
        self.device = torch.device(device)
        self.loss_manager = BCEWithLogitsLossManager()

    def evaluate(
        self,
        model: TransferLearningModel,
        data_loader: DataLoader[tuple[Tensor, Tensor]],
    ) -> ValidationResult:
        dataset_partition = getattr(data_loader.dataset, "partition", None)
        if dataset_partition != "validation":
            raise ValueError(
                "Validation DataLoader must identify its dataset as "
                f"'validation'; got {dataset_partition!r}"
            )
        model.to(self.device)
        model.eval()
        logits_batches: list[Tensor] = []
        label_batches: list[Tensor] = []
        weighted_loss = 0.0
        sample_count = 0
        with torch.inference_mode():
            for inputs, labels in data_loader:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device, dtype=torch.float32)
                logits = model(inputs)
                validate_logits(logits, inputs.shape[0])
                loss = self.loss_manager.compute(logits, labels)
                batch_count = inputs.shape[0]
                weighted_loss += float(loss.item()) * batch_count
                sample_count += batch_count
                logits_batches.append(logits.detach().cpu())
                label_batches.append(labels.detach().reshape(-1).cpu())

        if sample_count == 0:
            raise ValueError("Validation DataLoader produced no samples")
        logits = torch.cat(logits_batches)
        labels = torch.cat(label_batches)
        auc, status = binary_roc_auc(logits.reshape(-1), labels)
        return ValidationResult(
            loss=weighted_loss / sample_count,
            roc_auc=auc,
            roc_auc_status=status,
            logits=logits,
            labels=labels,
        )


def binary_roc_auc(scores: Tensor, labels: Tensor) -> tuple[float | None, str]:
    """Calculate ROC-AUC by average ranks, returning undefined for one class."""
    raw_labels = labels.reshape(-1)
    if scores.numel() != raw_labels.numel() or scores.numel() == 0:
        raise ValueError("ROC-AUC requires equally sized, non-empty scores and labels")
    if not torch.isfinite(scores).all() or not torch.isfinite(raw_labels).all():
        raise ValueError("ROC-AUC scores and labels must be finite")
    if not torch.all((raw_labels == 0) | (raw_labels == 1)):
        raise ValueError("ROC-AUC labels must contain only 0 and 1")
    normalized_labels = raw_labels.to(dtype=torch.int64)
    positives = int((normalized_labels == 1).sum().item())
    negatives = int((normalized_labels == 0).sum().item())
    if positives == 0 or negatives == 0:
        return None, "undefined_single_class"

    sorted_scores, order = torch.sort(scores.to(torch.float64), stable=True)
    sorted_labels = normalized_labels[order]
    rank_sum = 0.0
    start = 0
    while start < sorted_scores.numel():
        end = start + 1
        while (
            end < sorted_scores.numel() and sorted_scores[end] == sorted_scores[start]
        ):
            end += 1
        average_rank = ((start + 1) + end) / 2.0
        rank_sum += average_rank * int((sorted_labels[start:end] == 1).sum().item())
        start = end
    auc = (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)
    return float(auc), "defined"
