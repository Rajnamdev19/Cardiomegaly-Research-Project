"""Validated binary classification metrics and threshold/curve calculations."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import torch
from torch import Tensor

from cardiomegaly.training.validation import binary_roc_auc

PRIMARY_THRESHOLD = 0.5


@dataclass(frozen=True)
class ConfusionCounts:
    """Binary confusion counts in TN, FP, FN, TP order."""

    true_negatives: int
    false_positives: int
    false_negatives: int
    true_positives: int

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (
            self.true_negatives,
            self.false_positives,
            self.false_negatives,
            self.true_positives,
        )

    def as_rows(self) -> tuple[tuple[int, int], tuple[int, int]]:
        return (
            (self.true_negatives, self.false_positives),
            (self.false_negatives, self.true_positives),
        )

    def as_tensor(self) -> Tensor:
        return torch.tensor(self.as_rows(), dtype=torch.int64)


@dataclass(frozen=True)
class CurveData:
    """Coordinates and scalar area for one binary curve."""

    x: tuple[float, ...]
    y: tuple[float, ...]
    thresholds: tuple[float, ...]
    area: float

    @property
    def false_positive_rate(self) -> tuple[float, ...]:
        return self.x

    @property
    def true_positive_rate(self) -> tuple[float, ...]:
        return self.y


@dataclass(frozen=True)
class PrecisionRecallCurve:
    """Precision-recall points with the non-interpolated average precision."""

    precision: tuple[float, ...]
    recall: tuple[float, ...]
    thresholds: tuple[float, ...]
    average_precision: float


@dataclass(frozen=True)
class ClassificationMetrics:
    """Metrics calculated at one declared threshold for positive label 1."""

    threshold: float
    accuracy: float
    precision: float | None
    recall: float | None
    specificity: float | None
    f1: float | None
    roc_auc: float
    average_precision: float
    confusion_matrix: ConfusionCounts


@dataclass(frozen=True)
class CalibrationMetrics:
    """Probability calibration and scoring metrics at a fixed bin count."""

    expected_calibration_error: float
    maximum_calibration_error: float
    brier_score: float
    log_loss: float
    bin_count: int
    log_loss_probability_clip: float


@dataclass(frozen=True)
class SelectedThreshold:
    """A threshold selected from validation data with recorded provenance."""

    value: float
    provenance: str


def _binary_vector(value: Tensor, name: str) -> Tensor:
    if not isinstance(value, Tensor):
        raise ValueError(f"{name} must be a one-dimensional tensor")
    if value.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if value.numel() == 0:
        raise ValueError(f"{name} must be non-empty")
    return value.detach().to(device="cpu")


def _validated_inputs(labels: Tensor, probabilities: Tensor) -> tuple[Tensor, Tensor]:
    labels = _binary_vector(labels, "labels")
    probabilities = _binary_vector(probabilities, "probabilities")
    if labels.numel() != probabilities.numel():
        raise ValueError("labels and probabilities must have the same length")
    if not torch.isfinite(probabilities).all():
        raise ValueError("probabilities must be finite")
    if not torch.all((probabilities >= 0) & (probabilities <= 1)):
        raise ValueError("probabilities must be between 0 and 1")
    if not torch.all((labels == 0) | (labels == 1)):
        raise ValueError("labels must contain only 0 and 1")
    return labels.to(torch.int64), probabilities.to(torch.float64)


def _validate_threshold(threshold: float) -> None:
    if not isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be finite and between 0 and 1")


def confusion_counts(labels: Tensor, predictions: Tensor) -> ConfusionCounts:
    """Return counts in conventional [[TN, FP], [FN, TP]] order."""
    raw_truth = _binary_vector(labels, "labels")
    raw_predictions = _binary_vector(predictions, "predictions")
    if not torch.all((raw_truth == 0) | (raw_truth == 1)):
        raise ValueError("labels must contain only 0 and 1")
    if not torch.all((raw_predictions == 0) | (raw_predictions == 1)):
        raise ValueError("predictions must contain only 0 and 1")
    truth = raw_truth.to(torch.int64)
    predicted = raw_predictions.to(torch.int64)
    if truth.numel() != predicted.numel():
        raise ValueError("labels and predictions must have the same length")
    return ConfusionCounts(
        true_negatives=int(((truth == 0) & (predicted == 0)).sum()),
        false_positives=int(((truth == 0) & (predicted == 1)).sum()),
        false_negatives=int(((truth == 1) & (predicted == 0)).sum()),
        true_positives=int(((truth == 1) & (predicted == 1)).sum()),
    )


def roc_curve_data(labels: Tensor, probabilities: Tensor) -> CurveData:
    """Calculate ROC coordinates and the shared validation ROC-AUC for label 1."""
    truth, scores = _validated_inputs(labels, probabilities)
    positives = int((truth == 1).sum())
    negatives = int((truth == 0).sum())
    if positives == 0 or negatives == 0:
        raise ValueError("ROC-AUC requires labels containing both classes")

    sorted_scores, order = torch.sort(scores, descending=True, stable=True)
    sorted_truth = truth[order]
    true_positive_counts = [0]
    false_positive_counts = [0]
    thresholds: list[float] = [float("inf")]
    tp = fp = 0
    index = 0
    while index < len(sorted_scores):
        score = sorted_scores[index]
        end = index
        while end < len(sorted_scores) and sorted_scores[end] == score:
            if sorted_truth[end] == 1:
                tp += 1
            else:
                fp += 1
            end += 1
        true_positive_counts.append(tp)
        false_positive_counts.append(fp)
        thresholds.append(float(score))
        index = end

    tpr = torch.tensor(true_positive_counts, dtype=torch.float64) / positives
    fpr = torch.tensor(false_positive_counts, dtype=torch.float64) / negatives
    area, status = binary_roc_auc(scores, truth)
    if area is None or status != "defined":
        raise ValueError("ROC-AUC requires labels containing both classes")
    return CurveData(
        x=tuple(float(value) for value in fpr),
        y=tuple(float(value) for value in tpr),
        thresholds=tuple(thresholds),
        area=area,
    )


def precision_recall_curve_data(
    labels: Tensor,
    probabilities: Tensor,
) -> PrecisionRecallCurve:
    """Calculate stepwise precision/recall and non-interpolated Average Precision."""
    truth, scores = _validated_inputs(labels, probabilities)
    positives = int((truth == 1).sum())
    negatives = int((truth == 0).sum())
    if positives == 0 or negatives == 0:
        raise ValueError("Average Precision requires labels containing both classes")

    sorted_scores, order = torch.sort(scores, descending=True, stable=True)
    sorted_truth = truth[order]
    precision: list[float] = []
    recall: list[float] = []
    thresholds: list[float] = []
    tp = fp = index = 0
    previous_recall = 0.0
    average_precision = 0.0
    while index < len(sorted_scores):
        score = sorted_scores[index]
        end = index
        while end < len(sorted_scores) and sorted_scores[end] == score:
            if sorted_truth[end] == 1:
                tp += 1
            else:
                fp += 1
            end += 1
        current_precision = tp / (tp + fp)
        current_recall = tp / positives
        average_precision += (current_recall - previous_recall) * current_precision
        precision.append(current_precision)
        recall.append(current_recall)
        thresholds.append(float(score))
        previous_recall = current_recall
        index = end

    precision.append(1.0)
    recall.append(0.0)
    return PrecisionRecallCurve(
        precision=tuple(precision),
        recall=tuple(recall),
        thresholds=tuple(thresholds),
        average_precision=average_precision,
    )


def calculate_metrics(
    labels: Tensor,
    probabilities: Tensor,
    *,
    threshold: float = PRIMARY_THRESHOLD,
) -> ClassificationMetrics:
    """Calculate binary metrics with label 1 positive and explicit undefined values."""
    _validate_threshold(threshold)
    truth, scores = _validated_inputs(labels, probabilities)
    predictions = (scores >= threshold).to(torch.int64)
    counts = confusion_counts(truth, predictions)
    total = sum(counts.as_tuple())
    predicted_positive = counts.true_positives + counts.false_positives
    actual_positive = counts.true_positives + counts.false_negatives
    actual_negative = counts.true_negatives + counts.false_positives
    precision = (
        counts.true_positives / predicted_positive if predicted_positive else None
    )
    recall = counts.true_positives / actual_positive if actual_positive else None
    specificity = counts.true_negatives / actual_negative if actual_negative else None
    f1_denominator = (
        2 * counts.true_positives + counts.false_positives + counts.false_negatives
    )
    f1 = 2 * counts.true_positives / f1_denominator if f1_denominator else None
    roc = roc_curve_data(truth, scores)
    pr = precision_recall_curve_data(truth, scores)
    return ClassificationMetrics(
        threshold=threshold,
        accuracy=(counts.true_negatives + counts.true_positives) / total,
        precision=precision,
        recall=recall,
        specificity=specificity,
        f1=f1,
        roc_auc=roc.area,
        average_precision=pr.average_precision,
        confusion_matrix=counts,
    )


def calculate_calibration_metrics(
    labels: Tensor,
    probabilities: Tensor,
    *,
    bin_count: int = 10,
) -> CalibrationMetrics:
    """Calculate fixed-width ECE/MCE, Brier score, and clipped binary log loss."""
    if bin_count <= 0:
        raise ValueError("bin_count must be greater than zero")
    truth, scores = _validated_inputs(labels, probabilities)
    bin_indices = torch.clamp(
        torch.floor(scores * bin_count).to(torch.int64),
        max=bin_count - 1,
    )
    expected_error = 0.0
    maximum_error = 0.0
    for index in range(bin_count):
        selected = bin_indices == index
        count = int(selected.sum())
        if not count:
            continue
        confidence = float(scores[selected].mean())
        accuracy = float(truth[selected].to(torch.float64).mean())
        error = abs(confidence - accuracy)
        expected_error += (count / truth.numel()) * error
        maximum_error = max(maximum_error, error)

    probability_clip = 1e-15
    clipped_scores = torch.clamp(
        scores,
        min=probability_clip,
        max=1.0 - probability_clip,
    )
    labels_float = truth.to(torch.float64)
    brier_score = float(torch.mean((scores - labels_float) ** 2))
    log_loss = float(
        -torch.mean(
            labels_float * torch.log(clipped_scores)
            + (1.0 - labels_float) * torch.log1p(-clipped_scores)
        )
    )
    return CalibrationMetrics(
        expected_calibration_error=expected_error,
        maximum_calibration_error=maximum_error,
        brier_score=brier_score,
        log_loss=log_loss,
        bin_count=bin_count,
        log_loss_probability_clip=probability_clip,
    )


def select_validation_threshold(
    labels: Tensor,
    probabilities: Tensor,
    *,
    partition: str,
    objective: Literal["f1"] = "f1",
) -> SelectedThreshold:
    """Select a deterministic F1 threshold and reject non-validation inputs."""
    if partition != "validation":
        raise ValueError("Threshold selection is permitted on validation data only")
    if objective != "f1":
        raise ValueError(f"Unsupported threshold objective: {objective}")
    truth, scores = _validated_inputs(labels, probabilities)
    if torch.unique(truth).numel() != 2:
        raise ValueError("Threshold selection requires both validation classes")
    candidates = sorted({0.0, *[float(value) for value in scores]}, reverse=True)
    best_threshold = candidates[0]
    best_f1 = -1.0
    for candidate in candidates:
        predicted = (scores >= candidate).to(torch.int64)
        counts = confusion_counts(truth, predicted)
        denominator = (
            2 * counts.true_positives + counts.false_positives + counts.false_negatives
        )
        score = 0.0 if denominator == 0 else 2 * counts.true_positives / denominator
        if score > best_f1:
            best_f1 = score
            best_threshold = candidate
    return SelectedThreshold(best_threshold, "validation_f1")
