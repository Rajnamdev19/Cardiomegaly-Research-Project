"""Batch inference and provenance-preserving per-image prediction exports."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor
from torch.utils.data import DataLoader, SequentialSampler

from cardiomegaly.evaluation.metrics import PRIMARY_THRESHOLD, _validate_threshold
from cardiomegaly.models.base import TransferLearningModel
from cardiomegaly.training.loss import validate_logits

PREDICTION_COLUMNS = (
    "image_id",
    "relative_path",
    "true_label",
    "raw_logit",
    "predicted_probability",
    "predicted_label",
    "classification_threshold",
    "prediction_group",
)


@dataclass(frozen=True)
class PredictionRecord:
    """One image-level binary prediction without inferred patient identity."""

    image_id: str
    relative_path: str
    true_label: int
    predicted_probability: float
    predicted_label: int
    classification_threshold: float
    prediction_group: str
    raw_logit: float | None = None


@dataclass(frozen=True)
class EvaluationMetadata:
    """Threshold value and source saved alongside evaluation results."""

    classification_threshold: float
    threshold_provenance: str
    positive_label: int = 1
    pr_auc_convention: str = "average_precision"


def build_prediction_records(
    *,
    image_ids: tuple[str, ...] | list[str],
    relative_paths: tuple[str, ...] | list[str],
    true_labels: Tensor,
    probabilities: Tensor,
    raw_logits: Tensor | None = None,
    threshold: float = PRIMARY_THRESHOLD,
    threshold_provenance: str,
) -> list[PredictionRecord]:
    """Build validated per-image rows with TP/TN/FP/FN assignment."""
    _validate_threshold(threshold)
    if not threshold_provenance.strip():
        raise ValueError("threshold_provenance must be explicitly provided")
    labels = _vector(true_labels, "true_labels")
    scores = _vector(probabilities, "probabilities")
    logits = None if raw_logits is None else _vector(raw_logits, "raw_logits")
    if len(image_ids) != len(relative_paths) or len(image_ids) != labels.numel():
        raise ValueError("image IDs, paths, labels, and probabilities must align")
    if scores.numel() != labels.numel():
        raise ValueError("image IDs, paths, labels, and probabilities must align")
    if logits is not None and logits.numel() != labels.numel():
        raise ValueError("raw logits must align with image IDs, labels, and scores")
    if not torch.all((labels == 0) | (labels == 1)):
        raise ValueError("true_labels must contain only 0 and 1")
    if not torch.isfinite(scores).all() or not torch.all((scores >= 0) & (scores <= 1)):
        raise ValueError("probabilities must be finite and between 0 and 1")
    if logits is not None and not torch.isfinite(logits).all():
        raise ValueError("raw logits must be finite")

    records: list[PredictionRecord] = []
    for index, (image_id, relative_path, label, probability) in enumerate(
        zip(image_ids, relative_paths, labels, scores, strict=True)
    ):
        if not image_id or not relative_path:
            raise ValueError("image IDs and relative paths must not be empty")
        truth = int(label)
        score = float(probability)
        predicted = int(score >= threshold)
        if truth == 1 and predicted == 1:
            group = "TP"
        elif truth == 0 and predicted == 0:
            group = "TN"
        elif truth == 0:
            group = "FP"
        else:
            group = "FN"
        records.append(
            PredictionRecord(
                image_id=image_id,
                relative_path=relative_path,
                true_label=truth,
                predicted_probability=score,
                predicted_label=predicted,
                classification_threshold=threshold,
                prediction_group=group,
                raw_logit=None if logits is None else float(logits[index]),
            )
        )
    return records


def export_predictions_csv(
    records: list[PredictionRecord],
    output_path: Path,
) -> Path:
    """Write the required prediction columns without overwriting prior artifacts."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with destination.open("x", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=PREDICTION_COLUMNS)
            writer.writeheader()
            for record in records:
                writer.writerow(
                    {
                        "image_id": record.image_id,
                        "relative_path": record.relative_path,
                        "true_label": record.true_label,
                        "raw_logit": (
                            ""
                            if record.raw_logit is None
                            else format(record.raw_logit, ".17g")
                        ),
                        "predicted_probability": format(
                            record.predicted_probability, ".17g"
                        ),
                        "predicted_label": record.predicted_label,
                        "classification_threshold": format(
                            record.classification_threshold, ".17g"
                        ),
                        "prediction_group": record.prediction_group,
                    }
                )
    except FileExistsError:
        raise FileExistsError(
            f"Refusing to overwrite predictions: {destination}"
        ) from None
    return destination


def validation_predictions(
    model: TransferLearningModel,
    data_loader: DataLoader[tuple[Tensor, Tensor]],
    *,
    threshold: float = PRIMARY_THRESHOLD,
    threshold_provenance: str = "primary_protocol",
    device: str | torch.device = "cpu",
) -> list[PredictionRecord]:
    """Generate validation predictions only from explicitly identified samples."""
    return _partition_predictions(
        model,
        data_loader,
        expected_partition="validation",
        threshold=threshold,
        threshold_provenance=threshold_provenance,
        device=device,
    )


def _partition_predictions(
    model: TransferLearningModel,
    data_loader: DataLoader[tuple[Tensor, Tensor]],
    *,
    expected_partition: str,
    threshold: float,
    threshold_provenance: str,
    device: str | torch.device,
) -> list[PredictionRecord]:
    _validate_threshold(threshold)
    dataset: Any = data_loader.dataset
    if getattr(dataset, "partition", None) != expected_partition:
        raise ValueError(
            f"Prediction loader must identify its dataset as {expected_partition!r}"
        )
    if not isinstance(data_loader.sampler, SequentialSampler) or data_loader.drop_last:
        raise ValueError("Prediction export requires ordered, non-dropping evaluation")
    samples = getattr(dataset, "samples", None)
    dataset_root = getattr(dataset, "dataset_root", None)
    if samples is None or dataset_root is None or len(samples) != len(dataset):
        raise ValueError(
            "Prediction export requires dataset samples and dataset_root metadata"
        )
    model.to(torch.device(device))
    model.eval()
    labels_seen: list[Tensor] = []
    logits_seen: list[Tensor] = []
    probabilities_seen: list[Tensor] = []
    with torch.inference_mode():
        for inputs, labels in data_loader:
            logits = model(inputs.to(device))
            validate_logits(logits, inputs.shape[0])
            if not torch.isfinite(logits).all():
                raise ValueError("Model produced non-finite logits")
            labels_seen.append(labels.detach().reshape(-1).cpu())
            logits_seen.append(logits.detach().reshape(-1).cpu())
            probabilities_seen.append(torch.sigmoid(logits.reshape(-1)).cpu())
    if not labels_seen:
        raise ValueError("Evaluation loader produced no samples")
    labels = torch.cat(labels_seen)
    probabilities = torch.cat(probabilities_seen)
    if labels.numel() != len(samples):
        raise ValueError("Evaluation output count does not match dataset metadata")

    root = Path(dataset_root).resolve()
    image_ids: list[str] = []
    relative_paths: list[str] = []
    for sample_path, sample_label in samples:
        path = Path(sample_path).resolve()
        try:
            relative = path.relative_to(root)
        except ValueError as error:
            raise ValueError(
                f"Sample path {path} is outside dataset root {root}"
            ) from error
        relative_paths.append(relative.as_posix())
        image_ids.append(path.stem)
        sample_index = len(image_ids) - 1
        if int(labels[sample_index]) != int(sample_label):
            raise ValueError("Loader labels do not match dataset sample metadata")

    return build_prediction_records(
        image_ids=image_ids,
        relative_paths=relative_paths,
        true_labels=labels,
        probabilities=probabilities,
        raw_logits=torch.cat(logits_seen),
        threshold=threshold,
        threshold_provenance=threshold_provenance,
    )


def evaluation_metadata(
    *,
    threshold: float = PRIMARY_THRESHOLD,
    threshold_provenance: str = "primary_protocol",
) -> EvaluationMetadata:
    _validate_threshold(threshold)
    if not threshold_provenance.strip() or not math.isfinite(threshold):
        raise ValueError("Threshold value and provenance must be valid")
    return EvaluationMetadata(threshold, threshold_provenance)


def export_evaluation_metadata(
    metadata: EvaluationMetadata,
    output_path: Path,
    *,
    partition: Literal["validation", "test"],
    test_evaluation_authorized: bool = False,
    experiment_id: str | None = None,
    architecture: str | None = None,
    experiment_metadata: Mapping[str, str | int | float | bool] | None = None,
) -> Path:
    """Persist threshold and provenance beside the corresponding predictions."""
    if partition not in {"validation", "test"}:
        raise ValueError(f"Unsupported evaluation partition: {partition}")
    if partition == "test" and not test_evaluation_authorized:
        raise ValueError("Test metadata requires explicit evaluation authorization")
    if partition == "validation" and test_evaluation_authorized:
        raise ValueError("Validation metadata cannot claim test authorization")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    values: dict[str, str | float | int | bool] = {
        "classification_threshold": metadata.classification_threshold,
        "threshold_provenance": metadata.threshold_provenance,
        "positive_label": metadata.positive_label,
        "pr_auc_convention": metadata.pr_auc_convention,
        "partition": partition,
        "test_evaluation_authorized": test_evaluation_authorized,
    }
    if experiment_id is not None:
        values["experiment_id"] = experiment_id
    if architecture is not None:
        values["architecture"] = architecture
    if experiment_metadata is not None:
        if set(values).intersection(experiment_metadata):
            raise ValueError("Experiment metadata cannot replace standard fields")
        values.update(experiment_metadata)
    try:
        with destination.open("x", encoding="utf-8", newline="\n") as output:
            json.dump(
                values,
                output,
                indent=2,
                allow_nan=False,
            )
            output.write("\n")
    except FileExistsError:
        raise FileExistsError(
            f"Refusing to overwrite evaluation metadata: {destination}"
        ) from None
    return destination


def _vector(value: Tensor, name: str) -> Tensor:
    if not isinstance(value, Tensor) or value.ndim != 1 or value.numel() == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional tensor")
    return value.detach().to(device="cpu")
