"""Exploratory paired statistical comparisons for validation predictions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

EXPERIMENTS = (
    ("resnet18_no_flip_84379f5ec71e", "resnet18", False),
    ("resnet18_horizontal_flip_06a436565256", "resnet18", True),
    ("efficientnet_b0_no_flip_172a343a928e", "efficientnet_b0", False),
    ("efficientnet_b0_horizontal_flip_6a975bd7d674", "efficientnet_b0", True),
    ("mobilenet_v2_no_flip_42c7dd238088", "mobilenet_v2", False),
    ("mobilenet_v2_horizontal_flip_98e1f9823674", "mobilenet_v2", True),
)
ARCHITECTURE_PAIRS = (
    ("resnet18", "efficientnet_b0"),
    ("resnet18", "mobilenet_v2"),
    ("efficientnet_b0", "mobilenet_v2"),
)
EXPECTED_SAMPLES = 444
EXPECTED_LABEL_COUNTS = {0: 222, 1: 222}
THRESHOLD = 0.5
APPROVED_PREDICTIONS_DIR = Path("/kaggle/working/validation_predictions")
ALPHA = 0.05
FAMILY_SIZE = 6
CORRECTED_ALPHA = ALPHA / FAMILY_SIZE
BOOTSTRAP_RESAMPLES = 2_000
BOOTSTRAP_SEED = 42
PREDICTION_COLUMNS = {
    "experiment_id",
    "architecture",
    "horizontal_flip_enabled",
    "image_id",
    "relative_path",
    "raw_logit",
    "positive_probability",
    "true_label",
    "predicted_label",
    "classification_threshold",
}
OUTPUT_NAMES = (
    "validation_statistical_comparisons.csv",
    "validation_bootstrap_results.csv",
    "validation_statistical_report.md",
    "validation_statistical_metadata.json",
    "validation_paired_auc_differences.png",
    "validation_paired_accuracy_differences.png",
)


class StatisticalInputError(ValueError):
    """Raised when validation prediction inputs or provenance fail validation."""


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run prespecified exploratory paired comparisons on validation "
            "prediction CSVs. No test-data or CAR analysis is performed."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("/kaggle/working/validation_predictions"),
        help="Directory containing six prediction CSVs and inference metadata.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/kaggle/working/validation_statistical_analysis"),
        help="Separate output directory; existing named outputs are not overwritten.",
    )
    return parser.parse_args()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_digest(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value.lower())
    ):
        raise StatisticalInputError(f"Invalid SHA-256 value for {label}")
    return value.lower()


def _sigmoid(logit: float) -> float:
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    exponent = math.exp(logit)
    return exponent / (1.0 + exponent)


def _canonical_id(relative_path: str) -> str:
    path = PurePosixPath(relative_path)
    if (
        not relative_path
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in relative_path
        or not path.suffix
    ):
        raise StatisticalInputError(
            f"Invalid prediction relative_path: {relative_path!r}"
        )
    return path.with_suffix("").as_posix()


def _load_metadata(path: Path) -> tuple[dict[str, Any], str]:
    try:
        before_hash = _sha256_file(path)
        metadata = json.loads(path.read_text(encoding="utf-8"))
        after_hash = _sha256_file(path)
    except (OSError, json.JSONDecodeError) as error:
        raise StatisticalInputError(
            f"Cannot read inference metadata: {error}"
        ) from error
    if before_hash != after_hash:
        raise StatisticalInputError("Inference metadata changed while being read")
    if not isinstance(metadata, dict):
        raise StatisticalInputError("Inference metadata must be a JSON object")
    if (
        metadata.get("report_type") != "validation_inference_output"
        or metadata.get("data_scope") != "approved_development_validation_only"
        or metadata.get("partition") != "validation"
        or metadata.get("inference_performed") is not True
        or metadata.get("training_performed") is not False
        or metadata.get("sample_count") != EXPECTED_SAMPLES
        or metadata.get("positive_count") != EXPECTED_LABEL_COUNTS[1]
        or metadata.get("negative_count") != EXPECTED_LABEL_COUNTS[0]
    ):
        raise StatisticalInputError(
            "Inference metadata has an invalid scope or sample count"
        )
    for field in (
        "source_manifest_sha256",
        "split_manifest_sha256",
        "image_integrity_manifest_sha256",
        "configuration_fingerprint",
        "validation_sample_order_sha256",
    ):
        _require_digest(metadata.get(field), field)

    expected_ids = {experiment_id for experiment_id, _, _ in EXPERIMENTS}
    for field in ("checkpoint_sha256", "experiment_configuration_fingerprints"):
        mapping = metadata.get(field)
        if not isinstance(mapping, dict) or set(mapping) != expected_ids:
            raise StatisticalInputError(
                f"Metadata {field} does not contain all six runs"
            )
        for experiment_id, digest in mapping.items():
            _require_digest(digest, f"{field}.{experiment_id}")
    if not isinstance(metadata.get("environment"), dict):
        raise StatisticalInputError("Inference metadata has no environment object")
    return metadata, before_hash


def _read_predictions(
    path: Path,
    *,
    experiment_id: str,
    architecture: str,
    flip_enabled: bool,
) -> tuple[dict[str, Any], str]:
    try:
        before_hash = _sha256_file(path)
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            fieldnames = reader.fieldnames or []
            if len(fieldnames) != len(
                set(fieldnames)
            ) or not PREDICTION_COLUMNS.issubset(fieldnames):
                raise StatisticalInputError(
                    f"Prediction CSV schema is incomplete or ambiguous: {path.name}"
                )
            rows = list(reader)
        after_hash = _sha256_file(path)
    except OSError as error:
        raise StatisticalInputError(
            f"Cannot read prediction CSV {path}: {error}"
        ) from error
    if before_hash != after_hash:
        raise StatisticalInputError(
            f"Prediction CSV changed while being read: {path.name}"
        )
    if len(rows) != EXPECTED_SAMPLES:
        raise StatisticalInputError(
            f"{path.name} has {len(rows)} rows; expected {EXPECTED_SAMPLES}"
        )

    ids: list[str] = []
    relative_paths: list[str] = []
    labels: list[int] = []
    logits: list[float] = []
    probabilities: list[float] = []
    predictions: list[int] = []
    for row_number, row in enumerate(rows, start=2):
        if (
            row.get("experiment_id") != experiment_id
            or row.get("architecture") != architecture
            or row.get("horizontal_flip_enabled")
            != ("True" if flip_enabled else "False")
        ):
            raise StatisticalInputError(
                f"Experiment metadata differs at {path.name}:{row_number}"
            )
        try:
            label = int(row["true_label"])
            prediction = int(row["predicted_label"])
            logit = float(row["raw_logit"])
            probability = float(row["positive_probability"])
            threshold = float(row["classification_threshold"])
        except (KeyError, TypeError, ValueError) as error:
            raise StatisticalInputError(
                f"Invalid numeric row at {path.name}:{row_number}"
            ) from error
        if label not in (0, 1) or prediction not in (0, 1):
            raise StatisticalInputError(f"Non-binary label/prediction in {path.name}")
        if not math.isfinite(logit):
            raise StatisticalInputError(f"Non-finite logit in {path.name}")
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise StatisticalInputError(f"Invalid probability in {path.name}")
        if threshold != THRESHOLD:
            raise StatisticalInputError(f"Non-primary threshold in {path.name}")
        if prediction != int(probability >= THRESHOLD):
            raise StatisticalInputError(
                f"Prediction disagrees with threshold 0.5 in {path.name}:{row_number}"
            )
        relative_path = row.get("relative_path", "")
        image_id = row.get("image_id", "")
        if _canonical_id(relative_path) != image_id:
            raise StatisticalInputError(
                f"Image ID is not canonical at {path.name}:{row_number}"
            )
        if not math.isclose(probability, _sigmoid(logit), rel_tol=1e-6, abs_tol=1e-7):
            raise StatisticalInputError(
                f"Probability does not match sigmoid(logit) in {path.name}:{row_number}"
            )
        ids.append(image_id)
        relative_paths.append(relative_path)
        labels.append(label)
        logits.append(logit)
        probabilities.append(probability)
        predictions.append(prediction)

    if len(set(ids)) != EXPECTED_SAMPLES:
        raise StatisticalInputError(f"Duplicate canonical IDs in {path.name}")
    counts = {label: labels.count(label) for label in (0, 1)}
    if counts != EXPECTED_LABEL_COUNTS:
        raise StatisticalInputError(f"Label counts differ in {path.name}: {counts}")
    return (
        {
            "experiment_id": experiment_id,
            "architecture": architecture,
            "horizontal_flip_enabled": flip_enabled,
            "image_ids": ids,
            "relative_paths": relative_paths,
            "labels": labels,
            "logits": logits,
            "probabilities": probabilities,
            "predictions": predictions,
        },
        before_hash,
    )


def _load_inputs(
    input_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    root = input_dir.resolve(strict=True)
    if not root.is_dir():
        raise StatisticalInputError(f"Input is not a directory: {root}")
    metadata, metadata_hash = _load_metadata(
        root / "validation_inference_metadata.json"
    )
    predictions: dict[str, Any] = {}
    hashes = {"validation_inference_metadata.json": metadata_hash}
    for experiment_id, architecture, flip in EXPERIMENTS:
        filename = f"{experiment_id}.validation_predictions.csv"
        result, digest = _read_predictions(
            root / filename,
            experiment_id=experiment_id,
            architecture=architecture,
            flip_enabled=flip,
        )
        predictions[experiment_id] = result
        hashes[filename] = digest

    reference = predictions[EXPERIMENTS[0][0]]
    for experiment_id, _, _ in EXPERIMENTS[1:]:
        current = predictions[experiment_id]
        if (
            current["image_ids"] != reference["image_ids"]
            or current["relative_paths"] != reference["relative_paths"]
            or current["labels"] != reference["labels"]
        ):
            raise StatisticalInputError(
                f"Validation membership/order/labels differ for {experiment_id}"
            )
    order_records = [
        {"image_id": image_id, "relative_path": path, "true_label": label}
        for image_id, path, label in zip(
            reference["image_ids"],
            reference["relative_paths"],
            reference["labels"],
            strict=True,
        )
    ]
    order_hash = hashlib.sha256(
        json.dumps(
            order_records, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()
    if order_hash != metadata["validation_sample_order_sha256"]:
        raise StatisticalInputError(
            "Prediction ordering differs from inference metadata"
        )
    return metadata, predictions, hashes


def _roc_auc(labels: list[int], scores: list[float]) -> float:
    positives = [
        score for label, score in zip(labels, scores, strict=True) if label == 1
    ]
    negatives = [
        score for label, score in zip(labels, scores, strict=True) if label == 0
    ]
    if not positives or not negatives:
        raise ValueError("ROC-AUC requires both classes")
    wins = sum(
        1.0 if positive > negative else 0.5 if positive == negative else 0.0
        for positive in positives
        for negative in negatives
    )
    return wins / (len(positives) * len(negatives))


def _average_precision(labels: list[int], scores: list[float]) -> float:
    positives = sum(label == 1 for label in labels)
    if positives == 0 or positives == len(labels):
        raise ValueError("Average Precision requires both classes")
    ordered = sorted(
        zip(scores, labels, strict=True), key=lambda row: row[0], reverse=True
    )
    tp = fp = 0
    previous_recall = 0.0
    area = 0.0
    index = 0
    while index < len(ordered):
        score = ordered[index][0]
        end = index
        while end < len(ordered) and ordered[end][0] == score:
            if ordered[end][1] == 1:
                tp += 1
            else:
                fp += 1
            end += 1
        recall = tp / positives
        precision = tp / (tp + fp)
        area += (recall - previous_recall) * precision
        previous_recall = recall
        index = end
    return area


def _accuracy(labels: list[int], predictions: list[int]) -> float:
    return sum(y == p for y, p in zip(labels, predictions, strict=True)) / len(labels)


def _f1(labels: list[int], predictions: list[int]) -> float:
    tp = sum(y == 1 and p == 1 for y, p in zip(labels, predictions, strict=True))
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions, strict=True))
    fn = sum(y == 1 and p == 0 for y, p in zip(labels, predictions, strict=True))
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def _percentile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("Cannot calculate percentile from empty values")
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _bootstrap_model(
    result: dict[str, Any],
) -> list[dict[str, Any]]:
    labels = result["labels"]
    scores = result["probabilities"]
    predictions = result["predictions"]
    rng = random.Random(BOOTSTRAP_SEED)
    draws: dict[str, list[float]] = {
        "accuracy": [],
        "f1": [],
        "roc_auc": [],
        "average_precision": [],
    }
    one_class = 0
    n = len(labels)
    for _ in range(BOOTSTRAP_RESAMPLES):
        indices = [rng.randrange(n) for _ in range(n)]
        sample_labels = [labels[index] for index in indices]
        sample_scores = [scores[index] for index in indices]
        sample_predictions = [predictions[index] for index in indices]
        draws["accuracy"].append(_accuracy(sample_labels, sample_predictions))
        draws["f1"].append(_f1(sample_labels, sample_predictions))
        if len(set(sample_labels)) != 2:
            one_class += 1
            continue
        draws["roc_auc"].append(_roc_auc(sample_labels, sample_scores))
        draws["average_precision"].append(
            _average_precision(sample_labels, sample_scores)
        )

    point_estimates = {
        "accuracy": _accuracy(labels, predictions),
        "f1": _f1(labels, predictions),
        "roc_auc": _roc_auc(labels, scores),
        "average_precision": _average_precision(labels, scores),
    }
    rows = []
    for metric, estimate in point_estimates.items():
        values = draws[metric]
        rows.append(
            {
                "result_type": "single_model_metric",
                "condition": "horizontal_flip"
                if result["horizontal_flip_enabled"]
                else "no_flip",
                "model_a": result["architecture"],
                "model_b": "",
                "metric": metric,
                "estimate": estimate,
                "ci_lower": _percentile(values, 0.025) if values else None,
                "ci_upper": _percentile(values, 0.975) if values else None,
                "resamples": BOOTSTRAP_RESAMPLES,
                "valid_resamples": len(values),
                "undefined_resamples": one_class
                if metric in {"roc_auc", "average_precision"}
                else 0,
                "seed": BOOTSTRAP_SEED,
                "interval_method": (
                    "ordinary image-level percentile bootstrap; linear interpolation"
                ),
            }
        )
    return rows


def _delong_variance(
    labels: list[int], scores_a: list[float], scores_b: list[float]
) -> float:
    positive_indices = [i for i, label in enumerate(labels) if label == 1]
    negative_indices = [i for i, label in enumerate(labels) if label == 0]
    if len(positive_indices) < 2 or len(negative_indices) < 2:
        raise ValueError("DeLong requires at least two records in each class")

    def kernel(positive: float, negative: float) -> float:
        return 1.0 if positive > negative else 0.5 if positive == negative else 0.0

    positive_differences = []
    for positive_index in positive_indices:
        placement_a = sum(
            kernel(scores_a[positive_index], scores_a[index])
            for index in negative_indices
        ) / len(negative_indices)
        placement_b = sum(
            kernel(scores_b[positive_index], scores_b[index])
            for index in negative_indices
        ) / len(negative_indices)
        positive_differences.append(placement_a - placement_b)

    negative_differences = []
    for negative_index in negative_indices:
        placement_a = sum(
            kernel(scores_a[index], scores_a[negative_index])
            for index in positive_indices
        ) / len(positive_indices)
        placement_b = sum(
            kernel(scores_b[index], scores_b[negative_index])
            for index in positive_indices
        ) / len(positive_indices)
        negative_differences.append(placement_a - placement_b)

    def sample_variance(values: list[float]) -> float:
        mean = sum(values) / len(values)
        return sum((value - mean) ** 2 for value in values) / (len(values) - 1)

    return sample_variance(positive_differences) / len(positive_indices) + (
        sample_variance(negative_differences) / len(negative_indices)
    )


def _delong_result(
    condition: str,
    model_a: str,
    model_b: str,
    result_a: dict[str, Any],
    result_b: dict[str, Any],
) -> dict[str, Any]:
    labels = result_a["labels"]
    scores_a = result_a["probabilities"]
    scores_b = result_b["probabilities"]
    auc_a = _roc_auc(labels, scores_a)
    auc_b = _roc_auc(labels, scores_b)
    difference = auc_a - auc_b
    variance = _delong_variance(labels, scores_a, scores_b)
    if variance <= 0.0:
        if difference == 0.0:
            statistic = 0.0
            p_value: float | None = 1.0
            inference_status = "DEGENERATE_EQUAL_AUC"
        else:
            statistic = None
            p_value = None
            inference_status = "DEGENERATE_UNAVAILABLE"
    else:
        statistic = difference / math.sqrt(variance)
        p_value = math.erfc(abs(statistic) / math.sqrt(2.0))
        inference_status = "VALID"
    adjusted_p = min(1.0, p_value * FAMILY_SIZE) if p_value is not None else None
    return {
        "test": "paired_DeLong_ROC_AUC",
        "condition": condition,
        "model_a": model_a,
        "model_b": model_b,
        "estimate_a": auc_a,
        "estimate_b": auc_b,
        "difference_a_minus_b": difference,
        "effect_direction": (
            "model_a_higher"
            if difference > 0
            else "model_b_higher"
            if difference < 0
            else "equal"
        ),
        "test_statistic": statistic,
        "p_value_two_sided": p_value,
        "p_value_bonferroni_adjusted": adjusted_p,
        "alpha_family": ALPHA,
        "family_size": FAMILY_SIZE,
        "alpha_bonferroni": CORRECTED_ALPHA,
        "below_adjusted_alpha_exploratory": (
            p_value < CORRECTED_ALPHA if p_value is not None else None
        ),
        "inference_status": inference_status,
        "interpretation": "exploratory validation only; not confirmatory",
    }


def _exact_binomial_two_sided(a_only: int, b_only: int) -> float:
    discordant = a_only + b_only
    if discordant == 0:
        return 1.0
    tail = min(a_only, b_only)
    probability = sum(math.comb(discordant, k) for k in range(tail + 1)) / (
        2**discordant
    )
    return min(1.0, 2.0 * probability)


def _mcnemar_result(
    condition: str,
    model_a: str,
    model_b: str,
    result_a: dict[str, Any],
    result_b: dict[str, Any],
) -> dict[str, Any]:
    labels = result_a["labels"]
    pred_a = result_a["predictions"]
    pred_b = result_b["predictions"]
    a_correct_b_wrong = sum(
        truth == a and truth != b
        for truth, a, b in zip(labels, pred_a, pred_b, strict=True)
    )
    a_wrong_b_correct = sum(
        truth != a and truth == b
        for truth, a, b in zip(labels, pred_a, pred_b, strict=True)
    )
    p_value = _exact_binomial_two_sided(a_correct_b_wrong, a_wrong_b_correct)
    return {
        "test": "two_sided_exact_McNemar",
        "condition": condition,
        "model_a": model_a,
        "model_b": model_b,
        "estimate_a": _accuracy(labels, pred_a),
        "estimate_b": _accuracy(labels, pred_b),
        "difference_a_minus_b": _accuracy(labels, pred_a) - _accuracy(labels, pred_b),
        "effect_direction": (
            "model_a_higher"
            if _accuracy(labels, pred_a) > _accuracy(labels, pred_b)
            else "model_b_higher"
            if _accuracy(labels, pred_a) < _accuracy(labels, pred_b)
            else "equal"
        ),
        "test_statistic": None,
        "a_correct_b_incorrect": a_correct_b_wrong,
        "a_incorrect_b_correct": a_wrong_b_correct,
        "discordant_pairs": a_correct_b_wrong + a_wrong_b_correct,
        "p_value_two_sided": p_value,
        "p_value_bonferroni_adjusted": min(1.0, p_value * FAMILY_SIZE),
        "alpha_family": ALPHA,
        "family_size": FAMILY_SIZE,
        "alpha_bonferroni": CORRECTED_ALPHA,
        "below_adjusted_alpha_exploratory": p_value < CORRECTED_ALPHA,
        "inference_status": "VALID",
        "interpretation": "exploratory validation only; not confirmatory",
    }


def _paired_bootstrap(
    condition: str,
    model_a: str,
    model_b: str,
    result_a: dict[str, Any],
    result_b: dict[str, Any],
) -> list[dict[str, Any]]:
    labels = result_a["labels"]
    scores_a = result_a["probabilities"]
    scores_b = result_b["probabilities"]
    pred_a = result_a["predictions"]
    pred_b = result_b["predictions"]
    rng = random.Random(BOOTSTRAP_SEED)
    auc_differences: list[float] = []
    accuracy_differences: list[float] = []
    undefined_auc = 0
    n = len(labels)
    for _ in range(BOOTSTRAP_RESAMPLES):
        indices = [rng.randrange(n) for _ in range(n)]
        sample_labels = [labels[index] for index in indices]
        sample_pred_a = [pred_a[index] for index in indices]
        sample_pred_b = [pred_b[index] for index in indices]
        accuracy_differences.append(
            _accuracy(sample_labels, sample_pred_a)
            - _accuracy(sample_labels, sample_pred_b)
        )
        if len(set(sample_labels)) != 2:
            undefined_auc += 1
            continue
        sample_scores_a = [scores_a[index] for index in indices]
        sample_scores_b = [scores_b[index] for index in indices]
        auc_differences.append(
            _roc_auc(sample_labels, sample_scores_a)
            - _roc_auc(sample_labels, sample_scores_b)
        )

    point_auc_difference = _roc_auc(labels, scores_a) - _roc_auc(labels, scores_b)
    point_accuracy_difference = _accuracy(labels, pred_a) - _accuracy(labels, pred_b)
    rows = []
    for metric, estimate, values, undefined in (
        (
            "roc_auc_difference_a_minus_b",
            point_auc_difference,
            auc_differences,
            undefined_auc,
        ),
        (
            "accuracy_difference_a_minus_b",
            point_accuracy_difference,
            accuracy_differences,
            0,
        ),
    ):
        rows.append(
            {
                "result_type": "paired_comparison",
                "condition": condition,
                "model_a": model_a,
                "model_b": model_b,
                "metric": metric,
                "estimate": estimate,
                "ci_lower": _percentile(values, 0.025) if values else None,
                "ci_upper": _percentile(values, 0.975) if values else None,
                "resamples": BOOTSTRAP_RESAMPLES,
                "valid_resamples": len(values),
                "undefined_resamples": undefined,
                "seed": BOOTSTRAP_SEED,
                "interval_method": (
                    "paired image-level percentile bootstrap; shared case indices; "
                    "95% CI with linear interpolation"
                ),
            }
        )
    return rows


def _run_comparisons(
    predictions: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    comparison_rows: list[dict[str, Any]] = []
    bootstrap_rows: list[dict[str, Any]] = []
    for result in predictions.values():
        bootstrap_rows.extend(_bootstrap_model(result))

    by_condition = {
        (architecture, flip): experiment_id
        for experiment_id, architecture, flip in EXPERIMENTS
    }
    for flip in (False, True):
        condition = "horizontal_flip" if flip else "no_flip"
        for model_a, model_b in ARCHITECTURE_PAIRS:
            result_a = predictions[by_condition[(model_a, flip)]]
            result_b = predictions[by_condition[(model_b, flip)]]
            comparison_rows.append(
                _delong_result(condition, model_a, model_b, result_a, result_b)
            )
            comparison_rows.append(
                _mcnemar_result(condition, model_a, model_b, result_a, result_b)
            )
            bootstrap_rows.extend(
                _paired_bootstrap(condition, model_a, model_b, result_a, result_b)
            )
    return comparison_rows, bootstrap_rows


def _csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    import io

    if not rows:
        raise StatisticalInputError("Cannot write an empty results table")
    fieldnames: list[str] = []
    for row in rows:
        for field in row:
            if field not in fieldnames:
                fieldnames.append(field)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _build_report(
    comparison_rows: list[dict[str, Any]],
    bootstrap_rows: list[dict[str, Any]],
    metadata: dict[str, Any],
    input_hashes: dict[str, str],
) -> str:
    lines = [
        "# Exploratory validation statistical comparisons",
        "",
        "**These paired tests and intervals are exploratory validation analyses.",
        "Checkpoints were selected using validation ROC-AUC; therefore results",
        "are selection-affected and are not confirmatory, independent, or a basis",
        "for claiming generalization. A below-threshold p-value is not presented",
        "as confirmatory statistical significance.**",
        "",
        f"- Scope: `{metadata['data_scope']}` / `{metadata['partition']}`",
        f"- Samples: {EXPECTED_SAMPLES} (222 positive, 222 negative)",
        f"- Fixed threshold: {THRESHOLD:.2f}",
        (
            f"- Bootstrap: {BOOTSTRAP_RESAMPLES} paired image-level resamples, "
            f"seed {BOOTSTRAP_SEED}."
        ),
        f"- Bonferroni family: {FAMILY_SIZE} architecture comparisons per test family; "
        f"alpha = {ALPHA}/{FAMILY_SIZE} = {CORRECTED_ALPHA:.10f}.",
        f"- Configuration fingerprint: `{metadata['configuration_fingerprint']}`",
        f"- Split-manifest SHA-256: `{metadata['split_manifest_sha256']}`",
        (
            "- Image-integrity-manifest SHA-256: "
            f"`{metadata['image_integrity_manifest_sha256']}`"
        ),
        "",
        "## Protocol implementation",
        "",
        "- Comparisons are the three architecture pairs separately within no-flip "
        "and horizontal-flip conditions; the flip conditions are never pooled.",
        "- DeLong uses paired positive/negative placement values, half-credit for "
        "ties, and a two-sided normal approximation. It requires at least two "
        "records per class. Zero variance is reported as `DEGENERATE_EQUAL_AUC` "
        "with p=1 when AUCs match, or `DEGENERATE_UNAVAILABLE` with null inference "
        "when AUCs differ.",
        "- McNemar is the two-sided exact binomial test on paired correctness; "
        "zero discordances yield p=1.",
        "- Bonferroni correction is applied separately to each six-comparison "
        "test family. Bootstrap intervals are paired percentile 95% intervals "
        "with linear interpolation and are not multiplicity-adjusted.",
        "- Standalone bootstrap intervals cover accuracy, F1, ROC-AUC, and "
        "non-interpolated Average Precision. One-class draws are counted and "
        "excluded only from ROC-AUC/AP intervals. Paired comparison intervals "
        "cover AUC and accuracy differences using the same sampled image indices.",
        "- Horizontal flip versus no-flip is descriptive only; no augmentation "
        "inferential tests or CAR/ROI analysis are included.",
        "- Patient overlap is unknown; image-level resampling/tests cannot "
        "account for within-patient dependence.",
        "",
        "## Prespecified comparisons",
        "",
        (
            "| Condition | Test | Model A | Model B | A-B difference | Raw p | "
            "Bonferroni p | Adjusted alpha | Exploratory threshold flag | Status |"
        ),
        "|---|---|---|---|---:|---:|---:|---:|---|---|",
    ]
    for row in comparison_rows:
        p_value = (
            f"{row['p_value_two_sided']:.8g}"
            if row["p_value_two_sided"] is not None
            else "NA"
        )
        adjusted = (
            f"{row['p_value_bonferroni_adjusted']:.8g}"
            if row["p_value_bonferroni_adjusted"] is not None
            else "NA"
        )
        difference = (
            f"{row['difference_a_minus_b']:+.6f}"
            if row["difference_a_minus_b"] is not None
            else "NA"
        )
        flag = row.get("below_adjusted_alpha_exploratory")
        flag_text = "NA" if flag is None else str(flag).lower()
        lines.append(
            f"| {row['condition']} | {row['test']} | {row['model_a']} | "
            f"{row['model_b']} | {difference} | {p_value} | {adjusted} | "
            f"{row['alpha_bonferroni']:.8f} | {flag_text} | "
            f"{row['inference_status']} |"
        )
    lines.extend(
        [
            "",
            "## Paired and standalone bootstrap intervals",
            "",
            "Intervals are unadjusted 95% percentile intervals with linear "
            "interpolation. Valid and undefined replicate counts are reported.",
            "",
            (
                "| Result type | Condition | Model A | Model B | Metric | "
                "Estimate | 95% CI | Valid | Undefined |"
            ),
            "|---|---|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in bootstrap_rows:
        lower = f"{row['ci_lower']:.6f}" if row["ci_lower"] is not None else "NA"
        upper = f"{row['ci_upper']:.6f}" if row["ci_upper"] is not None else "NA"
        model_b = row["model_b"] or "—"
        lines.append(
            f"| {row['result_type']} | {row['condition']} | {row['model_a']} | "
            f"{model_b} | {row['metric']} | {row['estimate']:.6f} | "
            f"[{lower}, {upper}] | {row['valid_resamples']} | "
            f"{row['undefined_resamples']} |"
        )
    lines.extend(["", "## Input SHA-256", ""])
    lines.extend(
        f"- `{name}`: `{digest}`" for name, digest in sorted(input_hashes.items())
    )
    lines.extend(
        [
            "",
            "No held-out test data, checkpoints, images, inference, training, or CAR "
            "analysis were used. Results must remain exploratory.",
            "",
        ]
    )
    return "\n".join(lines)


def _plot_comparisons(
    rows: list[dict[str, Any]],
    bootstrap_rows: list[dict[str, Any]],
    directory: Path,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise StatisticalInputError(
            "Comparison plot generation requires matplotlib"
        ) from error

    delong_rows = [row for row in rows if row["test"] == "paired_DeLong_ROC_AUC"]
    mcnemar_rows = [row for row in rows if row["test"] == "two_sided_exact_McNemar"]
    paired_auc_intervals = {
        (row["condition"], row["model_a"], row["model_b"]): row
        for row in bootstrap_rows
        if row["result_type"] == "paired_comparison"
        and row["metric"] == "roc_auc_difference_a_minus_b"
    }
    paired_accuracy_intervals = {
        (row["condition"], row["model_a"], row["model_b"]): row
        for row in bootstrap_rows
        if row["result_type"] == "paired_comparison"
        and row["metric"] == "accuracy_difference_a_minus_b"
    }
    labels = [
        f"{row['condition']}\n{row['model_a']} vs {row['model_b']}"
        for row in delong_rows
    ]
    values = [row["difference_a_minus_b"] for row in delong_rows]
    figure, axis = plt.subplots(figsize=(11, 6))
    colors = [
        "#287271" if label.startswith("no_flip") else "#e09f3e" for label in labels
    ]
    axis.bar(range(len(values)), values, color=colors)
    for index, row in enumerate(delong_rows):
        interval = paired_auc_intervals[
            (row["condition"], row["model_a"], row["model_b"])
        ]
        if interval["ci_lower"] is not None and interval["ci_upper"] is not None:
            axis.vlines(
                index, interval["ci_lower"], interval["ci_upper"], color="black"
            )
            axis.hlines(
                [interval["ci_lower"], interval["ci_upper"]],
                index - 0.06,
                index + 0.06,
                color="black",
            )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
    axis.set_ylabel("ROC-AUC difference (A - B)")
    axis.set_title("Paired validation ROC-AUC differences (unadjusted 95% CI)")
    figure.tight_layout()
    figure.savefig(directory / "validation_paired_auc_differences.png", dpi=160)
    plt.close(figure)

    labels = [
        f"{row['condition']}\n{row['model_a']} vs {row['model_b']}"
        for row in mcnemar_rows
    ]
    values = [row["difference_a_minus_b"] for row in mcnemar_rows]
    figure, axis = plt.subplots(figsize=(11, 6))
    colors = [
        "#287271" if label.startswith("no_flip") else "#e09f3e" for label in labels
    ]
    axis.bar(range(len(values)), values, color=colors)
    for index, row in enumerate(mcnemar_rows):
        interval = paired_accuracy_intervals[
            (row["condition"], row["model_a"], row["model_b"])
        ]
        if interval["ci_lower"] is not None and interval["ci_upper"] is not None:
            axis.vlines(
                index, interval["ci_lower"], interval["ci_upper"], color="black"
            )
            axis.hlines(
                [interval["ci_lower"], interval["ci_upper"]],
                index - 0.06,
                index + 0.06,
                color="black",
            )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
    axis.set_ylabel("Accuracy difference (A - B)")
    axis.set_title("Paired validation accuracy differences (unadjusted 95% CI)")
    figure.tight_layout()
    figure.savefig(directory / "validation_paired_accuracy_differences.png", dpi=160)
    plt.close(figure)


def _write_outputs(
    output_dir: Path,
    *,
    comparison_rows: list[dict[str, Any]],
    bootstrap_rows: list[dict[str, Any]],
    report: str,
    metadata: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    destinations = {name: output_dir / name for name in OUTPUT_NAMES}
    existing = [path for path in destinations.values() if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite statistical outputs: {existing}")
    with tempfile.TemporaryDirectory(
        prefix=".validation-statistical-", dir=output_dir
    ) as temporary:
        temp_root = Path(temporary)
        _plot_comparisons(comparison_rows, bootstrap_rows, temp_root)
        payloads = {
            "validation_statistical_comparisons.csv": _csv_bytes(comparison_rows),
            "validation_bootstrap_results.csv": _csv_bytes(bootstrap_rows),
            "validation_statistical_report.md": report.encode("utf-8"),
            "validation_statistical_metadata.json": (
                json.dumps(metadata, indent=2, allow_nan=False) + "\n"
            ).encode("utf-8"),
            "validation_paired_auc_differences.png": (
                temp_root / "validation_paired_auc_differences.png"
            ).read_bytes(),
            "validation_paired_accuracy_differences.png": (
                temp_root / "validation_paired_accuracy_differences.png"
            ).read_bytes(),
        }
        for name, payload in payloads.items():
            (temp_root / name).write_bytes(payload)
        linked: list[Path] = []
        try:
            for name in OUTPUT_NAMES:
                os.link(temp_root / name, destinations[name])
                linked.append(destinations[name])
        except OSError:
            for path in linked:
                path.unlink(missing_ok=True)
            raise


def main() -> int:
    args = _arguments()
    try:
        input_root = args.input_dir.resolve(strict=True)
        if input_root != APPROVED_PREDICTIONS_DIR.resolve():
            raise StatisticalInputError(
                f"Input directory must be the approved validation export path: "
                f"{APPROVED_PREDICTIONS_DIR}"
            )
        output_root = args.output_dir.resolve()
        if output_root == input_root or input_root in output_root.parents:
            raise StatisticalInputError(
                "Output directory must be separate from the prediction input directory"
            )
        metadata, predictions, input_hashes = _load_inputs(args.input_dir)
        comparison_rows, bootstrap_rows = _run_comparisons(predictions)
        if len(comparison_rows) != 12:
            raise StatisticalInputError("Expected 12 test records: six per test family")
        if len(bootstrap_rows) != 36:
            raise StatisticalInputError(
                "Expected 36 standalone and paired bootstrap rows"
            )
        report = _build_report(comparison_rows, bootstrap_rows, metadata, input_hashes)
        output_metadata = {
            "report_type": "exploratory_validation_statistical_analysis",
            "data_scope": metadata["data_scope"],
            "partition": metadata["partition"],
            "sample_count": EXPECTED_SAMPLES,
            "label_counts": {"negative": 222, "positive": 222},
            "classification_threshold": THRESHOLD,
            "comparison_design": "three architecture pairs within each flip condition",
            "tests_per_family": FAMILY_SIZE,
            "alpha": ALPHA,
            "bonferroni_alpha": CORRECTED_ALPHA,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "checkpoint_selection_metric": "validation_roc_auc",
            "interpretation": (
                "Exploratory validation only; checkpoints were selected using "
                "validation ROC-AUC. Not confirmatory or an independent estimate."
            ),
            "horizontal_flip_inference_performed": False,
            "car_or_roi_analysis_performed": False,
            "input_sha256": input_hashes,
            "inference_metadata": metadata,
        }
        _write_outputs(
            args.output_dir,
            comparison_rows=comparison_rows,
            bootstrap_rows=bootstrap_rows,
            report=report,
            metadata=output_metadata,
        )
    except (
        FileExistsError,
        OSError,
        StatisticalInputError,
        TypeError,
        ValueError,
        OverflowError,
    ) as error:
        print(f"ERROR: Validation statistical analysis blocked: {error}")
        return 2
    print(f"Exploratory statistical outputs written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
