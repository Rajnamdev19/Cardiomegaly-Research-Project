"""Descriptive error analysis for the six fixed-threshold validation runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from itertools import combinations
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
ARCHITECTURES = ("resnet18", "efficientnet_b0", "mobilenet_v2")
EXPECTED_SAMPLES = 444
EXPECTED_LABEL_COUNTS = {0: 222, 1: 222}
THRESHOLD = 0.5
HIGH_CONFIDENCE_WRONG_CLASS = 0.9
APPROVED_PREDICTIONS_DIR = Path("/kaggle/working/validation_predictions")
SIGMOID_RTOL = 1e-6
SIGMOID_ATOL = 1e-7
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
    "per_model_error_summary.csv",
    "per_image_error_patterns.csv",
    "common_error_cases.csv",
    "false_positive_overlap.csv",
    "false_negative_overlap.csv",
    "prediction_disagreement.csv",
    "high_confidence_errors.csv",
    "horizontal_flip_error_comparison.csv",
    "validation_error_analysis_report.md",
    "false_positive_false_negative_comparison.png",
    "prediction_disagreement_distribution.png",
    "common_error_overlap.png",
    "model_wise_error_distribution.png",
    "validation_error_analysis_metadata.json",
)


class ErrorAnalysisInputError(ValueError):
    """Raised when validation predictions or provenance fail validation."""


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate descriptive error analysis from six existing validation "
            "prediction CSVs. No inference or statistical testing is performed."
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
        default=Path("/kaggle/working/validation_error_analysis"),
        help="Separate output directory; existing named outputs are never overwritten.",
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
        raise ErrorAnalysisInputError(f"Invalid SHA-256 value for {label}")
    return value.lower()


def _sigmoid(logit: float) -> float:
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exponential = math.exp(logit)
    return exponential / (1.0 + exponential)


def _canonical_id(relative_path: str) -> str:
    path = PurePosixPath(relative_path)
    if (
        not relative_path
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in relative_path
        or not path.suffix
    ):
        raise ErrorAnalysisInputError(
            f"Invalid prediction relative_path: {relative_path!r}"
        )
    return path.with_suffix("").as_posix()


def _load_metadata(path: Path) -> tuple[dict[str, Any], str]:
    try:
        before_hash = _sha256_file(path)
        metadata = json.loads(path.read_text(encoding="utf-8"))
        after_hash = _sha256_file(path)
    except (OSError, json.JSONDecodeError) as error:
        raise ErrorAnalysisInputError(
            f"Cannot read inference metadata: {error}"
        ) from error
    if before_hash != after_hash:
        raise ErrorAnalysisInputError("Inference metadata changed while being read")
    if not isinstance(metadata, dict):
        raise ErrorAnalysisInputError("Inference metadata must be a JSON object")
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
        raise ErrorAnalysisInputError(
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
            raise ErrorAnalysisInputError(
                f"Metadata {field} does not contain all six runs"
            )
        for experiment_id, digest in mapping.items():
            _require_digest(digest, f"{field}.{experiment_id}")
    if not isinstance(metadata.get("environment"), dict):
        raise ErrorAnalysisInputError("Inference metadata has no environment object")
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
                raise ErrorAnalysisInputError(
                    f"Prediction CSV schema is incomplete or ambiguous: {path.name}"
                )
            rows = list(reader)
        after_hash = _sha256_file(path)
    except OSError as error:
        raise ErrorAnalysisInputError(
            f"Cannot read prediction CSV {path}: {error}"
        ) from error
    if before_hash != after_hash:
        raise ErrorAnalysisInputError(
            f"Prediction CSV changed while being read: {path.name}"
        )
    if len(rows) != EXPECTED_SAMPLES:
        raise ErrorAnalysisInputError(
            f"{path.name} has {len(rows)} records; expected {EXPECTED_SAMPLES}"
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
            raise ErrorAnalysisInputError(
                f"Experiment metadata differs at {path.name}:{row_number}"
            )
        try:
            label = int(row["true_label"])
            prediction = int(row["predicted_label"])
            logit = float(row["raw_logit"])
            probability = float(row["positive_probability"])
            threshold = float(row["classification_threshold"])
        except (TypeError, ValueError, KeyError) as error:
            raise ErrorAnalysisInputError(
                f"Invalid numeric value at {path.name}:{row_number}"
            ) from error
        if label not in (0, 1) or prediction not in (0, 1):
            raise ErrorAnalysisInputError(f"Non-binary label/prediction in {path.name}")
        if not math.isfinite(logit):
            raise ErrorAnalysisInputError(f"Non-finite logit in {path.name}")
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ErrorAnalysisInputError(f"Invalid probability in {path.name}")
        if threshold != THRESHOLD:
            raise ErrorAnalysisInputError(f"Unexpected threshold in {path.name}")
        if prediction != int(probability >= THRESHOLD):
            raise ErrorAnalysisInputError(
                f"Prediction does not match fixed threshold in {path.name}:{row_number}"
            )

        relative_path = row.get("relative_path", "")
        image_id = row.get("image_id", "")
        if _canonical_id(relative_path) != image_id:
            raise ErrorAnalysisInputError(
                f"Image ID is not canonical at {path.name}:{row_number}"
            )
        ids.append(image_id)
        relative_paths.append(relative_path)
        labels.append(label)
        logits.append(logit)
        probabilities.append(probability)
        predictions.append(prediction)

    if len(set(ids)) != EXPECTED_SAMPLES:
        raise ErrorAnalysisInputError(f"Duplicate canonical IDs in {path.name}")
    label_counts = {label: labels.count(label) for label in (0, 1)}
    if label_counts != EXPECTED_LABEL_COUNTS:
        raise ErrorAnalysisInputError(
            f"Unbalanced labels in {path.name}: {label_counts}"
        )
    for index, (logit, probability) in enumerate(
        zip(logits, probabilities, strict=True)
    ):
        if not math.isclose(
            probability, _sigmoid(logit), rel_tol=SIGMOID_RTOL, abs_tol=SIGMOID_ATOL
        ):
            raise ErrorAnalysisInputError(
                f"Probability does not match sigmoid(logit) in {path.name}, "
                f"record {index + 2}"
            )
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
        raise ErrorAnalysisInputError(f"Input is not a directory: {root}")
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
            raise ErrorAnalysisInputError(
                f"Validation membership/order/labels differ for {experiment_id}"
            )
    ordered_samples = [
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
            ordered_samples, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()
    if order_hash != metadata["validation_sample_order_sha256"]:
        raise ErrorAnalysisInputError(
            "Prediction sample order differs from inference metadata"
        )
    return metadata, predictions, hashes


def _category(label: int, prediction: int) -> str:
    if label == 0 and prediction == 1:
        return "false_positive"
    if label == 1 and prediction == 0:
        return "false_negative"
    return "correct"


def _model_summary(predictions: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for experiment_id, architecture, flip in EXPERIMENTS:
        result = predictions[experiment_id]
        tp = sum(
            y == 1 and p == 1
            for y, p in zip(result["labels"], result["predictions"], strict=True)
        )
        tn = sum(
            y == 0 and p == 0
            for y, p in zip(result["labels"], result["predictions"], strict=True)
        )
        fp = sum(
            y == 0 and p == 1
            for y, p in zip(result["labels"], result["predictions"], strict=True)
        )
        fn = sum(
            y == 1 and p == 0
            for y, p in zip(result["labels"], result["predictions"], strict=True)
        )
        rows.append(
            {
                "experiment_id": experiment_id,
                "architecture": architecture,
                "horizontal_flip_enabled": flip,
                "sample_count": EXPECTED_SAMPLES,
                "true_positives": tp,
                "true_negatives": tn,
                "false_positives": fp,
                "false_negatives": fn,
                "false_positive_rate": fp / (fp + tn) if fp + tn else None,
                "false_negative_rate": fn / (fn + tp) if fn + tp else None,
                "error_count": fp + fn,
                "error_rate": (fp + fn) / EXPECTED_SAMPLES,
                "sensitivity": tp / (tp + fn) if tp + fn else None,
                "specificity": tn / (tn + fp) if tn + fp else None,
            }
        )
    return rows


def _image_rows(predictions: dict[str, Any]) -> list[dict[str, Any]]:
    import numpy as np

    reference = predictions[EXPERIMENTS[0][0]]
    rows: list[dict[str, Any]] = []
    for index, (image_id, relative_path, label) in enumerate(
        zip(
            reference["image_ids"],
            reference["relative_paths"],
            reference["labels"],
            strict=True,
        )
    ):
        model_predictions = [
            predictions[experiment_id]["predictions"][index]
            for experiment_id, _, _ in EXPERIMENTS
        ]
        model_probabilities = [
            predictions[experiment_id]["probabilities"][index]
            for experiment_id, _, _ in EXPERIMENTS
        ]
        categories = [_category(label, prediction) for prediction in model_predictions]
        positive_count = sum(model_predictions)
        rows.append(
            {
                "image_id": image_id,
                "relative_path": relative_path,
                "true_label": label,
                "misclassified_model_count": sum(
                    category != "correct" for category in categories
                ),
                "false_positive_model_count": categories.count("false_positive"),
                "false_negative_model_count": categories.count("false_negative"),
                "prediction_positive_count": positive_count,
                "prediction_negative_count": len(EXPERIMENTS) - positive_count,
                "prediction_agreement_count": max(
                    positive_count, len(EXPERIMENTS) - positive_count
                ),
                "disagreement": positive_count not in (0, len(EXPERIMENTS)),
                "probability_min": min(model_probabilities),
                "probability_max": max(model_probabilities),
                "probability_range": max(model_probabilities)
                - min(model_probabilities),
                "probability_standard_deviation": float(
                    np.std(model_probabilities, ddof=0)
                ),
                **{
                    f"{experiment_id}_prediction": prediction
                    for (experiment_id, _, _), prediction in zip(
                        EXPERIMENTS, model_predictions, strict=True
                    )
                },
                **{
                    f"{experiment_id}_probability": probability
                    for (experiment_id, _, _), probability in zip(
                        EXPERIMENTS, model_probabilities, strict=True
                    )
                },
                **{
                    f"{experiment_id}_error": category
                    for (experiment_id, _, _), category in zip(
                        EXPERIMENTS, categories, strict=True
                    )
                },
            }
        )
    return rows


def _common_error_rows(
    image_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for row in image_rows:
        count = row["misclassified_model_count"]
        if count == len(EXPERIMENTS) or count >= 5 or count == 1:
            classification = (
                "misclassified_by_all_six"
                if count == 6
                else "misclassified_by_at_least_five"
                if count >= 5
                else "misclassified_by_exactly_one"
            )
            rows.append(
                {
                    "image_id": row["image_id"],
                    "relative_path": row["relative_path"],
                    "true_label": row["true_label"],
                    "misclassified_model_count": count,
                    "common_error_group": classification,
                    **{
                        f"{experiment_id}_error": row[f"{experiment_id}_error"]
                        for experiment_id, _, _ in EXPERIMENTS
                    },
                }
            )
    return rows


def _overlap_rows(
    image_rows: list[dict[str, Any]], error_type: str
) -> list[dict[str, Any]]:
    membership = {
        row["image_id"]: {
            experiment_id
            for experiment_id, _, _ in EXPERIMENTS
            if row[f"{experiment_id}_error"] == error_type
        }
        for row in image_rows
    }
    rows = []
    for first, second in combinations((item[0] for item in EXPERIMENTS), 2):
        first_cases = {
            image_id for image_id, members in membership.items() if first in members
        }
        second_cases = {
            image_id for image_id, members in membership.items() if second in members
        }
        intersection = first_cases & second_cases
        union = first_cases | second_cases
        rows.append(
            {
                "model_a": first,
                "model_b": second,
                "model_a_error_count": len(first_cases),
                "model_b_error_count": len(second_cases),
                "overlap_count": len(intersection),
                "union_count": len(union),
                "jaccard_overlap": len(intersection) / len(union) if union else None,
                "overlap_image_ids": ";".join(sorted(intersection)),
            }
        )
    all_six = set.intersection(
        *(
            set(
                image_id
                for image_id, members in membership.items()
                if experiment in members
            )
            for experiment, _, _ in EXPERIMENTS
        )
    )
    rows.append(
        {
            "model_a": "ALL_SIX",
            "model_b": "ALL_SIX",
            "model_a_error_count": None,
            "model_b_error_count": None,
            "overlap_count": len(all_six),
            "union_count": len(set().union(*membership.values())),
            "jaccard_overlap": None,
            "overlap_image_ids": ";".join(sorted(all_six)),
        }
    )
    return rows


def _disagreement_rows(image_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    model_prediction_columns = [
        f"{experiment_id}_prediction" for experiment_id, _, _ in EXPERIMENTS
    ]
    selected = [row for row in image_rows if row["disagreement"]]
    return sorted(
        (
            {
                "image_id": row["image_id"],
                "relative_path": row["relative_path"],
                "true_label": row["true_label"],
                "prediction_positive_count": row["prediction_positive_count"],
                "prediction_negative_count": row["prediction_negative_count"],
                "prediction_agreement_count": row["prediction_agreement_count"],
                "probability_min": row["probability_min"],
                "probability_max": row["probability_max"],
                "probability_range": row["probability_range"],
                "probability_standard_deviation": row["probability_standard_deviation"],
                **{column: row[column] for column in model_prediction_columns},
            }
            for row in selected
        ),
        key=lambda row: (
            row["prediction_agreement_count"],
            -row["probability_range"],
            row["image_id"],
        ),
    )


def _high_confidence_rows(image_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for row in image_rows:
        for experiment_id, architecture, flip in EXPERIMENTS:
            error = row[f"{experiment_id}_error"]
            prediction = row[f"{experiment_id}_prediction"]
            probability = row[f"{experiment_id}_probability"]
            wrong_class_confidence = (
                1.0 - probability if error == "false_negative" else probability
            )
            if (
                error != "correct"
                and wrong_class_confidence >= HIGH_CONFIDENCE_WRONG_CLASS
            ):
                rows.append(
                    {
                        "image_id": row["image_id"],
                        "relative_path": row["relative_path"],
                        "true_label": row["true_label"],
                        "experiment_id": experiment_id,
                        "architecture": architecture,
                        "horizontal_flip_enabled": flip,
                        "error_type": error,
                        "predicted_label": prediction,
                        "positive_probability": probability,
                        "wrong_class_confidence": wrong_class_confidence,
                        "criterion": (
                            "false_negative_probability_at_most_0.10"
                            if error == "false_negative"
                            else "false_positive_probability_at_least_0.90"
                        ),
                    }
                )
    return rows


def _flip_comparison_rows(image_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for architecture in ARCHITECTURES:
        no_flip_id, flip_id = next(
            (experiment_id, next_id)
            for experiment_id, model_architecture, flip in EXPERIMENTS
            if model_architecture == architecture and not flip
            for next_id, next_architecture, next_flip in EXPERIMENTS
            if next_architecture == architecture and next_flip
        )
        no_flip_fp = sum(
            row[f"{no_flip_id}_error"] == "false_positive" for row in image_rows
        )
        flip_fp = sum(row[f"{flip_id}_error"] == "false_positive" for row in image_rows)
        no_flip_fn = sum(
            row[f"{no_flip_id}_error"] == "false_negative" for row in image_rows
        )
        flip_fn = sum(row[f"{flip_id}_error"] == "false_negative" for row in image_rows)
        rows.append(
            {
                "architecture": architecture,
                "no_flip_experiment_id": no_flip_id,
                "horizontal_flip_experiment_id": flip_id,
                "no_flip_false_positives": no_flip_fp,
                "horizontal_flip_false_positives": flip_fp,
                "false_positive_count_change_flip_minus_no_flip": flip_fp - no_flip_fp,
                "no_flip_false_negatives": no_flip_fn,
                "horizontal_flip_false_negatives": flip_fn,
                "false_negative_count_change_flip_minus_no_flip": flip_fn - no_flip_fn,
                "false_positive_images_removed_by_flip": sum(
                    row[f"{no_flip_id}_error"] == "false_positive"
                    and row[f"{flip_id}_error"] != "false_positive"
                    for row in image_rows
                ),
                "false_positive_images_added_by_flip": sum(
                    row[f"{no_flip_id}_error"] != "false_positive"
                    and row[f"{flip_id}_error"] == "false_positive"
                    for row in image_rows
                ),
                "false_positive_image_ids_added_by_flip": ";".join(
                    row["image_id"]
                    for row in image_rows
                    if row[f"{no_flip_id}_error"] != "false_positive"
                    and row[f"{flip_id}_error"] == "false_positive"
                ),
                "false_negative_images_removed_by_flip": sum(
                    row[f"{no_flip_id}_error"] == "false_negative"
                    and row[f"{flip_id}_error"] != "false_negative"
                    for row in image_rows
                ),
                "false_negative_images_added_by_flip": sum(
                    row[f"{no_flip_id}_error"] != "false_negative"
                    and row[f"{flip_id}_error"] == "false_negative"
                    for row in image_rows
                ),
                "false_negative_image_ids_added_by_flip": ";".join(
                    row["image_id"]
                    for row in image_rows
                    if row[f"{no_flip_id}_error"] != "false_negative"
                    and row[f"{flip_id}_error"] == "false_negative"
                ),
                "false_positive_image_ids_removed_by_flip": ";".join(
                    row["image_id"]
                    for row in image_rows
                    if row[f"{no_flip_id}_error"] == "false_positive"
                    and row[f"{flip_id}_error"] != "false_positive"
                ),
                "false_negative_image_ids_removed_by_flip": ";".join(
                    row["image_id"]
                    for row in image_rows
                    if row[f"{no_flip_id}_error"] == "false_negative"
                    and row[f"{flip_id}_error"] != "false_negative"
                ),
                "comparison_scope": "descriptive paired image-level counts; no tests",
            }
        )
    return rows


def _csv_bytes(
    rows: list[dict[str, Any]], fieldnames: list[str] | None = None
) -> bytes:
    import io

    if fieldnames is None:
        if not rows:
            raise ErrorAnalysisInputError("Cannot infer CSV columns from empty result")
        fieldnames = list(rows[0])
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _plot_results(
    model_rows: list[dict[str, Any]],
    image_rows: list[dict[str, Any]],
    directory: Path,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ErrorAnalysisInputError(
            "Visualization generation requires matplotlib"
        ) from error

    labels = [row["experiment_id"] for row in model_rows]
    x = list(range(len(labels)))
    width = 0.38
    figure, axis = plt.subplots(figsize=(12, 6))
    axis.bar(
        [value - width / 2 for value in x],
        [row["false_positives"] for row in model_rows],
        width,
        label="False positives",
    )
    axis.bar(
        [value + width / 2 for value in x],
        [row["false_negatives"] for row in model_rows],
        width,
        label="False negatives",
    )
    axis.set_xticks(x, labels, rotation=25, ha="right")
    axis.set_ylabel("Image count")
    axis.set_title("Validation false positives and false negatives")
    axis.legend()
    figure.tight_layout()
    figure.savefig(directory / "false_positive_false_negative_comparison.png", dpi=160)
    plt.close(figure)

    distribution: dict[int, int] = {}
    for row in image_rows:
        distribution[row["prediction_positive_count"]] = (
            distribution.get(row["prediction_positive_count"], 0) + 1
        )
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.bar(range(7), [distribution.get(count, 0) for count in range(7)])
    axis.set(
        xlabel="Number of positive predictions among six models",
        ylabel="Image count",
        xticks=range(7),
        title="Validation prediction disagreement distribution",
    )
    figure.tight_layout()
    figure.savefig(directory / "prediction_disagreement_distribution.png", dpi=160)
    plt.close(figure)

    all_six = sum(row["misclassified_model_count"] == 6 for row in image_rows)
    at_least_five = sum(row["misclassified_model_count"] >= 5 for row in image_rows)
    only_one = sum(row["misclassified_model_count"] == 1 for row in image_rows)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.bar(
        ["All six", "At least five", "Exactly one"],
        [all_six, at_least_five, only_one],
        color=["#9b2226", "#ca6702", "#005f73"],
    )
    axis.set_ylabel("Image count")
    axis.set_title("Common validation error overlap")
    figure.tight_layout()
    figure.savefig(directory / "common_error_overlap.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(12, 6))
    correct = [
        EXPECTED_SAMPLES - row["false_positives"] - row["false_negatives"]
        for row in model_rows
    ]
    fp = [row["false_positives"] for row in model_rows]
    fn = [row["false_negatives"] for row in model_rows]
    axis.bar(x, correct, label="Correct", color="#2a9d8f")
    axis.bar(x, fp, bottom=correct, label="False positive", color="#e76f51")
    axis.bar(
        x,
        fn,
        bottom=[a + b for a, b in zip(correct, fp, strict=True)],
        label="False negative",
        color="#e9c46a",
    )
    axis.set_xticks(x, labels, rotation=25, ha="right")
    axis.set_ylabel("Image count")
    axis.set_title("Model-wise validation error distribution")
    axis.legend()
    figure.tight_layout()
    figure.savefig(directory / "model_wise_error_distribution.png", dpi=160)
    plt.close(figure)


def _build_report(
    model_rows: list[dict[str, Any]],
    image_rows: list[dict[str, Any]],
    disagreement_rows: list[dict[str, Any]],
    high_confidence_rows: list[dict[str, Any]],
    flip_rows: list[dict[str, Any]],
    input_hashes: dict[str, str],
    metadata: dict[str, Any],
) -> str:
    all_six = sum(row["misclassified_model_count"] == 6 for row in image_rows)
    five_plus = sum(row["misclassified_model_count"] >= 5 for row in image_rows)
    one_model = sum(row["misclassified_model_count"] == 1 for row in image_rows)
    consensus = sum(row["prediction_agreement_count"] == 6 for row in image_rows)
    most_disputed_count = min(
        (row["prediction_agreement_count"] for row in disagreement_rows),
        default=None,
    )
    most_disputed = [
        row
        for row in disagreement_rows
        if row["prediction_agreement_count"] == most_disputed_count
    ]
    unanimous_ids = [
        row["image_id"]
        for row in image_rows
        if row["prediction_agreement_count"] == len(EXPERIMENTS)
    ]
    lines = [
        "# Exploratory validation error analysis",
        "",
        "**Descriptive development-validation analysis only. Checkpoints were",
        "selected using validation ROC-AUC, so these results are exploratory and",
        "not an independent final performance estimate. No threshold optimization,",
        "hypothesis tests, p-values, or significance claims are included.**",
        "",
        f"- Scope: `{metadata['data_scope']}` / `{metadata['partition']}`",
        f"- Samples: {EXPECTED_SAMPLES} (222 positive, 222 negative)",
        f"- Classification threshold: {THRESHOLD:.1f} (fixed)",
        f"- Configuration fingerprint: `{metadata['configuration_fingerprint']}`",
        f"- Split-manifest SHA-256: `{metadata['split_manifest_sha256']}`",
        f"- Image-integrity-manifest SHA-256: "
        f"`{metadata['image_integrity_manifest_sha256']}`",
        "",
        "## Definitions and limitations",
        "",
        "- FPR = FP / (FP + TN); FNR = FN / (FN + TP); error rate = (FP + FN) / 444.",
        "- Binary prediction disagreement means not all six predictions match. "
        "The probability spread is max minus min across the six models; standard "
        "deviation uses population convention (`ddof=0`).",
        "- “Most consistent” means unanimous binary prediction (agreement count 6); "
        "“most disputed” cases have the smallest majority agreement count, with "
        "probability range used as a descending secondary sort in the CSV.",
        "- High-confidence error means confidence in the incorrect predicted "
        "class is at least 0.90: false negatives have positive probability at "
        "most 0.10; false positives have positive probability at least 0.90. "
        "A false negative with high positive probability or a false positive "
        "with very low positive probability cannot occur under threshold 0.5; "
        "the criteria therefore use confidence in the wrong predicted class.",
        "- Flip/no-flip comparisons are paired image-level count differences, "
        "horizontal flip minus no flip, and are descriptive only.",
        "",
        "## Per-model summary",
        "",
        "| Experiment | TP | TN | FP | FN | FPR | FNR | Error rate | "
        "Sensitivity | Specificity |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in model_rows:
        lines.append(
            f"| {row['experiment_id']} | {row['true_positives']} | "
            f"{row['true_negatives']} | {row['false_positives']} | "
            f"{row['false_negatives']} | {row['false_positive_rate']:.6f} | "
            f"{row['false_negative_rate']:.6f} | {row['error_rate']:.6f} | "
            f"{row['sensitivity']:.6f} | {row['specificity']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Across-model descriptive counts",
            "",
            f"- Misclassified by all six: {all_six}.",
            f"- Misclassified by at least five: {five_plus}.",
            f"- Misclassified by exactly one: {one_model}.",
            f"- Images with unanimous predictions (most consistent): {consensus}.",
            f"- Images with any binary prediction disagreement: "
            f"{len(disagreement_rows)}.",
            "- Most-consistently predicted image IDs (unanimous): "
            + (", ".join(f"`{image_id}`" for image_id in unanimous_ids) or "none."),
            "- Most-disputed image IDs (minimum majority agreement, then largest "
            "probability range): "
            + (", ".join(f"`{row['image_id']}`" for row in most_disputed) or "none."),
            f"- High-confidence errors under the stated wrong-class criterion: "
            f"{len(high_confidence_rows)} model-image records.",
            "",
            "## Horizontal-flip error count changes",
            "",
            "| Architecture | FP count change | FN count change | FP added/removed | "
            "FN added/removed |",
            "|---|---:|---:|---|---|",
        ]
    )
    for row in flip_rows:
        lines.append(
            f"| {row['architecture']} | "
            f"{row['false_positive_count_change_flip_minus_no_flip']:+d} | "
            f"{row['false_negative_count_change_flip_minus_no_flip']:+d} | "
            f"{row['false_positive_images_added_by_flip']}/"
            f"{row['false_positive_images_removed_by_flip']} | "
            f"{row['false_negative_images_added_by_flip']}/"
            f"{row['false_negative_images_removed_by_flip']} |"
        )
    lines.extend(
        [
            "",
            "## Input SHA-256",
            "",
            *[
                f"- `{name}`: `{digest}`"
                for name, digest in sorted(input_hashes.items())
            ],
            "",
            "No held-out test data, images, checkpoints, or model inference were "
            "used by this analysis script.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_outputs(
    output_dir: Path,
    *,
    model_rows: list[dict[str, Any]],
    image_rows: list[dict[str, Any]],
    common_rows: list[dict[str, Any]],
    fp_overlap_rows: list[dict[str, Any]],
    fn_overlap_rows: list[dict[str, Any]],
    disagreement_rows: list[dict[str, Any]],
    high_confidence_rows: list[dict[str, Any]],
    flip_rows: list[dict[str, Any]],
    report: str,
    metadata: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    destinations = {name: output_dir / name for name in OUTPUT_NAMES}
    existing = [path for path in destinations.values() if path.exists()]
    if existing:
        raise FileExistsError(
            f"Refusing to overwrite error-analysis outputs: {existing}"
        )

    with tempfile.TemporaryDirectory(
        prefix=".validation-error-analysis-", dir=output_dir
    ) as temporary:
        temporary_root = Path(temporary)
        _plot_results(model_rows, image_rows, temporary_root)
        empty_headers = {
            "common_error_cases.csv": [
                "image_id",
                "relative_path",
                "true_label",
                "misclassified_model_count",
                "common_error_group",
                *[f"{experiment_id}_error" for experiment_id, _, _ in EXPERIMENTS],
            ],
            "prediction_disagreement.csv": [
                "image_id",
                "relative_path",
                "true_label",
                "prediction_positive_count",
                "prediction_negative_count",
                "prediction_agreement_count",
                "probability_min",
                "probability_max",
                "probability_range",
                "probability_standard_deviation",
                *[f"{experiment_id}_prediction" for experiment_id, _, _ in EXPERIMENTS],
            ],
            "high_confidence_errors.csv": [
                "image_id",
                "relative_path",
                "true_label",
                "experiment_id",
                "architecture",
                "horizontal_flip_enabled",
                "error_type",
                "predicted_label",
                "positive_probability",
                "wrong_class_confidence",
                "criterion",
            ],
        }
        payloads = {
            "per_model_error_summary.csv": _csv_bytes(model_rows),
            "per_image_error_patterns.csv": _csv_bytes(image_rows),
            "common_error_cases.csv": _csv_bytes(
                common_rows, empty_headers["common_error_cases.csv"]
            ),
            "false_positive_overlap.csv": _csv_bytes(fp_overlap_rows),
            "false_negative_overlap.csv": _csv_bytes(fn_overlap_rows),
            "prediction_disagreement.csv": _csv_bytes(
                disagreement_rows, empty_headers["prediction_disagreement.csv"]
            ),
            "high_confidence_errors.csv": _csv_bytes(
                high_confidence_rows, empty_headers["high_confidence_errors.csv"]
            ),
            "horizontal_flip_error_comparison.csv": _csv_bytes(flip_rows),
            "validation_error_analysis_report.md": report.encode("utf-8"),
            "validation_error_analysis_metadata.json": (
                json.dumps(metadata, indent=2, allow_nan=False) + "\n"
            ).encode("utf-8"),
        }
        for name in OUTPUT_NAMES:
            if name.endswith(".png"):
                payloads[name] = (temporary_root / name).read_bytes()
        for name, payload in payloads.items():
            (temporary_root / name).write_bytes(payload)
        linked: list[Path] = []
        try:
            for name in OUTPUT_NAMES:
                os.link(temporary_root / name, destinations[name])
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
            raise ErrorAnalysisInputError(
                f"Input directory must be the approved validation export path: "
                f"{APPROVED_PREDICTIONS_DIR}"
            )
        output_root = args.output_dir.resolve()
        if output_root == input_root or input_root in output_root.parents:
            raise ErrorAnalysisInputError(
                "Output directory must be separate from the prediction input directory"
            )
        inference_metadata, predictions, input_hashes = _load_inputs(args.input_dir)
        model_rows = _model_summary(predictions)
        image_rows = _image_rows(predictions)
        common_rows = _common_error_rows(image_rows)
        fp_overlap_rows = _overlap_rows(image_rows, "false_positive")
        fn_overlap_rows = _overlap_rows(image_rows, "false_negative")
        disagreement_rows = _disagreement_rows(image_rows)
        high_confidence_rows = _high_confidence_rows(image_rows)
        flip_rows = _flip_comparison_rows(image_rows)
        output_metadata = {
            "report_type": "exploratory_validation_error_analysis",
            "data_scope": inference_metadata["data_scope"],
            "partition": inference_metadata["partition"],
            "sample_count": EXPECTED_SAMPLES,
            "label_counts": {"negative": 222, "positive": 222},
            "classification_threshold": THRESHOLD,
            "high_confidence_wrong_class_threshold": HIGH_CONFIDENCE_WRONG_CLASS,
            "checkpoint_selection_metric": "validation_roc_auc",
            "interpretation": (
                "Descriptive exploratory validation analysis; checkpoints were "
                "selected using validation ROC-AUC."
            ),
            "hypothesis_tests_performed": False,
            "threshold_optimized": False,
            "input_sha256": input_hashes,
            "inference_metadata": inference_metadata,
        }
        report = _build_report(
            model_rows,
            image_rows,
            disagreement_rows,
            high_confidence_rows,
            flip_rows,
            input_hashes,
            inference_metadata,
        )
        _write_outputs(
            args.output_dir,
            model_rows=model_rows,
            image_rows=image_rows,
            common_rows=common_rows,
            fp_overlap_rows=fp_overlap_rows,
            fn_overlap_rows=fn_overlap_rows,
            disagreement_rows=disagreement_rows,
            high_confidence_rows=high_confidence_rows,
            flip_rows=flip_rows,
            report=report,
            metadata=output_metadata,
        )
    except (
        ErrorAnalysisInputError,
        FileExistsError,
        OSError,
        ValueError,
        TypeError,
    ) as error:
        print(f"ERROR: Validation error analysis blocked: {error}")
        return 2
    print(f"Descriptive validation error analysis written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
