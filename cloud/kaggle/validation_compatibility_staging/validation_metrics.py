"""Exploratory metrics for the six fixed-threshold validation prediction files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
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
THRESHOLD = 0.5
EXPECTED_SAMPLES = 444
EXPECTED_LABEL_COUNTS = {0: 222, 1: 222}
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
    "validation_model_metrics.csv",
    "horizontal_flip_metrics_comparison.csv",
    "validation_confusion_matrices.csv",
    "validation_metrics_report.md",
    "validation_roc_comparison.png",
    "validation_precision_recall_comparison.png",
    "validation_metrics_metadata.json",
)


class MetricsInputError(ValueError):
    """Raised when prediction files or their provenance fail validation."""


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate exploratory validation metrics at the fixed 0.5 "
            "classification threshold. No inference or statistical testing is run."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("/kaggle/working/validation_predictions"),
        help="Directory containing six prediction CSV files and inference metadata.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/kaggle/working/validation_predictions"),
        help="New-output destination; existing output files are never overwritten.",
    )
    return parser.parse_args()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_hex_digest(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value.lower())
    ):
        raise MetricsInputError(f"Invalid SHA-256 value for {label}")
    return value.lower()


def _sigmoid(logits: Any) -> Any:
    import numpy as np

    values = np.asarray(logits, dtype=np.float64)
    result = np.empty_like(values)
    nonnegative = values >= 0
    result[nonnegative] = 1.0 / (1.0 + np.exp(-values[nonnegative]))
    exp_values = np.exp(values[~nonnegative])
    result[~nonnegative] = exp_values / (1.0 + exp_values)
    return result


def _canonical_id(relative_path: str) -> str:
    path = PurePosixPath(relative_path)
    if (
        not relative_path
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in relative_path
        or not path.suffix
    ):
        raise MetricsInputError(f"Invalid prediction relative_path: {relative_path!r}")
    return path.with_suffix("").as_posix()


def _load_metadata(path: Path) -> dict[str, Any]:
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise MetricsInputError(f"Cannot read inference metadata: {error}") from error
    if not isinstance(metadata, dict):
        raise MetricsInputError("Inference metadata must be a JSON object")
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
        raise MetricsInputError(
            "Inference metadata has an invalid scope or sample count"
        )
    for field in (
        "source_manifest_sha256",
        "split_manifest_sha256",
        "image_integrity_manifest_sha256",
        "configuration_fingerprint",
        "validation_sample_order_sha256",
    ):
        _require_hex_digest(metadata.get(field), field)

    expected_ids = {experiment_id for experiment_id, _, _ in EXPERIMENTS}
    checkpoint_hashes = metadata.get("checkpoint_sha256")
    experiment_fingerprints = metadata.get("experiment_configuration_fingerprints")
    for label, mapping in (
        ("checkpoint_sha256", checkpoint_hashes),
        ("experiment_configuration_fingerprints", experiment_fingerprints),
    ):
        if not isinstance(mapping, dict) or set(mapping) != expected_ids:
            raise MetricsInputError(f"Metadata {label} does not contain all six runs")
        for experiment_id, digest in mapping.items():
            _require_hex_digest(digest, f"{label}.{experiment_id}")
    if not isinstance(metadata.get("environment"), dict):
        raise MetricsInputError("Inference metadata has no environment object")
    return metadata


def _read_predictions(
    path: Path,
    *,
    experiment_id: str,
    architecture: str,
    horizontal_flip_enabled: bool,
) -> dict[str, Any]:
    import numpy as np

    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if not PREDICTION_COLUMNS.issubset(reader.fieldnames or ()):
                raise MetricsInputError(
                    f"Prediction CSV schema is incomplete: {path.name}"
                )
            rows = list(reader)
    except OSError as error:
        raise MetricsInputError(
            f"Cannot read prediction CSV {path}: {error}"
        ) from error

    if len(rows) != EXPECTED_SAMPLES:
        raise MetricsInputError(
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
            != ("True" if horizontal_flip_enabled else "False")
        ):
            raise MetricsInputError(
                f"Experiment metadata differs at {path.name}:{row_number}"
            )
        try:
            label = int(row["true_label"])
            prediction = int(row["predicted_label"])
            logit = float(row["raw_logit"])
            probability = float(row["positive_probability"])
            threshold = float(row["classification_threshold"])
        except (TypeError, ValueError) as error:
            raise MetricsInputError(
                f"Invalid numeric prediction value at {path.name}:{row_number}"
            ) from error
        if label not in (0, 1) or prediction not in (0, 1):
            raise MetricsInputError(f"Non-binary label/prediction in {path.name}")
        if not math.isfinite(logit):
            raise MetricsInputError(f"Non-finite logit in {path.name}")
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise MetricsInputError(
                f"Probability outside finite [0, 1] range in {path.name}"
            )
        if threshold != THRESHOLD:
            raise MetricsInputError(
                f"Unexpected classification threshold in {path.name}"
            )

        relative_path = row["relative_path"]
        image_id = row["image_id"]
        if _canonical_id(relative_path) != image_id:
            raise MetricsInputError(
                f"Image ID is not the canonical relative-path ID in {path.name}"
            )
        ids.append(image_id)
        relative_paths.append(relative_path)
        labels.append(label)
        logits.append(logit)
        probabilities.append(probability)
        predictions.append(prediction)

    if len(set(ids)) != EXPECTED_SAMPLES:
        raise MetricsInputError(f"Duplicate canonical image IDs in {path.name}")
    label_counts = {label: labels.count(label) for label in (0, 1)}
    if label_counts != EXPECTED_LABEL_COUNTS:
        raise MetricsInputError(f"Label counts differ in {path.name}: {label_counts}")

    expected_probabilities = _sigmoid(logits)
    if not np.allclose(
        np.asarray(probabilities, dtype=np.float64),
        expected_probabilities,
        rtol=1e-6,
        atol=1e-7,
    ):
        raise MetricsInputError(
            f"Probabilities do not match sigmoid(logits): {path.name}"
        )
    expected_predictions = (np.asarray(probabilities) >= THRESHOLD).astype(int)
    if not np.array_equal(np.asarray(predictions), expected_predictions):
        raise MetricsInputError(f"Predictions do not match threshold 0.5: {path.name}")
    return {
        "experiment_id": experiment_id,
        "architecture": architecture,
        "horizontal_flip_enabled": horizontal_flip_enabled,
        "image_ids": ids,
        "relative_paths": relative_paths,
        "labels": np.asarray(labels, dtype=np.int64),
        "logits": np.asarray(logits, dtype=np.float64),
        "probabilities": np.asarray(probabilities, dtype=np.float64),
        "predictions": np.asarray(predictions, dtype=np.int64),
        "label_counts": label_counts,
    }


def _load_and_validate(
    input_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    root = input_dir.resolve(strict=True)
    if not root.is_dir():
        raise MetricsInputError(f"Input is not a directory: {root}")
    metadata_path = root / "validation_inference_metadata.json"
    if not metadata_path.is_file():
        raise MetricsInputError(f"Missing inference metadata: {metadata_path}")
    metadata = _load_metadata(metadata_path)

    expected_ids = {experiment_id for experiment_id, _, _ in EXPERIMENTS}
    if set(metadata["checkpoint_sha256"]) != expected_ids:
        raise MetricsInputError(
            "Metadata checkpoint hashes do not match six experiments"
        )
    prediction_sets: dict[str, Any] = {}
    input_hashes = {"validation_inference_metadata.json": _sha256_file(metadata_path)}
    for experiment_id, architecture, flip in EXPERIMENTS:
        filename = f"{experiment_id}.validation_predictions.csv"
        path = root / filename
        if not path.is_file():
            raise MetricsInputError(f"Missing prediction CSV: {path}")
        prediction_sets[experiment_id] = _read_predictions(
            path,
            experiment_id=experiment_id,
            architecture=architecture,
            horizontal_flip_enabled=flip,
        )
        input_hashes[filename] = _sha256_file(path)

    first = prediction_sets[EXPERIMENTS[0][0]]
    for experiment_id, _, _ in EXPERIMENTS[1:]:
        current = prediction_sets[experiment_id]
        if (
            current["image_ids"] != first["image_ids"]
            or current["relative_paths"] != first["relative_paths"]
            or not (current["labels"] == first["labels"]).all()
        ):
            raise MetricsInputError(
                f"Validation membership/order/labels differ for {experiment_id}"
            )

    ordered_samples = [
        {
            "image_id": image_id,
            "relative_path": relative_path,
            "true_label": int(label),
        }
        for image_id, relative_path, label in zip(
            first["image_ids"], first["relative_paths"], first["labels"], strict=True
        )
    ]
    order_bytes = json.dumps(
        ordered_samples, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    order_hash = hashlib.sha256(order_bytes).hexdigest()
    if order_hash != metadata["validation_sample_order_sha256"]:
        raise MetricsInputError(
            "Prediction sample order differs from inference metadata"
        )
    return metadata, prediction_sets, input_hashes


def _calculate_metrics(
    predictions: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        brier_score_loss,
        confusion_matrix,
        f1_score,
        log_loss,
        precision_recall_curve,
        precision_score,
        recall_score,
        roc_auc_score,
        roc_curve,
    )

    metric_rows: list[dict[str, Any]] = []
    curves: dict[str, Any] = {}
    for experiment_id, architecture, flip in EXPERIMENTS:
        result = predictions[experiment_id]
        labels = result["labels"]
        probabilities = result["probabilities"]
        predicted = result["predictions"]
        tn, fp, fn, tp = (
            int(value)
            for value in confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
        )
        specificity = tn / (tn + fp) if tn + fp else 0.0
        metrics = {
            "experiment_id": experiment_id,
            "architecture": architecture,
            "horizontal_flip_enabled": flip,
            "sample_count": EXPECTED_SAMPLES,
            "classification_threshold": THRESHOLD,
            "roc_auc": float(roc_auc_score(labels, probabilities)),
            "average_precision": float(average_precision_score(labels, probabilities)),
            "accuracy": float(accuracy_score(labels, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
            "precision": float(precision_score(labels, predicted, zero_division=0)),
            "recall_sensitivity": float(
                recall_score(labels, predicted, zero_division=0)
            ),
            "specificity": float(specificity),
            "f1_score": float(f1_score(labels, predicted, zero_division=0)),
            "brier_score": float(brier_score_loss(labels, probabilities)),
            "binary_log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        }
        if not all(
            math.isfinite(value)
            for key, value in metrics.items()
            if key not in {"experiment_id", "architecture", "horizontal_flip_enabled"}
        ):
            raise MetricsInputError(f"Non-finite metric calculated for {experiment_id}")
        metric_rows.append(metrics)
        fpr, tpr, _ = roc_curve(labels, probabilities)
        precision, recall, _ = precision_recall_curve(labels, probabilities)
        curves[experiment_id] = {
            "fpr": fpr,
            "tpr": tpr,
            "precision": precision,
            "recall": recall,
            "roc_auc": metrics["roc_auc"],
            "average_precision": metrics["average_precision"],
        }
        result["confusion"] = {
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
        }
    return metric_rows, curves


def _flip_comparisons(metric_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metrics = (
        ("roc_auc", "roc_auc"),
        ("average_precision", "average_precision"),
        ("accuracy", "accuracy"),
        ("sensitivity", "recall_sensitivity"),
        ("specificity", "specificity"),
        ("f1_score", "f1_score"),
    )
    by_condition = {
        (row["architecture"], row["horizontal_flip_enabled"]): row
        for row in metric_rows
    }
    rows = []
    for architecture in ("resnet18", "efficientnet_b0", "mobilenet_v2"):
        no_flip = by_condition[(architecture, False)]
        flipped = by_condition[(architecture, True)]
        row: dict[str, Any] = {
            "architecture": architecture,
            "comparison": "horizontal_flip_minus_no_flip",
            "no_flip_experiment_id": no_flip["experiment_id"],
            "horizontal_flip_experiment_id": flipped["experiment_id"],
        }
        for label, key in metrics:
            row[f"change_{label}"] = flipped[key] - no_flip[key]
        rows.append(row)
    return rows


def _csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    if not rows:
        raise MetricsInputError("Refusing to write an empty CSV output")
    import io

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _build_report(
    metric_rows: list[dict[str, Any]],
    comparison_rows: list[dict[str, Any]],
    input_hashes: dict[str, str],
    metadata: dict[str, Any],
) -> str:
    lines = [
        "# Exploratory development-validation metrics",
        "",
        "**These are exploratory validation results, not an independent final",
        "performance estimate. Checkpoints were selected using validation ROC-AUC;",
        "reporting metrics on the same validation set is subject to selection",
        "optimism. No formal hypothesis tests, p-values, or threshold optimization",
        "were performed. The threshold is fixed at 0.5.**",
        "",
        f"- Validation samples: {EXPECTED_SAMPLES} (222 positive, 222 negative)",
        f"- Input scope: `{metadata['data_scope']}` / `{metadata['partition']}`",
        f"- Configuration fingerprint: `{metadata['configuration_fingerprint']}`",
        f"- Split-manifest SHA-256: `{metadata['split_manifest_sha256']}`",
        f"- Image-integrity-manifest SHA-256: "
        f"`{metadata['image_integrity_manifest_sha256']}`",
        "",
        "## Model metrics",
        "",
        "| Experiment | ROC-AUC | AP | Accuracy | Balanced accuracy | Precision | "
        "Sensitivity | Specificity | F1 | Brier | Log loss |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metric_rows:
        lines.append(
            "| {experiment_id} | {roc_auc:.6f} | {average_precision:.6f} | "
            "{accuracy:.6f} | {balanced_accuracy:.6f} | {precision:.6f} | "
            "{recall_sensitivity:.6f} | {specificity:.6f} | {f1_score:.6f} | "
            "{brier_score:.6f} | {binary_log_loss:.6f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Descriptive horizontal-flip changes",
            "",
            "Change is horizontal-flip minus no-flip within each architecture; "
            "these are descriptive differences only.",
            "",
            "| Architecture | ROC-AUC | AP | Accuracy | Sensitivity | "
            "Specificity | F1 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in comparison_rows:
        lines.append(
            "| {architecture} | {change_roc_auc:+.6f} | "
            "{change_average_precision:+.6f} | {change_accuracy:+.6f} | "
            "{change_sensitivity:+.6f} | {change_specificity:+.6f} | "
            "{change_f1_score:+.6f} |".format(**row)
        )
    lines.extend(["", "## Input SHA-256", ""])
    lines.extend(
        f"- `{name}`: `{digest}`" for name, digest in sorted(input_hashes.items())
    )
    lines.append("")
    return "\n".join(lines)


def _plot_curves(curves: dict[str, Any], roc_path: Path, pr_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise MetricsInputError(
            "Plot generation requires matplotlib in the Kaggle environment"
        ) from error

    figure, axis = plt.subplots(figsize=(8, 7))
    for experiment_id, curve in curves.items():
        axis.plot(
            curve["fpr"],
            curve["tpr"],
            label=f"{experiment_id} (AUC={curve['roc_auc']:.3f})",
        )
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    axis.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.set_title("Validation ROC curves (exploratory)")
    axis.legend(fontsize="small", loc="lower right")
    figure.tight_layout()
    figure.savefig(roc_path, dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 7))
    for experiment_id, curve in curves.items():
        axis.plot(
            curve["recall"],
            curve["precision"],
            label=f"{experiment_id} (AP={curve['average_precision']:.3f})",
        )
    axis.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    axis.set_title("Validation precision-recall curves (exploratory)")
    axis.legend(fontsize="small", loc="best")
    figure.tight_layout()
    figure.savefig(pr_path, dpi=160)
    plt.close(figure)


def _write_outputs(
    output_dir: Path,
    *,
    metric_rows: list[dict[str, Any]],
    comparison_rows: list[dict[str, Any]],
    confusion_rows: list[dict[str, Any]],
    report: str,
    curves: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    destinations = {name: output_dir / name for name in OUTPUT_NAMES}
    existing = [path for path in destinations.values() if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite metrics outputs: {existing}")

    with tempfile.TemporaryDirectory(
        prefix=".validation-metrics-", dir=output_dir
    ) as temporary:
        temporary_root = Path(temporary)
        _plot_curves(
            curves,
            temporary_root / "validation_roc_comparison.png",
            temporary_root / "validation_precision_recall_comparison.png",
        )
        payloads = {
            "validation_model_metrics.csv": _csv_bytes(metric_rows),
            "horizontal_flip_metrics_comparison.csv": _csv_bytes(comparison_rows),
            "validation_confusion_matrices.csv": _csv_bytes(confusion_rows),
            "validation_metrics_report.md": report.encode("utf-8"),
            "validation_roc_comparison.png": (
                temporary_root / "validation_roc_comparison.png"
            ).read_bytes(),
            "validation_precision_recall_comparison.png": (
                temporary_root / "validation_precision_recall_comparison.png"
            ).read_bytes(),
            "validation_metrics_metadata.json": (
                json.dumps(metadata, indent=2, allow_nan=False) + "\n"
            ).encode("utf-8"),
        }
        for name, payload in payloads.items():
            staged = temporary_root / name
            staged.write_bytes(payload)
        for name in OUTPUT_NAMES:
            os.replace(temporary_root / name, destinations[name])


def main() -> int:
    args = _arguments()
    try:
        metadata, predictions, input_hashes = _load_and_validate(args.input_dir)
        metric_rows, curves = _calculate_metrics(predictions)
        comparison_rows = _flip_comparisons(metric_rows)
        confusion_rows = [
            {
                "experiment_id": experiment_id,
                "architecture": architecture,
                "horizontal_flip_enabled": flip,
                **predictions[experiment_id]["confusion"],
            }
            for experiment_id, architecture, flip in EXPERIMENTS
        ]
        output_metadata = {
            "report_type": "exploratory_validation_metrics",
            "data_scope": metadata["data_scope"],
            "partition": metadata["partition"],
            "threshold": THRESHOLD,
            "sample_count": EXPECTED_SAMPLES,
            "label_counts": {"negative": 222, "positive": 222},
            "checkpoint_selection_metric": "validation_roc_auc",
            "interpretation": (
                "Exploratory only; checkpoints were selected using validation "
                "ROC-AUC, so these metrics are not an independent final "
                "performance estimate."
            ),
            "formal_inference_performed": False,
            "threshold_optimized": False,
            "input_metadata": metadata,
            "input_sha256": input_hashes,
        }
        report = _build_report(metric_rows, comparison_rows, input_hashes, metadata)
        _write_outputs(
            args.output_dir,
            metric_rows=metric_rows,
            comparison_rows=comparison_rows,
            confusion_rows=confusion_rows,
            report=report,
            curves=curves,
            metadata=output_metadata,
        )
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise SystemExit(f"Validation metrics blocked: {error}") from error
    print(f"Exploratory validation metrics written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
