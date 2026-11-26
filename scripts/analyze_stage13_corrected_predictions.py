"""Analyze accepted Stage 13 corrected prediction exports without inference."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import sys
import tomllib
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import PIL
import torch
import torchvision

from cardiomegaly.evaluation.comparison import ComparisonRow, export_comparison_csv
from cardiomegaly.evaluation.metrics import (
    calculate_calibration_metrics,
    calculate_metrics,
    precision_recall_curve_data,
    roc_curve_data,
)
from cardiomegaly.evaluation.predictions import PredictionRecord
from cardiomegaly.evaluation.visualization import (
    plot_confusion_matrix,
    plot_metric_comparison,
    plot_precision_recall_curves,
    plot_roc_curves,
)
from cardiomegaly.statistics.analysis import (
    bootstrap_confidence_intervals,
    exact_mcnemar_test,
    paired_delong_test,
    paired_percentile_auc_difference,
)

_EXPERIMENTS = {
    "resnet18_no_flip_84379f5ec71e": (
        "resnet18",
        False,
        "0994f13ff50e230ed0f042b0fe5f67394b33d58b926e45b8737d9bfe189f1c48",
    ),
    "resnet18_horizontal_flip_06a436565256": (
        "resnet18",
        True,
        "fc6a34320c80f21daf35565530101efeed9b5267f6e7a9ea8e37e56aee518998",
    ),
    "efficientnet_b0_no_flip_172a343a928e": (
        "efficientnet_b0",
        False,
        "1b0a46b4db8eda4b01619215baa4ef8cfd6f75c211e1ea203cb8f2eec8e2071d",
    ),
    "efficientnet_b0_horizontal_flip_6a975bd7d674": (
        "efficientnet_b0",
        True,
        "b2e48ada981ee95a57c69093036e6ba72d19a80a09e388bfc3c2bc8bba57d3e6",
    ),
    "mobilenet_v2_no_flip_42c7dd238088": (
        "mobilenet_v2",
        False,
        "dee7bf8508e7fe67824c4e74b100cbd5e9b9242dc586a8d61dcd743209e97a96",
    ),
    "mobilenet_v2_horizontal_flip_98e1f9823674": (
        "mobilenet_v2",
        True,
        "aaae3fee9efdd06caa197f26bc85a475f1e99f67608c5b365c85f4654de3a168",
    ),
}
_ARCHITECTURE_PAIRS = (
    ("resnet18", "efficientnet_b0"),
    ("resnet18", "mobilenet_v2"),
    ("efficientnet_b0", "mobilenet_v2"),
)
_EXPECTED_SPLIT_SHA256 = (
    "12f2eca66411719680e6da0659a36e45e9def46cdf9e683e3d0f3e7cc70fb59a"
)
_EXPECTED_IMAGE_SHA256 = (
    "06d27664abba6e1de274851deca9b263cf5836aecca434f112205607dd70d7d8"
)
_EXPECTED_LOCK_SHA256 = (
    "8a3517d26cfe104d442eddd2d0ef0ac625d7f0512bf4043a33d3ad6b727d729b"
)
_EXPECTED_AUTH_SHA256 = (
    "7da741c02a01a295b868329ab988c6fac53bc9f2c5cc7f6aedf4472fcb99cece"
)
_PREDICTIONS = Path(
    "results/stage13_independent_test_evaluation_attempt_02/predictions"
)
_CORRECTION_REPORT = Path(
    "results/stage13_independent_test_evaluation_attempt_02/validation_report.json"
)
_CORRECTION_INVENTORY = Path(
    "results/stage13_independent_test_evaluation_attempt_02/output_inventory.json"
)
_SPLIT = Path("data/manifests/split_manifest.csv")
_IMAGE = Path("results/data_audit/milestone2-final/image_manifest.csv")
_LOCK = Path("results/experiment_lock.json")
_AUTHORIZATION = Path("results/final_test_authorization.json")
_CONFIG = Path("configs/experiment.toml")
_OUTPUT = Path("results/stage13_independent_test_evaluation_analysis")
_COUNT = 1_114


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        _require(reader.fieldnames is not None, f"Missing CSV header: {path}")
        return list(reader.fieldnames), list(reader)


def _write_csv(
    path: Path,
    fields: list[str],
    rows: list[dict[str, Any]],
) -> None:
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=fields,
            extrasaction="raise",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(payload, output, indent=2, allow_nan=False)
        output.write("\n")


def _calibration_bins(
    labels: list[int],
    probabilities: list[float],
    count: int = 10,
) -> list[dict[str, Any]]:
    rows = []
    for index in range(count):
        lower = index / count
        upper = (index + 1) / count
        selected = [
            position
            for position, probability in enumerate(probabilities)
            if lower <= probability
            and (probability < upper or (index == count - 1 and probability <= upper))
        ]
        if selected:
            mean_probability = sum(probabilities[i] for i in selected) / len(selected)
            observed_rate = sum(labels[i] for i in selected) / len(selected)
            absolute_error = abs(mean_probability - observed_rate)
            contribution = len(selected) / len(labels) * absolute_error
        else:
            mean_probability = observed_rate = absolute_error = None
            contribution = 0.0
        rows.append(
            {
                "bin_index": index,
                "lower_bound": lower,
                "upper_bound": upper,
                "count": len(selected),
                "mean_probability": mean_probability,
                "observed_positive_fraction": observed_rate,
                "absolute_calibration_error": absolute_error,
                "ece_contribution": contribution,
            }
        )
    return rows


def _calibration_plot(
    bins_by_label: dict[str, list[dict[str, Any]]],
    destination: Path,
) -> None:
    colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1500" height="1100" '
        'viewBox="0 0 1500 1100"><rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Arial,sans-serif" fill="#111">',
        '<text x="750" y="60" text-anchor="middle" font-size="32">'
        "Reliability diagrams (10 equal-width bins)</text>",
        '<rect x="180" y="120" width="850" height="760" fill="none" stroke="#222"/>',
        '<line x1="180" y1="880" x2="1030" y2="120" stroke="#999" '
        'stroke-dasharray="10 10"/>',
        '<text x="605" y="950" text-anchor="middle" font-size="22">'
        "Mean predicted probability</text>",
        '<text x="70" y="500" text-anchor="middle" font-size="22" '
        'transform="rotate(-90 70 500)">Observed positive fraction</text>',
    ]
    for tick in range(6):
        value = tick / 5
        x = 180 + 850 * value
        y = 880 - 760 * value
        parts.append(
            f'<text x="{x}" y="910" text-anchor="middle" font-size="16">'
            f"{value:.1f}</text>"
        )
        parts.append(
            f'<text x="155" y="{y + 5}" text-anchor="end" font-size="16">'
            f"{value:.1f}</text>"
        )
    for model_index, (label, bins) in enumerate(bins_by_label.items()):
        color = colors[model_index % len(colors)]
        points = [
            f"{180 + 850 * row['mean_probability']:.2f},"
            f"{880 - 760 * row['observed_positive_fraction']:.2f}"
            for row in bins
            if row["count"]
        ]
        if points:
            parts.append(
                f'<polyline points="{" ".join(points)}" fill="none" '
                f'stroke="{color}" stroke-width="3"/>'
            )
        legend_y = 1000 + model_index * 24
        parts.append(
            f'<line x1="150" y1="{legend_y}" x2="180" y2="{legend_y}" '
            f'stroke="{color}" stroke-width="4"/>'
            f'<text x="190" y="{legend_y + 5}" font-size="16">{label}</text>'
        )
    parts.append("</g></svg>")
    with destination.open("x", encoding="utf-8", newline="\n") as output:
        output.write("".join(parts))


def _validate_inputs() -> tuple[
    dict[tuple[str, bool], list[PredictionRecord]],
    dict[str, dict[str, Any]],
    dict[str, list[dict[str, Any]]],
    list[dict[str, Any]],
    str,
    str,
]:
    _require(not _OUTPUT.exists(), f"Refusing to overwrite {_OUTPUT}")
    _require(_sha256(_SPLIT) == _EXPECTED_SPLIT_SHA256, "Split hash mismatch")
    _require(_sha256(_IMAGE) == _EXPECTED_IMAGE_SHA256, "Image manifest hash mismatch")
    _require(_sha256(_LOCK) == _EXPECTED_LOCK_SHA256, "Experiment lock hash mismatch")
    _require(
        _sha256(_AUTHORIZATION) == _EXPECTED_AUTH_SHA256,
        "Final authorization hash mismatch",
    )
    lock = json.loads(_LOCK.read_text(encoding="utf-8"))
    authorization = json.loads(_AUTHORIZATION.read_text(encoding="utf-8"))
    _require(
        lock.get("split_manifest_sha256") == _sha256(_SPLIT)
        and lock.get("image_manifest_sha256") == _sha256(_IMAGE),
        "Experiment lock manifest bindings mismatch",
    )
    _require(
        authorization.get("experiment_lock_sha256") == _sha256(_LOCK)
        and authorization.get("split_manifest_sha256") == _sha256(_SPLIT)
        and authorization.get("classification_threshold") == 0.5,
        "Authorization binding or threshold mismatch",
    )
    with _SPLIT.open(encoding="utf-8-sig", newline="") as source:
        split_rows = list(csv.DictReader(source))
    test_rows = [row for row in split_rows if row["final_partition"] == "test"]
    _require(len(test_rows) == _COUNT, "Test split is not exactly 1,114 rows")
    manifest_by_path = {row["relative_path"]: row for row in test_rows}
    manifest_by_id = {row["image_id"]: row for row in test_rows}
    _require(
        len(manifest_by_path) == _COUNT and len(manifest_by_id) == _COUNT,
        "Approved test manifest paths or IDs are not unique",
    )
    with _CONFIG.open("rb") as source:
        config = tomllib.load(source)
    mapping = config["data"]["label_mapping"]
    _require(
        mapping["positive_directory"] == "true"
        and mapping["positive_value"] == 1
        and mapping["negative_directory"] == "false"
        and mapping["negative_value"] == 0,
        "Approved label mapping differs from expected",
    )
    correction_report = json.loads(_CORRECTION_REPORT.read_text(encoding="utf-8"))
    _require(correction_report.get("status") == "PASS", "Correction validation failed")
    correction_inventory = json.loads(_CORRECTION_INVENTORY.read_text(encoding="utf-8"))
    inventory = {
        row["path"].replace("\\", "/"): row["sha256"]
        for row in correction_inventory["files"]
    }
    lock_experiments = {row["experiment_id"]: row for row in lock["experiments"]}
    _require(set(lock_experiments) == set(_EXPERIMENTS), "Lock experiment IDs differ")
    csv_paths = sorted(_PREDICTIONS.glob("*.csv"))
    _require(len(csv_paths) == 6, "Expected exactly six corrected prediction CSVs")

    records: dict[tuple[str, bool], list[PredictionRecord]] = {}
    metric_rows: dict[str, dict[str, Any]] = {}
    calibration_rows: dict[str, list[dict[str, Any]]] = {}
    provenance_rows = []
    reference_ids: list[str] | None = None
    reference_labels: list[str] | None = None
    for csv_path in csv_paths:
        experiment_id = csv_path.stem
        _require(experiment_id in _EXPERIMENTS, f"Unexpected CSV {csv_path.name}")
        architecture, flip, checkpoint_hash = _EXPERIMENTS[experiment_id]
        metadata_path = csv_path.with_suffix(".metadata.json")
        _require(metadata_path.is_file(), f"Missing metadata: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        csv_rel = csv_path.relative_to(_PREDICTIONS.parent).as_posix()
        metadata_rel = metadata_path.relative_to(_PREDICTIONS.parent).as_posix()
        _require(
            inventory.get(csv_rel) == _sha256(csv_path)
            and inventory.get(metadata_rel) == _sha256(metadata_path),
            f"Accepted correction inventory mismatch: {experiment_id}",
        )
        _require(
            metadata.get("artifact_type") == "offline_prediction_export_correction"
            and metadata.get("new_inference_performed") is False
            and metadata.get("test_metrics_calculated") is False,
            f"Correction provenance invalid: {experiment_id}",
        )
        _require(
            metadata.get("split_manifest_sha256") == _sha256(_SPLIT)
            and metadata.get("image_manifest_sha256") == _sha256(_IMAGE)
            and metadata.get("experiment_lock_sha256") == _sha256(_LOCK)
            and metadata.get("corrected_prediction_csv_sha256") == _sha256(csv_path),
            f"Correction binding/hash mismatch: {experiment_id}",
        )
        source_csv = Path(metadata["source_prediction_csv"])
        source_metadata = Path(metadata["source_metadata_json"])
        _require(
            _sha256(source_csv) == metadata.get("source_prediction_csv_sha256")
            and _sha256(source_metadata) == metadata.get("source_metadata_json_sha256"),
            f"Original inference export hash mismatch: {experiment_id}",
        )
        original_metadata = metadata["original_evaluation_metadata"]
        locked = lock_experiments[experiment_id]
        _require(
            original_metadata.get("experiment_id") == experiment_id
            and original_metadata.get("architecture") == architecture
            and original_metadata.get("horizontal_flip_enabled") is flip
            and original_metadata.get("checkpoint_sha256") == checkpoint_hash
            and locked.get("best_checkpoint_sha256") == checkpoint_hash,
            f"Experiment identity or checkpoint metadata mismatch: {experiment_id}",
        )
        _require(
            original_metadata.get("partition") == "test"
            and original_metadata.get("test_evaluation_authorized") is True
            and original_metadata.get("classification_threshold") == 0.5
            and original_metadata.get("threshold_provenance") == "primary_protocol",
            f"Original evaluation metadata mismatch: {experiment_id}",
        )
        fields, rows = _read_csv(csv_path)
        _require(len(rows) == _COUNT, f"Wrong row count: {experiment_id}")
        _require(
            fields
            == [
                "image_id",
                "relative_path",
                "true_label",
                "raw_logit",
                "predicted_probability",
                "predicted_label",
                "classification_threshold",
                "prediction_group",
            ],
            f"Unexpected CSV schema: {experiment_id}",
        )
        ids = [row["image_id"] for row in rows]
        labels = [row["true_label"] for row in rows]
        _require(len(set(ids)) == _COUNT, f"Canonical IDs not unique: {experiment_id}")
        _require(
            set(ids) == set(manifest_by_id),
            f"IDs differ from approved split: {experiment_id}",
        )
        _require(
            reference_ids is None or ids == reference_ids,
            f"ID ordering differs across models: {experiment_id}",
        )
        _require(
            reference_labels is None or labels == reference_labels,
            f"Label ordering differs across models: {experiment_id}",
        )
        reference_ids, reference_labels = ids, labels
        model_records = []
        model_labels, probabilities = [], []
        for row in rows:
            manifest_row = manifest_by_path.get(row["relative_path"])
            _require(manifest_row is not None, f"Extra path in {experiment_id}")
            _require(
                manifest_row["image_id"] == row["image_id"],
                f"Canonical ID/path mismatch in {experiment_id}",
            )
            directory_label = manifest_row["directory_label"]
            if directory_label == mapping["positive_directory"]:
                expected_label = str(mapping["positive_value"])
            elif directory_label == mapping["negative_directory"]:
                expected_label = str(mapping["negative_value"])
            else:
                raise ValueError(f"Unmapped directory label: {directory_label}")
            _require(
                row["true_label"] == expected_label,
                f"Wrong label in {experiment_id}",
            )
            logit = float(row["raw_logit"])
            probability = float(row["predicted_probability"])
            label = int(row["true_label"])
            prediction = int(row["predicted_label"])
            threshold = float(row["classification_threshold"])
            _require(
                math.isfinite(logit)
                and math.isfinite(probability)
                and 0 <= probability <= 1
                and threshold == 0.5,
                f"Invalid numeric prediction in {experiment_id}",
            )
            _require(
                prediction == int(probability >= 0.5),
                f"Threshold classification mismatch in {experiment_id}",
            )
            group = (
                "TP"
                if label == 1 and prediction == 1
                else "TN"
                if label == 0 and prediction == 0
                else "FP"
                if label == 0
                else "FN"
            )
            _require(
                row["prediction_group"] == group,
                f"Group mismatch in {experiment_id}",
            )
            model_labels.append(label)
            probabilities.append(probability)
            model_records.append(
                PredictionRecord(
                    image_id=row["image_id"],
                    relative_path=row["relative_path"],
                    true_label=label,
                    predicted_probability=probability,
                    predicted_label=prediction,
                    classification_threshold=threshold,
                    prediction_group=group,
                    raw_logit=logit,
                )
            )
        records[(architecture, flip)] = model_records
        label_tensor = torch.tensor(model_labels)
        probability_tensor = torch.tensor(probabilities, dtype=torch.float64)
        classification = calculate_metrics(
            label_tensor,
            probability_tensor,
            threshold=0.5,
        )
        calibration = calculate_calibration_metrics(
            label_tensor,
            probability_tensor,
            bin_count=10,
        )
        bins = _calibration_bins(model_labels, probabilities)
        binned_ece = sum(float(row["ece_contribution"]) for row in bins)
        binned_mce = max(
            (float(row["absolute_calibration_error"]) for row in bins if row["count"]),
            default=0.0,
        )
        _require(
            abs(binned_ece - calibration.expected_calibration_error) < 1e-12
            and abs(binned_mce - calibration.maximum_calibration_error) < 1e-12,
            f"Calibration bin summary does not reconcile: {experiment_id}",
        )
        counts = classification.confusion_matrix
        metric_rows[experiment_id] = {
            "experiment_id": experiment_id,
            "architecture": architecture,
            "horizontal_flip_enabled": flip,
            "checkpoint_sha256": checkpoint_hash,
            "sample_count": _COUNT,
            "threshold": 0.5,
            "roc_auc": classification.roc_auc,
            "average_precision": classification.average_precision,
            "accuracy": classification.accuracy,
            "precision": classification.precision,
            "sensitivity": classification.recall,
            "specificity": classification.specificity,
            "f1": classification.f1,
            "true_negatives": counts.true_negatives,
            "false_positives": counts.false_positives,
            "false_negatives": counts.false_negatives,
            "true_positives": counts.true_positives,
            "false_positive_rate": counts.false_positives
            / (counts.true_negatives + counts.false_positives),
            "false_negative_rate": counts.false_negatives
            / (counts.true_positives + counts.false_negatives),
            **asdict(calibration),
        }
        calibration_rows[experiment_id] = bins
        provenance_rows.append(
            {
                "experiment_id": experiment_id,
                "architecture": architecture,
                "horizontal_flip_enabled": flip,
                "checkpoint_sha256": checkpoint_hash,
                "prediction_csv": str(csv_path.resolve()),
                "prediction_csv_sha256": _sha256(csv_path),
                "correction_metadata": str(metadata_path.resolve()),
                "correction_metadata_sha256": _sha256(metadata_path),
                "source_prediction_csv_sha256": metadata[
                    "source_prediction_csv_sha256"
                ],
                "source_metadata_json_sha256": metadata["source_metadata_json_sha256"],
            }
        )
    expected_conditions = {
        (architecture, flip)
        for architecture in ("resnet18", "efficientnet_b0", "mobilenet_v2")
        for flip in (False, True)
    }
    _require(set(records) == expected_conditions, "Expected exactly all six conditions")
    assert reference_ids is not None and reference_labels is not None
    return (
        records,
        metric_rows,
        calibration_rows,
        provenance_rows,
        hashlib.sha256("\n".join(reference_ids).encode()).hexdigest(),
        hashlib.sha256("\n".join(reference_labels).encode()).hexdigest(),
    )


def _run() -> dict[str, Any]:
    (
        records,
        metrics,
        calibration,
        input_provenance,
        image_id_order_hash,
        label_order_hash,
    ) = _validate_inputs()
    _OUTPUT.mkdir(parents=True, exist_ok=False)
    for directory in (
        "metrics",
        "calibration",
        "statistics",
        "plots",
        "reports",
        "provenance",
    ):
        (_OUTPUT / directory).mkdir()

    metric_rows = list(metrics.values())
    _write_csv(
        _OUTPUT / "metrics" / "per_model_metrics.csv",
        list(metric_rows[0]),
        metric_rows,
    )
    _write_json(
        _OUTPUT / "metrics" / "per_model_metrics.json",
        {"status": "ANALYZED_FROM_CORRECTED_PREDICTIONS", "models": metrics},
    )
    bin_rows = [
        {"experiment_id": experiment, **row}
        for experiment, rows in calibration.items()
        for row in rows
    ]
    _write_csv(
        _OUTPUT / "calibration" / "reliability_bins.csv",
        list(bin_rows[0]),
        bin_rows,
    )

    standalone_intervals = [
        asdict(interval)
        for experiment_id, (architecture, flip, _) in _EXPERIMENTS.items()
        for interval in bootstrap_confidence_intervals(
            records[(architecture, flip)],
            resamples=2_000,
            seed=42,
            experiment=experiment_id,
        )
    ]
    _write_csv(
        _OUTPUT / "statistics" / "model_bootstrap_intervals.csv",
        list(standalone_intervals[0]),
        standalone_intervals,
    )
    delong, mcnemar, paired_bootstrap = [], [], []
    for flip in (False, True):
        condition = "horizontal_flip" if flip else "no_flip"
        for model_a, model_b in _ARCHITECTURE_PAIRS:
            first, second = records[(model_a, flip)], records[(model_b, flip)]
            delong.append(
                asdict(
                    paired_delong_test(
                        first,
                        second,
                        alpha=0.05 / 6,
                        model_a=model_a,
                        model_b=model_b,
                        condition=condition,
                    )
                )
            )
            mcnemar.append(
                asdict(
                    exact_mcnemar_test(
                        first,
                        second,
                        alpha=0.05 / 6,
                        model_a=model_a,
                        model_b=model_b,
                        condition=condition,
                    )
                )
            )
            paired_bootstrap.append(
                asdict(
                    paired_percentile_auc_difference(
                        first,
                        second,
                        resamples=2_000,
                        seed=42,
                        model_a=model_a,
                        model_b=model_b,
                        condition=condition,
                    )
                )
            )
    _require(
        len(delong) == len(mcnemar) == len(paired_bootstrap) == 6,
        "Paired comparison count differs from frozen plan",
    )
    for name, rows in (
        ("paired_delong.csv", delong),
        ("exact_mcnemar.csv", mcnemar),
        ("paired_auc_accuracy_bootstrap.csv", paired_bootstrap),
    ):
        _write_csv(_OUTPUT / "statistics" / name, list(rows[0]), rows)

    descriptive = []
    for architecture in ("resnet18", "efficientnet_b0", "mobilenet_v2"):
        no_flip = next(
            row
            for row in metric_rows
            if row["architecture"] == architecture
            and not row["horizontal_flip_enabled"]
        )
        flip = next(
            row
            for row in metric_rows
            if row["architecture"] == architecture and row["horizontal_flip_enabled"]
        )
        for metric in (
            "roc_auc",
            "average_precision",
            "accuracy",
            "precision",
            "sensitivity",
            "specificity",
            "f1",
            "expected_calibration_error",
            "maximum_calibration_error",
            "brier_score",
            "log_loss",
        ):
            descriptive.append(
                {
                    "architecture": architecture,
                    "metric": metric,
                    "no_flip": no_flip[metric],
                    "horizontal_flip": flip[metric],
                    "horizontal_flip_minus_no_flip": flip[metric] - no_flip[metric],
                    "inference": "descriptive_only_no_test",
                }
            )
    _write_csv(
        _OUTPUT / "statistics" / "flip_condition_descriptive_only.csv",
        list(descriptive[0]),
        descriptive,
    )

    roc_curves, pr_curves, comparisons = {}, {}, []
    for architecture in ("resnet18", "efficientnet_b0", "mobilenet_v2"):
        for flip in (False, True):
            records_for_model = records[(architecture, flip)]
            labels = torch.tensor([record.true_label for record in records_for_model])
            probabilities = torch.tensor(
                [record.predicted_probability for record in records_for_model],
                dtype=torch.float64,
            )
            label = f"{architecture} / {'horizontal_flip' if flip else 'no_flip'}"
            roc_curves[label] = roc_curve_data(labels, probabilities)
            pr_curves[label] = precision_recall_curve_data(labels, probabilities)
            metric = next(
                row
                for row in metric_rows
                if row["architecture"] == architecture
                and row["horizontal_flip_enabled"] is flip
            )
            classification = calculate_metrics(labels, probabilities, threshold=0.5)
            comparisons.append(
                ComparisonRow(
                    architecture=architecture,
                    augmentation="horizontal_flip" if flip else "no_flip",
                    accuracy=classification.accuracy,
                    precision=classification.precision,
                    recall=classification.recall,
                    specificity=classification.specificity,
                    f1=classification.f1,
                    roc_auc=classification.roc_auc,
                    average_precision=classification.average_precision,
                )
            )
            from cardiomegaly.evaluation.metrics import ConfusionCounts

            counts = ConfusionCounts(
                metric["true_negatives"],
                metric["false_positives"],
                metric["false_negatives"],
                metric["true_positives"],
            )
            plot_confusion_matrix(
                counts,
                _OUTPUT
                / "plots"
                / (
                    f"confusion_{architecture}_"
                    f"{'horizontal_flip' if flip else 'no_flip'}.svg"
                ),
                title=(
                    f"{architecture} / "
                    f"{'horizontal_flip' if flip else 'no_flip'} — threshold 0.5"
                ),
            )
    plot_roc_curves(
        roc_curves,
        _OUTPUT / "plots" / "roc_curves.svg",
        title="Held-out Test ROC Curves (corrected exports)",
    )
    plot_precision_recall_curves(
        pr_curves,
        _OUTPUT / "plots" / "precision_recall_curves.svg",
        title="Held-out Test Precision-Recall Curves",
    )
    export_comparison_csv(
        comparisons,
        _OUTPUT / "metrics" / "classification_comparison.csv",
    )
    plot_metric_comparison(
        comparisons,
        _OUTPUT / "plots" / "metric_comparison.svg",
        title="Held-out Test Classification Metrics (threshold 0.5)",
    )
    _calibration_plot(
        {
            f"{architecture} / {'horizontal_flip' if flip else 'no_flip'}": calibration[
                experiment_id
            ]
            for experiment_id, (architecture, flip, _) in _EXPERIMENTS.items()
        },
        _OUTPUT / "plots" / "calibration_reliability.svg",
    )

    split_hash, image_hash = _sha256(_SPLIT), _sha256(_IMAGE)
    lock_hash, auth_hash = _sha256(_LOCK), _sha256(_AUTHORIZATION)
    provenance = {
        "analysis_status": "COMPLETE",
        "analysis_source": str(_PREDICTIONS),
        "prediction_origin": (
            "First authorized inference attempt; canonical image IDs added by the "
            "accepted offline export correction; no new inference."
        ),
        "inference_performed_during_analysis": False,
        "image_contents_accessed": False,
        "checkpoints_loaded": False,
        "patient_level_independence": "UNKNOWN",
        "test_image_count": _COUNT,
        "image_id_order_sha256": image_id_order_hash,
        "ground_truth_order_sha256": label_order_hash,
        "threshold": 0.5,
        "split_manifest_sha256": split_hash,
        "image_manifest_sha256": image_hash,
        "experiment_lock_sha256": lock_hash,
        "final_test_authorization_sha256": auth_hash,
        "correction_validation_report_sha256": _sha256(_CORRECTION_REPORT),
        "correction_output_inventory_sha256": _sha256(_CORRECTION_INVENTORY),
        "inputs": input_provenance,
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "pillow": PIL.__version__,
            "platform": platform.platform(),
        },
        "protocol": {
            "bootstrap_resamples": 2_000,
            "seed": 42,
            "confidence_interval": "percentile 95%, linear interpolation",
            "paired_tests": "three architecture pairs within each flip condition",
            "delong": "paired DeLong, two-sided normal approximation",
            "mcnemar": "exact two-sided",
            "bonferroni_family_size": 6,
            "bonferroni_alpha": 0.05 / 6,
            "flip_no_flip": "descriptive only",
            "ece_bins": 10,
            "log_loss_probability_clip": 1e-15,
        },
    }
    _write_json(_OUTPUT / "provenance" / "analysis_metadata.json", provenance)

    report_lines = [
        "# Stage 13 Independent Test Evaluation — Corrected Exports",
        "",
        "**Analysis status: COMPLETE.** Results were calculated offline from the",
        "accepted corrected prediction exports. Predictions originated in the",
        "first authorized inference attempt; canonical image IDs were restored",
        "from the approved split manifest. No new inference was run.",
        "",
        "- Test images: 1,114",
        "- Threshold: 0.5",
        "- Patient-level independence: **UNKNOWN**",
        "- Checkpoints loaded or image contents accessed during this analysis: no",
        "",
        "## Per-model metrics",
        "",
        (
            "| Experiment | ROC-AUC | AP | Accuracy | Precision | Sensitivity | "
            "Specificity | F1 | ECE | MCE | Brier | Log loss | TN | FP | FN | TP |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metric_rows:
        values = [row["experiment_id"]]
        values.extend(
            f"{row[key]:.6f}"
            for key in (
                "roc_auc",
                "average_precision",
                "accuracy",
                "precision",
                "sensitivity",
                "specificity",
                "f1",
                "expected_calibration_error",
                "maximum_calibration_error",
                "brier_score",
                "log_loss",
            )
        )
        values.extend(
            str(row[key])
            for key in (
                "true_negatives",
                "false_positives",
                "false_negatives",
                "true_positives",
            )
        )
        report_lines.append("| " + " | ".join(values) + " |")
    report_lines.extend(
        [
            "",
            "## Paired statistical comparisons",
            "",
            "Bonferroni-adjusted alpha is 0.05/6 = 0.008333333 per family.",
            "Flip/no-flip effects are descriptive only.",
            "",
            "### Paired DeLong",
            "",
            (
                "| Condition | Model A | Model B | AUC difference | p-value | "
                "Adjusted p | Status |"
            ),
            "|---|---|---|---:|---:|---:|---|",
        ]
    )
    for row in delong:
        p_value = "" if row["p_value"] is None else f"{row['p_value']:.8g}"
        adjusted = (
            ""
            if row["corrected_p_value"] is None
            else f"{row['corrected_p_value']:.8g}"
        )
        report_lines.append(
            f"| {row['condition']} | {row['model_a']} | {row['model_b']} | "
            f"{row['auc_difference_a_minus_b']:.6f} | {p_value} | {adjusted} | "
            f"{row['inference_status']} |"
        )
    report_lines.extend(
        [
            "",
            "### Exact McNemar",
            "",
            (
                "| Condition | Model A | Model B | A-only correct | "
                "B-only correct | Discordant | p-value | Adjusted p | Significant |"
            ),
            "|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in mcnemar:
        report_lines.append(
            f"| {row['condition']} | {row['model_a']} | {row['model_b']} | "
            f"{row['a_correct_b_incorrect']} | {row['a_incorrect_b_correct']} | "
            f"{row['discordant_pairs']} | {row['p_value']:.8g} | "
            f"{row['corrected_p_value']:.8g} | {row['significant']} |"
        )
    report_lines.extend(
        [
            "",
            "Standalone accuracy, F1, ROC-AUC and AP intervals, plus paired",
            "ROC-AUC and accuracy difference intervals, use 2,000 image-level",
            "resamples, seed 42, and linear-interpolated percentile 95% intervals.",
            "Undefined one-class bootstrap draws are counted for ROC-AUC/AP and",
            "excluded only from those intervals.",
            "",
            "Ten fixed equal-width reliability bins and the calibration plot",
            "provide calibration analysis; no recalibration was performed.",
            "Brier score and binary log loss are reported above.",
            "",
            "These are image-level estimates. Patient-level independence is",
            "unknown; no clinical suitability or broader generalization claim",
            "is made. No test result was used to change model selection.",
            "",
        ]
    )
    with (_OUTPUT / "reports" / "stage13_test_evaluation_report.md").open(
        "x", encoding="utf-8", newline="\n"
    ) as report:
        report.write("\n".join(report_lines))

    files = sorted(path for path in _OUTPUT.rglob("*") if path.is_file())
    inventory = [
        {
            "path": path.relative_to(_OUTPUT).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in files
    ]
    _write_json(
        _OUTPUT / "output_inventory.json",
        {
            "inventory_excludes_itself": True,
            "file_count_excluding_inventory": len(inventory),
            "files": inventory,
        },
    )
    return {
        "output_directory": str(_OUTPUT),
        "prediction_count": len(records),
        "metric_rows": len(metric_rows),
        "standalone_bootstrap_intervals": len(standalone_intervals),
        "paired_delong_tests": len(delong),
        "paired_mcnemar_tests": len(mcnemar),
        "paired_bootstrap_comparisons": len(paired_bootstrap),
        "files_excluding_inventory": len(inventory),
        "inventory_sha256": _sha256(_OUTPUT / "output_inventory.json"),
        "report": str(_OUTPUT / "reports" / "stage13_test_evaluation_report.md"),
    }


if __name__ == "__main__":
    print(json.dumps(_run(), indent=2, sort_keys=True))
