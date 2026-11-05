"""Run the frozen, authorization-gated Stage 13 test evaluation."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import PIL
import torch
import torchvision

from cardiomegaly.data.configuration import load_data_pipeline_config
from cardiomegaly.evaluation.authorization import TestEvaluator
from cardiomegaly.evaluation.metrics import (
    calculate_calibration_metrics,
    calculate_metrics,
)
from cardiomegaly.evaluation.provenance import (
    create_verified_test_dataset,
    load_verified_experiment_lock,
    verify_authorization,
)
from cardiomegaly.models.factory import create_model
from cardiomegaly.statistics.analysis import (
    ExperimentKey,
    analyze_prediction_sets,
    write_statistical_outputs,
)

EXPECTED_AUTHORIZATION_SHA256 = (
    "7da741c02a01a295b868329ab988c6fac53bc9f2c5cc7f6aedf4472fcb99cece"
)
EXPECTED_LOCK_SHA256 = (
    "8a3517d26cfe104d442eddd2d0ef0ac625d7f0512bf4043a33d3ad6b727d729b"
)
EXPECTED_SPLIT_MANIFEST_SHA256 = (
    "12f2eca66411719680e6da0659a36e45e9def46cdf9e683e3d0f3e7cc70fb59a"
)
EXPECTED_IMAGE_MANIFEST_SHA256 = (
    "06d27664abba6e1de274851deca9b263cf5836aecca434f112205607dd70d7d8"
)
EXPECTED_TEST_COUNT = 1_114
FROZEN_THRESHOLD = 0.5
FROZEN_EXPERIMENTS = (
    (
        "resnet18_no_flip_84379f5ec71e",
        "resnet18",
        False,
        "0994f13ff50e230ed0f042b0fe5f67394b33d58b926e45b8737d9bfe189f1c48",
    ),
    (
        "resnet18_horizontal_flip_06a436565256",
        "resnet18",
        True,
        "fc6a34320c80f21daf35565530101efeed9b5267f6e7a9ea8e37e56aee518998",
    ),
    (
        "efficientnet_b0_no_flip_172a343a928e",
        "efficientnet_b0",
        False,
        "1b0a46b4db8eda4b01619215baa4ef8cfd6f75c211e1ea203cb8f2eec8e2071d",
    ),
    (
        "efficientnet_b0_horizontal_flip_6a975bd7d674",
        "efficientnet_b0",
        True,
        "b2e48ada981ee95a57c69093036e6ba72d19a80a09e388bfc3c2bc8bba57d3e6",
    ),
    (
        "mobilenet_v2_no_flip_42c7dd238088",
        "mobilenet_v2",
        False,
        "dee7bf8508e7fe67824c4e74b100cbd5e9b9242dc586a8d61dcd743209e97a96",
    ),
    (
        "mobilenet_v2_horizontal_flip_98e1f9823674",
        "mobilenet_v2",
        True,
        "aaae3fee9efdd06caa197f26bc85a475f1e99f67608c5b365c85f4654de3a168",
    ),
)
def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_new(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(payload, output, indent=2, allow_nan=False)
        output.write("\n")


def _metrics_row(result: Any) -> dict[str, Any]:
    records = result.predictions
    labels = torch.tensor([record.true_label for record in records])
    probabilities = torch.tensor(
        [record.predicted_probability for record in records],
        dtype=torch.float64,
    )
    classification = calculate_metrics(
        labels,
        probabilities,
        threshold=FROZEN_THRESHOLD,
    )
    calibration = calculate_calibration_metrics(labels, probabilities, bin_count=10)
    counts = classification.confusion_matrix
    return {
        "threshold": classification.threshold,
        "roc_auc": classification.roc_auc,
        "average_precision": classification.average_precision,
        "accuracy": classification.accuracy,
        "precision": classification.precision,
        "sensitivity": classification.recall,
        "specificity": classification.specificity,
        "f1": classification.f1,
        "false_positive_rate": counts.false_positives
        / (counts.true_negatives + counts.false_positives),
        "false_negative_rate": counts.false_negatives
        / (counts.true_positives + counts.false_negatives),
        "true_negatives": counts.true_negatives,
        "false_positives": counts.false_positives,
        "false_negatives": counts.false_negatives,
        "true_positives": counts.true_positives,
        **asdict(calibration),
        "sample_count": len(records),
    }


def _verify_prediction_files(
    prediction_paths: dict[str, Path],
    expected_image_ids: tuple[str, ...],
) -> tuple[int, str]:
    expected_ids = tuple(expected_image_ids)
    if len(expected_ids) != EXPECTED_TEST_COUNT or len(set(expected_ids)) != len(
        expected_ids
    ):
        raise ValueError("Verified test IDs are not exactly 1,114 unique images")
    expected_labels: tuple[str, ...] | None = None
    for experiment_id, path in prediction_paths.items():
        with path.open(encoding="utf-8-sig", newline="") as predictions_file:
            rows = list(csv.DictReader(predictions_file))
        ids = tuple(row["image_id"] for row in rows)
        labels = tuple(row["true_label"] for row in rows)
        if len(rows) != EXPECTED_TEST_COUNT:
            raise ValueError(f"{experiment_id} prediction row count is not 1,114")
        if len(set(ids)) != EXPECTED_TEST_COUNT:
            raise ValueError(f"{experiment_id} prediction image IDs are not unique")
        if ids != expected_ids:
            raise ValueError(f"{experiment_id} prediction order differs from manifest")
        if any(not row["raw_logit"] for row in rows):
            raise ValueError(f"{experiment_id} has a missing raw logit")
        if expected_labels is None:
            expected_labels = labels
        elif labels != expected_labels:
            raise ValueError("Ground-truth labels differ across prediction files")
    if expected_labels is None:
        raise ValueError("No prediction files were generated")
    order_hash = hashlib.sha256(
        json.dumps(expected_ids, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    return len(expected_ids), order_hash


def _write_stage_report(
    path: Path,
    metric_rows: dict[str, dict[str, Any]],
    statistical_report: Path,
    *,
    sample_count: int,
    sample_order_sha256: str,
) -> None:
    lines = [
        "# Stage 13 Independent Test Evaluation",
        "",
        "**Status: COMPLETE.** The authorized evaluation used all six frozen",
        "checkpoints on the manifest-approved held-out test partition.",
        "",
        f"- Test images: {sample_count}",
        f"- Classification threshold: {FROZEN_THRESHOLD:.1f}",
        f"- Ordered sample-ID SHA-256: `{sample_order_sha256}`",
        "- Patient-level independence: **UNKNOWN**",
        "- Test-time tuning, recalibration, retraining, and model selection: none",
        "",
        (
            "| Experiment | ROC-AUC | AP | Accuracy | Precision | Sensitivity | "
            "Specificity | F1 | ECE | Brier | Log loss | TN | FP | FN | TP |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for experiment_id, metrics in metric_rows.items():
        lines.append(
            "| "
            + " | ".join(
                (
                    experiment_id,
                    f"{metrics['roc_auc']:.6f}",
                    f"{metrics['average_precision']:.6f}",
                    f"{metrics['accuracy']:.6f}",
                    f"{metrics['precision']:.6f}",
                    f"{metrics['sensitivity']:.6f}",
                    f"{metrics['specificity']:.6f}",
                    f"{metrics['f1']:.6f}",
                    f"{metrics['expected_calibration_error']:.6f}",
                    f"{metrics['brier_score']:.6f}",
                    f"{metrics['log_loss']:.6f}",
                    str(metrics["true_negatives"]),
                    str(metrics["false_positives"]),
                    str(metrics["false_negatives"]),
                    str(metrics["true_positives"]),
                )
            )
            + " |"
        )
    lines.extend(
        (
            "",
            "ECE and MCE use ten fixed equal-width probability bins, with the",
            "final bin including probability 1. Binary log loss clips probabilities",
            "to `[1e-15, 1 - 1e-15]`. FPR and FNR, calibration details, strict-load",
            "key results, provenance, and environment are in the machine-readable",
            "outputs and per-experiment metadata.",
            "",
            "Paired bootstrap intervals, paired DeLong comparisons, and exact",
            f"McNemar comparisons are reported in `{statistical_report.name}` and",
            "the accompanying CSV/JSON statistical outputs. Interpret results as",
            "image-level estimates; patient-level independence is unknown, and",
            "these results do not establish clinical suitability or generalization",
            "beyond the evaluated dataset.",
            "",
        )
    )
    with path.open("x", encoding="utf-8", newline="\n") as output:
        output.write("\n".join(lines))


def run_evaluation(
    *,
    config_path: Path,
    lock_path: Path,
    authorization_path: Path,
    output_directory: Path,
) -> dict[str, Path]:
    config_path = config_path.resolve()
    lock_path = lock_path.resolve()
    authorization_path = authorization_path.resolve()
    output_directory = output_directory.resolve()
    if output_directory.exists():
        raise FileExistsError(
            f"Refusing to overwrite Stage 13 output: {output_directory}"
        )

    authorization_sha256 = _sha256_file(authorization_path)
    if authorization_sha256 != EXPECTED_AUTHORIZATION_SHA256:
        raise ValueError("Final-test authorization SHA-256 does not match approval")
    lock_sha256 = _sha256_file(lock_path)
    if lock_sha256 != EXPECTED_LOCK_SHA256:
        raise ValueError("Experiment-lock SHA-256 does not match approved lock")

    lock = load_verified_experiment_lock(lock_path)
    if (
        lock.get("split_manifest_sha256") != EXPECTED_SPLIT_MANIFEST_SHA256
        or lock.get("image_manifest_sha256") != EXPECTED_IMAGE_MANIFEST_SHA256
        or lock.get("expected_test_image_count") != EXPECTED_TEST_COUNT
    ):
        raise ValueError("Experiment lock manifest bindings/count are not approved")
    threshold, threshold_provenance = verify_authorization(
        lock_path=lock_path,
        authorization_path=authorization_path,
        lock=lock,
    )
    if threshold != FROZEN_THRESHOLD or threshold_provenance != "primary_protocol":
        raise ValueError("Authorization differs from the frozen threshold protocol")

    locked_records = {record["experiment_id"]: record for record in lock["experiments"]}
    if len(locked_records) != len(FROZEN_EXPERIMENTS):
        raise ValueError("Experiment lock has missing or duplicate experiment IDs")
    for experiment_id, architecture, flip, frozen_hash in FROZEN_EXPERIMENTS:
        record = locked_records.get(experiment_id)
        if (
            record is None
            or record.get("architecture") != architecture
            or record.get("horizontal_flip_enabled") is not flip
            or record.get("best_checkpoint_sha256") != frozen_hash
        ):
            raise ValueError(
                f"Frozen experiment identity/hash mismatch: {experiment_id}"
            )
        checkpoint = Path(record["best_checkpoint_path"])
        if not checkpoint.is_file() or _sha256_file(checkpoint) != frozen_hash:
            raise ValueError(f"Checkpoint missing or hash mismatch: {experiment_id}")

    config = load_data_pipeline_config(config_path)
    if (
        config.preprocessing.image_size != (128, 128)
        or config.preprocessing.mean != (0.485, 0.456, 0.406)
        or config.preprocessing.std != (0.229, 0.224, 0.225)
    ):
        raise ValueError("Configured evaluation preprocessing differs from approval")
    dataset = create_verified_test_dataset(
        config,
        expected_test_count=EXPECTED_TEST_COUNT,
    )
    if tuple(dataset.provenance.image_ids) != tuple(lock["test_image_ids"]):
        raise ValueError("Verified test image IDs differ from experiment lock")

    output_directory.mkdir(parents=True, exist_ok=False)
    prediction_directory = output_directory / "predictions"
    prediction_directory.mkdir()
    prediction_paths: dict[str, Path] = {}
    metadata_paths: dict[str, Path] = {}
    metric_rows: dict[str, dict[str, Any]] = {}
    sample_order_sha256 = hashlib.sha256(
        json.dumps(
            dataset.provenance.image_ids,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    config_sha256 = _sha256_file(config_path)
    project_root = config_path.parent.parent
    source_files = (
        Path(__file__).resolve(),
        project_root / "src/cardiomegaly/evaluation/authorization.py",
        project_root / "src/cardiomegaly/evaluation/predictions.py",
        project_root / "src/cardiomegaly/evaluation/metrics.py",
        project_root / "src/cardiomegaly/evaluation/provenance.py",
        project_root / "src/cardiomegaly/data/configuration.py",
        project_root / "src/cardiomegaly/data/dataset.py",
        project_root / "src/cardiomegaly/data/preprocessing.py",
        project_root / "src/cardiomegaly/models/factory.py",
    )
    source_hashes = {
        str(path.resolve().relative_to(project_root.resolve())): _sha256_file(path)
        for path in source_files
    }
    preprocessing_metadata: dict[str, str | int | float | bool] = {
        "evaluation_config_sha256": config_sha256,
        "dataset_audit_manifest_sha256": (
            dataset.provenance.dataset_audit_manifest_sha256
        ),
        "image_manifest_sha256": dataset.provenance.image_manifest_sha256,
        "split_manifest_sha256": dataset.provenance.split_manifest_sha256,
        "sample_order_sha256": sample_order_sha256,
        "test_image_count": EXPECTED_TEST_COUNT,
        "input_size": "128x128",
        "input_channels": 3,
        "normalization": "ImageNet",
        "normalization_mean": "0.485,0.456,0.406",
        "normalization_std": "0.229,0.224,0.225",
        "training_augmentation_enabled": False,
        "inference_batch_size": 32,
        "inference_device": "cpu",
        "threshold_tuning": False,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "numpy_version": np.__version__,
        "pillow_version": PIL.__version__,
        "platform": platform.platform(),
    }

    evaluator = TestEvaluator()
    for experiment_id, architecture, flip, frozen_hash in FROZEN_EXPERIMENTS:
        prediction_path = prediction_directory / f"{experiment_id}.csv"
        model = create_model(architecture, pretrained=False, device="cpu")
        model.requires_grad_(False)
        result = evaluator.evaluate(
            model=model,
            dataset=dataset,
            experiment_lock_path=lock_path,
            authorization_path=authorization_path,
            experiment_id=experiment_id,
            output_path=prediction_path,
            batch_size=32,
            device="cpu",
            additional_metadata=preprocessing_metadata,
            frozen_checkpoint_sha256=frozen_hash,
        )
        if result.missing_state_dict_keys or result.unexpected_state_dict_keys:
            raise RuntimeError(f"Strict checkpoint load was not clean: {experiment_id}")
        prediction_paths[experiment_id] = result.prediction_path
        metadata_paths[experiment_id] = result.metadata_path
        metric_rows[experiment_id] = {
            "architecture": architecture,
            "horizontal_flip_enabled": flip,
            "checkpoint_sha256": frozen_hash,
            **_metrics_row(result),
        }

    sample_count, verified_order_hash = _verify_prediction_files(
        prediction_paths,
        tuple(dataset.provenance.image_ids),
    )
    if verified_order_hash != sample_order_sha256:
        raise ValueError("Prediction image-order hash changed during export")

    keyed_inputs: dict[ExperimentKey, tuple[Path, Path]] = {}
    for experiment_id, architecture, flip, _ in FROZEN_EXPERIMENTS:
        keyed_inputs[(architecture, flip)] = (
            prediction_paths[experiment_id],
            metadata_paths[experiment_id],
        )
    statistical_results = analyze_prediction_sets(
        keyed_inputs,
        experiment_lock_path=lock_path,
        authorization_path=authorization_path,
        resamples=2_000,
        seed=42,
        alpha=0.05,
    )
    statistical_paths = write_statistical_outputs(
        statistical_results,
        output_directory / "statistics",
        report_path=output_directory / "reports" / "statistical_analysis.md",
    )

    metrics_path = output_directory / "evaluation_metrics.json"
    _write_json_new(
        metrics_path,
        {
            "status": "COMPLETE",
            "threshold": FROZEN_THRESHOLD,
            "ece_bin_count": 10,
            "ece_bin_definition": (
                "equal-width bins [i/10,(i+1)/10); final bin includes 1"
            ),
            "log_loss_probability_clip": 1e-15,
            "experiments": metric_rows,
        },
    )
    run_metadata_path = output_directory / "inference_metadata.json"
    _write_json_new(
        run_metadata_path,
        {
            "status": "COMPLETE",
            "authorization_sha256": authorization_sha256,
            "experiment_lock_sha256": lock_sha256,
            "split_manifest_sha256": dataset.provenance.split_manifest_sha256,
            "image_manifest_sha256": dataset.provenance.image_manifest_sha256,
            "dataset_audit_manifest_sha256": (
                dataset.provenance.dataset_audit_manifest_sha256
            ),
            "selected_records_sha256": dataset.provenance.selected_records_sha256,
            "sample_order_sha256": sample_order_sha256,
            "test_image_count": sample_count,
            "classification_threshold": FROZEN_THRESHOLD,
            "threshold_provenance": "primary_protocol",
            "patient_level_independence": "UNKNOWN",
            "test_tuning_recalibration_retraining_or_selection": False,
            "environment": {
                "python": sys.version,
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "numpy": np.__version__,
                "pillow": PIL.__version__,
                "platform": platform.platform(),
                "device": "cpu",
            },
            "evaluation_configuration": {
                **preprocessing_metadata,
                "source_files_sha256": source_hashes,
            },
            "experiments": [
                {
                    "experiment_id": experiment_id,
                    "architecture": architecture,
                    "horizontal_flip_enabled": flip,
                    "checkpoint_sha256": frozen_hash,
                    "prediction_csv": str(prediction_paths[experiment_id].resolve()),
                    "prediction_csv_sha256": _sha256_file(
                        prediction_paths[experiment_id]
                    ),
                    "metadata_json": str(metadata_paths[experiment_id].resolve()),
                    "metadata_json_sha256": _sha256_file(
                        metadata_paths[experiment_id]
                    ),
                    "strict_loading": True,
                    "missing_state_dict_keys": [],
                    "unexpected_state_dict_keys": [],
                }
                for experiment_id, architecture, flip, frozen_hash in FROZEN_EXPERIMENTS
            ],
        },
    )
    report_path = output_directory / "stage13_report.md"
    statistical_report = statistical_paths["report"]
    _write_stage_report(
        report_path,
        metric_rows,
        statistical_report,
        sample_count=sample_count,
        sample_order_sha256=sample_order_sha256,
    )
    inventory_path = output_directory / "output_inventory.json"
    inventory = {
        str(path.relative_to(output_directory)): {
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
        for path in sorted(output_directory.rglob("*"))
        if path.is_file() and path != inventory_path
    }
    _write_json_new(inventory_path, {"files": inventory})
    return {
        "report": report_path,
        "metrics": metrics_path,
        "metadata": run_metadata_path,
        "inventory": inventory_path,
        **{f"statistics_{key}": value for key, value in statistical_paths.items()},
        **{
            f"prediction_{experiment_id}": path
            for experiment_id, path in prediction_paths.items()
        },
        **{
            f"metadata_{experiment_id}": path
            for experiment_id, path in metadata_paths.items()
        },
    }


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    outputs = run_evaluation(
        config_path=project_root / "configs" / "experiment.toml",
        lock_path=project_root / "results" / "experiment_lock.json",
        authorization_path=project_root / "results" / "final_test_authorization.json",
        output_directory=(
            project_root / "results" / "stage13_independent_test_evaluation"
        ),
    )
    for label, path in outputs.items():
        print(f"{label}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
