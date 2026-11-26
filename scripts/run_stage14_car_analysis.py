"""Run approval-bound CAR on the archived validation partition only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import statistics
import sys
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import PIL
import torch
import torchvision
from PIL import Image, ImageDraw, ImageFont

from cardiomegaly.data.configuration import load_data_pipeline_config
from cardiomegaly.evaluation.predictions import PredictionRecord
from cardiomegaly.explainability.pipeline import (
    ExplainabilityArtifacts,
    explain_validation_predictions,
)
from cardiomegaly.explainability.roi import (
    ROIConfiguration,
    assert_narrow_candidate_1,
    load_roi_approval_record,
    load_roi_configuration,
)
from cardiomegaly.models.factory import create_model
from cardiomegaly.statistics.analysis import (
    CARRecord,
    mann_whitney_car_comparisons,
    read_car_csv,
)
from cardiomegaly.statistics.visualization import write_validation_car_figures

ROOT = Path(__file__).resolve().parents[1]
VALIDATION_ARCHIVE = (
    ROOT
    / "cloud"
    / "kaggle"
    / "validation_outputs"
    / "backups"
    / "validation_analysis_bundle.zip"
)
EXPERIMENT_ARCHIVE_ROOT = ROOT / "cloud" / "kaggle" / "experiment_exports"
SPLIT_MANIFEST = ROOT / "data" / "manifests" / "split_manifest.csv"
IMAGE_MANIFEST = (
    ROOT / "results" / "data_audit" / "milestone2-final" / "image_manifest.csv"
)
FROZEN_ROI_PATH = (
    ROOT
    / "results"
    / "car"
    / "roi_review"
    / "final_human_review"
    / "frozen_narrow_candidate_1.json"
)
HISTORICAL_CANDIDATE_PATH = FROZEN_ROI_PATH.with_name("candidate_configuration.json")
EXPERIMENT_CONFIG = ROOT / "configs" / "experiment.toml"
OUTPUT_BASE = ROOT / "results" / "car" / "analysis"
REPORT_FIGURES = ROOT / "docs" / "comprehensive_report" / "figures" / "car"
REPORT_TABLES = ROOT / "docs" / "comprehensive_report" / "tables"
REPORT_EVIDENCE = ROOT / "docs" / "comprehensive_report" / "evidence"
GRADCAM_EXAMPLES_PATH = REPORT_EVIDENCE / "gradcam_validation_examples.csv"

EXPERIMENTS = (
    ("resnet18", "resnet18_no_flip_84379f5ec71e", False),
    ("resnet18", "resnet18_horizontal_flip_06a436565256", True),
    ("efficientnet_b0", "efficientnet_b0_no_flip_172a343a928e", False),
    ("efficientnet_b0", "efficientnet_b0_horizontal_flip_6a975bd7d674", True),
    ("mobilenet_v2", "mobilenet_v2_no_flip_42c7dd238088", False),
    ("mobilenet_v2", "mobilenet_v2_horizontal_flip_98e1f9823674", True),
)
ARCHITECTURES = ("resnet18", "efficientnet_b0", "mobilenet_v2")
EXPECTED_LEGACY_CONFIGURATION_SHA256 = (
    "536a5a4987b1d02a89a3161748233b21ab68d9f469d501ae96964d924381927d"
)
EXPECTED_RAW_CANDIDATE_SHA256 = (
    "4930fa7a7744d8538a420a847af1e30a0f2106daa1cbea6e71632f756998e413"
)
PROBABILITY_TOLERANCE = 1e-4


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--finalize-existing-run",
        type=Path,
        help=(
            "Finish report artifacts from an existing complete CAR run without "
            "recomputing CAR."
        ),
    )
    parser.add_argument(
        "--refresh-representative-visualization",
        type=Path,
        help=(
            "Rebuild only the representative CAR figure from existing CAR CSVs "
            "and validation Grad-CAM overlays; do not rerun CAR or inference."
        ),
    )
    arguments = parser.parse_args()
    if arguments.finalize_existing_run is not None:
        return _finalize_existing_run(arguments.finalize_existing_run)
    if arguments.refresh_representative_visualization is not None:
        return _refresh_existing_representative_visualization(
            arguments.refresh_representative_visualization
        )

    if not FROZEN_ROI_PATH.is_file():
        raise FileNotFoundError(
            "Frozen Narrow Candidate 1 is missing; run scripts/freeze_roi.py first."
        )
    roi = load_roi_configuration(FROZEN_ROI_PATH)
    if roi.status != "FROZEN" or not roi.approval_status:
        raise ValueError("CAR requires a frozen, approved ROI configuration")
    assert_narrow_candidate_1(roi)
    _verify_approval_binding(roi)
    _verify_historical_candidate()

    data_config = load_data_pipeline_config(EXPERIMENT_CONFIG)
    validation, audit_hashes, split_sha256, audit_sha256 = _load_validation_manifest(
        data_config.dataset_root
    )
    prediction_rows, prediction_hashes, prediction_metadata, validation_archive_sha = (
        _load_validation_predictions(validation)
    )
    checkpoint_sources = _verify_all_checkpoints(prediction_metadata)

    report_figure_paths = [
        REPORT_FIGURES / "condition_distributions.png",
        REPORT_FIGURES / "no_flip_planned_contrasts.png",
        REPORT_FIGURES / "augmentation_descriptive_differences.png",
        REPORT_FIGURES / "representative_examples.png",
    ]
    report_table_paths = [
        REPORT_TABLES / "stage14_car_condition_summary.csv",
        REPORT_TABLES / "stage14_car_no_flip_planned_contrasts.csv",
        REPORT_TABLES / "stage14_car_augmentation_descriptive_summary.csv",
    ]
    report_record_paths = [
        REPORT_EVIDENCE / "car_analysis_provenance.json",
        REPORT_EVIDENCE / "car_report_visuals.json",
        REPORT_EVIDENCE / "car_report_tables.json",
    ]
    existing_report_paths = [
        path
        for path in report_figure_paths + report_table_paths + report_record_paths
        if path.exists()
    ]
    if existing_report_paths:
        raise FileExistsError(
            "Refusing to overwrite existing CAR report artifacts: "
            + ", ".join(str(path) for path in existing_report_paths)
        )

    run_started = datetime.now(UTC)
    run_id = run_started.strftime("%Y%m%dT%H%M%SZ") + "_" + roi.geometry_sha256[:12]
    output = OUTPUT_BASE / run_id
    output.mkdir(parents=True, exist_ok=False)

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    selected_ids = _select_representative_ids(validation)
    source_hashes = audit_hashes
    original_partitions = {
        image_id: row["original_partition"] for image_id, row in validation.items()
    }
    directory_labels = {
        image_id: row["directory_label"] for image_id, row in validation.items()
    }

    artifacts_by_experiment: dict[str, ExplainabilityArtifacts] = {}
    rows_by_experiment: dict[str, list[dict[str, str]]] = {}
    car_records: list[CARRecord] = []
    prediction_records_by_experiment: dict[str, list[PredictionRecord]] = {}
    for architecture, experiment_id, horizontal_flip in EXPERIMENTS:
        condition = "horizontal_flip" if horizontal_flip else "no_flip"
        experiment_root = output / f"{architecture}_{condition}"
        experiment_root.mkdir(parents=True, exist_ok=False)
        model, checkpoint_hash, checkpoint_source = _load_frozen_model(
            architecture,
            experiment_id,
            checkpoint_sources[experiment_id],
        )
        records = _prediction_records(
            prediction_rows[experiment_id],
            expected_architecture=architecture,
            expected_experiment_id=experiment_id,
            expected_flip=horizontal_flip,
            validation=validation,
        )
        artifacts = explain_validation_predictions(
            records,
            partition="validation",
            model=model,
            image_root=data_config.dataset_root,
            preprocessing=data_config.preprocessing,
            roi_configuration=roi,
            experiment_identifier=experiment_id,
            checkpoint_sha256=checkpoint_hash,
            augmentation=condition,
            output_root=experiment_root,
            device="cpu",
            split_manifest_sha256=split_sha256,
            visualization_image_ids=frozenset(selected_ids.values()),
            source_image_sha256_by_id=source_hashes,
            original_partition_by_image_id=original_partitions,
            directory_label_by_image_id=directory_labels,
            probability_tolerance=PROBABILITY_TOLERANCE,
        )
        condition_rows = _read_csv(artifacts.car_results)
        _verify_condition_output(
            condition_rows,
            experiment_id=experiment_id,
            architecture=architecture,
            augmentation=condition,
            roi=roi,
            validation=validation,
            expected_checkpoint_sha256=checkpoint_hash,
            expected_split_sha256=split_sha256,
            audit_hashes=audit_hashes,
        )
        artifacts_by_experiment[experiment_id] = artifacts
        rows_by_experiment[experiment_id] = condition_rows
        prediction_records_by_experiment[experiment_id] = records
        car_records.extend(
            read_car_csv(
                artifacts.car_results,
                architecture=architecture,
                augmentation=condition,
            )
        )
        _write_json(
            experiment_root / "execution_provenance.json",
            {
                "schema_version": 1,
                "experiment_id": experiment_id,
                "architecture": architecture,
                "augmentation": condition,
                "partition": "validation",
                "row_count": len(condition_rows),
                "checkpoint": checkpoint_source,
                "prediction_member_sha256": prediction_hashes[experiment_id],
                "car_results_sha256": _sha256_file(artifacts.car_results),
                "gradcam_metadata_sha256": _sha256_file(artifacts.gradcam_metadata),
                "roi_geometry_sha256": roi.geometry_sha256,
                "roi_configuration_sha256": roi.configuration_sha256,
                "approval_record_sha256": roi.approval_record_sha256,
                "split_manifest_sha256": split_sha256,
                "image_integrity_manifest_sha256": audit_sha256,
                "existing_gradcam_example_records_sha256": _sha256_file(
                    GRADCAM_EXAMPLES_PATH
                ),
                "source_image_hashes_verified": len(audit_hashes),
                "representative_image_ids": selected_ids,
                "device": "cpu",
                "pretrained_weights_used": False,
                "classification_evaluation_rerun": False,
                "gradcam_forward_probability_tolerance": PROBABILITY_TOLERANCE,
            },
        )
        del model

    _verify_all_condition_records(
        car_records,
        rows_by_experiment,
        validation,
        roi,
        split_sha256,
    )
    no_flip_predictions = {
        architecture: prediction_records_by_experiment[
            next(
                experiment_id
                for model_architecture, experiment_id, flip in EXPERIMENTS
                if model_architecture == architecture and not flip
            )
        ]
        for architecture in ARCHITECTURES
    }
    no_flip_authorized_experiments = {
        architecture: (
            next(
                experiment_id
                for model_architecture, experiment_id, flip in EXPERIMENTS
                if model_architecture == architecture and not flip
            ),
            checkpoint_sources[
                next(
                    experiment_id
                    for model_architecture, experiment_id, flip in EXPERIMENTS
                    if model_architecture == architecture and not flip
                )
            ]["checkpoint_sha256"],
        )
        for architecture in ARCHITECTURES
    }
    comparisons = mann_whitney_car_comparisons(
        car_records,
        prediction_records=no_flip_predictions,
        authorized_experiments=no_flip_authorized_experiments,
        roi_configuration_sha256=roi.configuration_sha256,
        roi_status=roi.status,
    )

    condition_summaries = _condition_summaries(rows_by_experiment)
    augmentation_summaries = _augmentation_summaries(rows_by_experiment)
    statistics_directory = output / "statistics"
    statistics_directory.mkdir()
    _write_csv(
        statistics_directory / "car_condition_summary.csv",
        condition_summaries,
    )
    _write_csv(
        statistics_directory / "car_no_flip_planned_contrasts.csv",
        [asdict(row) for row in comparisons],
    )
    _write_csv(
        statistics_directory / "car_augmentation_descriptive_summary.csv",
        augmentation_summaries,
    )
    report_table_copies = _copy_report_tables(statistics_directory, run_id)

    visualizations = output / "visualizations"
    figure_paths = write_validation_car_figures(
        car_records=car_records,
        no_flip_comparisons=comparisons,
        output_directory=visualizations,
    )
    representative_path = visualizations / "representative_car_examples.png"
    _write_representative_contact_sheet(
        representative_path,
        artifacts_by_experiment,
        rows_by_experiment,
        selected_ids,
        roi,
    )
    figure_paths["representative_examples"] = representative_path
    report_figure_copies = _copy_report_figures(figure_paths, run_id)

    combined_rows = [
        row
        for _, experiment_id, _ in EXPERIMENTS
        for row in rows_by_experiment[experiment_id]
    ]
    _write_csv(output / "car_results_all_conditions.csv", combined_rows)
    run_finished = datetime.now(UTC)
    run_summary = {
        "schema_version": 1,
        "status": "COMPLETED",
        "run_id": run_id,
        "started_at_utc": run_started.isoformat(),
        "finished_at_utc": run_finished.isoformat(),
        "approval": {
            "status": "APPROVED",
            "evidence_type": roi.approval_record.evidence_type,
            "approval_provenance": roi.approval_record.approval_provenance,
            "approval_record_reference": roi.approval_record_reference,
            "approval_record_sha256": roi.approval_record_sha256,
            "review_date": roi.approval_record.review_date,
            "record_entry_date": roi.approval_record.record_entry_date,
            "limitations": list(roi.approval_record.evidence_limitations),
        },
        "roi": {
            "geometry_sha256": roi.geometry_sha256,
            "configuration_sha256": roi.configuration_sha256,
            "configuration_path": FROZEN_ROI_PATH.relative_to(ROOT).as_posix(),
            "approval_record_reference": roi.approval_record_reference,
            **roi.geometry_payload,
            "epsilon": roi.epsilon,
        },
        "data": {
            "partition": "validation",
            "validation_count": len(validation),
            "positive_count": sum(
                row["directory_label"] == "true" for row in validation.values()
            ),
            "negative_count": sum(
                row["directory_label"] == "false" for row in validation.values()
            ),
            "split_manifest_sha256": split_sha256,
            "image_integrity_manifest_sha256": audit_sha256,
            "validation_archive_sha256": validation_archive_sha,
            "prediction_member_sha256": prediction_hashes,
            "images_hashed_and_opened": len(validation),
            "held_out_test_images_accessed": 0,
        },
        "execution": {
            "conditions": list(rows_by_experiment),
            "rows_per_condition": {
                experiment_id: len(rows)
                for experiment_id, rows in rows_by_experiment.items()
            },
            "pretrained_weights_used": False,
            "training_performed": False,
            "classification_evaluation_rerun": False,
            "per_image_gradcam_forward_gradient_passes": len(combined_rows),
            "gradcam_probability_tolerance": PROBABILITY_TOLERANCE,
            "device": "cpu",
            "torch_num_threads": torch.get_num_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "pillow": PIL.__version__,
        },
        "outputs": {
            "per_condition_car_csvs": {
                experiment_id: str(artifacts.car_results.relative_to(ROOT).as_posix())
                for experiment_id, artifacts in artifacts_by_experiment.items()
            },
            "combined_car_csv": "car_results_all_conditions.csv",
            "condition_summary_csv": "statistics/car_condition_summary.csv",
            "prespecified_no_flip_tests_csv": (
                "statistics/car_no_flip_planned_contrasts.csv"
            ),
            "augmentation_descriptive_csv": (
                "statistics/car_augmentation_descriptive_summary.csv"
            ),
            "visualizations": {
                name: str(path.relative_to(ROOT).as_posix())
                for name, path in figure_paths.items()
            },
            "report_figures": {
                name: str(path.relative_to(ROOT).as_posix())
                for name, path in report_figure_copies.items()
            },
            "report_tables": {
                name: str(path.relative_to(ROOT).as_posix())
                for name, path in report_table_copies.items()
            },
        },
        "statistical_scope": {
            "no_flip_tp_fn_and_tn_fp_by_architecture": (
                "Protocol-specified six contrasts, applied to validation only; "
                "results are selection-affected."
            ),
            "all_six_condition_comparisons": (
                "Descriptive only; no six-condition inferential comparison was "
                "prespecified or performed."
            ),
            "flip_vs_no_flip": (
                "Descriptive aggregate summaries only; no inferential augmentation "
                "test performed."
            ),
            "method": (
                "Two-sided Mann-Whitney U with tie-corrected normal approximation "
                "and continuity correction; Bonferroni family of six, alpha 0.05/6."
            ),
        },
        "condition_summaries": condition_summaries,
        "no_flip_planned_contrasts": [asdict(row) for row in comparisons],
        "augmentation_descriptive_summaries": augmentation_summaries,
    }
    _write_json(output / "car_analysis_summary.json", run_summary)
    _write_json(
        REPORT_EVIDENCE / "car_analysis_provenance.json",
        {
            "schema_version": 1,
            "run_summary_path": output.relative_to(ROOT).as_posix()
            + "/car_analysis_summary.json",
            "run_id": run_id,
            "geometry_sha256": roi.geometry_sha256,
            "configuration_sha256": roi.configuration_sha256,
            "approval_record_sha256": roi.approval_record_sha256,
            "condition_summary_csv_sha256": _sha256_file(
                statistics_directory / "car_condition_summary.csv"
            ),
            "prespecified_contrasts_csv_sha256": _sha256_file(
                statistics_directory / "car_no_flip_planned_contrasts.csv"
            ),
            "combined_car_csv_sha256": _sha256_file(
                output / "car_results_all_conditions.csv"
            ),
        },
    )
    _write_output_integrity_manifest(output)
    print(f"CAR output directory: {output}")
    print(f"ROI geometry SHA-256: {roi.geometry_sha256}")
    print(f"Frozen configuration SHA-256: {roi.configuration_sha256}")
    print(f"Approval record SHA-256: {roi.approval_record_sha256}")
    for summary in condition_summaries:
        print(
            f"{summary['architecture']} / {summary['augmentation']}: "
            f"n={summary['n']}, mean={summary['mean']}, median={summary['median']}, "
            f"IQR=[{summary['q1']}, {summary['q3']}]"
        )
    print(
        "Report figures: "
        + ", ".join(
            str(path.relative_to(ROOT).as_posix()) for path in figure_paths.values()
        )
    )
    return 0


def _finalize_existing_run(run_directory: Path) -> int:
    output = run_directory.resolve()
    if not output.is_relative_to(OUTPUT_BASE.resolve()) or not output.is_dir():
        raise ValueError(
            "Finalization requires a run directory under results/car/analysis"
        )
    if any(
        (output / name).exists()
        for name in (
            "car_analysis_summary.json",
            "car_results_all_conditions.csv",
            "output_integrity_manifest.json",
            "visualizations/representative_car_examples.png",
        )
    ):
        raise FileExistsError(
            "Existing CAR run already has finalization outputs; refusing overwrite"
        )
    report_destinations = [
        REPORT_FIGURES / "condition_distributions.png",
        REPORT_FIGURES / "no_flip_planned_contrasts.png",
        REPORT_FIGURES / "augmentation_descriptive_differences.png",
        REPORT_FIGURES / "representative_examples.png",
        REPORT_EVIDENCE / "car_report_visuals.json",
        REPORT_EVIDENCE / "car_analysis_provenance.json",
    ]
    if any(path.exists() for path in report_destinations):
        raise FileExistsError("Refusing to overwrite report CAR finalization artifacts")

    roi = load_roi_configuration(FROZEN_ROI_PATH)
    if roi.status != "FROZEN" or not roi.approval_status:
        raise ValueError("CAR finalization requires the frozen approved ROI")
    assert_narrow_candidate_1(roi)
    _verify_approval_binding(roi)
    _verify_historical_candidate()
    data_config = load_data_pipeline_config(EXPERIMENT_CONFIG)
    validation, audit_hashes, split_sha256, audit_sha256 = _load_validation_manifest(
        data_config.dataset_root
    )
    prediction_rows, prediction_hashes, prediction_metadata, archive_sha256 = (
        _load_validation_predictions(validation)
    )
    checkpoint_sources = _verify_all_checkpoints(prediction_metadata)
    selected_ids = _select_representative_ids(validation)

    rows_by_experiment: dict[str, list[dict[str, str]]] = {}
    car_records: list[CARRecord] = []
    predictions_by_experiment: dict[str, list[PredictionRecord]] = {}
    for architecture, experiment_id, horizontal_flip in EXPERIMENTS:
        condition = "horizontal_flip" if horizontal_flip else "no_flip"
        condition_output = output / f"{architecture}_{condition}"
        car_path = condition_output / "car" / "values" / "car_results.csv"
        rows = _read_csv(car_path)
        checkpoint_hash = checkpoint_sources[experiment_id]["checkpoint_sha256"]
        _verify_condition_output(
            rows,
            experiment_id=experiment_id,
            architecture=architecture,
            augmentation=condition,
            roi=roi,
            validation=validation,
            expected_checkpoint_sha256=checkpoint_hash,
            expected_split_sha256=split_sha256,
            audit_hashes=audit_hashes,
        )
        rows_by_experiment[experiment_id] = rows
        car_records.extend(
            read_car_csv(
                car_path,
                architecture=architecture,
                augmentation=condition,
            )
        )
        if not horizontal_flip:
            predictions_by_experiment[experiment_id] = _prediction_records(
                prediction_rows[experiment_id],
                expected_architecture=architecture,
                expected_experiment_id=experiment_id,
                expected_flip=False,
                validation=validation,
            )
    _verify_all_condition_records(
        car_records,
        rows_by_experiment,
        validation,
        roi,
        split_sha256,
    )

    predictions_by_architecture = {
        architecture: predictions_by_experiment[
            next(
                experiment_id
                for model_architecture, experiment_id, flip in EXPERIMENTS
                if model_architecture == architecture and not flip
            )
        ]
        for architecture in ARCHITECTURES
    }
    authorized_experiments = {
        architecture: (
            experiment_id,
            checkpoint_sources[experiment_id]["checkpoint_sha256"],
        )
        for architecture in ARCHITECTURES
        for model_architecture, experiment_id, flip in EXPERIMENTS
        if model_architecture == architecture and not flip
    }
    comparisons = mann_whitney_car_comparisons(
        car_records,
        prediction_records=predictions_by_architecture,
        authorized_experiments=authorized_experiments,
        roi_configuration_sha256=roi.configuration_sha256,
        roi_status=roi.status,
    )
    condition_summaries = _condition_summaries(rows_by_experiment)
    augmentation_summaries = _augmentation_summaries(rows_by_experiment)
    statistics_directory = output / "statistics"
    expected_statistics = {
        "car_condition_summary.csv": condition_summaries,
        "car_no_flip_planned_contrasts.csv": [asdict(row) for row in comparisons],
        "car_augmentation_descriptive_summary.csv": augmentation_summaries,
    }
    for filename, expected_rows in expected_statistics.items():
        actual_rows = _read_csv(statistics_directory / filename)
        normalized_expected = [
            {key: "" if value is None else str(value) for key, value in row.items()}
            for row in expected_rows
        ]
        if actual_rows != normalized_expected:
            raise ValueError(
                f"Stored CAR statistics do not reproduce from per-image values: "
                f"{filename}"
            )

    report_table_manifest = json.loads(
        (REPORT_EVIDENCE / "car_report_tables.json").read_text(encoding="utf-8")
    )
    for name, source_name, report_name in (
        (
            "condition_summary",
            "car_condition_summary.csv",
            "stage14_car_condition_summary.csv",
        ),
        (
            "prespecified_no_flip_contrasts",
            "car_no_flip_planned_contrasts.csv",
            "stage14_car_no_flip_planned_contrasts.csv",
        ),
        (
            "augmentation_descriptive_summary",
            "car_augmentation_descriptive_summary.csv",
            "stage14_car_augmentation_descriptive_summary.csv",
        ),
    ):
        report_record = report_table_manifest["tables"][name]
        report_path = ROOT / report_record["path"]
        if (
            report_path != REPORT_TABLES / report_name
            or _sha256_file(report_path)
            != _sha256_file(statistics_directory / source_name)
            or report_record["sha256"] != _sha256_file(report_path)
        ):
            raise ValueError(f"CAR report table provenance mismatch: {name}")

    visualization_directory = output / "visualizations"
    figure_paths = {
        "condition_distributions": (
            visualization_directory / "car_condition_distributions.png"
        ),
        "no_flip_planned_contrasts": (
            visualization_directory / "car_no_flip_planned_contrasts.png"
        ),
        "augmentation_descriptive_differences": (
            visualization_directory / "car_augmentation_descriptive_differences.png"
        ),
    }
    if any(
        not path.is_file() or path.stat().st_size == 0 for path in figure_paths.values()
    ):
        raise ValueError("Completed CAR result plots are missing or empty")
    representative_path = visualization_directory / "representative_car_examples.png"
    _write_representative_contact_sheet_from_evidence(
        representative_path,
        rows_by_experiment,
        selected_ids,
        validation,
        roi,
    )
    figure_paths["representative_examples"] = representative_path
    report_figure_copies = _copy_report_figures(figure_paths, output.name)

    combined_rows = [
        row
        for _, experiment_id, _ in EXPERIMENTS
        for row in rows_by_experiment[experiment_id]
    ]
    _write_csv(output / "car_results_all_conditions.csv", combined_rows)
    run_started = datetime.strptime(
        output.name.split("_", maxsplit=1)[0],
        "%Y%m%dT%H%M%SZ",
    ).replace(tzinfo=UTC)
    run_summary = {
        "schema_version": 1,
        "status": "COMPLETED",
        "run_id": output.name,
        "started_at_utc": run_started.isoformat(),
        "finalized_at_utc": datetime.now(UTC).isoformat(),
        "approval": {
            "status": "APPROVED",
            "evidence_type": roi.approval_record.evidence_type,
            "approval_provenance": roi.approval_record.approval_provenance,
            "approval_record_reference": roi.approval_record_reference,
            "approval_record_sha256": roi.approval_record_sha256,
            "review_date": roi.approval_record.review_date,
            "record_entry_date": roi.approval_record.record_entry_date,
            "limitations": list(roi.approval_record.evidence_limitations),
        },
        "roi": {
            "geometry_sha256": roi.geometry_sha256,
            "configuration_sha256": roi.configuration_sha256,
            "configuration_path": FROZEN_ROI_PATH.relative_to(ROOT).as_posix(),
            "approval_record_reference": roi.approval_record_reference,
            **roi.geometry_payload,
            "epsilon": roi.epsilon,
        },
        "data": {
            "partition": "validation",
            "validation_count": len(validation),
            "positive_count": sum(
                row["directory_label"] == "true" for row in validation.values()
            ),
            "negative_count": sum(
                row["directory_label"] == "false" for row in validation.values()
            ),
            "split_manifest_sha256": split_sha256,
            "image_integrity_manifest_sha256": audit_sha256,
            "validation_archive_sha256": archive_sha256,
            "prediction_member_sha256": prediction_hashes,
            "images_hashed_and_opened": len(validation),
            "held_out_test_images_accessed": 0,
            "existing_gradcam_example_records_sha256": _sha256_file(
                GRADCAM_EXAMPLES_PATH
            ),
        },
        "execution": {
            "conditions": list(rows_by_experiment),
            "rows_per_condition": {
                experiment_id: len(rows)
                for experiment_id, rows in rows_by_experiment.items()
            },
            "training_performed": False,
            "pretrained_weights_used": False,
            "classification_evaluation_rerun": False,
            "car_recomputed_during_finalization": False,
            "existing_gradcam_assets_reused_for_contact_sheet": True,
            "device": "cpu",
            "torch_num_threads": 1,
            "deterministic_algorithms": True,
            "finalization_note": (
                "The six CAR computations and three aggregate plots completed in "
                "the original run. Its contact-sheet step failed because the "
                "validation example ID mapping was passed incorrectly. Finalization "
                "verified the existing CAR outputs and used the pre-existing "
                "validation Grad-CAM assets for the same two manifest-verified IDs; "
                "no CAR computation or classification evaluation was rerun."
            ),
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "pillow": PIL.__version__,
        },
        "outputs": {
            "per_condition_car_csvs": {
                experiment_id: (
                    output
                    / f"{architecture}_{'horizontal_flip' if flip else 'no_flip'}"
                    / "car"
                    / "values"
                    / "car_results.csv"
                )
                .relative_to(ROOT)
                .as_posix()
                for architecture, experiment_id, flip in EXPERIMENTS
            },
            "combined_car_csv": "car_results_all_conditions.csv",
            "condition_summary_csv": "statistics/car_condition_summary.csv",
            "prespecified_no_flip_tests_csv": (
                "statistics/car_no_flip_planned_contrasts.csv"
            ),
            "augmentation_descriptive_csv": (
                "statistics/car_augmentation_descriptive_summary.csv"
            ),
            "visualizations": {
                name: path.relative_to(ROOT).as_posix()
                for name, path in figure_paths.items()
            },
            "report_figures": {
                name: path.relative_to(ROOT).as_posix()
                for name, path in report_figure_copies.items()
            },
            "report_tables": {
                name: record["path"]
                for name, record in report_table_manifest["tables"].items()
            },
        },
        "statistical_scope": {
            "no_flip_tp_fn_and_tn_fp_by_architecture": (
                "Protocol-specified six contrasts, applied to validation only; "
                "results are selection-affected."
            ),
            "all_six_condition_comparisons": (
                "Descriptive only; no six-condition inferential comparison was "
                "prespecified or performed."
            ),
            "flip_vs_no_flip": (
                "Descriptive aggregate summaries only; no inferential augmentation "
                "test performed."
            ),
            "method": (
                "Two-sided Mann-Whitney U with tie-corrected normal approximation "
                "and continuity correction; Bonferroni family of six, alpha 0.05/6."
            ),
        },
        "condition_summaries": condition_summaries,
        "no_flip_planned_contrasts": [asdict(row) for row in comparisons],
        "augmentation_descriptive_summaries": augmentation_summaries,
    }
    _write_json(output / "car_analysis_summary.json", run_summary)
    _write_json(
        REPORT_EVIDENCE / "car_analysis_provenance.json",
        {
            "schema_version": 1,
            "run_summary_path": output.relative_to(ROOT).as_posix()
            + "/car_analysis_summary.json",
            "run_id": output.name,
            "geometry_sha256": roi.geometry_sha256,
            "configuration_sha256": roi.configuration_sha256,
            "approval_record_sha256": roi.approval_record_sha256,
            "condition_summary_csv_sha256": _sha256_file(
                statistics_directory / "car_condition_summary.csv"
            ),
            "prespecified_contrasts_csv_sha256": _sha256_file(
                statistics_directory / "car_no_flip_planned_contrasts.csv"
            ),
            "combined_car_csv_sha256": _sha256_file(
                output / "car_results_all_conditions.csv"
            ),
        },
    )
    _write_output_integrity_manifest(output)
    print(f"Finalized verified CAR run without recomputation: {output}")
    print(f"CAR rows: {len(car_records)} ({len(validation)} per condition)")
    return 0


def _refresh_existing_representative_visualization(run_directory: Path) -> int:
    output = run_directory.resolve()
    if not output.is_relative_to(OUTPUT_BASE.resolve()) or not output.is_dir():
        raise ValueError(
            "Visualization refresh requires a run directory under results/car/analysis"
        )
    _verify_existing_output_integrity_manifest(output)

    summary_path = output / "car_analysis_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (
        summary.get("status") != "COMPLETED"
        or summary.get("data", {}).get("partition") != "validation"
        or summary.get("execution", {}).get("training_performed") is not False
        or summary.get("execution", {}).get("classification_evaluation_rerun")
        is not False
    ):
        raise ValueError("Existing run does not satisfy the validation-only CAR scope")

    roi = load_roi_configuration(FROZEN_ROI_PATH)
    if (
        roi.status != "FROZEN"
        or not roi.approval_status
        or roi.geometry_sha256 != summary["roi"]["geometry_sha256"]
        or roi.configuration_sha256 != summary["roi"]["configuration_sha256"]
        or roi.approval_record_sha256
        != summary["approval"]["approval_record_sha256"]
    ):
        raise ValueError("Existing CAR run is not bound to the current frozen ROI")
    assert_narrow_candidate_1(roi)
    _verify_approval_binding(roi)

    evidence_rows = _read_csv(GRADCAM_EXAMPLES_PATH)
    selected_ids: dict[str, str] = {}
    for row in evidence_rows:
        if row["experiment_id"] != EXPERIMENTS[0][1]:
            continue
        label = row["image_id"].split("/")[-2]
        if label not in ("false", "true") or label in selected_ids:
            raise ValueError(
                "Existing Grad-CAM evidence has invalid representative IDs"
            )
        selected_ids[label] = row["image_id"]
    if set(selected_ids) != {"false", "true"}:
        raise ValueError(
            "Existing Grad-CAM evidence must contain both directory labels"
        )

    rows_by_experiment: dict[str, list[dict[str, str]]] = {}
    validation: dict[str, dict[str, str]] = {}
    for architecture, experiment_id, horizontal_flip in EXPERIMENTS:
        condition = "horizontal_flip" if horizontal_flip else "no_flip"
        rows = _read_csv(
            output
            / f"{architecture}_{condition}"
            / "car"
            / "values"
            / "car_results.csv"
        )
        if len(rows) != int(summary["execution"]["rows_per_condition"][experiment_id]):
            raise ValueError(f"Existing CAR output row count changed: {experiment_id}")
        rows_by_experiment[experiment_id] = rows
        rows_by_id = {row["image_id"]: row for row in rows}
        for label, image_id in selected_ids.items():
            row = rows_by_id.get(image_id)
            if (
                row is None
                or row["final_partition"] != "validation"
                or row["original_partition"] != "train"
                or row["directory_label"] != label
                or row["roi_geometry_sha256"] != roi.geometry_sha256
                or row["roi_configuration_sha256"] != roi.configuration_sha256
                or row["approval_record_sha256"] != roi.approval_record_sha256
            ):
                raise ValueError(
                    f"Existing CAR representative provenance mismatch: {image_id}"
                )
            split_record = {
                "relative_path": row["relative_path"],
                "final_partition": row["final_partition"],
                "original_partition": row["original_partition"],
                "directory_label": row["directory_label"],
            }
            if image_id in validation and validation[image_id] != split_record:
                raise ValueError(
                    f"Condition-specific image provenance differs: {image_id}"
                )
            validation[image_id] = split_record

    visualization = output / "visualizations" / "representative_car_examples.png"
    report_figure = REPORT_FIGURES / "representative_examples.png"
    report_visuals_path = REPORT_EVIDENCE / "car_report_visuals.json"
    report_visuals = json.loads(report_visuals_path.read_text(encoding="utf-8"))
    figure_record = report_visuals["figures"]["representative_examples"]
    expected_figure_path = report_figure.relative_to(ROOT).as_posix()
    previous_hash = figure_record.get("sha256")
    if (
        figure_record.get("path") != expected_figure_path
        or _sha256_file(report_figure) != previous_hash
        or _sha256_file(visualization) != previous_hash
    ):
        raise ValueError(
            "Existing representative CAR figure provenance is inconsistent"
        )
    _write_representative_contact_sheet_from_evidence(
        visualization,
        rows_by_experiment,
        selected_ids,
        validation,
        roi,
        replace_existing=True,
    )
    _replace_file(visualization, report_figure)
    figure_record["sha256"] = _sha256_file(report_figure)
    _replace_json(report_visuals_path, report_visuals)

    summary["representative_visualization_refresh"] = {
        "updated_at_utc": datetime.now(UTC).isoformat(),
        "layout": "two validation examples by six experiment conditions",
        "source": "existing CAR CSV rows and validation Grad-CAM overlays",
        "car_recomputed": False,
        "classification_inference_rerun": False,
        "held_out_test_images_accessed": False,
    }
    _replace_json(summary_path, summary)
    _refresh_output_integrity_manifest(output)
    print(f"Refreshed representative CAR figure without recomputation: {report_figure}")
    return 0


def _write_representative_contact_sheet_from_evidence(
    path: Path,
    rows_by_experiment: Mapping[str, Sequence[dict[str, str]]],
    selected_ids: Mapping[str, str],
    validation: Mapping[str, Mapping[str, str]],
    roi: ROIConfiguration,
    *,
    replace_existing: bool = False,
) -> None:
    if path.exists() and not replace_existing:
        raise FileExistsError(f"Refusing to overwrite CAR visualization: {path}")
    evidence_rows = _read_csv(GRADCAM_EXAMPLES_PATH)
    evidence_by_pair = {
        (row["experiment_id"], row["image_id"]): row for row in evidence_rows
    }
    panel = 150
    margin = 12
    label_width = 230
    header = 88
    row_height = panel + 40
    width = 2 * margin + label_width + len(EXPERIMENTS) * (panel + margin)
    height = header + len(selected_ids) * row_height + margin
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    title_font, label_font, condition_font = _font(20), _font(12), _font(12)
    draw.text(
        (margin, 10),
        "Validation-only examples across six CAR conditions",
        fill="black",
        font=title_font,
    )
    draw.text(
        (margin, 39),
        (
            "Original paths contain train; split-manifest partition is validation. "
            "ROI is not segmentation."
        ),
        fill="#374151",
        font=label_font,
    )
    for column, (architecture, _, horizontal_flip) in enumerate(EXPERIMENTS):
        condition = "Horizontal flip" if horizontal_flip else "No flip"
        header_text = f"{architecture.replace('_', ' ').title()}\n{condition}"
        x = margin + label_width + column * (panel + margin)
        draw.multiline_text(
            (x + 3, header - 36),
            header_text,
            fill="#111827",
            font=condition_font,
            spacing=2,
            align="center",
        )

    y = header
    for label, image_id in selected_ids.items():
        split = validation[image_id]
        draw.multiline_text(
            (margin, y + 22),
            (
                f"Directory label: {label}\n{image_id}\n"
                f"Original: {split['original_partition']}  "
                f"Final: {split['final_partition']}"
            ),
            fill="#111827",
            font=label_font,
            spacing=4,
        )
        for column, (_, experiment_id, _) in enumerate(EXPERIMENTS):
            rows_by_id = {
                row["image_id"]: row
                for row in rows_by_experiment[experiment_id]
            }
            row = rows_by_id[image_id]
            source = evidence_by_pair[(experiment_id, image_id)]
            if (
                source["relative_path"] != split["relative_path"]
                or split["final_partition"] != "validation"
                or split["original_partition"] != "train"
                or split["directory_label"] != label
                or row["final_partition"] != "validation"
            ):
                raise ValueError(
                    f"Representative Grad-CAM provenance mismatch: {image_id}"
                )
            asset = (ROOT / source["overlay_path"]).resolve()
            if not asset.is_relative_to(ROOT) or not asset.is_file():
                raise FileNotFoundError(
                    f"Missing validation Grad-CAM overlay: {source['overlay_path']}"
                )
            with Image.open(asset) as image:
                panel_image = image.convert("RGB").resize((panel, panel))
            x = margin + label_width + column * (panel + margin)
            y_image = y
            sheet.paste(panel_image, (x, y_image))
            draw.text(
                (x + 3, y_image + panel + 3),
                f"CAR={float(row['car']):.5f}",
                fill="#111827",
                font=label_font,
            )
            scale = panel - 1
            draw.ellipse(
                (
                    x
                    + roi.ellipse.center_x * scale
                    - roi.ellipse.radius_x * scale,
                    y_image
                    + roi.ellipse.center_y * scale
                    - roi.ellipse.radius_y * scale,
                    x
                    + roi.ellipse.center_x * scale
                    + roi.ellipse.radius_x * scale,
                    y_image
                    + roi.ellipse.center_y * scale
                    + roi.ellipse.radius_y * scale,
                ),
                outline="#00FF66",
                width=2,
            )
        y += row_height
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    if temporary_path.exists():
        raise FileExistsError(
            f"Temporary CAR visualization already exists: {temporary_path}"
        )
    try:
        with temporary_path.open("xb") as stream:
            sheet.save(stream, format="PNG", dpi=(300, 300))
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _verify_approval_binding(roi: ROIConfiguration) -> None:
    if roi.approval_record is None or roi.approval_record_reference is None:
        raise ValueError("Frozen ROI lacks its approval record")
    approval_path = (ROOT / roi.approval_record_reference).resolve()
    if not approval_path.is_relative_to(ROOT):
        raise ValueError("ROI approval record reference escapes the repository")
    approval = load_roi_approval_record(approval_path)
    if (
        approval.approval_record_sha256 != roi.approval_record_sha256
        or approval.approved_geometry_sha256 != roi.geometry_sha256
        or approval.approved_configuration_sha256 != roi.configuration_sha256
        or approval.evidence_type != "verbal_confirmation"
        or approval.approval_provenance != "researcher_attestation"
    ):
        raise ValueError("Frozen ROI approval record does not match the configuration")


def _verify_historical_candidate() -> None:
    raw_hash = _sha256_file(HISTORICAL_CANDIDATE_PATH)
    candidate = load_roi_configuration(HISTORICAL_CANDIDATE_PATH)
    assert_narrow_candidate_1(candidate)
    if raw_hash != EXPECTED_RAW_CANDIDATE_SHA256:
        raise ValueError("Historical raw candidate JSON SHA-256 mismatch")
    if candidate.configuration_sha256 != EXPECTED_LEGACY_CONFIGURATION_SHA256:
        raise ValueError("Historical provisional configuration hash mismatch")


def _load_validation_manifest(
    image_root: Path,
) -> tuple[dict[str, dict[str, str]], dict[str, str], str, str]:
    split_sha256 = _sha256_file(SPLIT_MANIFEST)
    audit_sha256 = _sha256_file(IMAGE_MANIFEST)
    split_rows = _read_csv(SPLIT_MANIFEST)
    audit_rows = _read_csv(IMAGE_MANIFEST)
    validation = {
        row["image_id"]: row
        for row in split_rows
        if row.get("final_partition") == "validation"
    }
    if len(validation) != 444:
        raise ValueError(
            f"Expected 444 split-manifest validation rows; got {len(validation)}"
        )
    if len(validation) != sum(
        row.get("final_partition") == "validation" for row in split_rows
    ):
        raise ValueError("Split manifest contains duplicate validation image IDs")
    validation_paths = {item["relative_path"] for item in validation.values()}
    audit_by_path = {
        row["relative_path"]: row
        for row in audit_rows
        if row["relative_path"] in validation_paths
    }
    if len(audit_by_path) != len(validation):
        raise ValueError(
            "Image integrity manifest does not cover every validation path"
        )

    image_hashes: dict[str, str] = {}
    for image_id, row in validation.items():
        relative = Path(row["relative_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe validation image path: {row['relative_path']}")
        source = (image_root / relative).resolve()
        if not source.is_relative_to(image_root.resolve()):
            raise ValueError(f"Validation image path escapes image root: {source}")
        if not source.is_file():
            raise FileNotFoundError(f"Missing validation image {source}")
        audit = audit_by_path[row["relative_path"]]
        if audit["validation_status"] != "valid":
            raise ValueError(
                f"Validation image is not marked valid: {row['relative_path']}"
            )
        if (
            audit["class_directory"] != row["directory_label"]
            or int(audit["width"]) != 128
            or int(audit["height"]) != 128
        ):
            raise ValueError(
                f"Validation image audit metadata mismatch: {row['relative_path']}"
            )
        actual_hash = _sha256_file(source)
        if actual_hash != audit["file_sha256"]:
            raise ValueError(f"Validation image hash mismatch: {row['relative_path']}")
        image_hashes[image_id] = actual_hash
    return validation, image_hashes, split_sha256, audit_sha256


def _load_validation_predictions(
    validation: Mapping[str, Mapping[str, str]],
) -> tuple[
    dict[str, list[dict[str, str]]],
    dict[str, str],
    dict[str, Any],
    str,
]:
    archive_sha256 = _sha256_file(VALIDATION_ARCHIVE)
    prediction_rows: dict[str, list[dict[str, str]]] = {}
    prediction_hashes: dict[str, str] = {}
    with zipfile.ZipFile(VALIDATION_ARCHIVE) as archive:
        metadata = json.loads(archive.read("validation_inference_metadata.json"))
        manifest = json.loads(archive.read("BACKUP_MANIFEST.json"))["files"]
        if (
            metadata.get("partition") != "validation"
            or metadata.get("data_scope") != "approved_development_validation_only"
            or metadata.get("sample_count") != len(validation)
            or metadata.get("positive_count")
            != sum(row["directory_label"] == "true" for row in validation.values())
            or metadata.get("negative_count")
            != sum(row["directory_label"] == "false" for row in validation.values())
            or metadata.get("training_performed") is not False
            or metadata.get("inference_performed") is not True
        ):
            raise ValueError("Validation archive metadata does not establish CAR scope")
        if metadata.get("split_manifest_sha256") != _sha256_file(SPLIT_MANIFEST):
            raise ValueError("Validation archive split-manifest hash mismatch")
        if metadata.get("image_integrity_manifest_sha256") != _sha256_file(
            IMAGE_MANIFEST
        ):
            raise ValueError("Validation archive image-manifest hash mismatch")
        for architecture, experiment_id, flip in EXPERIMENTS:
            member = f"{experiment_id}.validation_predictions.csv"
            data = archive.read(member)
            digest = hashlib.sha256(data).hexdigest()
            listed = manifest.get(member)
            if (
                not isinstance(listed, dict)
                or listed.get("sha256") != digest
                or listed.get("size_bytes") != len(data)
            ):
                raise ValueError(
                    f"Validation prediction member integrity mismatch: {member}"
                )
            rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
            if len(rows) != len(validation):
                raise ValueError(f"Unexpected validation row count in {member}")
            ids = [row["image_id"] for row in rows]
            if len(set(ids)) != len(ids) or set(ids) != set(validation):
                raise ValueError(
                    f"Validation image IDs do not match split manifest: {member}"
                )
            for row in rows:
                split = validation[row["image_id"]]
                if (
                    row["experiment_id"] != experiment_id
                    or row["architecture"] != architecture
                    or row["horizontal_flip_enabled"].lower() != str(flip).lower()
                    or row["relative_path"] != split["relative_path"]
                    or row["true_label"]
                    != str(1 if split["directory_label"] == "true" else 0)
                    or float(row["classification_threshold"]) != 0.5
                ):
                    raise ValueError(
                        f"Validation prediction provenance mismatch in {member}"
                    )
            prediction_rows[experiment_id] = rows
            prediction_hashes[experiment_id] = digest
    return prediction_rows, prediction_hashes, metadata, archive_sha256


def _verify_all_checkpoints(
    metadata: Mapping[str, Any],
) -> dict[str, dict[str, str]]:
    sources: dict[str, dict[str, str]] = {}
    for archive_path in sorted(EXPERIMENT_ARCHIVE_ROOT.glob("*.zip")):
        with zipfile.ZipFile(archive_path) as archive:
            members = archive.namelist()
            summary_name = next(
                (
                    name
                    for name in members
                    if Path(name).name == "experiment_summary.json"
                ),
                None,
            )
            provenance_name = next(
                (
                    name
                    for name in members
                    if Path(name).name == "artifact_provenance.json"
                ),
                None,
            )
            checkpoint_name = next(
                (name for name in members if Path(name).name == "best_overall.pth"),
                None,
            )
            if not summary_name or not provenance_name or not checkpoint_name:
                continue
            summary = json.loads(archive.read(summary_name))
            experiment_id = summary.get("experiment_id")
            expected_experiments = {item[1] for item in EXPERIMENTS}
            if experiment_id not in expected_experiments:
                continue
            checkpoint_bytes = archive.read(checkpoint_name)
            checkpoint_sha256 = hashlib.sha256(checkpoint_bytes).hexdigest()
            expected_hash = metadata["checkpoint_sha256"].get(experiment_id)
            provenance = json.loads(archive.read(provenance_name))
            provenance_entry = next(
                item
                for item in provenance["files"]
                if item["path"] == "best_overall.pth"
            )
            architecture = next(
                item[0] for item in EXPERIMENTS if item[1] == experiment_id
            )
            expected_flip = next(
                item[2] for item in EXPERIMENTS if item[1] == experiment_id
            )
            if (
                checkpoint_sha256 != expected_hash
                or checkpoint_sha256 != provenance_entry["sha256"]
                or summary.get("architecture") != architecture
                or summary.get("horizontal_flip_enabled") is not expected_flip
                or Path(summary.get("best_checkpoint", "")).name != "best_overall.pth"
                or summary.get("test_evaluated") is not False
            ):
                raise ValueError(f"Checkpoint provenance mismatch: {experiment_id}")
            model = create_model(architecture, pretrained=False, device="cpu")
            payload = torch.load(
                io.BytesIO(checkpoint_bytes),
                map_location="cpu",
                weights_only=False,
            )
            if (
                payload.get("architecture") != architecture
                or payload.get("experiment_id") != experiment_id
                or not isinstance(payload.get("model_state_dict"), dict)
            ):
                raise ValueError(f"Checkpoint metadata mismatch: {experiment_id}")
            model.load_state_dict(payload["model_state_dict"], strict=True)
            sources[experiment_id] = {
                "archive_path": archive_path.relative_to(ROOT).as_posix(),
                "checkpoint_member": checkpoint_name,
                "checkpoint_sha256": checkpoint_sha256,
            }
            del model, payload, checkpoint_bytes
    expected = {item[1] for item in EXPERIMENTS}
    if set(sources) != expected:
        raise ValueError(
            f"Strict checkpoint compatibility was verified for "
            f"{len(sources)}/{len(expected)} conditions"
        )
    return sources


def _load_frozen_model(
    architecture: str,
    experiment_id: str,
    source: Mapping[str, str],
) -> tuple[torch.nn.Module, str, dict[str, str]]:
    archive_path = ROOT / source["archive_path"]
    with zipfile.ZipFile(archive_path) as archive:
        checkpoint_bytes = archive.read(source["checkpoint_member"])
    checkpoint_sha256 = hashlib.sha256(checkpoint_bytes).hexdigest()
    if checkpoint_sha256 != source["checkpoint_sha256"]:
        raise ValueError(
            f"Checkpoint changed after compatibility verification: {experiment_id}"
        )
    payload = torch.load(
        io.BytesIO(checkpoint_bytes),
        map_location="cpu",
        weights_only=False,
    )
    model = create_model(architecture, pretrained=False, device="cpu")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    model.requires_grad_(False)
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError(f"Checkpoint model is not frozen: {experiment_id}")
    return model, checkpoint_sha256, dict(source)


def _prediction_records(
    rows: Sequence[dict[str, str]],
    *,
    expected_architecture: str,
    expected_experiment_id: str,
    expected_flip: bool,
    validation: Mapping[str, Mapping[str, str]],
) -> list[PredictionRecord]:
    records: list[PredictionRecord] = []
    for row in rows:
        split = validation[row["image_id"]]
        probability = float(row["positive_probability"])
        raw_logit = float(row["raw_logit"])
        true_label = int(row["true_label"])
        predicted_label = int(row["predicted_label"])
        threshold = float(row["classification_threshold"])
        if (
            not math.isfinite(probability)
            or not 0 <= probability <= 1
            or not math.isfinite(raw_logit)
            or true_label not in (0, 1)
            or predicted_label not in (0, 1)
            or predicted_label != int(probability >= threshold)
        ):
            raise ValueError(f"Invalid validation prediction row: {row['image_id']}")
        expected_group = _prediction_group(true_label, predicted_label)
        if (
            row["architecture"] != expected_architecture
            or row["experiment_id"] != expected_experiment_id
            or row["horizontal_flip_enabled"].lower() != str(expected_flip).lower()
            or row["relative_path"] != split["relative_path"]
        ):
            raise ValueError(f"Prediction identity mismatch: {row['image_id']}")
        records.append(
            PredictionRecord(
                image_id=row["image_id"],
                relative_path=row["relative_path"],
                true_label=true_label,
                predicted_probability=probability,
                predicted_label=predicted_label,
                classification_threshold=threshold,
                prediction_group=expected_group,
                raw_logit=raw_logit,
            )
        )
    return records


def _verify_condition_output(
    rows: Sequence[dict[str, str]],
    *,
    experiment_id: str,
    architecture: str,
    augmentation: str,
    roi: ROIConfiguration,
    validation: Mapping[str, Mapping[str, str]],
    expected_checkpoint_sha256: str,
    expected_split_sha256: str,
    audit_hashes: Mapping[str, str],
) -> None:
    if len(rows) != len(validation):
        raise ValueError(f"CAR output is incomplete for {experiment_id}")
    ids = [row.get("image_id", "") for row in rows]
    if len(set(ids)) != len(ids) or set(ids) != set(validation):
        raise ValueError(f"CAR output image ID mismatch for {experiment_id}")
    for row in rows:
        image_id = row["image_id"]
        split = validation[image_id]
        if (
            row.get("architecture") != architecture
            or row.get("augmentation") != augmentation
            or row.get("experiment_identifier") != experiment_id
            or row.get("partition") != "validation"
            or row.get("final_partition") != "validation"
            or row.get("relative_path") != split["relative_path"]
            or row.get("directory_label") != split["directory_label"]
            or row.get("true_label")
            != str(1 if split["directory_label"] == "true" else 0)
            or row.get("source_image_sha256") != audit_hashes[image_id]
            or row.get("split_manifest_sha256") != expected_split_sha256
            or row.get("roi_geometry_sha256") != roi.geometry_sha256
            or row.get("roi_configuration_sha256") != roi.configuration_sha256
            or row.get("approval_record_sha256") != roi.approval_record_sha256
            or row.get("checkpoint_sha256") != expected_checkpoint_sha256
            or row.get("roi_status") != "FROZEN"
        ):
            raise ValueError(f"CAR provenance mismatch for {experiment_id}/{image_id}")
        car = float(row["car"])
        if not math.isfinite(car) or not 0 <= car <= 1:
            raise ValueError(f"Invalid CAR value for {experiment_id}/{image_id}")


def _verify_all_condition_records(
    records: Sequence[CARRecord],
    rows_by_experiment: Mapping[str, Sequence[dict[str, str]]],
    validation: Mapping[str, Mapping[str, str]],
    roi: ROIConfiguration,
    split_sha256: str,
) -> None:
    if len(records) != len(EXPERIMENTS) * len(validation):
        raise ValueError("CAR record count does not equal six full validation sets")
    if any(
        record.partition != "validation"
        or record.roi_status != "FROZEN"
        or record.roi_geometry_sha256 != roi.geometry_sha256
        or record.roi_configuration_sha256 != roi.configuration_sha256
        or record.approval_record_sha256 != roi.approval_record_sha256
        or record.split_manifest_sha256 != split_sha256
        for record in records
    ):
        raise ValueError("Combined CAR records have inconsistent provenance")
    expected_ids = set(validation)
    for _, experiment_id, _ in EXPERIMENTS:
        rows = rows_by_experiment[experiment_id]
        if {row["image_id"] for row in rows} != expected_ids:
            raise ValueError(
                f"CAR condition does not cover validation IDs: {experiment_id}"
            )


def _condition_summaries(
    rows_by_experiment: Mapping[str, Sequence[dict[str, str]]],
) -> list[dict[str, object]]:
    summaries = []
    for architecture, experiment_id, flip in EXPERIMENTS:
        rows = rows_by_experiment[experiment_id]
        values = sorted(float(row["car"]) for row in rows)
        labels = [int(row["true_label"]) for row in rows]
        summaries.append(
            {
                "architecture": architecture,
                "experiment_id": experiment_id,
                "augmentation": "horizontal_flip" if flip else "no_flip",
                "partition": "validation",
                "n": len(values),
                "positive_directory_label_count": sum(labels),
                "negative_directory_label_count": len(labels) - sum(labels),
                "mean": statistics.mean(values),
                "median": statistics.median(values),
                "q1": _linear_quantile(values, 0.25),
                "q3": _linear_quantile(values, 0.75),
                "minimum": values[0],
                "maximum": values[-1],
                "population_standard_deviation": statistics.pstdev(values),
            }
        )
    return summaries


def _augmentation_summaries(
    rows_by_experiment: Mapping[str, Sequence[dict[str, str]]],
) -> list[dict[str, object]]:
    summaries = []
    for architecture in ARCHITECTURES:
        by_condition: dict[str, dict[str, dict[str, str]]] = {}
        for _arch, experiment_id, flip in EXPERIMENTS:
            if _arch != architecture:
                continue
            condition = "horizontal_flip" if flip else "no_flip"
            by_condition[condition] = {
                row["image_id"]: row for row in rows_by_experiment[experiment_id]
            }
        no_flip, horizontal_flip = (
            by_condition["no_flip"],
            by_condition["horizontal_flip"],
        )
        if set(no_flip) != set(horizontal_flip):
            raise ValueError(f"Augmentation CAR IDs do not align for {architecture}")
        no_flip_values = [float(row["car"]) for row in no_flip.values()]
        flip_values = [float(row["car"]) for row in horizontal_flip.values()]
        summaries.append(
            {
                "architecture": architecture,
                "partition": "validation",
                "n_per_condition": len(no_flip),
                "no_flip_mean": statistics.mean(no_flip_values),
                "horizontal_flip_mean": statistics.mean(flip_values),
                "mean_difference_flip_minus_no_flip": (
                    statistics.mean(flip_values) - statistics.mean(no_flip_values)
                ),
                "no_flip_median": statistics.median(no_flip_values),
                "horizontal_flip_median": statistics.median(flip_values),
                "median_difference_flip_minus_no_flip": (
                    statistics.median(flip_values) - statistics.median(no_flip_values)
                ),
                "interpretation": "descriptive only; no inferential augmentation test",
            }
        )
    return summaries


def _write_representative_contact_sheet(
    path: Path,
    artifacts_by_experiment: Mapping[str, ExplainabilityArtifacts],
    rows_by_experiment: Mapping[str, Sequence[dict[str, str]]],
    selected_ids: Mapping[str, str],
    roi: ROIConfiguration,
) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite CAR visualization: {path}")
    panel = 220
    margin = 16
    header = 74
    label_height = 35
    row_height = panel + label_height + 12
    width = 3 * panel + 4 * margin
    height = header + len(EXPERIMENTS) * len(selected_ids) * row_height + margin
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    title_font, label_font = _font(20), _font(13)
    draw.text(
        (margin, 10),
        "Validation-only CAR examples: source, Grad-CAM, and ROI overlay",
        fill="black",
        font=title_font,
    )
    draw.text(
        (margin, 39),
        "Rows retain IDs/labels; ellipse is a fixed analysis mask, not segmentation.",
        fill="#374151",
        font=label_font,
    )
    y = header
    for _architecture, experiment_id, _flip in EXPERIMENTS:
        artifacts = artifacts_by_experiment[experiment_id]
        metadata = json.loads(artifacts.gradcam_metadata.read_text(encoding="utf-8"))
        metadata_by_id = {row["image_id"]: row for row in metadata["records"]}
        car_by_id = {row["image_id"]: row for row in rows_by_experiment[experiment_id]}
        for label, image_id in selected_ids.items():
            gradcam = metadata_by_id[image_id]
            car_row = car_by_id[image_id]
            with Image.open(gradcam["original_path"]) as source:
                original = source.convert("RGB").resize((panel, panel))
            with Image.open(gradcam["heatmap_path"]) as source:
                heatmap = source.convert("RGB").resize((panel, panel))
            with Image.open(gradcam["overlay_path"]) as source:
                overlay = source.convert("RGB").resize((panel, panel))
            draw.rectangle(
                (
                    margin,
                    y - 4,
                    width - margin,
                    y + row_height - 4,
                ),
                outline="#D1D5DB",
                width=1,
            )
            draw.text(
                (margin + 3, y),
                (
                    f"{experiment_id} | {image_id} | label={label} | "
                    f"CAR={float(car_row['car']):.5f}"
                ),
                fill="#111827",
                font=label_font,
            )
            for column, (caption, image) in enumerate(
                (
                    ("Original", original),
                    ("Grad-CAM", heatmap),
                    ("Overlay + ROI", overlay),
                )
            ):
                x = margin + column * (panel + margin)
                y_image = y + 20
                sheet.paste(image, (x, y_image))
                draw.text(
                    (x + 4, y_image + panel + 2),
                    caption,
                    fill="#374151",
                    font=label_font,
                )
                if caption == "Overlay + ROI":
                    scale = panel - 1
                    bounds = (
                        x + roi.ellipse.center_x * scale - roi.ellipse.radius_x * scale,
                        y_image
                        + roi.ellipse.center_y * scale
                        - roi.ellipse.radius_y * scale,
                        x + roi.ellipse.center_x * scale + roi.ellipse.radius_x * scale,
                        y_image
                        + roi.ellipse.center_y * scale
                        + roi.ellipse.radius_y * scale,
                    )
                    draw.ellipse(bounds, outline="#00FF66", width=2)
            y += row_height
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        sheet.save(stream, format="PNG", dpi=(300, 300))


def _select_representative_ids(
    validation: Mapping[str, Mapping[str, str]],
) -> dict[str, str]:
    source_rows = _read_csv(GRADCAM_EXAMPLES_PATH)
    if len(source_rows) != 12:
        raise ValueError("Existing Grad-CAM provenance must contain 12 rows")
    experiment_ids = {row["experiment_id"] for row in source_rows}
    if len(experiment_ids) != 6:
        raise ValueError("Existing Grad-CAM examples must cover six conditions")
    selected_ids = {row["image_id"] for row in source_rows}
    if len(selected_ids) != 2:
        raise ValueError("Existing Grad-CAM figures must identify two shared images")
    selected: dict[str, str] = {}
    for image_id in sorted(selected_ids):
        if image_id not in validation:
            raise ValueError(
                "Existing Grad-CAM example is not in the final validation "
                f"partition: {image_id}"
            )
        split = validation[image_id]
        if split["final_partition"] != "validation":
            raise ValueError(f"Grad-CAM example is not validation data: {image_id}")
        source_row = next(row for row in source_rows if row["image_id"] == image_id)
        if (
            split["relative_path"] != source_row["relative_path"]
            or split["directory_label"] not in {"false", "true"}
            or split["original_partition"] != "train"
        ):
            raise ValueError(
                f"Existing Grad-CAM provenance disagrees with the split manifest: "
                f"{image_id}"
            )
        if split["directory_label"] in selected:
            raise ValueError("Grad-CAM examples do not cover both directory labels")
        selected[split["directory_label"]] = image_id
    if set(selected) != {"false", "true"}:
        raise ValueError("Grad-CAM examples must cover both directory labels")
    return selected


def _prediction_group(true_label: int, predicted_label: int) -> str:
    if true_label == 1 and predicted_label == 1:
        return "TP"
    if true_label == 0 and predicted_label == 0:
        return "TN"
    return "FP" if true_label == 0 else "FN"


def _linear_quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ValueError("Cannot calculate a quantile for an empty sequence")
    position = probability * (len(values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    fraction = position - lower
    return values[lower] * (1 - fraction) + values[upper] * fraction


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite CAR artifact: {path}")
    fields = list(rows[0])
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite CAR artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _write_output_integrity_manifest(output_root: Path) -> None:
    files = {}
    for path in sorted(output_root.rglob("*")):
        if path.is_file() and path.name != "output_integrity_manifest.json":
            files[path.relative_to(output_root).as_posix()] = {
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
    _write_json(
        output_root / "output_integrity_manifest.json",
        {
            "schema_version": 1,
            "file_count": len(files),
            "files": files,
        },
    )


def _verify_existing_output_integrity_manifest(output_root: Path) -> None:
    manifest_path = output_root / "output_integrity_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"CAR output integrity manifest is missing: {manifest_path}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("files")
    if not isinstance(expected, dict) or manifest.get("file_count") != len(expected):
        raise ValueError("CAR output integrity manifest has an invalid schema")
    actual_paths = {
        path.relative_to(output_root).as_posix()
        for path in output_root.rglob("*")
        if path.is_file() and path != manifest_path
    }
    if actual_paths != set(expected):
        raise ValueError("CAR output files do not match the integrity manifest")
    for relative, metadata in expected.items():
        path = (output_root / relative).resolve()
        if not path.is_relative_to(output_root.resolve()) or not path.is_file():
            raise ValueError(f"CAR output manifest path is invalid: {relative}")
        if (
            path.stat().st_size != metadata.get("size_bytes")
            or _sha256_file(path) != metadata.get("sha256")
        ):
            raise ValueError(f"CAR output integrity mismatch: {relative}")


def _refresh_output_integrity_manifest(output_root: Path) -> None:
    files = {}
    for path in sorted(output_root.rglob("*")):
        if path.is_file() and path.name != "output_integrity_manifest.json":
            files[path.relative_to(output_root).as_posix()] = {
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
    _replace_json(
        output_root / "output_integrity_manifest.json",
        {
            "schema_version": 1,
            "file_count": len(files),
            "files": files,
        },
    )


def _replace_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    if temporary_path.exists():
        raise FileExistsError(f"Temporary CAR record already exists: {temporary_path}")
    try:
        with temporary_path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _replace_file(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"CAR visualization source is missing: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_name(destination.name + ".tmp")
    if temporary_path.exists():
        raise FileExistsError(
            f"Temporary CAR visualization already exists: {temporary_path}"
        )
    try:
        import shutil

        shutil.copy2(source, temporary_path)
        temporary_path.replace(destination)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _copy_report_figures(paths: Mapping[str, Path], run_id: str) -> dict[str, Path]:
    import shutil

    REPORT_FIGURES.mkdir(parents=True, exist_ok=True)
    REPORT_EVIDENCE.mkdir(parents=True, exist_ok=True)
    for name, source in paths.items():
        destination = REPORT_FIGURES / f"{name}.png"
        if destination.exists():
            raise FileExistsError(
                f"Refusing to overwrite report CAR figure: {destination}"
            )
        shutil.copy2(source, destination)
    provenance = REPORT_EVIDENCE / "car_report_visuals.json"
    _write_json(
        provenance,
        {
            "schema_version": 1,
            "run_id": run_id,
            "figures": {
                name: {
                    "path": destination.relative_to(ROOT).as_posix(),
                    "sha256": _sha256_file(destination),
                }
                for name, destination in (
                    (name, REPORT_FIGURES / f"{name}.png") for name in paths
                )
            },
        },
    )
    return {name: REPORT_FIGURES / f"{name}.png" for name in paths}


def _copy_report_tables(
    source_directory: Path,
    run_id: str,
) -> dict[str, Path]:
    import shutil

    mappings = {
        "condition_summary": (
            "car_condition_summary.csv",
            "stage14_car_condition_summary.csv",
        ),
        "prespecified_no_flip_contrasts": (
            "car_no_flip_planned_contrasts.csv",
            "stage14_car_no_flip_planned_contrasts.csv",
        ),
        "augmentation_descriptive_summary": (
            "car_augmentation_descriptive_summary.csv",
            "stage14_car_augmentation_descriptive_summary.csv",
        ),
    }
    REPORT_TABLES.mkdir(parents=True, exist_ok=True)
    copies: dict[str, Path] = {}
    hashes = {}
    for name, (source_name, destination_name) in mappings.items():
        source = source_directory / source_name
        destination = REPORT_TABLES / destination_name
        if destination.exists():
            raise FileExistsError(
                f"Refusing to overwrite CAR report table: {destination}"
            )
        shutil.copy2(source, destination)
        copies[name] = destination
        hashes[name] = _sha256_file(destination)
    _write_json(
        REPORT_EVIDENCE / "car_report_tables.json",
        {
            "schema_version": 1,
            "run_id": run_id,
            "tables": {
                name: {
                    "path": path.relative_to(ROOT).as_posix(),
                    "sha256": hashes[name],
                }
                for name, path in copies.items()
            },
        },
    )
    return copies


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
