"""Paired bootstrap and paired binary-outcome tests for model comparisons."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, TypeAlias

import torch

from cardiomegaly.evaluation.metrics import (
    PRIMARY_THRESHOLD,
    confusion_counts,
    precision_recall_curve_data,
)
from cardiomegaly.evaluation.predictions import (
    PREDICTION_COLUMNS,
    PredictionRecord,
    build_prediction_records,
)
from cardiomegaly.evaluation.provenance import (
    load_verified_experiment_lock,
    verify_authorization,
)
from cardiomegaly.training.validation import binary_roc_auc

ExperimentKey: TypeAlias = tuple[str, bool]
_ARCHITECTURES = ("resnet18", "efficientnet_b0", "mobilenet_v2")
_CONDITIONS = (False, True)
_ARCHITECTURE_PAIRS = (
    ("resnet18", "efficientnet_b0"),
    ("resnet18", "mobilenet_v2"),
    ("efficientnet_b0", "mobilenet_v2"),
)
_FAMILY_ALPHA = 0.05
_PRIMARY_FAMILY_SIZE = 6
_CAR_FAMILY_SIZE = 6

BOOTSTRAP_METHOD = (
    "ordinary paired case bootstrap; percentile 95% confidence interval with "
    "linear interpolation; one-class draws are undefined for ROC-AUC/AP and "
    "are counted and excluded only from those metric intervals"
)


@dataclass(frozen=True)
class BootstrapInterval:
    experiment: str
    metric: str
    estimate: float
    lower: float | None
    upper: float | None
    resamples: int
    valid_resamples: int
    undefined_resamples: int
    method: str = BOOTSTRAP_METHOD


@dataclass(frozen=True)
class DeLongResult:
    condition: str
    model_a: str
    model_b: str
    auc_a: float
    auc_b: float
    auc_difference_a_minus_b: float
    test_statistic: float | None
    p_value: float | None
    corrected_p_value: float | None
    corrected_alpha: float
    significant: bool | None
    family_size: int
    inference_status: str
    test_name: str = "paired DeLong ROC-AUC"


@dataclass(frozen=True)
class McNemarResult:
    condition: str
    model_a: str
    model_b: str
    correct_a: int
    correct_b: int
    a_correct_b_incorrect: int
    a_incorrect_b_correct: int
    discordant_pairs: int
    p_value: float
    corrected_p_value: float
    corrected_alpha: float
    significant: bool
    family_size: int
    test_name: str = "two-sided exact McNemar test"


@dataclass(frozen=True)
class PairedBootstrapDifference:
    condition: str
    model_a: str
    model_b: str
    auc_difference_a_minus_b: float
    auc_lower: float | None
    auc_upper: float | None
    accuracy_difference_a_minus_b: float
    accuracy_lower: float
    accuracy_upper: float
    resamples: int
    valid_auc_resamples: int
    undefined_auc_resamples: int
    seed: int
    interval_method: str = (
        "paired case bootstrap percentile 95% interval with linear interpolation"
    )


@dataclass(frozen=True)
class AugmentationDifference:
    architecture: str
    metric: str
    no_flip_estimate: float
    horizontal_flip_estimate: float
    difference_flip_minus_no_flip: float
    interpretation: str = "descriptive only; no inferential test performed"


@dataclass(frozen=True)
class CARRecord:
    image_id: str
    architecture: str
    augmentation: str
    true_label: int
    predicted_label: int
    car: float
    roi_configuration_sha256: str
    roi_status: str
    experiment_identifier: str
    checkpoint_sha256: str
    roi_geometry_sha256: str = ""
    approval_record_sha256: str = ""
    approval_record_reference: str = ""
    partition: str = ""
    split_manifest_sha256: str = ""


@dataclass(frozen=True)
class VerifiedStatisticalAuthorization:
    experiment_lock_sha256: str
    final_test_authorization_sha256: str
    classification_threshold: float
    threshold_provenance: str
    experiment_records: tuple[dict[str, object], ...]


@dataclass(frozen=True)
class CARGroupComparison:
    architecture: str
    contrast: str
    group_a: str
    group_b: str
    n_a: int
    n_b: int
    median_a: float | None
    median_b: float | None
    q1_a: float | None
    q3_a: float | None
    q1_b: float | None
    q3_b: float | None
    iqr_a: float | None
    iqr_b: float | None
    mean_a: float | None
    mean_b: float | None
    u_statistic: float | None
    p_value: float | None
    corrected_p_value: float | None
    corrected_alpha: float
    significant: bool | None
    available: bool
    roi_configuration_sha256: str
    test_name: str = "two-sided Mann-Whitney U, tie-corrected normal approximation"


@dataclass(frozen=True)
class StatisticalAnalysisResults:
    bootstrap_intervals: tuple[BootstrapInterval, ...]
    delong_comparisons: tuple[DeLongResult, ...]
    mcnemar_comparisons: tuple[McNemarResult, ...]
    paired_auc_differences: tuple[PairedBootstrapDifference, ...]
    augmentation_differences: tuple[AugmentationDifference, ...]
    comparison_family_size: int
    alpha: float
    seed: int
    resamples: int
    input_metadata: tuple[dict[str, object], ...]
    verified_authorization: VerifiedStatisticalAuthorization
    prediction_records: Mapping[ExperimentKey, tuple[PredictionRecord, ...]]


def bootstrap_confidence_intervals(
    records: Sequence[PredictionRecord],
    *,
    resamples: int = 2_000,
    seed: int = 42,
    experiment: str | None = None,
) -> tuple[BootstrapInterval, ...]:
    """Estimate accuracy, F1, ROC-AUC, and AP with case-level bootstrap CIs."""
    labels, scores, predicted = _validated_prediction_arrays(records)
    if len(set(labels)) != 2:
        raise ValueError("Bootstrap source predictions must contain both classes")
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    rng = random.Random(seed)
    draws: dict[str, list[float]] = {
        "accuracy": [],
        "f1": [],
        "roc_auc": [],
        "average_precision": [],
    }
    undefined_auc = 0
    undefined_ap = 0
    n = len(labels)
    for _ in range(resamples):
        indices = [rng.randrange(n) for _ in range(n)]
        sample_labels = [labels[index] for index in indices]
        sample_scores = [scores[index] for index in indices]
        sample_predictions = [predicted[index] for index in indices]
        accuracy, f1 = _threshold_metrics(sample_labels, sample_predictions)
        draws["accuracy"].append(accuracy)
        draws["f1"].append(f1)
        if len(set(sample_labels)) != 2:
            undefined_auc += 1
            undefined_ap += 1
            continue
        auc, average_precision = _auc_and_average_precision(
            sample_labels,
            sample_scores,
        )
        draws["roc_auc"].append(auc)
        draws["average_precision"].append(average_precision)

    point_accuracy, point_f1 = _threshold_metrics(labels, predicted)
    point_auc, point_ap = _auc_and_average_precision(labels, scores)
    point_estimates = {
        "accuracy": point_accuracy,
        "f1": point_f1,
        "roc_auc": point_auc,
        "average_precision": point_ap,
    }
    undefined = {
        "accuracy": 0,
        "f1": 0,
        "roc_auc": undefined_auc,
        "average_precision": undefined_ap,
    }
    intervals: list[BootstrapInterval] = []
    experiment_label = experiment or _experiment_label(records[0])
    for metric, samples in draws.items():
        if not samples:
            lower = upper = None
        else:
            lower = _percentile(samples, 0.025)
            upper = _percentile(samples, 0.975)
        intervals.append(
            BootstrapInterval(
                experiment=experiment_label,
                metric=metric,
                estimate=point_estimates[metric],
                lower=lower,
                upper=upper,
                resamples=resamples,
                valid_resamples=len(samples),
                undefined_resamples=undefined[metric],
            )
        )
    return tuple(intervals)


def paired_delong_test(
    records_a: Sequence[PredictionRecord],
    records_b: Sequence[PredictionRecord],
    *,
    alpha: float,
    model_a: str | None = None,
    model_b: str | None = None,
    condition: str | None = None,
) -> DeLongResult:
    """Compare two ROC-AUCs using paired positive/negative DeLong placements."""
    paired = _paired_predictions(records_a, records_b)
    labels, scores_a, scores_b, _, _ = paired
    positive_count = sum(label == 1 for label in labels)
    negative_count = len(labels) - positive_count
    if positive_count < 2 or negative_count < 2:
        raise ValueError("DeLong inference requires at least two cases per class")
    auc_a = _roc_auc(labels, scores_a)
    auc_b = _roc_auc(labels, scores_b)
    difference = auc_a - auc_b
    variance = _delong_difference_variance(labels, scores_a, scores_b)
    if variance <= 0:
        if difference == 0.0:
            statistic = 0.0
            p_value: float | None = 1.0
            status = "DEGENERATE_EQUAL_AUC"
        else:
            statistic = None
            p_value = None
            status = "DEGENERATE_UNAVAILABLE"
    else:
        statistic = difference / math.sqrt(variance)
        p_value = math.erfc(abs(statistic) / math.sqrt(2.0))
        status = "VALID"
    return DeLongResult(
        condition=condition or _condition(records_a[0]),
        model_a=model_a or _architecture(records_a[0]),
        model_b=model_b or _architecture(records_b[0]),
        auc_a=auc_a,
        auc_b=auc_b,
        auc_difference_a_minus_b=difference,
        test_statistic=statistic,
        p_value=p_value,
        corrected_p_value=(
            min(1.0, p_value * _PRIMARY_FAMILY_SIZE) if p_value is not None else None
        ),
        corrected_alpha=alpha,
        significant=p_value < alpha if p_value is not None else None,
        family_size=_PRIMARY_FAMILY_SIZE,
        inference_status=status,
    )


def exact_mcnemar_test(
    records_a: Sequence[PredictionRecord],
    records_b: Sequence[PredictionRecord],
    *,
    alpha: float,
    model_a: str | None = None,
    model_b: str | None = None,
    condition: str | None = None,
) -> McNemarResult:
    """Perform the two-sided exact binomial McNemar test on paired correctness."""
    labels, _, _, predictions_a, predictions_b = _paired_predictions(
        records_a,
        records_b,
    )
    a_correct_b_incorrect = sum(
        truth == pred_a and truth != pred_b
        for truth, pred_a, pred_b in zip(
            labels,
            predictions_a,
            predictions_b,
            strict=True,
        )
    )
    a_incorrect_b_correct = sum(
        truth != pred_a and truth == pred_b
        for truth, pred_a, pred_b in zip(
            labels,
            predictions_a,
            predictions_b,
            strict=True,
        )
    )
    discordant = a_correct_b_incorrect + a_incorrect_b_correct
    p_value = _exact_binomial_two_sided(
        a_correct_b_incorrect,
        a_incorrect_b_correct,
    )
    return McNemarResult(
        condition=condition or _condition(records_a[0]),
        model_a=model_a or _architecture(records_a[0]),
        model_b=model_b or _architecture(records_b[0]),
        correct_a=sum(
            truth == prediction
            for truth, prediction in zip(labels, predictions_a, strict=True)
        ),
        correct_b=sum(
            truth == prediction
            for truth, prediction in zip(labels, predictions_b, strict=True)
        ),
        a_correct_b_incorrect=a_correct_b_incorrect,
        a_incorrect_b_correct=a_incorrect_b_correct,
        discordant_pairs=discordant,
        p_value=p_value,
        corrected_p_value=min(1.0, p_value * _PRIMARY_FAMILY_SIZE),
        corrected_alpha=alpha,
        significant=p_value < alpha,
        family_size=_PRIMARY_FAMILY_SIZE,
    )


def paired_percentile_auc_difference(
    records_a: Sequence[PredictionRecord],
    records_b: Sequence[PredictionRecord],
    *,
    resamples: int = 2_000,
    seed: int = 42,
    model_a: str | None = None,
    model_b: str | None = None,
    condition: str | None = None,
) -> PairedBootstrapDifference:
    """Bootstrap model A minus B differences using shared case resample indices."""
    labels, scores_a, scores_b, predictions_a, predictions_b = _paired_predictions(
        records_a,
        records_b,
    )
    if len(set(labels)) != 2:
        raise ValueError("Paired AUC bootstrap requires both source classes")
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    point_auc_difference = _roc_auc(labels, scores_a) - _roc_auc(labels, scores_b)
    point_accuracy_a = _threshold_metrics(labels, predictions_a)[0]
    point_accuracy_b = _threshold_metrics(labels, predictions_b)[0]
    point_accuracy_difference = point_accuracy_a - point_accuracy_b
    rng = random.Random(seed)
    auc_differences: list[float] = []
    accuracy_differences: list[float] = []
    undefined_auc = 0
    n = len(labels)
    for _ in range(resamples):
        indices = [rng.randrange(n) for _ in range(n)]
        sample_labels = [labels[index] for index in indices]
        sample_predictions_a = [predictions_a[index] for index in indices]
        sample_predictions_b = [predictions_b[index] for index in indices]
        accuracy_a = _threshold_metrics(sample_labels, sample_predictions_a)[0]
        accuracy_b = _threshold_metrics(sample_labels, sample_predictions_b)[0]
        accuracy_differences.append(accuracy_a - accuracy_b)
        if len(set(sample_labels)) != 2:
            undefined_auc += 1
            continue
        sample_scores_a = [scores_a[index] for index in indices]
        sample_scores_b = [scores_b[index] for index in indices]
        auc_differences.append(
            _roc_auc(sample_labels, sample_scores_a)
            - _roc_auc(sample_labels, sample_scores_b)
        )
    return PairedBootstrapDifference(
        condition=condition or _condition(records_a[0]),
        model_a=model_a or _architecture(records_a[0]),
        model_b=model_b or _architecture(records_b[0]),
        auc_difference_a_minus_b=point_auc_difference,
        auc_lower=(_percentile(auc_differences, 0.025) if auc_differences else None),
        auc_upper=(_percentile(auc_differences, 0.975) if auc_differences else None),
        accuracy_difference_a_minus_b=point_accuracy_difference,
        accuracy_lower=_percentile(accuracy_differences, 0.025),
        accuracy_upper=_percentile(accuracy_differences, 0.975),
        resamples=resamples,
        valid_auc_resamples=len(auc_differences),
        undefined_auc_resamples=undefined_auc,
        seed=seed,
    )


def analyze_prediction_sets(
    prediction_inputs: Mapping[ExperimentKey, tuple[Path, Path]],
    *,
    experiment_lock_path: Path,
    authorization_path: Path,
    resamples: int = 2_000,
    seed: int = 42,
    alpha: float = _FAMILY_ALPHA,
) -> StatisticalAnalysisResults:
    """Analyze the authorized test prediction exports for all six conditions."""
    expected = {
        (architecture, flip) for architecture in _ARCHITECTURES for flip in _CONDITIONS
    }
    if set(prediction_inputs) != expected:
        raise ValueError("Statistical analysis requires all six experiment inputs")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    verified_authorization = verify_statistical_authorization(
        experiment_lock_path=experiment_lock_path,
        authorization_path=authorization_path,
    )
    locked_experiments = {
        (str(record["architecture"]), bool(record["horizontal_flip_enabled"])): record
        for record in verified_authorization.experiment_records
    }
    corrected_alpha = alpha / _PRIMARY_FAMILY_SIZE
    loaded: dict[ExperimentKey, list[PredictionRecord]] = {}
    metadata_rows: list[dict[str, object]] = []
    for key in sorted(expected):
        architecture, flip = key
        prediction_path, metadata_path = prediction_inputs[key]
        metadata = _read_authorized_metadata(
            metadata_path,
            architecture,
            flip,
            verified_authorization=verified_authorization,
            locked_experiment=locked_experiments[key],
        )
        records = _read_predictions(prediction_path, metadata)
        loaded[key] = records
        metadata_rows.append(
            {
                "architecture": architecture,
                "augmentation": _condition_from_bool(flip),
                "experiment_id": metadata["experiment_id"],
                "checkpoint_sha256": metadata["checkpoint_sha256"],
                "prediction_csv": str(prediction_path),
                "metadata_json": str(metadata_path),
            }
        )

    interval_results = tuple(
        interval
        for key in sorted(expected)
        for interval in bootstrap_confidence_intervals(
            loaded[key],
            resamples=resamples,
            seed=seed,
            experiment=f"{key[0]}_{_condition_from_bool(key[1])}",
        )
    )
    delong_results: list[DeLongResult] = []
    mcnemar_results: list[McNemarResult] = []
    auc_differences: list[PairedBootstrapDifference] = []
    for flip in _CONDITIONS:
        for architecture_a, architecture_b in _ARCHITECTURE_PAIRS:
            records_a = loaded[(architecture_a, flip)]
            records_b = loaded[(architecture_b, flip)]
            delong_results.append(
                paired_delong_test(
                    records_a,
                    records_b,
                    alpha=corrected_alpha,
                    model_a=architecture_a,
                    model_b=architecture_b,
                    condition=_condition_from_bool(flip),
                )
            )
            mcnemar_results.append(
                exact_mcnemar_test(
                    records_a,
                    records_b,
                    alpha=corrected_alpha,
                    model_a=architecture_a,
                    model_b=architecture_b,
                    condition=_condition_from_bool(flip),
                )
            )
            auc_differences.append(
                paired_percentile_auc_difference(
                    records_a,
                    records_b,
                    resamples=resamples,
                    seed=seed,
                    model_a=architecture_a,
                    model_b=architecture_b,
                    condition=_condition_from_bool(flip),
                )
            )
    augmentation_results = tuple(
        row
        for architecture in _ARCHITECTURES
        for row in _augmentation_descriptive(
            architecture,
            loaded[(architecture, False)],
            loaded[(architecture, True)],
        )
    )
    return StatisticalAnalysisResults(
        bootstrap_intervals=interval_results,
        delong_comparisons=tuple(delong_results),
        mcnemar_comparisons=tuple(mcnemar_results),
        paired_auc_differences=tuple(auc_differences),
        augmentation_differences=augmentation_results,
        comparison_family_size=_PRIMARY_FAMILY_SIZE,
        alpha=alpha,
        seed=seed,
        resamples=resamples,
        input_metadata=tuple(metadata_rows),
        verified_authorization=verified_authorization,
        prediction_records={key: tuple(records) for key, records in loaded.items()},
    )


def verify_statistical_authorization(
    *,
    experiment_lock_path: Path,
    authorization_path: Path,
) -> VerifiedStatisticalAuthorization:
    """Verify final-test provenance with the existing Milestone 7A mechanism."""
    lock_path = Path(experiment_lock_path).resolve()
    authorization_file = Path(authorization_path).resolve()
    lock = load_verified_experiment_lock(lock_path)
    threshold, threshold_provenance = verify_authorization(
        lock_path=lock_path,
        authorization_path=authorization_file,
        lock=lock,
    )
    records = lock.get("experiments")
    if not isinstance(records, list) or not all(
        isinstance(record, dict) for record in records
    ):
        raise ValueError("Verified experiment lock has invalid experiment records")
    return VerifiedStatisticalAuthorization(
        experiment_lock_sha256=_sha256_file(lock_path),
        final_test_authorization_sha256=_sha256_file(authorization_file),
        classification_threshold=threshold,
        threshold_provenance=threshold_provenance,
        experiment_records=tuple(records),
    )


def mann_whitney_car_comparisons(
    records: Sequence[CARRecord],
    *,
    prediction_records: Mapping[str, Sequence[PredictionRecord]],
    authorized_experiments: Mapping[str, tuple[str, str]],
    roi_configuration_sha256: str,
    roi_status: str,
    alpha: float = _FAMILY_ALPHA,
) -> tuple[CARGroupComparison, ...]:
    """Compare planned CAR groups only for an explicitly frozen ROI hash."""
    if roi_status != "FROZEN":
        raise ValueError("Research CAR comparisons require a frozen ROI")
    if not roi_configuration_sha256:
        raise ValueError("ROI configuration hash must be explicit")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    if not records:
        raise ValueError("CAR records must not be empty")
    if set(prediction_records) != set(_ARCHITECTURES):
        raise ValueError("CAR analysis requires no-flip predictions for all models")
    if set(authorized_experiments) != set(_ARCHITECTURES):
        raise ValueError("CAR analysis requires authorized experiment identities")
    for record in records:
        if record.architecture not in _ARCHITECTURES:
            raise ValueError("CAR record has unsupported architecture")
        if record.roi_status != "FROZEN":
            raise ValueError("CAR record ROI status must be frozen")
        if record.roi_configuration_sha256 != roi_configuration_sha256:
            raise ValueError("CAR record ROI configuration hash mismatch")
        if record.augmentation not in {"no_flip", "horizontal_flip"}:
            raise ValueError("Unsupported CAR augmentation condition")
        if record.true_label not in (0, 1) or record.predicted_label not in (0, 1):
            raise ValueError("CAR record labels must be binary")
        if record.partition and record.partition != "validation":
            raise ValueError("CAR statistical analysis is validation-only")
        if not math.isfinite(record.car) or not 0 <= record.car <= 1:
            raise ValueError("CAR values must be finite and within [0, 1]")
    for field_name in (
        "roi_geometry_sha256",
        "approval_record_sha256",
        "approval_record_reference",
        "partition",
        "split_manifest_sha256",
    ):
        values = {getattr(record, field_name) for record in records}
        if len(values) > 1:
            raise ValueError(f"CAR records have inconsistent {field_name}")
    no_flip = [record for record in records if record.augmentation == "no_flip"]
    for architecture in _ARCHITECTURES:
        experiment_id, checkpoint_sha256 = authorized_experiments[architecture]
        architecture_records = [
            record
            for record in no_flip
            if record.architecture == architecture
        ]
        validate_car_prediction_alignment(
            architecture_records,
            prediction_records[architecture],
            experiment_id=experiment_id,
            checkpoint_sha256=checkpoint_sha256,
            roi_configuration_sha256=roi_configuration_sha256,
        )
    corrected_alpha = alpha / _CAR_FAMILY_SIZE
    result: list[CARGroupComparison] = []
    for architecture in _ARCHITECTURES:
        model_records = [
            record for record in no_flip if record.architecture == architecture
        ]
        groups = {
            "TP": [record.car for record in model_records if _group(record) == "TP"],
            "FN": [record.car for record in model_records if _group(record) == "FN"],
            "TN": [record.car for record in model_records if _group(record) == "TN"],
            "FP": [record.car for record in model_records if _group(record) == "FP"],
        }
        for group_a, group_b in (("TP", "FN"), ("TN", "FP")):
            values_a = groups[group_a]
            values_b = groups[group_b]
            available = bool(values_a and values_b)
            u_statistic: float | None = None
            p_value: float | None = None
            corrected_p: float | None = None
            significant: bool | None = None
            if available:
                u_statistic, p_value = _mann_whitney_u(values_a, values_b)
                corrected_p = min(1.0, p_value * _CAR_FAMILY_SIZE)
                significant = p_value < corrected_alpha
            summary_a = _distribution_summary(values_a)
            summary_b = _distribution_summary(values_b)
            result.append(
                CARGroupComparison(
                    architecture=architecture,
                    contrast=f"{group_a}_vs_{group_b}",
                    group_a=group_a,
                    group_b=group_b,
                    n_a=len(values_a),
                    n_b=len(values_b),
                    median_a=summary_a[0],
                    median_b=summary_b[0],
                    q1_a=summary_a[1],
                    q3_a=summary_a[2],
                    q1_b=summary_b[1],
                    q3_b=summary_b[2],
                    iqr_a=_iqr(summary_a),
                    iqr_b=_iqr(summary_b),
                    mean_a=summary_a[3],
                    mean_b=summary_b[3],
                    u_statistic=u_statistic,
                    p_value=p_value,
                    corrected_p_value=corrected_p,
                    corrected_alpha=corrected_alpha,
                    significant=significant,
                    available=available,
                    roi_configuration_sha256=roi_configuration_sha256,
                )
            )
    return tuple(result)


def validate_car_prediction_alignment(
    car_records: Sequence[CARRecord],
    prediction_records: Sequence[PredictionRecord],
    *,
    experiment_id: str,
    checkpoint_sha256: str,
    roi_configuration_sha256: str,
) -> None:
    """Require exact CAR/prediction identity, labels, run, checkpoint and ROI."""
    if not experiment_id or not checkpoint_sha256 or not roi_configuration_sha256:
        raise ValueError("CAR alignment requires experiment, checkpoint and ROI hashes")
    if not car_records or not prediction_records:
        raise ValueError("CAR and prediction records must not be empty")
    car_ids = [record.image_id for record in car_records]
    prediction_ids = [record.image_id for record in prediction_records]
    if any(not identifier for identifier in car_ids + prediction_ids):
        raise ValueError("CAR and prediction image IDs must not be empty")
    if len(set(car_ids)) != len(car_ids) or len(set(prediction_ids)) != len(
        prediction_ids
    ):
        raise ValueError("CAR and prediction image IDs must be unique")
    if set(car_ids) != set(prediction_ids):
        raise ValueError("CAR and prediction image ID sets must match exactly")
    _validated_prediction_arrays(prediction_records)
    if any(
        record.classification_threshold != PRIMARY_THRESHOLD
        for record in prediction_records
    ):
        raise ValueError("CAR alignment requires the fixed primary threshold 0.50")
    predictions_by_id = {record.image_id: record for record in prediction_records}
    for car_record in car_records:
        if car_record.augmentation != "no_flip":
            raise ValueError("Primary CAR comparison requires no-flip records")
        if car_record.experiment_identifier != experiment_id:
            raise ValueError("CAR experiment ID does not match authorized run")
        if car_record.checkpoint_sha256 != checkpoint_sha256:
            raise ValueError("CAR checkpoint hash does not match authorized run")
        if (
            car_record.roi_status != "FROZEN"
            or car_record.roi_configuration_sha256 != roi_configuration_sha256
        ):
            raise ValueError("CAR ROI status or configuration hash mismatch")
        if car_record.partition and car_record.partition != "validation":
            raise ValueError("CAR prediction alignment is validation-only")
        prediction = predictions_by_id[car_record.image_id]
        if (
            car_record.true_label != prediction.true_label
            or car_record.predicted_label != prediction.predicted_label
        ):
            raise ValueError("CAR labels do not match prediction records")


def read_car_csv(
    path: Path,
    *,
    architecture: str,
    augmentation: str,
) -> tuple[CARRecord, ...]:
    """Read CAR values and bind them to the caller-supplied run condition."""
    required = {
        "architecture",
        "image_id",
        "true_label",
        "predicted_label",
        "car",
        "roi_configuration_sha256",
        "roi_status",
        "prediction_group",
        "experiment_identifier",
        "checkpoint_sha256",
    }
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError("CAR CSV lacks required columns")
            rows = list(reader)
            if any(row["architecture"].strip() != architecture for row in rows):
                raise ValueError(
                    "CAR CSV architecture does not match the run condition"
                )
            records = tuple(
                CARRecord(
                    image_id=(row.get("image_id") or "").strip(),
                    architecture=architecture,
                    augmentation=augmentation,
                    true_label=int(row["true_label"]),
                    predicted_label=int(row["predicted_label"]),
                    car=float(row["car"]),
                    roi_configuration_sha256=(
                        row.get("roi_configuration_sha256") or ""
                    ).strip(),
                    roi_status=(row.get("roi_status") or "").strip(),
                    experiment_identifier=(
                        row.get("experiment_identifier") or ""
                    ).strip(),
                    checkpoint_sha256=(row.get("checkpoint_sha256") or "").strip(),
                    roi_geometry_sha256=(
                        row.get("roi_geometry_sha256") or ""
                    ).strip(),
                    approval_record_sha256=(
                        row.get("approval_record_sha256") or ""
                    ).strip(),
                    approval_record_reference=(
                        row.get("approval_record_reference") or ""
                    ).strip(),
                    partition=(row.get("partition") or "").strip(),
                    split_manifest_sha256=(
                        row.get("split_manifest_sha256") or ""
                    ).strip(),
                )
                for row in rows
            )
            for row, record in zip(rows, records, strict=True):
                if row["prediction_group"].strip() != _group(record):
                    raise ValueError("CAR prediction group conflicts with labels")
            return records
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Cannot read CAR CSV {path}: {error}") from error


def write_statistical_outputs(
    results: StatisticalAnalysisResults | None,
    output_directory: Path,
    *,
    report_path: Path | None = None,
    car_comparisons: Sequence[CARGroupComparison] = (),
    source: Literal["research", "synthetic_test_only"] = "research",
) -> dict[str, Path]:
    """Write statistical tables/reports or explicit NOT_RUN templates."""
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    report = (
        Path(report_path)
        if report_path is not None
        else (output.parent / "reports" / "statistical_analysis.md")
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    outputs = {
        "bootstrap": output / "bootstrap_intervals.csv",
        "delong": output / "delong_comparisons.csv",
        "mcnemar": output / "mcnemar_comparisons.csv",
        "paired_auc": output / "paired_auc_differences.csv",
        "car": output / "car_group_comparisons.csv",
        "summary": output / "statistical_summary.json",
        "report": report,
    }
    _write_dataclass_csv(
        outputs["bootstrap"],
        [asdict(row) for row in results.bootstrap_intervals]
        if results is not None
        else (),
        tuple(asdict(BootstrapInterval("", "", 0, 0, 0, 0, 0, 0))),
    )
    _write_dataclass_csv(
        outputs["delong"],
        [asdict(row) for row in results.delong_comparisons]
        if results is not None
        else (),
        tuple(asdict(_empty_delong())),
    )
    _write_dataclass_csv(
        outputs["mcnemar"],
        [asdict(row) for row in results.mcnemar_comparisons]
        if results is not None
        else (),
        tuple(asdict(_empty_mcnemar())),
    )
    _write_dataclass_csv(
        outputs["paired_auc"],
        [asdict(row) for row in results.paired_auc_differences]
        if results is not None
        else (),
        tuple(asdict(_empty_paired_bootstrap())),
    )
    _write_dataclass_csv(
        outputs["car"],
        [asdict(row) for row in car_comparisons],
        tuple(asdict(_empty_car_comparison())),
    )
    if results is None:
        summary: dict[str, object] = {
            "status": "NOT_RUN",
            "research_values_generated": False,
            "reason": (
                "Awaiting authorized final test prediction exports and a frozen "
                "ROI configuration for CAR analysis."
            ),
            "research_predictions_available": False,
            "research_car_values_available": False,
            "bootstrap_resamples": 2_000,
            "seed": 42,
            "planned_architecture_pair_tests": 3,
            "augmentation_conditions_tested": 2,
            "pairwise_tests_per_condition": 3,
            "pairwise_multiplicity_family_size": 6,
            "pairwise_corrected_alpha": _FAMILY_ALPHA / 6,
            "pairwise_family_description": (
                "conservative extension of original three-comparison "
                "methodology: 3 architecture pairs x 2 augmentation conditions"
            ),
            "car_planned_contrasts": 6,
            "car_corrected_alpha": _FAMILY_ALPHA / 6,
            "car_roi_status_required": "FROZEN",
            "planned_car_augmentation_condition": "no_flip",
            "car_primary_condition": "no_flip",
            "comparisons": None,
        }
    else:
        summary = {
            "status": (
                "SYNTHETIC_TEST_ONLY" if source == "synthetic_test_only" else "ANALYZED"
            ),
            "research_values_generated": source == "research",
            "research_predictions_available": source == "research",
            "research_car_values_available": bool(car_comparisons)
            and source == "research",
            "bootstrap_resamples": results.resamples,
            "seed": results.seed,
            "alpha": results.alpha,
            "pairwise_multiplicity_family_size": results.comparison_family_size,
            "pairwise_corrected_alpha": results.alpha / results.comparison_family_size,
            "pairwise_family_description": (
                "conservative extension of original three-comparison "
                "methodology: 3 architecture pairs x 2 augmentation conditions"
            ),
            "augmentation_analysis": (
                "descriptive differences only; no inferential tests"
            ),
            "planned_car_contrasts": _CAR_FAMILY_SIZE,
            "car_corrected_alpha": _FAMILY_ALPHA / _CAR_FAMILY_SIZE,
            "car_roi_status_required": "FROZEN",
            "planned_car_augmentation_condition": "no_flip",
            "car_primary_condition": "no_flip",
            "input_metadata": list(results.input_metadata),
            "authorization_provenance": {
                "experiment_lock_sha256": (
                    results.verified_authorization.experiment_lock_sha256
                ),
                "final_test_authorization_sha256": (
                    results.verified_authorization.final_test_authorization_sha256
                ),
            },
            "bootstrap_intervals": [
                asdict(item) for item in results.bootstrap_intervals
            ],
            "delong_comparisons": [asdict(item) for item in results.delong_comparisons],
            "mcnemar_comparisons": [
                asdict(item) for item in results.mcnemar_comparisons
            ],
            "paired_auc_differences": [
                asdict(item) for item in results.paired_auc_differences
            ],
            "augmentation_differences": [
                asdict(item) for item in results.augmentation_differences
            ],
            "car_group_comparisons": [asdict(item) for item in car_comparisons],
        }
    _write_json_no_overwrite(outputs["summary"], summary)
    _write_markdown_report(outputs["report"], results, car_comparisons, summary)
    return outputs


def _read_authorized_metadata(
    path: Path,
    architecture: str,
    flip: bool,
    *,
    verified_authorization: VerifiedStatisticalAuthorization,
    locked_experiment: Mapping[str, object],
) -> dict[str, object]:
    try:
        metadata = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read prediction metadata {path}: {error}") from error
    if not isinstance(metadata, dict):
        raise ValueError("Prediction metadata must be a JSON object")
    if metadata.get("partition") != "test":
        raise ValueError("Statistical analysis requires test prediction metadata")
    if metadata.get("test_evaluation_authorized") is not True:
        raise ValueError("Test prediction metadata lacks explicit authorization")
    if metadata.get("architecture") != architecture:
        raise ValueError("Prediction metadata architecture does not match input key")
    if metadata.get("horizontal_flip_enabled") is not flip:
        raise ValueError("Prediction metadata augmentation does not match input key")
    if not metadata.get("experiment_id"):
        raise ValueError("Prediction metadata lacks experiment_id")
    if metadata.get("experiment_id") != locked_experiment.get("experiment_id"):
        raise ValueError("Prediction metadata experiment ID does not match lock")
    if metadata.get("checkpoint_sha256") != locked_experiment.get(
        "best_checkpoint_sha256"
    ):
        raise ValueError("Prediction metadata checkpoint hash does not match lock")
    if metadata.get("classification_threshold") != (
        verified_authorization.classification_threshold
    ):
        raise ValueError("Prediction metadata threshold does not match authorization")
    if metadata.get("classification_threshold") != PRIMARY_THRESHOLD:
        raise ValueError("Predictions do not use the fixed primary threshold 0.50")
    if metadata.get("threshold_provenance") != (
        verified_authorization.threshold_provenance
    ):
        raise ValueError("Prediction metadata threshold provenance mismatch")
    return metadata


def _read_predictions(
    path: Path, metadata: Mapping[str, object]
) -> list[PredictionRecord]:
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if tuple(reader.fieldnames or ()) != PREDICTION_COLUMNS:
                raise ValueError(
                    "Prediction CSV columns do not match the project schema"
                )
            rows = list(reader)
    except OSError as error:
        raise ValueError(f"Cannot read prediction CSV {path}: {error}") from error
    if not rows:
        raise ValueError("Prediction CSV must contain at least one record")
    try:
        if any(
            float(row["classification_threshold"])
            != _metadata_number(metadata, "classification_threshold")
            for row in rows
        ):
            raise ValueError("Prediction row threshold does not match metadata")
        records = build_prediction_records(
            image_ids=tuple(row["image_id"] for row in rows),
            relative_paths=tuple(row["relative_path"] for row in rows),
            true_labels=torch.tensor([int(row["true_label"]) for row in rows]),
            probabilities=torch.tensor(
                [float(row["predicted_probability"]) for row in rows],
                dtype=torch.float64,
            ),
            threshold=_metadata_number(metadata, "classification_threshold"),
            threshold_provenance=str(metadata["threshold_provenance"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid prediction rows in {path}: {error}") from error
    for row, record in zip(rows, records, strict=True):
        if int(row["predicted_label"]) != record.predicted_label:
            raise ValueError("Prediction CSV labels conflict with its threshold")
        if row["prediction_group"] != record.prediction_group:
            raise ValueError("Prediction CSV groups conflict with its labels")
    return records


def _validated_prediction_arrays(
    records: Sequence[PredictionRecord],
) -> tuple[list[int], list[float], list[int]]:
    if not records:
        raise ValueError("Prediction records must not be empty")
    identifiers = [record.image_id for record in records]
    if any(not identifier for identifier in identifiers) or len(
        set(identifiers)
    ) != len(identifiers):
        raise ValueError("Prediction image IDs must be non-empty and unique")
    labels = [record.true_label for record in records]
    scores = [record.predicted_probability for record in records]
    predictions = [record.predicted_label for record in records]
    if any(label not in (0, 1) for label in labels):
        raise ValueError("Labels must be binary")
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores):
        raise ValueError("Probabilities must be finite and within [0, 1]")
    if any(prediction not in (0, 1) for prediction in predictions):
        raise ValueError("Predicted labels must be binary")
    if len({record.classification_threshold for record in records}) != 1:
        raise ValueError("Prediction records must use one threshold")
    if any(
        record.predicted_label
        != int(record.predicted_probability >= record.classification_threshold)
        for record in records
    ):
        raise ValueError("Predicted labels do not match the declared threshold")
    return labels, scores, predictions


def _metadata_number(metadata: Mapping[str, object], key: str) -> float:
    value = metadata.get(key)
    if not isinstance(value, (int, float)):
        raise ValueError(f"Prediction metadata {key} must be numeric")
    return float(value)


def _paired_predictions(
    records_a: Sequence[PredictionRecord],
    records_b: Sequence[PredictionRecord],
) -> tuple[list[int], list[float], list[float], list[int], list[int]]:
    labels_a, scores_a, predictions_a = _validated_prediction_arrays(records_a)
    labels_b, scores_b, predictions_b = _validated_prediction_arrays(records_b)
    by_id_a = {record.image_id: record for record in records_a}
    by_id_b = {record.image_id: record for record in records_b}
    if by_id_a.keys() != by_id_b.keys():
        raise ValueError("Paired models must have the same image identifiers")
    identifiers = [record.image_id for record in records_a]
    records_b_ordered = [by_id_b[identifier] for identifier in identifiers]
    labels = [record.true_label for record in records_a]
    if any(
        record.true_label != label
        for record, label in zip(records_b_ordered, labels, strict=True)
    ):
        raise ValueError("Paired models have mismatched labels")
    if any(
        record.classification_threshold != records_a[0].classification_threshold
        for record in records_b_ordered
    ):
        raise ValueError("Paired models must use the same classification threshold")
    scores_b_aligned = [record.predicted_probability for record in records_b_ordered]
    predictions_b_aligned = [record.predicted_label for record in records_b_ordered]
    return labels, scores_a, scores_b_aligned, predictions_a, predictions_b_aligned


def _threshold_metrics(
    labels: Sequence[int],
    predictions: Sequence[int],
) -> tuple[float, float]:
    if not labels:
        raise ValueError("Metric sample must not be empty")
    counts = confusion_counts(
        torch.tensor(labels, dtype=torch.int64),
        torch.tensor(predictions, dtype=torch.int64),
    )
    f1_denominator = (
        2 * counts.true_positives + counts.false_positives + counts.false_negatives
    )
    f1 = 2 * counts.true_positives / f1_denominator if f1_denominator else 0.0
    accuracy = (counts.true_negatives + counts.true_positives) / len(labels)
    return accuracy, f1


def _auc_and_average_precision(
    labels: Sequence[int],
    scores: Sequence[float],
) -> tuple[float, float]:
    auc = _roc_auc(labels, scores)
    if not labels or len(set(labels)) != 2:
        raise ValueError("ROC-AUC and Average Precision require both classes")
    average_precision = precision_recall_curve_data(
        torch.tensor(labels, dtype=torch.int64),
        torch.tensor(scores, dtype=torch.float64),
    ).average_precision
    return auc, average_precision


def _roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    area, status = binary_roc_auc(
        torch.tensor(scores, dtype=torch.float64),
        torch.tensor(labels, dtype=torch.int64),
    )
    if area is None or status != "defined":
        raise ValueError("ROC-AUC requires labels containing both classes")
    return area


def _delong_difference_variance(
    labels: Sequence[int],
    scores_a: Sequence[float],
    scores_b: Sequence[float],
) -> float:
    positive_indices = [i for i, label in enumerate(labels) if label == 1]
    negative_indices = [i for i, label in enumerate(labels) if label == 0]
    if not positive_indices or not negative_indices:
        raise ValueError("DeLong test requires both classes")
    positive_differences: list[float] = []
    for index in positive_indices:
        placements_a = [
            _kernel(scores_a[index], scores_a[negative])
            for negative in negative_indices
        ]
        placements_b = [
            _kernel(scores_b[index], scores_b[negative])
            for negative in negative_indices
        ]
        positive_differences.append(
            statistics.fmean(placements_a) - statistics.fmean(placements_b)
        )
    negative_differences: list[float] = []
    for index in negative_indices:
        placements_a = [
            _kernel(scores_a[positive], scores_a[index])
            for positive in positive_indices
        ]
        placements_b = [
            _kernel(scores_b[positive], scores_b[index])
            for positive in positive_indices
        ]
        negative_differences.append(
            statistics.fmean(placements_a) - statistics.fmean(placements_b)
        )
    return _sample_variance(positive_differences) / len(
        positive_indices
    ) + _sample_variance(negative_differences) / len(negative_indices)


def _kernel(positive_score: float, negative_score: float) -> float:
    if positive_score > negative_score:
        return 1.0
    if positive_score == negative_score:
        return 0.5
    return 0.0


def _sample_variance(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = statistics.fmean(values)
    return sum((value - mean) ** 2 for value in values) / (len(values) - 1)


def _exact_binomial_two_sided(a_only: int, b_only: int) -> float:
    discordant = a_only + b_only
    if discordant == 0:
        return 1.0
    tail = min(a_only, b_only)
    probability: float = sum(math.comb(discordant, k) for k in range(tail + 1)) / (
        2**discordant
    )
    return float(min(1.0, 2.0 * probability))


def _percentile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ValueError("Cannot calculate a percentile from no values")
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _experiment_label(record: PredictionRecord) -> str:
    return f"{_architecture(record)}_{_condition(record)}"


def _architecture(record: PredictionRecord) -> str:
    return "unspecified"


def _condition(record: PredictionRecord) -> str:
    return "unspecified"


def _condition_from_bool(flip: bool) -> str:
    return "horizontal_flip" if flip else "no_flip"


def _augmentation_descriptive(
    architecture: str,
    no_flip: Sequence[PredictionRecord],
    flip: Sequence[PredictionRecord],
) -> tuple[AugmentationDifference, ...]:
    labels, no_scores, flip_scores, no_predictions, flip_predictions = (
        _paired_predictions(
            no_flip,
            flip,
        )
    )
    no_auc, no_ap = _auc_and_average_precision(labels, no_scores)
    flip_auc, flip_ap = _auc_and_average_precision(labels, flip_scores)
    no_accuracy, no_f1 = _threshold_metrics(labels, no_predictions)
    flip_accuracy, flip_f1 = _threshold_metrics(labels, flip_predictions)
    values = (
        ("accuracy", no_accuracy, flip_accuracy),
        ("f1", no_f1, flip_f1),
        ("roc_auc", no_auc, flip_auc),
        ("average_precision", no_ap, flip_ap),
    )
    return tuple(
        AugmentationDifference(
            architecture=architecture,
            metric=metric,
            no_flip_estimate=without,
            horizontal_flip_estimate=with_flip,
            difference_flip_minus_no_flip=with_flip - without,
        )
        for metric, without, with_flip in values
    )


def _group(record: CARRecord) -> str:
    if record.true_label == 1:
        return "TP" if record.predicted_label == 1 else "FN"
    return "FP" if record.predicted_label == 1 else "TN"


def _distribution_summary(
    values: Sequence[float],
) -> tuple[float | None, float | None, float | None, float | None]:
    if not values:
        return None, None, None, None
    return (
        statistics.median(values),
        _percentile(values, 0.25),
        _percentile(values, 0.75),
        statistics.fmean(values),
    )


def _iqr(
    summary: tuple[float | None, float | None, float | None, float | None],
) -> float | None:
    q1, q3 = summary[1], summary[2]
    if q1 is None or q3 is None:
        return None
    return q3 - q1


def _mann_whitney_u(
    values_a: Sequence[float],
    values_b: Sequence[float],
) -> tuple[float, float]:
    n_a = len(values_a)
    n_b = len(values_b)
    combined = sorted(
        [(value, 0) for value in values_a] + [(value, 1) for value in values_b],
        key=lambda item: item[0],
    )
    rank_sum_a = 0.0
    tie_sum = 0.0
    index = 0
    while index < len(combined):
        end = index + 1
        while end < len(combined) and combined[end][0] == combined[index][0]:
            end += 1
        tie_size = end - index
        average_rank = (index + 1 + end) / 2.0
        rank_sum_a += sum(group == 0 for _, group in combined[index:end]) * average_rank
        tie_sum += tie_size**3 - tie_size
        index = end
    u_a = rank_sum_a - n_a * (n_a + 1) / 2
    mean_u = n_a * n_b / 2.0
    total = n_a + n_b
    if total < 2:
        return u_a, 1.0
    variance = n_a * n_b / 12.0 * (total + 1 - tie_sum / (total * (total - 1)))
    if variance <= 0:
        return u_a, 1.0
    corrected_distance = max(0.0, abs(u_a - mean_u) - 0.5)
    z = corrected_distance / math.sqrt(variance)
    return u_a, math.erfc(z / math.sqrt(2.0))


def _write_dataclass_csv(
    path: Path,
    rows: Sequence[Mapping[str, object]],
    columns: tuple[str, ...],
) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        json.dumps(value, allow_nan=False)
                        if isinstance(value, (dict, list, tuple))
                        else value
                    )
                    for key, value in row.items()
                }
            )


def _write_json_no_overwrite(path: Path, payload: dict[str, object]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_markdown_report(
    path: Path,
    results: StatisticalAnalysisResults | None,
    car_comparisons: Sequence[CARGroupComparison],
    summary: dict[str, object],
) -> None:
    if results is None:
        body = [
            "# Statistical analysis",
            "",
            "**Status: NOT RUN.** No research statistics are available.",
            "",
            "This project has no final test prediction exports. This report is a",
            "schema/template only and contains no fabricated estimates or p-values.",
            "Awaiting authorized final test prediction exports.",
            "Research CAR analysis is additionally blocked until a human-approved",
            "ROI configuration is explicitly frozen.",
            "",
        ]
    else:
        status = str(summary["status"])
        body = [
            "# Statistical analysis",
            "",
            f"**Status: {status}.** Inputs are authorized test prediction exports.",
            "",
            f"- Bootstrap: {results.resamples} ordinary paired case resamples; "
            f"seed {results.seed}.",
            "- Confidence intervals: 95% percentile intervals with linear",
            "  interpolation. One-class draws are undefined for ROC-AUC/AP and",
            "  explicitly counted; those draws are excluded only from those",
            "  metric-specific intervals.",
            "- Architecture comparisons: paired DeLong and exact McNemar tests",
            "  within each augmentation condition; six tests per family,",
            f"  Bonferroni alpha {results.alpha / results.comparison_family_size:.8g}.",
            "- DeLong zero-variance cases are labeled explicitly: equal AUCs are",
            "  reported as DEGENERATE_EQUAL_AUC with p=1 (not informative); a",
            "  nonzero difference has unavailable inference and null p-values.",
            "- Augmentation comparisons: descriptive paired differences only;",
            "  no inferential augmentation test was performed.",
            "- CAR inferential comparisons: six planned TP/FN and TN/FP contrasts",
            "  across architectures for the no-flip condition only, with",
            "  Bonferroni alpha 0.05/6. These require one frozen ROI hash.",
            "- Patient identifiers are unavailable and patient overlap is",
            "  unknown; case-level inference cannot account for within-patient",
            "  dependence.",
            "- Experiment lock SHA-256: "
            f"{results.verified_authorization.experiment_lock_sha256}.",
            "- Final-test authorization SHA-256: "
            f"{results.verified_authorization.final_test_authorization_sha256}.",
            "",
            "## Architecture comparison effect estimates",
            "",
            (
                "| Condition | Model A | Model B | AUC A | AUC B | AUC difference "
                "(A-B) | Paired 95% CI | DeLong z | p | adjusted p | "
                "McNemar correct A/B | Discordant A+/B-; A-/B+ | McNemar p | "
                "adjusted p | DeLong inference status |"
            ),
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        bootstrap_by_key = {
            (row.condition, row.model_a, row.model_b): row
            for row in results.paired_auc_differences
        }
        for delong_row in results.delong_comparisons:
            interval = bootstrap_by_key[
                (
                    delong_row.condition,
                    delong_row.model_a,
                    delong_row.model_b,
                )
            ]
            mc = next(
                value
                for value in results.mcnemar_comparisons
                if (value.condition, value.model_a, value.model_b)
                == (
                    delong_row.condition,
                    delong_row.model_a,
                    delong_row.model_b,
                )
            )
            body.append(
                f"| {delong_row.condition} | {delong_row.model_a} | "
                f"{delong_row.model_b} | {delong_row.auc_a:.4f} | "
                f"{delong_row.auc_b:.4f} | "
                f"{delong_row.auc_difference_a_minus_b:.4f} | "
                f"[{_format_optional(interval.auc_lower)}, "
                f"{_format_optional(interval.auc_upper)}] | "
                f"{_format_optional(delong_row.test_statistic)} | "
                f"{_format_optional(delong_row.p_value)} | "
                f"{_format_optional(delong_row.corrected_p_value)} | "
                f"{mc.correct_a}/{mc.correct_b} | "
                f"{mc.a_correct_b_incorrect}/{mc.a_incorrect_b_correct} | "
                f"{mc.p_value:.6g} | {mc.corrected_p_value:.6g} | "
                f"{delong_row.inference_status} |"
            )
        body.extend(
            [
                "",
                "The following ordinary bootstrap percentile intervals are",
                "unadjusted 95% CIs; undefined one-class ROC-AUC/AP draws are",
                "reported in the valid/undefined counts.",
                "",
                (
                    "| Experiment | Metric | Estimate | 95% CI | Valid draws | "
                    "Undefined draws |"
                ),
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for bootstrap_row in results.bootstrap_intervals:
            body.append(
                f"| {bootstrap_row.experiment} | {bootstrap_row.metric} | "
                f"{bootstrap_row.estimate:.4f} | "
                f"[{_format_optional(bootstrap_row.lower)}, "
                f"{_format_optional(bootstrap_row.upper)}] | "
                f"{bootstrap_row.valid_resamples} | "
                f"{bootstrap_row.undefined_resamples} |"
            )
        body.extend(
            [
                "",
                "## Augmentation differences (descriptive)",
                "",
                (
                    "| Architecture | Metric | No flip | Horizontal flip | "
                    "Flip - no flip |"
                ),
                "|---|---|---:|---:|---:|",
            ]
        )
        for augmentation_row in results.augmentation_differences:
            body.append(
                f"| {augmentation_row.architecture} | {augmentation_row.metric} | "
                f"{augmentation_row.no_flip_estimate:.4f} | "
                f"{augmentation_row.horizontal_flip_estimate:.4f} | "
                f"{augmentation_row.difference_flip_minus_no_flip:+.4f} |"
            )
        body.append("")
        body.extend(
            [
                "",
                "## Interpretation constraints",
                "",
                "A lower p-value is not evidence of practical superiority. Interpret",
                "effect sizes and confidence intervals alongside the pre-specified",
                "threshold and correction. Results are image-level because patient",
                "identifiers and verified patient-disjointness are unavailable.",
                "CAR is an application-specific attention proxy, not a clinical",
                "localization measure; a higher value is not inherently better.",
                "CAR values and their ROI hash/status must be reported together.",
                "",
            ]
        )
        if not car_comparisons:
            body.extend(
                [
                    "No CAR inferential values are included. CAR analysis requires",
                    "a frozen ROI and matching configuration hash; provisional-ROI",
                    "CAR results are rejected.",
                    "",
                ]
            )
        else:
            body.extend(
                [
                    "## Planned CAR contrasts",
                    "",
                    "These are application-specific attention-proxy comparisons,",
                    "not evidence that higher CAR is better or that localization",
                    "is clinically valid. The six planned tests use no-flip CAR",
                    "values and one matching frozen ROI configuration hash.",
                    "",
                    (
                        "| Architecture | Contrast | N A | Median A | IQR A | N B | "
                        "Median B | IQR B | U | Raw p | Adjusted p | "
                        "Corrected alpha | Significant |"
                    ),
                    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for car_row in car_comparisons:
                body.append(
                    f"| {car_row.architecture} | {car_row.contrast} | {car_row.n_a} | "
                    f"{_format_optional(car_row.median_a)} | "
                    f"{_format_optional(car_row.iqr_a)} | "
                    f"{car_row.n_b} | {_format_optional(car_row.median_b)} | "
                    f"{_format_optional(car_row.iqr_b)} | "
                    f"{_format_optional(car_row.u_statistic)} | "
                    f"{_format_optional(car_row.p_value)} | "
                    f"{_format_optional(car_row.corrected_p_value)} | "
                    f"{car_row.corrected_alpha:.6g} | {car_row.significant} |"
                )
            body.append("")
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(body))


def _format_optional(value: float | None) -> str:
    return "NA" if value is None else f"{value:.6g}"


def _empty_delong() -> DeLongResult:
    return DeLongResult(
        "",
        "",
        "",
        0,
        0,
        0,
        0,
        1,
        1,
        0,
        False,
        0,
        "NOT_RUN",
    )


def _empty_mcnemar() -> McNemarResult:
    return McNemarResult("", "", "", 0, 0, 0, 0, 0, 1, 1, 0, False, 0)


def _empty_paired_bootstrap() -> PairedBootstrapDifference:
    return PairedBootstrapDifference("", "", "", 0, 0, 0, 0, 0, 0, 0, 0, 0, 42)


def _empty_car_comparison() -> CARGroupComparison:
    return CARGroupComparison(
        architecture="",
        contrast="",
        group_a="",
        group_b="",
        n_a=0,
        n_b=0,
        median_a=None,
        median_b=None,
        q1_a=None,
        q3_a=None,
        q1_b=None,
        q3_b=None,
        iqr_a=None,
        iqr_b=None,
        mean_a=None,
        mean_b=None,
        u_statistic=None,
        p_value=None,
        corrected_p_value=None,
        corrected_alpha=0.05 / 6,
        significant=None,
        available=False,
        roi_configuration_sha256="",
    )
