"""Aggregate recorded phase durations without estimating missing run times."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_ARCHITECTURES = ("resnet18", "efficientnet_b0", "mobilenet_v2")
_CONDITIONS = tuple(
    (architecture, flip) for architecture in _ARCHITECTURES for flip in (False, True)
)
_HARDWARE_FIELDS = (
    "platform",
    "processor",
    "logical_cpu_count",
    "python",
    "torch",
    "torchvision",
    "numpy",
    "pillow",
    "project",
    "cuda_version",
    "cuda_devices",
    "cuda_device_memory_bytes",
    "gpu_memory_bytes",
    "requested_device",
    "cpu_thread_count",
    "ram_total_bytes",
)


@dataclass(frozen=True)
class ExperimentTrainingTime:
    experiment_id: str | None
    checkpoint_path: str | None
    checkpoint_sha256: str | None
    architecture: str
    horizontal_flip_enabled: bool
    phase1_total_seconds: float | None
    phase1_mean_epoch_seconds: float | None
    phase2_total_seconds: float | None
    phase2_mean_epoch_seconds: float | None
    overall_total_seconds: float | None
    duration_status: str
    hardware_comparison_qualified: bool
    hardware_metadata: dict[str, Any] | None


@dataclass(frozen=True)
class TrainingTimeComparison:
    experiments: tuple[ExperimentTrainingTime, ...]
    hardware_comparison_status: str
    hardware_mismatches: tuple[str, ...]
    missing_conditions: tuple[str, ...]


def aggregate_training_times(
    experiment_directories: list[Path] | tuple[Path, ...],
) -> TrainingTimeComparison:
    """Aggregate all available configured runs and qualify hardware matching."""
    records: dict[tuple[str, bool], ExperimentTrainingTime] = {}
    signatures: list[tuple[str, dict[str, Any]]] = []
    incomplete_hardware: list[str] = []
    for directory_value in experiment_directories:
        directory = Path(directory_value)
        summary = _read_json(directory / "experiment_summary.json")
        architecture = summary.get("architecture")
        flip = summary.get("horizontal_flip_enabled")
        experiment_id = summary.get("experiment_id")
        if architecture not in _ARCHITECTURES or not isinstance(flip, bool):
            raise ValueError(f"Invalid experiment identity in {directory}")
        condition = (architecture, flip)
        if condition in records:
            raise ValueError(f"Duplicate experiment condition: {condition}")
        environment = _read_json(directory / "environment.json", missing_ok=True)
        key = _run_key(architecture, flip)
        signature = _hardware_signature(environment)
        if signature is None:
            incomplete_hardware.append(key)
        else:
            signatures.append((key, signature))
        phase1, phase2, duration_status = _phase_durations(
            directory / "training_history.csv",
            directory / "effective_config.json",
        )
        records[condition] = ExperimentTrainingTime(
            experiment_id=(experiment_id if isinstance(experiment_id, str) else None),
            checkpoint_path=(
                str((directory / "best_overall.pth").resolve())
                if (directory / "best_overall.pth").is_file()
                else None
            ),
            checkpoint_sha256=(
                _sha256_file(directory / "best_overall.pth")
                if (directory / "best_overall.pth").is_file()
                else None
            ),
            architecture=architecture,
            horizontal_flip_enabled=flip,
            phase1_total_seconds=phase1[0],
            phase1_mean_epoch_seconds=phase1[1],
            phase2_total_seconds=phase2[0],
            phase2_mean_epoch_seconds=phase2[1],
            overall_total_seconds=(
                phase1[0] + phase2[0]
                if phase1[0] is not None and phase2[0] is not None
                else None
            ),
            duration_status=duration_status,
            hardware_comparison_qualified=False,
            hardware_metadata=environment or None,
        )

    missing = tuple(
        _run_key(*condition) for condition in _CONDITIONS if condition not in records
    )
    mismatch_fields: set[str] = set()
    if signatures:
        baseline = signatures[0][1]
        for _, signature in signatures[1:]:
            mismatch_fields.update(
                field
                for field in _HARDWARE_FIELDS
                if signature[field] != baseline[field]
            )
    if mismatch_fields:
        status = "mismatched"
    elif missing:
        status = "incomplete_experiments"
    elif incomplete_hardware:
        status = "incomplete_hardware_metadata"
    else:
        status = "matched"
    qualified = status == "matched"
    qualified_records = tuple(
        ExperimentTrainingTime(
            **{
                **record.__dict__,
                "hardware_comparison_qualified": qualified,
            }
        )
        for condition in _CONDITIONS
        if (record := records.get(condition, _missing_record(condition))) is not None
    )
    return TrainingTimeComparison(
        experiments=qualified_records,
        hardware_comparison_status=status,
        hardware_mismatches=tuple(sorted(mismatch_fields)),
        missing_conditions=missing,
    )


def _phase_durations(
    history_path: Path,
    effective_config_path: Path,
) -> tuple[tuple[float | None, float | None], tuple[float | None, float | None], str]:
    if not history_path.is_file():
        return (None, None), (None, None), "missing_history"
    expected_epochs = _expected_epochs(effective_config_path)
    if expected_epochs is None:
        return (None, None), (None, None), "missing_expected_epoch_counts"
    durations: dict[int, dict[int, float]] = {1: {}, 2: {}}
    try:
        with history_path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                phase = int(row["phase"])
                if phase not in durations:
                    continue
                if row.get("status") != "completed":
                    return (None, None), (None, None), "incomplete_epochs"
                epoch = int(row["epoch"])
                duration = float(row["epoch_duration_seconds"])
                if not math.isfinite(duration) or duration < 0:
                    return (None, None), (None, None), "invalid_duration"
                if epoch in durations[phase]:
                    return (None, None), (None, None), "duplicate_epoch_records"
                durations[phase][epoch] = duration
    except (OSError, KeyError, TypeError, ValueError) as error:
        return (None, None), (None, None), f"invalid_history:{type(error).__name__}"
    for phase in (1, 2):
        if set(durations[phase]) != set(range(1, expected_epochs[phase] + 1)):
            return (None, None), (None, None), "missing_phase_records"
    phase1_total = sum(durations[1].values())
    phase2_total = sum(durations[2].values())
    return (
        (phase1_total, phase1_total / len(durations[1])),
        (phase2_total, phase2_total / len(durations[2])),
        "complete",
    )


def _expected_epochs(path: Path) -> dict[int, int] | None:
    if not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8") as stream:
            effective = json.load(stream)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(effective, dict):
        return None
    configuration = effective.get("configuration")
    if not isinstance(configuration, dict):
        return None
    training = configuration.get("training", configuration)
    if not isinstance(training, dict):
        return None
    try:
        phase1 = int(training["phase1_epochs"])
        phase2 = int(training["phase2_epochs"])
    except (KeyError, TypeError, ValueError):
        return None
    if phase1 <= 0 or phase2 <= 0:
        return None
    return {1: phase1, 2: phase2}


def _hardware_signature(environment: dict[str, Any]) -> dict[str, Any] | None:
    required = set(_HARDWARE_FIELDS)
    if not required.issubset(environment):
        return None
    return {field: environment[field] for field in _HARDWARE_FIELDS}


def _read_json(path: Path, *, missing_ok: bool = False) -> dict[str, Any]:
    if missing_ok and not path.is_file():
        return {}
    try:
        with path.open(encoding="utf-8") as stream:
            payload = json.load(stream)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read experiment artifact {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"Experiment artifact must be a JSON object: {path}")
    return payload


def _run_key(architecture: str, flip: bool) -> str:
    return f"{architecture}:{'horizontal_flip' if flip else 'no_flip'}"


def _missing_record(
    condition: tuple[str, bool],
) -> ExperimentTrainingTime:
    architecture, flip = condition
    return ExperimentTrainingTime(
        experiment_id=None,
        checkpoint_path=None,
        checkpoint_sha256=None,
        architecture=architecture,
        horizontal_flip_enabled=flip,
        phase1_total_seconds=None,
        phase1_mean_epoch_seconds=None,
        phase2_total_seconds=None,
        phase2_mean_epoch_seconds=None,
        overall_total_seconds=None,
        duration_status="missing_experiment",
        hardware_comparison_qualified=False,
        hardware_metadata=None,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
