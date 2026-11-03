"""Dataset provenance, completed-experiment locking, and explicit test approval."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from torch import Tensor
from torch.utils.data import Dataset

from cardiomegaly.data.configuration import DataPipelineConfig
from cardiomegaly.data.dataset import ManifestImageDataset, create_dataset
from cardiomegaly.evaluation.metrics import PRIMARY_THRESHOLD
from cardiomegaly.training.checkpoint import CheckpointManager

APPROVAL_PHRASE = "AUTHORIZE FINAL TEST EVALUATION"
_PARTITIONS = ("train", "validation", "test")
_ARCHITECTURES = ("resnet18", "efficientnet_b0", "mobilenet_v2")
_EXPERIMENTS = {
    (architecture, flip) for architecture in _ARCHITECTURES for flip in (False, True)
}
_LOCK_VERSION = 1


class ProvenanceError(ValueError):
    """Raised when dataset, experiment, or authorization provenance is invalid."""


@dataclass(frozen=True)
class DatasetProvenance:
    """Hashes and exact records bound to one manifest-derived partition."""

    dataset_audit_manifest_path: str
    dataset_audit_manifest_sha256: str
    image_manifest_path: str
    image_manifest_sha256: str
    split_manifest_path: str
    split_manifest_sha256: str
    partition: str
    image_ids: tuple[str, ...]
    relative_paths: tuple[str, ...]
    expected_test_image_count: int
    selected_records_sha256: str


class VerifiedTestDataset(Dataset[tuple[Tensor, Tensor]]):
    """Controlled wrapper over test records verified against audit/split files."""

    def __init__(
        self,
        dataset: ManifestImageDataset,
        provenance: DatasetProvenance,
        config: DataPipelineConfig,
        *,
        token: object,
    ) -> None:
        if token is not _VERIFIED_DATASET_TOKEN:
            raise ProvenanceError("Use create_verified_test_dataset to construct data")
        self._dataset = dataset
        self._config = config
        self.provenance = provenance

    @property
    def partition(self) -> str:
        return "test"

    @property
    def samples(self) -> list[tuple[Path, int]]:
        return self._dataset.samples

    @property
    def dataset_root(self) -> Path:
        return self._dataset.dataset_root

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self._dataset[index]


_VERIFIED_DATASET_TOKEN = object()


def create_verified_test_dataset(
    config: DataPipelineConfig,
    *,
    expected_test_count: int,
    horizontal_flip_enabled: bool = False,
) -> VerifiedTestDataset:
    """Create test data only after validating manifests, disjointness and files."""
    if expected_test_count <= 0:
        raise ProvenanceError("expected test-image count must be positive")
    audit_path = config.dataset_manifest_path.with_name("audit_report.json")
    records, _partition_ids, _partition_paths = _verified_manifest_records(
        audit_path=audit_path,
        image_manifest_path=config.dataset_manifest_path,
        split_manifest_path=config.split_manifest_path,
    )
    test_records = [row for row in records if row["final_partition"] == "test"]
    audit_expected_test_count = _expected_test_count(audit_path)
    if expected_test_count != audit_expected_test_count:
        raise ProvenanceError(
            "Requested expected test-image count does not match the audit report"
        )
    if len(test_records) != expected_test_count:
        raise ProvenanceError(
            f"Dataset has {len(test_records)} test images; expected test-image "
            f"count is {expected_test_count}"
        )
    for row in test_records:
        relative = Path(row["relative_path"])
        image_path = (config.dataset_root / relative).resolve()
        if not image_path.is_relative_to(config.dataset_root.resolve()):
            raise ProvenanceError(f"Test image escapes dataset root: {relative}")
        if not image_path.is_file():
            raise ProvenanceError(f"Missing test image: {image_path}")
        if _sha256(image_path) != row["file_sha256"]:
            raise ProvenanceError(f"Test image hash mismatch: {image_path}")

    selected = sorted(test_records, key=lambda row: row["image_id"])
    ids = tuple(row["image_id"] for row in selected)
    paths = tuple(row["relative_path"] for row in selected)
    selected_hash = _records_sha256(selected)
    provenance = DatasetProvenance(
        dataset_audit_manifest_path=str(audit_path.resolve()),
        dataset_audit_manifest_sha256=_sha256(audit_path),
        image_manifest_path=str(config.dataset_manifest_path.resolve()),
        image_manifest_sha256=_sha256(config.dataset_manifest_path),
        split_manifest_path=str(config.split_manifest_path.resolve()),
        split_manifest_sha256=_sha256(config.split_manifest_path),
        partition="test",
        image_ids=ids,
        relative_paths=paths,
        expected_test_image_count=expected_test_count,
        selected_records_sha256=selected_hash,
    )
    dataset = create_dataset(
        config,
        partition="test",
        horizontal_flip_enabled=horizontal_flip_enabled,
    )
    dataset.samples.sort(
        key=lambda sample: _relative_image_id(sample[0], config.dataset_root)
    )
    expected_samples = tuple(
        (
            (config.dataset_root / row["relative_path"]).resolve(),
            int(config.label_mapping[row["directory_label"]]),
        )
        for row in selected
    )
    if tuple(dataset.samples) != expected_samples:
        raise ProvenanceError("Dataset factory selected unexpected test records")
    return VerifiedTestDataset(
        dataset,
        provenance,
        config,
        token=_VERIFIED_DATASET_TOKEN,
    )


def verify_test_dataset(
    dataset: VerifiedTestDataset,
    *,
    locked_provenance: dict[str, Any],
) -> DatasetProvenance:
    """Re-read current files and compare controlled records with the experiment lock."""
    if not isinstance(dataset, VerifiedTestDataset):
        raise ProvenanceError("Final test evaluation requires a verified test dataset")
    config = dataset._config
    rebuilt = create_verified_test_dataset(
        config,
        expected_test_count=dataset.provenance.expected_test_image_count,
    )
    current = rebuilt.provenance
    if dataset.partition != current.partition:
        raise ProvenanceError("Dataset partition identity is not test")
    actual_records = tuple(
        (path.as_posix(), int(label)) for path, label in dataset.samples
    )
    expected_samples = tuple(
        (path.as_posix(), int(label)) for path, label in rebuilt.samples
    )
    if actual_records != expected_samples:
        raise ProvenanceError("Test dataset records were changed after construction")
    if dataset.provenance != current:
        raise ProvenanceError("Dataset provenance is stale or modified")
    if tuple(dataset.provenance.image_ids) != tuple(
        locked_provenance.get("test_image_ids", ())
    ):
        raise ProvenanceError("Test-image list does not match experiment lock")
    if tuple(dataset.provenance.relative_paths) != tuple(
        locked_provenance.get("test_relative_paths", ())
    ):
        raise ProvenanceError("Test-image list does not match experiment lock")
    if dataset.provenance.expected_test_image_count != locked_provenance.get(
        "expected_test_image_count"
    ):
        raise ProvenanceError(
            "Expected test-image count does not match experiment lock"
        )
    for field in (
        "dataset_audit_manifest_path",
        "dataset_audit_manifest_sha256",
        "image_manifest_path",
        "image_manifest_sha256",
        "split_manifest_path",
        "split_manifest_sha256",
        "selected_records_sha256",
    ):
        if getattr(current, field) != locked_provenance.get(field):
            raise ProvenanceError(f"Dataset {field} does not match experiment lock")
    if len(actual_records) != current.expected_test_image_count:
        raise ProvenanceError("Test dataset has missing or additional images")
    return current


def create_experiment_lock(
    *,
    experiment_directories: Sequence[Path],
    dataset_audit_manifest_path: Path,
    image_manifest_path: Path,
    split_manifest_path: Path,
    output_path: Path,
) -> Path:
    """Write a non-overwriting lock only for all six complete experiment runs."""
    if len(experiment_directories) != 6:
        raise ProvenanceError("Experiment lock requires all six completed conditions")
    audit_path = Path(dataset_audit_manifest_path).resolve()
    image_path = Path(image_manifest_path).resolve()
    split_path = Path(split_manifest_path).resolve()
    records, partition_ids, partition_paths = _verified_manifest_records(
        audit_path=audit_path,
        image_manifest_path=image_path,
        split_manifest_path=split_path,
    )
    test_records = sorted(
        (row for row in records if row["final_partition"] == "test"),
        key=lambda row: row["image_id"],
    )
    expected_test_count = _expected_test_count(audit_path)
    if len(test_records) != expected_test_count:
        raise ProvenanceError(
            f"Split manifest has {len(test_records)} test images; audit expects "
            f"{expected_test_count}"
        )
    experiment_records = [
        _completed_experiment_record(
            Path(directory).resolve(),
            image_manifest_sha256=_sha256(image_path),
            split_manifest_sha256=_sha256(split_path),
        )
        for directory in experiment_directories
    ]
    conditions = [
        (row["architecture"], row["horizontal_flip_enabled"])
        for row in experiment_records
    ]
    if len(set(conditions)) != 6 or set(conditions) != _EXPERIMENTS:
        raise ProvenanceError("Experiment lock must contain each of all six conditions")
    identifiers = [row["experiment_id"] for row in experiment_records]
    if len(set(identifiers)) != 6:
        raise ProvenanceError("Experiment identifiers must be unique")

    audit_report = _read_json(audit_path, "dataset audit report")
    audit_summary = audit_report.get("summary")
    valid_image_count = (
        audit_summary.get("valid_images") if isinstance(audit_summary, dict) else None
    )
    if valid_image_count != len(records):
        raise ProvenanceError("Audit report image count does not match image manifest")
    payload: dict[str, Any] = {
        "schema_version": _LOCK_VERSION,
        "status": "complete",
        "created_utc": datetime.now(UTC).isoformat(),
        "dataset_audit_manifest_path": str(audit_path),
        "dataset_audit_manifest_sha256": _sha256(audit_path),
        "image_manifest_path": str(image_path),
        "image_manifest_sha256": _sha256(image_path),
        "split_manifest_path": str(split_path),
        "split_manifest_sha256": _sha256(split_path),
        "partition_image_ids": {
            partition: sorted(partition_ids[partition]) for partition in _PARTITIONS
        },
        "partition_relative_paths": {
            partition: sorted(partition_paths[partition]) for partition in _PARTITIONS
        },
        "test_image_ids": [row["image_id"] for row in test_records],
        "test_relative_paths": [row["relative_path"] for row in test_records],
        "expected_test_image_count": expected_test_count,
        "selected_records_sha256": _records_sha256(test_records),
        "classification_threshold": PRIMARY_THRESHOLD,
        "threshold_provenance": "primary_protocol",
        "experiments": experiment_records,
    }
    return _write_new_json(Path(output_path), payload)


def authorize_final_test(
    *,
    lock_path: Path,
    authorization_path: Path,
    approval_phrase: str,
    threshold: float = PRIMARY_THRESHOLD,
    threshold_provenance: str = "primary_protocol",
) -> Path:
    """Create authorization only after exact explicit local user confirmation."""
    if approval_phrase != APPROVAL_PHRASE:
        raise PermissionError("Final test authorization requires explicit approval")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(float(threshold))
        or not 0 <= threshold <= 1
    ):
        raise ProvenanceError("Authorization threshold must be between 0 and 1")
    threshold = float(threshold)
    if threshold_provenance not in {"primary_protocol", "validation_f1"}:
        raise ProvenanceError("Authorization has invalid threshold provenance")
    if threshold_provenance == "primary_protocol" and threshold != PRIMARY_THRESHOLD:
        raise ProvenanceError("Primary protocol threshold must remain 0.50")
    lock = load_verified_experiment_lock(Path(lock_path))
    payload = {
        "authorized": True,
        "authorization_status": "approved",
        "authorized_utc": datetime.now(UTC).isoformat(),
        "experiment_lock_path": str(Path(lock_path).resolve()),
        "experiment_lock_sha256": _sha256(Path(lock_path)),
        "split_manifest_sha256": lock["split_manifest_sha256"],
        "classification_threshold": threshold,
        "threshold_provenance": threshold_provenance,
        "authorization_note": (
            "Unsigned local workflow control; not cryptographic authentication."
        ),
    }
    return _write_new_json(Path(authorization_path), payload)


def load_verified_experiment_lock(lock_path: Path) -> dict[str, Any]:
    """Load a lock and reject stale manifest, config, or checkpoint references."""
    lock = _read_json(Path(lock_path), "experiment lock")
    if lock.get("schema_version") != _LOCK_VERSION or lock.get("status") != "complete":
        raise ProvenanceError("Experiment lock is not a complete supported lock")
    for field, path_field in (
        ("dataset_audit_manifest_sha256", "dataset_audit_manifest_path"),
        ("image_manifest_sha256", "image_manifest_path"),
        ("split_manifest_sha256", "split_manifest_path"),
    ):
        path = Path(str(lock.get(path_field, "")))
        if not path.is_file() or _sha256(path) != lock.get(field):
            raise ProvenanceError(f"Experiment lock has stale {field}")
    records, partition_ids, partition_paths = _verified_manifest_records(
        audit_path=Path(lock["dataset_audit_manifest_path"]),
        image_manifest_path=Path(lock["image_manifest_path"]),
        split_manifest_path=Path(lock["split_manifest_path"]),
    )
    test_records = sorted(
        (row for row in records if row["final_partition"] == "test"),
        key=lambda row: row["image_id"],
    )
    if (
        lock.get("test_image_ids") != [row["image_id"] for row in test_records]
        or lock.get("test_relative_paths")
        != [row["relative_path"] for row in test_records]
        or lock.get("selected_records_sha256") != _records_sha256(test_records)
        or lock.get("expected_test_image_count") != len(test_records)
        or lock.get("partition_image_ids")
        != {p: sorted(partition_ids[p]) for p in _PARTITIONS}
        or lock.get("partition_relative_paths")
        != {p: sorted(partition_paths[p]) for p in _PARTITIONS}
    ):
        raise ProvenanceError("Experiment lock does not match current split records")
    experiment_records = lock.get("experiments", [])
    if not isinstance(experiment_records, list) or len(experiment_records) != 6:
        raise ProvenanceError("Experiment lock must contain all six experiments")
    conditions = {
        (record.get("architecture"), record.get("horizontal_flip_enabled"))
        for record in experiment_records
        if isinstance(record, dict)
    }
    if len(conditions) != 6 or conditions != _EXPERIMENTS:
        raise ProvenanceError("Experiment lock does not contain all six conditions")
    for record in experiment_records:
        if not isinstance(record, dict):
            raise ProvenanceError("Experiment lock contains an invalid run record")
        directory = Path(record["experiment_directory"])
        current = _completed_experiment_record(
            directory,
            image_manifest_sha256=str(lock["image_manifest_sha256"]),
            split_manifest_sha256=str(lock["split_manifest_sha256"]),
        )
        if current != record:
            raise ProvenanceError(
                f"Experiment artifacts changed after lock creation: "
                f"{record.get('experiment_id')}"
            )
    return lock


def verify_authorization(
    *,
    lock_path: Path,
    authorization_path: Path,
    lock: dict[str, Any],
) -> tuple[float, str]:
    """Check approval, timestamp, lock hash, and current split-manifest binding."""
    authorization = _read_json(Path(authorization_path), "final test authorization")
    if (
        authorization.get("authorized") is not True
        or authorization.get("authorization_status") != "approved"
    ):
        raise PermissionError("Final test authorization is not approved")
    try:
        authorized_at = datetime.fromisoformat(str(authorization["authorized_utc"]))
    except (KeyError, ValueError) as error:
        raise ProvenanceError(
            "Authorization timestamp is missing or invalid"
        ) from error
    if authorized_at.tzinfo is None or authorized_at > datetime.now(UTC):
        raise ProvenanceError("Authorization timestamp is stale or invalid")
    if authorization.get("experiment_lock_sha256") != _sha256(lock_path):
        raise ProvenanceError("Authorization references a different experiment lock")
    if authorization.get("split_manifest_sha256") != lock.get("split_manifest_sha256"):
        raise ProvenanceError("Authorization references a different split manifest")
    threshold = authorization.get("classification_threshold")
    provenance = authorization.get("threshold_provenance")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ProvenanceError("Authorization threshold must be numeric")
    if not math.isfinite(float(threshold)) or not 0 <= float(threshold) <= 1:
        raise ProvenanceError("Authorization threshold must be between 0 and 1")
    if provenance not in {"primary_protocol", "validation_f1"}:
        raise ProvenanceError("Authorization has invalid threshold provenance")
    if provenance == "primary_protocol" and float(threshold) != PRIMARY_THRESHOLD:
        raise ProvenanceError("Primary protocol threshold must remain 0.50")
    return float(threshold), str(provenance)


def _verified_manifest_records(
    *,
    audit_path: Path,
    image_manifest_path: Path,
    split_manifest_path: Path,
) -> tuple[list[dict[str, str]], dict[str, set[str]], dict[str, set[str]]]:
    audit_report = _read_json(audit_path, "dataset audit report")
    audit_rows = _read_csv(image_manifest_path, "image manifest")
    split_rows = _read_csv(split_manifest_path, "split manifest")
    for required in (
        "relative_path",
        "class_directory",
        "validation_status",
        "file_sha256",
    ):
        if not audit_rows or required not in audit_rows[0]:
            raise ProvenanceError(f"Image manifest is missing {required}")
    for required in ("image_id", "relative_path", "directory_label", "final_partition"):
        if not split_rows or required not in split_rows[0]:
            raise ProvenanceError(f"Split manifest is missing {required}")
    audit_by_path: dict[str, dict[str, str]] = {}
    for row in audit_rows:
        path = row["relative_path"].strip()
        if not path or path in audit_by_path:
            raise ProvenanceError("Image manifest has empty or duplicate image paths")
        audit_by_path[path] = row
        if row["validation_status"] != "valid":
            raise ProvenanceError(f"Image manifest contains invalid image: {path}")
    records: list[dict[str, str]] = []
    image_ids: set[str] = set()
    relative_paths: set[str] = set()
    partition_ids: dict[str, set[str]] = {partition: set() for partition in _PARTITIONS}
    partition_paths: dict[str, set[str]] = {
        partition: set() for partition in _PARTITIONS
    }
    for row in split_rows:
        image_id = row["image_id"].strip()
        relative_path = row["relative_path"].strip()
        label = row["directory_label"].strip()
        partition = row["final_partition"].strip()
        audit = audit_by_path.get(relative_path)
        if (
            not image_id
            or not relative_path
            or not label
            or partition not in _PARTITIONS
        ):
            raise ProvenanceError(
                "Split manifest has invalid image identity or partition"
            )
        if image_id in image_ids or relative_path in relative_paths:
            raise ProvenanceError(
                "Split manifest contains duplicate image identity/path"
            )
        if audit is None:
            raise ProvenanceError(
                f"Split image is absent from image manifest: {relative_path}"
            )
        if audit.get("class_directory", "").strip() != label:
            raise ProvenanceError(
                f"Split/image manifest label mismatch: {relative_path}"
            )
        if PurePosixPath(relative_path).with_suffix("").as_posix() != image_id:
            raise ProvenanceError(f"Image ID does not match path stem: {relative_path}")
        if partition in partition_ids and (
            image_id in partition_ids[partition]
            or relative_path in partition_paths[partition]
        ):
            raise ProvenanceError(f"Duplicate record in {partition} partition")
        image_ids.add(image_id)
        relative_paths.add(relative_path)
        partition_ids[partition].add(image_id)
        partition_paths[partition].add(relative_path)
        records.append(
            {
                "image_id": image_id,
                "relative_path": relative_path,
                "directory_label": label,
                "final_partition": partition,
                "file_sha256": audit["file_sha256"].strip(),
            }
        )
    if relative_paths != set(audit_by_path):
        raise ProvenanceError(
            "Split manifest does not cover the image manifest exactly"
        )
    if any(not partition_ids[partition] for partition in _PARTITIONS):
        raise ProvenanceError("Split manifest must identify all three partitions")
    if sum(len(partition_ids[p]) for p in _PARTITIONS) != len(image_ids):
        raise ProvenanceError("Image identifiers overlap across split partitions")
    summary = audit_report.get("summary")
    if not isinstance(summary, dict) or summary.get("valid_images") != len(audit_rows):
        raise ProvenanceError("Dataset audit report does not match image manifest")
    return records, partition_ids, partition_paths


def _completed_experiment_record(
    directory: Path,
    *,
    image_manifest_sha256: str,
    split_manifest_sha256: str,
) -> dict[str, Any]:
    required = (
        "effective_config.json",
        "best_phase1.pth",
        "best_phase2.pth",
        "best_overall.pth",
        "latest_checkpoint.pth",
        "experiment_summary.json",
        "training_history.csv",
    )
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise ProvenanceError(
            f"Experiment {directory} is incomplete; missing: {', '.join(missing)}"
        )
    summary = _read_json(directory / "experiment_summary.json", "experiment summary")
    config = _read_json(directory / "effective_config.json", "effective configuration")
    effective_run = config.get("effective_run")
    if not isinstance(effective_run, dict):
        raise ProvenanceError(f"Experiment {directory} has no effective run settings")
    architecture = effective_run.get("architecture")
    flip = effective_run.get("horizontal_flip_enabled")
    experiment_id = summary.get("experiment_id")
    if (
        architecture not in _ARCHITECTURES
        or not isinstance(flip, bool)
        or not isinstance(experiment_id, str)
        or not experiment_id
        or summary.get("architecture") != architecture
        or summary.get("horizontal_flip_enabled") != flip
        or summary.get("test_evaluated") is not False
    ):
        raise ProvenanceError(f"Experiment {directory} summary/config is invalid")

    checkpoint_manager = CheckpointManager()
    phase_payloads = {
        name: checkpoint_manager.load(directory / name, map_location="cpu")
        for name in (
            "best_phase1.pth",
            "best_phase2.pth",
            "best_overall.pth",
            "latest_checkpoint.pth",
        )
    }
    for name, payload in phase_payloads.items():
        if (
            payload.get("experiment_id") != experiment_id
            or payload.get("architecture") != architecture
            or payload.get("horizontal_flip_enabled") != flip
        ):
            raise ProvenanceError(f"Checkpoint identity mismatch: {directory / name}")
        if name == "best_phase1.pth" and payload.get("phase") != 1:
            raise ProvenanceError("Best Phase 1 checkpoint has wrong phase metadata")
        if name == "best_phase2.pth" and payload.get("phase") != 2:
            raise ProvenanceError("Best Phase 2 checkpoint has wrong phase metadata")
        if payload.get("dataset_manifest_hash") != image_manifest_sha256:
            raise ProvenanceError(f"Checkpoint image manifest hash mismatch: {name}")
        if payload.get("split_manifest_hash") != split_manifest_sha256:
            raise ProvenanceError(f"Checkpoint split manifest hash mismatch: {name}")
    best = phase_payloads["best_overall.pth"]
    phase = best.get("phase")
    epoch = best.get("epoch")
    roc_auc = best.get("best_validation_roc_auc")
    validation_loss = best.get("validation_loss")
    if (
        phase not in (1, 2)
        or not isinstance(epoch, int)
        or epoch <= 0
        or not isinstance(roc_auc, (int, float))
        or not math.isfinite(float(roc_auc))
        or not isinstance(validation_loss, (int, float))
        or not math.isfinite(float(validation_loss))
        or not 0 <= float(roc_auc) <= 1
        or float(validation_loss) < 0
    ):
        raise ProvenanceError(f"Best checkpoint metrics are invalid: {directory}")
    if (
        summary.get("best_validation_roc_auc") != roc_auc
        or summary.get("best_validation_loss") != validation_loss
    ):
        raise ProvenanceError("Experiment summary disagrees with best checkpoint")
    latest = phase_payloads["latest_checkpoint.pth"]
    training = latest.get("training_configuration")
    if not isinstance(training, dict):
        raise ProvenanceError(f"Experiment has no training configuration: {directory}")
    phase1_epochs, phase2_epochs = (
        training.get("phase1_epochs"),
        training.get("phase2_epochs"),
    )
    if (
        not isinstance(phase1_epochs, int)
        or not isinstance(phase2_epochs, int)
        or phase1_epochs <= 0
        or phase2_epochs <= 0
        or latest.get("phase") != 2
        or latest.get("epoch") != phase2_epochs
    ):
        raise ProvenanceError("Experiment has not completed all training phases")
    completed: set[tuple[int, int]] = set()
    try:
        with (directory / "training_history.csv").open(
            encoding="utf-8", newline=""
        ) as history:
            for row in csv.DictReader(history):
                if row.get("status") != "completed":
                    raise ProvenanceError("Training history has incomplete epochs")
                completed.add((int(row["phase"]), int(row["epoch"])))
    except (OSError, KeyError, ValueError) as error:
        raise ProvenanceError(f"Training history is invalid: {error}") from error
    expected = {
        *((1, index) for index in range(1, phase1_epochs + 1)),
        *((2, index) for index in range(1, phase2_epochs + 1)),
    }
    if completed != expected:
        raise ProvenanceError(f"Experiment history is incomplete: {directory}")
    return {
        "experiment_id": experiment_id,
        "experiment_directory": str(directory),
        "effective_config_sha256": _sha256(directory / "effective_config.json"),
        "best_checkpoint_path": str((directory / "best_overall.pth").resolve()),
        "best_checkpoint_sha256": _sha256(directory / "best_overall.pth"),
        "architecture": architecture,
        "horizontal_flip_enabled": flip,
        "best_validation_roc_auc": float(roc_auc),
        "best_validation_loss": float(validation_loss),
        "selected_checkpoint_epoch": epoch,
        "selected_checkpoint_phase": phase,
        "completion_status": "completed_successfully",
    }


def _read_csv(path: Path, label: str) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            return list(csv.DictReader(source))
    except OSError as error:
        raise ProvenanceError(f"Cannot read {label} {path}: {error}") from error


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as source:
            value = json.load(source)
    except (OSError, json.JSONDecodeError) as error:
        raise ProvenanceError(f"Cannot read {label} {path}: {error}") from error
    if not isinstance(value, dict):
        raise ProvenanceError(f"{label} must contain a JSON object")
    return value


def _write_new_json(path: Path, payload: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as output:
            json.dump(payload, output, indent=2, allow_nan=False)
            output.write("\n")
    except FileExistsError:
        raise FileExistsError(
            f"Refusing to overwrite provenance artifact: {path}"
        ) from None
    return path


def _records_sha256(records: list[dict[str, str]]) -> str:
    encoded = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _expected_test_count(audit_path: Path) -> int:
    report = _read_json(audit_path, "dataset audit report")
    summary = report.get("summary")
    partition_counts = (
        summary.get("protocol_expected_partition_counts")
        if isinstance(summary, dict)
        else None
    )
    expected = (
        partition_counts.get("test") if isinstance(partition_counts, dict) else None
    )
    if not isinstance(expected, int) or expected <= 0:
        raise ProvenanceError("Audit report has no valid expected test-image count")
    return expected


def _relative_image_id(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).with_suffix("").as_posix()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
