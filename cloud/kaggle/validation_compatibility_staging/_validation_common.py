"""Shared, validation-only artifact helpers for the Kaggle audit runners."""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    architecture: str
    horizontal_flip_enabled: bool
    archive_name: str


EXPERIMENTS = (
    ExperimentSpec(
        "resnet18_no_flip_84379f5ec71e",
        "resnet18",
        False,
        "resnet18_no_flip_84379f5ec71e.zip",
    ),
    ExperimentSpec(
        "resnet18_horizontal_flip_06a436565256",
        "resnet18",
        True,
        "resnet18_horizontal_flip_06a436565256.zip",
    ),
    ExperimentSpec(
        "efficientnet_b0_no_flip_172a343a928e",
        "efficientnet_b0",
        False,
        "efficientnet_b0_no_flip_172a343a928e.zip",
    ),
    ExperimentSpec(
        "efficientnet_b0_horizontal_flip_6a975bd7d674",
        "efficientnet_b0",
        True,
        "efficientnet_b0_horizontal_flip_6a975bd7d674.zip",
    ),
    ExperimentSpec(
        "mobilenet_v2_no_flip_42c7dd238088",
        "mobilenet_v2",
        False,
        "mobilenet_v2_no_flip_42c7dd238088.zip",
    ),
    ExperimentSpec(
        "mobilenet_v2_horizontal_flip_98e1f9823674",
        "mobilenet_v2",
        True,
        "mobilenet_v2_horizontal_flip_98e1f9823674.zip",
    ),
)

CHECKPOINT_MEMBER = "best_overall.pth"
SOURCE_MANIFEST_SHA256 = (
    "60aae9e07cfd75a42bf6d176dc111735a50ee85a41dea3fe8492389a11550423"
)


class CheckpointIntegrityError(ValueError):
    """Raised when checkpoint bytes differ from recorded provenance."""


@dataclass(frozen=True)
class CheckpointArtifact:
    archive_path: Path | None
    checkpoint_path: Path | None
    experiment_id: str
    checkpoint_sha256: str
    checkpoint_size_bytes: int
    metadata: dict[str, Any]


def verify_source_package(source_package: Path) -> dict[str, Any]:
    """Verify the complete audited source snapshot before importing its code."""
    root = Path(source_package).resolve()
    manifest_path = root / "source_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    if manifest_hash != SOURCE_MANIFEST_SHA256:
        raise ValueError(
            f"Source manifest hash mismatch: {manifest_hash} != "
            f"{SOURCE_MANIFEST_SHA256}"
        )
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
        raise ValueError("Source manifest must contain a files list")

    expected: set[str] = set()
    for entry in manifest["files"]:
        if not isinstance(entry, dict):
            raise ValueError("Source manifest file entries must be JSON objects")
        relative = entry.get("path")
        expected_hash = entry.get("sha256")
        expected_size = entry.get("size_bytes")
        if (
            not isinstance(relative, str)
            or not relative
            or not isinstance(expected_hash, str)
            or not isinstance(expected_size, int)
        ):
            raise ValueError("Source manifest contains an invalid file entry")
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Manifest path escapes source package: {relative}")
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
                size += len(chunk)
        if size != expected_size or digest.hexdigest() != expected_hash:
            raise ValueError(f"Source package file differs from manifest: {relative}")
        expected.add(Path(relative).as_posix())

    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and path.relative_to(root).as_posix() != "source_manifest.json"
        and "__pycache__" not in path.relative_to(root).parts
        and path.suffix != ".pyc"
    }
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            f"Source package file set differs from manifest; missing={missing}, "
            f"extra={extra}"
        )
    return {
        "status": "PASS",
        "manifest_sha256": manifest_hash,
        "file_count": len(expected),
    }


def inspect_checkpoint_archive(
    archive_path: Path,
    spec: ExperimentSpec,
) -> CheckpointArtifact:
    """Validate archived run metadata and hash only best_overall.pth."""
    archive_path = Path(archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        _require_one_member(names, "artifact_provenance.json", archive_path)
        _require_one_member(names, "experiment_summary.json", archive_path)
        _require_one_member(names, "effective_config.json", archive_path)
        _require_one_member(names, "environment.json", archive_path)
        _require_one_member(names, CHECKPOINT_MEMBER, archive_path)
        metadata = _validate_experiment_metadata(
            json.loads(archive.read("artifact_provenance.json")),
            json.loads(archive.read("experiment_summary.json")),
            json.loads(archive.read("effective_config.json")),
            json.loads(archive.read("environment.json")),
            spec,
        )
        digest = hashlib.sha256()
        actual_size = 0
        with archive.open(CHECKPOINT_MEMBER) as checkpoint:
            for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
                digest.update(chunk)
                actual_size += len(chunk)
        actual_hash = digest.hexdigest()

    provenance_hash, provenance_size = _checkpoint_provenance(metadata["provenance"])
    _verify_checkpoint_digest(
        actual_hash,
        actual_size,
        provenance_hash,
        provenance_size,
        spec,
    )
    return CheckpointArtifact(
        archive_path=archive_path,
        checkpoint_path=None,
        experiment_id=spec.experiment_id,
        checkpoint_sha256=actual_hash,
        checkpoint_size_bytes=actual_size,
        metadata=metadata["details"],
    )


def inspect_experiment_directory(
    experiments_dir: Path,
    spec: ExperimentSpec,
) -> CheckpointArtifact:
    """Validate extracted experiment metadata and hash its best checkpoint."""
    experiment_dir = (Path(experiments_dir).resolve() / spec.experiment_id).resolve()
    if not experiment_dir.is_dir():
        raise FileNotFoundError(f"Experiment directory not found: {experiment_dir}")
    required = (
        "artifact_provenance.json",
        "experiment_summary.json",
        "effective_config.json",
        "environment.json",
        CHECKPOINT_MEMBER,
    )
    for name in required:
        if not (experiment_dir / name).is_file():
            raise FileNotFoundError(f"Required experiment file is missing: {name}")

    metadata = _validate_experiment_metadata(
        _read_json_object(experiment_dir / "artifact_provenance.json"),
        _read_json_object(experiment_dir / "experiment_summary.json"),
        _read_json_object(experiment_dir / "effective_config.json"),
        _read_json_object(experiment_dir / "environment.json"),
        spec,
    )
    checkpoint_path = experiment_dir / CHECKPOINT_MEMBER
    actual_hash, actual_size = _hash_file(checkpoint_path)
    provenance_hash, provenance_size = _checkpoint_provenance(metadata["provenance"])
    _verify_checkpoint_digest(
        actual_hash,
        actual_size,
        provenance_hash,
        provenance_size,
        spec,
    )
    return CheckpointArtifact(
        archive_path=None,
        checkpoint_path=checkpoint_path,
        experiment_id=spec.experiment_id,
        checkpoint_sha256=actual_hash,
        checkpoint_size_bytes=actual_size,
        metadata=metadata["details"],
    )


def _require_one_member(names: list[str], name: str, source: Path) -> None:
    if names.count(name) != 1:
        raise ValueError(f"{source} must contain one {name}")


def _read_json_object(path: Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as source:
        value = json.load(source)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _validate_experiment_metadata(
    provenance: Any,
    summary: Any,
    effective: Any,
    environment: Any,
    spec: ExperimentSpec,
) -> dict[str, Any]:
    objects = {
        "artifact_provenance.json": provenance,
        "experiment_summary.json": summary,
        "effective_config.json": effective,
        "environment.json": environment,
    }
    for name, value in objects.items():
        if not isinstance(value, dict):
            raise ValueError(f"{name} must contain a JSON object")

    if provenance.get("experiment_id") != spec.experiment_id:
        raise ValueError("Artifact provenance experiment ID does not match")
    for name, metadata in (
        ("experiment_summary.json", summary),
        ("effective_config.json", effective),
    ):
        expected = {
            "experiment_id": spec.experiment_id,
            "architecture": spec.architecture,
            "horizontal_flip_enabled": spec.horizontal_flip_enabled,
        }
        for key, value in expected.items():
            actual_value = metadata.get(key)
            matches = (
                actual_value is value
                if key == "horizontal_flip_enabled"
                else actual_value == value
            )
            if not matches:
                raise ValueError(
                    f"{name} {key} does not match experiment {spec.experiment_id}"
                )
    if summary.get("best_checkpoint") != CHECKPOINT_MEMBER:
        raise ValueError(
            f"Experiment summary must identify {CHECKPOINT_MEMBER} as best_checkpoint"
        )
    if not isinstance(effective.get("configuration"), dict):
        raise ValueError(
            "Effective configuration is missing its configuration object"
        )
    if summary.get("test_evaluated") is not False:
        raise ValueError("Experiment summary must record test_evaluated as false")

    expected_environment = {
        "python": "3.13.16",
        "torch": "2.11.0+cu130",
        "torchvision": "0.26.0+cu130",
        "cuda_available": True,
        "cuda_version": "13.0",
        "kaggle_cuda_version": "13.0",
        "kaggle_gpu_name": "Tesla T4",
        "gpu_model": "Tesla T4",
        "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
    }
    for key, value in expected_environment.items():
        if environment.get(key) != value:
            raise ValueError(
                f"environment.json {key} does not match the recorded training "
                "environment"
            )
    return {
        "provenance": provenance,
        "details": {
            "status": "PASS",
            "experiment_id": spec.experiment_id,
            "architecture": spec.architecture,
            "horizontal_flip_enabled": spec.horizontal_flip_enabled,
            "best_checkpoint": summary["best_checkpoint"],
            "recorded_environment": {
                key: environment[key] for key in expected_environment
            },
        },
    }


def _checkpoint_provenance(provenance: dict[str, Any]) -> tuple[str, int]:
    files = provenance.get("files")
    if not isinstance(files, list):
        raise ValueError("Artifact provenance files must be a list")
    matches = [
        item
        for item in files
        if isinstance(item, dict) and item.get("path") == CHECKPOINT_MEMBER
    ]
    if len(matches) != 1:
        raise ValueError(f"Provenance must record exactly one {CHECKPOINT_MEMBER}")
    entry = matches[0]
    expected_hash = entry.get("sha256")
    expected_size = entry.get("size_bytes")
    if (
        not isinstance(expected_hash, str)
        or len(expected_hash) != 64
        or any(char not in "0123456789abcdef" for char in expected_hash.lower())
        or type(expected_size) is not int
        or expected_size <= 0
    ):
        raise ValueError("Checkpoint provenance hash or size is invalid")
    return expected_hash.lower(), expected_size


def _hash_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _verify_checkpoint_digest(
    actual_hash: str,
    actual_size: int,
    expected_hash: str,
    expected_size: int,
    spec: ExperimentSpec,
) -> None:
    if actual_size != expected_size:
        raise CheckpointIntegrityError(
            f"Checkpoint size mismatch for {spec.experiment_id}: "
            f"{actual_size} != {expected_size}"
        )
    if actual_hash != expected_hash:
        raise CheckpointIntegrityError(
            f"Checkpoint SHA-256 mismatch for {spec.experiment_id}: "
            f"{actual_hash} != {expected_hash}"
        )


def extract_verified_checkpoint(
    artifact: CheckpointArtifact,
    destination: Path,
) -> Path:
    """Resolve a checkpoint after rechecking; copy archive members if needed."""
    destination = Path(destination)
    if artifact.archive_path is None:
        if artifact.checkpoint_path is None:
            raise ValueError(
                f"Extracted checkpoint path is missing for {artifact.experiment_id}"
            )
        actual_hash, actual_size = _hash_file(artifact.checkpoint_path)
        if (
            actual_hash != artifact.checkpoint_sha256
            or actual_size != artifact.checkpoint_size_bytes
        ):
            raise CheckpointIntegrityError(
                f"Checkpoint changed after verification for {artifact.experiment_id}"
            )
        return artifact.checkpoint_path

    digest = hashlib.sha256()
    size = 0
    try:
        with zipfile.ZipFile(artifact.archive_path) as archive:
            with archive.open(CHECKPOINT_MEMBER) as source:
                with destination.open("xb") as output:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(chunk)
                        size += len(chunk)
                        output.write(chunk)
    except OSError:
        destination.unlink(missing_ok=True)
        raise
    except zipfile.BadZipFile:
        destination.unlink(missing_ok=True)
        raise
    if (
        digest.hexdigest() != artifact.checkpoint_sha256
        or size != artifact.checkpoint_size_bytes
    ):
        destination.unlink(missing_ok=True)
        raise ValueError(
            f"Extracted checkpoint does not match provenance for "
            f"{artifact.experiment_id}"
        )
    return destination


def inspect_effective_config(
    archive_path: Path,
    spec: ExperimentSpec,
) -> dict[str, Any]:
    """Read the run's effective config and verify its condition identifiers."""
    with zipfile.ZipFile(archive_path) as archive:
        if archive.namelist().count("effective_config.json") != 1:
            raise ValueError(f"{archive_path} must contain one effective_config.json")
        effective = json.loads(archive.read("effective_config.json"))
    if not isinstance(effective, dict):
        raise ValueError("Effective config must be a JSON object")
    if effective.get("experiment_id") != spec.experiment_id:
        raise ValueError("Effective config experiment ID does not match archive")
    if effective.get("architecture") != spec.architecture:
        raise ValueError("Effective config architecture does not match experiment")
    if effective.get("horizontal_flip_enabled") is not spec.horizontal_flip_enabled:
        raise ValueError("Effective config flip condition does not match experiment")
    return effective


def inspect_required_environment(torch: Any, torchvision: Any) -> dict[str, Any]:
    """Return exact compatibility facts and mismatches for the Kaggle runtime."""
    cuda_available = bool(torch.cuda.is_available())
    cuda_version = torch.version.cuda
    device_name = torch.cuda.get_device_name(0) if cuda_available else None
    actual = {
        "python": ".".join(str(part) for part in sys.version_info[:3]),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "cuda": cuda_version,
        "cuda_available": cuda_available,
        "cuda_device": device_name,
    }
    expected = {
        "python": "3.13.16",
        "torch": "2.11.0+cu130",
        "torchvision": "0.26.0+cu130",
        "cuda": "13.0",
        "cuda_available": True,
        "cuda_device": "Tesla T4",
    }
    mismatches = [
        f"{key}: expected {expected[key]!r}, got {actual[key]!r}"
        for key in expected
        if actual[key] != expected[key]
    ]
    return {"actual": actual, "expected": expected, "mismatches": mismatches}


def write_json_new(path: Path, payload: dict[str, Any]) -> None:
    """Write a report without replacing any pre-existing artifact."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with destination.open("x", encoding="utf-8", newline="\n") as output:
            json.dump(payload, output, indent=2, allow_nan=False)
            output.write("\n")
    except FileExistsError:
        raise FileExistsError(
            f"Refusing to overwrite report: {destination}"
        ) from None
