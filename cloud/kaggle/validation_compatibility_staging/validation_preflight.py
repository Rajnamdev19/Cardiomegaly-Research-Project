"""Metadata-only readiness check for the separately gated validation workflow."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

DATASETS_ROOT = Path("/kaggle/input/datasets")
OWNER = "rajnamdev19"
SOURCE_DATASET = "cardiomegaly-research-source"
EXPERIMENTS_DATASET = "cardiomegaly-validation-checkpoints"
DEVELOPMENT_DATASET = "cardiomegaly-development-data"
STAGING_DATASET = "cardiomegaly-validation-compatibility-staging"

SOURCE_PACKAGE = DATASETS_ROOT / OWNER / SOURCE_DATASET / "source_package"
EXPERIMENTS_ROOT = DATASETS_ROOT / OWNER / EXPERIMENTS_DATASET / "experiment_exports"
DEVELOPMENT_ROOT = DATASETS_ROOT / OWNER / DEVELOPMENT_DATASET / "development_dataset"
STAGING_ROOT = DATASETS_ROOT / OWNER / STAGING_DATASET
SPLIT_MANIFEST = DEVELOPMENT_ROOT / "metadata" / "split_manifest.csv"
IMAGE_INTEGRITY_MANIFEST = (
    DEVELOPMENT_ROOT / "metadata" / "image_integrity_manifest.csv"
)
DEVELOPMENT_PACKAGE_MANIFEST = (
    DEVELOPMENT_ROOT / "metadata" / "dataset_package_manifest.json"
)
COMPATIBILITY_REPORT = Path("/kaggle/working/validation_checkpoint_compatibility.json")

EXPECTED_SOURCE_MANIFEST_SHA256 = (
    "60aae9e07cfd75a42bf6d176dc111735a50ee85a41dea3fe8492389a11550423"
)
EXPECTED_SPLIT_MANIFEST_SHA256 = (
    "12f2eca66411719680e6da0659a36e45e9def46cdf9e683e3d0f3e7cc70fb59a"
)
EXPECTED_IMAGE_MANIFEST_SHA256 = (
    "06d27664abba6e1de274851deca9b263cf5836aecca434f112205607dd70d7d8"
)
EXPECTED_PARTITION_COUNTS = {"train": 3994, "validation": 444}
EXPECTED_VALIDATION_LABEL_COUNTS = {"false": 222, "true": 222}
EXPECTED_EXPERIMENTS = (
    ("resnet18_no_flip_84379f5ec71e", "resnet18", False),
    ("resnet18_horizontal_flip_06a436565256", "resnet18", True),
    ("efficientnet_b0_no_flip_172a343a928e", "efficientnet_b0", False),
    ("efficientnet_b0_horizontal_flip_6a975bd7d674", "efficientnet_b0", True),
    ("mobilenet_v2_no_flip_42c7dd238088", "mobilenet_v2", False),
    ("mobilenet_v2_horizontal_flip_98e1f9823674", "mobilenet_v2", True),
)
REQUIRED_EXPERIMENT_METADATA = (
    "artifact_provenance.json",
    "experiment_summary.json",
    "effective_config.json",
    "environment.json",
)
REQUIRED_EXPERIMENT_FILES = (*REQUIRED_EXPERIMENT_METADATA, "best_overall.pth")


class PreflightError(ValueError):
    """Raised when an expected preflight condition is not met."""


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Check Kaggle validation-inference readiness using metadata only. "
            "This command does not run or authorize inference."
        )
    )
    return parser.parse_args()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_environment() -> dict[str, Any]:
    try:
        import torch
        import torchvision
    except ImportError as error:
        raise PreflightError(f"PyTorch runtime imports failed: {error}") from error

    cuda_available = bool(torch.cuda.is_available())
    actual = {
        "python": ".".join(str(part) for part in sys.version_info[:3]),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "cuda": torch.version.cuda,
        "cuda_available": cuda_available,
        "gpu": torch.cuda.get_device_name(0) if cuda_available else None,
    }
    expected = {
        "python": "3.13.16",
        "torch": "2.11.0+cu130",
        "torchvision": "0.26.0+cu130",
        "cuda": "13.0",
        "cuda_available": True,
        "gpu": "Tesla T4",
    }
    mismatches = {
        name: {"expected": value, "actual": actual[name]}
        for name, value in expected.items()
        if actual[name] != value
    }
    if mismatches:
        raise PreflightError(f"Kaggle runtime mismatch: {mismatches}")
    return actual


def _check_mounts() -> dict[str, str]:
    expected_datasets = {
        SOURCE_DATASET,
        EXPERIMENTS_DATASET,
        DEVELOPMENT_DATASET,
        STAGING_DATASET,
    }
    owner_root = DATASETS_ROOT / OWNER
    if not DATASETS_ROOT.is_dir() or not owner_root.is_dir():
        raise PreflightError(
            f"Expected Kaggle dataset mount root is missing: {owner_root}"
        )

    try:
        owners = {entry.name for entry in os.scandir(DATASETS_ROOT)}
        mounted_datasets = {entry.name for entry in os.scandir(owner_root)}
    except OSError as error:
        raise PreflightError(
            f"Cannot enumerate Kaggle dataset mount names: {error}"
        ) from error
    if owners != {OWNER}:
        raise PreflightError(
            "Unexpected dataset mount owner(s); expected only "
            f"{OWNER!r}, found {sorted(owners)}"
        )
    if mounted_datasets != expected_datasets:
        raise PreflightError(
            "Attached datasets differ from the approved four-dataset set; "
            f"found {sorted(mounted_datasets)}"
        )

    expected_paths = {
        "source_package": SOURCE_PACKAGE,
        "experiment_exports": EXPERIMENTS_ROOT,
        "development_dataset": DEVELOPMENT_ROOT,
        "staging_dataset": STAGING_ROOT,
    }
    for label, path in expected_paths.items():
        if not path.is_dir():
            raise PreflightError(f"Missing {label} mount path: {path}")
    inference_script = STAGING_ROOT / "validation_inference.py"
    if not inference_script.is_file():
        raise PreflightError(
            "validation_inference.py must be mounted directly at staging "
            f"dataset root: {inference_script}"
        )
    for name in (
        "_validation_common.py",
        "validation_checkpoint_compatibility.py",
        "validation_preflight.py",
        "SHA256SUMS.txt",
    ):
        if not (STAGING_ROOT / name).is_file():
            raise PreflightError(f"Missing staging-root file: {STAGING_ROOT / name}")
    return {
        "mount_paths": {name: str(path) for name, path in expected_paths.items()},
        "attached_dataset_names": sorted(mounted_datasets),
        "held_out_test_dataset_attached": False,
        "held_out_test_dataset_required": False,
    }


def _check_source_package() -> dict[str, Any]:
    root = SOURCE_PACKAGE.resolve(strict=True)
    manifest_path = root / "source_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    if manifest_hash != EXPECTED_SOURCE_MANIFEST_SHA256:
        raise PreflightError(f"Source manifest SHA-256 mismatch: {manifest_hash}")
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
        raise PreflightError("Source manifest must contain a files list")

    expected_paths: set[str] = set()
    for entry in manifest["files"]:
        if not isinstance(entry, dict):
            raise PreflightError("Source manifest entries must be JSON objects")
        relative = entry.get("path")
        expected_hash = entry.get("sha256")
        expected_size = entry.get("size_bytes")
        if (
            not isinstance(relative, str)
            or not relative
            or not isinstance(expected_hash, str)
            or len(expected_hash) != 64
            or type(expected_size) is not int
        ):
            raise PreflightError("Source manifest contains an invalid file entry")
        relative_path = PurePosixPath(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise PreflightError(f"Unsafe source manifest path: {relative}")
        source_path = (root / Path(*relative_path.parts)).resolve(strict=True)
        if not source_path.is_relative_to(root) or not source_path.is_file():
            raise PreflightError(
                f"Source file escapes package or is missing: {relative}"
            )
        if source_path.stat().st_size != expected_size:
            raise PreflightError(f"Source file size differs from manifest: {relative}")
        if _sha256_file(source_path) != expected_hash:
            raise PreflightError(f"Source file hash differs from manifest: {relative}")
        expected_paths.add(relative_path.as_posix())

    actual_paths = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and path.name != "source_manifest.json"
        and "__pycache__" not in path.relative_to(root).parts
        and path.suffix not in {".pyc", ".pyo"}
    }
    if actual_paths != expected_paths:
        raise PreflightError(
            "Source package inventory differs from manifest: "
            f"missing={sorted(expected_paths - actual_paths)}, "
            f"extra={sorted(actual_paths - expected_paths)}"
        )
    return {"manifest_sha256": manifest_hash, "file_count": len(expected_paths)}


def _check_development_manifests() -> dict[str, Any]:
    split_hash = _sha256_file(SPLIT_MANIFEST)
    if split_hash != EXPECTED_SPLIT_MANIFEST_SHA256:
        raise PreflightError(f"Split-manifest SHA-256 mismatch: {split_hash}")
    image_hash = _sha256_file(IMAGE_INTEGRITY_MANIFEST)
    if image_hash != EXPECTED_IMAGE_MANIFEST_SHA256:
        raise PreflightError(f"Image-integrity-manifest SHA-256 mismatch: {image_hash}")

    package_manifest = json.loads(
        DEVELOPMENT_PACKAGE_MANIFEST.read_text(encoding="utf-8")
    )
    if (
        not isinstance(package_manifest, dict)
        or package_manifest.get("role") != "development_only"
        or package_manifest.get("split_manifest_sha256")
        != EXPECTED_SPLIT_MANIFEST_SHA256
        or package_manifest.get("image_manifest_sha256")
        != EXPECTED_IMAGE_MANIFEST_SHA256
    ):
        raise PreflightError("Development package identity/manifest hashes differ")

    with SPLIT_MANIFEST.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        headers = next(reader, None)
        if not headers:
            raise PreflightError("Split manifest is empty")
        try:
            partition_index = headers.index("final_partition")
            label_index = headers.index("directory_label")
        except ValueError as error:
            raise PreflightError("Split manifest lacks required columns") from error

        partition_counts = {"train": 0, "validation": 0}
        validation_labels = {"false": 0, "true": 0}
        for row in reader:
            if len(row) <= max(partition_index, label_index):
                raise PreflightError("Split manifest contains a malformed row")
            partition = row[partition_index]
            if partition == "test":
                continue
            if partition not in partition_counts:
                raise PreflightError(f"Unexpected development partition: {partition!r}")
            partition_counts[partition] += 1
            if partition == "validation":
                label = row[label_index]
                if label not in validation_labels:
                    raise PreflightError(f"Unexpected validation label: {label!r}")
                validation_labels[label] += 1
    if partition_counts != EXPECTED_PARTITION_COUNTS:
        raise PreflightError(f"Development partition counts differ: {partition_counts}")
    if validation_labels != EXPECTED_VALIDATION_LABEL_COUNTS:
        raise PreflightError(f"Validation label counts differ: {validation_labels}")
    return {
        "split_manifest_sha256": split_hash,
        "image_integrity_manifest_sha256": image_hash,
        "development_partition_counts": partition_counts,
        "validation_label_counts": validation_labels,
    }


def _check_experiments() -> dict[str, Any]:
    verified: list[str] = []
    for experiment_id, _architecture, _flip in EXPECTED_EXPERIMENTS:
        experiment_dir = EXPERIMENTS_ROOT / experiment_id
        if not experiment_dir.is_dir():
            raise PreflightError(f"Missing experiment directory: {experiment_dir}")
        for filename in REQUIRED_EXPERIMENT_FILES:
            if not (experiment_dir / filename).is_file():
                raise PreflightError(
                    f"Missing required experiment file: {experiment_dir / filename}"
                )
        verified.append(experiment_id)
    return {
        "experiment_ids": verified,
        "required_files": list(REQUIRED_EXPERIMENT_FILES),
        "checkpoint_bytes_read": False,
    }


def _check_compatibility_report() -> dict[str, Any]:
    report = json.loads(COMPATIBILITY_REPORT.read_text(encoding="utf-8"))
    if (
        not isinstance(report, dict)
        or report.get("report_type") != "checkpoint_compatibility_only"
        or report.get("overall_status") != "PASS"
        or report.get("inference_performed") is not False
        or report.get("training_performed") is not False
    ):
        raise PreflightError("Compatibility report is not a load-only PASS report")
    runs = report.get("runs")
    if not isinstance(runs, list) or len(runs) != len(EXPECTED_EXPERIMENTS):
        raise PreflightError("Compatibility report does not contain six runs")
    indexed: dict[str, dict[str, Any]] = {}
    for run in runs:
        if not isinstance(run, dict):
            raise PreflightError("Compatibility report contains an invalid run")
        experiment_id = run.get("experiment_id")
        if not isinstance(experiment_id, str) or experiment_id in indexed:
            raise PreflightError("Compatibility report has missing/duplicate IDs")
        indexed[experiment_id] = run
    expected_ids = {item[0] for item in EXPECTED_EXPERIMENTS}
    if set(indexed) != expected_ids:
        raise PreflightError("Compatibility report experiment IDs differ")

    for experiment_id, architecture, flip in EXPECTED_EXPERIMENTS:
        run = indexed[experiment_id]
        if (
            run.get("status") != "PASS"
            or run.get("architecture") != architecture
            or run.get("horizontal_flip_enabled") is not flip
        ):
            raise PreflightError(
                f"Compatibility report run is not PASS: {experiment_id}"
            )
        checks = run.get("checks")
        if not isinstance(checks, dict):
            raise PreflightError(f"Compatibility checks are missing: {experiment_id}")
        for name in (
            "archive_provenance_and_checkpoint_sha256",
            "checkpoint_architecture_metadata",
            "classifier_head",
            "strict_state_dict_load",
        ):
            result = checks.get(name)
            if not isinstance(result, dict) or result.get("status") != "PASS":
                raise PreflightError(
                    f"Compatibility check {name} is not PASS: {experiment_id}"
                )
        forward = checks.get("forward_pass")
        if (
            not isinstance(forward, dict)
            or forward.get("status") != "PROHIBITED_NOT_RUN"
        ):
            raise PreflightError(
                f"Compatibility report does not prove load-only run: {experiment_id}"
            )
        checkpoint_hash = run.get("checkpoint_sha256")
        if (
            not isinstance(checkpoint_hash, str)
            or len(checkpoint_hash) != 64
            or any(char not in "0123456789abcdef" for char in checkpoint_hash.lower())
        ):
            raise PreflightError(f"Invalid report checkpoint hash: {experiment_id}")
    return {"overall_status": "PASS", "experiment_ids": sorted(indexed)}


def _run_check(
    name: str,
    function: Callable[[], dict[str, Any]],
    checks: dict[str, dict[str, Any]],
) -> None:
    try:
        checks[name] = {"status": "PASS", "details": function()}
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        json.JSONDecodeError,
    ) as error:
        checks[name] = {
            "status": "BLOCKED",
            "error": f"{type(error).__name__}: {error}",
        }


def main() -> int:
    _arguments()
    checks: dict[str, dict[str, Any]] = {}
    _run_check("environment", _check_environment, checks)
    _run_check("dataset_mounts_and_staging_layout", _check_mounts, checks)
    _run_check("source_package_integrity", _check_source_package, checks)
    _run_check("development_manifests_and_counts", _check_development_manifests, checks)
    _run_check("experiment_metadata_files", _check_experiments, checks)
    _run_check("compatibility_report", _check_compatibility_report, checks)
    all_passed = all(check["status"] == "PASS" for check in checks.values())
    result = {
        "report_type": "validation_inference_preflight",
        "status": "PASS" if all_passed else "BLOCKED",
        "inference_authorized": False,
        "inference_performed": False,
        "training_performed": False,
        "image_contents_accessed": False,
        "held_out_test_images_accessed": False,
        "held_out_test_dataset_required": False,
        "held_out_test_mount_policy": (
            "Only the four named Kaggle datasets are accepted; any additional "
            "dataset mount blocks preflight. Mount checking inspects directory "
            "names only."
        ),
        "checks": checks,
    }
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
