"""Hash and strictly load the six checkpoints without running inference."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from _validation_common import (
    EXPERIMENTS,
    CheckpointArtifact,
    CheckpointIntegrityError,
    ExperimentSpec,
    extract_verified_checkpoint,
    inspect_checkpoint_archive,
    inspect_experiment_directory,
    inspect_required_environment,
    verify_source_package,
    write_json_new,
)


_CHECK_FAILURES = (
    EOFError,
    KeyError,
    OSError,
    pickle.UnpicklingError,
    RuntimeError,
    TypeError,
    ValueError,
    zipfile.BadZipFile,
)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify checkpoint hashes and strict architecture/state-dict "
            "compatibility only; this command never performs a forward pass."
        )
    )
    parser.add_argument("--source-package", type=Path, required=True)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--archives-dir",
        type=Path,
        help="Directory containing the six original ZIP archives.",
    )
    source_group.add_argument(
        "--experiments-dir",
        type=Path,
        help="Directory containing the six extracted experiment folders.",
    )
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def _failed_run(
    spec: ExperimentSpec,
    error: str,
    *,
    hash_verified: bool = False,
    integrity_failed: bool = False,
) -> dict[str, Any]:
    return {
        "experiment_id": spec.experiment_id,
        "architecture": spec.architecture,
        "horizontal_flip_enabled": spec.horizontal_flip_enabled,
        "status": "FAILED",
        "checks": {
            "archive_provenance_and_checkpoint_sha256": {
                "status": (
                    "PASS"
                    if hash_verified
                    else "FAILED"
                    if integrity_failed
                    else "NOT_VERIFIED"
                ),
                "detail": error,
            },
            "experiment_metadata_consistency": {"status": "NOT_VERIFIED"},
            "checkpoint_load": {"status": "NOT_RUN"},
            "checkpoint_architecture_metadata": {"status": "NOT_RUN"},
            "classifier_head": {"status": "NOT_RUN"},
            "strict_state_dict_load": {"status": "NOT_RUN"},
            "forward_pass": {"status": "PROHIBITED_NOT_RUN"},
        },
    }


def _verify_one(
    spec: ExperimentSpec,
    artifact: CheckpointArtifact,
    source_package: Path,
) -> dict[str, Any]:
    from torch import nn

    source_path = (source_package / "src").resolve()
    if not source_path.is_dir():
        raise FileNotFoundError(
            f"Source package src directory not found: {source_path}"
        )
    sys.path.insert(0, str(source_path))

    from cardiomegaly.models.factory import create_model
    from cardiomegaly.training.checkpoint import CheckpointManager

    checks: dict[str, Any] = {
        "archive_provenance_and_checkpoint_sha256": {
            "status": "PASS",
            "sha256": artifact.checkpoint_sha256,
            "size_bytes": artifact.checkpoint_size_bytes,
            "artifact_source": (
                "extracted_directory"
                if artifact.archive_path is None
                else "zip_archive"
            ),
        }
    }
    checks["experiment_metadata_consistency"] = artifact.metadata
    with tempfile.TemporaryDirectory(prefix="cardiomegaly-checkpoint-check-") as temp:
        checkpoint_path = extract_verified_checkpoint(
            artifact, Path(temp) / "best_overall.pth"
        )
        try:
            payload = CheckpointManager().load(checkpoint_path, map_location="cpu")
        except _CHECK_FAILURES as error:
            checks["checkpoint_load"] = {
                "status": "FAILED",
                "detail": f"{type(error).__name__}: {error}",
            }
            return {
                "experiment_id": spec.experiment_id,
                "architecture": spec.architecture,
                "horizontal_flip_enabled": spec.horizontal_flip_enabled,
                "checkpoint_sha256": artifact.checkpoint_sha256,
                "status": "FAILED",
                "checks": checks,
            }
        checks["checkpoint_load"] = {"status": "PASS"}
        metadata_architecture = payload.get("architecture")
        metadata_valid = (
            metadata_architecture == spec.architecture
            and payload.get("experiment_id") == spec.experiment_id
            and payload.get("horizontal_flip_enabled")
            is spec.horizontal_flip_enabled
        )
        checks["checkpoint_architecture_metadata"] = {
            "status": "PASS" if metadata_valid else "FAILED",
            "expected": spec.architecture,
            "actual": metadata_architecture,
            "experiment_id": payload.get("experiment_id"),
            "horizontal_flip_enabled": payload.get("horizontal_flip_enabled"),
        }
        if not metadata_valid:
            checks["checkpoint_architecture_metadata"]["detail"] = (
                "Checkpoint architecture, experiment ID, or flip condition "
                "does not match the archive"
            )
            return {
                "experiment_id": spec.experiment_id,
                "architecture": spec.architecture,
                "horizontal_flip_enabled": spec.horizontal_flip_enabled,
                "checkpoint_sha256": artifact.checkpoint_sha256,
                "status": "FAILED",
                "checks": checks,
            }

        try:
            model = create_model(spec.architecture, pretrained=False, device="cpu")
        except _CHECK_FAILURES as error:
            checks["classifier_head"] = {
                "status": "FAILED",
                "detail": f"Model factory failed: {type(error).__name__}: {error}",
            }
            return {
                "experiment_id": spec.experiment_id,
                "architecture": spec.architecture,
                "horizontal_flip_enabled": spec.horizontal_flip_enabled,
                "checkpoint_sha256": artifact.checkpoint_sha256,
                "status": "FAILED",
                "checks": checks,
            }
        classifier = model.classifier
        head_valid = isinstance(classifier, nn.Linear) and classifier.out_features == 1
        checks["classifier_head"] = {
            "status": "PASS" if head_valid else "FAILED",
            "architecture": model.architecture,
            "classifier_type": type(classifier).__name__,
            "in_features": getattr(classifier, "in_features", None),
            "out_features": getattr(classifier, "out_features", None),
            "weight_shape": (
                list(classifier.weight.shape)
                if isinstance(classifier, nn.Linear)
                else None
            ),
            "expected_out_features": 1,
        }
        if model.architecture != spec.architecture or not head_valid:
            checks["classifier_head"]["status"] = "FAILED"
            checks["classifier_head"]["detail"] = (
                "Constructed architecture or one-logit head mismatch"
            )
            return {
                "experiment_id": spec.experiment_id,
                "architecture": spec.architecture,
                "horizontal_flip_enabled": spec.horizontal_flip_enabled,
                "checkpoint_sha256": artifact.checkpoint_sha256,
                "status": "FAILED",
                "checks": checks,
            }

        state_dict = payload.get("model_state_dict")
        if not isinstance(state_dict, dict):
            checks["strict_state_dict_load"] = {
                "status": "FAILED",
                "strict": True,
                "detail": "Checkpoint model_state_dict is missing or invalid",
            }
            return {
                "experiment_id": spec.experiment_id,
                "architecture": spec.architecture,
                "horizontal_flip_enabled": spec.horizontal_flip_enabled,
                "checkpoint_sha256": artifact.checkpoint_sha256,
                "status": "FAILED",
                "checks": checks,
            }
        try:
            incompatible = model.load_state_dict(state_dict, strict=True)
        except (RuntimeError, TypeError, ValueError) as error:
            checks["strict_state_dict_load"] = {
                "status": "FAILED",
                "strict": True,
                "detail": f"{type(error).__name__}: {error}",
            }
            return {
                "experiment_id": spec.experiment_id,
                "architecture": spec.architecture,
                "horizontal_flip_enabled": spec.horizontal_flip_enabled,
                "checkpoint_sha256": artifact.checkpoint_sha256,
                "status": "FAILED",
                "checks": checks,
            }
        strict_ok = not incompatible.missing_keys and not incompatible.unexpected_keys
        checks["strict_state_dict_load"] = {
            "status": "PASS" if strict_ok else "FAILED",
            "strict": True,
            "missing_keys": list(incompatible.missing_keys),
            "unexpected_keys": list(incompatible.unexpected_keys),
        }
        if not strict_ok:
            checks["strict_state_dict_load"]["status"] = "FAILED"
            return {
                "experiment_id": spec.experiment_id,
                "architecture": spec.architecture,
                "horizontal_flip_enabled": spec.horizontal_flip_enabled,
                "checkpoint_sha256": artifact.checkpoint_sha256,
                "status": "FAILED",
                "checks": checks,
            }
        checks["forward_pass"] = {"status": "PROHIBITED_NOT_RUN"}
    return {
        "experiment_id": spec.experiment_id,
        "architecture": spec.architecture,
        "horizontal_flip_enabled": spec.horizontal_flip_enabled,
        "checkpoint_sha256": artifact.checkpoint_sha256,
        "status": "PASS",
        "checks": checks,
    }


def main() -> int:
    args = _arguments()
    sys.dont_write_bytecode = True
    source_package_check = verify_source_package(args.source_package)
    import torch
    import torchvision

    environment = inspect_required_environment(torch, torchvision)
    run_results: list[dict[str, Any]] = []
    artifacts: dict[str, CheckpointArtifact] = {}
    for spec in EXPERIMENTS:
        try:
            if args.experiments_dir is not None:
                artifact = inspect_experiment_directory(args.experiments_dir, spec)
            else:
                assert args.archives_dir is not None
                archive_path = args.archives_dir / spec.archive_name
                artifact = inspect_checkpoint_archive(archive_path, spec)
            artifacts[spec.experiment_id] = artifact
        except (OSError, ValueError, zipfile.BadZipFile, json.JSONDecodeError) as error:
            run_results.append(
                _failed_run(
                    spec,
                    f"{type(error).__name__}: {error}",
                    integrity_failed=isinstance(error, CheckpointIntegrityError),
                )
            )
            continue
        if environment["mismatches"]:
            run_results.append(
                {
                    "experiment_id": spec.experiment_id,
                    "architecture": spec.architecture,
                    "horizontal_flip_enabled": spec.horizontal_flip_enabled,
                    "checkpoint_sha256": artifact.checkpoint_sha256,
                    "status": "NOT_RUN_ENVIRONMENT_MISMATCH",
                    "checks": {
                        "archive_provenance_and_checkpoint_sha256": {
                            "status": "PASS",
                            "sha256": artifact.checkpoint_sha256,
                            "size_bytes": artifact.checkpoint_size_bytes,
                            "artifact_source": (
                                "extracted_directory"
                                if artifact.archive_path is None
                                else "zip_archive"
                            ),
                        },
                        "experiment_metadata_consistency": artifact.metadata,
                        "checkpoint_load": {"status": "NOT_RUN"},
                        "checkpoint_architecture_metadata": {"status": "NOT_RUN"},
                        "classifier_head": {"status": "NOT_RUN"},
                        "strict_state_dict_load": {"status": "NOT_RUN"},
                        "forward_pass": {"status": "PROHIBITED_NOT_RUN"},
                    },
                }
            )
            continue
        try:
            run_results.append(_verify_one(spec, artifact, args.source_package))
        except _CHECK_FAILURES as error:
            run_results.append(
                _failed_run(
                    spec,
                    f"{type(error).__name__}: {error}",
                    hash_verified=True,
                )
            )

    all_passed = (
        not environment["mismatches"]
        and len(run_results) == len(EXPERIMENTS)
        and all(run["status"] == "PASS" for run in run_results)
    )
    report = {
        "report_type": "checkpoint_compatibility_only",
        "overall_status": "PASS" if all_passed else "BLOCKED",
        "source_package": source_package_check,
        "environment": environment,
        "inference_performed": False,
        "training_performed": False,
        "runs": run_results,
    }
    write_json_new(args.report, report)
    print(json.dumps(report, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
