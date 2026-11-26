"""Validation-only prediction export gated on checkpoint compatibility."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import tempfile
import tomllib
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

from _validation_common import (
    EXPERIMENTS,
    CheckpointArtifact,
    ExperimentSpec,
    extract_verified_checkpoint,
    inspect_experiment_directory,
    inspect_required_environment,
    verify_source_package,
)

DEVELOPMENT_PACKAGE_ROOT = Path(
    "/kaggle/input/datasets/rajnamdev19/"
    "cardiomegaly-development-data/development_dataset"
)
SPLIT_MANIFEST = DEVELOPMENT_PACKAGE_ROOT / "metadata" / "split_manifest.csv"
IMAGE_INTEGRITY_MANIFEST = (
    DEVELOPMENT_PACKAGE_ROOT / "metadata" / "image_integrity_manifest.csv"
)
DATASET_PACKAGE_MANIFEST = (
    DEVELOPMENT_PACKAGE_ROOT / "metadata" / "dataset_package_manifest.json"
)
EXPECTED_SPLIT_MANIFEST_SHA256 = (
    "12f2eca66411719680e6da0659a36e45e9def46cdf9e683e3d0f3e7cc70fb59a"
)
EXPECTED_IMAGE_MANIFEST_SHA256 = (
    "06d27664abba6e1de274851deca9b263cf5836aecca434f112205607dd70d7d8"
)
EXPECTED_COUNTS = {"train": 3994, "validation": 444}
EXPECTED_VALIDATION_LABEL_COUNTS = {"false": 222, "true": 222}


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export predictions for the validation partition only."
    )
    parser.add_argument("--source-package", type=Path, required=True)
    parser.add_argument("--experiments-dir", type=Path, required=True)
    parser.add_argument("--compatibility-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--confirm-phase-a-pass",
        action="store_true",
        help="Required assertion that every non-compatibility Phase A gate passed.",
    )
    parser.add_argument(
        "--authorize-validation-inference",
        action="store_true",
        help="Required explicit confirmation; inference reads validation images.",
    )
    return parser.parse_args()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_experiment_tree(experiments_dir: Path, spec: ExperimentSpec) -> None:
    root = Path(experiments_dir).resolve(strict=True)
    experiment_dir = (root / spec.experiment_id).resolve(strict=True)
    if not experiment_dir.is_relative_to(root):
        raise ValueError(
            f"Experiment directory escapes input root: {spec.experiment_id}"
        )
    for name in (
        "artifact_provenance.json",
        "experiment_summary.json",
        "effective_config.json",
        "environment.json",
        "best_overall.pth",
    ):
        path = experiment_dir / name
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(experiment_dir) or not resolved.is_file():
            raise ValueError(
                f"Experiment file is missing or escapes its directory: {name}"
            )


def _verify_development_samples() -> tuple[Path, list[dict[str, Any]], dict[str, str]]:
    root = DEVELOPMENT_PACKAGE_ROOT.resolve(strict=True)
    if root != DEVELOPMENT_PACKAGE_ROOT:
        raise ValueError("Development dataset root differs from the approved mount")

    for manifest_path in (
        DATASET_PACKAGE_MANIFEST,
        SPLIT_MANIFEST,
        IMAGE_INTEGRITY_MANIFEST,
    ):
        resolved = manifest_path.resolve(strict=True)
        if not resolved.is_relative_to(root) or not resolved.is_file():
            raise ValueError(
                f"Approved development manifest is missing: {manifest_path}"
            )

    split_hash = _sha256_file(SPLIT_MANIFEST)
    if split_hash != EXPECTED_SPLIT_MANIFEST_SHA256:
        raise ValueError("Approved split-manifest SHA-256 mismatch")
    image_manifest_hash = _sha256_file(IMAGE_INTEGRITY_MANIFEST)
    if image_manifest_hash != EXPECTED_IMAGE_MANIFEST_SHA256:
        raise ValueError("Approved image-integrity-manifest SHA-256 mismatch")

    try:
        package_metadata = json.loads(
            DATASET_PACKAGE_MANIFEST.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Cannot read development package identity: {error}"
        ) from error
    if (
        not isinstance(package_metadata, dict)
        or package_metadata.get("role") != "development_only"
        or package_metadata.get("split_manifest_sha256")
        != EXPECTED_SPLIT_MANIFEST_SHA256
        or package_metadata.get("image_manifest_sha256")
        != EXPECTED_IMAGE_MANIFEST_SHA256
    ):
        raise ValueError("Development package identity or manifest declarations differ")
    metadata_files = package_metadata.get("metadata_files")
    if not isinstance(metadata_files, list):
        raise ValueError("Development package metadata_files is missing")
    declared_metadata = {
        item.get("path"): item.get("sha256")
        for item in metadata_files
        if isinstance(item, dict)
    }
    if (
        declared_metadata.get("metadata/split_manifest.csv")
        != EXPECTED_SPLIT_MANIFEST_SHA256
        or declared_metadata.get("metadata/image_integrity_manifest.csv")
        != EXPECTED_IMAGE_MANIFEST_SHA256
    ):
        raise ValueError("Development package metadata index does not match")

    counts: Counter[str] = Counter()
    validation_labels: Counter[str] = Counter()
    records: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    seen_ids: set[str] = set()
    with SPLIT_MANIFEST.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {
            "relative_path",
            "directory_label",
            "final_partition",
            "original_partition",
        }
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Approved split manifest has an unexpected schema")
        for row in reader:
            partition = row.get("final_partition")
            if partition not in {"train", "validation", "test"}:
                raise ValueError("Split manifest contains an unknown partition")
            if partition == "test":
                continue
            counts[partition] += 1
            if row.get("original_partition") != "train":
                raise ValueError("Development records are not from supplied training")
            if partition == "train":
                continue

            relative_text = (row.get("relative_path") or "").strip()
            relative = PurePosixPath(relative_text)
            label = (row.get("directory_label") or "").strip()
            if (
                not relative_text
                or relative.is_absolute()
                or ".." in relative.parts
                or "\\" in relative_text
                or not relative.suffix
                or label not in {"true", "false"}
            ):
                raise ValueError("Validation record has an unsafe path or label")
            image_id = relative.with_suffix("").as_posix()
            if relative_text in seen_paths or image_id in seen_ids:
                raise ValueError("Validation paths or canonical IDs are duplicated")
            seen_paths.add(relative_text)
            seen_ids.add(image_id)
            validation_labels[label] += 1
            image_path = (root / Path(*relative.parts)).resolve(strict=True)
            if not image_path.is_relative_to(root) or not image_path.is_file():
                raise ValueError(
                    f"Validation image escapes or is missing: {relative_text}"
                )
            records.append(
                {
                    "image_id": image_id,
                    "relative_path": relative.as_posix(),
                    "directory_label": label,
                    "true_label": 1 if label == "true" else 0,
                    "path": image_path,
                }
            )

    if dict(counts) != EXPECTED_COUNTS:
        raise ValueError(f"Development split counts differ: {dict(counts)}")
    if (
        len(records) != 444
        or dict(validation_labels) != EXPECTED_VALIDATION_LABEL_COUNTS
    ):
        raise ValueError("Validation sample count or class balance differs")

    integrity_records: dict[str, dict[str, str]] = {}
    with IMAGE_INTEGRITY_MANIFEST.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {
            "relative_path",
            "file_sha256",
            "validation_status",
            "class_directory",
        }
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(
                "Approved image-integrity manifest has an unexpected schema"
            )
        for row in reader:
            relative_text = row.get("relative_path")
            if relative_text not in seen_paths:
                continue
            if relative_text in integrity_records:
                raise ValueError("Validation path is duplicated in image manifest")
            integrity_records[relative_text] = row
    if set(integrity_records) != seen_paths:
        raise ValueError("Image-integrity manifest omits validation records")

    packaged_images = package_metadata.get("images")
    if not isinstance(packaged_images, list):
        raise ValueError("Development package image inventory is missing")
    packaged_validation: dict[str, dict[str, Any]] = {}
    for item in packaged_images:
        if not isinstance(item, dict):
            raise ValueError("Development package image inventory is malformed")
        relative_text = item.get("path")
        if relative_text not in seen_paths:
            continue
        if relative_text in packaged_validation:
            raise ValueError("Validation path is duplicated in package inventory")
        packaged_validation[relative_text] = item
    if set(packaged_validation) != seen_paths:
        raise ValueError("Development package inventory omits validation records")

    for record in records:
        relative_text = record["relative_path"]
        integrity = integrity_records[relative_text]
        packaged = packaged_validation[relative_text]
        if (
            integrity["validation_status"] != "valid"
            or integrity["class_directory"] != record["directory_label"]
            or packaged.get("sha256") != integrity["file_sha256"]
        ):
            raise ValueError(f"Validation image metadata differs: {relative_text}")
        actual_hash = _sha256_file(record["path"])
        if actual_hash != integrity["file_sha256"]:
            raise ValueError(f"Validation image SHA-256 mismatch: {relative_text}")
        if packaged.get("size_bytes") != record["path"].stat().st_size:
            raise ValueError(f"Validation image size mismatch: {relative_text}")

    return (
        root,
        records,
        {
            "split_manifest_sha256": split_hash,
            "image_integrity_manifest_sha256": image_manifest_hash,
        },
    )


def _normalized_configuration(
    configuration: dict[str, Any],
    *,
    root: Path,
    split_manifest: Path,
    image_manifest: Path,
) -> dict[str, Any]:
    normalized = json.loads(json.dumps(configuration))
    data = normalized.get("data")
    if not isinstance(data, dict):
        raise ValueError("Configuration has no data section")
    allowed_paths = {
        "root": {"../cardiomegaly_set", root.as_posix()},
        "split_manifest": {
            "../data/manifests/split_manifest.csv",
            split_manifest.as_posix(),
        },
        "dataset_manifest": {
            "../results/data_audit/milestone2-final/image_manifest.csv",
            image_manifest.as_posix(),
        },
    }
    for key, allowed in allowed_paths.items():
        if data.get(key) not in allowed:
            raise ValueError(f"Unapproved runtime configuration path: data.{key}")
        data[key] = f"<approved-development:{key}>"
    return normalized


def _verify_effective_configurations(
    source_package: Path,
    effective_configs: dict[str, dict[str, Any]],
    root: Path,
) -> tuple[str, dict[str, str]]:
    config_path = (source_package / "configs" / "experiment.toml").resolve(strict=True)
    with config_path.open("rb") as source:
        raw_config = tomllib.load(source)
    expected_configuration = _normalized_configuration(
        raw_config,
        root=root,
        split_manifest=SPLIT_MANIFEST,
        image_manifest=IMAGE_INTEGRITY_MANIFEST,
    )
    if raw_config.get("data", {}).get("image_size") != [128, 128]:
        raise ValueError("Configuration input size is not the approved 128x128")
    preprocessing = raw_config.get("preprocessing", {})
    if (
        preprocessing.get("input_channels") != 3
        or preprocessing.get("normalization") != "imagenet"
        or preprocessing.get("mean") != [0.485, 0.456, 0.406]
        or preprocessing.get("std") != [0.229, 0.224, 0.225]
    ):
        raise ValueError("Configuration normalization differs from approved values")
    augmentation = raw_config.get("augmentation", {})
    if (
        augmentation.get("vertical_flip") is not False
        or augmentation.get("hue") is not False
        or augmentation.get("horizontal_flip_probability") != 0.5
    ):
        raise ValueError("Configuration preprocessing/augmentation differs")
    models = raw_config.get("models", {})
    if set(models.get("architectures", ())) != {
        spec.architecture for spec in EXPERIMENTS
    }:
        raise ValueError("Configuration architecture inventory differs")
    label_mapping = raw_config.get("data", {}).get("label_mapping", {})
    if (
        label_mapping.get("positive_directory") != "true"
        or label_mapping.get("positive_value") != 1
        or label_mapping.get("negative_directory") != "false"
        or label_mapping.get("negative_value") != 0
    ):
        raise ValueError("Configuration label mapping differs from the split")

    canonical = json.dumps(
        expected_configuration,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    config_fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    per_experiment_fingerprints: dict[str, str] = {}
    for spec in EXPERIMENTS:
        effective = effective_configs[spec.experiment_id]
        snapshot = effective.get("configuration")
        if not isinstance(snapshot, dict):
            raise ValueError(
                f"Missing effective configuration for {spec.experiment_id}"
            )
        if (
            snapshot.get("source_config") != config_path.name
            or not isinstance(snapshot.get("source_config_sha256"), str)
            or len(snapshot["source_config_sha256"]) != 64
            or any(
                char not in "0123456789abcdef"
                for char in snapshot["source_config_sha256"].lower()
            )
        ):
            raise ValueError(
                f"Invalid configuration snapshot metadata for {spec.experiment_id}"
            )
        archived_configuration = snapshot.get("configuration")
        if not isinstance(archived_configuration, dict):
            raise ValueError(
                f"Configuration snapshot TOML is missing for {spec.experiment_id}"
            )
        archived_normalized = _normalized_configuration(
            archived_configuration,
            root=root,
            split_manifest=SPLIT_MANIFEST,
            image_manifest=IMAGE_INTEGRITY_MANIFEST,
        )
        if archived_normalized != expected_configuration:
            raise ValueError(f"Runtime configuration differs for {spec.experiment_id}")
        expected_run = {
            "experiment_id": spec.experiment_id,
            "architecture": spec.architecture,
            "horizontal_flip_enabled": spec.horizontal_flip_enabled,
            "seed": raw_config["experiment"]["seed"],
            "batch_size": raw_config["training"]["batch_size"],
            "initialization": raw_config["models"]["initialization"],
        }
        if any(
            effective.get(key) != value
            or (key == "horizontal_flip_enabled" and effective.get(key) is not value)
            for key, value in expected_run.items()
        ):
            raise ValueError(f"Effective run settings differ for {spec.experiment_id}")
        run_fingerprint = json.dumps(
            {
                "configuration": expected_configuration,
                "experiment_id": spec.experiment_id,
                "architecture": spec.architecture,
                "horizontal_flip_enabled": spec.horizontal_flip_enabled,
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        per_experiment_fingerprints[spec.experiment_id] = hashlib.sha256(
            run_fingerprint.encode("utf-8")
        ).hexdigest()
    return config_fingerprint, per_experiment_fingerprints


def _require_compatibility_report(
    path: Path,
    artifacts: dict[str, CheckpointArtifact],
    torch: Any,
    torchvision: Any,
    source_manifest_sha256: str,
) -> None:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("Compatibility report must be a JSON object")
    if report.get("report_type") != "checkpoint_compatibility_only":
        raise ValueError("Compatibility report has an unexpected report_type")
    if report.get("overall_status") != "PASS":
        raise ValueError("Checkpoint compatibility report is not PASS")
    if report.get("inference_performed") is not False:
        raise ValueError("Compatibility report must be load-only")
    if report.get("training_performed") is not False:
        raise ValueError("Compatibility report must record that training was not run")
    source_package = report.get("source_package")
    if (
        not isinstance(source_package, dict)
        or source_package.get("manifest_sha256") != source_manifest_sha256
    ):
        raise ValueError("Compatibility report used a different source package")
    report_environment = report.get("environment")
    actual_environment = inspect_required_environment(torch, torchvision)
    if actual_environment["mismatches"]:
        raise RuntimeError(
            "Validation inference requires the matching Kaggle runtime: "
            + "; ".join(actual_environment["mismatches"])
        )
    if report_environment != actual_environment:
        raise ValueError("Compatibility report runtime does not match this runtime")
    runs = report.get("runs")
    if not isinstance(runs, list) or len(runs) != len(EXPERIMENTS):
        raise ValueError("Compatibility report does not contain all six runs")
    if any(not isinstance(run, dict) for run in runs):
        raise ValueError("Compatibility report contains an invalid run record")
    indexed = {run.get("experiment_id"): run for run in runs}
    expected_ids = {spec.experiment_id for spec in EXPERIMENTS}
    if len(indexed) != len(runs) or set(indexed) != expected_ids:
        raise ValueError(
            "Compatibility report experiment IDs are incomplete or duplicated"
        )
    for spec in EXPERIMENTS:
        run = indexed.get(spec.experiment_id)
        artifact = artifacts[spec.experiment_id]
        if run is None or run.get("status") != "PASS":
            raise ValueError(
                f"No passing compatibility result for {spec.experiment_id}"
            )
        if (
            run.get("architecture") != spec.architecture
            or run.get("horizontal_flip_enabled") is not spec.horizontal_flip_enabled
        ):
            raise ValueError(f"Compatibility metadata differs for {spec.experiment_id}")
        if run.get("checkpoint_sha256") != artifact.checkpoint_sha256:
            raise ValueError("Checkpoint hash changed since compatibility check")
        checks = run.get("checks", {})
        if not isinstance(checks, dict):
            raise ValueError(f"{spec.experiment_id} has invalid compatibility checks")
        for check in (
            "archive_provenance_and_checkpoint_sha256",
            "checkpoint_architecture_metadata",
            "classifier_head",
            "strict_state_dict_load",
        ):
            check_result = checks.get(check)
            if (
                not isinstance(check_result, dict)
                or check_result.get("status") != "PASS"
            ):
                raise ValueError(f"{spec.experiment_id} lacks passing {check} evidence")
        hash_check = checks["archive_provenance_and_checkpoint_sha256"]
        if (
            hash_check.get("sha256") != artifact.checkpoint_sha256
            or hash_check.get("size_bytes") != artifact.checkpoint_size_bytes
        ):
            raise ValueError(
                f"{spec.experiment_id} checkpoint digest differs in report evidence"
            )
        forward_check = checks.get("forward_pass")
        if (
            not isinstance(forward_check, dict)
            or forward_check.get("status") != "PROHIBITED_NOT_RUN"
        ):
            raise ValueError(
                f"{spec.experiment_id} compatibility report records a forward pass"
            )


def _export_predictions(
    *,
    spec: ExperimentSpec,
    artifact: CheckpointArtifact,
    dataset: Any,
    data_loader: Any,
    output_dir: Path,
    source_package: Path,
    device: Any,
) -> Path:
    import torch
    from torch import nn

    sys.path.insert(0, str((source_package / "src").resolve()))
    from cardiomegaly.models.factory import create_model
    from cardiomegaly.training.checkpoint import CheckpointManager

    with tempfile.TemporaryDirectory(prefix="cardiomegaly-validation-") as temp:
        checkpoint_path = extract_verified_checkpoint(
            artifact, Path(temp) / "best_overall.pth"
        )
        payload = CheckpointManager().load(checkpoint_path, map_location=device)
        if payload.get("architecture") != spec.architecture:
            raise ValueError(
                f"Checkpoint architecture mismatch for {spec.experiment_id}"
            )
        model = create_model(spec.architecture, pretrained=False, device=device)
        if (
            not isinstance(model.classifier, nn.Linear)
            or model.classifier.out_features != 1
        ):
            raise ValueError(
                f"Expected a one-logit classifier for {spec.experiment_id}"
            )
        model.load_state_dict(payload["model_state_dict"], strict=True)
        model.eval()

        logits_seen: list[torch.Tensor] = []
        labels_seen: list[torch.Tensor] = []
        with torch.inference_mode():
            for inputs, labels in data_loader:
                logits = model(inputs.to(device))
                if logits.ndim != 2 or logits.shape != (inputs.shape[0], 1):
                    raise ValueError("Model output must have shape [batch, 1]")
                if not torch.isfinite(logits).all():
                    raise ValueError("Model produced non-finite logits")
                logits_seen.append(logits.detach().reshape(-1).cpu())
                labels_seen.append(labels.detach().reshape(-1).cpu())

        if not logits_seen:
            raise ValueError("Validation loader returned no samples")
        logits = torch.cat(logits_seen)
        labels = torch.cat(labels_seen)
        if logits.numel() != len(dataset.samples) or labels.numel() != len(
            dataset.samples
        ):
            raise ValueError(
                "Validation output count differs from selected manifest rows"
            )
        expected_labels = torch.tensor(
            [label for _, label in dataset.samples], dtype=torch.float32
        )
        if not torch.equal(labels, expected_labels):
            raise ValueError("Loader labels differ from manifest-backed dataset labels")
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities >= 0.5).to(dtype=torch.int64)

        root = dataset.dataset_root
        ordered_rows: list[tuple[str, str, int]] = []
        for sample_path, label in dataset.samples:
            path = Path(sample_path).resolve()
            relative = path.relative_to(root)
            image_id = relative.with_suffix("").as_posix()
            ordered_rows.append((image_id, relative.as_posix(), int(label)))
        image_ids = [row[0] for row in ordered_rows]
        if len(image_ids) != 444:
            raise ValueError(
                f"Expected exactly 444 validation images; got {len(image_ids)}"
            )
        if len(set(image_ids)) != len(image_ids):
            raise ValueError("Canonical validation image identifiers are not unique")
        if len(set(labels.tolist())) != 2:
            raise ValueError("Validation partition does not contain both labels")
        label_values = labels.tolist()
        if sorted(label_values.count(value) for value in (0.0, 1.0)) != [222, 222]:
            raise ValueError("Expected 222 positive and 222 negative validation labels")

        destination = output_dir / f"{spec.experiment_id}.validation_predictions.csv"
        destination.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = (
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
        )
        try:
            with destination.open("x", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=fieldnames)
                writer.writeheader()
                for index, (image_id, relative_path, true_label) in enumerate(
                    ordered_rows
                ):
                    writer.writerow(
                        {
                            "experiment_id": spec.experiment_id,
                            "architecture": spec.architecture,
                            "horizontal_flip_enabled": spec.horizontal_flip_enabled,
                            "image_id": image_id,
                            "relative_path": relative_path,
                            "raw_logit": format(float(logits[index]), ".17g"),
                            "positive_probability": format(
                                float(probabilities[index]), ".17g"
                            ),
                            "true_label": true_label,
                            "predicted_label": int(predictions[index]),
                            "classification_threshold": "0.5",
                        }
                    )
        except FileExistsError:
            raise FileExistsError(
                f"Refusing to overwrite validation predictions: {destination}"
            ) from None
        return destination


def main() -> int:
    args = _arguments()
    if not args.confirm_phase_a_pass or not args.authorize_validation_inference:
        raise SystemExit(
            "Inference not started. Re-run only after Phase A passes, with both "
            "--confirm-phase-a-pass and --authorize-validation-inference."
        )

    sys.dont_write_bytecode = True
    source_package_check = verify_source_package(args.source_package)
    if source_package_check["status"] != "PASS":
        raise ValueError("Verified source package check did not pass")
    import torch
    import torchvision
    from torch.utils.data import SequentialSampler

    environment = inspect_required_environment(torch, torchvision)
    if environment["mismatches"]:
        raise RuntimeError(
            "Validation inference requires the matching Kaggle runtime: "
            + "; ".join(environment["mismatches"])
        )
    device = torch.device("cuda:0")

    experiments_root = args.experiments_dir.resolve(strict=True)
    if not experiments_root.is_dir():
        raise NotADirectoryError(
            f"Experiments input is not a directory: {experiments_root}"
        )
    artifacts: dict[str, CheckpointArtifact] = {}
    effective_configs: dict[str, dict[str, Any]] = {}
    for spec in EXPERIMENTS:
        _validate_experiment_tree(experiments_root, spec)
        artifact = inspect_experiment_directory(experiments_root, spec)
        artifacts[spec.experiment_id] = artifact
        effective_path = experiments_root / spec.experiment_id / "effective_config.json"
        effective_config = json.loads(effective_path.read_text(encoding="utf-8"))
        if not isinstance(effective_config, dict):
            raise ValueError(f"Invalid effective configuration: {spec.experiment_id}")
        effective_configs[spec.experiment_id] = effective_config

    configuration_fingerprint, experiment_fingerprints = (
        _verify_effective_configurations(
            args.source_package,
            effective_configs,
            DEVELOPMENT_PACKAGE_ROOT,
        )
    )
    _require_compatibility_report(
        args.compatibility_report,
        artifacts,
        torch,
        torchvision,
        source_package_check["manifest_sha256"],
    )
    development_root, verified_records, manifest_hashes = _verify_development_samples()

    sys.path.insert(0, str((args.source_package / "src").resolve()))
    from cardiomegaly.data.configuration import load_data_pipeline_config
    from cardiomegaly.data.dataset import build_data_loader, create_dataset

    config_path = args.source_package / "configs" / "experiment.toml"
    config = load_data_pipeline_config(config_path)
    if config.preprocessing.image_size != (128, 128):
        raise ValueError("Loaded data pipeline has an unexpected input size")
    dataset = create_dataset(
        config,
        partition="validation",
        horizontal_flip_enabled=False,
        manifest_path=SPLIT_MANIFEST,
        dataset_root=development_root,
    )
    if len(dataset) != len(verified_records) or len(dataset) != 444:
        raise ValueError(f"Expected exactly 444 validation records; got {len(dataset)}")
    expected_samples = [
        (record["path"], record["true_label"]) for record in verified_records
    ]
    if dataset.samples != expected_samples:
        raise ValueError(
            "Original dataset loader selected unexpected validation records or order"
        )
    data_loader = build_data_loader(dataset, config=config, num_workers=0)
    if not isinstance(data_loader.sampler, SequentialSampler) or data_loader.drop_last:
        raise ValueError(
            "Validation loader must preserve order and include the final batch"
        )
    if getattr(dataset, "partition", None) != "validation":
        raise ValueError("Only the validation partition is permitted")

    output_paths = [
        args.output_dir / f"{spec.experiment_id}.validation_predictions.csv"
        for spec in EXPERIMENTS
    ]
    metadata_path = args.output_dir / "validation_inference_metadata.json"
    existing = [path for path in (*output_paths, metadata_path) if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite inference outputs: {existing}")

    for spec in EXPERIMENTS:
        destination = _export_predictions(
            spec=spec,
            artifact=artifacts[spec.experiment_id],
            dataset=dataset,
            data_loader=data_loader,
            output_dir=args.output_dir,
            source_package=args.source_package,
            device=device,
        )
        print(destination)

    ordered_samples = [
        {
            "image_id": record["image_id"],
            "relative_path": record["relative_path"],
            "true_label": record["true_label"],
        }
        for record in verified_records
    ]
    sample_order_json = json.dumps(
        ordered_samples, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    metadata = {
        "report_type": "validation_inference_output",
        "data_scope": "approved_development_validation_only",
        "partition": "validation",
        "sample_count": len(verified_records),
        "positive_count": EXPECTED_VALIDATION_LABEL_COUNTS["true"],
        "negative_count": EXPECTED_VALIDATION_LABEL_COUNTS["false"],
        "validation_sample_order_sha256": hashlib.sha256(
            sample_order_json.encode("utf-8")
        ).hexdigest(),
        "source_manifest_sha256": source_package_check["manifest_sha256"],
        **manifest_hashes,
        "configuration_fingerprint": configuration_fingerprint,
        "experiment_configuration_fingerprints": experiment_fingerprints,
        "checkpoint_sha256": {
            spec.experiment_id: artifacts[spec.experiment_id].checkpoint_sha256
            for spec in EXPERIMENTS
        },
        "environment": environment["actual"],
        "inference_performed": True,
        "training_performed": False,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        with metadata_path.open("x", encoding="utf-8", newline="\n") as output:
            json.dump(metadata, output, indent=2, allow_nan=False)
            output.write("\n")
    except FileExistsError:
        raise FileExistsError(
            f"Refusing to overwrite inference metadata: {metadata_path}"
        ) from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
