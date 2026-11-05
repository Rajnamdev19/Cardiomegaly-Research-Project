"""Synthetic provenance, experiment-lock, and authorization integration tests."""

import csv
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image
from torch import nn

from cardiomegaly.data.configuration import DataPipelineConfig
from cardiomegaly.data.preprocessing import PreprocessingConfig
from cardiomegaly.evaluation.authorization import TestEvaluator
from cardiomegaly.evaluation.metrics import select_validation_threshold
from cardiomegaly.evaluation.provenance import (
    ProvenanceError,
    authorize_final_test,
    create_experiment_lock,
    create_verified_test_dataset,
)
from cardiomegaly.models.base import TransferLearningModel
from cardiomegaly.statistics.analysis import (
    analyze_prediction_sets,
    verify_statistical_authorization,
)
from cardiomegaly.training.checkpoint import CheckpointManager

_APPROVAL = "AUTHORIZE FINAL TEST EVALUATION"
_ARCHITECTURES = ("resnet18", "efficientnet_b0", "mobilenet_v2")


class _TinyNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(3, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.fc(inputs.mean(dim=(2, 3)))


def _model() -> TransferLearningModel:
    return TransferLearningModel(
        architecture="resnet18",
        backbone=_TinyNetwork(),
        classifier_path="fc",
        fine_tuning_modules=(),
    )


class EvaluationProvenanceIntegrationTests(unittest.TestCase):
    def test_experiment_lock_accepts_flat_trainer_effective_configuration(
        self,
    ) -> None:
        with TemporaryDirectory() as temporary:
            fixture = _Fixture(Path(temporary))
            fixture.write_experiments()

            lock_path = create_experiment_lock(
                experiment_directories=fixture.experiment_directories,
                dataset_audit_manifest_path=fixture.audit_report,
                image_manifest_path=fixture.image_manifest,
                split_manifest_path=fixture.split_manifest,
                output_path=fixture.lock_path,
            )

            lock = json.loads(lock_path.read_text(encoding="utf-8"))
            self.assertEqual(len(lock["experiments"]), 6)

    def test_experiment_lock_rejects_missing_flat_run_fields(self) -> None:
        for missing_field in ("architecture", "horizontal_flip_enabled"):
            with self.subTest(missing_field=missing_field):
                with TemporaryDirectory() as temporary:
                    fixture = _Fixture(Path(temporary))
                    fixture.write_experiments()
                    config_path = (
                        fixture.experiment_directories[0] / "effective_config.json"
                    )
                    config = json.loads(config_path.read_text(encoding="utf-8"))
                    del config[missing_field]
                    config_path.write_text(json.dumps(config), encoding="utf-8")

                    with self.assertRaisesRegex(ProvenanceError, "summary/config"):
                        create_experiment_lock(
                            experiment_directories=fixture.experiment_directories,
                            dataset_audit_manifest_path=fixture.audit_report,
                            image_manifest_path=fixture.image_manifest,
                            split_manifest_path=fixture.split_manifest,
                            output_path=fixture.lock_path,
                        )

    def test_experiment_lock_rejects_mismatched_flat_architecture(self) -> None:
        with TemporaryDirectory() as temporary:
            fixture = _Fixture(Path(temporary))
            fixture.write_experiments()
            config_path = (
                fixture.experiment_directories[0] / "effective_config.json"
            )
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["architecture"] = "efficientnet_b0"
            config_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaisesRegex(ProvenanceError, "summary/config"):
                create_experiment_lock(
                    experiment_directories=fixture.experiment_directories,
                    dataset_audit_manifest_path=fixture.audit_report,
                    image_manifest_path=fixture.image_manifest,
                    split_manifest_path=fixture.split_manifest,
                    output_path=fixture.lock_path,
                )

    def test_experiment_lock_rejects_mismatched_flat_flip_condition(self) -> None:
        with TemporaryDirectory() as temporary:
            fixture = _Fixture(Path(temporary))
            fixture.write_experiments()
            config_path = (
                fixture.experiment_directories[0] / "effective_config.json"
            )
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["horizontal_flip_enabled"] = True
            config_path.write_text(json.dumps(config), encoding="utf-8")

            with self.assertRaisesRegex(ProvenanceError, "summary/config"):
                create_experiment_lock(
                    experiment_directories=fixture.experiment_directories,
                    dataset_audit_manifest_path=fixture.audit_report,
                    image_manifest_path=fixture.image_manifest,
                    split_manifest_path=fixture.split_manifest,
                    output_path=fixture.lock_path,
                )

    def test_experiment_lock_rejects_summary_that_records_test_evaluation(
        self,
    ) -> None:
        with TemporaryDirectory() as temporary:
            fixture = _Fixture(Path(temporary))
            fixture.write_experiments()
            summary_path = (
                fixture.experiment_directories[0] / "experiment_summary.json"
            )
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["test_evaluated"] = True
            summary_path.write_text(json.dumps(summary), encoding="utf-8")

            with self.assertRaisesRegex(ProvenanceError, "summary/config"):
                create_experiment_lock(
                    experiment_directories=fixture.experiment_directories,
                    dataset_audit_manifest_path=fixture.audit_report,
                    image_manifest_path=fixture.image_manifest,
                    split_manifest_path=fixture.split_manifest,
                    output_path=fixture.lock_path,
                )

    def test_statistical_authorization_reuses_verified_lock_and_authorization(
        self,
    ) -> None:
        with TemporaryDirectory() as temporary:
            fixture = _Fixture(Path(temporary))
            lock_path, authorization_path, _ = fixture.lock_and_authorize()

            verified = verify_statistical_authorization(
                experiment_lock_path=lock_path,
                authorization_path=authorization_path,
            )

            self.assertEqual(
                verified.experiment_lock_sha256,
                hashlib.sha256(lock_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                verified.final_test_authorization_sha256,
                hashlib.sha256(authorization_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(len(verified.experiment_records), 6)
            self.assertEqual(verified.classification_threshold, 0.5)

            authorization = json.loads(authorization_path.read_text(encoding="utf-8"))
            authorization["experiment_lock_sha256"] = "0" * 64
            authorization_path.write_text(json.dumps(authorization), encoding="utf-8")
            with self.assertRaisesRegex(ProvenanceError, "different experiment lock"):
                verify_statistical_authorization(
                    experiment_lock_path=lock_path,
                    authorization_path=authorization_path,
                )

    def test_analysis_rejects_metadata_boolean_without_matching_lock_identity(
        self,
    ) -> None:
        with TemporaryDirectory() as temporary:
            fixture = _Fixture(Path(temporary))
            lock_path, authorization_path, _ = fixture.lock_and_authorize()
            verified = verify_statistical_authorization(
                experiment_lock_path=lock_path,
                authorization_path=authorization_path,
            )
            locked_records = {
                (
                    str(record["architecture"]),
                    bool(record["horizontal_flip_enabled"]),
                ): record
                for record in verified.experiment_records
            }
            inputs = {}
            for key, locked_record in locked_records.items():
                architecture, flip = key
                metadata_path = fixture.root / f"{architecture}_{int(flip)}.json"
                experiment_id = str(locked_record["experiment_id"])
                if key == ("efficientnet_b0", False):
                    experiment_id = "unverified-run"
                metadata_path.write_text(
                    json.dumps(
                        {
                            "partition": "test",
                            "test_evaluation_authorized": True,
                            "experiment_id": experiment_id,
                            "architecture": architecture,
                            "horizontal_flip_enabled": flip,
                            "classification_threshold": (
                                verified.classification_threshold
                            ),
                            "threshold_provenance": verified.threshold_provenance,
                            "checkpoint_sha256": locked_record[
                                "best_checkpoint_sha256"
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                inputs[key] = (
                    fixture.root / f"{architecture}_{int(flip)}.csv",
                    metadata_path,
                )

            with self.assertRaisesRegex(
                ValueError, "experiment ID does not match lock"
            ):
                analyze_prediction_sets(
                    inputs,
                    experiment_lock_path=lock_path,
                    authorization_path=authorization_path,
                )

    def test_lock_authorization_and_controlled_test_evaluation(self) -> None:
        with TemporaryDirectory() as temporary:
            fixture = _Fixture(Path(temporary))
            lock_path, authorization_path, dataset = fixture.lock_and_authorize()
            model = _model()
            for parameter in model.parameters():
                parameter.requires_grad = False

            result = TestEvaluator().evaluate(
                model=model,
                dataset=dataset,
                experiment_lock_path=lock_path,
                authorization_path=authorization_path,
                experiment_id="resnet18_0",
                output_path=fixture.root / "predictions.csv",
                batch_size=2,
            )
            self.assertEqual(len(result.predictions), 2)
            self.assertTrue(
                all(record.raw_logit is not None for record in result.predictions)
            )
            self.assertTrue(result.metadata_path.is_file())
            self.assertEqual(result.missing_state_dict_keys, ())
            self.assertEqual(result.unexpected_state_dict_keys, ())
            output_metadata = json.loads(
                result.metadata_path.read_text(encoding="utf-8")
            )
            self.assertEqual(output_metadata["training_phase"], 2)
            self.assertEqual(output_metadata["selected_epoch"], 1)
            self.assertEqual(output_metadata["validation_roc_auc"], 0.8)
            self.assertEqual(output_metadata["validation_loss"], 0.4)
            self.assertEqual(output_metadata["architecture"], "resnet18")
            self.assertFalse(output_metadata["horizontal_flip_enabled"])
            self.assertEqual(len(output_metadata["checkpoint_sha256"]), 64)
            self.assertTrue(output_metadata["strict_state_dict_loading"])
            self.assertEqual(output_metadata["missing_state_dict_keys"], "[]")
            self.assertEqual(output_metadata["unexpected_state_dict_keys"], "[]")
            self.assertTrue(
                (
                    fixture.results / "resnet18_0" / "test_evaluation_completed.json"
                ).is_file()
            )
            self.assertFalse(model.training)
            self.assertTrue(
                all(not parameter.requires_grad for parameter in model.parameters())
            )

    def test_authorized_validation_threshold_is_used_for_test_predictions(self) -> None:
        with TemporaryDirectory() as temporary:
            fixture = _Fixture(Path(temporary))
            lock_path, _, dataset = fixture.lock_and_authorize()
            selected = select_validation_threshold(
                torch.tensor([0, 0, 1, 1]),
                torch.tensor([0.2, 0.3, 0.7, 0.8]),
                partition="validation",
            )
            authorization_path = fixture.root / "validation-threshold.json"
            authorize_final_test(
                lock_path=lock_path,
                authorization_path=authorization_path,
                approval_phrase=_APPROVAL,
                threshold=selected.value,
                threshold_provenance=selected.provenance,
            )
            model = _model()
            model.requires_grad_(False)

            result = TestEvaluator().evaluate(
                model=model,
                dataset=dataset,
                experiment_lock_path=lock_path,
                authorization_path=authorization_path,
                experiment_id="resnet18_0",
                output_path=fixture.root / "validation-threshold-predictions.csv",
                batch_size=2,
            )

            self.assertEqual(result.metadata.classification_threshold, selected.value)
            self.assertEqual(result.metadata.threshold_provenance, "validation_f1")
            self.assertTrue(
                all(
                    record.classification_threshold == selected.value
                    for record in result.predictions
                )
            )

    def test_test_dataset_factory_verifies_count_and_partition_disjointness(
        self,
    ) -> None:
        with TemporaryDirectory() as temporary:
            fixture = _Fixture(Path(temporary))
            with self.assertRaisesRegex(ValueError, "expected test-image count"):
                create_verified_test_dataset(
                    fixture.config,
                    expected_test_count=3,
                )

            fixture.write_split(overlap_test_with_train=True)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                create_verified_test_dataset(
                    fixture.config,
                    expected_test_count=2,
                )

    def test_lock_requires_all_six_completed_conditions_and_checkpoints(self) -> None:
        with TemporaryDirectory() as temporary:
            fixture = _Fixture(Path(temporary))
            fixture.write_experiments()
            with self.assertRaisesRegex(ValueError, "all six"):
                create_experiment_lock(
                    experiment_directories=fixture.experiment_directories[:5],
                    dataset_audit_manifest_path=fixture.audit_report,
                    image_manifest_path=fixture.image_manifest,
                    split_manifest_path=fixture.split_manifest,
                    output_path=fixture.lock_path,
                )
            (fixture.experiment_directories[0] / "best_overall.pth").unlink()
            with self.assertRaisesRegex(ValueError, "missing"):
                create_experiment_lock(
                    experiment_directories=fixture.experiment_directories,
                    dataset_audit_manifest_path=fixture.audit_report,
                    image_manifest_path=fixture.image_manifest,
                    split_manifest_path=fixture.split_manifest,
                    output_path=fixture.lock_path,
                )

    def test_authorization_requires_explicit_approval_phrase(self) -> None:
        with TemporaryDirectory() as temporary:
            fixture = _Fixture(Path(temporary))
            lock_path, _, _ = fixture.lock_and_authorize()
            path = fixture.root / "rejected-authorization.json"
            with self.assertRaisesRegex(PermissionError, "explicit approval"):
                authorize_final_test(
                    lock_path=lock_path,
                    authorization_path=path,
                    approval_phrase="yes",
                )
            self.assertFalse(path.exists())

    def test_evaluator_rejects_mismatched_hashes_lists_authorization_and_models(
        self,
    ) -> None:
        failure_cases = (
            "train_partition",
            "validation_partition",
            "unknown_partition",
            "audit_manifest_hash",
            "image_manifest_hash",
            "split_manifest_hash",
            "test_image_list",
            "missing_test_image",
            "missing_test_record",
            "additional_test_image",
            "modified_test_image",
            "expected_test_count",
            "missing_lock",
            "modified_lock",
            "missing_authorization",
            "different_lock_authorization",
            "modified_checkpoint",
            "unfrozen_model",
        )
        for case in failure_cases:
            with self.subTest(case=case), TemporaryDirectory() as temporary:
                fixture = _Fixture(Path(temporary))
                lock_path, authorization_path, dataset = fixture.lock_and_authorize()
                model = _model()
                for parameter in model.parameters():
                    parameter.requires_grad = False

                if case in {
                    "train_partition",
                    "validation_partition",
                    "unknown_partition",
                }:
                    dataset = type(
                        "UnverifiedDataset",
                        (),
                        {"partition": case.removesuffix("_partition")},
                    )()
                elif case == "audit_manifest_hash":
                    fixture.audit_report.write_text(
                        fixture.audit_report.read_text(encoding="utf-8") + " ",
                        encoding="utf-8",
                    )
                elif case == "image_manifest_hash":
                    fixture.image_manifest.write_text(
                        fixture.image_manifest.read_text(encoding="utf-8") + "\n",
                        encoding="utf-8",
                    )
                elif case == "split_manifest_hash":
                    fixture.split_manifest.write_text(
                        fixture.split_manifest.read_text(encoding="utf-8") + "\n",
                        encoding="utf-8",
                    )
                elif case == "test_image_list":
                    dataset.samples.reverse()
                elif case == "missing_test_image":
                    dataset.samples[0][0].unlink()
                elif case == "missing_test_record":
                    dataset.samples.pop()
                elif case == "additional_test_image":
                    dataset.samples.append(dataset.samples[0])
                elif case == "modified_test_image":
                    dataset.samples[0][0].write_bytes(b"modified test bytes")
                elif case == "expected_test_count":
                    dataset.provenance = fixture.with_expected_count(
                        dataset.provenance, 3
                    )
                elif case == "missing_lock":
                    lock_path.unlink()
                elif case == "modified_lock":
                    lock_path.write_text(
                        lock_path.read_text(encoding="utf-8") + " ",
                        encoding="utf-8",
                    )
                elif case == "missing_authorization":
                    authorization_path.unlink()
                elif case == "missing_experiment_lock":
                    lock_path.unlink()
                elif case == "different_lock_authorization":
                    authorization_path.write_text(
                        json.dumps(
                            {
                                **json.loads(
                                    authorization_path.read_text(encoding="utf-8")
                                ),
                                "experiment_lock_sha256": "0" * 64,
                            }
                        ),
                        encoding="utf-8",
                    )
                elif case == "modified_checkpoint":
                    checkpoint = fixture.experiment_directories[0] / "best_overall.pth"
                    checkpoint.write_bytes(checkpoint.read_bytes() + b"changed")
                elif case == "unfrozen_model":
                    next(model.parameters()).requires_grad = True

                with self.assertRaises((ValueError, OSError, PermissionError)):
                    TestEvaluator().evaluate(
                        model=model,
                        dataset=dataset,
                        experiment_lock_path=lock_path,
                        authorization_path=authorization_path,
                        experiment_id="resnet18_0",
                        output_path=fixture.root / "rejected.csv",
                        batch_size=2,
                    )


class _Fixture:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.dataset_root = root
        self.results = root / "results"
        self.results.mkdir()
        self.image_manifest = self.results / "image_manifest.csv"
        self.audit_report = self.results / "audit_report.json"
        self.split_manifest = root / "split_manifest.csv"
        self.lock_path = self.results / "experiment_lock.json"
        self.authorization_path = self.results / "final_test_authorization.json"
        self.records = [
            ("dataset/train/false/a.png", "train", "false", 0),
            ("dataset/validation/true/b.png", "validation", "true", 1),
            ("dataset/test/false/c.png", "test", "false", 0),
            ("dataset/test/true/d.png", "test", "true", 1),
        ]
        self._write_manifests()
        self.config = DataPipelineConfig(
            project_root=root,
            dataset_root=root,
            dataset_manifest_path=self.image_manifest,
            split_manifest_path=self.split_manifest,
            label_mapping={"false": 0, "true": 1},
            label_mapping_provenance="synthetic test labels",
            preprocessing=PreprocessingConfig(
                image_size=(128, 128),
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
                rotation_degrees=0,
                brightness_delta=0,
                contrast_delta=0,
                horizontal_flip_probability=0,
            ),
            seed=1,
            batch_size=2,
        )
        self.experiment_directories: list[Path] = []

    def _write_manifests(self) -> None:
        audit_rows = []
        split_rows = []
        for relative_path, partition, label, _value in self.records:
            image_path = self.root / relative_path
            image_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("L", (128, 128), color=32 if label == "false" else 224).save(
                image_path
            )
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            audit_rows.append(
                {
                    "relative_path": relative_path,
                    "class_directory": label,
                    "validation_status": "valid",
                    "file_sha256": digest,
                }
            )
            split_rows.append(
                {
                    "image_id": Path(relative_path).with_suffix("").as_posix(),
                    "relative_path": relative_path,
                    "directory_label": label,
                    "final_partition": partition,
                }
            )
        with self.image_manifest.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=audit_rows[0].keys())
            writer.writeheader()
            writer.writerows(audit_rows)
        with self.split_manifest.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=split_rows[0].keys())
            writer.writeheader()
            writer.writerows(split_rows)
        self.audit_report.write_text(
            json.dumps(
                {
                    "summary": {
                        "valid_images": len(audit_rows),
                        "protocol_expected_partition_counts": {"test": 2},
                    }
                }
            ),
            encoding="utf-8",
        )

    def write_split(self, *, overlap_test_with_train: bool = False) -> None:
        if overlap_test_with_train:
            rows = list(csv.DictReader(self.split_manifest.open(encoding="utf-8")))
            rows[2]["relative_path"] = rows[0]["relative_path"]
            rows[2]["image_id"] = rows[0]["image_id"]
            rows[2]["final_partition"] = "train"
            with self.split_manifest.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

    def write_experiments(self) -> None:
        self.experiment_directories = []
        manifest_hash = _sha256(self.image_manifest)
        split_hash = _sha256(self.split_manifest)
        for architecture in _ARCHITECTURES:
            for flip in (False, True):
                experiment_id = f"{architecture}_{int(flip)}"
                directory = self.results / experiment_id
                directory.mkdir()
                self.experiment_directories.append(directory)
                config = {
                    "experiment_id": experiment_id,
                    "architecture": architecture,
                    "initialization": "imagenet",
                    "horizontal_flip_enabled": flip,
                    "seed": 42,
                    "batch_size": 4,
                    "configuration": {
                        "configuration": {
                            "experiment": {
                                "name": "cardiomegaly-cnn-comparison",
                                "seed": 42,
                            },
                            "training": {
                                "phase1_epochs": 1,
                                "phase2_epochs": 1,
                                "batch_size": 4,
                            },
                        },
                        "source_config": "experiment.toml",
                        "source_config_sha256": (
                            "ec17ec83cf7436cc3fe7202fcda052824bb902f5"
                            "a82ca7862ee652005bd0bfa4"
                        ),
                    },
                    "dataset_manifest_hash": manifest_hash,
                    "split_manifest_hash": split_hash,
                }
                config_path = directory / "effective_config.json"
                config_path.write_text(json.dumps(config), encoding="utf-8")
                model = _model()
                base_payload = {
                    "model_state_dict": model.state_dict(),
                    "architecture": architecture,
                    "horizontal_flip_enabled": flip,
                    "experiment_id": experiment_id,
                    "dataset_manifest_hash": manifest_hash,
                    "split_manifest_hash": split_hash,
                    "best_validation_roc_auc": 0.8,
                    "validation_loss": 0.4,
                    "training_configuration": {
                        "phase1_epochs": 1,
                        "phase2_epochs": 1,
                    },
                }
                manager = CheckpointManager()
                for name, phase in (
                    ("best_phase1.pth", 1),
                    ("best_phase2.pth", 2),
                    ("latest_checkpoint.pth", 2),
                    ("best_overall.pth", 2),
                ):
                    manager.save(
                        directory / name,
                        {**base_payload, "phase": phase, "epoch": 1},
                    )
                (directory / "experiment_summary.json").write_text(
                    json.dumps(
                        {
                            "experiment_id": experiment_id,
                            "architecture": architecture,
                            "horizontal_flip_enabled": flip,
                            "test_evaluated": False,
                            "best_validation_roc_auc": 0.8,
                            "best_validation_loss": 0.4,
                        }
                    ),
                    encoding="utf-8",
                )
                with (directory / "training_history.csv").open(
                    "w", newline="", encoding="utf-8"
                ) as file:
                    writer = csv.DictWriter(
                        file, fieldnames=["phase", "epoch", "status"]
                    )
                    writer.writeheader()
                    writer.writerows(
                        (
                            {"phase": 1, "epoch": 1, "status": "completed"},
                            {"phase": 2, "epoch": 1, "status": "completed"},
                        )
                    )

    def lock_and_authorize(self):
        self.write_experiments()
        lock_path = create_experiment_lock(
            experiment_directories=self.experiment_directories,
            dataset_audit_manifest_path=self.audit_report,
            image_manifest_path=self.image_manifest,
            split_manifest_path=self.split_manifest,
            output_path=self.lock_path,
        )
        authorize_final_test(
            lock_path=lock_path,
            authorization_path=self.authorization_path,
            approval_phrase=_APPROVAL,
        )
        dataset = create_verified_test_dataset(
            self.config,
            expected_test_count=2,
        )
        return lock_path, self.authorization_path, dataset

    @staticmethod
    def with_expected_count(provenance, count: int):
        from dataclasses import replace

        return replace(provenance, expected_test_image_count=count)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    unittest.main()
