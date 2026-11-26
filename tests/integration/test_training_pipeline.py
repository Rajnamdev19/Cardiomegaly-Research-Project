"""Synthetic integration and CPU smoke tests for the two-phase trainer."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cardiomegaly.models.base import TransferLearningModel
from cardiomegaly.models.factory import create_model
from cardiomegaly.training.configuration import (
    SchedulerSettings,
    TrainingConfiguration,
    load_training_configuration,
)
from cardiomegaly.training.trainer import Trainer
from cardiomegaly.training.validation import ValidationEngine, ValidationResult


class _TinyBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.early = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.ReLU())
        self.final = nn.Linear(4, 4)
        self.fc = nn.Linear(4, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.fc(self.final(self.early(inputs)))


def _model() -> TransferLearningModel:
    return TransferLearningModel(
        architecture="tiny",
        backbone=_TinyBackbone(),
        classifier_path="fc",
        fine_tuning_modules=("final",),
    )


def _scheduler_settings() -> SchedulerSettings:
    config_path = Path(__file__).resolve().parents[2] / "configs" / "experiment.toml"
    return load_training_configuration(config_path).scheduler_settings


def _data_loaders() -> tuple[DataLoader, DataLoader]:
    generator = torch.Generator().manual_seed(7)
    train_x = torch.randn(8, 4, generator=generator)
    train_y = torch.tensor([0.0, 1.0] * 4)
    validation_x = torch.randn(4, 4, generator=generator)
    validation_y = torch.tensor([0.0, 0.0, 1.0, 1.0])
    train_dataset = TensorDataset(train_x, train_y)
    train_dataset.partition = "train"  # type: ignore[attr-defined]
    validation_dataset = TensorDataset(validation_x, validation_y)
    validation_dataset.partition = "validation"  # type: ignore[attr-defined]
    return (
        DataLoader(train_dataset, batch_size=4, shuffle=True),
        DataLoader(validation_dataset, batch_size=2),
    )


class TrainingPipelineIntegrationTests(unittest.TestCase):
    def test_trainer_requires_identified_train_and_validation_partitions(self) -> None:
        configuration = TrainingConfiguration(
            phase1_learning_rate=0.001,
            phase1_epochs=1,
            phase2_learning_rate=0.0001,
            phase2_epochs=1,
            batch_size=2,
            seed=42,
            scheduler_settings=SchedulerSettings.unresolved(),
        )
        inputs = torch.randn(2, 4)
        labels = torch.tensor([0.0, 1.0])

        def loader_with_partition(partition: str | None) -> DataLoader:
            dataset = TensorDataset(inputs, labels)
            if partition is not None:
                dataset.partition = partition  # type: ignore[attr-defined]
            return DataLoader(dataset, batch_size=2)

        for train_partition, validation_partition, message in (
            (None, "validation", "Training DataLoader must identify"),
            ("unknown", "validation", "Training DataLoader must identify"),
            ("train", None, "Validation DataLoader must identify"),
            ("train", "unknown", "Validation DataLoader must identify"),
            ("test", "validation", "Training DataLoader must identify"),
            ("train", "test", "Validation DataLoader must identify"),
        ):
            with self.subTest(
                train_partition=train_partition,
                validation_partition=validation_partition,
            ):
                with self.assertRaisesRegex(ValueError, message):
                    Trainer(
                        model=_model(),
                        training_loader=loader_with_partition(train_partition),
                        validation_loader=loader_with_partition(validation_partition),
                        configuration=configuration,
                        experiment_directory=Path("unused"),
                        horizontal_flip_enabled=False,
                        metadata={},
                    )

    def test_phase_two_restores_best_phase_one_weights_and_selects_best_overall(
        self,
    ) -> None:
        train_loader, validation_loader = _data_loaders()
        configuration = TrainingConfiguration(
            phase1_learning_rate=0.001,
            phase1_epochs=2,
            phase2_learning_rate=0.0001,
            phase2_epochs=1,
            batch_size=4,
            seed=42,
            scheduler_settings=_scheduler_settings(),
        )
        results = iter(
            (
                ValidationResult(0.5, 0.9, "defined", torch.empty(0), torch.empty(0)),
                ValidationResult(0.4, 0.8, "defined", torch.empty(0), torch.empty(0)),
                ValidationResult(0.3, 0.95, "defined", torch.empty(0), torch.empty(0)),
            )
        )
        with TemporaryDirectory() as temporary_directory:
            experiment_directory = Path(temporary_directory) / "best_restore"
            trainer = Trainer(
                model=_model(),
                training_loader=train_loader,
                validation_loader=validation_loader,
                configuration=configuration,
                experiment_directory=experiment_directory,
                horizontal_flip_enabled=False,
                metadata={},
            )
            phase2_start_weights: list[torch.Tensor] = []
            optimizers_seen: list[torch.optim.Optimizer] = []
            train_epoch_number = 0

            def synthetic_train_epoch(optimizer: torch.optim.Optimizer) -> float:
                nonlocal train_epoch_number
                train_epoch_number += 1
                optimizers_seen.append(optimizer)
                classifier_weight = trainer.model.classifier.weight
                if optimizer.param_groups[0]["lr"] == 0.0001:
                    phase2_start_weights.append(classifier_weight.detach().clone())
                with torch.no_grad():
                    classifier_weight.fill_(float(train_epoch_number))
                return 0.5

            with (
                patch.object(
                    trainer,
                    "_train_epoch",
                    side_effect=synthetic_train_epoch,
                ),
                patch.object(
                    trainer.validation_engine,
                    "evaluate",
                    side_effect=lambda *_args: next(results),
                ),
            ):
                result = trainer.run()

            best_phase1 = trainer.checkpoints.load(
                experiment_directory / "best_phase1.pth",
                map_location="cpu",
            )
            best_phase2 = trainer.checkpoints.load(
                experiment_directory / "best_phase2.pth",
                map_location="cpu",
            )
            best_overall = trainer.checkpoints.load(
                result.best_overall_checkpoint,
                map_location="cpu",
            )

        self.assertEqual(len(phase2_start_weights), 1)
        self.assertEqual(len(optimizers_seen), 3)
        self.assertIsNot(optimizers_seen[0], optimizers_seen[2])
        self.assertEqual(optimizers_seen[0].param_groups[0]["lr"], 0.001)
        self.assertEqual(optimizers_seen[2].param_groups[0]["lr"], 0.0001)
        self.assertEqual(len(optimizers_seen[2].state), 0)
        self.assertTrue(
            torch.equal(
                phase2_start_weights[0],
                best_phase1["model_state_dict"]["backbone.fc.weight"],
            )
        )
        self.assertEqual(best_phase1["best_validation_roc_auc"], 0.9)
        self.assertIsNone(best_phase1["scheduler_state_dict"])
        self.assertEqual(best_phase2["best_validation_roc_auc"], 0.95)
        self.assertIsNotNone(best_phase2["scheduler_state_dict"])
        self.assertEqual(best_overall["phase"], 2)
        self.assertEqual(best_overall["best_validation_roc_auc"], 0.95)

    def test_configured_startup_seeds_model_before_initialization(self) -> None:
        source = Path(__file__).resolve().parents[2] / "configs" / "experiment.toml"
        config_text = source.read_text(encoding="utf-8")
        config_text = config_text.replace(
            'initialization = "imagenet"', 'initialization = "random"', 1
        )

        with TemporaryDirectory() as temporary_directory:
            project_root = Path(temporary_directory)
            config_directory = project_root / "configs"
            config_directory.mkdir()
            config_path = config_directory / "experiment.toml"
            config_path.write_text(config_text, encoding="utf-8")
            manifests = (
                (
                    project_root / "data" / "manifests" / "split_manifest.csv",
                    "image_id,relative_path,directory_label,patient_id,"
                    "original_nih_filename,original_partition,final_partition,"
                    "split_unit,mapping_status,mapping_method,"
                    "mapping_confidence,mapping_provenance,random_seed\n",
                ),
                (
                    project_root
                    / "results"
                    / "data_audit"
                    / "milestone2-final"
                    / "image_manifest.csv",
                    "relative_path,patient_id_candidate\n",
                ),
            )
            for manifest_path, header in manifests:
                manifest_path.parent.mkdir(parents=True, exist_ok=True)
                manifest_path.write_text(header, encoding="utf-8")

            inputs = torch.randn(2, 1)
            targets = torch.tensor([0.0, 1.0])
            train_loader = DataLoader(
                TensorDataset(inputs, targets), batch_size=32, shuffle=True
            )
            train_loader.dataset.partition = "train"  # type: ignore[attr-defined]
            validation_dataset = TensorDataset(inputs, targets)
            validation_dataset.partition = "validation"  # type: ignore[attr-defined]
            validation_loader = DataLoader(validation_dataset, batch_size=2)

            first = Trainer.from_experiment_config(
                config_path=config_path,
                architecture="resnet18",
                training_loader=train_loader,
                validation_loader=validation_loader,
                experiment_directory=Path(temporary_directory) / "run1",
                horizontal_flip_enabled=False,
                metadata={},
            )
            first_parameters = next(first.model.parameters()).detach().clone()
            del first
            second = Trainer.from_experiment_config(
                config_path=config_path,
                architecture="resnet18",
                training_loader=train_loader,
                validation_loader=validation_loader,
                experiment_directory=Path(temporary_directory) / "run2",
                horizontal_flip_enabled=False,
                metadata={},
            )

        self.assertTrue(
            torch.equal(first_parameters, next(second.model.parameters()).detach())
        )

    def test_two_phase_training_checkpoints_resume_and_artifacts(self) -> None:
        train_loader, validation_loader = _data_loaders()
        configuration = TrainingConfiguration(
            phase1_learning_rate=0.001,
            phase1_epochs=1,
            phase2_learning_rate=0.0001,
            phase2_epochs=1,
            batch_size=4,
            seed=42,
            scheduler_settings=_scheduler_settings(),
        )
        with TemporaryDirectory() as temporary_directory:
            experiment_directory = Path(temporary_directory) / "tiny_no_flip"
            trainer = Trainer(
                model=_model(),
                training_loader=train_loader,
                validation_loader=validation_loader,
                configuration=configuration,
                experiment_directory=experiment_directory,
                horizontal_flip_enabled=False,
                metadata={
                    "dataset_manifest_hash": "dataset-hash",
                    "split_manifest_hash": "split-hash",
                    "configuration_snapshot": {"seed": 42},
                    "environment": {"python": "test"},
                },
            )

            result = trainer.run()

            self.assertEqual(len(result.epochs), 2)
            self.assertEqual({record.phase for record in result.epochs}, {1, 2})
            self.assertTrue(result.best_overall_checkpoint.is_file())
            self.assertTrue((experiment_directory / "best_phase1.pth").is_file())
            self.assertTrue((experiment_directory / "best_phase2.pth").is_file())
            self.assertTrue((experiment_directory / "training_history.csv").is_file())
            self.assertTrue((experiment_directory / "environment.json").is_file())
            self.assertTrue(
                (experiment_directory / "experiment_summary.json").is_file()
            )
            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                trainer.run()
            loaded = trainer.checkpoints.load(
                experiment_directory / "latest_checkpoint.pth",
                map_location="cpu",
            )
            self.assertEqual(loaded["dataset_manifest_hash"], "dataset-hash")
            self.assertEqual(loaded["split_manifest_hash"], "split-hash")
            self.assertIn("optimizer_state_dict", loaded)
            self.assertIn("scheduler_state_dict", loaded)
            self.assertIsNotNone(loaded["scheduler_state_dict"])
            with (experiment_directory / "training_history.csv").open(
                encoding="utf-8", newline=""
            ) as history_file:
                history = list(csv.DictReader(history_file))
            self.assertEqual(len(history), 2)
            self.assertTrue(all(row["training_loss"] for row in history))
            self.assertTrue(all(row["validation_roc_auc"] for row in history))

            resumed = Trainer(
                model=_model(),
                training_loader=train_loader,
                validation_loader=validation_loader,
                configuration=configuration,
                experiment_directory=experiment_directory,
                horizontal_flip_enabled=False,
                metadata=trainer.metadata,
            )
            resumed_result = resumed.run(
                resume_from=experiment_directory / "latest_checkpoint.pth"
            )
            self.assertEqual(len(resumed_result.epochs), 0)

    def test_failed_epoch_is_logged_and_test_partition_is_rejected(self) -> None:
        train_loader, _ = _data_loaders()
        one_class_validation = DataLoader(
            TensorDataset(torch.randn(4, 4), torch.zeros(4)),
            batch_size=2,
        )
        one_class_validation.dataset.partition = "validation"  # type: ignore[attr-defined]
        configuration = TrainingConfiguration(
            phase1_learning_rate=0.001,
            phase1_epochs=1,
            phase2_learning_rate=0.0001,
            phase2_epochs=1,
            batch_size=4,
            seed=42,
            scheduler_settings=_scheduler_settings(),
        )
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory) / "failed"
            trainer = Trainer(
                model=_model(),
                training_loader=train_loader,
                validation_loader=one_class_validation,
                configuration=configuration,
                experiment_directory=directory,
                horizontal_flip_enabled=False,
                metadata={},
            )
            with self.assertRaisesRegex(ValueError, "ROC-AUC is undefined"):
                trainer.run()
            history = (directory / "training_history.csv").read_text(encoding="utf-8")
            self.assertIn("failed", history)
            self.assertIn("undefined", history)

        test_dataset = TensorDataset(torch.randn(2, 4), torch.tensor([0.0, 1.0]))
        test_dataset.partition = "test"  # type: ignore[attr-defined]
        with self.assertRaisesRegex(ValueError, "must identify"):
            Trainer(
                model=_model(),
                training_loader=DataLoader(test_dataset, batch_size=2),
                validation_loader=DataLoader(test_dataset, batch_size=2),
                configuration=configuration,
                experiment_directory=Path("unused"),
                horizontal_flip_enabled=False,
                metadata={},
            )

    def test_cpu_resnet18_two_phase_smoke_with_synthetic_data(self) -> None:
        train_inputs = torch.randn(2, 3, 128, 128)
        train_labels = torch.tensor([0.0, 1.0])
        validation_inputs = torch.randn(2, 3, 128, 128)
        validation_labels = torch.tensor([0.0, 1.0])
        train_loader = DataLoader(
            TensorDataset(train_inputs, train_labels), batch_size=2
        )
        validation_loader = DataLoader(
            TensorDataset(validation_inputs, validation_labels), batch_size=2
        )
        train_loader.dataset.partition = "train"  # type: ignore[attr-defined]
        validation_loader.dataset.partition = "validation"  # type: ignore[attr-defined]
        configuration = TrainingConfiguration(
            phase1_learning_rate=0.001,
            phase1_epochs=1,
            phase2_learning_rate=0.0001,
            phase2_epochs=1,
            batch_size=2,
            seed=42,
            scheduler_settings=_scheduler_settings(),
        )
        with TemporaryDirectory() as temporary_directory:
            experiment_directory = Path(temporary_directory) / "resnet18_no_flip"
            trainer = Trainer(
                model=create_model("resnet18", pretrained=False, device="cpu"),
                training_loader=train_loader,
                validation_loader=validation_loader,
                configuration=configuration,
                experiment_directory=experiment_directory,
                horizontal_flip_enabled=False,
                metadata={
                    "experiment_id": "resnet18_no_flip_smoke",
                    "dataset_manifest_hash": "synthetic-dataset",
                    "split_manifest_hash": "synthetic-split",
                    "configuration_snapshot": {"weights": None},
                },
            )

            result = trainer.run()
            loaded = trainer.checkpoints.load(
                result.best_overall_checkpoint, map_location="cpu"
            )
            restored_model = create_model("resnet18", pretrained=False, device="cpu")
            restored_model.load_state_dict(loaded["model_state_dict"])
            validation_result = ValidationEngine("cpu").evaluate(
                restored_model, validation_loader
            )

            self.assertEqual(
                [record.phase for record in result.epochs],
                [1, 2],
            )
            self.assertEqual(loaded["architecture"], "resnet18")
            self.assertEqual(loaded["random_seed"], 42)
            self.assertIsNotNone(validation_result.roc_auc)
            self.assertTrue((experiment_directory / "effective_config.json").is_file())
            self.assertTrue((experiment_directory / "training_history.csv").is_file())
            self.assertTrue((experiment_directory / "environment.json").is_file())
            self.assertTrue(
                (experiment_directory / "experiment_summary.json").is_file()
            )

    def test_trainer_does_not_run_phase2_without_explicit_scheduler_decision(
        self,
    ) -> None:
        train_loader, validation_loader = _data_loaders()
        configuration = TrainingConfiguration(
            phase1_learning_rate=0.001,
            phase1_epochs=1,
            phase2_learning_rate=0.0001,
            phase2_epochs=1,
            batch_size=4,
            seed=42,
            scheduler_settings=SchedulerSettings.unresolved(),
        )

        with TemporaryDirectory() as temporary_directory:
            trainer = Trainer(
                model=_model(),
                training_loader=train_loader,
                validation_loader=validation_loader,
                configuration=configuration,
                experiment_directory=Path(temporary_directory) / "no_decision",
                horizontal_flip_enabled=False,
                metadata={},
            )

            with self.assertRaisesRegex(ValueError, "research decision"):
                trainer.run()


if __name__ == "__main__":
    unittest.main()
