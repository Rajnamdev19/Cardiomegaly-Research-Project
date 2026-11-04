"""Unit tests for reusable training-engine components."""

import tomllib
import unittest
from dataclasses import asdict
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import torch
from PIL import __version__ as pillow_version
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cardiomegaly.models.base import TransferLearningModel
from cardiomegaly.models.trainability import configure_phase1, configure_phase2
from cardiomegaly.training.checkpoint import (
    CheckpointManager,
    create_experiment_directory,
)
from cardiomegaly.training.configuration import (
    TrainingConfigurationError,
    load_training_configuration,
)
from cardiomegaly.training.logging import collect_environment_metadata
from cardiomegaly.training.loss import BCEWithLogitsLossManager
from cardiomegaly.training.optimizer import create_adam_optimizer
from cardiomegaly.training.reproducibility import create_seeded_model, seed_everything
from cardiomegaly.training.scheduler import create_plateau_scheduler
from cardiomegaly.training.trainer import (
    Trainer,
    _capture_random_states,
    _is_better,
    _restore_random_states,
    _validate_checkpoint_device,
)
from cardiomegaly.training.validation import ValidationEngine

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment.toml"


class _TinyNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(3, 4),
            nn.BatchNorm1d(4),
            nn.ReLU(),
            nn.Linear(4, 4),
        )
        self.fc = nn.Linear(4, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.fc(self.features(inputs))


class _ScoreNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(3, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.fc(inputs)


def _tiny_model() -> TransferLearningModel:
    return TransferLearningModel(
        architecture="tiny",
        backbone=_TinyNetwork(),
        classifier_path="fc",
        fine_tuning_modules=("features.3",),
    )


def _partitioned_loader(
    inputs: torch.Tensor,
    labels: torch.Tensor,
    *,
    partition: str,
) -> DataLoader:
    dataset = TensorDataset(inputs, labels)
    dataset.partition = partition  # type: ignore[attr-defined]
    return DataLoader(dataset, batch_size=len(dataset))


class RandomStateRecoveryTests(unittest.TestCase):
    def test_cpu_rng_capture_and_restore(self) -> None:
        torch.manual_seed(19)
        generator = torch.Generator().manual_seed(19)
        expected_generator_state = generator.get_state().clone()
        payload = _capture_random_states("cpu", generator)
        self.assertEqual(payload["training_device"]["type"], "cpu")
        self.assertIsNone(payload["cuda_rng_state"])
        expected_next_values = torch.rand(3)
        self.assertFalse(torch.equal(payload["torch_rng_state"], torch.get_rng_state()))
        generator.manual_seed(20)

        _restore_random_states(
            {"checkpoint_schema_version": 2, **payload},
            device="cpu",
            training_loader_generator=generator,
        )
        self.assertTrue(torch.equal(torch.rand(3), expected_next_values))
        self.assertTrue(torch.equal(generator.get_state(), expected_generator_state))

    def test_cuda_capture_uses_only_selected_device_with_multiple_visible_gpus(
        self,
    ) -> None:
        selected_state = torch.tensor([1, 2], dtype=torch.uint8)
        with (
            patch(
                "cardiomegaly.training.trainer.torch.cuda.is_available",
                return_value=True,
            ),
            patch(
                "cardiomegaly.training.trainer.torch.cuda.get_device_name",
                return_value="NVIDIA Tesla T4",
            ),
            patch(
                "cardiomegaly.training.trainer.torch.cuda.get_device_capability",
                return_value=(7, 5),
            ),
            patch(
                "cardiomegaly.training.trainer.torch.cuda.device_count",
                return_value=2,
            ),
            patch(
                "cardiomegaly.training.trainer.torch.cuda.get_rng_state",
                return_value=selected_state,
            ) as get_cuda_state,
        ):
            payload = _capture_random_states("cuda:0", None)

        get_cuda_state.assert_called_once_with(torch.device("cuda:0"))
        self.assertEqual(payload["training_device"]["index"], 0)
        self.assertTrue(torch.equal(payload["cuda_rng_state"], selected_state))

    def test_cuda_rng_restoration_targets_selected_device_with_one_visible_gpu(
        self,
    ) -> None:
        payload = {
            "checkpoint_schema_version": 2,
            **_capture_random_states("cpu", None),
            "training_device": {
                "type": "cuda",
                "index": 1,
                "name": "NVIDIA Tesla T4",
                "capability": [7, 5],
            },
            "cuda_rng_state": torch.tensor([3, 4], dtype=torch.uint8),
        }
        with (
            patch(
                "cardiomegaly.training.trainer.torch.cuda.is_available",
                return_value=True,
            ),
            patch(
                "cardiomegaly.training.trainer.torch.cuda.get_device_name",
                return_value="NVIDIA Tesla T4",
            ),
            patch(
                "cardiomegaly.training.trainer.torch.cuda.get_device_capability",
                return_value=(7, 5),
            ),
            patch(
                "cardiomegaly.training.trainer.torch.cuda.device_count",
                return_value=1,
            ),
            patch("cardiomegaly.training.trainer.torch.set_rng_state"),
            patch(
                "cardiomegaly.training.trainer.torch.cuda.set_rng_state"
            ) as set_cuda_state,
            patch(
                "cardiomegaly.training.trainer.torch.cuda.set_rng_state_all"
            ) as set_all,
        ):
            _restore_random_states(payload, device="cuda:0")

        set_cuda_state.assert_called_once()
        args, kwargs = set_cuda_state.call_args
        self.assertTrue(torch.equal(args[0], payload["cuda_rng_state"]))
        self.assertEqual(kwargs["device"], torch.device("cuda:0"))
        set_all.assert_not_called()

    def test_legacy_multi_gpu_rng_state_is_rejected_as_ambiguous(self) -> None:
        with self.assertRaisesRegex(ValueError, "Legacy checkpoint.*ambiguous"):
            _validate_checkpoint_device(
                {
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": [torch.tensor([1]), torch.tensor([2])],
                },
                "cuda:0",
            )

    def test_cpu_cuda_cross_device_resume_is_rejected(self) -> None:
        cpu_payload = {
            "checkpoint_schema_version": 2,
            **_capture_random_states("cpu", None),
        }
        with self.assertRaisesRegex(ValueError, "CPU-to-CUDA RNG continuity"):
            _validate_checkpoint_device(cpu_payload, "cuda:0")

    def test_cuda_cpu_cross_device_resume_is_rejected(self) -> None:
        payload = {
            "checkpoint_schema_version": 2,
            **_capture_random_states("cpu", None),
            "training_device": {
                "type": "cuda",
                "index": 0,
                "name": "NVIDIA Tesla T4",
                "capability": [7, 5],
            },
            "cuda_rng_state": torch.tensor([1], dtype=torch.uint8),
        }
        with self.assertRaisesRegex(ValueError, "cross-device RNG continuity"):
            _validate_checkpoint_device(payload, "cpu")

    def test_seed_mismatch_is_rejected_before_restoring_checkpoint(self) -> None:
        configuration = load_training_configuration(CONFIG_PATH)
        trainer = object.__new__(Trainer)
        trainer.device = torch.device("cpu")
        trainer.model = Mock(architecture="resnet18")
        trainer.training_loader = Mock(generator=None)
        trainer.horizontal_flip_enabled = False
        trainer.experiment_id = "run"
        trainer.configuration = configuration
        trainer.scheduler_settings = configuration.scheduler_settings
        payload = {
            "checkpoint_schema_version": 2,
            **_capture_random_states("cpu", None),
            "architecture": "resnet18",
            "horizontal_flip_enabled": False,
            "experiment_id": "run",
            "training_configuration": asdict(configuration),
            "scheduler_settings": asdict(configuration.scheduler_settings),
            "random_seed": configuration.seed + 1,
        }
        with self.assertRaisesRegex(ValueError, "random seed"):
            trainer._restore(payload)
        payload.pop("random_seed")
        with self.assertRaisesRegex(ValueError, "missing its configured random seed"):
            trainer._restore(payload)
        trainer.model.load_state_dict.assert_not_called()

    def test_phase_two_optimizer_and_scheduler_state_recover_without_training(
        self,
    ) -> None:
        configuration = load_training_configuration(CONFIG_PATH)
        model = _tiny_model()
        configure_phase2(model)
        source_optimizer = create_adam_optimizer(
            model,
            learning_rate=configuration.phase2_learning_rate,
        )
        optimizer_state = source_optimizer.state_dict()
        for parameter_id, parameter in zip(
            optimizer_state["param_groups"][0]["params"],
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            strict=True,
        ):
            optimizer_state["state"][parameter_id] = {
                "step": torch.tensor(3.0),
                "exp_avg": torch.full_like(parameter, 0.25),
                "exp_avg_sq": torch.full_like(parameter, 0.5),
            }
        source_scheduler = create_plateau_scheduler(
            source_optimizer,
            configuration.scheduler_settings,
        )
        source_scheduler.step(0.75)
        generator = torch.Generator().manual_seed(7)
        payload = {
            "checkpoint_schema_version": 2,
            **_capture_random_states("cpu", generator),
            "architecture": "tiny",
            "horizontal_flip_enabled": False,
            "experiment_id": "run",
            "training_configuration": asdict(configuration),
            "scheduler_settings": asdict(configuration.scheduler_settings),
            "random_seed": configuration.seed,
            "phase": 2,
            "epoch": 4,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer_state,
            "scheduler_state_dict": source_scheduler.state_dict(),
            "best_by_phase": {1: None, 2: (0.8, 0.4)},
            "best_overall": (0.8, 0.4),
            "phase_durations": {1: 1.0, 2: 2.0},
            "dataset_manifest_hash": None,
            "split_manifest_hash": None,
        }
        trainer = object.__new__(Trainer)
        trainer.device = torch.device("cpu")
        trainer.model = _tiny_model()
        trainer.training_loader = Mock(generator=generator)
        trainer.horizontal_flip_enabled = False
        trainer.experiment_id = "run"
        trainer.configuration = configuration
        trainer.scheduler_settings = configuration.scheduler_settings
        trainer.metadata = {}

        phase, epoch, optimizer, scheduler = trainer._restore(payload)

        self.assertEqual((phase, epoch), (2, 5))
        self.assertIsNotNone(optimizer)
        self.assertIsNotNone(scheduler)
        assert optimizer is not None
        assert scheduler is not None
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.0001)
        self.assertEqual(len(optimizer.state), len(optimizer.param_groups[0]["params"]))
        self.assertEqual(scheduler.state_dict(), source_scheduler.state_dict())


class TrainingLossTests(unittest.TestCase):
    def test_loss_matches_bce_with_logits_and_normalizes_target_shape(self) -> None:
        logits = torch.tensor([[-2.0], [1.5]], requires_grad=True)
        targets = torch.tensor([0, 1])
        manager = BCEWithLogitsLossManager()

        loss = manager.compute(logits, targets)
        expected = nn.BCEWithLogitsLoss()(
            logits, torch.tensor([[0.0], [1.0]], dtype=torch.float32)
        )

        self.assertTrue(torch.allclose(loss, expected))
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_loss_is_stable_and_rejects_incompatible_shapes(self) -> None:
        manager = BCEWithLogitsLossManager()
        loss = manager.compute(
            torch.tensor([[-1000.0], [1000.0]]),
            torch.tensor([0.0, 1.0]),
        )

        self.assertTrue(torch.isfinite(loss))
        with self.assertRaisesRegex(ValueError, "shape"):
            manager.compute(torch.zeros(2, 1), torch.zeros(3))
        with self.assertRaisesRegex(ValueError, "Binary targets"):
            manager.compute(torch.zeros(2, 1), torch.tensor([0.0, 0.5]))


class OptimizerAndSchedulerTests(unittest.TestCase):
    def test_optimizer_contains_only_trainable_parameters_at_requested_rate(
        self,
    ) -> None:
        model = _tiny_model()
        configure_phase1(model)
        optimizer = create_adam_optimizer(model, learning_rate=0.001)
        optimized = {
            id(parameter)
            for group in optimizer.param_groups
            for parameter in group["params"]
        }

        self.assertEqual(
            optimized, {id(parameter) for parameter in model.classifier.parameters()}
        )
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.001)

    def test_phase_transition_creates_fresh_optimizer_for_new_parameters(self) -> None:
        model = _tiny_model()
        configure_phase1(model)
        phase1_optimizer = create_adam_optimizer(model, learning_rate=0.001)
        configure_phase2(model)
        phase2_optimizer = create_adam_optimizer(model, learning_rate=0.0001)

        phase1_parameters = {
            id(parameter)
            for group in phase1_optimizer.param_groups
            for parameter in group["params"]
        }
        phase2_parameters = {
            id(parameter)
            for group in phase2_optimizer.param_groups
            for parameter in group["params"]
        }
        self.assertNotEqual(phase1_optimizer, phase2_optimizer)
        self.assertTrue(phase2_parameters > phase1_parameters)
        self.assertEqual(phase2_optimizer.param_groups[0]["lr"], 0.0001)

    def test_scheduler_configuration_matches_approved_protocol_for_all_conditions(
        self,
    ) -> None:
        configuration = load_training_configuration(CONFIG_PATH)

        self.assertEqual(configuration.total_epochs, 15)
        self.assertEqual(configuration.phase1_learning_rate, 0.001)
        self.assertEqual(configuration.phase2_learning_rate, 0.0001)
        settings = configuration.scheduler_settings
        self.assertTrue(settings.is_resolved)
        expected = {
            "mode": "min",
            "factor": 0.5,
            "patience": 3,
            "threshold": 0.0001,
            "threshold_mode": "rel",
            "cooldown": 0,
            "min_lr": 0.0000001,
            "eps": 0.00000001,
        }
        self.assertEqual(settings.torch_arguments(), expected)

        with CONFIG_PATH.open("rb") as config_file:
            config = tomllib.load(config_file)
        architectures = config["models"]["architectures"]
        flip_conditions = config["augmentation"]["horizontal_flip_conditions"]
        self.assertEqual(len(architectures) * len(flip_conditions), 6)
        self.assertEqual(
            config["training"]["monitor"],
            "validation_loss",
        )
        self.assertEqual(config["training"]["scheduler_phase"], 2)
        for _architecture in architectures:
            for _flip_enabled in flip_conditions:
                self.assertEqual(
                    load_training_configuration(
                        CONFIG_PATH
                    ).scheduler_settings.torch_arguments(),
                    expected,
                )

    def test_scheduler_uses_validation_loss_and_reports_rate_changes(self) -> None:
        parameter = nn.Parameter(torch.ones(()))
        optimizer = torch.optim.Adam([parameter], lr=0.01)
        settings = load_training_configuration(CONFIG_PATH).scheduler_settings
        scheduler = create_plateau_scheduler(optimizer, settings)

        scheduler.step(1.0)
        unchanged_steps = [scheduler.step(1.0) for _ in range(3)]
        reduced = scheduler.step(1.0)

        self.assertTrue(all(not step.changed for step in unchanged_steps))
        self.assertTrue(reduced.changed)
        self.assertEqual(reduced.learning_rate, 0.005)

    def test_scheduler_configuration_rejects_each_missing_required_parameter(
        self,
    ) -> None:
        source = CONFIG_PATH.read_text(encoding="utf-8")
        required_lines = (
            'mode = "min"\n',
            "factor = 0.5\n",
            "patience = 3\n",
            "threshold = 0.0001\n",
            'threshold_mode = "rel"\n',
            "cooldown = 0\n",
            "min_lr = 0.0000001\n",
            "eps = 0.00000001\n",
        )
        with TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "experiment.toml"
            for line in required_lines:
                with self.subTest(missing=line.strip()):
                    config_path.write_text(
                        source.replace(line, "", 1), encoding="utf-8"
                    )
                    with self.assertRaises(TrainingConfigurationError):
                        load_training_configuration(config_path)

    def test_scheduler_configuration_rejects_invalid_ranges(self) -> None:
        invalid_values = (
            ("factor = 0.5", "factor = 1.0"),
            ("patience = 3", "patience = -1"),
            ("threshold = 0.0001", "threshold = -0.1"),
            ("cooldown = 0", "cooldown = -1"),
            ("min_lr = 0.0000001", "min_lr = -0.1"),
            ("eps = 0.00000001", "eps = -0.1"),
        )
        source = CONFIG_PATH.read_text(encoding="utf-8")
        with TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "experiment.toml"
            for old, new in invalid_values:
                with self.subTest(invalid=new):
                    config_path.write_text(
                        source.replace(old, new, 1), encoding="utf-8"
                    )
                    with self.assertRaises(TrainingConfigurationError):
                        load_training_configuration(config_path)

    def test_best_checkpoint_compares_auc_then_validation_loss(self) -> None:
        self.assertTrue(_is_better((0.81, 0.7), (0.80, 0.1)))
        self.assertTrue(_is_better((0.80, 0.09), (0.80, 0.1)))
        self.assertFalse(_is_better((0.80, 0.11), (0.80, 0.1)))


class ValidationTests(unittest.TestCase):
    def test_validation_is_gradient_free_and_returns_loss_and_auc(self) -> None:
        model = TransferLearningModel(
            architecture="score",
            backbone=_ScoreNetwork(),
            classifier_path="fc",
            fine_tuning_modules=(),
        )
        with torch.no_grad():
            model.classifier.weight.copy_(torch.tensor([[1.0, 0.0, 0.0]]))
            model.classifier.bias.zero_()
        inputs = torch.tensor(
            [[-2.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
        )
        labels = torch.tensor([0.0, 0.0, 1.0, 1.0])
        loader = _partitioned_loader(inputs, labels, partition="validation")

        result = ValidationEngine("cpu").evaluate(model, loader)

        self.assertFalse(model.training)
        self.assertTrue(torch.isfinite(torch.tensor(result.loss)))
        self.assertEqual(result.roc_auc, 1.0)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        self.assertEqual(tuple(result.logits.shape), (4, 1))

    def test_validation_with_one_class_marks_auc_undefined(self) -> None:
        model = _tiny_model()
        loader = _partitioned_loader(
            torch.randn(2, 3), torch.zeros(2), partition="validation"
        )

        result = ValidationEngine("cpu").evaluate(model, loader)

        self.assertIsNone(result.roc_auc)
        self.assertEqual(result.roc_auc_status, "undefined_single_class")

    def test_auc_rejects_non_binary_or_non_finite_values(self) -> None:
        from cardiomegaly.training.validation import binary_roc_auc

        with self.assertRaisesRegex(ValueError, "only 0 and 1"):
            binary_roc_auc(torch.tensor([0.1, 0.9]), torch.tensor([0.0, 0.5]))
        with self.assertRaisesRegex(ValueError, "finite"):
            binary_roc_auc(torch.tensor([float("nan"), 0.9]), torch.tensor([0.0, 1.0]))

    def test_validation_rejects_non_finite_model_outputs(self) -> None:
        class InvalidModel(_tiny_model().__class__):
            def forward(self, inputs: torch.Tensor) -> torch.Tensor:
                return torch.full((len(inputs), 1), float("nan"))

        model = InvalidModel(
            architecture="tiny",
            backbone=_TinyNetwork(),
            classifier_path="fc",
            fine_tuning_modules=("features.3",),
        )
        loader = _partitioned_loader(
            torch.randn(2, 3), torch.tensor([0.0, 1.0]), partition="validation"
        )

        with self.assertRaisesRegex(ValueError, "non-finite"):
            ValidationEngine("cpu").evaluate(model, loader)

    def test_validation_requires_explicit_validation_partition(self) -> None:
        model = _tiny_model()
        inputs = torch.randn(2, 3)
        labels = torch.tensor([0.0, 1.0])
        engine = ValidationEngine("cpu")

        for partition in (None, "train", "test", "unknown"):
            with self.subTest(partition=partition):
                dataset = TensorDataset(inputs, labels)
                if partition is not None:
                    dataset.partition = partition  # type: ignore[attr-defined]
                loader = DataLoader(dataset, batch_size=2)
                with self.assertRaisesRegex(ValueError, "must identify"):
                    engine.evaluate(model, loader)


class CheckpointAndReproducibilityTests(unittest.TestCase):
    def test_environment_records_git_commit_and_dirty_state(self) -> None:
        with patch(
            "cardiomegaly.training.logging.subprocess.run",
            side_effect=(
                CompletedProcess(
                    args=["git", "rev-parse"],
                    returncode=0,
                    stdout="a" * 40 + "\n",
                    stderr="",
                ),
                CompletedProcess(
                    args=["git", "status"],
                    returncode=0,
                    stdout=" M docs/README.md\n",
                    stderr="",
                ),
            ),
        ):
            metadata = collect_environment_metadata()

        self.assertEqual(metadata["git_commit"], "a" * 40)
        self.assertEqual(metadata["git_commit_status"], "available")
        self.assertTrue(metadata["git_worktree_dirty"])
        self.assertEqual(metadata["git_worktree_status"], "available")
        self.assertEqual(metadata["pillow"], pillow_version)

    def test_environment_marks_git_unavailable_instead_of_claiming_a_revision(
        self,
    ) -> None:
        with patch(
            "cardiomegaly.training.logging.subprocess.run",
            side_effect=FileNotFoundError("git executable not found"),
        ):
            metadata = collect_environment_metadata()

        self.assertIsNone(metadata["git_commit"])
        self.assertEqual(metadata["git_commit_status"], "git_unavailable")
        self.assertIsNone(metadata["git_worktree_dirty"])

    def test_experiment_directories_have_distinct_condition_names_and_ids(
        self,
    ) -> None:
        with TemporaryDirectory() as temporary_directory:
            no_flip_id, no_flip = create_experiment_directory(
                Path(temporary_directory),
                architecture="resnet18",
                horizontal_flip_enabled=False,
            )
            flip_id, flip = create_experiment_directory(
                Path(temporary_directory),
                architecture="resnet18",
                horizontal_flip_enabled=True,
            )

        self.assertIn("resnet18_no_flip_", no_flip_id)
        self.assertIn("resnet18_horizontal_flip_", flip_id)
        self.assertNotEqual(no_flip, flip)
        self.assertNotEqual(no_flip_id, flip_id)

    def test_checkpoint_round_trip_and_atomic_save(self) -> None:
        model = _tiny_model()
        payload = {
            "model_state_dict": model.state_dict(),
            "phase": 1,
            "epoch": 1,
            "architecture": "tiny",
        }
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "checkpoint.pth"
            manager = CheckpointManager()
            manager.save(path, payload)
            loaded = manager.load(path, map_location="cpu")

            self.assertEqual(loaded["phase"], 1)
            self.assertTrue(path.is_file())
            self.assertFalse(path.with_suffix(".tmp").exists())
            restored_model = _tiny_model()
            restored_model.load_state_dict(loaded["model_state_dict"])
            for expected, actual in zip(
                model.parameters(), restored_model.parameters(), strict=True
            ):
                self.assertTrue(torch.equal(expected, actual))

    def test_seeded_model_initialization_is_reproducible(self) -> None:
        first = create_seeded_model("resnet18", seed=42, pretrained=False)
        second = create_seeded_model("resnet18", seed=42, pretrained=False)

        self.assertTrue(
            torch.equal(
                next(first.parameters()),
                next(second.parameters()),
            )
        )

    def test_seed_everything_repeats_actual_training_augmentation(self) -> None:
        from PIL import Image

        from cardiomegaly.data.configuration import load_data_pipeline_config
        from cardiomegaly.data.preprocessing import build_image_transform

        config = load_data_pipeline_config(CONFIG_PATH).preprocessing
        transform = build_image_transform(
            config,
            training=True,
            horizontal_flip_enabled=True,
        )
        image = Image.frombytes("L", (128, 128), bytes(range(256)) * 64).convert("RGB")

        seed_everything(42)
        first = transform(image)
        seed_everything(42)
        second = transform(image)

        self.assertTrue(torch.equal(first, second))


if __name__ == "__main__":
    unittest.main()
