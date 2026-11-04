"""Reusable two-phase trainer with validation-only model selection."""

from __future__ import annotations

import hashlib
import random
import time
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from cardiomegaly.data.configuration import load_data_pipeline_config
from cardiomegaly.models.base import TransferLearningModel
from cardiomegaly.models.configuration import load_model_configuration
from cardiomegaly.models.factory import create_configured_model
from cardiomegaly.models.trainability import configure_phase1, configure_phase2
from cardiomegaly.training.checkpoint import CheckpointManager
from cardiomegaly.training.configuration import (
    SchedulerSettings,
    TrainingConfiguration,
    TrainingConfigurationError,
    load_training_configuration,
)
from cardiomegaly.training.logging import (
    EpochRecord,
    ExperimentLogger,
    collect_environment_metadata,
)
from cardiomegaly.training.loss import BCEWithLogitsLossManager, validate_logits
from cardiomegaly.training.optimizer import create_adam_optimizer
from cardiomegaly.training.reproducibility import seed_everything
from cardiomegaly.training.scheduler import PlateauScheduler, create_plateau_scheduler
from cardiomegaly.training.validation import ValidationEngine, ValidationResult

CHECKPOINT_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class ExperimentResult:
    """Structured result from completed or resumed training."""

    experiment_id: str
    architecture: str
    horizontal_flip_enabled: bool
    epochs: tuple[EpochRecord, ...]
    best_overall_checkpoint: Path
    best_validation_roc_auc: float
    best_validation_loss: float


class Trainer:
    """Orchestrate Phase 1/2 optimization and validation checkpointing.

    A fresh Adam optimizer is used at the Phase 2 transition so newly
    trainable backbone parameters begin with empty optimizer state.
    """

    def __init__(
        self,
        *,
        model: TransferLearningModel,
        training_loader: DataLoader[tuple[Tensor, Tensor]],
        validation_loader: DataLoader[tuple[Tensor, Tensor]],
        configuration: TrainingConfiguration,
        experiment_directory: Path,
        horizontal_flip_enabled: bool,
        metadata: dict[str, Any],
        device: str | torch.device = "cpu",
        scheduler_settings: SchedulerSettings | None = None,
    ) -> None:
        training_partition = getattr(training_loader.dataset, "partition", None)
        if training_partition != "train":
            raise ValueError(
                "Training DataLoader must identify its dataset as 'train'; "
                f"got {training_partition!r}"
            )
        validation_partition = getattr(validation_loader.dataset, "partition", None)
        if validation_partition != "validation":
            raise ValueError(
                "Validation DataLoader must identify its dataset as 'validation'; "
                f"got {validation_partition!r}"
            )
        if training_loader.batch_size != configuration.batch_size:
            raise ValueError(
                f"Training DataLoader batch size {training_loader.batch_size} does not "
                f"match configured batch size {configuration.batch_size}"
            )
        self.model = model
        self.training_loader = training_loader
        self.validation_loader = validation_loader
        self.configuration = configuration
        self.experiment_directory = Path(experiment_directory)
        self.horizontal_flip_enabled = horizontal_flip_enabled
        self.metadata = dict(metadata)
        self.device = torch.device(device)
        self.scheduler_settings = scheduler_settings or configuration.scheduler_settings
        self.loss_manager = BCEWithLogitsLossManager()
        self.validation_engine = ValidationEngine(self.device)
        self.checkpoints = CheckpointManager()
        self.logger = ExperimentLogger(self.experiment_directory)
        self.experiment_id = str(
            self.metadata.get("experiment_id", self.experiment_directory.name)
        )
        self.model.to(self.device)
        self._epoch_records: list[EpochRecord] = []
        self._phase_durations = {1: 0.0, 2: 0.0}
        self._best_by_phase: dict[int, tuple[float, float] | None] = {
            1: None,
            2: None,
        }
        self._best_overall: tuple[float, float] | None = None

    @classmethod
    def from_experiment_config(
        cls,
        *,
        config_path: Path,
        architecture: str,
        training_loader: DataLoader[tuple[Tensor, Tensor]],
        validation_loader: DataLoader[tuple[Tensor, Tensor]],
        experiment_directory: Path,
        horizontal_flip_enabled: bool,
        metadata: dict[str, Any],
        device: str | torch.device = "cpu",
    ) -> Trainer:
        """Seed then construct the configured model; reject unresolved research
        scheduler settings before any pretrained weights can be requested.
        """
        training_configuration = load_training_configuration(config_path)
        if not training_configuration.scheduler_settings.is_resolved:
            raise TrainingConfigurationError(
                "Research training is blocked until ReduceLROnPlateau "
                "parameters receive an explicit research decision"
            )
        model_configuration = load_model_configuration(config_path)
        data_configuration = load_data_pipeline_config(config_path)
        split_manifest = data_configuration.split_manifest_path
        dataset_manifest = data_configuration.dataset_manifest_path
        if not split_manifest.is_file():
            raise FileNotFoundError(f"Split manifest does not exist: {split_manifest}")
        if not dataset_manifest.is_file():
            raise FileNotFoundError(
                f"Audited dataset manifest does not exist: {dataset_manifest}"
            )
        source_config = Path(config_path).resolve()
        try:
            config_bytes = source_config.read_bytes()
            config_snapshot = tomllib.loads(config_bytes.decode("utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
            raise ValueError(
                f"Cannot snapshot experiment configuration: {error}"
            ) from error
        seed_everything(training_configuration.seed)
        model = create_configured_model(
            model_configuration, architecture, device=device
        )
        resolved_metadata = dict(metadata)
        resolved_metadata.setdefault(
            "initialization", model_configuration.initialization
        )
        resolved_metadata.setdefault(
            "configuration_snapshot",
            {
                "configuration": config_snapshot,
                "source_config": source_config.name,
                "source_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            },
        )
        resolved_metadata.setdefault("split_manifest_path", str(split_manifest))
        resolved_metadata.setdefault("dataset_manifest_path", str(dataset_manifest))
        return cls(
            model=model,
            training_loader=training_loader,
            validation_loader=validation_loader,
            configuration=training_configuration,
            experiment_directory=experiment_directory,
            horizontal_flip_enabled=horizontal_flip_enabled,
            metadata=resolved_metadata,
            device=device,
        )

    def run(self, *, resume_from: Path | None = None) -> ExperimentResult:
        """Run configured epochs, requiring resolved scheduler settings."""
        if not self.scheduler_settings.is_resolved:
            raise ValueError(
                "Phase 2 cannot run until ReduceLROnPlateau parameters receive "
                "an explicit research decision"
            )
        seed_everything(self.configuration.seed)
        if resume_from is None:
            self._prepare_new_experiment()
            next_phase = 1
            next_epoch = 1
            optimizer: torch.optim.Adam | None = None
            scheduler: PlateauScheduler | None = None
            resumed_checkpoint_phase: int | None = None
        else:
            self._prepare_resume(resume_from)
            payload = self.checkpoints.load(resume_from, map_location=self.device)
            resumed_checkpoint_phase = int(payload["phase"])
            next_phase, next_epoch, optimizer, scheduler = self._restore(payload)

        self.model.to(self.device)
        self._run_phase(
            phase=1,
            start_epoch=next_epoch
            if next_phase == 1
            else self.configuration.phase1_epochs + 1,
            optimizer=optimizer if next_phase == 1 else None,
            scheduler=None,
        )

        if next_phase == 1 or resumed_checkpoint_phase == 1:
            self._restore_best_phase1_weights()

        if next_phase <= 2:
            phase2_start_epoch = next_epoch if next_phase == 2 else 1
            self._run_phase(
                phase=2,
                start_epoch=phase2_start_epoch,
                optimizer=optimizer if next_phase == 2 else None,
                scheduler=scheduler if next_phase == 2 else None,
            )

        best_path = self.experiment_directory / "best_overall.pth"
        if not best_path.is_file() or self._best_overall is None:
            raise RuntimeError(
                "Training completed without a checkpoint; validation ROC-AUC "
                "must be defined"
            )
        self.logger.write_json(
            "experiment_summary.json",
            {
                "experiment_id": self.experiment_id,
                "architecture": self.model.architecture,
                "horizontal_flip_enabled": self.horizontal_flip_enabled,
                "best_checkpoint": best_path.name,
                "best_validation_roc_auc": self._best_overall[0],
                "best_validation_loss": self._best_overall[1],
                "epochs_recorded_this_run": len(self._epoch_records),
                "test_evaluated": False,
            },
        )
        return ExperimentResult(
            experiment_id=self.experiment_id,
            architecture=self.model.architecture,
            horizontal_flip_enabled=self.horizontal_flip_enabled,
            epochs=tuple(self._epoch_records),
            best_overall_checkpoint=best_path,
            best_validation_roc_auc=self._best_overall[0],
            best_validation_loss=self._best_overall[1],
        )

    def _restore_best_phase1_weights(self) -> None:
        """Start Phase 2 from the selected Phase 1 model, not the last epoch."""
        best_path = self.experiment_directory / "best_phase1.pth"
        if not best_path.is_file():
            raise FileNotFoundError(f"Best Phase 1 checkpoint is missing: {best_path}")
        payload = self.checkpoints.load(best_path, map_location=self.device)
        if (
            payload.get("phase") != 1
            or payload.get("architecture") != self.model.architecture
            or payload.get("experiment_id") != self.experiment_id
            or payload.get("horizontal_flip_enabled") != self.horizontal_flip_enabled
        ):
            raise ValueError("Best Phase 1 checkpoint does not match this run")
        self.model.load_state_dict(payload["model_state_dict"])

    def _prepare_new_experiment(self) -> None:
        if self.experiment_directory.exists():
            if any(self.experiment_directory.iterdir()):
                raise FileExistsError(
                    f"Refusing to overwrite experiment directory "
                    f"{self.experiment_directory}"
                )
        else:
            self.experiment_directory.mkdir(parents=True)
        environment = self.metadata.get(
            "environment", collect_environment_metadata(self.device)
        )
        configuration_snapshot = self.metadata.get(
            "configuration_snapshot", asdict(self.configuration)
        )
        effective = {
            "experiment_id": self.experiment_id,
            "architecture": self.model.architecture,
            "initialization": self.metadata.get("initialization", "unspecified"),
            "horizontal_flip_enabled": self.horizontal_flip_enabled,
            "seed": self.configuration.seed,
            "batch_size": self.configuration.batch_size,
            "configuration": configuration_snapshot,
            "dataset_manifest_hash": self._manifest_hash("dataset"),
            "split_manifest_hash": self._manifest_hash("split"),
        }
        self.logger.write_initial_json("effective_config.json", effective)
        self.logger.write_initial_json("environment.json", environment)

    def _prepare_resume(self, resume_from: Path) -> None:
        source = Path(resume_from).resolve()
        if source.parent != self.experiment_directory.resolve():
            raise ValueError("Resume checkpoint must be in this experiment directory")
        if not source.is_file():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {source}")

    def _manifest_hash(self, manifest: str) -> str | None:
        hash_key = f"{manifest}_manifest_hash"
        path_key = f"{manifest}_manifest_path"
        if self.metadata.get(hash_key) is not None:
            return str(self.metadata[hash_key])
        manifest_path = self.metadata.get(path_key)
        if manifest_path is None:
            return None
        path = Path(manifest_path)
        digest = hashlib.sha256()
        try:
            with path.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(block)
        except OSError as error:
            raise OSError(f"Cannot hash {manifest} manifest {path}: {error}") from error
        return digest.hexdigest()

    def _run_phase(
        self,
        *,
        phase: int,
        start_epoch: int,
        optimizer: torch.optim.Adam | None,
        scheduler: PlateauScheduler | None,
    ) -> None:
        final_epoch = (
            self.configuration.phase1_epochs
            if phase == 1
            else self.configuration.phase2_epochs
        )
        if start_epoch > final_epoch:
            return
        if phase == 1:
            configure_phase1(self.model)
            learning_rate = self.configuration.phase1_learning_rate
        else:
            configure_phase2(self.model)
            learning_rate = self.configuration.phase2_learning_rate
        if optimizer is None:
            optimizer = create_adam_optimizer(self.model, learning_rate=learning_rate)
        if phase == 2 and scheduler is None:
            scheduler = create_plateau_scheduler(optimizer, self.scheduler_settings)

        for epoch in range(start_epoch, final_epoch + 1):
            epoch_started = time.perf_counter()
            training_loss: float | None = None
            validation: ValidationResult | None = None
            learning_rate_before_scheduler = float(optimizer.param_groups[0]["lr"])
            learning_rate_changed: bool | None = False
            try:
                training_loss = self._train_epoch(optimizer)
                validation = self.validation_engine.evaluate(
                    self.model, self.validation_loader
                )
                if scheduler is not None:
                    scheduler_result = scheduler.step(validation.loss)
                    learning_rate_before_scheduler = (
                        scheduler_result.previous_learning_rate
                    )
                    learning_rate_changed = scheduler_result.changed
                if validation.roc_auc is None:
                    raise ValueError(
                        "Validation ROC-AUC is undefined because validation "
                        "does not contain both classes"
                    )
                current_lr = float(optimizer.param_groups[0]["lr"])
                epoch_duration = time.perf_counter() - epoch_started
                self._phase_durations[phase] += epoch_duration
                record = EpochRecord(
                    experiment_id=self.experiment_id,
                    architecture=self.model.architecture,
                    horizontal_flip_enabled=self.horizontal_flip_enabled,
                    phase=phase,
                    epoch=epoch,
                    training_loss=training_loss,
                    validation_loss=validation.loss,
                    validation_roc_auc=validation.roc_auc,
                    learning_rate=current_lr,
                    learning_rate_before_scheduler=learning_rate_before_scheduler,
                    learning_rate_changed=learning_rate_changed,
                    epoch_duration_seconds=epoch_duration,
                    cumulative_phase_duration_seconds=self._phase_durations[phase],
                    status="completed",
                )
                self._save_epoch_checkpoints(
                    phase=phase,
                    epoch=epoch,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    validation=validation,
                )
                self.logger.record(record)
                self._epoch_records.append(record)
            except Exception as error:
                epoch_duration = time.perf_counter() - epoch_started
                self._phase_durations[phase] += epoch_duration
                self.logger.record(
                    EpochRecord(
                        experiment_id=self.experiment_id,
                        architecture=self.model.architecture,
                        horizontal_flip_enabled=self.horizontal_flip_enabled,
                        phase=phase,
                        epoch=epoch,
                        training_loss=training_loss,
                        validation_loss=(
                            None if validation is None else validation.loss
                        ),
                        validation_roc_auc=(
                            None if validation is None else validation.roc_auc
                        ),
                        learning_rate=float(optimizer.param_groups[0]["lr"]),
                        learning_rate_before_scheduler=learning_rate_before_scheduler,
                        learning_rate_changed=learning_rate_changed,
                        epoch_duration_seconds=epoch_duration,
                        cumulative_phase_duration_seconds=self._phase_durations[phase],
                        status="failed",
                        error=f"{type(error).__name__}: {error}",
                    )
                )
                raise

    def _train_epoch(self, optimizer: torch.optim.Adam) -> float:
        self.model.train()
        weighted_loss = 0.0
        sample_count = 0
        for inputs, targets in self.training_loader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            logits = self.model(inputs)
            validate_logits(logits, inputs.shape[0])
            loss = self.loss_manager.compute(logits, targets)
            if not torch.isfinite(loss):
                raise ValueError("Training loss is non-finite")
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            count = inputs.shape[0]
            weighted_loss += float(loss.detach().item()) * count
            sample_count += count
        if sample_count == 0:
            raise ValueError("Training DataLoader produced no samples")
        return weighted_loss / sample_count

    def _save_epoch_checkpoints(
        self,
        *,
        phase: int,
        epoch: int,
        optimizer: torch.optim.Adam,
        scheduler: PlateauScheduler | None,
        validation: ValidationResult,
    ) -> None:
        if validation.roc_auc is None:
            raise ValueError("Cannot select a checkpoint without validation ROC-AUC")
        score = (validation.roc_auc, validation.loss)
        phase_best_improved = _is_better(score, self._best_by_phase[phase])
        overall_best_improved = _is_better(score, self._best_overall)
        if phase_best_improved:
            self._best_by_phase[phase] = score
        if overall_best_improved:
            self._best_overall = score
        payload = self._checkpoint_payload(
            phase=phase,
            epoch=epoch,
            optimizer=optimizer,
            scheduler=scheduler,
            validation=validation,
        )
        if phase_best_improved:
            self.checkpoints.save(
                self.experiment_directory / f"best_phase{phase}.pth", payload
            )
        if overall_best_improved:
            self.checkpoints.save(
                self.experiment_directory / "best_overall.pth", payload
            )
        self.checkpoints.save(
            self.experiment_directory / "latest_checkpoint.pth", payload
        )

    def _checkpoint_payload(
        self,
        *,
        phase: int,
        epoch: int,
        optimizer: torch.optim.Adam,
        scheduler: PlateauScheduler | None,
        validation: ValidationResult,
    ) -> dict[str, Any]:
        return {
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": (
                None if scheduler is None else scheduler.state_dict()
            ),
            "epoch": epoch,
            "phase": phase,
            "best_validation_roc_auc": validation.roc_auc,
            "validation_loss": validation.loss,
            "architecture": self.model.architecture,
            "horizontal_flip_enabled": self.horizontal_flip_enabled,
            "experiment_id": self.experiment_id,
            "configuration_snapshot": self.metadata.get(
                "configuration_snapshot", asdict(self.configuration)
            ),
            "training_configuration": asdict(self.configuration),
            "scheduler_settings": asdict(self.scheduler_settings),
            "random_seed": self.configuration.seed,
            "dataset_manifest_hash": self._manifest_hash("dataset"),
            "split_manifest_hash": self._manifest_hash("split"),
            "environment": self.metadata.get(
                "environment", collect_environment_metadata(self.device)
            ),
            "best_by_phase": self._best_by_phase,
            "best_overall": self._best_overall,
            "phase_durations": self._phase_durations,
            **_capture_random_states(
                self.device,
                self.training_loader.generator,
            ),
        }

    def _restore(
        self,
        payload: dict[str, Any],
    ) -> tuple[int, int, torch.optim.Adam | None, PlateauScheduler | None]:
        _validate_checkpoint_device(
            payload,
            self.device,
            training_loader_generator=self.training_loader.generator,
        )
        if payload.get("architecture") != self.model.architecture:
            raise ValueError("Checkpoint architecture does not match model")
        if payload.get("horizontal_flip_enabled") != self.horizontal_flip_enabled:
            raise ValueError("Checkpoint augmentation condition does not match run")
        if payload.get("experiment_id") != self.experiment_id:
            raise ValueError("Checkpoint experiment ID does not match run")
        if payload.get("training_configuration") != asdict(self.configuration):
            raise ValueError("Checkpoint training configuration does not match run")
        if payload.get("scheduler_settings") != asdict(self.scheduler_settings):
            raise ValueError("Checkpoint scheduler settings do not match run")
        if "random_seed" not in payload:
            raise ValueError("Checkpoint is missing its configured random seed")
        if int(payload["random_seed"]) != self.configuration.seed:
            raise ValueError("Checkpoint random seed does not match run")
        for manifest in ("dataset", "split"):
            checkpoint_hash = payload.get(f"{manifest}_manifest_hash")
            current_hash = self._manifest_hash(manifest)
            if (
                checkpoint_hash is not None
                and current_hash is not None
                and checkpoint_hash != current_hash
            ):
                raise ValueError(f"Checkpoint {manifest} manifest hash does not match")
        phase = int(payload["phase"])
        epoch = int(payload["epoch"])
        if phase not in {1, 2} or epoch <= 0:
            raise ValueError("Checkpoint has invalid phase or epoch")
        self.model.load_state_dict(payload["model_state_dict"])
        if phase == 1:
            configure_phase1(self.model)
            learning_rate = self.configuration.phase1_learning_rate
        else:
            configure_phase2(self.model)
            learning_rate = self.configuration.phase2_learning_rate
        optimizer = create_adam_optimizer(self.model, learning_rate=learning_rate)
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        scheduler: PlateauScheduler | None = None
        scheduler_state = payload.get("scheduler_state_dict")
        if phase == 2:
            scheduler = create_plateau_scheduler(optimizer, self.scheduler_settings)
            if scheduler_state is None:
                raise ValueError("Phase 2 checkpoint is missing scheduler state")
            scheduler.load_state_dict(scheduler_state)
        self._best_by_phase = payload.get("best_by_phase", {1: None, 2: None})
        self._best_overall = payload.get("best_overall")
        self._phase_durations = payload.get("phase_durations", {1: 0.0, 2: 0.0})
        _restore_random_states(
            payload,
            device=self.device,
            training_loader_generator=self.training_loader.generator,
        )
        next_epoch = epoch + 1
        if phase == 1 and next_epoch > self.configuration.phase1_epochs:
            return 2, 1, None, None
        return phase, next_epoch, optimizer, scheduler


def _is_better(
    candidate: tuple[float, float],
    previous: tuple[float, float] | None,
) -> bool:
    return (
        previous is None
        or candidate[0] > previous[0]
        or (candidate[0] == previous[0] and candidate[1] < previous[1])
    )


def _training_device_metadata(device: str | torch.device) -> dict[str, Any]:
    selected_device = torch.device(device)
    if selected_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA checkpoint requested but CUDA is unavailable")
        index = (
            torch.cuda.current_device()
            if selected_device.index is None
            else selected_device.index
        )
        return {
            "type": "cuda",
            "index": index,
            "name": torch.cuda.get_device_name(index),
            "capability": list(torch.cuda.get_device_capability(index)),
        }
    return {"type": selected_device.type, "index": None, "name": None}


def _capture_random_states(
    device: str | torch.device,
    training_loader_generator: torch.Generator | None,
) -> dict[str, Any]:
    selected_device = torch.device(device)
    device_metadata = _training_device_metadata(selected_device)
    cuda_rng_state = (
        torch.cuda.get_rng_state(torch.device("cuda", device_metadata["index"]))
        if selected_device.type == "cuda"
        else None
    )
    return {
        "training_device": device_metadata,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": cuda_rng_state,
        "training_loader_generator_state": (
            training_loader_generator.get_state()
            if training_loader_generator is not None
            else None
        ),
    }


def _validate_checkpoint_device(
    payload: dict[str, Any],
    device: str | torch.device,
    *,
    training_loader_generator: torch.Generator | None = None,
) -> None:
    selected_device = torch.device(device)
    schema_version = payload.get("checkpoint_schema_version")
    saved_cuda_state = payload.get("cuda_rng_state")
    if schema_version is None:
        if saved_cuda_state is not None:
            raise ValueError(
                "Legacy checkpoint contains CUDA RNG state without selected-device "
                "metadata; refusing ambiguous CUDA RNG restoration."
            )
        if selected_device.type != "cpu":
            raise ValueError(
                "Legacy checkpoint has no selected-device metadata or CUDA RNG "
                "state; exact CPU-to-CUDA RNG continuity cannot be established."
            )
        for state_name in (
            "python_rng_state",
            "numpy_rng_state",
            "torch_rng_state",
            "training_loader_generator_state",
        ):
            if state_name not in payload or (
                state_name != "training_loader_generator_state"
                and payload[state_name] is None
            ):
                raise ValueError(f"Legacy checkpoint is missing {state_name}")
        if (payload["training_loader_generator_state"] is not None) != (
            training_loader_generator is not None
        ):
            raise ValueError(
                "Legacy checkpoint DataLoader generator configuration differs; "
                "exact RNG continuity cannot be established."
            )
        return
    if schema_version != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(f"Unsupported checkpoint schema version: {schema_version!r}")

    saved_device = payload.get("training_device")
    if not isinstance(saved_device, dict) or saved_device.get("type") is None:
        raise ValueError(
            "Checkpoint is missing selected training-device metadata; "
            "RNG continuity cannot be verified."
        )
    if saved_device["type"] not in {"cpu", "cuda"}:
        raise ValueError(
            f"Unsupported checkpoint training device type: {saved_device['type']!r}"
        )
    if saved_device["type"] != selected_device.type:
        if saved_device["type"] == "cpu" and selected_device.type == "cuda":
            raise ValueError(
                "Checkpoint has no selected CUDA RNG state; exact "
                "CPU-to-CUDA RNG continuity cannot be established."
            )
        raise ValueError(
            "Checkpoint training device "
            f"{saved_device['type']!r} is incompatible with selected device "
            f"{selected_device.type!r}; cross-device RNG continuity is not "
            "supported."
        )
    current_device = _training_device_metadata(selected_device)
    if payload.get("torch_rng_state") is None:
        raise ValueError("Checkpoint is missing its CPU PyTorch RNG state")
    if (
        payload.get("python_rng_state") is None
        or payload.get("numpy_rng_state") is None
    ):
        raise ValueError("Checkpoint is missing Python or NumPy RNG state")
    if "training_loader_generator_state" not in payload:
        raise ValueError("Checkpoint is missing DataLoader generator state metadata")
    if (payload["training_loader_generator_state"] is not None) != (
        training_loader_generator is not None
    ):
        raise ValueError(
            "Checkpoint DataLoader generator configuration differs; "
            "exact RNG continuity cannot be established."
        )

    if selected_device.type == "cuda":
        if not isinstance(saved_cuda_state, torch.Tensor):
            raise ValueError(
                "CUDA checkpoint is missing a single selected-device RNG tensor."
            )
        if (
            not isinstance(saved_device.get("index"), int)
            or not isinstance(saved_device.get("name"), str)
            or not isinstance(saved_device.get("capability"), list)
        ):
            raise ValueError("CUDA checkpoint has incomplete selected-device metadata")
        if (
            saved_device.get("name") != current_device["name"]
            or saved_device.get("capability") != current_device["capability"]
        ):
            raise ValueError(
                "Checkpoint CUDA device is incompatible with the selected GPU "
                f"({saved_device.get('name')!r} vs {current_device['name']!r}, "
                f"capability {saved_device.get('capability')!r} vs "
                f"{current_device['capability']!r})."
            )
    elif saved_cuda_state is not None:
        raise ValueError(
            "Checkpoint has CUDA RNG state but the selected training device is CPU."
        )


def _restore_random_states(
    payload: dict[str, Any],
    *,
    device: str | torch.device,
    training_loader_generator: torch.Generator | None = None,
) -> None:
    selected_device = torch.device(device)
    _validate_checkpoint_device(
        payload,
        selected_device,
        training_loader_generator=training_loader_generator,
    )
    random.setstate(payload["python_rng_state"])
    np.random.set_state(payload["numpy_rng_state"])
    torch.set_rng_state(payload["torch_rng_state"].cpu())
    if selected_device.type == "cuda":
        device_metadata = _training_device_metadata(selected_device)
        torch.cuda.set_rng_state(
            payload["cuda_rng_state"].cpu(),
            device=torch.device("cuda", device_metadata["index"]),
        )
    generator_state = payload.get("training_loader_generator_state")
    if generator_state is not None and training_loader_generator is not None:
        training_loader_generator.set_state(generator_state.cpu())
