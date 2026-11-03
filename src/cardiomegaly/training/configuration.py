"""Training and scheduler settings loaded from the central experiment TOML."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Literal


class TrainingConfigurationError(ValueError):
    """Raised when training configuration is invalid or incomplete."""


_UNRESOLVED = "REQUIRES_EXPLICIT_RESEARCH_DECISION"
SchedulerMode = Literal["min", "max"]
SchedulerThresholdMode = Literal["rel", "abs"]


@dataclass(frozen=True)
class SchedulerSettings:
    """ReduceLROnPlateau settings; None denotes an unapproved value."""

    factor: float | None
    patience: int | None
    threshold: float | None
    cooldown: int | None
    minimum_learning_rate: float | None
    decision_approved: bool = True
    mode: SchedulerMode | None = None
    threshold_mode: SchedulerThresholdMode | None = None
    eps: float | None = None

    @classmethod
    def unresolved(cls) -> SchedulerSettings:
        """Return the project state when scheduler hyperparameters are unset."""
        return cls(None, None, None, None, None, False, None, None, None)

    @property
    def is_resolved(self) -> bool:
        return self.decision_approved and all(
            value is not None
            for value in (
                self.factor,
                self.patience,
                self.threshold,
                self.threshold_mode,
                self.cooldown,
                self.minimum_learning_rate,
                self.mode,
                self.eps,
            )
        )

    def torch_arguments(self) -> dict[str, float | int | str]:
        """Convert approved settings to the scheduler constructor arguments."""
        if not self.is_resolved:
            raise ValueError(
                "ReduceLROnPlateau parameters require an explicit research decision"
            )
        assert self.factor is not None
        assert self.patience is not None
        assert self.threshold is not None
        assert self.threshold_mode is not None
        assert self.cooldown is not None
        assert self.minimum_learning_rate is not None
        assert self.mode is not None
        assert self.eps is not None
        numeric_values = (
            self.factor,
            self.threshold,
            self.minimum_learning_rate,
            self.eps,
        )
        if not all(isfinite(value) for value in numeric_values):
            raise ValueError("scheduler numeric parameters must be finite")
        if not 0 < self.factor < 1:
            raise ValueError("scheduler factor must be between 0 and 1")
        if self.mode not in {"min", "max"}:
            raise ValueError("scheduler mode must be 'min' or 'max'")
        if self.threshold_mode not in {"rel", "abs"}:
            raise ValueError("scheduler threshold_mode must be 'rel' or 'abs'")
        if self.patience < 0 or self.cooldown < 0 or self.threshold < 0:
            raise ValueError(
                "scheduler patience, cooldown, and threshold cannot be negative"
            )
        if self.minimum_learning_rate < 0 or self.eps < 0:
            raise ValueError(
                "scheduler minimum learning rate and eps cannot be negative"
            )
        return {
            "factor": self.factor,
            "patience": self.patience,
            "threshold": self.threshold,
            "threshold_mode": self.threshold_mode,
            "cooldown": self.cooldown,
            "min_lr": self.minimum_learning_rate,
            "mode": self.mode,
            "eps": self.eps,
        }


@dataclass(frozen=True)
class TrainingConfiguration:
    """Two-phase training values and scheduler decision state."""

    phase1_learning_rate: float
    phase1_epochs: int
    phase2_learning_rate: float
    phase2_epochs: int
    batch_size: int
    seed: int
    scheduler_settings: SchedulerSettings

    @property
    def total_epochs(self) -> int:
        return self.phase1_epochs + self.phase2_epochs


def load_training_configuration(config_path: Path) -> TrainingConfiguration:
    """Load protocol values without supplying missing scheduler parameters."""
    path = Path(config_path).resolve()
    try:
        with path.open("rb") as config_file:
            values = tomllib.load(config_file)
        training = values["training"]
        if training.get("monitor") != "validation_loss":
            raise TrainingConfigurationError(
                "ReduceLROnPlateau must monitor validation_loss exclusively"
            )
        if training.get("scheduler_phase") != 2:
            raise TrainingConfigurationError(
                "ReduceLROnPlateau must be configured for Phase 2 only"
            )
        scheduler = training.get("scheduler_parameters", {})
        settings = SchedulerSettings(
            factor=_optional_float(scheduler.get("factor")),
            patience=_optional_int(scheduler.get("patience")),
            threshold=_optional_float(scheduler.get("threshold")),
            cooldown=_optional_int(scheduler.get("cooldown")),
            minimum_learning_rate=_optional_float(scheduler.get("min_lr")),
            decision_approved=scheduler.get("decision_status") == "APPROVED",
            mode=_optional_scheduler_mode(scheduler.get("mode")),
            threshold_mode=_optional_threshold_mode(scheduler.get("threshold_mode")),
            eps=_optional_float(scheduler.get("eps")),
        )
        configuration = TrainingConfiguration(
            phase1_learning_rate=float(training["phase1_learning_rate"]),
            phase1_epochs=int(training["phase1_epochs"]),
            phase2_learning_rate=float(training["phase2_learning_rate"]),
            phase2_epochs=int(training["phase2_epochs"]),
            batch_size=int(training["batch_size"]),
            seed=int(values["experiment"]["seed"]),
            scheduler_settings=settings,
        )
        if (
            configuration.phase1_learning_rate <= 0
            or configuration.phase2_learning_rate <= 0
            or configuration.phase1_epochs <= 0
            or configuration.phase2_epochs <= 0
            or configuration.batch_size <= 0
            or configuration.seed < 0
        ):
            raise TrainingConfigurationError(
                "Training rates, epochs, batch size, and seed are invalid"
            )
        if not settings.is_resolved:
            missing = [
                name
                for name, value in (
                    ("mode", settings.mode),
                    ("factor", settings.factor),
                    ("patience", settings.patience),
                    ("threshold", settings.threshold),
                    ("threshold_mode", settings.threshold_mode),
                    ("cooldown", settings.cooldown),
                    ("min_lr", settings.minimum_learning_rate),
                    ("eps", settings.eps),
                )
                if value is None
            ]
            if not settings.decision_approved:
                missing.append("decision_status=APPROVED")
            raise TrainingConfigurationError(
                "Scheduler configuration is incomplete: " + ", ".join(missing)
            )
        settings.torch_arguments()
        return configuration
    except TrainingConfigurationError:
        raise
    except (KeyError, OSError, TypeError, ValueError, tomllib.TOMLDecodeError) as error:
        raise TrainingConfigurationError(
            f"Cannot load training configuration from {path}: {error}"
        ) from error


def _optional_float(value: object) -> float | None:
    if value is None or value == _UNRESOLVED:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    raise ValueError(f"Expected a numeric scheduler value, got {value!r}")


def _optional_int(value: object) -> int | None:
    if value is None or value == _UNRESOLVED:
        return None
    if isinstance(value, int):
        return value
    raise ValueError(f"Expected an integer scheduler value, got {value!r}")


def _optional_scheduler_mode(value: object) -> SchedulerMode | None:
    if value is None:
        return None
    if value == "min":
        return "min"
    if value == "max":
        return "max"
    raise ValueError(f"Expected scheduler mode 'min' or 'max', got {value!r}")


def _optional_threshold_mode(value: object) -> SchedulerThresholdMode | None:
    if value is None:
        return None
    if value == "rel":
        return "rel"
    if value == "abs":
        return "abs"
    raise ValueError(f"Expected scheduler threshold mode 'rel' or 'abs', got {value!r}")
