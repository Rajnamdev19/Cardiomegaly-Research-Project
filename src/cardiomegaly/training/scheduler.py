"""Validation-loss scheduler management and learning-rate change records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from cardiomegaly.training.configuration import SchedulerSettings


@dataclass(frozen=True)
class SchedulerStep:
    """Learning rate before/after a validation-loss scheduler step."""

    previous_learning_rate: float
    learning_rate: float
    changed: bool


class PlateauScheduler:
    """Wrap ReduceLROnPlateau so every rate change is explicit."""

    def __init__(self, scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau) -> None:
        self.scheduler = scheduler
        self.optimizer = scheduler.optimizer

    def step(self, validation_loss: float) -> SchedulerStep:
        if validation_loss < 0 or not torch.isfinite(torch.tensor(validation_loss)):
            raise ValueError("validation_loss must be finite and non-negative")
        previous = float(self.optimizer.param_groups[0]["lr"])
        self.scheduler.step(validation_loss)
        current = float(self.optimizer.param_groups[0]["lr"])
        return SchedulerStep(previous, current, previous != current)

    def state_dict(self) -> dict[str, Any]:
        state = self.scheduler.state_dict()  # type: ignore[no-untyped-call]
        if not isinstance(state, dict):
            raise TypeError("Scheduler state_dict must return a dictionary")
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.scheduler.load_state_dict(state)  # type: ignore[no-untyped-call]


def create_plateau_scheduler(
    optimizer: torch.optim.Optimizer,
    settings: SchedulerSettings,
) -> PlateauScheduler:
    """Create ReduceLROnPlateau only from explicit approved settings."""
    settings.torch_arguments()
    assert settings.factor is not None
    assert settings.patience is not None
    assert settings.threshold is not None
    assert settings.threshold_mode is not None
    assert settings.cooldown is not None
    assert settings.minimum_learning_rate is not None
    assert settings.mode is not None
    assert settings.eps is not None
    return PlateauScheduler(
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=settings.mode,
            factor=settings.factor,
            patience=settings.patience,
            threshold=settings.threshold,
            threshold_mode=settings.threshold_mode,
            cooldown=settings.cooldown,
            min_lr=settings.minimum_learning_rate,
            eps=settings.eps,
        )
    )
