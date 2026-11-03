"""Optimizer construction for the configured fine-tuning phases."""

from __future__ import annotations

import torch

from cardiomegaly.models.base import TransferLearningModel


def create_adam_optimizer(
    model: TransferLearningModel,
    *,
    learning_rate: float,
) -> torch.optim.Adam:
    """Create a fresh Adam optimizer containing trainable parameters only."""
    if learning_rate <= 0:
        raise ValueError("learning_rate must be greater than zero")
    parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if not parameters:
        raise ValueError("No trainable parameters are available for the optimizer")
    return torch.optim.Adam(parameters, lr=learning_rate)
