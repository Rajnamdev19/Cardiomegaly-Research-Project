"""Seed management and reproducible model initialization."""

from __future__ import annotations

import random

import numpy as np
import torch

from cardiomegaly.models.base import TransferLearningModel
from cardiomegaly.models.factory import create_model


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, CPU/CUDA PyTorch, and deterministic cuDNN behavior."""
    if seed < 0:
        raise ValueError("seed cannot be negative")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def create_seeded_model(
    architecture: str,
    *,
    seed: int,
    pretrained: bool = False,
    device: str | torch.device = "cpu",
) -> TransferLearningModel:
    """Seed all RNGs before constructing and placing the model."""
    seed_everything(seed)
    return create_model(architecture, pretrained=pretrained, device=device)
