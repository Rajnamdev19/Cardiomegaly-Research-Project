"""Central factory for the benchmark's supported Torchvision architectures."""

from __future__ import annotations

from collections.abc import Callable

import torch

from cardiomegaly.models.base import TransferLearningModel
from cardiomegaly.models.configuration import ModelConfiguration
from cardiomegaly.models.efficientnet import build_efficientnet_b0
from cardiomegaly.models.mobilenet import build_mobilenet_v2
from cardiomegaly.models.resnet18 import build_resnet18

_MODEL_BUILDERS: dict[str, Callable[..., TransferLearningModel]] = {
    "resnet18": build_resnet18,
    "efficientnet_b0": build_efficientnet_b0,
    "mobilenet_v2": build_mobilenet_v2,
}


def create_model(
    architecture: str,
    *,
    pretrained: bool = False,
    device: str | torch.device = "cpu",
) -> TransferLearningModel:
    """Construct a supported model and place it on the requested device.

    ``pretrained=True`` selects the architecture's Torchvision ImageNet weight
    enum. ``pretrained=False`` uses random initialization and never downloads
    weights.
    """
    normalized_architecture = architecture.strip().lower()
    try:
        builder = _MODEL_BUILDERS[normalized_architecture]
    except KeyError as error:
        supported = ", ".join(_MODEL_BUILDERS)
        raise ValueError(
            f"Unsupported architecture {architecture!r}; choose one of: {supported}"
        ) from error
    model = builder(pretrained=pretrained)
    return model.to(torch.device(device))


def create_configured_model(
    configuration: ModelConfiguration,
    architecture: str,
    *,
    device: str | torch.device = "cpu",
) -> TransferLearningModel:
    """Build a model using validated architecture and initialization settings."""
    if architecture not in configuration.architectures:
        configured = ", ".join(configuration.architectures)
        raise ValueError(
            f"Architecture {architecture!r} is not enabled in the model "
            f"configuration ({configured})"
        )
    return create_model(
        architecture,
        pretrained=configuration.initialization == "imagenet",
        device=device,
    )
