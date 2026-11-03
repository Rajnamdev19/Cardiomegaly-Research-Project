"""ResNet18 transfer-learning model construction."""

from __future__ import annotations

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18  # type: ignore[import-untyped]

from cardiomegaly.models.base import TransferLearningModel

FINE_TUNING_MODULES = ("layer4",)


def build_resnet18(*, pretrained: bool = False) -> TransferLearningModel:
    """Build ResNet18 with a one-logit head and optional ImageNet weights."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    backbone = resnet18(weights=weights)
    backbone.fc = nn.Linear(backbone.fc.in_features, 1)
    return TransferLearningModel(
        architecture="resnet18",
        backbone=backbone,
        classifier_path="fc",
        fine_tuning_modules=FINE_TUNING_MODULES,
    )
