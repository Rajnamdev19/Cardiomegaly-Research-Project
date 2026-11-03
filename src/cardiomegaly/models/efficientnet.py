"""EfficientNet-B0 transfer-learning model construction."""

from __future__ import annotations

from torch import nn
from torchvision.models import (  # type: ignore[import-untyped]
    EfficientNet_B0_Weights,
    efficientnet_b0,
)

from cardiomegaly.models.base import TransferLearningModel

FINE_TUNING_MODULES = ("features.7", "features.8")


def build_efficientnet_b0(*, pretrained: bool = False) -> TransferLearningModel:
    """Build EfficientNet-B0 with a one-logit head and optional ImageNet weights."""
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    backbone = efficientnet_b0(weights=weights)
    classifier = backbone.classifier[1]
    if not isinstance(classifier, nn.Linear):
        raise TypeError("Torchvision EfficientNet-B0 classifier must be linear")
    backbone.classifier[1] = nn.Linear(classifier.in_features, 1)
    return TransferLearningModel(
        architecture="efficientnet_b0",
        backbone=backbone,
        classifier_path="classifier.1",
        fine_tuning_modules=FINE_TUNING_MODULES,
    )
