"""MobileNetV2 transfer-learning model construction."""

from __future__ import annotations

from torch import nn
from torchvision.models import (  # type: ignore[import-untyped]
    MobileNet_V2_Weights,
    mobilenet_v2,
)

from cardiomegaly.models.base import TransferLearningModel

FINE_TUNING_MODULES = ("features.17", "features.18")


def build_mobilenet_v2(*, pretrained: bool = False) -> TransferLearningModel:
    """Build MobileNetV2 with a one-logit head and optional ImageNet weights."""
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    backbone = mobilenet_v2(weights=weights)
    classifier = backbone.classifier[1]
    if not isinstance(classifier, nn.Linear):
        raise TypeError("Torchvision MobileNetV2 classifier must be linear")
    backbone.classifier[1] = nn.Linear(classifier.in_features, 1)
    return TransferLearningModel(
        architecture="mobilenet_v2",
        backbone=backbone,
        classifier_path="classifier.1",
        fine_tuning_modules=FINE_TUNING_MODULES,
    )
