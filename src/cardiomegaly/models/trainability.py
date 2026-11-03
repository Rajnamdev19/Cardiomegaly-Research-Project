"""Architecture-aware freezing for the two transfer-learning phases."""

from __future__ import annotations

from torch import nn

from cardiomegaly.models.base import TransferLearningModel


def configure_phase1(model: TransferLearningModel) -> None:
    """Freeze the complete backbone and leave the classifier trainable."""
    _freeze_all(model)
    _set_trainable(model.classifier, True)
    model.train(model.training)


def configure_phase2(model: TransferLearningModel) -> None:
    """Unfreeze the architecture's final convolutional modules and classifier."""
    _freeze_all(model)
    for module_name in model.fine_tuning_modules:
        module = model.backbone.get_submodule(module_name)
        _set_trainable(module, True)
    _set_trainable(model.classifier, True)
    model.train(model.training)


def _freeze_all(model: TransferLearningModel) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False


def _set_trainable(module: nn.Module, trainable: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = trainable
