"""Parameter and classifier metadata derived from instantiated models."""

from __future__ import annotations

from dataclasses import dataclass

from torch import nn

from cardiomegaly.models.base import TransferLearningModel


@dataclass(frozen=True)
class ClassifierInformation:
    """Details of the model's replacement binary classifier."""

    name: str
    module_type: str
    input_features: int
    output_features: int


@dataclass(frozen=True)
class ModelInformation:
    """Measured model size and architecture-specific fine-tuning metadata."""

    architecture: str
    total_parameters: int
    trainable_parameters: int
    frozen_parameters: int
    classifier: ClassifierInformation
    selected_fine_tuning_modules: tuple[str, ...]


def get_model_info(model: TransferLearningModel) -> ModelInformation:
    """Calculate parameter counts and head information from ``model``."""
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    classifier = model.classifier
    if not isinstance(classifier, nn.Linear):
        raise TypeError("The replacement binary classifier must be nn.Linear")

    return ModelInformation(
        architecture=model.architecture,
        total_parameters=total_parameters,
        trainable_parameters=trainable_parameters,
        frozen_parameters=total_parameters - trainable_parameters,
        classifier=ClassifierInformation(
            name=model.classifier_path,
            module_type=type(classifier).__name__,
            input_features=classifier.in_features,
            output_features=classifier.out_features,
        ),
        selected_fine_tuning_modules=model.fine_tuning_modules,
    )
