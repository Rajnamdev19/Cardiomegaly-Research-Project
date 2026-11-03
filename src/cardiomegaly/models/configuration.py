"""Validation and loading of the central model experiment settings."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

SUPPORTED_ARCHITECTURES = ("resnet18", "efficientnet_b0", "mobilenet_v2")
Initialization = Literal["imagenet", "random"]


class ModelConfigurationError(ValueError):
    """Raised when central model settings are missing or invalid."""


@dataclass(frozen=True)
class ModelConfiguration:
    """Supported architectures, weight initialization, and output width."""

    architectures: tuple[str, ...]
    initialization: Initialization
    output_logits: int


def load_model_configuration(config_path: Path) -> ModelConfiguration:
    """Load and validate model specifications from experiment TOML."""
    path = Path(config_path).resolve()
    try:
        with path.open("rb") as config_file:
            config = tomllib.load(config_file)
        values = config["models"]
        raw_architectures = values["architectures"]
        if not isinstance(raw_architectures, list) or not raw_architectures:
            raise ModelConfigurationError(
                "models.architectures must be a non-empty list"
            )
        architectures = tuple(str(value) for value in raw_architectures)
        unsupported = sorted(set(architectures) - set(SUPPORTED_ARCHITECTURES))
        if unsupported:
            raise ModelConfigurationError(
                "Unsupported model architecture(s): "
                f"{', '.join(unsupported)}; choose from "
                f"{', '.join(SUPPORTED_ARCHITECTURES)}"
            )
        if len(set(architectures)) != len(architectures):
            raise ModelConfigurationError(
                "models.architectures cannot contain duplicates"
            )

        raw_initialization = values["initialization"]
        if raw_initialization == "imagenet":
            initialization: Initialization = "imagenet"
        elif raw_initialization == "random":
            initialization = "random"
        else:
            raise ModelConfigurationError(
                "models.initialization must be 'imagenet' or 'random'"
            )
        output_logits = int(values["output_logits"])
        if output_logits != 1:
            raise ModelConfigurationError(
                "models.output_logits must be 1 for binary raw-logit classification"
            )

        return ModelConfiguration(
            architectures=architectures,
            initialization=initialization,
            output_logits=output_logits,
        )
    except ModelConfigurationError:
        raise
    except (KeyError, OSError, TypeError, ValueError, tomllib.TOMLDecodeError) as error:
        raise ModelConfigurationError(
            f"Cannot load model configuration from {path}: {error}"
        ) from error
