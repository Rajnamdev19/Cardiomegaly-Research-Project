"""Load the experiment's data and image-pipeline configuration."""

from __future__ import annotations

import hashlib
import json
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from cardiomegaly.data.preprocessing import PreprocessingConfig


class DataConfigurationError(ValueError):
    """Raised when the experiment configuration cannot define a data pipeline."""


@dataclass(frozen=True)
class DataPipelineConfig:
    """Resolved paths, labels, seed, batch size, and transform parameters."""

    project_root: Path
    dataset_root: Path
    dataset_manifest_path: Path
    split_manifest_path: Path
    label_mapping: Mapping[str, int]
    label_mapping_provenance: str
    preprocessing: PreprocessingConfig
    seed: int
    batch_size: int


def load_data_pipeline_config(config_path: Path) -> DataPipelineConfig:
    """Read the central TOML configuration and resolve all data paths."""
    path = Path(config_path).resolve()
    try:
        with path.open("rb") as config_file:
            config = tomllib.load(config_file)
        project_root = path.parent.parent
        data_config = config["data"]
        preprocessing_values = config["preprocessing"]
        augmentation_values = config["augmentation"]
        label_values = data_config["label_mapping"]
        training_values = config["training"]

        dataset_root = (path.parent / data_config["root"]).resolve()
        dataset_manifest_path = (
            path.parent / data_config["dataset_manifest"]
        ).resolve()
        manifest_path = (path.parent / data_config["split_manifest"]).resolve()
        image_size = tuple(int(value) for value in data_config["image_size"])
        if len(image_size) != 2:
            raise DataConfigurationError(
                "data.image_size must contain height and width"
            )

        label_mapping = {
            str(label_values["positive_directory"]): int(
                label_values["positive_value"]
            ),
            str(label_values["negative_directory"]): int(
                label_values["negative_value"]
            ),
        }
        if len(label_mapping) != 2 or set(label_mapping.values()) != {0, 1}:
            raise DataConfigurationError(
                "data.label_mapping must map two distinct directories to 0 and 1"
            )
        provenance = str(label_values["provenance"]).strip()
        if not provenance:
            raise DataConfigurationError(
                "data.label_mapping.provenance must record the mapping source"
            )

        mean_values = _three_float_values(preprocessing_values["mean"], "mean")
        std_values = _three_float_values(preprocessing_values["std"], "std")
        preprocessing = PreprocessingConfig(
            image_size=(image_size[0], image_size[1]),
            mean=mean_values,
            std=std_values,
            rotation_degrees=float(augmentation_values["rotation_degrees"]),
            brightness_delta=float(augmentation_values["brightness_delta"]),
            contrast_delta=float(augmentation_values["contrast_delta"]),
            horizontal_flip_probability=float(
                augmentation_values["horizontal_flip_probability"]
            ),
        )
        if preprocessing_values["input_channels"] != 3:
            raise DataConfigurationError(
                "preprocessing.input_channels must be 3 for replicated grayscale"
            )
        if preprocessing_values["normalization"] != "imagenet":
            raise DataConfigurationError(
                "preprocessing.normalization must be 'imagenet'"
            )
        if augmentation_values["vertical_flip"] or augmentation_values["hue"]:
            raise DataConfigurationError(
                "vertical flipping and hue transforms are prohibited"
            )

        return DataPipelineConfig(
            project_root=project_root,
            dataset_root=dataset_root,
            dataset_manifest_path=dataset_manifest_path,
            split_manifest_path=manifest_path,
            label_mapping=MappingProxyType(label_mapping),
            label_mapping_provenance=provenance,
            preprocessing=preprocessing,
            seed=int(config["experiment"]["seed"]),
            batch_size=int(training_values["batch_size"]),
        )
    except DataConfigurationError:
        raise
    except (KeyError, OSError, TypeError, ValueError, tomllib.TOMLDecodeError) as error:
        raise DataConfigurationError(
            f"Cannot load data pipeline configuration from {path}: {error}"
        ) from error


def _three_float_values(values: object, name: str) -> tuple[float, float, float]:
    if not isinstance(values, list) or len(values) != 3:
        raise DataConfigurationError(f"preprocessing.{name} must contain 3 values")
    return (float(values[0]), float(values[1]), float(values[2]))


def save_effective_configuration(
    config_path: Path,
    experiment_directory: Path,
    *,
    horizontal_flip_enabled: bool,
    batch_size: int | None = None,
    seed: int | None = None,
    architecture: str | None = None,
    initialization: str | None = None,
) -> Path:
    """Write a hashed config snapshot and selected flip condition for one run."""
    source_path = Path(config_path).resolve()
    with source_path.open("rb") as config_file:
        config_bytes = config_file.read()
    config = tomllib.loads(config_bytes.decode("utf-8"))
    output_directory = Path(experiment_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    snapshot_path = output_directory / "effective_config.json"
    effective_run: dict[str, bool | int | str] = {
        "horizontal_flip_enabled": horizontal_flip_enabled,
        "seed": int(config["experiment"]["seed"]) if seed is None else seed,
        "batch_size": (
            int(config["training"]["batch_size"]) if batch_size is None else batch_size
        ),
    }
    if architecture is not None:
        effective_run["architecture"] = architecture
    if initialization is not None:
        effective_run["initialization"] = initialization

    payload = {
        "source_config": source_path.name,
        "source_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "configuration": config,
        "effective_run": effective_run,
    }
    with snapshot_path.open("x", encoding="utf-8", newline="\n") as snapshot_file:
        json.dump(payload, snapshot_file, indent=2, allow_nan=False)
        snapshot_file.write("\n")
    return snapshot_path
