"""Grayscale image loading and deterministic/training image transforms."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError
from torch import Tensor
from torchvision import transforms  # type: ignore[import-untyped]


class ImageLoadError(ValueError):
    """Raised when an image path does not contain a readable image."""


class ImageDimensionError(ValueError):
    """Raised when an image does not have the configured native dimensions."""


@dataclass(frozen=True)
class PreprocessingConfig:
    """Image dimensions, ImageNet statistics, and training augmentation values."""

    image_size: tuple[int, int]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    rotation_degrees: float
    brightness_delta: float
    contrast_delta: float
    horizontal_flip_probability: float

    def __post_init__(self) -> None:
        if len(self.image_size) != 2 or any(value <= 0 for value in self.image_size):
            raise ValueError("image_size must contain positive height and width")
        if len(self.mean) != 3 or len(self.std) != 3:
            raise ValueError("ImageNet mean and standard deviation must have 3 values")
        if any(value <= 0 for value in self.std):
            raise ValueError("normalization standard deviations must be positive")
        if self.rotation_degrees < 0:
            raise ValueError("rotation_degrees cannot be negative")
        if not 0 <= self.horizontal_flip_probability <= 1:
            raise ValueError("horizontal_flip_probability must be between 0 and 1")
        if not 0 <= self.brightness_delta <= 1 or not 0 <= self.contrast_delta <= 1:
            raise ValueError("brightness and contrast deltas must be between 0 and 1")


def load_grayscale_rgb(image_path: Path, expected_size: tuple[int, int]) -> Image.Image:
    """Load an image as three identical RGB channels without resizing."""
    path = Path(image_path)
    try:
        with Image.open(path) as source:
            grayscale = source.convert("L")
    except (OSError, UnidentifiedImageError) as error:
        raise ImageLoadError(f"Unable to load image {path}: {error}") from error

    expected_width, expected_height = expected_size[1], expected_size[0]
    if grayscale.size != (expected_width, expected_height):
        raise ImageDimensionError(
            f"Image {path} has dimensions {grayscale.width}x{grayscale.height}; "
            f"expected {expected_width}x{expected_height}"
        )
    return grayscale.convert("RGB")


def build_image_transform(
    config: PreprocessingConfig,
    *,
    training: bool,
    horizontal_flip_enabled: bool = False,
) -> transforms.Compose:
    """Build training augmentation or deterministic evaluation preprocessing."""
    operations: list[Callable[[Any], Any]] = []
    if training:
        operations.extend(
            [
                transforms.RandomRotation(degrees=config.rotation_degrees),
                transforms.ColorJitter(
                    brightness=config.brightness_delta,
                    contrast=config.contrast_delta,
                ),
            ]
        )
        if horizontal_flip_enabled:
            operations.append(
                transforms.RandomHorizontalFlip(p=config.horizontal_flip_probability)
            )

    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=config.mean, std=config.std),
        ]
    )
    return transforms.Compose(operations)


def preprocess_image(
    image_path: Path,
    config: PreprocessingConfig,
    *,
    training: bool = False,
    horizontal_flip_enabled: bool = False,
) -> Tensor:
    """Load, optionally augment, and normalize a single image tensor."""
    image = load_grayscale_rgb(image_path, config.image_size)
    transform = build_image_transform(
        config,
        training=training,
        horizontal_flip_enabled=horizontal_flip_enabled,
    )
    tensor = transform(image)
    if not isinstance(tensor, Tensor):
        raise TypeError("Image preprocessing did not produce a torch.Tensor")
    return tensor
