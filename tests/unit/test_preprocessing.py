"""Unit tests for grayscale loading, channel replication, and transforms."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image, ImageChops
from torchvision.transforms import ColorJitter, RandomHorizontalFlip, RandomRotation

from cardiomegaly.data.configuration import load_data_pipeline_config
from cardiomegaly.data.preprocessing import (
    ImageDimensionError,
    ImageLoadError,
    PreprocessingConfig,
    build_image_transform,
    load_grayscale_rgb,
    preprocess_image,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment.toml"


class ImageLoadingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.image_path = self.root / "sample.png"
        pixels = bytes(index % 256 for index in range(128 * 128))
        Image.frombytes("L", (128, 128), pixels).save(self.image_path)

    def test_valid_grayscale_png_is_loaded_as_three_identical_rgb_channels(
        self,
    ) -> None:
        image = load_grayscale_rgb(self.image_path, expected_size=(128, 128))

        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.size, (128, 128))
        red, green, blue = image.split()
        self.assertIsNone(ImageChops.difference(red, green).getbbox())
        self.assertIsNone(ImageChops.difference(red, blue).getbbox())

    def test_invalid_image_raises_a_structured_image_load_error(self) -> None:
        invalid_path = self.root / "invalid.png"
        invalid_path.write_bytes(b"not an image")

        with self.assertRaisesRegex(ImageLoadError, "invalid.png"):
            load_grayscale_rgb(invalid_path, expected_size=(128, 128))

    def test_unexpected_dimensions_are_rejected_without_resizing(self) -> None:
        wrong_size_path = self.root / "wrong-size.png"
        Image.new("L", (64, 64), 100).save(wrong_size_path)

        with self.assertRaisesRegex(ImageDimensionError, "64x64"):
            load_grayscale_rgb(wrong_size_path, expected_size=(128, 128))

    def test_preprocess_image_returns_a_normalized_tensor(self) -> None:
        config = load_data_pipeline_config(CONFIG_PATH).preprocessing

        tensor = preprocess_image(self.image_path, config)

        self.assertEqual(tuple(tensor.shape), (3, 128, 128))
        self.assertEqual(tensor.dtype, torch.float32)


class TransformConfigurationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_data_pipeline_config(CONFIG_PATH).preprocessing

    def test_deterministic_transform_preserves_dimensions_and_normalizes(self) -> None:
        transform = build_image_transform(
            self.config, training=False, horizontal_flip_enabled=True
        )
        image = Image.new("RGB", (128, 128), color=(128, 128, 128))

        tensor = transform(image)
        expected = torch.tensor(
            [
                (128 / 255 - mean) / std
                for mean, std in zip(self.config.mean, self.config.std, strict=True)
            ],
            dtype=torch.float32,
        )

        self.assertEqual(tuple(tensor.shape), (3, 128, 128))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertTrue(torch.allclose(tensor[:, 0, 0], expected, atol=1e-6))
        self.assertTrue(torch.equal(tensor, transform(image)))

    def test_training_transform_uses_configured_rotation_and_color_jitter(self) -> None:
        transform = build_image_transform(
            self.config, training=True, horizontal_flip_enabled=False
        )

        rotation = next(
            operation
            for operation in transform.transforms
            if isinstance(operation, RandomRotation)
        )
        color_jitter = next(
            operation
            for operation in transform.transforms
            if isinstance(operation, ColorJitter)
        )
        self.assertEqual(rotation.degrees, [-10.0, 10.0])
        self.assertEqual(color_jitter.brightness, (0.9, 1.1))
        self.assertEqual(color_jitter.contrast, (0.9, 1.1))
        self.assertIsNone(color_jitter.saturation)
        self.assertIsNone(color_jitter.hue)

    def test_horizontal_flip_is_an_independent_training_ablation(self) -> None:
        disabled = build_image_transform(
            self.config, training=True, horizontal_flip_enabled=False
        )
        enabled = build_image_transform(
            self.config, training=True, horizontal_flip_enabled=True
        )
        disabled_types = [type(operation) for operation in disabled.transforms]
        enabled_types = [type(operation) for operation in enabled.transforms]

        self.assertNotIn(RandomHorizontalFlip, disabled_types)
        self.assertIn(RandomHorizontalFlip, enabled_types)
        self.assertEqual(
            [kind for kind in enabled_types if kind is not RandomHorizontalFlip],
            disabled_types,
        )
        flip = next(
            operation
            for operation in enabled.transforms
            if isinstance(operation, RandomHorizontalFlip)
        )
        self.assertEqual(flip.p, self.config.horizontal_flip_probability)

    def test_vertical_flip_is_never_configured(self) -> None:
        transform = build_image_transform(
            self.config, training=True, horizontal_flip_enabled=True
        )

        self.assertFalse(
            any("VerticalFlip" in type(op).__name__ for op in transform.transforms)
        )

    def test_validation_and_test_transforms_are_identically_deterministic(self) -> None:
        validation = build_image_transform(
            self.config, training=False, horizontal_flip_enabled=False
        )
        testing = build_image_transform(
            self.config, training=False, horizontal_flip_enabled=True
        )
        image = Image.new("RGB", (128, 128), color=(64, 100, 192))

        self.assertTrue(torch.equal(validation(image), testing(image)))
        self.assertTrue(torch.equal(validation(image), validation(image)))

    def test_invalid_preprocessing_values_are_rejected(self) -> None:
        valid = {
            "image_size": (128, 128),
            "mean": (0.485, 0.456, 0.406),
            "std": (0.229, 0.224, 0.225),
            "rotation_degrees": 10.0,
            "brightness_delta": 0.1,
            "contrast_delta": 0.1,
            "horizontal_flip_probability": 0.5,
        }
        invalid_values = (
            {"image_size": (0, 128)},
            {"mean": (0.485, 0.456)},
            {"std": (0.229, 0.0, 0.225)},
            {"rotation_degrees": -1.0},
            {"brightness_delta": 1.1},
            {"horizontal_flip_probability": 1.1},
        )
        for invalid in invalid_values:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                PreprocessingConfig(**(valid | invalid))


if __name__ == "__main__":
    unittest.main()
