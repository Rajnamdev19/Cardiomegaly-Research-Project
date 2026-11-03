"""Tests for model architecture and initialization configuration."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from cardiomegaly.models.configuration import (
    ModelConfigurationError,
    load_model_configuration,
)
from cardiomegaly.models.factory import create_configured_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment.toml"


class ModelConfigurationTests(unittest.TestCase):
    def test_loads_supported_architectures_and_imagenet_initialization(self) -> None:
        configuration = load_model_configuration(CONFIG_PATH)

        self.assertEqual(
            configuration.architectures,
            ("resnet18", "efficientnet_b0", "mobilenet_v2"),
        )
        self.assertEqual(configuration.initialization, "imagenet")
        self.assertEqual(configuration.output_logits, 1)

    def test_configured_factory_uses_random_initialization_and_allowlist(self) -> None:
        original = CONFIG_PATH.read_text(encoding="utf-8")
        configured = original.replace(
            'architectures = ["resnet18", "efficientnet_b0", "mobilenet_v2"]',
            'architectures = ["resnet18"]',
            1,
        ).replace('initialization = "imagenet"', 'initialization = "random"', 1)
        with TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "experiment.toml"
            config_path.write_text(configured, encoding="utf-8")
            model_configuration = load_model_configuration(config_path)

        model = create_configured_model(model_configuration, "resnet18")
        self.assertEqual(model.architecture, "resnet18")
        self.assertEqual(next(model.parameters()).device.type, "cpu")
        with self.assertRaisesRegex(ValueError, "not enabled"):
            create_configured_model(model_configuration, "mobilenet_v2")

    def test_invalid_architecture_initialization_and_output_width_are_rejected(
        self,
    ) -> None:
        original = CONFIG_PATH.read_text(encoding="utf-8")
        invalid_replacements = (
            ('"mobilenet_v2"', '"unknown_cnn"'),
            ('initialization = "imagenet"', 'initialization = "unknown"'),
            ("output_logits = 1", "output_logits = 2"),
        )
        with TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "experiment.toml"
            for index, (old, new) in enumerate(invalid_replacements):
                with self.subTest(replacement=index):
                    self.assertIn(old, original)
                    config_path.write_text(
                        original.replace(old, new, 1), encoding="utf-8"
                    )
                    with self.assertRaises(ModelConfigurationError):
                        load_model_configuration(config_path)


if __name__ == "__main__":
    unittest.main()
