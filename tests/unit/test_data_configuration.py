"""Unit tests for experiment data-pipeline configuration validation."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from cardiomegaly.data.configuration import (
    DataConfigurationError,
    load_data_pipeline_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment.toml"


class DataPipelineConfigurationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.config_text = CONFIG_PATH.read_text(encoding="utf-8")
        self.root = Path(self.temporary_directory.name)

    def test_invalid_configuration_values_are_rejected(self) -> None:
        invalid_replacements = (
            ("image_size = [128, 128]", "image_size = [128]"),
            ("positive_value = 1", "positive_value = 2"),
            ('provenance = "User-reported', 'provenance = ""\n# User-reported'),
            ("mean = [0.485, 0.456, 0.406]", "mean = [0.485, 0.456]"),
            ("std = [0.229, 0.224, 0.225]", "std = [0.229, 0.0, 0.225]"),
            ("input_channels = 3", "input_channels = 1"),
            ('normalization = "imagenet"', 'normalization = "other"'),
            ("vertical_flip = false", "vertical_flip = true"),
            ("hue = false", "hue = true"),
        )
        for index, (old, new) in enumerate(invalid_replacements):
            with self.subTest(replacement=index):
                self.assertIn(old, self.config_text)
                config_path = self.root / f"invalid-{index}.toml"
                config_path.write_text(
                    self.config_text.replace(old, new, 1),
                    encoding="utf-8",
                )
                with self.assertRaises(DataConfigurationError):
                    load_data_pipeline_config(config_path)

    def test_malformed_and_missing_configuration_files_raise_contextual_errors(
        self,
    ) -> None:
        malformed_path = self.root / "malformed.toml"
        malformed_path.write_text("[broken", encoding="utf-8")
        missing_path = self.root / "missing.toml"

        with self.assertRaisesRegex(DataConfigurationError, "malformed.toml"):
            load_data_pipeline_config(malformed_path)
        with self.assertRaisesRegex(DataConfigurationError, "missing.toml"):
            load_data_pipeline_config(missing_path)

    def test_dataset_and_split_manifests_resolve_from_central_configuration(
        self,
    ) -> None:
        config = load_data_pipeline_config(CONFIG_PATH)

        self.assertEqual(
            config.dataset_manifest_path,
            (
                PROJECT_ROOT
                / "results"
                / "data_audit"
                / "milestone2-final"
                / "image_manifest.csv"
            ).resolve(),
        )
        self.assertEqual(
            config.split_manifest_path,
            (PROJECT_ROOT / "data" / "manifests" / "split_manifest.csv").resolve(),
        )


if __name__ == "__main__":
    unittest.main()
