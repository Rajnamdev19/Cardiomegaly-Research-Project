"""Tests for the checked-in research protocol configuration."""

import tomllib
import unittest
from pathlib import Path

import cardiomegaly
from cardiomegaly.explainability.roi import load_configured_roi

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment.toml"


class ExperimentConfigTests(unittest.TestCase):
    def test_models_and_horizontal_flip_conditions_match_protocol(self) -> None:
        with CONFIG_PATH.open("rb") as config_file:
            config = tomllib.load(config_file)

        self.assertEqual(config["data"]["expected_image_count"], 5552)
        self.assertEqual(
            config["data"]["expected_partition_counts"], {"train": 4438, "test": 1114}
        )
        self.assertEqual(
            config["models"]["architectures"],
            ["resnet18", "efficientnet_b0", "mobilenet_v2"],
        )
        self.assertEqual(config["models"]["initialization"], "imagenet")
        self.assertEqual(config["models"]["output_logits"], 1)
        self.assertEqual(
            config["augmentation"]["horizontal_flip_conditions"], [False, True]
        )
        self.assertEqual(config["data"]["label_mapping"]["positive_directory"], "true")
        self.assertEqual(config["data"]["label_mapping"]["negative_directory"], "false")
        self.assertIn("2026", config["data"]["label_mapping"]["provenance"])
        self.assertEqual(config["preprocessing"]["mean"], [0.485, 0.456, 0.406])
        self.assertEqual(config["preprocessing"]["std"], [0.229, 0.224, 0.225])

    def test_training_and_evaluation_settings_match_protocol(self) -> None:
        with CONFIG_PATH.open("rb") as config_file:
            config = tomllib.load(config_file)

        self.assertEqual(config["training"]["batch_size"], 32)
        self.assertEqual(config["training"]["phase1_epochs"], 3)
        self.assertEqual(config["training"]["phase1_learning_rate"], 0.001)
        self.assertEqual(config["training"]["phase2_epochs"], 12)
        self.assertEqual(config["training"]["phase2_learning_rate"], 0.0001)
        self.assertEqual(config["evaluation"]["primary_threshold"], 0.5)
        self.assertEqual(config["evaluation"]["bootstrap_resamples"], 2000)

    def test_efficiency_measurement_protocol_is_explicit(self) -> None:
        with CONFIG_PATH.open("rb") as config_file:
            config = tomllib.load(config_file)

        self.assertEqual(config["efficiency"]["inference_batch_size"], 1)
        self.assertEqual(config["efficiency"]["input_shape"], [1, 3, 128, 128])
        self.assertEqual(config["efficiency"]["data_type"], "float32")
        self.assertEqual(config["efficiency"]["warmup_iterations"], 10)
        self.assertEqual(config["efficiency"]["measurement_repetitions"], 100)
        self.assertEqual(config["efficiency"]["latency_standard_deviation"], "sample")
        self.assertEqual(
            config["efficiency"]["p95_percentile_interpolation"],
            "linear",
        )
        self.assertEqual(config["efficiency"]["mac_flop_tool"], "torch.fx")
        self.assertEqual(
            config["efficiency"]["mac_flop_convention"],
            "1 MAC = 2 FLOPs for Conv2d and Linear arithmetic only",
        )

    def test_candidate_roi_is_explicit_and_provisional(self) -> None:
        roi = load_configured_roi(CONFIG_PATH)

        self.assertEqual(roi.status, "PROVISIONAL")
        self.assertEqual((roi.image_width, roi.image_height), (128, 128))
        self.assertEqual(roi.ellipse.center_x, 0.5)
        self.assertEqual(roi.ellipse.center_y, 0.58)
        self.assertEqual(roi.ellipse.radius_x, 0.32)
        self.assertEqual(roi.ellipse.radius_y, 0.36)
        self.assertEqual(roi.epsilon, 1e-8)
        self.assertFalse(roi.approval_status)

    def test_package_version_matches_project_metadata(self) -> None:
        with (PROJECT_ROOT / "pyproject.toml").open("rb") as project_file:
            project = tomllib.load(project_file)

        self.assertEqual(cardiomegaly.__version__, project["project"]["version"])


if __name__ == "__main__":
    unittest.main()
