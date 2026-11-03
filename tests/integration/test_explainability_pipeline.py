"""Synthetic end-to-end integration tests for development explainability."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor, nn

from cardiomegaly.data.preprocessing import (
    PreprocessingConfig,
    build_image_transform,
    load_grayscale_rgb,
)
from cardiomegaly.evaluation.predictions import PredictionRecord
from cardiomegaly.explainability.pipeline import explain_validation_predictions
from cardiomegaly.explainability.roi import (
    EllipseParameters,
    ROIConfiguration,
    freeze_roi_configuration,
)
from cardiomegaly.models.base import TransferLearningModel


class _Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer4 = nn.Sequential(nn.Conv2d(3, 2, 1), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(2, 1)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.fc(self.pool(self.layer4(inputs)).flatten(1))


class ExplainabilityPipelineIntegrationTests(unittest.TestCase):
    def test_validation_prediction_to_gradcam_roi_car_and_csv(self) -> None:
        model = TransferLearningModel(
            architecture="resnet18",
            backbone=_Backbone(),
            classifier_path="fc",
            fine_tuning_modules=("layer4",),
        )
        preprocessing = PreprocessingConfig(
            image_size=(8, 8),
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
            rotation_degrees=0,
            brightness_delta=0,
            contrast_delta=0,
            horizontal_flip_probability=0,
        )
        provisional = ROIConfiguration(
            ellipse=EllipseParameters(0.5, 0.5, 0.4, 0.4),
            image_width=8,
            image_height=8,
            epsilon=1e-8,
        )
        roi = freeze_roi_configuration(
            provisional,
            reviewed_image_ids=("dev-reviewed-1",),
            review_date="2026-01-02",
            approved=True,
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_root = root / "images"
            image_root.mkdir()
            Image.new("L", (8, 8), color=180).save(image_root / "development.png")
            source = load_grayscale_rgb(
                image_root / "development.png",
                preprocessing.image_size,
            )
            input_tensor = build_image_transform(preprocessing, training=False)(
                source
            ).unsqueeze(0)
            with torch.inference_mode():
                probability = float(torch.sigmoid(model(input_tensor)[0, 0]).item())
            predicted = int(probability >= 0.5)
            group = "TP" if predicted else "TN"
            record = PredictionRecord(
                image_id="development-1",
                relative_path="development.png",
                true_label=predicted,
                predicted_probability=probability,
                predicted_label=predicted,
                classification_threshold=0.5,
                prediction_group=group,
            )

            artifacts = explain_validation_predictions(
                [record],
                partition="validation",
                model=model,
                image_root=image_root,
                preprocessing=preprocessing,
                roi_configuration=roi,
                experiment_identifier="synthetic-run",
                checkpoint_sha256="synthetic-hash",
                output_root=root / "results",
            )
            metadata = json.loads(
                artifacts.gradcam_metadata.read_text(encoding="utf-8")
            )
            with artifacts.car_results.open(encoding="utf-8", newline="") as stream:
                car_rows = list(csv.DictReader(stream))
            with artifacts.error_group_summary.open(
                encoding="utf-8", newline=""
            ) as stream:
                summaries = list(csv.DictReader(stream))

            for path in (
                artifacts.gradcam_metadata,
                artifacts.car_results,
                artifacts.error_group_summary,
                artifacts.roi_mask,
                artifacts.roi_configuration,
                *(
                    root / "results" / "gradcam" / folder
                    for folder in ("raw", "normalized", "original", "overlays")
                ),
            ):
                self.assertTrue(path.exists(), path)
            with Image.open(metadata["records"][0]["overlay_path"]) as overlay:
                self.assertEqual(overlay.size, (8, 8))

        self.assertEqual(metadata["partition"], "validation")
        self.assertEqual(len(car_rows), 1)
        self.assertEqual(
            car_rows[0]["roi_configuration_sha256"],
            roi.configuration_sha256,
        )
        self.assertEqual(car_rows[0]["checkpoint_sha256"], "synthetic-hash")
        self.assertEqual(len(summaries), 4)
        self.assertEqual(
            sum(row["available"] == "True" for row in summaries),
            1,
        )

    def test_test_partition_and_provisional_roi_are_rejected(self) -> None:
        model = TransferLearningModel(
            architecture="resnet18",
            backbone=_Backbone(),
            classifier_path="fc",
            fine_tuning_modules=("layer4",),
        )
        preprocessing = PreprocessingConfig(
            image_size=(8, 8),
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
            rotation_degrees=0,
            brightness_delta=0,
            contrast_delta=0,
            horizontal_flip_probability=0,
        )
        provisional = ROIConfiguration(
            ellipse=EllipseParameters(0.5, 0.5, 0.4, 0.4),
            image_width=8,
            image_height=8,
            epsilon=1e-8,
        )
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "validation data"):
                explain_validation_predictions(
                    [],
                    partition="test",
                    model=model,
                    image_root=Path(temporary),
                    preprocessing=preprocessing,
                    roi_configuration=provisional,
                    experiment_identifier="run",
                    checkpoint_sha256="hash",
                    output_root=Path(temporary) / "results",
                )
            with self.assertRaisesRegex(ValueError, "frozen"):
                explain_validation_predictions(
                    [],
                    partition="validation",
                    model=model,
                    image_root=Path(temporary),
                    preprocessing=preprocessing,
                    roi_configuration=provisional,
                    experiment_identifier="run",
                    checkpoint_sha256="hash",
                    output_root=Path(temporary) / "results",
                )


if __name__ == "__main__":
    unittest.main()
