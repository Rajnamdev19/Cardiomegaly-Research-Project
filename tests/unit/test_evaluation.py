"""Unit tests for metric, prediction, comparison, and plot utilities."""

import csv
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from cardiomegaly.evaluation.comparison import (
    comparison_table,
    export_comparison_csv,
)
from cardiomegaly.evaluation.metrics import (
    calculate_calibration_metrics,
    calculate_metrics,
    precision_recall_curve_data,
    roc_curve_data,
    select_validation_threshold,
)
from cardiomegaly.evaluation.predictions import (
    build_prediction_records,
    evaluation_metadata,
    export_evaluation_metadata,
    export_predictions_csv,
)
from cardiomegaly.evaluation.visualization import (
    plot_confusion_matrix,
    plot_metric_comparison,
    plot_precision_recall_curves,
    plot_roc_curves,
)


class ClassificationMetricTests(unittest.TestCase):
    def setUp(self) -> None:
        self.labels = torch.tensor([0, 0, 1, 1])
        self.probabilities = torch.tensor([0.1, 0.7, 0.6, 0.9])

    def test_metrics_and_confusion_matrix_ordering(self) -> None:
        metrics = calculate_metrics(self.labels, self.probabilities, threshold=0.5)

        self.assertEqual(metrics.accuracy, 0.75)
        self.assertEqual(metrics.precision, 2 / 3)
        self.assertEqual(metrics.recall, 1.0)
        self.assertEqual(metrics.specificity, 0.5)
        self.assertEqual(metrics.f1, 0.8)
        self.assertEqual(metrics.roc_auc, 0.75)
        self.assertAlmostEqual(metrics.average_precision, 5 / 6)
        self.assertEqual(metrics.confusion_matrix.as_tuple(), (1, 1, 0, 2))
        self.assertEqual(
            metrics.confusion_matrix.as_rows(),
            ((1, 1), (0, 2)),
        )

    def test_fixed_bin_calibration_metrics(self) -> None:
        metrics = calculate_calibration_metrics(self.labels, self.probabilities)

        self.assertAlmostEqual(metrics.expected_calibration_error, 0.125)
        self.assertAlmostEqual(metrics.maximum_calibration_error, 0.15)
        self.assertAlmostEqual(metrics.brier_score, 0.1675)
        self.assertAlmostEqual(
            metrics.log_loss,
            -(
                math.log(0.9)
                + math.log(0.3)
                + math.log(0.6)
                + math.log(0.9)
            )
            / 4,
        )
        self.assertEqual(metrics.bin_count, 10)

    def test_prediction_groups_include_tp_tn_fp_fn(self) -> None:
        records = build_prediction_records(
            image_ids=("a", "b", "c", "d"),
            relative_paths=("a.png", "b.png", "c.png", "d.png"),
            true_labels=self.labels,
            probabilities=self.probabilities,
            raw_logits=torch.tensor([-2.0, 1.0, 0.4, 3.0]),
            threshold=0.5,
            threshold_provenance="primary_protocol",
        )

        self.assertEqual(
            [record.prediction_group for record in records],
            ["TN", "FP", "TP", "TP"],
        )
        self.assertEqual([record.predicted_label for record in records], [0, 1, 1, 1])
        self.assertEqual(records[0].raw_logit, -2.0)
        self.assertEqual(records[1].raw_logit, 1.0)
        self.assertAlmostEqual(records[2].raw_logit, 0.4)
        self.assertEqual(records[3].raw_logit, 3.0)

    def test_curves_and_average_precision(self) -> None:
        roc = roc_curve_data(self.labels, self.probabilities)
        pr = precision_recall_curve_data(self.labels, self.probabilities)

        self.assertEqual(roc.area, 0.75)
        self.assertEqual(roc.x[0], 0.0)
        self.assertEqual(roc.y[0], 0.0)
        self.assertEqual(roc.false_positive_rate, roc.x)
        self.assertEqual(roc.true_positive_rate, roc.y)
        self.assertAlmostEqual(pr.average_precision, 5 / 6)
        self.assertEqual(pr.precision[-1], 1.0)
        self.assertEqual(pr.recall[-1], 0.0)

    def test_validation_threshold_selection_has_explicit_provenance(self) -> None:
        threshold = select_validation_threshold(
            self.labels,
            self.probabilities,
            partition="validation",
            objective="f1",
        )

        self.assertAlmostEqual(threshold.value, 0.6)
        self.assertEqual(threshold.provenance, "validation_f1")
        with self.assertRaisesRegex(ValueError, "validation data only"):
            select_validation_threshold(
                self.labels,
                self.probabilities,
                partition="test",
            )

    def test_test_metadata_requires_authorization(self) -> None:
        metadata = evaluation_metadata()
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "metadata.json"
            with self.assertRaisesRegex(
                ValueError, "explicit evaluation authorization"
            ):
                export_evaluation_metadata(metadata, path, partition="test")

    def test_input_validation_and_undefined_metrics(self) -> None:
        invalid_inputs = (
            (torch.empty(0), torch.empty(0), "non-empty"),
            (torch.zeros(2, 1), torch.tensor([0.2, 0.8]), "one-dimensional"),
            (torch.tensor([0, 2]), torch.tensor([0.1, 0.9]), "0 and 1"),
            (torch.tensor([0, 1]), torch.tensor([float("nan"), 0.9]), "finite"),
            (torch.tensor([0]), torch.tensor([1.2]), "between 0 and 1"),
            (torch.tensor([0, 1]), torch.tensor([0.1]), "same length"),
        )
        for labels, probabilities, message in invalid_inputs:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    calculate_metrics(labels, probabilities)

        with self.assertRaisesRegex(ValueError, "both classes"):
            calculate_metrics(torch.tensor([1, 1]), torch.tensor([0.4, 0.8]))
        with self.assertRaisesRegex(ValueError, "both classes"):
            precision_recall_curve_data(torch.tensor([0, 0]), torch.tensor([0.1, 0.8]))

        zero_predictions = calculate_metrics(
            torch.tensor([0, 1]),
            torch.tensor([0.1, 0.2]),
        )
        self.assertIsNone(zero_predictions.precision)
        self.assertEqual(zero_predictions.recall, 0.0)
        self.assertEqual(zero_predictions.f1, 0.0)
        self.assertEqual(zero_predictions.specificity, 1.0)

    def test_csv_export_and_comparison_table_preserve_missing_values(self) -> None:
        metrics = calculate_metrics(self.labels, self.probabilities)
        rows = comparison_table({("resnet18", False): metrics})
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0].architecture, "resnet18")
        self.assertIsNone(rows[1].accuracy)

        records = build_prediction_records(
            image_ids=("image-1", "image-2", "image-3", "image-4"),
            relative_paths=(
                "folder/a.png",
                "folder/b.png",
                "folder/c.png",
                "folder/d.png",
            ),
            true_labels=self.labels,
            probabilities=self.probabilities,
            raw_logits=torch.tensor([-2.0, 1.0, 0.4, 3.0]),
            threshold=0.5,
            threshold_provenance="primary_protocol",
        )
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            csv_path = export_predictions_csv(records, directory / "predictions.csv")
            comparison_path = export_comparison_csv(rows, directory / "comparison.csv")
            metadata_path = export_evaluation_metadata(
                evaluation_metadata(
                    threshold=0.5,
                    threshold_provenance="primary_protocol",
                ),
                directory / "predictions.metadata.json",
                partition="validation",
            )
            figure_paths = (
                plot_confusion_matrix(metrics.confusion_matrix, directory / "cm.svg"),
                plot_roc_curves(
                    {"ResNet18": roc_curve_data(self.labels, self.probabilities)},
                    directory / "roc.svg",
                ),
                plot_precision_recall_curves(
                    {
                        "ResNet18": precision_recall_curve_data(
                            self.labels, self.probabilities
                        )
                    },
                    directory / "pr.svg",
                ),
                plot_metric_comparison(rows, directory / "metrics.svg"),
            )
            with csv_path.open(encoding="utf-8", newline="") as predictions_file:
                exported = list(csv.DictReader(predictions_file))
            self.assertEqual(len(exported), 4)
            self.assertEqual(exported[0]["image_id"], "image-1")
            self.assertEqual(exported[0]["relative_path"], "folder/a.png")
            self.assertEqual(exported[0]["classification_threshold"], "0.5")
            self.assertEqual(exported[0]["raw_logit"], "-2")
            with comparison_path.open(encoding="utf-8", newline="") as comparison_file:
                comparison_rows = list(csv.DictReader(comparison_file))
            self.assertEqual(len(comparison_rows), 6)
            self.assertEqual(comparison_rows[1]["accuracy"], "")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["classification_threshold"], 0.5)
            self.assertEqual(metadata["threshold_provenance"], "primary_protocol")
            self.assertEqual(metadata["partition"], "validation")
            self.assertTrue(all(path.is_file() for path in figure_paths))
            self.assertTrue(
                all(
                    path.read_text(encoding="utf-8").startswith("<svg")
                    for path in figure_paths
                )
            )


if __name__ == "__main__":
    unittest.main()
