"""Metric edge-case and provenance-lock tests using synthetic artifacts."""

import unittest

import torch

from cardiomegaly.evaluation.metrics import (
    calculate_metrics,
    precision_recall_curve_data,
    roc_curve_data,
)


class MetricEdgeCaseTests(unittest.TestCase):
    def test_tied_scores_use_average_ranks_and_grouped_average_precision(self) -> None:
        labels = torch.tensor([1, 0, 1, 0])
        probabilities = torch.tensor([0.9, 0.8, 0.8, 0.1])

        self.assertAlmostEqual(roc_curve_data(labels, probabilities).area, 0.875)
        self.assertAlmostEqual(
            precision_recall_curve_data(labels, probabilities).average_precision,
            5 / 6,
        )

    def test_highly_imbalanced_hand_calculation(self) -> None:
        labels = torch.tensor([1] + [0] * 9)
        probabilities = torch.tensor(
            [0.01, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
        )

        self.assertEqual(roc_curve_data(labels, probabilities).area, 0.0)
        self.assertAlmostEqual(
            precision_recall_curve_data(labels, probabilities).average_precision,
            0.1,
        )
        metrics = calculate_metrics(labels, probabilities, threshold=0.5)
        self.assertEqual(metrics.accuracy, 0.4)
        self.assertEqual(metrics.precision, 0.0)
        self.assertEqual(metrics.recall, 0.0)
        self.assertEqual(metrics.specificity, 4 / 9)
        self.assertEqual(metrics.f1, 0.0)

    def test_both_missing_class_directions_reject_auc_metrics(self) -> None:
        for labels in (torch.zeros(3), torch.ones(3)):
            with self.subTest(labels=labels.tolist()):
                with self.assertRaisesRegex(ValueError, "both classes"):
                    roc_curve_data(labels, torch.tensor([0.1, 0.5, 0.9]))
                with self.assertRaisesRegex(ValueError, "both classes"):
                    precision_recall_curve_data(labels, torch.tensor([0.1, 0.5, 0.9]))
                with self.assertRaisesRegex(ValueError, "both classes"):
                    calculate_metrics(labels, torch.tensor([0.1, 0.5, 0.9]))

    def test_exact_probability_threshold_boundaries_are_positive(self) -> None:
        labels = torch.tensor([0, 1])
        probabilities = torch.tensor([0.0, 1.0])

        at_zero = calculate_metrics(labels, probabilities, threshold=0.0)
        self.assertEqual(at_zero.confusion_matrix.as_tuple(), (0, 1, 0, 1))
        at_one = calculate_metrics(labels, probabilities, threshold=1.0)
        self.assertEqual(at_one.confusion_matrix.as_tuple(), (1, 0, 0, 1))

    def test_nonfinite_empty_and_out_of_range_probabilities_reject(self) -> None:
        cases = (
            (torch.tensor([float("inf")]), "finite"),
            (torch.tensor([float("-inf")]), "finite"),
            (torch.tensor([float("nan")]), "finite"),
            (torch.empty(0), "non-empty"),
            (torch.tensor([-0.01]), "between 0 and 1"),
            (torch.tensor([1.01]), "between 0 and 1"),
        )
        for probabilities, message in cases:
            labels = torch.ones(probabilities.numel())
            with self.subTest(probabilities=probabilities.tolist()):
                with self.assertRaisesRegex(ValueError, message):
                    calculate_metrics(labels, probabilities)


if __name__ == "__main__":
    unittest.main()
