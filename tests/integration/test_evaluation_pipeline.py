"""Synthetic integration tests for controlled evaluation paths."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from cardiomegaly.evaluation.comparison import comparison_table
from cardiomegaly.evaluation.metrics import (
    calculate_metrics,
    precision_recall_curve_data,
    roc_curve_data,
)
from cardiomegaly.evaluation.predictions import validation_predictions
from cardiomegaly.evaluation.visualization import (
    plot_confusion_matrix,
    plot_precision_recall_curves,
    plot_roc_curves,
)
from cardiomegaly.models.base import TransferLearningModel


class _MetadataDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        partition: str,
        values: list[float],
        labels: list[int] | None = None,
    ) -> None:
        self.partition = partition
        self.dataset_root = Path(".")
        resolved_labels = labels or [index % 2 for index in range(len(values))]
        self.samples = [
            (Path(f"images/{index}.png"), resolved_labels[index])
            for index in range(len(values))
        ]
        self.values = values

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        value = self.values[index]
        return torch.full((3, 128, 128), value), torch.tensor(
            self.samples[index][1], dtype=torch.float32
        )


class _TinyNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(3, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.fc(inputs.mean(dim=(2, 3)))


def _model() -> TransferLearningModel:
    return TransferLearningModel(
        architecture="resnet18",
        backbone=_TinyNetwork(),
        classifier_path="fc",
        fine_tuning_modules=(),
    )


class EvaluationPipelineIntegrationTests(unittest.TestCase):
    def test_validation_predictions_flow_through_metrics_curves_and_confusion(
        self,
    ) -> None:
        dataset = _MetadataDataset(
            "validation",
            [-0.9, -0.5, 0.5, 0.9],
            labels=[0, 0, 1, 1],
        )
        loader = DataLoader(dataset, batch_size=2, shuffle=False)
        model = _model()
        with torch.no_grad():
            model.classifier.weight.fill_(1.0)
            model.classifier.bias.zero_()

        predictions = validation_predictions(model, loader, threshold=0.5)
        labels = torch.tensor([record.true_label for record in predictions])
        probabilities = torch.tensor(
            [record.predicted_probability for record in predictions]
        )
        metrics = calculate_metrics(labels, probabilities)
        rows = comparison_table({("resnet18", False): metrics})
        roc = roc_curve_data(labels, probabilities)
        pr = precision_recall_curve_data(labels, probabilities)

        self.assertEqual(len(predictions), 4)
        self.assertEqual(predictions[0].relative_path, "images/0.png")
        self.assertEqual(metrics.confusion_matrix.as_tuple(), (2, 0, 0, 2))
        self.assertEqual(rows[0].roc_auc, 1.0)
        self.assertEqual(roc.area, 1.0)
        self.assertEqual(pr.average_precision, 1.0)
        with TemporaryDirectory() as temporary_directory:
            figure_directory = Path(temporary_directory)
            artifacts = (
                plot_confusion_matrix(
                    metrics.confusion_matrix,
                    figure_directory / "confusion.svg",
                ),
                plot_roc_curves({"synthetic": roc}, figure_directory / "roc.svg"),
                plot_precision_recall_curves(
                    {"synthetic": pr},
                    figure_directory / "precision_recall.svg",
                ),
            )
            self.assertTrue(all(path.is_file() for path in artifacts))


if __name__ == "__main__":
    unittest.main()
