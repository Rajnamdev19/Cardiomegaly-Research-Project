"""Synthetic end-to-end coverage of the efficiency profiling workflow."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from cardiomegaly.efficiency.profiling import (
    benchmark_inference_latency,
    collect_benchmark_metadata,
    measure_model_size,
    profile_model_complexity,
    profile_parameters,
)
from cardiomegaly.efficiency.reporting import write_efficiency_outputs
from cardiomegaly.efficiency.training_time import aggregate_training_times
from cardiomegaly.evaluation.comparison import ComparisonRow
from cardiomegaly.models.base import TransferLearningModel
from cardiomegaly.research_report import generate_research_report


class _Network(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 2, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(2, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.fc(self.pool(self.conv(inputs)).flatten(1))


def _model(architecture: str) -> TransferLearningModel:
    return TransferLearningModel(
        architecture=architecture,
        backbone=_Network(),
        classifier_path="fc",
        fine_tuning_modules=("conv",),
    )


class EfficiencyPipelineIntegrationTests(unittest.TestCase):
    def test_synthetic_model_to_report_workflow(self) -> None:
        environment = {
            "platform": "synthetic-os",
            "processor": "synthetic-cpu",
            "logical_cpu_count": 8,
            "python": "3.13",
            "torch": str(torch.__version__),
            "torchvision": "test-version",
            "numpy": "2.x",
            "pillow": "13.x",
            "project": "test",
            "cuda_version": None,
            "cuda_devices": [],
            "cuda_device_memory_bytes": [],
            "gpu_memory_bytes": None,
            "requested_device": "cpu",
            "cpu_thread_count": 1,
            "ram_total_bytes": 1024,
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs = []
            for index, (architecture, flip) in enumerate(
                (name, flip)
                for name in ("resnet18", "efficientnet_b0", "mobilenet_v2")
                for flip in (False, True)
            ):
                directory = root / f"run_{index}"
                directory.mkdir()
                (directory / "experiment_summary.json").write_text(
                    json.dumps(
                        {
                            "experiment_id": f"run_{index}",
                            "architecture": architecture,
                            "horizontal_flip_enabled": flip,
                        }
                    ),
                    encoding="utf-8",
                )
                (directory / "environment.json").write_text(
                    json.dumps(environment),
                    encoding="utf-8",
                )
                (directory / "effective_config.json").write_text(
                    json.dumps(
                        {
                            "configuration": {
                                "training": {
                                    "phase1_epochs": 1,
                                    "phase2_epochs": 1,
                                }
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                with (directory / "training_history.csv").open(
                    "w",
                    encoding="utf-8",
                    newline="",
                ) as stream:
                    writer = csv.DictWriter(
                        stream,
                        fieldnames=(
                            "phase",
                            "epoch",
                            "epoch_duration_seconds",
                            "status",
                        ),
                    )
                    writer.writeheader()
                    writer.writerows(
                        (
                            {
                                "phase": 1,
                                "epoch": 1,
                                "epoch_duration_seconds": 1.25,
                                "status": "completed",
                            },
                            {
                                "phase": 2,
                                "epoch": 1,
                                "epoch_duration_seconds": 2.5,
                                "status": "completed",
                            },
                        )
                    )
                runs.append(directory)

            model = _model("resnet18")
            model.eval()
            parameters = profile_parameters(model)
            complexity = profile_model_complexity(model)
            checkpoint = root / "synthetic_checkpoint.pth"
            torch.save(
                {"model_state_dict": model.state_dict(), "optimizer": {"state": {}}},
                checkpoint,
            )
            size = measure_model_size(
                model,
                checkpoint_path=checkpoint,
                experiment_id="run_0",
                horizontal_flip_enabled=False,
            )
            latency = benchmark_inference_latency(model, device="cpu")
            times = aggregate_training_times(runs)
            metadata = collect_benchmark_metadata(device="cpu")
            outputs = write_efficiency_outputs(
                architecture_profiles=[(parameters, complexity)],
                model_sizes=[size],
                cpu_latencies=[latency],
                gpu_latencies=[],
                training_times=list(times.experiments),
                metadata=metadata,
                results_root=root / "results",
                diagnostic_rows=[
                    ComparisonRow(
                        architecture="resnet18",
                        augmentation="no_flip",
                        f1=0.8,
                        roc_auc=0.9,
                    )
                ],
            )

            summary = json.loads(
                outputs["efficiency_summary"].read_text(encoding="utf-8")
            )
            self.assertTrue(outputs["parameters_figure"].is_file())
            self.assertTrue(outputs["latency_figure"].is_file())
            self.assertTrue(outputs["roc_auc_parameters_figure"].is_file())
            self.assertTrue(outputs["f1_p95_latency_figure"].is_file())
            self.assertTrue(outputs["parameters_latency_figure"].is_file())
            self.assertTrue(outputs["pareto_frontier_figure"].is_file())
            publication = generate_research_report(
                output_directory=root / "publication",
                config_path=Path("configs/experiment.toml"),
                efficiency_summary_path=outputs["efficiency_summary"],
            )
            self.assertEqual(len(summary["training_time"]), 6)
            self.assertEqual(times.hardware_comparison_status, "matched")
            self.assertEqual(size.checkpoint_file_bytes, checkpoint.stat().st_size)
            self.assertEqual(latency.repetitions, 100)
            self.assertEqual(parameters.total_parameters, 11)
            self.assertTrue(publication["efficiency_roc_auc_vs_parameters"].is_file())
            publication_report = publication["report"].read_text(encoding="utf-8")
            self.assertIn("Parameters (structural)", publication_report)
            self.assertIn("NOT_RUN", publication_report)


if __name__ == "__main__":
    unittest.main()
