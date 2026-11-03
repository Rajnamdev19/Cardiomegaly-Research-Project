"""Unit tests for reusable efficiency profiling and reporting."""

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torchvision
from torch import nn

from cardiomegaly.efficiency.profiling import (
    DEFAULT_INPUT_SHAPE,
    ComplexityProfile,
    InferenceLatency,
    ModelSizeProfile,
    ParameterProfile,
    benchmark_inference_latency,
    collect_benchmark_metadata,
    measure_model_size,
    profile_model_complexity,
    profile_parameters,
    timed_forward_milliseconds,
)
from cardiomegaly.efficiency.reporting import (
    _pareto_frontier,
    select_efficiency_tradeoff_points,
    write_efficiency_outputs,
)
from cardiomegaly.efficiency.training_time import aggregate_training_times
from cardiomegaly.evaluation.comparison import ComparisonRow
from cardiomegaly.models.base import TransferLearningModel


class _TinyNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3)
        self.activation = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = self.activation(self.conv(inputs))
        return self.fc(self.pool(inputs).flatten(1))


class _UnsupportedNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 1)
        self.activation = nn.ReLU()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.activation(self.fc(torch.sin(inputs)))


def _model(network: nn.Module | None = None) -> TransferLearningModel:
    return TransferLearningModel(
        architecture="synthetic",
        backbone=network or _TinyNetwork(),
        classifier_path="fc",
        fine_tuning_modules=("conv",),
    )


class _Counter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return inputs


class ParameterAndComplexityTests(unittest.TestCase):
    def test_parameter_counts_cover_current_and_both_training_phases(self) -> None:
        model = _model()
        model.backbone.conv.weight.requires_grad_(False)
        model.backbone.conv.bias.requires_grad_(False)

        profile = profile_parameters(model)

        self.assertEqual(profile.total_parameters, 117)
        self.assertEqual(profile.trainable_parameters, 5)
        self.assertEqual(profile.frozen_parameters, 112)
        self.assertEqual(profile.phase1_trainable_parameters, 5)
        self.assertEqual(profile.phase2_trainable_parameters, 117)
        self.assertEqual(
            profile.total_parameters,
            profile.trainable_parameters + profile.frozen_parameters,
        )

    def test_conv_and_linear_mac_counts_use_documented_multiply_accumulates(
        self,
    ) -> None:
        result = profile_model_complexity(
            _model(),
            input_shape=(1, 3, 8, 8),
        )

        self.assertEqual(result.macs, 3_892)
        self.assertEqual(result.flops, 7_784)
        self.assertTrue(result.is_complete)
        self.assertEqual(result.tool_name, "torch.fx")
        self.assertEqual(result.input_shape, (1, 3, 8, 8))

    def test_unknown_computational_operator_does_not_claim_exact_totals(self) -> None:
        model = _model(_UnsupportedNetwork())

        result = profile_model_complexity(model, input_shape=(1, 4))

        self.assertIsNone(result.macs)
        self.assertIsNone(result.flops)
        self.assertGreater(result.partial_macs, 0)
        self.assertIn("sin", " ".join(result.unsupported_operators))

    def test_isolated_conv_and_linear_counts(self) -> None:
        conv_model = TransferLearningModel(
            architecture="conv_only",
            backbone=nn.Conv2d(3, 2, kernel_size=2),
            classifier_path="",
            fine_tuning_modules=(),
        )
        linear_model = TransferLearningModel(
            architecture="linear_only",
            backbone=nn.Linear(4, 2),
            classifier_path="",
            fine_tuning_modules=(),
        )

        conv_result = profile_model_complexity(
            conv_model,
            input_shape=(1, 3, 4, 4),
        )
        linear_result = profile_model_complexity(
            linear_model,
            input_shape=(1, 4),
        )

        self.assertEqual(conv_result.macs, 216)
        self.assertEqual(linear_result.macs, 8)

    def test_grouped_convolution_counts_groups_stride_and_dilation(self) -> None:
        model = _model(
            nn.Sequential(
                nn.Conv2d(
                    4,
                    6,
                    kernel_size=(3, 2),
                    stride=(2, 3),
                    padding=(1, 0),
                    dilation=(2, 2),
                    groups=2,
                )
            )
        )

        result = profile_model_complexity(model, input_shape=(1, 4, 11, 13))

        # Output is (1, 6, 5, 4); each output uses (4/2)*3*2 MACs.
        self.assertEqual(result.macs, 1_440)
        self.assertEqual(result.flops, 2_880)
        self.assertTrue(result.is_complete)

    def test_depthwise_convolution_counts_per_group_channels(self) -> None:
        model = _model(
            nn.Sequential(
                nn.Conv2d(
                    4,
                    8,
                    kernel_size=3,
                    stride=2,
                    padding=2,
                    dilation=2,
                    groups=4,
                )
            )
        )

        result = profile_model_complexity(model, input_shape=(1, 4, 9, 9))

        # Output is (1, 8, 5, 5); each output uses one input channel * 3*3.
        self.assertEqual(result.macs, 1_800)
        self.assertEqual(result.flops, 3_600)
        self.assertTrue(result.is_complete)

    def test_strided_convolution_uses_output_spatial_dimensions(self) -> None:
        model = _model(nn.Sequential(nn.Conv2d(3, 2, kernel_size=3, stride=2)))

        result = profile_model_complexity(model, input_shape=(1, 3, 7, 7))

        # Output is (1, 2, 3, 3); each output uses 3*3*3 MACs.
        self.assertEqual(result.macs, 486)
        self.assertEqual(result.flops, 972)

    def test_dilated_convolution_uses_effective_kernel_extent(self) -> None:
        model = _model(nn.Sequential(nn.Conv2d(2, 3, kernel_size=2, dilation=2)))

        result = profile_model_complexity(model, input_shape=(1, 2, 6, 6))

        # Effective kernel is 3x3; output is (1, 3, 4, 4).
        self.assertEqual(result.macs, 384)
        self.assertEqual(result.flops, 768)

    def test_linear_with_batched_inputs_counts_each_output_vector(self) -> None:
        model = _model(nn.Sequential(nn.Linear(4, 2)))

        result = profile_model_complexity(model, input_shape=(3, 4))

        self.assertEqual(result.macs, 24)
        self.assertEqual(result.flops, 48)
        self.assertTrue(result.is_complete)

    def test_production_architectures_have_complete_scoped_counts(self) -> None:
        from cardiomegaly.models.factory import create_model

        for architecture in ("resnet18", "efficientnet_b0", "mobilenet_v2"):
            with self.subTest(architecture=architecture):
                model = create_model(architecture, pretrained=False, device="cpu")
                result = profile_model_complexity(model)

                self.assertTrue(result.is_complete)
                self.assertEqual(result.unsupported_operators, ())
                self.assertIsInstance(result.macs, int)
                self.assertEqual(result.flops, result.macs * 2)


class ModelSizeTests(unittest.TestCase):
    def test_raw_storage_serialized_weights_and_full_checkpoint_are_separate(
        self,
    ) -> None:
        model = _model()
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "checkpoint.pth"
            weights_path = Path(temporary) / "weights.pth"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": {"state": "x" * 4000},
                },
                checkpoint,
            )
            checkpoint_size = checkpoint.stat().st_size

            result = measure_model_size(
                model,
                checkpoint_path=checkpoint,
                output_path=weights_path,
            )
            weights_size = weights_path.stat().st_size

        expected_raw = sum(
            tensor.numel() * tensor.element_size()
            for tensor in model.state_dict().values()
        )
        self.assertEqual(result.raw_tensor_storage_bytes, expected_raw)
        self.assertGreater(result.serialized_weights_bytes, expected_raw)
        self.assertEqual(result.serialized_weights_bytes, weights_size)
        self.assertEqual(result.checkpoint_file_bytes, checkpoint_size)
        self.assertGreater(
            result.checkpoint_file_bytes, result.serialized_weights_bytes
        )


class LatencyTests(unittest.TestCase):
    def test_latency_uses_required_shape_iterations_and_statistics(self) -> None:
        model = _Counter()
        timer_values = []
        durations_ns = [1_000_000, 2_000_000, 3_000_000, 4_000_000] * 25
        for duration in durations_ns:
            timer_values.extend((0, duration))

        with patch(
            "cardiomegaly.efficiency.profiling.time.perf_counter_ns",
            side_effect=timer_values,
        ):
            result = benchmark_inference_latency(model, device="cpu")

        self.assertEqual(model.calls, 110)
        self.assertEqual(result.input_shape, DEFAULT_INPUT_SHAPE)
        self.assertEqual(result.warmup_iterations, 10)
        self.assertEqual(result.repetitions, 100)
        self.assertEqual(result.mean_milliseconds, 2.5)
        self.assertAlmostEqual(
            result.standard_deviation_milliseconds,
            math.sqrt(125 / 99),
        )
        self.assertAlmostEqual(result.p95_milliseconds, 4.0)
        self.assertEqual(result.device, "cpu")

    def test_cuda_timing_synchronizes_immediately_around_forward(self) -> None:
        model = _Counter()
        device = torch.device("cuda")
        calls: list[str] = []
        timer_values = iter((0, 1_000_000))

        def fake_timer() -> int:
            calls.append("timer")
            return next(timer_values)

        with (
            patch(
                "cardiomegaly.efficiency.profiling.torch.cuda.synchronize",
                side_effect=lambda *_args: calls.append("sync"),
            ),
            patch(
                "cardiomegaly.efficiency.profiling.time.perf_counter_ns",
                side_effect=fake_timer,
            ),
        ):
            elapsed = timed_forward_milliseconds(
                model,
                torch.zeros(1),
                device=device,
            )

        self.assertEqual(elapsed, 1.0)
        self.assertEqual(calls, ["sync", "timer", "sync", "timer"])

    def test_cuda_latency_is_rejected_when_cuda_is_unavailable(self) -> None:
        with (
            patch(
                "cardiomegaly.efficiency.profiling.torch.cuda.is_available",
                return_value=False,
            ),
            self.assertRaisesRegex(RuntimeError, "CUDA is unavailable"),
        ):
            benchmark_inference_latency(_Counter(), device="cuda")


class TrainingTimeTests(unittest.TestCase):
    def _write_experiment(
        self,
        root: Path,
        architecture: str,
        flip: bool,
        experiment_id: str,
        phase_durations: tuple[list[float], list[float]],
        environment: dict[str, object],
    ) -> Path:
        directory = root / experiment_id
        directory.mkdir()
        (directory / "experiment_summary.json").write_text(
            json.dumps(
                {
                    "experiment_id": experiment_id,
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
                            "phase1_epochs": len(phase_durations[0]),
                            "phase2_epochs": len(phase_durations[1]),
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
                fieldnames=("phase", "epoch", "epoch_duration_seconds", "status"),
            )
            writer.writeheader()
            for phase, durations in enumerate(phase_durations, start=1):
                for epoch, duration in enumerate(durations, start=1):
                    writer.writerow(
                        {
                            "phase": phase,
                            "epoch": epoch,
                            "epoch_duration_seconds": duration,
                            "status": "completed",
                        }
                    )
        return directory

    def test_phase_and_total_durations_aggregate_across_six_conditions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            environment = {
                "platform": "test-os",
                "processor": "test-cpu",
                "logical_cpu_count": 8,
                "python": "3.13",
                "torch": "2.x",
                "torchvision": "0.x",
                "numpy": "2.x",
                "pillow": "13.x",
                "project": "test",
                "cuda_version": None,
                "cuda_devices": [],
                "cuda_device_memory_bytes": [],
                "gpu_memory_bytes": None,
                "requested_device": "cpu",
                "cpu_thread_count": 4,
                "ram_total_bytes": 1000,
            }
            directories = [
                self._write_experiment(
                    root,
                    architecture,
                    flip,
                    f"{architecture}_{int(flip)}",
                    ([1.0, 3.0], [2.0]),
                    environment,
                )
                for architecture in ("resnet18", "efficientnet_b0", "mobilenet_v2")
                for flip in (False, True)
            ]

            result = aggregate_training_times(directories)

        self.assertEqual(len(result.experiments), 6)
        first = result.experiments[0]
        self.assertEqual(first.phase1_total_seconds, 4.0)
        self.assertEqual(first.phase1_mean_epoch_seconds, 2.0)
        self.assertEqual(first.phase2_total_seconds, 2.0)
        self.assertEqual(first.phase2_mean_epoch_seconds, 2.0)
        self.assertEqual(first.overall_total_seconds, 6.0)
        self.assertEqual(result.hardware_comparison_status, "matched")
        self.assertTrue(
            all(row.hardware_comparison_qualified for row in result.experiments)
        )

    def test_missing_and_mismatched_environment_is_flagged_not_combined(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline = {
                "platform": "test-os",
                "processor": "test-cpu",
                "logical_cpu_count": 8,
                "python": "3.13",
                "torch": "2.x",
                "torchvision": "0.x",
                "numpy": "2.x",
                "pillow": "13.x",
                "project": "test",
                "cuda_version": None,
                "cuda_devices": [],
                "cuda_device_memory_bytes": [],
                "gpu_memory_bytes": None,
                "requested_device": "cpu",
                "cpu_thread_count": 4,
                "ram_total_bytes": 1000,
            }
            directories = []
            for index, (architecture, flip) in enumerate(
                (name, flip)
                for name in ("resnet18", "efficientnet_b0", "mobilenet_v2")
                for flip in (False, True)
            ):
                environment = dict(baseline)
                if index == 0:
                    environment["pillow"] = "12.x"
                if index == 1:
                    environment.pop("ram_total_bytes")
                directories.append(
                    self._write_experiment(
                        root,
                        architecture,
                        flip,
                        f"run_{index}",
                        (([], [2.0]) if index == 2 else ([1.0], [2.0])),
                        environment,
                    )
                )

            result = aggregate_training_times(directories)

        self.assertEqual(result.hardware_comparison_status, "mismatched")
        self.assertFalse(
            any(row.hardware_comparison_qualified for row in result.experiments)
        )
        self.assertIsNone(result.experiments[2].phase1_total_seconds)

    def test_missing_experiment_directories_remain_missing(self) -> None:
        result = aggregate_training_times([])

        self.assertEqual(len(result.experiments), 6)
        self.assertEqual(result.hardware_comparison_status, "incomplete_experiments")
        self.assertEqual(len(result.missing_conditions), 6)
        self.assertTrue(
            all(row.overall_total_seconds is None for row in result.experiments)
        )


class BenchmarkMetadataTests(unittest.TestCase):
    def test_cpu_metadata_identifies_runtime_and_does_not_claim_gpu(self) -> None:
        metadata = collect_benchmark_metadata(device="cpu")

        self.assertEqual(metadata["device_used"], "cpu")
        self.assertEqual(metadata["input_dimensions"], [1, 3, 128, 128])
        self.assertEqual(metadata["batch_size"], 1)
        self.assertEqual(metadata["pytorch_version"], str(torch.__version__))
        self.assertEqual(metadata["torchvision_version"], str(torchvision.__version__))
        self.assertEqual(metadata["warmup_iterations"], 10)
        self.assertEqual(metadata["measurement_repetitions"], 100)
        self.assertFalse(metadata["cuda_available"])
        self.assertIsNone(metadata["gpu_model"])
        self.assertIsNone(metadata["gpu_memory_bytes"])
        self.assertIsInstance(metadata["cpu_thread_count"], int)
        self.assertIn("ram_total_bytes", metadata)

    def test_unavailable_hardware_facts_are_explicit_nulls(self) -> None:
        with (
            patch(
                "cardiomegaly.environment.platform.processor",
                return_value="",
            ),
            patch.dict("os.environ", {}, clear=True),
            patch(
                "cardiomegaly.environment._ram_total_bytes",
                return_value=None,
            ),
        ):
            metadata = collect_benchmark_metadata(device="cpu")

        self.assertIsNone(metadata["cpu_model"])
        self.assertIsNone(metadata["ram_total_bytes"])


class EfficiencyOutputTests(unittest.TestCase):
    def test_tradeoff_selection_matches_diagnostic_architecture_and_experiment(
        self,
    ) -> None:
        parameters = ParameterProfile("resnet18", 100, 100, 0, 100, 100)
        complexity = ComplexityProfile(
            architecture="resnet18",
            input_shape=(1, 3, 8, 8),
            macs=100,
            flops=200,
            partial_macs=100,
            is_complete=True,
            unsupported_operators=(),
            excluded_operators=(),
            tool_name="synthetic",
            tool_version="1",
            counting_convention="synthetic",
        )
        matching_size = ModelSizeProfile(
            architecture="resnet18",
            experiment_id="resnet-no-flip",
            horizontal_flip_enabled=False,
            raw_tensor_storage_bytes=120,
            serialized_weights_bytes=100,
            serialization_format="synthetic",
            checkpoint_path=None,
            checkpoint_file_bytes=None,
            checkpoint_sha256=None,
        )
        mismatched_size = ModelSizeProfile(
            architecture="efficientnet_b0",
            experiment_id="efficient-run",
            horizontal_flip_enabled=False,
            raw_tensor_storage_bytes=120,
            serialized_weights_bytes=200,
            serialization_format="synthetic",
            checkpoint_path=None,
            checkpoint_file_bytes=None,
            checkpoint_sha256=None,
        )

        def latency(
            architecture: str,
            experiment_id: str,
            p95: float,
        ) -> InferenceLatency:
            return InferenceLatency(
                architecture=architecture,
                device="cpu",
                input_shape=(1, 3, 8, 8),
                dtype="float32",
                warmup_iterations=1,
                repetitions=10,
                mean_milliseconds=p95 / 2,
                standard_deviation_milliseconds=0.1,
                p95_milliseconds=p95,
                p95_interpolation="linear",
                cpu_thread_count=1,
                benchmark_timestamp_utc="synthetic",
                experiment_id=experiment_id,
            )

        points = select_efficiency_tradeoff_points(
            architecture_profiles=[(parameters, complexity)],
            model_sizes=[matching_size, mismatched_size],
            cpu_latencies=[
                latency("resnet18", "resnet-no-flip", 12.0),
                latency("resnet18", "another-resnet-run", 90.0),
                latency("efficientnet_b0", "efficient-run", 45.0),
                latency("resnet18", "efficient-run", 99.0),
            ],
            diagnostic_rows=[
                ComparisonRow(
                    architecture="resnet18",
                    augmentation="no_flip",
                    f1=0.82,
                    roc_auc=0.91,
                ),
                ComparisonRow(
                    architecture="synthetic",
                    augmentation="no_flip",
                    f1=0.99,
                    roc_auc=0.99,
                ),
            ],
        )

        self.assertEqual(
            points.roc_auc_parameters,
            (("resnet18/no_flip", 100.0, 0.91),),
        )
        self.assertEqual(
            points.f1_p95_latency,
            (("resnet18/no_flip", 12.0, 0.82),),
        )
        self.assertEqual(
            points.model_size_latency,
            (("resnet-no-flip", 100.0, 12.0), ("efficient-run", 200.0, 45.0)),
        )

    def test_tradeoff_selection_empty_inputs_have_no_fabricated_points(self) -> None:
        points = select_efficiency_tradeoff_points(
            architecture_profiles=[],
            model_sizes=[],
            cpu_latencies=[],
            diagnostic_rows=[],
        )
        self.assertEqual(points.roc_auc_parameters, ())
        self.assertEqual(points.f1_p95_latency, ())
        self.assertEqual(points.model_size_latency, ())
        self.assertEqual(points.parameters_latency, ())

    def test_pareto_frontier_excludes_dominated_points_only(self) -> None:
        frontier = _pareto_frontier(
            (
                ("efficient-low", 1.0, 0.70),
                ("accurate-high", 2.0, 0.80),
                ("dominated-low", 3.0, 0.60),
                ("dominated-mid", 2.0, 0.70),
            ),
            maximize_y=True,
            minimize_x=True,
        )
        self.assertEqual(
            frontier,
            (("efficient-low", 1.0, 0.70), ("accurate-high", 2.0, 0.80)),
        )

    def test_markdown_preserves_incomplete_counts_and_scope_limitations(
        self,
    ) -> None:
        model = TransferLearningModel(
            architecture="synthetic",
            backbone=_UnsupportedNetwork(),
            classifier_path="fc",
            fine_tuning_modules=(),
        )
        parameters = profile_parameters(model)
        complexity = profile_model_complexity(model, input_shape=(1, 4))

        with tempfile.TemporaryDirectory() as temporary:
            paths = write_efficiency_outputs(
                architecture_profiles=[(parameters, complexity)],
                model_sizes=[],
                cpu_latencies=[],
                gpu_latencies=[],
                training_times=[],
                metadata={},
                results_root=Path(temporary),
            )
            markdown = paths["efficiency_report_markdown"].read_text(encoding="utf-8")
            report = json.loads(
                paths["efficiency_report_json"].read_text(encoding="utf-8")
            )

        self.assertIn("Counting scope: **Conv2d + Linear arithmetic only.", markdown)
        self.assertIn("Counting convention: **1 MAC = 2 FLOPs**", markdown)
        self.assertIn("Complete within Conv2d + Linear scope", markdown)
        self.assertIn("Partial MACs", markdown)
        self.assertIn(str(complexity.partial_macs), markdown)
        self.assertIn("Unsupported operators", markdown)
        self.assertIn("sin", markdown)
        self.assertIn("Intentionally excluded operators", markdown)
        self.assertIn("ReLU", markdown)
        self.assertIn("torch.fx", markdown)
        self.assertIn(complexity.tool_version, markdown)
        self.assertIn("not whole-network FLOP totals", markdown)
        self.assertIn("At least one MAC/FLOP result is incomplete", markdown)
        reported_row = report["architecture_complexity"][0]
        self.assertFalse(reported_row["complete_within_conv2d_linear_scope"])
        self.assertEqual(reported_row["partial_macs"], complexity.partial_macs)
        self.assertIn("sin", " ".join(reported_row["unsupported_operators"]))

    def test_reporting_writes_tables_json_and_png_figures_without_fabrication(
        self,
    ) -> None:
        model = _model()
        parameters = profile_parameters(model)
        complexity = profile_model_complexity(model, input_shape=(1, 3, 8, 8))
        size = measure_model_size(model)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output_paths = write_efficiency_outputs(
                architecture_profiles=[(parameters, complexity)],
                model_sizes=[size],
                cpu_latencies=[],
                gpu_latencies=[],
                training_times=[],
                metadata={"device": "cpu"},
                results_root=root,
            )

            expected = (
                root / "efficiency" / "architecture_complexity.csv",
                root / "efficiency" / "model_size.csv",
                root / "efficiency" / "latency_cpu.csv",
                root / "efficiency" / "latency_gpu.csv",
                root / "efficiency" / "training_time.csv",
                root / "efficiency" / "benchmark_metadata.json",
                root / "efficiency" / "efficiency_summary.json",
                root / "reports" / "efficiency_report.json",
                root / "reports" / "efficiency_report.md",
                *(
                    root / "figures" / "efficiency" / name
                    for name in (
                        "parameters_comparison.png",
                        "macs_flops_comparison.png",
                        "latency_comparison.png",
                        "model_size_comparison.png",
                        "training_time_comparison.png",
                        "roc_auc_vs_parameters.png",
                        "f1_vs_p95_latency.png",
                        "model_size_vs_latency.png",
                        "parameters_vs_latency.png",
                        "roc_auc_parameter_pareto.png",
                    )
                ),
            )
            for path in expected:
                self.assertTrue(path.is_file(), path)
            report = json.loads(
                (root / "reports" / "efficiency_report.json").read_text(
                    encoding="utf-8"
                )
            )

        self.assertEqual(len(output_paths), len(expected))
        self.assertEqual(report["training_time"], [])
        self.assertEqual(report["cpu_latency"], [])
        self.assertFalse(report["research_benchmark_performed"])


if __name__ == "__main__":
    unittest.main()
