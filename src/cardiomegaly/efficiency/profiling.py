"""Model complexity, serialized size, and inference-latency measurement."""

from __future__ import annotations

import hashlib
import math
import operator
import platform
import statistics
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from io import BytesIO
from pathlib import Path
from typing import Any

import torch
import torchvision  # type: ignore[import-untyped]
from torch import Tensor, nn
from torch.fx import Node, symbolic_trace
from torch.fx.passes.shape_prop import ShapeProp
from torchvision.ops import (  # type: ignore[import-untyped]
    StochasticDepth,
    stochastic_depth,
)

from cardiomegaly.environment import collect_hardware_metadata
from cardiomegaly.models.base import TransferLearningModel

DEFAULT_INPUT_SHAPE = (1, 3, 128, 128)
WARMUP_ITERATIONS = 10
MEASUREMENT_REPETITIONS = 100
P95_INTERPOLATION = "linear, rank=(n-1)*0.95"
MAC_FLOP_CONVENTION = (
    "one multiply-accumulate (one multiply plus one add) is 2 FLOPs; "
    "only Conv2d and Linear arithmetic is included"
)


@dataclass(frozen=True)
class ParameterProfile:
    architecture: str
    total_parameters: int
    trainable_parameters: int
    frozen_parameters: int
    phase1_trainable_parameters: int
    phase2_trainable_parameters: int
    experiment_id: str | None = None
    checkpoint_sha256: str | None = None


@dataclass(frozen=True)
class ComplexityProfile:
    architecture: str
    input_shape: tuple[int, ...]
    macs: int | None
    flops: int | None
    partial_macs: int
    is_complete: bool
    unsupported_operators: tuple[str, ...]
    excluded_operators: tuple[str, ...]
    tool_name: str
    tool_version: str
    counting_convention: str
    experiment_id: str | None = None
    checkpoint_sha256: str | None = None


@dataclass(frozen=True)
class ModelSizeProfile:
    architecture: str
    experiment_id: str | None
    horizontal_flip_enabled: bool | None
    raw_tensor_storage_bytes: int
    serialized_weights_bytes: int
    serialization_format: str
    checkpoint_path: str | None
    checkpoint_file_bytes: int | None
    checkpoint_sha256: str | None


@dataclass(frozen=True)
class InferenceLatency:
    architecture: str
    device: str
    input_shape: tuple[int, ...]
    dtype: str
    warmup_iterations: int
    repetitions: int
    mean_milliseconds: float
    standard_deviation_milliseconds: float
    p95_milliseconds: float
    p95_interpolation: str
    cpu_thread_count: int
    benchmark_timestamp_utc: str
    experiment_id: str | None = None
    checkpoint_sha256: str | None = None


def profile_parameters(
    model: TransferLearningModel,
    *,
    experiment_id: str | None = None,
    checkpoint_sha256: str | None = None,
) -> ParameterProfile:
    """Count instantiated parameters in current, Phase 1, and Phase 2 states."""
    parameters = tuple(model.parameters())
    total = sum(parameter.numel() for parameter in parameters)
    trainable = sum(
        parameter.numel() for parameter in parameters if parameter.requires_grad
    )
    classifier_ids = {id(parameter) for parameter in model.classifier.parameters()}
    phase2_ids = set(classifier_ids)
    for module_name in model.fine_tuning_modules:
        module = model.backbone.get_submodule(module_name)
        phase2_ids.update(id(parameter) for parameter in module.parameters())
    phase1 = sum(
        parameter.numel() for parameter in parameters if id(parameter) in classifier_ids
    )
    phase2 = sum(
        parameter.numel() for parameter in parameters if id(parameter) in phase2_ids
    )
    frozen = total - trainable
    if total != trainable + frozen:
        raise RuntimeError("Parameter counts violate trainable/frozen invariant")
    return ParameterProfile(
        architecture=model.architecture,
        total_parameters=total,
        trainable_parameters=trainable,
        frozen_parameters=frozen,
        phase1_trainable_parameters=phase1,
        phase2_trainable_parameters=phase2,
        experiment_id=experiment_id,
        checkpoint_sha256=checkpoint_sha256,
    )


def profile_model_complexity(
    model: TransferLearningModel,
    *,
    input_shape: tuple[int, ...] = DEFAULT_INPUT_SHAPE,
    experiment_id: str | None = None,
    checkpoint_sha256: str | None = None,
) -> ComplexityProfile:
    """Trace a fixed-shape forward pass; unknown compute makes totals unavailable."""
    if not input_shape or any(dimension <= 0 for dimension in input_shape):
        raise ValueError("input_shape dimensions must be positive")
    parameter = next(model.parameters(), None)
    device = torch.device("cpu") if parameter is None else parameter.device
    dtype = torch.float32 if parameter is None else parameter.dtype
    previous_training = model.training
    model.eval()
    unsupported: set[str] = set()
    excluded: set[str] = set()
    macs = 0
    try:
        traced = symbolic_trace(nn.Sequential(model.backbone))
        example = torch.zeros(input_shape, dtype=dtype, device=device)
        with torch.inference_mode():
            ShapeProp(traced).propagate(example)  # type: ignore[no-untyped-call]
        modules = dict(traced.named_modules())
        for node in traced.graph.nodes:
            if node.op == "call_module":
                module = modules[str(node.target)]
                output_count = _output_element_count(node)
                if isinstance(module, nn.Conv2d):
                    if output_count is None:
                        unsupported.add(f"Conv2d:{node.target}:missing_shape")
                        continue
                    kernel_elements = math.prod(module.kernel_size)
                    macs += (
                        output_count
                        * (module.in_channels // module.groups)
                        * kernel_elements
                    )
                elif isinstance(module, nn.Linear):
                    if output_count is None:
                        unsupported.add(f"Linear:{node.target}:missing_shape")
                        continue
                    macs += output_count * module.in_features
                elif _is_excluded_module(module):
                    excluded.add(type(module).__name__)
                else:
                    unsupported.add(f"{type(module).__name__}:{node.target}")
            elif node.op in {"call_function", "call_method"}:
                target = _operator_name(node)
                if _is_excluded_function(node):
                    excluded.add(target)
                else:
                    unsupported.add(target)
            elif node.op not in {"placeholder", "get_attr", "output"}:
                unsupported.add(f"{node.op}:{node.target}")
    except (RuntimeError, TypeError, ValueError, NotImplementedError) as error:
        unsupported.add(f"trace_error:{type(error).__name__}:{error}")
    finally:
        model.train(previous_training)

    complete = not unsupported
    return ComplexityProfile(
        architecture=model.architecture,
        input_shape=tuple(input_shape),
        macs=macs if complete else None,
        flops=macs * 2 if complete else None,
        partial_macs=macs,
        is_complete=complete,
        unsupported_operators=tuple(sorted(unsupported)),
        excluded_operators=tuple(sorted(excluded)),
        tool_name="torch.fx",
        tool_version=str(torch.__version__),
        counting_convention=MAC_FLOP_CONVENTION,
        experiment_id=experiment_id,
        checkpoint_sha256=checkpoint_sha256,
    )


def measure_model_size(
    model: TransferLearningModel,
    *,
    checkpoint_path: Path | None = None,
    experiment_id: str | None = None,
    horizontal_flip_enabled: bool | None = None,
    output_path: Path | None = None,
) -> ModelSizeProfile:
    """Measure raw state tensor bytes and uniform torch.save weight bytes."""
    original_state = model.state_dict()
    storage_keys: set[tuple[str, int, int]] = set()
    raw_bytes = 0
    for tensor in original_state.values():
        if isinstance(tensor, Tensor):
            storage = tensor.untyped_storage()
            storage_key = (
                str(tensor.device),
                storage.data_ptr(),
                storage.nbytes(),
            )
            if storage_key not in storage_keys:
                storage_keys.add(storage_key)
                raw_bytes += storage.nbytes()
    state = {
        name: tensor.detach().cpu() if isinstance(tensor, Tensor) else tensor
        for name, tensor in original_state.items()
    }
    buffer = BytesIO()
    torch.save(state, buffer)
    serialized = buffer.getvalue()
    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(serialized)
        if destination.stat().st_size != len(serialized):
            raise OSError("Serialized model weights size changed while writing")
    checkpoint = None if checkpoint_path is None else Path(checkpoint_path)
    if checkpoint is not None and not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    return ModelSizeProfile(
        architecture=model.architecture,
        experiment_id=experiment_id,
        horizontal_flip_enabled=horizontal_flip_enabled,
        raw_tensor_storage_bytes=raw_bytes,
        serialized_weights_bytes=len(serialized),
        serialization_format="torch.save(state_dict), PyTorch zip serialization",
        checkpoint_path=None if checkpoint is None else str(checkpoint.resolve()),
        checkpoint_file_bytes=(
            None if checkpoint is None else checkpoint.stat().st_size
        ),
        checkpoint_sha256=(None if checkpoint is None else _sha256_file(checkpoint)),
    )


def benchmark_inference_latency(
    model: nn.Module,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    experiment_id: str | None = None,
    checkpoint_sha256: str | None = None,
) -> InferenceLatency:
    """Benchmark only forward latency using the fixed 1x3x128x128 protocol."""
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA latency requested but CUDA is unavailable")
    model.to(target_device)
    model.eval()
    input_tensor = torch.randn(DEFAULT_INPUT_SHAPE, device=target_device, dtype=dtype)
    elapsed: list[float] = []
    with torch.inference_mode():
        for _ in range(WARMUP_ITERATIONS):
            model(input_tensor)
        for _ in range(MEASUREMENT_REPETITIONS):
            elapsed.append(
                timed_forward_milliseconds(model, input_tensor, device=target_device)
            )
    if not elapsed or any(not math.isfinite(value) for value in elapsed):
        raise RuntimeError("Latency benchmark produced invalid measurements")
    architecture = str(getattr(model, "architecture", type(model).__name__))
    return InferenceLatency(
        architecture=architecture,
        device=str(target_device),
        input_shape=DEFAULT_INPUT_SHAPE,
        dtype=str(dtype),
        warmup_iterations=WARMUP_ITERATIONS,
        repetitions=MEASUREMENT_REPETITIONS,
        mean_milliseconds=statistics.fmean(elapsed),
        standard_deviation_milliseconds=statistics.stdev(elapsed),
        p95_milliseconds=_percentile_linear(elapsed, 0.95),
        p95_interpolation=P95_INTERPOLATION,
        cpu_thread_count=torch.get_num_threads(),
        benchmark_timestamp_utc=datetime.now(UTC).isoformat(),
        experiment_id=experiment_id,
        checkpoint_sha256=checkpoint_sha256,
    )


def timed_forward_milliseconds(
    model: nn.Module,
    inputs: Tensor,
    *,
    device: torch.device,
) -> float:
    """Time one forward with CUDA synchronization outside the timed interval."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter_ns()
    model(inputs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter_ns() - started) / 1_000_000


def collect_benchmark_metadata(
    *,
    device: str | torch.device,
    input_shape: tuple[int, ...] = DEFAULT_INPUT_SHAPE,
    dtype: torch.dtype = torch.float32,
    warmup_iterations: int = WARMUP_ITERATIONS,
    repetitions: int = MEASUREMENT_REPETITIONS,
) -> dict[str, Any]:
    """Collect host/runtime information, explicitly nulling unavailable fields."""
    target = torch.device(device)
    try:
        package_version = version("cardiomegaly-research")
    except PackageNotFoundError:
        package_version = "unavailable"
    hardware = collect_hardware_metadata(target)
    return {
        "benchmark_timestamp_utc": datetime.now(UTC).isoformat(),
        "operating_system": platform.platform(),
        "python_version": platform.python_version(),
        "pytorch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "input_dimensions": list(input_shape),
        "batch_size": input_shape[0] if input_shape else None,
        "dtype": str(dtype),
        "warmup_iterations": warmup_iterations,
        "measurement_repetitions": repetitions,
        "profiling_tool": "torch.fx",
        "profiling_tool_version": str(torch.__version__),
        "project_version": package_version,
        **hardware,
    }


def _output_element_count(node: Node) -> int | None:
    tensor_meta = node.meta.get("tensor_meta")
    shape = getattr(tensor_meta, "shape", None)
    if shape is None:
        return None
    return math.prod(int(value) for value in shape)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _operator_name(node: Node) -> str:
    target = node.target
    module = getattr(target, "__module__", "")
    name = getattr(target, "__qualname__", str(target))
    return f"{module}.{name}" if module else name


def _is_excluded_module(module: nn.Module) -> bool:
    return isinstance(
        module,
        (
            nn.modules.batchnorm._BatchNorm,
            nn.ReLU,
            nn.ReLU6,
            nn.SiLU,
            nn.Hardswish,
            nn.Sigmoid,
            nn.Tanh,
            nn.Dropout,
            nn.Identity,
            nn.Flatten,
            nn.AdaptiveAvgPool2d,
            nn.AvgPool2d,
            nn.MaxPool2d,
            nn.ZeroPad2d,
            StochasticDepth,
        ),
    )


def _is_excluded_function(node: Node) -> bool:
    target = node.target
    if target in {
        operator.add,
        operator.mul,
        operator.getitem,
        torch.flatten,
        torch.nn.functional.adaptive_avg_pool2d,
        stochastic_depth,
    }:
        return True
    return node.op == "call_method" and target in {
        "flatten",
        "view",
        "reshape",
        "size",
    }


def _percentile_linear(values: Iterable[float], percentile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot calculate a percentile from no values")
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction
