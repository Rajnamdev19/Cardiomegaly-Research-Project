"""Reproducible computational-efficiency profiling utilities."""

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
)
from cardiomegaly.efficiency.reporting import write_efficiency_outputs
from cardiomegaly.efficiency.training_time import (
    TrainingTimeComparison,
    aggregate_training_times,
)

__all__ = [
    "DEFAULT_INPUT_SHAPE",
    "ComplexityProfile",
    "InferenceLatency",
    "ModelSizeProfile",
    "ParameterProfile",
    "TrainingTimeComparison",
    "aggregate_training_times",
    "benchmark_inference_latency",
    "collect_benchmark_metadata",
    "measure_model_size",
    "profile_model_complexity",
    "profile_parameters",
    "write_efficiency_outputs",
]
