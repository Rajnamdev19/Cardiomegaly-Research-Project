"""Profile six completed experiment artifacts without training or test evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from cardiomegaly.efficiency.profiling import (
    DEFAULT_INPUT_SHAPE,
    benchmark_inference_latency,
    collect_benchmark_metadata,
    measure_model_size,
    profile_model_complexity,
    profile_parameters,
)
from cardiomegaly.efficiency.reporting import write_efficiency_outputs
from cardiomegaly.efficiency.training_time import aggregate_training_times
from cardiomegaly.models.factory import create_model
from cardiomegaly.models.trainability import configure_phase1, configure_phase2
from cardiomegaly.training.checkpoint import CheckpointManager

_ARCHITECTURES = ("resnet18", "efficientnet_b0", "mobilenet_v2")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        action="append",
        required=True,
        help="Completed experiment directory; provide each of the six conditions.",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("results"),
    )
    parser.add_argument(
        "--run-latency",
        action="store_true",
        help="Run the full 10-warm-up/100-repetition CPU and available CUDA benchmark.",
    )
    args = parser.parse_args()

    runs = [_load_experiment(directory) for directory in args.experiment_dir]
    conditions = {(run["architecture"], run["horizontal_flip_enabled"]) for run in runs}
    expected = {
        (architecture, flip)
        for architecture in _ARCHITECTURES
        for flip in (False, True)
    }
    if len(runs) != 6 or conditions != expected:
        raise ValueError(
            "Provide exactly one completed run for each of all six conditions"
        )

    architecture_profiles = []
    model_sizes = []
    representatives: dict[str, dict[str, Any]] = {}
    for run in runs:
        model = run["model"]
        model_sizes.append(
            measure_model_size(
                model,
                checkpoint_path=run["checkpoint_path"],
                experiment_id=run["experiment_id"],
                horizontal_flip_enabled=run["horizontal_flip_enabled"],
            )
        )
        architecture = run["architecture"]
        if architecture not in representatives or not run["horizontal_flip_enabled"]:
            representatives[architecture] = run
    for architecture in _ARCHITECTURES:
        run = representatives[architecture]
        model = run["model"]
        architecture_profiles.append(
            (
                profile_parameters(
                    model,
                    experiment_id=run["experiment_id"],
                    checkpoint_sha256=run["checkpoint_sha256"],
                ),
                profile_model_complexity(
                    model,
                    input_shape=DEFAULT_INPUT_SHAPE,
                    experiment_id=run["experiment_id"],
                    checkpoint_sha256=run["checkpoint_sha256"],
                ),
            )
        )

    cpu_latencies = []
    gpu_latencies = []
    if args.run_latency:
        for architecture in _ARCHITECTURES:
            run = representatives[architecture]
            cpu_latencies.append(
                benchmark_inference_latency(
                    run["model"],
                    device="cpu",
                    experiment_id=run["experiment_id"],
                    checkpoint_sha256=run["checkpoint_sha256"],
                )
            )
            if torch.cuda.is_available():
                gpu_latencies.append(
                    benchmark_inference_latency(
                        run["model"],
                        device="cuda",
                        experiment_id=run["experiment_id"],
                        checkpoint_sha256=run["checkpoint_sha256"],
                    )
                )

    training_comparison = aggregate_training_times(
        [run["experiment_directory"] for run in runs]
    )
    metadata = collect_benchmark_metadata(device="cpu")
    metadata.update(
        {
            "research_benchmark_performed": True,
            "run_latency_requested": args.run_latency,
            "inference_latency_performed": args.run_latency,
            "latency_devices": (
                ["cpu", "cuda"]
                if args.run_latency and torch.cuda.is_available()
                else ["cpu"]
                if args.run_latency
                else []
            ),
            "experiment_ids": [run["experiment_id"] for run in runs],
            "checkpoint_sha256_by_experiment": {
                run["experiment_id"]: run["checkpoint_sha256"] for run in runs
            },
            "training_time_hardware_comparison_status": (
                training_comparison.hardware_comparison_status
            ),
            "training_time_hardware_mismatches": list(
                training_comparison.hardware_mismatches
            ),
            "training_time_missing_conditions": list(
                training_comparison.missing_conditions
            ),
            "input_dimensions": list(DEFAULT_INPUT_SHAPE),
        }
    )
    outputs = write_efficiency_outputs(
        architecture_profiles=architecture_profiles,
        model_sizes=model_sizes,
        cpu_latencies=cpu_latencies,
        gpu_latencies=gpu_latencies,
        training_times=list(training_comparison.experiments),
        metadata=metadata,
        results_root=args.results_root,
    )
    print(f"Efficiency report: {outputs['efficiency_report_markdown']}")
    return 0


def _load_experiment(directory_value: Path) -> dict[str, Any]:
    directory = Path(directory_value).resolve()
    summary = _read_json(directory / "experiment_summary.json")
    architecture = summary.get("architecture")
    flip = summary.get("horizontal_flip_enabled")
    experiment_id = summary.get("experiment_id")
    if (
        architecture not in _ARCHITECTURES
        or not isinstance(flip, bool)
        or not isinstance(experiment_id, str)
        or not experiment_id
    ):
        raise ValueError(f"Invalid experiment summary: {directory}")
    checkpoint_path = directory / "best_overall.pth"
    payload = CheckpointManager().load(checkpoint_path, map_location="cpu")
    if (
        payload.get("experiment_id") != experiment_id
        or payload.get("architecture") != architecture
        or payload.get("horizontal_flip_enabled") != flip
        or not isinstance(payload.get("model_state_dict"), dict)
    ):
        raise ValueError(f"Selected checkpoint does not match experiment: {directory}")
    model = create_model(architecture, pretrained=False, device="cpu")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    phase = payload.get("phase")
    if phase == 1:
        configure_phase1(model)
    elif phase == 2:
        configure_phase2(model)
    else:
        raise ValueError(f"Selected checkpoint has an invalid phase: {checkpoint_path}")
    model.eval()
    return {
        "experiment_directory": directory,
        "experiment_id": experiment_id,
        "architecture": architecture,
        "horizontal_flip_enabled": flip,
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "selected_checkpoint_phase": phase,
        "model": model,
    }


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read experiment summary {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Experiment summary must be an object: {path}")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
