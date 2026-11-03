"""Append-only epoch history and non-overwriting JSON run artifacts."""

from __future__ import annotations

import csv
import json
import os
import platform
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy
import torch
import torchvision  # type: ignore[import-untyped]
from PIL import __version__ as pillow_version

from cardiomegaly.environment import collect_hardware_metadata


@dataclass(frozen=True)
class EpochRecord:
    """One successful or failed epoch row in the experiment history."""

    experiment_id: str
    architecture: str
    horizontal_flip_enabled: bool
    phase: int
    epoch: int
    training_loss: float | None
    validation_loss: float | None
    validation_roc_auc: float | None
    learning_rate: float | None
    learning_rate_before_scheduler: float | None
    learning_rate_changed: bool | None
    epoch_duration_seconds: float
    cumulative_phase_duration_seconds: float
    status: str
    error: str | None = None


class ExperimentLogger:
    """Write append-only CSV rows and JSON summaries for an experiment."""

    def __init__(self, experiment_directory: Path) -> None:
        self.experiment_directory = Path(experiment_directory)
        self.history_path = self.experiment_directory / "training_history.csv"

    def record(self, record: EpochRecord) -> None:
        self.experiment_directory.mkdir(parents=True, exist_ok=True)
        file_exists = self.history_path.exists()
        with self.history_path.open("a", encoding="utf-8", newline="") as history:
            writer = csv.DictWriter(history, fieldnames=list(asdict(record)))
            if not file_exists:
                writer.writeheader()
            writer.writerow(asdict(record))

    def write_json(self, filename: str, payload: dict[str, Any]) -> Path:
        if Path(filename).name != filename:
            raise ValueError("JSON artifact filename must not contain a directory")
        destination = self.experiment_directory / filename
        _atomic_json_write(destination, payload)
        return destination

    def write_initial_json(self, filename: str, payload: dict[str, Any]) -> Path:
        destination = self.experiment_directory / filename
        try:
            with destination.open("x", encoding="utf-8", newline="\n") as output:
                json.dump(payload, output, indent=2, allow_nan=False)
                output.write("\n")
        except FileExistsError:
            raise FileExistsError(
                f"Experiment artifact already exists: {destination}"
            ) from None
        return destination


def collect_environment_metadata(
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Capture relevant runtime versions and device information."""
    try:
        package_version = version("cardiomegaly-research")
    except PackageNotFoundError:
        package_version = "unavailable"
    hardware = collect_hardware_metadata(device)
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": hardware["cpu_model"],
        "cpu_thread_count": hardware["cpu_thread_count"],
        "ram_total_bytes": hardware["ram_total_bytes"],
        "gpu_model": hardware["gpu_model"],
        "gpu_memory_bytes": hardware["gpu_memory_bytes"],
        "logical_cpu_count": hardware["logical_cpu_count"],
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "numpy": numpy.__version__,
        "pillow": pillow_version,
        "project": package_version,
        "cuda_available": hardware["cuda_available"],
        "cuda_version": hardware["cuda_version"],
        "cuda_devices": hardware["cuda_devices"],
        "requested_device": str(device),
        **_git_metadata(),
    }


def _git_metadata() -> dict[str, Any]:
    repository_root = Path(__file__).resolve().parents[3]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=repository_root,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except FileNotFoundError:
        return {
            "git_commit": None,
            "git_commit_status": "git_unavailable",
            "git_worktree_dirty": None,
            "git_worktree_status": "git_unavailable",
        }
    except subprocess.TimeoutExpired:
        return {
            "git_commit": None,
            "git_commit_status": "git_timeout",
            "git_worktree_dirty": None,
            "git_worktree_status": "not_checked",
        }
    if commit.returncode != 0 or not commit.stdout.strip():
        return {
            "git_commit": None,
            "git_commit_status": "not_in_git_worktree",
            "git_worktree_dirty": None,
            "git_worktree_status": "not_checked",
        }

    try:
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repository_root,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except FileNotFoundError:
        return {
            "git_commit": commit.stdout.strip(),
            "git_commit_status": "available",
            "git_worktree_dirty": None,
            "git_worktree_status": "git_unavailable",
        }
    except subprocess.TimeoutExpired:
        return {
            "git_commit": commit.stdout.strip(),
            "git_commit_status": "available",
            "git_worktree_dirty": None,
            "git_worktree_status": "git_timeout",
        }
    return {
        "git_commit": commit.stdout.strip(),
        "git_commit_status": "available",
        "git_worktree_dirty": (
            None if status.returncode != 0 else bool(status.stdout.strip())
        ),
        "git_worktree_status": (
            "available" if status.returncode == 0 else "unavailable"
        ),
    }


def _atomic_json_write(destination: Path, payload: dict[str, Any]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(payload, temporary_file, indent=2, allow_nan=False)
            temporary_file.write("\n")
        os.replace(temporary_path, destination)
        temporary_path = None
    except OSError as error:
        raise OSError(
            f"Cannot write experiment artifact {destination}: {error}"
        ) from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
