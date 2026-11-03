"""Atomic checkpoint persistence and safe experiment-directory allocation."""

from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

import torch


class CheckpointManager:
    """Save checkpoints through a same-directory temporary file and replace."""

    def save(self, path: Path, payload: dict[str, Any]) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".{destination.name}.",
                suffix=".tmp",
                dir=destination.parent,
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
            torch.save(payload, temporary_path)
            os.replace(temporary_path, destination)
            temporary_path = None
            return destination
        except OSError as error:
            raise OSError(
                f"Cannot atomically save checkpoint to {destination}: {error}"
            ) from error
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def load(
        self,
        path: Path,
        *,
        map_location: str | torch.device,
    ) -> dict[str, Any]:
        source = Path(path)
        try:
            payload = torch.load(source, map_location=map_location, weights_only=False)
        except (OSError, RuntimeError, EOFError) as error:
            raise OSError(f"Cannot load checkpoint {source}: {error}") from error
        if not isinstance(payload, dict):
            raise ValueError(f"Checkpoint {source} does not contain a dictionary")
        return payload


def create_experiment_directory(
    results_root: Path,
    *,
    architecture: str,
    horizontal_flip_enabled: bool,
) -> tuple[str, Path]:
    """Create a unique, non-overwriting directory for one model condition."""
    normalized_architecture = architecture.strip().lower()
    if not normalized_architecture.replace("_", "").isalnum():
        raise ValueError("architecture must be a filesystem-safe identifier")
    condition = "horizontal_flip" if horizontal_flip_enabled else "no_flip"
    experiment_id = f"{normalized_architecture}_{condition}_{uuid.uuid4().hex[:12]}"
    directory = Path(results_root) / experiment_id
    directory.mkdir(parents=True, exist_ok=False)
    return experiment_id, directory
