"""Dataset and DataLoader adapters for the immutable split manifest."""

from __future__ import annotations

import csv
import random
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from cardiomegaly.data.configuration import DataPipelineConfig
from cardiomegaly.data.preprocessing import build_image_transform, load_grayscale_rgb

Partition = Literal["train", "validation", "test"]
ImageTransform = Callable[[Image.Image], Tensor]
_MANIFEST_COLUMNS = {"relative_path", "directory_label", "final_partition"}


class ManifestImageDataset(Dataset[tuple[Tensor, Tensor]]):
    """Read one final partition from the split manifest."""

    def __init__(
        self,
        *,
        manifest_path: Path,
        dataset_root: Path,
        partition: Partition,
        label_mapping: Mapping[str, int],
        transform: ImageTransform,
        image_size: tuple[int, int],
    ) -> None:
        if partition not in {"train", "validation", "test"}:
            raise ValueError(f"Unsupported partition: {partition}")
        if set(label_mapping.values()) != {0, 1}:
            raise ValueError("label_mapping must map directory labels to 0 and 1")

        self.partition = partition
        self.transform = transform
        self.image_size = image_size
        self.dataset_root = Path(dataset_root).resolve()
        self.samples: list[tuple[Path, int]] = []
        manifest = Path(manifest_path)
        try:
            with manifest.open(encoding="utf-8-sig", newline="") as manifest_file:
                reader = csv.DictReader(manifest_file)
                missing_columns = _MANIFEST_COLUMNS - set(reader.fieldnames or ())
                if missing_columns:
                    missing = ", ".join(sorted(missing_columns))
                    raise ValueError(
                        f"Split manifest {manifest} is missing columns: {missing}"
                    )

                for line_number, row in enumerate(reader, start=2):
                    if row["final_partition"] != partition:
                        continue
                    relative_path = (row["relative_path"] or "").strip()
                    directory_label = (row["directory_label"] or "").strip()
                    if not relative_path:
                        raise ValueError(
                            f"Empty relative_path at {manifest}:{line_number}"
                        )
                    if directory_label not in label_mapping:
                        raise ValueError(
                            f"Unmapped directory label {directory_label!r} "
                            f"at {manifest}:{line_number}"
                        )
                    relative = Path(relative_path)
                    if relative.is_absolute():
                        raise ValueError(
                            f"Absolute image path is not allowed at "
                            f"{manifest}:{line_number}: {relative_path}"
                        )
                    image_path = (self.dataset_root / relative).resolve()
                    if not image_path.is_relative_to(self.dataset_root):
                        raise ValueError(
                            f"Image path escapes dataset root at "
                            f"{manifest}:{line_number}: {relative_path}"
                        )
                    self.samples.append(
                        (image_path, int(label_mapping[directory_label]))
                    )
        except OSError as error:
            raise OSError(f"Cannot read split manifest {manifest}: {error}") from error

        if not self.samples:
            raise ValueError(
                f"No images found for partition {partition!r} in {manifest}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        image_path, label_value = self.samples[index]
        image = load_grayscale_rgb(image_path, self.image_size)
        return self.transform(image), torch.tensor(label_value, dtype=torch.float32)


def create_dataset(
    config: DataPipelineConfig,
    *,
    partition: Partition,
    horizontal_flip_enabled: bool = False,
    manifest_path: Path | None = None,
    dataset_root: Path | None = None,
) -> ManifestImageDataset:
    """Create a manifest-backed dataset from the central experiment config."""
    training = partition == "train"
    transform = build_image_transform(
        config.preprocessing,
        training=training,
        horizontal_flip_enabled=horizontal_flip_enabled,
    )
    return ManifestImageDataset(
        manifest_path=manifest_path or config.split_manifest_path,
        dataset_root=dataset_root or config.dataset_root,
        partition=partition,
        label_mapping=config.label_mapping,
        transform=transform,
        image_size=config.preprocessing.image_size,
    )


def _seed_worker(_worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def seed_data_pipeline(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch before constructing a training run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_data_loader(
    dataset: ManifestImageDataset,
    *,
    config: DataPipelineConfig,
    batch_size: int | None = None,
    seed: int | None = None,
    num_workers: int = 0,
) -> DataLoader[tuple[Tensor, Tensor]]:
    """Build a reproducibly shuffled training loader or ordered eval loader."""
    resolved_batch_size = config.batch_size if batch_size is None else batch_size
    resolved_seed = config.seed if seed is None else seed
    if resolved_batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative")

    generator = torch.Generator()
    generator.manual_seed(resolved_seed)
    return DataLoader(
        dataset,
        batch_size=resolved_batch_size,
        shuffle=dataset.partition == "train",
        generator=generator,
        num_workers=num_workers,
        worker_init_fn=_seed_worker,
        drop_last=False,
    )
