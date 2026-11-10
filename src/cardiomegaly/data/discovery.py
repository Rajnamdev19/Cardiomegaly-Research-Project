"""Filesystem inventory helpers for local research datasets."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_NIH_FILENAME = re.compile(r"^(?P<patient_id>\d{8})_(?P<image_index>\d{3})\.png$", re.I)


@dataclass(frozen=True)
class DiscoveredFile:
    """A regular file discovered under the requested dataset root."""

    path: Path
    relative_path: str
    extension: str
    size_bytes: int
    is_symlink: bool


def discover_files(dataset_root: Path) -> list[DiscoveredFile]:
    """Return a deterministic inventory without following directory symlinks."""
    root = Path(dataset_root)
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset root is not a directory: {root}")

    files: list[DiscoveredFile] = []
    for path in root.rglob("*"):
        if not path.is_file() and not path.is_symlink():
            continue
        is_symlink = path.is_symlink()
        try:
            size_bytes = path.lstat().st_size if is_symlink else path.stat().st_size
        except OSError as error:
            raise OSError(f"Cannot inspect dataset entry {path}: {error}") from error
        files.append(
            DiscoveredFile(
                path=path,
                relative_path=path.relative_to(root).as_posix(),
                extension=path.suffix.lower() or "[no extension]",
                size_bytes=size_bytes,
                is_symlink=is_symlink,
            )
        )

    return sorted(files, key=lambda item: item.relative_path.casefold())


def classify_dataset_path(relative_path: str) -> tuple[str | None, str | None]:
    """Extract conventional partition and class-directory names if present."""
    parts = Path(relative_path).parts
    partition_index = next(
        (
            index
            for index in range(len(parts) - 1, -1, -1)
            if parts[index].casefold() in {"train", "test", "validation", "val"}
        ),
        None,
    )
    if partition_index is None:
        return None, None

    partition = parts[partition_index]
    class_directory = (
        parts[partition_index + 1]
        if partition_index + 2 < len(parts)
        else None
    )
    return partition, class_directory


def parse_nih_filename(filename: str) -> dict[str, str] | None:
    """Return candidate NIH patient/image identifiers from the standard name."""
    match = _NIH_FILENAME.fullmatch(Path(filename).name)
    if match is None:
        return None
    return {
        "patient_id_candidate": match.group("patient_id"),
        "image_index_candidate": match.group("image_index"),
    }
