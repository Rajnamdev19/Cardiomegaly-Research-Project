"""Refresh and verify the private Kaggle source-package inventory."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any

EXPECTED_SOURCE_FILE_COUNT = 77
MANIFEST_NAME = "source_manifest.json"


def _is_excluded_path(relative: PurePosixPath) -> bool:
    return "__pycache__" in relative.parts or relative.suffix.lower() in {
        ".pyc",
        ".pyo",
    }


def _safe_manifest_paths(manifest: dict[str, Any]) -> list[str]:
    records = manifest.get("files")
    if not isinstance(records, list) or len(records) != EXPECTED_SOURCE_FILE_COUNT:
        raise ValueError(
            f"Source manifest must list exactly {EXPECTED_SOURCE_FILE_COUNT} files"
        )
    paths: list[str] = []
    for record in records:
        relative = PurePosixPath(str(record.get("path", "")))
        if (
            relative.is_absolute()
            or not relative.parts
            or any(part in {"", ".", "..", "__pycache__"} for part in relative.parts)
            or _is_excluded_path(relative)
        ):
            raise ValueError(f"Unsafe or excluded source-package path: {relative}")
        normalized = relative.as_posix()
        if normalized in paths:
            raise ValueError(f"Duplicate source-package path: {normalized}")
        paths.append(normalized)
    return paths


def _expected_directories(file_paths: set[str]) -> set[str]:
    directories: set[str] = set()
    for relative in file_paths:
        parent = PurePosixPath(relative).parent
        while parent != PurePosixPath("."):
            directories.add(parent.as_posix())
            parent = parent.parent
    return directories


def validate_source_package(package_root: Path) -> dict[str, Any]:
    package_root = Path(package_root).resolve()
    manifest_path = package_root / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing package manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    listed_paths = set(_safe_manifest_paths(manifest))
    expected_files = listed_paths | {MANIFEST_NAME}
    actual_files = {
        path.relative_to(package_root).as_posix()
        for path in package_root.rglob("*")
        if path.is_file()
    }
    if actual_files != expected_files:
        missing = sorted(expected_files - actual_files)
        unexpected = sorted(actual_files - expected_files)
        raise ValueError(
            f"Source package inventory mismatch; missing={missing}, "
            f"unexpected={unexpected}"
        )
    expected_directories = _expected_directories(listed_paths)
    actual_directories = {
        path.relative_to(package_root).as_posix()
        for path in package_root.rglob("*")
        if path.is_dir()
    }
    if actual_directories != expected_directories:
        raise ValueError(
            "Source package directory mismatch; "
            f"missing={sorted(expected_directories - actual_directories)}, "
            f"unexpected={sorted(actual_directories - expected_directories)}"
        )
    for record in manifest["files"]:
        relative = PurePosixPath(record["path"])
        source = package_root.joinpath(*relative.parts)
        if _is_excluded_path(relative):
            raise ValueError(f"Python bytecode is forbidden: {relative}")
        content = source.read_bytes()
        if len(content) != record.get("size_bytes"):
            raise ValueError(f"Source size mismatch: {relative}")
        if hashlib.sha256(content).hexdigest() != record.get("sha256"):
            raise ValueError(f"Source SHA-256 mismatch: {relative}")
    return manifest


def refresh_source_package(project_root: Path, package_root: Path) -> str:
    project_root = Path(project_root).resolve()
    package_root = Path(package_root).resolve()
    old_manifest_path = package_root / MANIFEST_NAME
    old_manifest = json.loads(old_manifest_path.read_text(encoding="utf-8"))
    paths = _safe_manifest_paths(old_manifest)
    staged: dict[str, bytes] = {}
    records: list[dict[str, Any]] = []
    for relative in paths:
        relative_path = PurePosixPath(relative)
        if _is_excluded_path(relative_path):
            raise ValueError(f"Refusing to copy excluded package path: {relative}")
        project_file = project_root.joinpath(*relative_path.parts)
        previous_file = package_root.joinpath(*relative_path.parts)
        source = project_file if project_file.is_file() else previous_file
        if not source.is_file():
            raise FileNotFoundError(
                f"Cannot source required deployment file {relative} from "
                f"{project_file} or {previous_file}"
            )
        content = source.read_bytes()
        staged[relative] = content
        records.append(
            {
                "path": relative,
                "size_bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        )

    manifest = {
        "git_commit": old_manifest["git_commit"],
        "source_config_sha256": next(
            record["sha256"]
            for record in records
            if record["path"] == "configs/experiment.toml"
        ),
        "files": records,
    }
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    expected_files = set(staged) | {MANIFEST_NAME}
    package_root.mkdir(parents=True, exist_ok=True)

    # Copy only manifest-listed files; remove excluded/unmanifested files and
    # prune directories left empty by that cleanup.
    for path in sorted(package_root.rglob("*"), reverse=True):
        relative = path.relative_to(package_root).as_posix()
        if path.is_file() and relative not in expected_files:
            path.unlink()
    for path in sorted(package_root.rglob("*"), reverse=True):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()

    for relative, content in staged.items():
        destination = package_root.joinpath(*PurePosixPath(relative).parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    (package_root / MANIFEST_NAME).write_bytes(manifest_bytes)
    validate_source_package(package_root)
    return hashlib.sha256(manifest_bytes).hexdigest()


if __name__ == "__main__":
    repository_root = Path(__file__).resolve().parents[1]
    target = repository_root / "cloud" / "kaggle" / "private_upload" / "source_package"
    print(refresh_source_package(repository_root, target))
