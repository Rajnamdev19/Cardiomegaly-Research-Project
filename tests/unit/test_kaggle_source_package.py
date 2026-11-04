"""Tests for exact Kaggle source-package inventory validation."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.refresh_kaggle_source_package import (
    EXPECTED_SOURCE_FILE_COUNT,
    refresh_source_package,
    validate_source_package,
)


class KaggleSourcePackageTests(unittest.TestCase):
    def test_exact_package_inventory_accepts_78_expected_files(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            package = Path(temporary_directory)
            records = []
            for index in range(EXPECTED_SOURCE_FILE_COUNT):
                relative = f"src/module_{index:02}.py"
                content = f"value = {index}\n".encode()
                path = package / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
                records.append(
                    {
                        "path": relative,
                        "size_bytes": len(content),
                        "sha256": hashlib.sha256(content).hexdigest(),
                    }
                )
            (package / "source_manifest.json").write_text(
                json.dumps({"files": records}),
                encoding="utf-8",
            )

            manifest = validate_source_package(package)

            self.assertEqual(len(manifest["files"]), EXPECTED_SOURCE_FILE_COUNT)

    def test_exact_inventory_rejects_bytecode_and_unmanifested_files(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            package = Path(temporary_directory)
            records = []
            for index in range(EXPECTED_SOURCE_FILE_COUNT):
                relative = f"src/module_{index:02}.py"
                content = f"value = {index}\n".encode()
                path = package / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
                records.append(
                    {
                        "path": relative,
                        "size_bytes": len(content),
                        "sha256": hashlib.sha256(content).hexdigest(),
                    }
                )
            (package / "source_manifest.json").write_text(
                json.dumps({"files": records}),
                encoding="utf-8",
            )
            bytecode = package / "src" / "__pycache__" / "module.pyc"
            bytecode.parent.mkdir()
            bytecode.write_bytes(b"generated")

            with self.assertRaisesRegex(ValueError, "inventory mismatch"):
                validate_source_package(package)

    def test_exact_inventory_rejects_manifest_hash_mismatch(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            package = Path(temporary_directory)
            records = []
            for index in range(EXPECTED_SOURCE_FILE_COUNT):
                relative = f"src/module_{index:02}.py"
                content = f"value = {index}\n".encode()
                path = package / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
                records.append(
                    {
                        "path": relative,
                        "size_bytes": len(content),
                        "sha256": hashlib.sha256(content).hexdigest(),
                    }
                )
            records[0]["sha256"] = "0" * 64
            (package / "source_manifest.json").write_text(
                json.dumps({"files": records}),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                validate_source_package(package)

    def test_refresh_prunes_bytecode_and_unmanifested_directories(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            project = root / "project"
            package = root / "package"
            records = []
            for index in range(EXPECTED_SOURCE_FILE_COUNT):
                relative = (
                    "configs/experiment.toml"
                    if index == 0
                    else f"src/module_{index:02}.py"
                )
                content = f"value = {index}\n".encode()
                path = package / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
                records.append(
                    {
                        "path": relative,
                        "size_bytes": len(content),
                        "sha256": hashlib.sha256(content).hexdigest(),
                    }
                )
            (package / "source_manifest.json").write_text(
                json.dumps({"git_commit": "test", "files": records}),
                encoding="utf-8",
            )
            bytecode_directory = package / "src" / "__pycache__"
            bytecode_directory.mkdir()
            (bytecode_directory / "module.pyc").write_bytes(b"generated")
            unexpected_directory = package / "unmanifested"
            unexpected_directory.mkdir()
            (unexpected_directory / "extra.pyo").write_bytes(b"generated")

            refresh_source_package(project, package)

            manifest = validate_source_package(package)
            self.assertEqual(len(manifest["files"]), EXPECTED_SOURCE_FILE_COUNT)
            self.assertEqual(
                {path.name for path in package.rglob("*") if path.is_file()},
                {record["path"].split("/")[-1] for record in records}
                | {"source_manifest.json"},
            )
            self.assertFalse(bytecode_directory.exists())
            self.assertFalse(unexpected_directory.exists())


if __name__ == "__main__":
    unittest.main()
