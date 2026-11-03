"""Run an immutable, local audit of the dataset tree."""

from __future__ import annotations

import argparse
import csv
import json
import tomllib
from dataclasses import asdict, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cardiomegaly.data.audit import DatasetAuditResult, audit_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "experiment.toml"


def _load_data_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("rb") as config_file:
        config = tomllib.load(config_file)
    return config["data"]


def _write_artifacts(result: DatasetAuditResult, output_directory: Path) -> None:
    output_directory.mkdir(parents=True, exist_ok=False)
    report_path = output_directory / "audit_report.json"
    manifest_path = output_directory / "image_manifest.csv"

    with report_path.open("x", encoding="utf-8", newline="\n") as report_file:
        json.dump(result.to_dict(), report_file, indent=2, allow_nan=False)
        report_file.write("\n")

    fieldnames = (
        [field.name for field in fields(result.images[0])] if result.images else []
    )
    with manifest_path.open("x", encoding="utf-8", newline="") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(asdict(image) for image in result.images)


def _has_blocking_findings(summary: dict[str, Any]) -> bool:
    return any(
        (
            summary["corrupt_images"],
            summary["unsupported_images"],
            summary["unsupported_image_format_files"],
            summary["wrong_dimensions"],
            summary["symlinks_not_followed"],
            summary["byte_duplicate_groups"],
            summary["pixel_duplicate_groups"],
            summary["image_count_matches_protocol"] is False,
            summary["partition_counts_match_protocol"] is False,
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        help="Dataset directory (default: data.root from the experiment config)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"Experiment TOML configuration (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="New output directory; by default a timestamped directory under results/",
    )
    args = parser.parse_args(argv)

    data_config = _load_data_config(args.config)
    dataset_root = args.dataset_root
    if dataset_root is None:
        dataset_root = (args.config.resolve().parent / data_config["root"]).resolve()

    output_directory = args.output_dir
    if output_directory is None:
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        output_directory = PROJECT_ROOT / "results" / "data_audit" / run_id

    image_size = tuple(data_config["image_size"])
    result = audit_dataset(
        dataset_root=dataset_root,
        expected_size=image_size,
        expected_image_count=data_config["expected_image_count"],
        expected_partition_counts=data_config["expected_partition_counts"],
    )
    _write_artifacts(result, output_directory)
    print(json.dumps(result.summary, indent=2, allow_nan=False))
    print(f"Report: {output_directory / 'audit_report.json'}")
    print(f"Manifest: {output_directory / 'image_manifest.csv'}")
    return 1 if _has_blocking_findings(result.summary) else 0


if __name__ == "__main__":
    raise SystemExit(main())
