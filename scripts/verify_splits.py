"""Verify patient mapping evidence and write immutable split artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import tarfile
import tomllib
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cardiomegaly.data.audit import ImageAuditRecord
from cardiomegaly.data.patient_mapping import (
    PatientMetadata,
    analyze_patient_overlap,
    load_nih_metadata,
    map_images_to_patients,
    merge_nih_metadata,
)
from cardiomegaly.data.splitting import (
    SplitManifestRecord,
    create_research_split,
    split_manifest_rows,
    validate_split_manifest,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "experiment.toml"
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifests" / "split_manifest.csv"
REPORT_JSON_PATH = PROJECT_ROOT / "results" / "reports" / "split_integrity_report.json"
REPORT_MARKDOWN_PATH = (
    PROJECT_ROOT / "results" / "reports" / "split_integrity_report.md"
)
_KNOWN_METADATA_NAMES = {
    "data_entry_2017.csv",
    "data_entry_2017_v2020.csv",
    "bbox_list_2017.csv",
    "train_val_list.txt",
    "test_list.txt",
}
_ARCHIVE_SUFFIXES = {".zip", ".7z", ".tar", ".gz", ".tgz"}
_SKIP_DIRECTORY_NAMES = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "results",
}


def _relative_path(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def _review_image_manifest(path: Path) -> dict[str, Any]:
    """Record whether the existing audit manifest contains identity candidates."""
    if not path.is_file():
        return {
            "path": str(path.resolve()),
            "found": False,
            "row_count": 0,
            "identity_candidate_value_counts": {},
        }

    with path.open(encoding="utf-8-sig", newline="") as manifest_file:
        reader = csv.DictReader(manifest_file)
        candidate_columns = (
            "patient_id_candidate",
            "image_index_candidate",
        )
        value_counts = {
            column: 0
            for column in candidate_columns
            if column in (reader.fieldnames or [])
        }
        row_count = 0
        for row in reader:
            row_count += 1
            for column in value_counts:
                if (row.get(column) or "").strip():
                    value_counts[column] += 1

    return {
        "path": str(path.resolve()),
        "found": True,
        "row_count": row_count,
        "identity_candidate_value_counts": value_counts,
    }


def _search_local_metadata() -> dict[str, Any]:
    """Inventory candidate metadata and archive members without extraction."""
    candidate_files: list[Path] = []
    for current_root, directory_names, file_names in os.walk(
        PROJECT_ROOT, followlinks=False
    ):
        directory_names[:] = sorted(
            name for name in directory_names if name not in _SKIP_DIRECTORY_NAMES
        )
        current = Path(current_root)
        for filename in file_names:
            path = current / filename
            lower_name = filename.casefold()
            suffix = path.suffix.casefold()
            is_readme = lower_name.startswith("readme") and suffix in {".md", ".txt"}
            if (
                lower_name in _KNOWN_METADATA_NAMES
                or suffix in {".csv", ".json", ".txt"}
                or suffix in _ARCHIVE_SUFFIXES
                or is_readme
            ):
                candidate_files.append(path)

    candidate_files.sort(key=lambda path: _relative_path(path).casefold())
    csv_paths = [path for path in candidate_files if path.suffix.casefold() == ".csv"]
    json_paths = [path for path in candidate_files if path.suffix.casefold() == ".json"]
    text_paths = [
        path
        for path in candidate_files
        if path.suffix.casefold() == ".txt"
        or (
            path.name.casefold().startswith("readme")
            and path.suffix.casefold() == ".md"
        )
    ]
    archive_paths = [
        path for path in candidate_files if path.suffix.casefold() in _ARCHIVE_SUFFIXES
    ]

    archive_inventory: list[dict[str, Any]] = []
    for archive_path in archive_paths:
        members: list[str] = []
        inspection_status = "listed"
        if archive_path.suffix.casefold() == ".zip":
            with zipfile.ZipFile(archive_path) as archive:
                members = sorted(archive.namelist())
        elif tarfile.is_tarfile(archive_path):
            with tarfile.open(archive_path) as archive:
                members = sorted(member.name for member in archive.getmembers())
        else:
            inspection_status = "archive format not inspectable by standard library"
        archive_inventory.append(
            {
                "path": _relative_path(archive_path),
                "inspection_status": inspection_status,
                "members": members,
            }
        )

    json_review: list[dict[str, Any]] = []
    mapping_terms = re.compile(
        r"patient[\s_-]*id|image[\s_-]*(?:index|filename)|original[\s_-]*filename",
        re.IGNORECASE,
    )
    for json_path in json_paths:
        text = json_path.read_text(encoding="utf-8")
        json_review.append(
            {
                "path": _relative_path(json_path),
                "mapping_field_signal": bool(mapping_terms.search(text)),
            }
        )

    readme_paths = [
        path
        for path in candidate_files
        if path.name.casefold().startswith("readme")
        and path.suffix.casefold() in {".md", ".txt"}
    ]
    return {
        "workspace_root": str(PROJECT_ROOT),
        "candidate_csv_files": [_relative_path(path) for path in csv_paths],
        "candidate_json_files": json_review,
        "text_and_readme_files": [_relative_path(path) for path in text_paths],
        "readme_files": [_relative_path(path) for path in readme_paths],
        "archive_inventory": archive_inventory,
        "known_nih_metadata_files_found": [
            _relative_path(path)
            for path in candidate_files
            if path.name.casefold() in _KNOWN_METADATA_NAMES
        ],
    }


def _load_metadata(
    search: dict[str, Any],
    explicit_paths: list[Path] | None,
) -> tuple[PatientMetadata, list[dict[str, str]]]:
    paths = explicit_paths or [
        PROJECT_ROOT / candidate for candidate in search["candidate_csv_files"]
    ]
    sources: list[PatientMetadata] = []
    reviews: list[dict[str, str]] = []
    for path in paths:
        try:
            source = load_nih_metadata(path)
        except (OSError, UnicodeError, csv.Error, ValueError) as error:
            reviews.append(
                {
                    "path": str(path),
                    "status": "NOT_USABLE_AS_NIH_FILENAME_MAPPING",
                    "reason": str(error),
                }
            )
            continue
        sources.append(source)
        reviews.append(
            {
                "path": source.metadata_path or str(path),
                "status": "LOADED",
                "reason": (
                    f"{source.matched_metadata_rows} unique filenames; "
                    f"{source.invalid_metadata_rows} invalid rows"
                ),
            }
        )
    return merge_nih_metadata(sources), reviews


def _partition_counts(
    records: list[SplitManifestRecord],
) -> dict[str, Any]:
    partition_counts = Counter(record.final_partition for record in records)
    class_counts = Counter(
        (record.final_partition, record.directory_label or "UNSPECIFIED")
        for record in records
    )
    return {
        "images_by_final_partition": dict(sorted(partition_counts.items())),
        "images_by_final_partition_and_directory_label": {
            f"{partition}/{label}": count
            for (partition, label), count in sorted(class_counts.items())
        },
    }


def _render_markdown(report: dict[str, Any]) -> str:
    overlap = report["patient_overlap"]
    mapping = report["mapping"]
    split = report["split_decision"]
    lines = [
        "# Split integrity report",
        "",
        f"- Generated (UTC): {report['generated_at_utc']}",
        f"- Dataset root: `{report['dataset_root']}`",
        f"- Patient overlap status: **{overlap['patient_overlap_status']}**",
        f"- Split unit: **{split['split_unit']}**",
        f"- Strategy: `{split['strategy']}`",
        f"- Seed: {split['random_seed']}",
        "",
        "## Metadata and filename mapping",
        "",
        f"- Total images: {mapping['total_images']}",
        f"- Mapped images: {mapping['mapped_images']}",
        f"- Unmatched images: {mapping['unmatched_images']}",
        f"- Conflicting images: {mapping['conflicting_images']}",
        f"- Exact NIH filename matches: {mapping['exact_filename_matches']}",
        f"- Mapping coverage: {mapping['coverage_fraction']:.6f}",
        f"- Metadata rows read: {mapping['metadata_rows']}",
        f"- Invalid metadata rows: {mapping['invalid_metadata_rows']}",
        "",
        "## Patient overlap",
        "",
        f"- Mapped training images: {overlap['mapped_training_images']}",
        f"- Mapped testing images: {overlap['mapped_testing_images']}",
        f"- Unmapped images: {overlap['unmapped_images']}",
        f"- Unique mapped training patients: {overlap['unique_training_patients']}",
        f"- Unique mapped testing patients: {overlap['unique_testing_patients']}",
        f"- Overlapping patients: {overlap['overlapping_patient_count']}",
        "- Patient-level generalization verified: "
        f"`{overlap['patient_level_generalization_verified']}`",
        "",
        "## Final split",
        "",
        "| Partition | Images |",
        "|---|---:|",
    ]
    for partition, count in sorted(
        report["split_counts"]["images_by_final_partition"].items()
    ):
        lines.append(f"| {partition} | {count} |")
    lines.extend(["", "## Metadata search and limitations", ""])
    audit_manifest = report["metadata_search"]["generated_audit_image_manifest"]
    if audit_manifest["found"]:
        identity_counts = audit_manifest["identity_candidate_value_counts"]
        lines.append(
            "- Existing generated audit image manifest inspected: "
            f"{audit_manifest['row_count']} rows; non-empty identity candidate "
            f"values: {identity_counts}."
        )
    else:
        lines.append("- Existing generated audit image manifest: not found.")
    lines.append(
        f"- NIH metadata filenames found: "
        f"{report['metadata_search']['known_nih_metadata_files_found']}"
    )
    lines.append(
        f"- Archive files found: {len(report['metadata_search']['archive_inventory'])}"
    )
    lines.append(
        "- Image-based matching performed: "
        f"`{report['image_matching']['performed']}` "
        f"({report['image_matching']['reason']})."
    )
    lines.append("")
    lines.extend(f"- {limitation}" for limitation in report["limitations"])
    return "\n".join(lines) + "\n"


def _write_outputs(
    records: list[SplitManifestRecord],
    report: dict[str, Any],
    manifest_path: Path,
    json_path: Path,
    markdown_path: Path,
) -> None:
    outputs = [manifest_path, json_path, markdown_path]
    existing = [str(path) for path in outputs if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite immutable split artifacts: " + ", ".join(existing)
        )
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)

    rows = split_manifest_rows(records, report["split_decision"]["random_seed"])
    fieldnames = [
        "image_id",
        "relative_path",
        "directory_label",
        "patient_id",
        "original_nih_filename",
        "original_partition",
        "final_partition",
        "split_unit",
        "mapping_status",
        "mapping_method",
        "mapping_confidence",
        "mapping_provenance",
        "random_seed",
    ]
    with manifest_path.open("x", encoding="utf-8", newline="") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("x", encoding="utf-8", newline="\n") as report_file:
        json.dump(report, report_file, indent=2, allow_nan=False)
        report_file.write("\n")
    with markdown_path.open("x", encoding="utf-8", newline="\n") as report_file:
        report_file.write(_render_markdown(report))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--audit-report", type=Path)
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        action="append",
        help="Verified CSV metadata source; may be supplied more than once",
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--report-json", type=Path, default=REPORT_JSON_PATH)
    parser.add_argument("--report-markdown", type=Path, default=REPORT_MARKDOWN_PATH)
    args = parser.parse_args(argv)

    config_path = args.config.resolve()
    with config_path.open("rb") as config_file:
        config = tomllib.load(config_file)
    data_config = config["data"]
    seed = int(config["experiment"]["seed"])
    dataset_root = (config_path.parent / data_config["root"]).resolve()
    audit_path = args.audit_report or (
        PROJECT_ROOT
        / "results"
        / "data_audit"
        / "milestone2-final"
        / "audit_report.json"
    )
    with audit_path.open(encoding="utf-8") as audit_file:
        audit = json.load(audit_file)
    if audit["summary"]["dataset_root"] != str(dataset_root):
        raise ValueError(
            "Audit report dataset root does not match configured dataset root"
        )
    images = [ImageAuditRecord(**row) for row in audit["images"]]

    metadata_search = _search_local_metadata()
    metadata_search["generated_audit_image_manifest"] = _review_image_manifest(
        audit_path.with_name("image_manifest.csv")
    )
    metadata, metadata_reviews = _load_metadata(metadata_search, args.metadata_csv)
    mappings = map_images_to_patients(images, metadata)
    overlap = analyze_patient_overlap(mappings)
    split_records, strategy = create_research_split(
        mappings,
        seed=seed,
        patient_overlap_status=overlap.status,
    )
    validate_split_manifest(mappings, split_records)

    image_count = len(mappings)
    mapped_count = sum(record.patient_id is not None for record in mappings)
    conflict_count = sum(record.mapping_status == "CONFLICT" for record in mappings)
    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dataset_root": str(dataset_root),
        "source_audit_report": str(audit_path.resolve()),
        "metadata_search": metadata_search,
        "metadata_reviews": metadata_reviews,
        "metadata_provenance": {
            "source_paths": metadata.metadata_path,
            "combined_sha256": metadata.metadata_sha256,
            "source_row_count": metadata.metadata_rows,
            "invalid_rows": metadata.invalid_metadata_rows,
            "conflicting_filenames": {
                filename: list(patient_ids)
                for filename, patient_ids in sorted(metadata.conflicts.items())
            },
        },
        "filename_mapping_investigation": {
            "expected_nih_pattern": "########_###.png",
            "matching_policy": "exact normalized basename only",
            "numeric_derivative_filename_stems": sum(
                Path(image.relative_path).stem.isdecimal() for image in images
            ),
            "nih_style_derivative_filename_stems": sum(
                re.fullmatch(r"\d{8}_\d{3}\.png", Path(image.relative_path).name, re.I)
                is not None
                for image in images
            ),
            "directory_order_or_numeric_position_used": False,
        },
        "mapping": {
            "total_images": image_count,
            "mapped_images": mapped_count,
            "unmatched_images": image_count - mapped_count - conflict_count,
            "conflicting_images": conflict_count,
            "exact_filename_matches": mapped_count,
            "coverage_fraction": mapped_count / image_count if image_count else 0.0,
            "metadata_rows": metadata.metadata_rows,
            "invalid_metadata_rows": metadata.invalid_metadata_rows,
        },
        "patient_overlap": overlap.to_dict(),
        "split_decision": {
            "strategy": strategy,
            "split_unit": split_records[0].split_unit if split_records else "IMAGE",
            "random_seed": seed,
            "random_seed_status": (
                "configured; provisional until research seed is approved"
            ),
            "validation_fraction_of_supplied_training": (
                sum(
                    row.final_partition == "validation"
                    and row.original_partition == "train"
                    for row in split_records
                )
                / max(
                    1,
                    sum(row.original_partition == "train" for row in split_records),
                )
            ),
            "patient_overlap_status": overlap.status,
            "patient_level_generalization_verified": (
                overlap.patient_level_generalization_verified
            ),
            "original_test_images_preserved": all(
                row.final_partition == "test"
                for row in split_records
                if row.original_partition == "test"
            ),
        },
        "split_counts": _partition_counts(split_records),
        "artifacts": {
            "split_manifest_csv": str(args.manifest.resolve()),
            "split_integrity_report_json": str(args.report_json.resolve()),
            "split_integrity_report_markdown": str(args.report_markdown.resolve()),
        },
        "image_matching": {
            "performed": False,
            "reason": (
                "No original NIH images or suitable local image index were found; "
                "no full NIH download was attempted."
            ),
            "visual_similarity_used_as_identity_evidence": False,
        },
        "limitations": [
            (
                "Patient IDs were not assigned from numeric filename order or "
                "directory order."
            ),
            (
                "Directory labels are preserved literally; clinical class "
                "semantics are unverified."
            ),
            (
                "No patient-level independence claim is supported when mapping "
                "coverage is incomplete."
            ),
            (
                "Near-duplicate image content and patient identity were not "
                "inferred visually."
            ),
        ],
    }
    _write_outputs(
        split_records,
        report,
        args.manifest.resolve(),
        args.report_json.resolve(),
        args.report_markdown.resolve(),
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"Manifest: {args.manifest.resolve()}")
    print(f"JSON report: {args.report_json.resolve()}")
    print(f"Markdown report: {args.report_markdown.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
