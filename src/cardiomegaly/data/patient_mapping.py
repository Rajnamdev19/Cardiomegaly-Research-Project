"""Conservative filename-based patient mapping and split-overlap analysis."""

from __future__ import annotations

import csv
import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from cardiomegaly.data.audit import ImageAuditRecord

_NIH_FILENAME = re.compile(r"^(?P<patient>\d{8})_(?P<image>\d{3})\.png$", re.I)
_FILENAME_HEADERS = ("image index", "image_index", "filename", "image filename")
_PATIENT_HEADERS = ("patient id", "patient_id")


@dataclass(frozen=True)
class NihImageMetadata:
    """Verified metadata row for one original NIH image filename."""

    original_nih_filename: str
    patient_id: str


@dataclass(frozen=True)
class PatientMetadata:
    """Loaded NIH metadata plus source provenance and conflicting rows."""

    metadata_path: str | None
    metadata_sha256: str | None
    records: dict[str, NihImageMetadata]
    conflicts: dict[str, tuple[str, ...]]
    metadata_rows: int
    invalid_metadata_rows: int

    @property
    def matched_metadata_rows(self) -> int:
        return len(self.records)


@dataclass(frozen=True)
class PatientMappingRecord:
    """A derivative image and its evidence-backed original/patient mapping."""

    image_id: str
    relative_path: str
    partition: str | None
    directory_label: str | None
    original_nih_filename: str | None
    patient_id: str | None
    mapping_method: str
    mapping_confidence: float | None
    mapping_status: str
    mapping_provenance: str | None


@dataclass(frozen=True)
class PatientOverlapResult:
    """Patient overlap counts and conservative verification state."""

    status: str
    image_count: int
    mapped_images: int
    unmapped_images: int
    mapped_training_images: int
    mapped_testing_images: int
    unmapped_training_images: int
    unmapped_testing_images: int
    unique_training_patients: int
    unique_testing_patients: int
    overlapping_patient_ids: tuple[str, ...]
    patient_level_generalization_verified: bool

    def to_dict(self) -> dict[str, object]:
        """Return JSON-compatible overlap results."""
        return {
            "patient_overlap_status": self.status,
            "image_count": self.image_count,
            "mapped_images": self.mapped_images,
            "unmapped_images": self.unmapped_images,
            "mapped_training_images": self.mapped_training_images,
            "mapped_testing_images": self.mapped_testing_images,
            "unmapped_training_images": self.unmapped_training_images,
            "unmapped_testing_images": self.unmapped_testing_images,
            "unique_training_patients": self.unique_training_patients,
            "unique_testing_patients": self.unique_testing_patients,
            "overlapping_patient_count": len(self.overlapping_patient_ids),
            "overlapping_patient_ids": list(self.overlapping_patient_ids),
            "patient_level_generalization_verified": (
                self.patient_level_generalization_verified
            ),
        }


def _basename(filename: str) -> str:
    return filename.strip().replace("\\", "/").rsplit("/", 1)[-1]


def normalize_nih_filename(filename: str) -> str | None:
    """Normalize a standard NIH filename; reject derivative numeric names."""
    candidate = _basename(filename)
    if not _NIH_FILENAME.fullmatch(candidate):
        return None
    return candidate.casefold()


def _normalized_header(header: str) -> str:
    return " ".join(header.strip().casefold().replace("_", " ").split())


def _find_column(
    fieldnames: Sequence[str] | None, choices: tuple[str, ...]
) -> str | None:
    if not fieldnames:
        return None
    normalized = {_normalized_header(name): name for name in fieldnames}
    for choice in choices:
        if choice in normalized:
            return normalized[choice]
    return None


def load_nih_metadata(metadata_path: Path | None) -> PatientMetadata:
    """Load exact NIH image filename/patient ID rows from a CSV file."""
    if metadata_path is None:
        return PatientMetadata(
            metadata_path=None,
            metadata_sha256=None,
            records={},
            conflicts={},
            metadata_rows=0,
            invalid_metadata_rows=0,
        )

    path = Path(metadata_path).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    records_by_filename: dict[str, set[str]] = {}
    display_names: dict[str, str] = {}
    invalid_rows = 0
    row_count = 0
    with path.open(encoding="utf-8-sig", newline="") as metadata_file:
        reader = csv.DictReader(metadata_file)
        filename_column = _find_column(reader.fieldnames, _FILENAME_HEADERS)
        patient_column = _find_column(reader.fieldnames, _PATIENT_HEADERS)
        if filename_column is None or patient_column is None:
            raise ValueError(
                "Metadata CSV must contain an image filename column and a patient "
                "ID column"
            )
        for row in reader:
            row_count += 1
            filename_value = (row.get(filename_column) or "").strip()
            patient_id = (row.get(patient_column) or "").strip()
            normalized = normalize_nih_filename(filename_value)
            if normalized is None or not patient_id:
                invalid_rows += 1
                continue
            display_names.setdefault(normalized, _basename(filename_value))
            records_by_filename.setdefault(normalized, set()).add(patient_id)

    conflicts = {
        filename: tuple(sorted(patient_ids))
        for filename, patient_ids in records_by_filename.items()
        if len(patient_ids) > 1
    }
    records = {
        filename: NihImageMetadata(
            original_nih_filename=display_names[filename],
            patient_id=next(iter(patient_ids)),
        )
        for filename, patient_ids in records_by_filename.items()
        if filename not in conflicts
    }
    return PatientMetadata(
        metadata_path=str(path),
        metadata_sha256=digest,
        records=records,
        conflicts=conflicts,
        metadata_rows=row_count,
        invalid_metadata_rows=invalid_rows,
    )


def merge_nih_metadata(sources: list[PatientMetadata]) -> PatientMetadata:
    """Combine metadata sources while retaining and surfacing conflicts."""
    available = [source for source in sources if source.metadata_path is not None]
    if not available:
        return load_nih_metadata(None)

    patient_ids_by_filename: dict[str, set[str]] = {}
    display_names: dict[str, str] = {}
    for source in available:
        for filename, record in source.records.items():
            patient_ids_by_filename.setdefault(filename, set()).add(record.patient_id)
            display_names.setdefault(filename, record.original_nih_filename)
        for filename, patient_ids in source.conflicts.items():
            patient_ids_by_filename.setdefault(filename, set()).update(patient_ids)
    conflicts = {
        filename: tuple(sorted(patient_ids))
        for filename, patient_ids in patient_ids_by_filename.items()
        if len(patient_ids) > 1
    }
    records = {
        filename: NihImageMetadata(display_names[filename], next(iter(patient_ids)))
        for filename, patient_ids in patient_ids_by_filename.items()
        if filename not in conflicts
    }
    provenance = ";".join(source.metadata_path or "" for source in available)
    source_hashes = ";".join(source.metadata_sha256 or "" for source in available)
    combined_hash = hashlib.sha256(source_hashes.encode("utf-8")).hexdigest()
    return PatientMetadata(
        metadata_path=provenance,
        metadata_sha256=combined_hash,
        records=records,
        conflicts=conflicts,
        metadata_rows=sum(source.metadata_rows for source in available),
        invalid_metadata_rows=sum(source.invalid_metadata_rows for source in available),
    )


def map_images_to_patients(
    images: list[ImageAuditRecord],
    metadata: PatientMetadata,
) -> list[PatientMappingRecord]:
    """Map only exact canonical NIH filenames; retain all unmatched images."""
    provenance = (
        f"exact original NIH filename match; metadata_sha256={metadata.metadata_sha256}"
        if metadata.metadata_path is not None
        else None
    )
    mappings: list[PatientMappingRecord] = []
    for image in images:
        basename = PurePosixPath(image.relative_path.replace("\\", "/")).name
        normalized = normalize_nih_filename(basename)
        metadata_record = metadata.records.get(normalized) if normalized else None
        is_conflict = normalized in metadata.conflicts if normalized else False
        mappings.append(
            PatientMappingRecord(
                image_id=PurePosixPath(image.relative_path.replace("\\", "/"))
                .with_suffix("")
                .as_posix(),
                relative_path=image.relative_path,
                partition=image.split,
                directory_label=image.class_directory,
                original_nih_filename=(
                    metadata_record.original_nih_filename if metadata_record else None
                ),
                patient_id=metadata_record.patient_id if metadata_record else None,
                mapping_method="EXACT_FILENAME" if metadata_record else "NONE",
                mapping_confidence=1.0 if metadata_record else None,
                mapping_status=(
                    "MAPPED"
                    if metadata_record
                    else "CONFLICT"
                    if is_conflict
                    else "UNMATCHED"
                ),
                mapping_provenance=provenance if metadata_record else None,
            )
        )
    return mappings


def analyze_patient_overlap(
    mappings: list[PatientMappingRecord],
) -> PatientOverlapResult:
    """Calculate train/test overlap and require complete identity coverage."""
    relevant = [record for record in mappings if record.partition in {"train", "test"}]
    training = [record for record in relevant if record.partition == "train"]
    testing = [record for record in relevant if record.partition == "test"]
    mapped_training = [record for record in training if record.patient_id is not None]
    mapped_testing = [record for record in testing if record.patient_id is not None]
    training_patients = {
        record.patient_id for record in mapped_training if record.patient_id is not None
    }
    testing_patients = {
        record.patient_id for record in mapped_testing if record.patient_id is not None
    }
    overlaps = tuple(sorted(training_patients & testing_patients))
    mapped_count = len(mapped_training) + len(mapped_testing)
    unmapped_count = len(training) + len(testing) - mapped_count
    complete = unmapped_count == 0 and bool(training) and bool(testing)
    if overlaps:
        status = "OVERLAP_DETECTED"
    elif complete:
        status = "VERIFIED_DISJOINT"
    else:
        status = "UNKNOWN"

    return PatientOverlapResult(
        status=status,
        image_count=len(relevant),
        mapped_images=mapped_count,
        unmapped_images=unmapped_count,
        mapped_training_images=len(mapped_training),
        mapped_testing_images=len(mapped_testing),
        unmapped_training_images=len(training) - len(mapped_training),
        unmapped_testing_images=len(testing) - len(mapped_testing),
        unique_training_patients=len(training_patients),
        unique_testing_patients=len(testing_patients),
        overlapping_patient_ids=overlaps,
        patient_level_generalization_verified=(
            status == "VERIFIED_DISJOINT" and complete
        ),
    )
