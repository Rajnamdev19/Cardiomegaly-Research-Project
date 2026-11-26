"""Reproducible image-level and patient-grouped split construction."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass

from cardiomegaly.data.patient_mapping import PatientMappingRecord


@dataclass(frozen=True)
class SplitManifestRecord:
    """Final partition assignment with source and mapping provenance."""

    image_id: str
    relative_path: str
    directory_label: str | None
    patient_id: str | None
    original_nih_filename: str | None
    original_partition: str | None
    final_partition: str
    split_unit: str
    mapping_status: str
    mapping_method: str
    mapping_confidence: float | None
    mapping_provenance: str | None
    random_seed: int


def _validate_unique_paths(records: list[PatientMappingRecord]) -> None:
    paths = [record.relative_path for record in records]
    if len(paths) != len(set(paths)):
        raise ValueError("duplicate relative path in split input")


def _manifest_record(
    record: PatientMappingRecord,
    final_partition: str,
    split_unit: str,
    seed: int,
) -> SplitManifestRecord:
    return SplitManifestRecord(
        image_id=record.image_id,
        relative_path=record.relative_path,
        directory_label=record.directory_label,
        patient_id=record.patient_id,
        original_nih_filename=record.original_nih_filename,
        original_partition=record.partition,
        final_partition=final_partition,
        split_unit=split_unit,
        mapping_status=record.mapping_status,
        mapping_method=record.mapping_method,
        mapping_confidence=record.mapping_confidence,
        mapping_provenance=record.mapping_provenance,
        random_seed=seed,
    )


def create_image_level_split(
    records: list[PatientMappingRecord],
    seed: int,
    validation_fraction: float = 0.1,
) -> list[SplitManifestRecord]:
    """Stratify train images by their literal directory label; preserve test."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    _validate_unique_paths(records)
    training = [record for record in records if record.partition == "train"]
    if not training:
        raise ValueError("image-level split requires supplied training images")

    rng = random.Random(seed)
    validation_paths: set[str] = set()
    stratified: dict[str, list[PatientMappingRecord]] = defaultdict(list)
    for record in training:
        stratified[record.directory_label or ""].append(record)
    for label in sorted(stratified):
        group = sorted(stratified[label], key=lambda record: record.relative_path)
        if len(group) < 2:
            raise ValueError(
                f"cannot create stratified validation data for label {label!r}"
            )
        rng.shuffle(group)
        validation_count = max(1, round(len(group) * validation_fraction))
        validation_count = min(validation_count, len(group) - 1)
        validation_paths.update(
            record.relative_path for record in group[:validation_count]
        )

    results: list[SplitManifestRecord] = []
    for record in records:
        if record.partition == "train":
            final_partition = (
                "validation" if record.relative_path in validation_paths else "train"
            )
        elif record.partition == "test":
            final_partition = "test"
        else:
            raise ValueError(
                "image-level split accepts only supplied train/test records"
            )
        results.append(_manifest_record(record, final_partition, "IMAGE", seed))
    return sorted(results, key=lambda row: row.relative_path)


def create_patient_level_split(
    records: list[PatientMappingRecord],
    seed: int,
    fractions: dict[str, float],
) -> list[SplitManifestRecord]:
    """Assign whole patient groups to partitions using seeded class balancing."""
    if len(fractions) < 2 or any(value <= 0 for value in fractions.values()):
        raise ValueError("patient split requires at least two positive fractions")
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError("patient split fractions must sum to 1")
    _validate_unique_paths(records)
    if not records:
        raise ValueError("patient-level split requires images")
    missing_ids = [record.relative_path for record in records if not record.patient_id]
    if missing_ids:
        raise ValueError(
            "patient-level split requires a verified patient ID for every image"
        )

    patient_groups: dict[str, list[PatientMappingRecord]] = defaultdict(list)
    for record in records:
        patient_groups[record.patient_id or ""].append(record)
    if len(patient_groups) < len(fractions):
        raise ValueError("there must be at least one unique patient per partition")

    labels = sorted({record.directory_label or "" for record in records})
    totals = Counter(record.directory_label or "" for record in records)
    targets = {
        partition: {label: totals[label] * fraction for label in labels}
        for partition, fraction in fractions.items()
    }
    assigned: dict[str, Counter[str]] = {
        partition: Counter() for partition in fractions
    }
    assignments: dict[str, str] = {}
    rng = random.Random(seed)
    tie_breakers = {patient_id: rng.random() for patient_id in patient_groups}
    ordered_patients = sorted(
        patient_groups,
        key=lambda patient_id: (
            -len(patient_groups[patient_id]),
            -max(
                Counter(
                    record.directory_label or ""
                    for record in patient_groups[patient_id]
                ).values()
            ),
            tie_breakers[patient_id],
            patient_id,
        ),
    )
    partition_tie_breakers = list(fractions)
    rng.shuffle(partition_tie_breakers)

    for patient_id in ordered_patients:
        patient_counts = Counter(
            record.directory_label or "" for record in patient_groups[patient_id]
        )

        def objective(
            partition: str, patient_counts: Counter[str] = patient_counts
        ) -> float:
            score = 0.0
            for candidate, _fraction in fractions.items():
                for label in labels:
                    after = assigned[candidate][label]
                    if candidate == partition:
                        after += patient_counts[label]
                    target = targets[candidate][label]
                    score += ((after - target) / max(target, 1.0)) ** 2
            return score

        chosen_partition = min(
            partition_tie_breakers,
            key=lambda partition: (
                objective(partition),
                partition_tie_breakers.index(partition),
            ),
        )
        assignments[patient_id] = chosen_partition
        assigned[chosen_partition].update(patient_counts)

    results = [
        _manifest_record(
            record,
            assignments[record.patient_id or ""],
            "PATIENT",
            seed,
        )
        for record in records
    ]
    return sorted(results, key=lambda row: row.relative_path)


def create_research_split(
    records: list[PatientMappingRecord],
    seed: int,
    patient_overlap_status: str,
) -> tuple[list[SplitManifestRecord], str]:
    """Select the protocol split path without overstating partial mapping."""
    if patient_overlap_status == "VERIFIED_DISJOINT":
        training = [record for record in records if record.partition == "train"]
        testing = [record for record in records if record.partition == "test"]
        development = create_patient_level_split(
            training,
            seed=seed,
            fractions={"train": 0.9, "validation": 0.1},
        )
        held_out = [
            _manifest_record(record, "test", "PATIENT", seed) for record in testing
        ]
        return (
            sorted(development + held_out, key=lambda row: row.relative_path),
            "PRESERVE_TEST_PATIENT_LEVEL_VALIDATION",
        )

    if patient_overlap_status == "OVERLAP_DETECTED" and all(
        record.patient_id is not None
        for record in records
        if record.partition in {"train", "test"}
    ):
        return (
            create_patient_level_split(
                records,
                seed=seed,
                fractions={"train": 0.72, "validation": 0.08, "test": 0.20},
            ),
            "RECONSTRUCT_PATIENT_DISJOINT_72_8_20",
        )

    return (
        create_image_level_split(records, seed=seed, validation_fraction=0.1),
        "PRESERVE_TEST_IMAGE_LEVEL_VALIDATION",
    )


def split_manifest_rows(
    records: list[SplitManifestRecord],
    random_seed: int,
) -> list[dict[str, str | int | float | None]]:
    """Serialize split assignments in the requested stable column order."""
    return [
        {
            "image_id": record.image_id,
            "relative_path": record.relative_path,
            "directory_label": record.directory_label,
            "patient_id": record.patient_id,
            "original_nih_filename": record.original_nih_filename,
            "original_partition": record.original_partition,
            "final_partition": record.final_partition,
            "split_unit": record.split_unit,
            "mapping_status": record.mapping_status,
            "mapping_method": record.mapping_method,
            "mapping_confidence": record.mapping_confidence,
            "mapping_provenance": record.mapping_provenance,
            "random_seed": random_seed,
        }
        for record in sorted(records, key=lambda row: row.relative_path)
    ]


def validate_split_manifest(
    source_records: list[PatientMappingRecord],
    split_records: list[SplitManifestRecord],
) -> None:
    """Raise when a manifest omits, duplicates, relabels, or leaks a source image."""
    _validate_unique_paths(source_records)
    split_paths = [record.relative_path for record in split_records]
    if len(split_paths) != len(set(split_paths)):
        raise ValueError("split manifest contains duplicate relative paths")
    source_by_path = {record.relative_path: record for record in source_records}
    split_by_path = {record.relative_path: record for record in split_records}
    if source_by_path.keys() != split_by_path.keys():
        missing = sorted(source_by_path.keys() - split_by_path.keys())
        extra = sorted(split_by_path.keys() - source_by_path.keys())
        raise ValueError(
            f"split manifest does not cover source images exactly; missing={missing}, "
            f"extra={extra}"
        )
    for path, source in source_by_path.items():
        split = split_by_path[path]
        if (
            split.directory_label != source.directory_label
            or split.patient_id != source.patient_id
            or split.original_nih_filename != source.original_nih_filename
            or split.original_partition != source.partition
            or split.mapping_status != source.mapping_status
            or split.mapping_method != source.mapping_method
            or split.mapping_confidence != source.mapping_confidence
            or split.mapping_provenance != source.mapping_provenance
        ):
            raise ValueError(f"split manifest altered source metadata for {path}")
        if split.final_partition not in {"train", "validation", "test"}:
            raise ValueError(f"invalid final partition for {path}")

    patient_partitions: dict[str, set[str]] = defaultdict(set)
    patient_rows = [
        record for record in split_records if record.split_unit == "PATIENT"
    ]
    if patient_rows and len(patient_rows) == len(split_records):
        for record in patient_rows:
            if record.patient_id is None:
                raise ValueError("patient-level manifest contains an unmapped image")
            patient_partitions[record.patient_id].add(record.final_partition)
        if any(len(partitions) > 1 for partitions in patient_partitions.values()):
            raise ValueError(
                "patient-level manifest splits a patient across partitions"
            )

    if split_records and all(record.split_unit == "IMAGE" for record in split_records):
        for source in source_records:
            if (
                source.partition == "test"
                and split_by_path[source.relative_path].final_partition != "test"
            ):
                raise ValueError(
                    "image-level split changed the supplied test partition"
                )
