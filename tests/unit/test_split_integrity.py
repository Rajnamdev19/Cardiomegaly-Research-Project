"""Tests for deterministic stratified and patient-grouped split generation."""

import unittest
from collections import Counter

from cardiomegaly.data.patient_mapping import (
    PatientMappingRecord,
    analyze_patient_overlap,
)
from cardiomegaly.data.splitting import (
    create_image_level_split,
    create_patient_level_split,
    create_research_split,
    split_manifest_rows,
    validate_split_manifest,
)


class SplitIntegrityTests(unittest.TestCase):
    def test_image_level_split_is_reproducible_stratified_and_preserves_test(
        self,
    ) -> None:
        records = [
            _record(f"train/{label}/{label}-{index}.png", "train", label)
            for label in ("false", "true")
            for index in range(20)
        ] + [
            _record(f"test/{label}/test-{index}.png", "test", label)
            for label in ("false", "true")
            for index in range(5)
        ]

        first = create_image_level_split(records, seed=42, validation_fraction=0.1)
        second = create_image_level_split(records, seed=42, validation_fraction=0.1)

        self.assertEqual(first, second)
        final_counts = Counter(row.final_partition for row in first)
        self.assertEqual(final_counts, {"train": 36, "validation": 4, "test": 10})
        self.assertEqual(
            Counter(
                row.directory_label
                for row in first
                if row.final_partition == "validation"
            ),
            {"false": 2, "true": 2},
        )
        self.assertEqual(
            {row.relative_path for row in first if row.original_partition == "test"},
            {row.relative_path for row in records if row.partition == "test"},
        )
        self.assertTrue(all(row.split_unit == "IMAGE" for row in first))

    def test_patient_level_split_never_separates_a_patient(self) -> None:
        records = [
            _record(
                f"source/{patient_id}/{label}-{index}.png",
                "source",
                label,
                patient_id=str(patient_id),
            )
            for patient_id in range(30)
            for label, index in (("false", 0), ("true", 1))
        ]

        first = create_patient_level_split(
            records,
            seed=42,
            fractions={"train": 0.7, "validation": 0.1, "test": 0.2},
        )
        second = create_patient_level_split(
            records,
            seed=42,
            fractions={"train": 0.7, "validation": 0.1, "test": 0.2},
        )

        self.assertEqual(first, second)
        patient_partitions: dict[str, set[str]] = {}
        for row in first:
            patient_partitions.setdefault(row.patient_id or "", set()).add(
                row.final_partition
            )
        self.assertTrue(
            all(len(partitions) == 1 for partitions in patient_partitions.values())
        )
        self.assertTrue(all(row.split_unit == "PATIENT" for row in first))
        self.assertEqual(
            {row.final_partition for row in first},
            {"train", "validation", "test"},
        )

    def test_patient_level_split_rejects_missing_or_duplicate_patients(self) -> None:
        with self.assertRaisesRegex(ValueError, "patient ID"):
            create_patient_level_split(
                [_record("a.png", "train", "false")],
                seed=1,
                fractions={"train": 0.9, "validation": 0.1},
            )

        duplicate_path = _record("a.png", "train", "false", patient_id="p1")
        with self.assertRaisesRegex(ValueError, "duplicate relative path"):
            create_patient_level_split(
                [duplicate_path, duplicate_path],
                seed=1,
                fractions={"train": 0.9, "validation": 0.1},
            )

    def test_manifest_rows_preserve_mapping_and_seed_provenance(self) -> None:
        records = [
            _record("train/false/1.png", "train", "false"),
            _record("train/false/3.png", "train", "false"),
            _record("test/true/2.png", "test", "true"),
        ]

        split_records = create_image_level_split(
            records, seed=17, validation_fraction=0.5
        )
        manifest = split_manifest_rows(split_records, random_seed=17)

        self.assertEqual(len(manifest), 3)
        self.assertTrue(all(row["random_seed"] == 17 for row in manifest))
        self.assertEqual(
            {row["mapping_status"] for row in manifest},
            {"UNMATCHED"},
        )
        validate_split_manifest(records, split_records)

    def test_manifest_validation_rejects_missing_images_and_changed_test_partition(
        self,
    ) -> None:
        records = [
            _record("train/false/1.png", "train", "false"),
            _record("train/false/3.png", "train", "false"),
            _record("test/true/2.png", "test", "true"),
        ]
        split_records = create_image_level_split(
            records, seed=3, validation_fraction=0.5
        )

        with self.assertRaisesRegex(ValueError, "cover source images exactly"):
            validate_split_manifest(records, split_records[:-1])

        changed_test = [
            row.__class__(
                **{
                    **row.__dict__,
                    "final_partition": "train",
                }
            )
            if row.original_partition == "test"
            else row
            for row in split_records
        ]
        with self.assertRaisesRegex(ValueError, "changed the supplied test"):
            validate_split_manifest(records, changed_test)

    def test_unknown_mapping_uses_image_level_fallback(self) -> None:
        records = [
            _record(f"train/{label}/{index}.png", "train", label)
            for label in ("false", "true")
            for index in range(10)
        ] + [
            _record(f"test/{label}/{index}.png", "test", label)
            for label in ("false", "true")
            for index in range(2)
        ]

        overlap = analyze_patient_overlap(records)
        split_records, strategy = create_research_split(
            records, seed=42, patient_overlap_status=overlap.status
        )

        self.assertEqual(overlap.status, "UNKNOWN")
        self.assertEqual(strategy, "PRESERVE_TEST_IMAGE_LEVEL_VALIDATION")
        self.assertTrue(all(row.split_unit == "IMAGE" for row in split_records))
        validate_split_manifest(records, split_records)

    def test_verified_disjoint_preserves_test_and_splits_train_by_patient(self) -> None:
        records = [
            _record(
                f"train/{label}/{index}.png",
                "train",
                label,
                patient_id=f"train-{index}",
            )
            for label in ("false", "true")
            for index in range(20)
        ] + [
            _record(
                f"test/{label}/{index}.png",
                "test",
                label,
                patient_id=f"test-{index}",
            )
            for label in ("false", "true")
            for index in range(5)
        ]

        overlap = analyze_patient_overlap(records)
        split_records, strategy = create_research_split(
            records, seed=42, patient_overlap_status=overlap.status
        )

        self.assertEqual(overlap.status, "VERIFIED_DISJOINT")
        self.assertEqual(strategy, "PRESERVE_TEST_PATIENT_LEVEL_VALIDATION")
        self.assertEqual(
            sum(row.final_partition == "test" for row in split_records),
            10,
        )
        self.assertTrue(all(row.split_unit == "PATIENT" for row in split_records))
        validate_split_manifest(records, split_records)

    def test_complete_mapping_with_overlap_rebuilds_patient_level_splits(self) -> None:
        records = [
            _record(
                f"source/{patient_id}/{label}.png",
                "train",
                label,
                patient_id=f"patient-{patient_id}",
            )
            for patient_id in range(30)
            for label in ("false", "true")
        ]
        records[0] = _record(
            "source/0/false-train.png",
            "train",
            "false",
            patient_id="patient-0",
        )
        records.append(
            _record(
                "source/0/false-test.png",
                "test",
                "false",
                patient_id="patient-0",
            )
        )

        overlap = analyze_patient_overlap(records)
        split_records, strategy = create_research_split(
            records, seed=42, patient_overlap_status=overlap.status
        )
        patient_partitions: dict[str, set[str]] = {}
        for row in split_records:
            patient_partitions.setdefault(row.patient_id or "", set()).add(
                row.final_partition
            )

        self.assertEqual(overlap.status, "OVERLAP_DETECTED")
        self.assertEqual(strategy, "RECONSTRUCT_PATIENT_DISJOINT_72_8_20")
        self.assertTrue(
            all(len(partitions) == 1 for partitions in patient_partitions.values())
        )
        validate_split_manifest(records, split_records)


def _record(
    relative_path: str,
    partition: str,
    label: str,
    patient_id: str | None = None,
) -> PatientMappingRecord:
    from pathlib import PurePosixPath

    filename = PurePosixPath(relative_path).name
    return PatientMappingRecord(
        image_id=filename.rsplit(".", 1)[0],
        relative_path=relative_path,
        partition=partition,
        directory_label=label,
        original_nih_filename=None,
        patient_id=patient_id,
        mapping_method="EXACT_FILENAME" if patient_id else "NONE",
        mapping_confidence=1.0 if patient_id else None,
        mapping_status="MAPPED" if patient_id else "UNMATCHED",
        mapping_provenance="synthetic test metadata" if patient_id else None,
    )


if __name__ == "__main__":
    unittest.main()
