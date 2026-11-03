"""Tests for exact filename-to-patient metadata mapping."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from cardiomegaly.data.patient_mapping import (
    analyze_patient_overlap,
    load_nih_metadata,
    map_images_to_patients,
    normalize_nih_filename,
)


class FilenameMappingTests(unittest.TestCase):
    def test_normalizes_only_nih_filenames_and_path_separators(self) -> None:
        self.assertEqual(normalize_nih_filename("00000001_003.PNG"), "00000001_003.png")
        self.assertEqual(
            normalize_nih_filename(r"C:\images\00000001_003.png"),
            "00000001_003.png",
        )
        self.assertIsNone(normalize_nih_filename("1.png"))
        self.assertIsNone(normalize_nih_filename("00000001_3.png"))

    def test_exact_filename_matches_patient_metadata(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            metadata_path = Path(temporary_directory) / "Data_Entry_2017.csv"
            with metadata_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["Image Index", "Patient ID"])
                writer.writeheader()
                writer.writerow({"Image Index": "00000001_003.png", "Patient ID": "1"})
            metadata = load_nih_metadata(metadata_path)

        self.assertEqual(
            metadata.records["00000001_003.png"].patient_id,
            "1",
        )
        self.assertEqual(metadata.matched_metadata_rows, 1)

    def test_unmatched_and_numeric_derivative_names_remain_unmapped(self) -> None:
        metadata = _metadata(
            [("00000001_003.png", "1")],
        )
        images = [
            _image("train/false/1.png", "train", "false"),
            _image("test/true/2.png", "test", "true"),
        ]

        mapped = map_images_to_patients(images, metadata)

        self.assertEqual([record.patient_id for record in mapped], [None, None])
        self.assertTrue(all(record.mapping_status == "UNMATCHED" for record in mapped))
        overlap = analyze_patient_overlap(mapped)
        self.assertEqual(overlap.status, "UNKNOWN")
        self.assertEqual(overlap.unmapped_images, 2)

    def test_conflicting_patient_ids_are_reported_and_not_assigned(self) -> None:
        metadata = _metadata([("00000001_003.png", "1"), ("00000001_003.png", "2")])
        mapped = map_images_to_patients(
            [_image("00000001_003.png", "train", "false")],
            metadata,
        )

        self.assertEqual(metadata.conflicts, {"00000001_003.png": ("1", "2")})
        self.assertIsNone(mapped[0].patient_id)
        self.assertEqual(mapped[0].mapping_status, "CONFLICT")

    def test_duplicate_patient_across_partitions_is_detected(self) -> None:
        metadata = _metadata(
            [("00000001_003.png", "patient-A"), ("00000002_000.png", "patient-A")]
        )
        mapped = map_images_to_patients(
            [
                _image("00000001_003.png", "train", "false"),
                _image("00000002_000.png", "test", "true"),
            ],
            metadata,
        )

        overlap = analyze_patient_overlap(mapped)

        self.assertEqual(overlap.status, "OVERLAP_DETECTED")
        self.assertEqual(overlap.overlapping_patient_ids, ("patient-A",))
        self.assertEqual(overlap.unique_training_patients, 1)
        self.assertEqual(overlap.unique_testing_patients, 1)

    def test_partial_mapping_without_observed_overlap_is_unknown(self) -> None:
        metadata = _metadata([("00000001_003.png", "patient-A")])
        mapped = map_images_to_patients(
            [
                _image("00000001_003.png", "train", "false"),
                _image("numeric-name.png", "test", "true"),
            ],
            metadata,
        )

        overlap = analyze_patient_overlap(mapped)

        self.assertEqual(overlap.status, "UNKNOWN")
        self.assertEqual(overlap.mapped_images, 1)
        self.assertEqual(overlap.unmapped_images, 1)
        self.assertFalse(overlap.patient_level_generalization_verified)


def _metadata(rows: list[tuple[str, str]]):
    with TemporaryDirectory() as temporary_directory:
        metadata_path = Path(temporary_directory) / "metadata.csv"
        with metadata_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Image Index", "Patient ID"])
            writer.writerows(rows)
        return load_nih_metadata(metadata_path)


def _image(relative_path: str, split: str, label: str):
    from cardiomegaly.data.audit import ImageAuditRecord

    return ImageAuditRecord(
        relative_path=relative_path,
        split=split,
        class_directory=label,
        patient_id_candidate=None,
        image_index_candidate=None,
        size_bytes=1,
        file_sha256=None,
        pixel_sha256=None,
        width=128,
        height=128,
        bit_depth=8,
        color_type=0,
        mode="grayscale",
        minimum_intensity=0,
        maximum_intensity=1,
        mean_intensity=0.5,
        intensity_standard_deviation=0.5,
        validation_status="valid",
        error=None,
    )


if __name__ == "__main__":
    unittest.main()
