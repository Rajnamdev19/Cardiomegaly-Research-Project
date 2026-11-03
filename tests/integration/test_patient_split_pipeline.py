"""Synthetic integration tests for metadata mapping and split integrity."""

import csv
import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from cardiomegaly.data.audit import ImageAuditRecord
from cardiomegaly.data.patient_mapping import (
    analyze_patient_overlap,
    load_nih_metadata,
    map_images_to_patients,
)
from cardiomegaly.data.splitting import (
    create_image_level_split,
    create_patient_level_split,
    split_manifest_rows,
    validate_split_manifest,
)

_SCRIPT_SPEC = importlib.util.spec_from_file_location(
    "verify_splits",
    Path(__file__).resolve().parents[2] / "scripts" / "verify_splits.py",
)
assert _SCRIPT_SPEC is not None and _SCRIPT_SPEC.loader is not None
_VERIFY_SPLITS = importlib.util.module_from_spec(_SCRIPT_SPEC)
_SCRIPT_SPEC.loader.exec_module(_VERIFY_SPLITS)
_review_image_manifest = _VERIFY_SPLITS._review_image_manifest


class PatientMappingIntegrationTests(unittest.TestCase):
    def test_existing_image_manifest_identity_fields_are_audited(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            manifest_path = Path(temporary_directory) / "image_manifest.csv"
            with manifest_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["relative_path", "patient_id_candidate"])
                writer.writerow(["train/false/1.png", ""])

            review = _review_image_manifest(manifest_path)

        self.assertTrue(review["found"])
        self.assertEqual(review["row_count"], 1)
        self.assertEqual(
            review["identity_candidate_value_counts"], {"patient_id_candidate": 0}
        )

    def test_metadata_mapping_to_patient_overlap(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            metadata_path = Path(temporary_directory) / "metadata.csv"
            with metadata_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["Image Index", "Patient ID"])
                writer.writerow(["00000001_000.png", "1"])
                writer.writerow(["00000002_000.png", "2"])
            metadata = load_nih_metadata(metadata_path)
            mapped = map_images_to_patients(
                [
                    _image("00000001_000.png", "train", "false"),
                    _image("00000002_000.png", "test", "true"),
                ],
                metadata,
            )

        overlap = analyze_patient_overlap(mapped)

        self.assertEqual(overlap.status, "VERIFIED_DISJOINT")
        self.assertEqual(overlap.mapped_images, 2)
        self.assertEqual(overlap.unique_training_patients, 1)
        self.assertEqual(overlap.unique_testing_patients, 1)

    def test_image_mapping_to_split_and_manifest_preserves_test_and_ids(self) -> None:
        images = [
            _image(f"train/{label}/{index}.png", "train", label)
            for label in ("false", "true")
            for index in range(10)
        ] + [
            _image(f"test/{label}/{index}.png", "test", label)
            for label in ("false", "true")
            for index in range(3)
        ]
        mapped = map_images_to_patients(images, load_nih_metadata(None))

        split_rows = create_image_level_split(mapped, seed=42, validation_fraction=0.1)
        validate_split_manifest(mapped, split_rows)
        manifest = split_manifest_rows(split_rows, random_seed=42)

        self.assertEqual(len(manifest), len(images))
        self.assertTrue(all(row["patient_id"] is None for row in manifest))
        self.assertEqual(
            sum(row["final_partition"] == "test" for row in manifest),
            6,
        )
        self.assertEqual(
            sum(row["final_partition"] == "validation" for row in manifest),
            2,
        )

    def test_patient_grouped_split_and_manifest_have_no_cross_partition_patient(
        self,
    ) -> None:
        images = [
            _image(
                f"source/{patient}/{label}/source.png",
                "source",
                label,
                filename=f"{patient:08d}_000.png",
            )
            for patient in range(12)
            for label in ("false", "true")
        ]
        with TemporaryDirectory() as temporary_directory:
            metadata_path = Path(temporary_directory) / "metadata.csv"
            with metadata_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["Image Index", "Patient ID"])
                for patient in range(12):
                    for _label in ("false", "true"):
                        writer.writerow([f"{patient:08d}_000.png", str(patient)])
            mapped = map_images_to_patients(images, load_nih_metadata(metadata_path))

        split_rows = create_patient_level_split(
            mapped,
            seed=42,
            fractions={"train": 0.7, "validation": 0.1, "test": 0.2},
        )
        validate_split_manifest(mapped, split_rows)
        manifest = split_manifest_rows(split_rows, random_seed=42)
        patient_partitions: dict[str, set[str]] = {}
        for row in manifest:
            patient_partitions.setdefault(row["patient_id"], set()).add(
                row["final_partition"]
            )

        self.assertTrue(
            all(len(partitions) == 1 for partitions in patient_partitions.values())
        )


def _image(
    relative_path: str,
    split: str,
    label: str,
    filename: str | None = None,
) -> ImageAuditRecord:
    relative = Path(relative_path)
    if filename is not None:
        relative = relative.with_name(filename)
    return ImageAuditRecord(
        relative_path=relative.as_posix(),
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
