"""Tests for filesystem discovery and the dependency-free PNG dataset audit."""

import struct
import unittest
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory

from cardiomegaly.data.audit import audit_dataset, decode_grayscale_png
from cardiomegaly.data.discovery import discover_files, parse_nih_filename

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _chunk(kind: bytes, data: bytes) -> bytes:
    checksum = zlib.crc32(kind + data)
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", checksum)


def _png(rows: list[bytes], filter_type: int = 0) -> bytes:
    height = len(rows)
    width = len(rows[0])
    scanlines = b"".join(bytes([filter_type]) + row for row in rows)
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return (
        PNG_SIGNATURE
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(scanlines))
        + _chunk(b"IEND", b"")
    )


def _filtered_png(rows: list[bytes], filters: list[int]) -> bytes:
    encoded_rows: list[bytes] = []
    previous_row = bytes(len(rows[0]))
    for row, filter_type in zip(rows, filters, strict=True):
        filtered = bytearray(len(row))
        for column, value in enumerate(row):
            left = row[column - 1] if column else 0
            above = previous_row[column]
            upper_left = previous_row[column - 1] if column else 0
            if filter_type == 0:
                predictor = 0
            elif filter_type == 1:
                predictor = left
            elif filter_type == 2:
                predictor = above
            elif filter_type == 3:
                predictor = (left + above) // 2
            else:
                estimate = left + above - upper_left
                distances = (
                    abs(estimate - left),
                    abs(estimate - above),
                    abs(estimate - upper_left),
                )
                predictor = (
                    left
                    if distances[0] <= distances[1] and distances[0] <= distances[2]
                    else above
                    if distances[1] <= distances[2]
                    else upper_left
                )
            filtered[column] = (value - predictor) & 0xFF
        encoded_rows.append(bytes([filter_type]) + filtered)
        previous_row = row
    header = struct.pack(">IIBBBBB", len(rows[0]), len(rows), 8, 0, 0, 0, 0)
    return (
        PNG_SIGNATURE
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(b"".join(encoded_rows)))
        + _chunk(b"IEND", b"")
    )


class DatasetDiscoveryTests(unittest.TestCase):
    def test_discovers_files_recursively_and_in_relative_order(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "train" / "false").mkdir(parents=True)
            (root / "train" / "false" / "2.png").write_bytes(b"2")
            (root / "train" / "false" / "1.png").write_bytes(b"1")
            (root / "notes.csv").write_text("metadata", encoding="utf-8")

            discovered = discover_files(root)

            self.assertEqual(
                [item.relative_path for item in discovered],
                ["notes.csv", "train/false/1.png", "train/false/2.png"],
            )

    def test_rejects_missing_dataset_root(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            missing = Path(temporary_directory) / "missing"

            with self.assertRaises(NotADirectoryError):
                discover_files(missing)

    def test_extracts_only_standard_nih_filename_shape(self) -> None:
        self.assertEqual(
            parse_nih_filename("00000001_003.png"),
            {"patient_id_candidate": "00000001", "image_index_candidate": "003"},
        )
        self.assertIsNone(parse_nih_filename("1.png"))


class PngAuditTests(unittest.TestCase):
    def test_decodes_grayscale_pixels_and_reverses_png_filters(self) -> None:
        rows = [bytes([10, 20, 30]), bytes([11, 21, 31])]
        for filter_type in range(5):
            with self.subTest(filter_type=filter_type):
                decoded = decode_grayscale_png(
                    _filtered_png(rows, [filter_type, filter_type])
                )
                self.assertEqual((decoded.width, decoded.height), (3, 2))
                self.assertEqual(decoded.pixels, b"".join(rows))
                self.assertEqual(decoded.minimum, 10)
                self.assertEqual(decoded.maximum, 31)

    def test_finds_pixel_duplicates_with_different_valid_filter_encodings(self) -> None:
        pixels = [bytes([1, 2, 3]), bytes([4, 5, 6])]
        raw_png = _png(pixels, filter_type=0)
        sub_filtered_rows = [
            bytes([pixels[0][0], 1, 1]),
            bytes([pixels[1][0], 1, 1]),
        ]
        filtered_png = _png(sub_filtered_rows, filter_type=1)

        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for split, class_name in (("train", "false"), ("test", "true")):
                image_directory = root / split / class_name
                image_directory.mkdir(parents=True)
            (root / "train" / "false" / "a.png").write_bytes(raw_png)
            (root / "test" / "true" / "b.png").write_bytes(filtered_png)

            report = audit_dataset(root, expected_size=None)

        self.assertEqual(report.summary["valid_images"], 2)
        self.assertEqual(report.summary["byte_duplicate_groups"], 0)
        self.assertEqual(report.summary["pixel_duplicate_groups"], 1)
        self.assertEqual(report.summary["cross_partition_pixel_duplicate_groups"], 1)

    def test_reports_corrupt_files_wrong_dimensions_and_non_image_files(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_directory = root / "test" / "true"
            image_directory.mkdir(parents=True)
            (image_directory / "bad.png").write_bytes(b"not a PNG")
            (image_directory / "small.png").write_bytes(
                _png([bytes([1, 2]), bytes([3, 4])])
            )
            (root / "metadata.csv").write_text("id,label\n", encoding="utf-8")

            report = audit_dataset(root, expected_size=(128, 128))

        self.assertEqual(report.summary["corrupt_images"], 1)
        self.assertEqual(report.summary["wrong_dimensions"], 1)
        self.assertEqual(report.summary["non_image_files"], 1)
        self.assertEqual(report.summary["image_files"], 2)

    def test_detects_invalid_png_crc(self) -> None:
        png = bytearray(_png([bytes([1, 2])]))
        png[-5] ^= 0xFF

        with self.assertRaisesRegex(ValueError, "CRC"):
            decode_grayscale_png(bytes(png))

    def test_rejects_malformed_chunks_compressed_data_and_scanlines(self) -> None:
        valid_header = struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0)
        malformed_pngs = {
            "truncated chunk": PNG_SIGNATURE + b"short",
            "missing IDAT": (
                PNG_SIGNATURE + _chunk(b"IHDR", valid_header) + _chunk(b"IEND", b"")
            ),
            "corrupt zlib": (
                PNG_SIGNATURE
                + _chunk(b"IHDR", valid_header)
                + _chunk(b"IDAT", b"not zlib data")
                + _chunk(b"IEND", b"")
            ),
            "short scanline": (
                PNG_SIGNATURE
                + _chunk(b"IHDR", valid_header)
                + _chunk(b"IDAT", zlib.compress(b"\x00"))
                + _chunk(b"IEND", b"")
            ),
            "invalid filter": _png([bytes([1])], filter_type=5),
        }

        for description, encoded in malformed_pngs.items():
            with self.subTest(description=description):
                with self.assertRaises(ValueError):
                    decode_grayscale_png(encoded)

    def test_reports_unsupported_png_and_non_png_image_formats(self) -> None:
        rgb_header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
        rgb_png = (
            PNG_SIGNATURE
            + _chunk(b"IHDR", rgb_header)
            + _chunk(b"IDAT", zlib.compress(b"\x00\x01\x02\x03"))
            + _chunk(b"IEND", b"")
        )
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "train" / "false").mkdir(parents=True)
            (root / "train" / "false" / "unsupported.png").write_bytes(rgb_png)
            (root / "train" / "false" / "unsupported.jpg").write_bytes(b"jpeg")

            report = audit_dataset(root)

        self.assertEqual(report.summary["unsupported_images"], 2)
        self.assertFalse(report.summary["audit_complete_for_images"])

    def test_reports_manifest_ids_and_expected_counts(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_directory = root / "train" / "normal"
            image_directory.mkdir(parents=True)
            (image_directory / "00000001_003.png").write_bytes(_png([bytes([7])]))

            report = audit_dataset(
                root,
                expected_size=(1, 1),
                expected_image_count=1,
                expected_partition_counts={"train": 1, "test": 0},
            )

        self.assertEqual(report.images[0].patient_id_candidate, "00000001")
        self.assertEqual(report.images[0].class_directory, "normal")
        self.assertTrue(report.summary["image_count_matches_protocol"])
        self.assertTrue(report.summary["partition_counts_match_protocol"])
        self.assertEqual(
            report.summary["label_semantics"],
            "unverified; class directory names are recorded verbatim",
        )

    def test_rejects_non_grayscale_and_interlaced_png_as_unsupported(self) -> None:
        rgb_header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
        rgb_png = (
            PNG_SIGNATURE
            + _chunk(b"IHDR", rgb_header)
            + _chunk(b"IDAT", zlib.compress(b"\x00\x01\x02\x03"))
            + _chunk(b"IEND", b"")
        )
        interlaced_header = struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 1)
        interlaced_png = (
            PNG_SIGNATURE
            + _chunk(b"IHDR", interlaced_header)
            + _chunk(b"IDAT", zlib.compress(b"\x00\x01"))
            + _chunk(b"IEND", b"")
        )

        for encoded in (rgb_png, interlaced_png):
            with self.subTest(encoded=encoded):
                with self.assertRaises(NotImplementedError):
                    decode_grayscale_png(encoded)


if __name__ == "__main__":
    unittest.main()
