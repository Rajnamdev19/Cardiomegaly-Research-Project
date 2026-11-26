"""Dependency-free integrity and duplicate checks for grayscale PNG datasets."""

from __future__ import annotations

import hashlib
import math
import statistics
import struct
import zlib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict

from cardiomegaly.data.discovery import (
    DiscoveredFile,
    classify_dataset_path,
    discover_files,
    parse_nih_filename,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif"}


@dataclass(frozen=True)
class DecodedGrayscalePng:
    """Validated pixel data and basic intensity statistics for one PNG."""

    width: int
    height: int
    pixels: bytes
    pixel_sha256: str
    minimum: int
    maximum: int
    mean: float
    standard_deviation: float


@dataclass(frozen=True)
class ImageAuditRecord:
    """Per-image manifest row; folder names are retained without interpretation."""

    relative_path: str
    split: str | None
    class_directory: str | None
    patient_id_candidate: str | None
    image_index_candidate: str | None
    size_bytes: int
    file_sha256: str | None
    pixel_sha256: str | None
    width: int | None
    height: int | None
    bit_depth: int | None
    color_type: int | None
    mode: str | None
    minimum_intensity: int | None
    maximum_intensity: int | None
    mean_intensity: float | None
    intensity_standard_deviation: float | None
    validation_status: str
    error: str | None


class _ImageRecordBase(TypedDict):
    relative_path: str
    split: str | None
    class_directory: str | None
    patient_id_candidate: str | None
    image_index_candidate: str | None
    size_bytes: int


@dataclass(frozen=True)
class DatasetAuditResult:
    """Machine-readable dataset audit summary and per-file records."""

    summary: dict[str, Any]
    images: list[ImageAuditRecord]
    non_image_files: list[dict[str, Any]]
    duplicate_file_groups: list[dict[str, Any]]
    duplicate_pixel_groups: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable audit output."""
        return {
            "summary": self.summary,
            "images": [asdict(image) for image in self.images],
            "non_image_files": self.non_image_files,
            "duplicate_file_groups": self.duplicate_file_groups,
            "duplicate_pixel_groups": self.duplicate_pixel_groups,
        }


def _paeth_predictor(left: int, above: int, upper_left: int) -> int:
    estimate = left + above - upper_left
    left_distance = abs(estimate - left)
    above_distance = abs(estimate - above)
    upper_left_distance = abs(estimate - upper_left)
    if left_distance <= above_distance and left_distance <= upper_left_distance:
        return left
    if above_distance <= upper_left_distance:
        return above
    return upper_left


def _decode_scanlines(raw: bytes, width: int, height: int) -> bytes:
    expected_length = height * (width + 1)
    if len(raw) != expected_length:
        raise ValueError(
            f"Decoded pixel stream has {len(raw)} bytes; expected {expected_length}"
        )

    pixels = bytearray(width * height)
    previous_row = bytearray(width)
    offset = 0
    for row_index in range(height):
        filter_type = raw[offset]
        offset += 1
        filtered_row = raw[offset : offset + width]
        offset += width
        decoded_row = bytearray(width)
        for column, value in enumerate(filtered_row):
            left = decoded_row[column - 1] if column else 0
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
            elif filter_type == 4:
                predictor = _paeth_predictor(left, above, upper_left)
            else:
                raise ValueError(f"Invalid PNG scanline filter type: {filter_type}")
            decoded_row[column] = (value + predictor) & 0xFF
        start = row_index * width
        pixels[start : start + width] = decoded_row
        previous_row = decoded_row
    return bytes(pixels)


def decode_grayscale_png(encoded: bytes) -> DecodedGrayscalePng:
    """Validate and decode an 8-bit, non-interlaced grayscale PNG."""
    if not encoded.startswith(PNG_SIGNATURE):
        raise ValueError("Invalid PNG signature")

    offset = len(PNG_SIGNATURE)
    header: tuple[int, int, int, int, int, int, int] | None = None
    idat_parts: list[bytes] = []
    idat_started = False
    idat_ended = False
    iend_seen = False

    while offset < len(encoded):
        if offset + 12 > len(encoded):
            raise ValueError("Truncated PNG chunk header")
        chunk_length = struct.unpack_from(">I", encoded, offset)[0]
        chunk_start = offset + 4
        chunk_type = encoded[chunk_start : chunk_start + 4]
        data_start = chunk_start + 4
        data_end = data_start + chunk_length
        crc_end = data_end + 4
        if crc_end > len(encoded):
            raise ValueError(f"Truncated {chunk_type.decode('latin-1')} chunk")
        chunk_data = encoded[data_start:data_end]
        expected_crc = struct.unpack_from(">I", encoded, data_end)[0]
        actual_crc = zlib.crc32(chunk_type + chunk_data)
        if actual_crc != expected_crc:
            raise ValueError(f"PNG chunk {chunk_type!r} CRC mismatch")
        offset = crc_end

        if header is None and chunk_type != b"IHDR":
            raise ValueError("IHDR must be the first PNG chunk")
        if chunk_type == b"IHDR":
            if header is not None or chunk_length != 13:
                raise ValueError("PNG must contain exactly one 13-byte IHDR")
            header = struct.unpack(">IIBBBBB", chunk_data)
            width, height, bit_depth, color_type, compression, filtering, interlace = (
                header
            )
            if width == 0 or height == 0:
                raise ValueError("PNG dimensions must be positive")
            if color_type != 0 or bit_depth != 8 or interlace != 0:
                raise NotImplementedError(
                    "Only 8-bit, non-interlaced grayscale PNGs are supported "
                    f"(bit_depth={bit_depth}, color_type={color_type}, "
                    f"interlace={interlace})"
                )
            if compression != 0 or filtering != 0:
                raise ValueError("PNG uses an invalid compression or filter method")
        elif chunk_type == b"IDAT":
            if idat_ended:
                raise ValueError("PNG IDAT chunks must be consecutive")
            idat_started = True
            idat_parts.append(chunk_data)
        elif chunk_type == b"IEND":
            if chunk_length != 0 or not idat_started:
                raise ValueError("Invalid PNG IEND chunk or missing IDAT")
            iend_seen = True
            if offset != len(encoded):
                raise ValueError("Trailing bytes after PNG IEND")
            break
        else:
            if idat_started:
                idat_ended = True
            if chunk_type[0] & 0x20 == 0:
                raise NotImplementedError(
                    f"Unsupported critical PNG chunk: {chunk_type!r}"
                )

    if header is None or not iend_seen:
        raise ValueError("PNG is missing a required IHDR, IDAT, or IEND chunk")

    width, height, *_ = header
    decompressor = zlib.decompressobj()
    try:
        scanlines = decompressor.decompress(b"".join(idat_parts))
        scanlines += decompressor.flush()
    except zlib.error as error:
        raise ValueError(f"PNG image data cannot be decompressed: {error}") from error
    if not decompressor.eof or decompressor.unused_data or decompressor.unconsumed_tail:
        raise ValueError("PNG image data has an invalid or incomplete zlib stream")

    pixels = _decode_scanlines(scanlines, width, height)
    pixel_digest = hashlib.sha256(
        struct.pack(">II", width, height) + pixels
    ).hexdigest()
    pixel_values = list(pixels)
    mean = statistics.fmean(pixel_values)
    variance = max(
        0.0, statistics.fmean(value * value for value in pixel_values) - mean**2
    )
    return DecodedGrayscalePng(
        width=width,
        height=height,
        pixels=pixels,
        pixel_sha256=pixel_digest,
        minimum=min(pixel_values),
        maximum=max(pixel_values),
        mean=mean,
        standard_deviation=math.sqrt(variance),
    )


def _duplicate_groups(
    records: list[ImageAuditRecord],
    attribute: str,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[ImageAuditRecord]] = defaultdict(list)
    for record in records:
        digest = getattr(record, attribute)
        if digest is not None:
            grouped[digest].append(record)
    return [
        {
            "digest": digest,
            "paths": [record.relative_path for record in duplicates],
            "splits": sorted({record.split or "unknown" for record in duplicates}),
            "cross_partition": len(
                {record.split for record in duplicates if record.split is not None}
            )
            > 1,
        }
        for digest, duplicates in sorted(grouped.items())
        if len(duplicates) > 1
    ]


def _audit_png(
    discovered: DiscoveredFile,
    expected_size: tuple[int, int] | None,
) -> ImageAuditRecord:
    split, class_directory = classify_dataset_path(discovered.relative_path)
    filename_ids = parse_nih_filename(discovered.path.name)
    patient_id = filename_ids["patient_id_candidate"] if filename_ids else None
    image_index = filename_ids["image_index_candidate"] if filename_ids else None

    base: _ImageRecordBase = {
        "relative_path": discovered.relative_path,
        "split": split,
        "class_directory": class_directory,
        "patient_id_candidate": patient_id,
        "image_index_candidate": image_index,
        "size_bytes": discovered.size_bytes,
    }
    if discovered.is_symlink:
        return ImageAuditRecord(
            **base,
            file_sha256=None,
            pixel_sha256=None,
            width=None,
            height=None,
            bit_depth=None,
            color_type=None,
            mode=None,
            minimum_intensity=None,
            maximum_intensity=None,
            mean_intensity=None,
            intensity_standard_deviation=None,
            validation_status="symlink_not_followed",
            error="Dataset symlinks are inventoried but not followed",
        )

    try:
        encoded = discovered.path.read_bytes()
        decoded = decode_grayscale_png(encoded)
    except NotImplementedError as error:
        return ImageAuditRecord(
            **base,
            file_sha256=None,
            pixel_sha256=None,
            width=None,
            height=None,
            bit_depth=None,
            color_type=None,
            mode=None,
            minimum_intensity=None,
            maximum_intensity=None,
            mean_intensity=None,
            intensity_standard_deviation=None,
            validation_status="unsupported",
            error=str(error),
        )
    except (OSError, ValueError) as error:
        return ImageAuditRecord(
            **base,
            file_sha256=None,
            pixel_sha256=None,
            width=None,
            height=None,
            bit_depth=None,
            color_type=None,
            mode=None,
            minimum_intensity=None,
            maximum_intensity=None,
            mean_intensity=None,
            intensity_standard_deviation=None,
            validation_status="corrupt",
            error=str(error),
        )

    status = (
        "valid"
        if expected_size is None or (decoded.width, decoded.height) == expected_size
        else "wrong_dimensions"
    )
    return ImageAuditRecord(
        **base,
        file_sha256=hashlib.sha256(encoded).hexdigest(),
        pixel_sha256=decoded.pixel_sha256,
        width=decoded.width,
        height=decoded.height,
        bit_depth=8,
        color_type=0,
        mode="grayscale",
        minimum_intensity=decoded.minimum,
        maximum_intensity=decoded.maximum,
        mean_intensity=decoded.mean,
        intensity_standard_deviation=decoded.standard_deviation,
        validation_status=status,
        error=None,
    )


def _unsupported_image_record(discovered: DiscoveredFile) -> ImageAuditRecord:
    split, class_directory = classify_dataset_path(discovered.relative_path)
    filename_ids = parse_nih_filename(discovered.path.name)
    return ImageAuditRecord(
        relative_path=discovered.relative_path,
        split=split,
        class_directory=class_directory,
        patient_id_candidate=(
            filename_ids["patient_id_candidate"] if filename_ids else None
        ),
        image_index_candidate=(
            filename_ids["image_index_candidate"] if filename_ids else None
        ),
        size_bytes=discovered.size_bytes,
        file_sha256=None,
        pixel_sha256=None,
        width=None,
        height=None,
        bit_depth=None,
        color_type=None,
        mode=None,
        minimum_intensity=None,
        maximum_intensity=None,
        mean_intensity=None,
        intensity_standard_deviation=None,
        validation_status="unsupported_format",
        error=f"Image format {discovered.extension} is not PNG",
    )


def audit_dataset(
    dataset_root: Path,
    expected_size: tuple[int, int] | None = None,
    expected_image_count: int | None = None,
    expected_partition_counts: dict[str, int] | None = None,
) -> DatasetAuditResult:
    """Audit every discovered file without modifying the dataset."""
    root = Path(dataset_root).resolve()
    discovered = discover_files(root)
    images: list[ImageAuditRecord] = []
    non_image_files: list[dict[str, Any]] = []
    extensions: Counter[str] = Counter()
    partition_counts: Counter[str] = Counter()
    metadata_files: list[str] = []

    for item in discovered:
        extensions[item.extension] += 1
        if item.is_symlink:
            non_image_files.append(
                {
                    "relative_path": item.relative_path,
                    "extension": item.extension,
                    "size_bytes": item.size_bytes,
                    "status": "symlink_not_followed",
                }
            )
            continue
        if item.extension not in IMAGE_EXTENSIONS:
            non_image_files.append(
                {
                    "relative_path": item.relative_path,
                    "extension": item.extension,
                    "size_bytes": item.size_bytes,
                    "status": "non_image_file",
                }
            )
            if item.path.name.casefold() == "data_entry_2017.csv":
                metadata_files.append(item.relative_path)
            continue
        record = (
            _audit_png(item, expected_size)
            if item.extension == ".png"
            else _unsupported_image_record(item)
        )
        images.append(record)
        if record.split is not None:
            partition_counts[record.split] += 1

    duplicate_file_groups = _duplicate_groups(images, "file_sha256")
    duplicate_pixel_groups = _duplicate_groups(images, "pixel_sha256")
    valid_records = [
        image
        for image in images
        if image.validation_status in {"valid", "wrong_dimensions"}
    ]
    dimension_counts = Counter(
        f"{image.width}x{image.height}"
        for image in valid_records
        if image.width is not None and image.height is not None
    )
    bit_depth_counts = Counter(
        image.bit_depth for image in valid_records if image.bit_depth is not None
    )
    color_type_counts = Counter(
        image.color_type for image in valid_records if image.color_type is not None
    )
    mode_counts = Counter(
        image.mode for image in valid_records if image.mode is not None
    )
    directory_counts: Counter[str] = Counter(
        "/".join(part for part in (image.split, image.class_directory) if part)
        for image in images
        if image.split is not None and image.class_directory is not None
    )
    numeric_filenames = sum(image.patient_id_candidate is not None for image in images)
    corrupt_images = sum(image.validation_status == "corrupt" for image in images)
    unsupported_images = sum(
        image.validation_status in {"unsupported", "unsupported_format"}
        for image in images
    )
    wrong_dimensions = sum(
        image.validation_status == "wrong_dimensions" for image in images
    )
    symlinks = sum(item.is_symlink for item in discovered)
    expected_image_count_matches = (
        len(images) == expected_image_count
        if expected_image_count is not None
        else None
    )
    expected_partitions_match = (
        all(
            partition_counts.get(partition, 0) == expected_count
            for partition, expected_count in expected_partition_counts.items()
        )
        if expected_partition_counts is not None
        else None
    )
    unsupported_image_files = sum(
        image.validation_status == "unsupported_format" for image in images
    )
    image_sizes = [image.size_bytes for image in images]
    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dataset_root": str(root),
        "label_semantics": "unverified; class directory names are recorded verbatim",
        "patient_linkage": (
            "candidate identifiers extracted from standard NIH filenames only; "
            "no patient-level linkage or overlap has been established"
        ),
        "file_count": len(discovered),
        "dataset_size_bytes": sum(item.size_bytes for item in discovered),
        "image_files": len(images),
        "image_size_bytes": sum(image_sizes),
        "image_file_size_bytes_min": min(image_sizes) if image_sizes else None,
        "image_file_size_bytes_max": max(image_sizes) if image_sizes else None,
        "image_file_size_bytes_mean": (
            statistics.fmean(image_sizes) if image_sizes else None
        ),
        "valid_images": sum(image.validation_status == "valid" for image in images),
        "corrupt_images": corrupt_images,
        "unsupported_images": unsupported_images,
        "wrong_dimensions": wrong_dimensions,
        "non_image_files": sum(
            item["status"] == "non_image_file" for item in non_image_files
        ),
        "symlinks_not_followed": symlinks,
        "files_by_extension": dict(sorted(extensions.items())),
        "image_dimensions": dict(sorted(dimension_counts.items())),
        "image_modes": dict(sorted(mode_counts.items())),
        "png_bit_depths": dict(sorted(bit_depth_counts.items())),
        "png_color_types": dict(sorted(color_type_counts.items())),
        "images_by_split": dict(sorted(partition_counts.items())),
        "images_by_split_and_class_directory": dict(sorted(directory_counts.items())),
        "class_directory_semantics": "unverified",
        "expected_dimensions": list(expected_size)
        if expected_size is not None
        else None,
        "protocol_expected_image_count": expected_image_count,
        "image_count_matches_protocol": expected_image_count_matches,
        "protocol_expected_partition_counts": expected_partition_counts,
        "partition_counts_match_protocol": expected_partitions_match,
        "byte_duplicate_groups": len(duplicate_file_groups),
        "pixel_duplicate_groups": len(duplicate_pixel_groups),
        "cross_partition_byte_duplicate_groups": sum(
            group["cross_partition"] for group in duplicate_file_groups
        ),
        "cross_partition_pixel_duplicate_groups": sum(
            group["cross_partition"] for group in duplicate_pixel_groups
        ),
        "constant_images": sum(
            image.minimum_intensity == image.maximum_intensity
            for image in valid_records
        ),
        "nih_style_filenames": numeric_filenames,
        "numeric_filename_stems": sum(
            Path(image.relative_path).stem.isdecimal() for image in images
        ),
        "data_entry_2017_csv_found": bool(metadata_files),
        "data_entry_2017_csv_paths": metadata_files,
        "audit_complete_for_images": (
            corrupt_images == 0
            and unsupported_images == 0
            and wrong_dimensions == 0
            and symlinks == 0
        ),
        "unsupported_image_format_files": unsupported_image_files,
    }
    return DatasetAuditResult(
        summary=summary,
        images=images,
        non_image_files=non_image_files,
        duplicate_file_groups=duplicate_file_groups,
        duplicate_pixel_groups=duplicate_pixel_groups,
    )
