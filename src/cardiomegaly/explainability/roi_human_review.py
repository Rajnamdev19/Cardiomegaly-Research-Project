"""Prepare a hash-verified, human-only provisional cardiac ROI review package."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from PIL import Image, ImageDraw, ImageFont

from cardiomegaly.explainability.roi import (
    ROIConfiguration,
    create_ellipse_mask,
    load_roi_configuration,
)

_REQUIRED_REVIEW_COLUMNS = {
    "image_id",
    "relative_path",
    "directory_label",
    "final_partition",
    "roi_status",
    "roi_configuration_sha256",
}
_PANEL_SCALE = 4
_SHEET_PANEL_SCALE = 2
_OVERLAY_COLOR = (255, 24, 24)


@dataclass(frozen=True)
class FinalROIReviewPackage:
    """Paths to deliverables in the final, unsigned human review package."""

    output_directory: Path
    false_contact_sheet_path: Path
    true_contact_sheet_path: Path
    originals_directory: Path
    overlays_directory: Path
    individual_comparisons_directory: Path
    geometry_summary_path: Path
    sha256_report_path: Path


def create_final_roi_review_package(
    *,
    review_manifest_path: Path,
    candidate_configuration_path: Path,
    dataset_root: Path,
    output_directory: Path,
    expected_manifest_sha256: str,
    expected_candidate_sha256: str,
    human_review_document_path: Path,
) -> FinalROIReviewPackage:
    """Copy and visualize only the exact, hash-verified 40-image train sample."""
    manifest_path = Path(review_manifest_path)
    candidate_path = Path(candidate_configuration_path)
    document_path = Path(human_review_document_path)
    output = Path(output_directory)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite ROI review package: {output}")

    manifest_sha256 = _sha256_file(manifest_path)
    if manifest_sha256.lower() != expected_manifest_sha256.lower():
        raise ValueError("Review manifest SHA-256 does not match expected value")
    candidate = load_roi_configuration(candidate_path)
    if candidate.configuration_sha256 != expected_candidate_sha256.lower():
        raise ValueError(
            "Candidate configuration SHA-256 does not match expected value"
        )
    _validate_preferred_candidate(candidate)
    rows = _read_and_validate_manifest(manifest_path, candidate)

    candidate_bytes = candidate_path.read_bytes()
    document_bytes = document_path.read_bytes()
    output.mkdir(parents=True, exist_ok=False)
    originals_directory = output / "originals"
    overlays_directory = output / "overlays"
    comparisons_directory = output / "individual_comparisons"
    originals_directory.mkdir()
    overlays_directory.mkdir()
    comparisons_directory.mkdir()

    shutil.copyfile(manifest_path, output / "review_manifest.csv")
    shutil.copyfile(candidate_path, output / "candidate_configuration.json")
    (output / "human_review.md").write_bytes(document_bytes)

    source_hashes_before: dict[str, str] = {}
    source_paths: dict[str, Path] = {}
    originals: dict[str, Image.Image] = {}
    for row in rows:
        image_id = row["image_id"]
        source_path = _resolve_train_image(
            dataset_root=Path(dataset_root),
            relative_path=row["relative_path"],
            image_id=image_id,
            label=row["directory_label"],
        )
        source_paths[image_id] = source_path
        source_hashes_before[image_id] = _sha256_file(source_path)
        original_target = originals_directory / f"{_safe_stem(image_id)}.png"
        shutil.copyfile(source_path, original_target)
        with Image.open(source_path) as source:
            original = source.convert("L").copy()
        if original.size != (candidate.image_width, candidate.image_height):
            raise ValueError(
                f"Image {image_id} has dimensions {original.size}; expected "
                f"{candidate.image_width}x{candidate.image_height}"
            )
        originals[image_id] = original
        overlay = _make_overlay(original, candidate)
        overlay.save(overlays_directory / f"{_safe_stem(image_id)}.png", format="PNG")
        comparison = _make_individual_comparison(
            image_id=image_id,
            label=row["directory_label"],
            partition=row["final_partition"],
            original=original,
            overlay=overlay,
            configuration=candidate,
        )
        comparison.save(
            comparisons_directory / f"{_safe_stem(image_id)}.png",
            format="PNG",
        )

    false_path = output / "contact_sheet_false.png"
    true_path = output / "contact_sheet_true.png"
    _write_contact_sheet(
        false_path,
        [row for row in rows if row["directory_label"] == "false"],
        originals,
        candidate,
        "false",
    )
    _write_contact_sheet(
        true_path,
        [row for row in rows if row["directory_label"] == "true"],
        originals,
        candidate,
        "true",
    )

    geometry = _geometry_summary(candidate)
    geometry["sample_count"] = len(rows)
    geometry["label_counts"] = {
        label: sum(row["directory_label"] == label for row in rows)
        for label in ("false", "true")
    }
    geometry["partition_counts"] = {"train": len(rows)}
    geometry["source_review_manifest_sha256"] = manifest_sha256
    geometry["test_data_accessed"] = False
    geometry["predictions_or_car_used"] = False
    _write_json_no_overwrite(output / "geometry_summary.json", geometry)

    source_hashes_after = {
        image_id: _sha256_file(path) for image_id, path in source_paths.items()
    }
    unchanged = source_hashes_before == source_hashes_after
    if not unchanged:
        raise RuntimeError("One or more source images changed during package creation")
    manifest_after = _sha256_file(manifest_path)
    if manifest_after.lower() != expected_manifest_sha256.lower():
        raise RuntimeError(
            "The original review manifest changed during package creation"
        )
    if candidate_path.read_bytes() != candidate_bytes:
        raise RuntimeError("The source candidate configuration changed")
    if document_path.read_bytes() != document_bytes:
        raise RuntimeError("The source human-review document changed")

    copied_manifest_hash = _sha256_file(output / "review_manifest.csv")
    copied_candidate = load_roi_configuration(output / "candidate_configuration.json")
    if copied_manifest_hash != manifest_sha256:
        raise RuntimeError("Copied review manifest does not match its source")
    if copied_candidate.configuration_sha256 != candidate.configuration_sha256:
        raise RuntimeError("Copied candidate configuration does not match its source")
    if copied_candidate.status != "PROVISIONAL" or copied_candidate.approval_status:
        raise RuntimeError("Copied ROI must remain provisional and unapproved")

    artifact_hashes = {
        str(path.relative_to(output)): _sha256_file(path)
        for path in sorted(output.rglob("*"))
        if path.is_file()
    }
    verification: dict[str, object] = {
        "verification_status": "PASS",
        "review_manifest_sha256": manifest_sha256,
        "review_manifest_sha256_expected": expected_manifest_sha256.lower(),
        "review_manifest_sha256_before": manifest_sha256,
        "review_manifest_sha256_after": manifest_after,
        "copied_review_manifest_sha256": copied_manifest_hash,
        "candidate_configuration_file_sha256": _sha256_file(candidate_path),
        "candidate_configuration_copied_file_sha256": _sha256_file(
            output / "candidate_configuration.json"
        ),
        "candidate_configuration_canonical_sha256": (candidate.configuration_sha256),
        "candidate_status": candidate.status,
        "candidate_approval_status": candidate.approval_status,
        "expected_candidate_canonical_sha256": expected_candidate_sha256.lower(),
        "sample_count": len(rows),
        "train_partition_count": len(rows),
        "label_counts": geometry["label_counts"],
        "test_images_opened": 0,
        "test_data_accessed": False,
        "predictions_or_car_used": False,
        "source_images": {
            image_id: {
                "sha256_before": source_hashes_before[image_id],
                "sha256_after": source_hashes_after[image_id],
                "unchanged": source_hashes_before[image_id]
                == source_hashes_after[image_id],
                "copied_original_sha256": _sha256_file(
                    originals_directory / f"{_safe_stem(image_id)}.png"
                ),
            }
            for image_id in source_hashes_before
        },
        "all_source_images_unchanged": unchanged,
        "package_artifact_sha256": artifact_hashes,
        "verification_report_self_hash": (
            "Not included; a file cannot contain its own final SHA-256."
        ),
    }
    report_path = output / "sha256_verification.json"
    _write_json_no_overwrite(report_path, verification)
    return FinalROIReviewPackage(
        output_directory=output,
        false_contact_sheet_path=false_path,
        true_contact_sheet_path=true_path,
        originals_directory=originals_directory,
        overlays_directory=overlays_directory,
        individual_comparisons_directory=comparisons_directory,
        geometry_summary_path=output / "geometry_summary.json",
        sha256_report_path=report_path,
    )


def _validate_preferred_candidate(configuration: ROIConfiguration) -> None:
    ellipse = configuration.ellipse
    if (
        configuration.image_width != 128
        or configuration.image_height != 128
        or ellipse.center_x != 0.50
        or ellipse.center_y != 0.58
        or ellipse.radius_x != 0.28
        or ellipse.radius_y != 0.32
        or configuration.status != "PROVISIONAL"
        or configuration.approval_status
    ):
        raise ValueError("Candidate does not match the requested provisional ROI")


def _read_and_validate_manifest(
    path: Path,
    configuration: ROIConfiguration,
) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not _REQUIRED_REVIEW_COLUMNS.issubset(reader.fieldnames or ()):
                raise ValueError("Review manifest lacks required columns")
            rows = [
                {key: (row.get(key) or "").strip() for key in _REQUIRED_REVIEW_COLUMNS}
                for row in reader
            ]
    except OSError as error:
        raise OSError(f"Cannot read review manifest {path}: {error}") from error

    if len(rows) != 40:
        raise ValueError(f"Expected exactly 40 review images, found {len(rows)}")
    identifiers = [row["image_id"] for row in rows]
    paths = [row["relative_path"] for row in rows]
    if (
        any(not value for value in identifiers)
        or len(set(identifiers)) != 40
        or len(set(paths)) != 40
    ):
        raise ValueError("Review manifest image identifiers and paths must be unique")
    counts = {
        label: sum(row["directory_label"] == label for row in rows)
        for label in ("false", "true")
    }
    if counts != {"false": 20, "true": 20}:
        raise ValueError(f"Expected 20 images per directory label; found {counts}")
    for row in rows:
        if row["final_partition"] != "train":
            raise ValueError("Final ROI review accepts training-partition images only")
        if row["roi_status"] != "PROVISIONAL":
            raise ValueError("Source review manifest must identify a provisional ROI")
        if row["directory_label"] not in {"false", "true"}:
            raise ValueError("Review manifest contains an unknown directory label")
        if row["roi_configuration_sha256"] != (
            "8f542b6a550bbbb97dc6a507f2dcc4bbd3cd6b98095291ac66850dcf34a00539"
        ):
            raise ValueError(
                "Review manifest does not match the original review candidate"
            )
        if row["relative_path"].replace("\\", "/").split("/")[-3] != "train":
            raise ValueError(
                "Every review image path must belong to the train partition"
            )
        if (
            row["relative_path"].replace("\\", "/").split("/")[-2]
            != row["directory_label"]
        ):
            raise ValueError("Review label does not match the image path")
        if row["image_id"] != Path(row["relative_path"]).with_suffix("").as_posix():
            raise ValueError("Review image identifier does not match its relative path")
        if row["roi_status"] != configuration.status:
            raise ValueError("Candidate status and review manifest status differ")
    return rows


def _resolve_train_image(
    *,
    dataset_root: Path,
    relative_path: str,
    image_id: str,
    label: str,
) -> Path:
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe training image path for {image_id}")
    root = dataset_root.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Training image path escapes dataset root: {relative_path}")
    normalized_parts = [part.lower() for part in relative.parts]
    if "train" not in normalized_parts or "test" in normalized_parts:
        raise ValueError(f"Refusing non-training image path: {relative_path}")
    if label.lower() not in normalized_parts:
        raise ValueError(f"Training image path does not match label: {relative_path}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing training image for {image_id}: {path}")
    return path


def _make_overlay(
    original: Image.Image,
    configuration: ROIConfiguration,
) -> Image.Image:
    overlay = original.convert("RGB")
    draw = ImageDraw.Draw(overlay)
    ellipse = configuration.ellipse
    width, height = original.size
    bounds = (
        (ellipse.center_x - ellipse.radius_x) * (width - 1),
        (ellipse.center_y - ellipse.radius_y) * (height - 1),
        (ellipse.center_x + ellipse.radius_x) * (width - 1),
        (ellipse.center_y + ellipse.radius_y) * (height - 1),
    )
    draw.ellipse(bounds, outline=(0, 0, 0), width=3)
    draw.ellipse(bounds, outline=_OVERLAY_COLOR, width=2)
    return overlay


def _make_individual_comparison(
    *,
    image_id: str,
    label: str,
    partition: str,
    original: Image.Image,
    overlay: Image.Image,
    configuration: ROIConfiguration,
) -> Image.Image:
    scale = _PANEL_SCALE
    original_panel = original.resize(
        (original.width * scale, original.height * scale),
        Image.Resampling.NEAREST,
    ).convert("RGB")
    overlay_panel = overlay.resize(
        (overlay.width * scale, overlay.height * scale),
        Image.Resampling.NEAREST,
    )
    gap = 24
    margin = 24
    header_height = 56
    label_height = 34
    panel_width, panel_height = original_panel.size
    canvas = Image.new(
        "RGB",
        (
            margin * 2 + panel_width * 2 + gap,
            margin * 2 + header_height + label_height + panel_height + 88,
        ),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=18)
    detail = _configuration_caption(configuration)
    draw.text(
        (margin, margin),
        f"Image ID: {image_id}  |  label: {label}  |  partition: {partition}",
        fill=(0, 0, 0),
        font=font,
    )
    draw.text(
        (margin, margin + 25),
        detail,
        fill=(0, 0, 0),
        font=ImageFont.load_default(size=15),
    )
    panel_y = margin + header_height + label_height
    draw.text(
        (margin, margin + header_height),
        "Original image - no ROI",
        fill=(0, 0, 0),
        font=font,
    )
    draw.text(
        (margin + panel_width + gap, margin + header_height),
        "Narrow Candidate 1 overlay",
        fill=(0, 0, 0),
        font=font,
    )
    canvas.paste(original_panel, (margin, panel_y))
    canvas.paste(overlay_panel, (margin + panel_width + gap, panel_y))
    coverage = _geometry_summary(configuration)["image_coverage_percent"]
    draw.text(
        (margin, panel_y + panel_height + 12),
        f"ROI pixel coverage: {coverage:.2f}%",
        fill=(0, 0, 0),
        font=font,
    )
    return canvas


def _write_contact_sheet(
    path: Path,
    rows: list[dict[str, str]],
    originals: dict[str, Image.Image],
    configuration: ROIConfiguration,
    label: str,
) -> None:
    if len(rows) != 20:
        raise ValueError(f"Expected 20 {label} images for contact sheet")
    columns = 2
    scale = _SHEET_PANEL_SCALE
    source_width = configuration.image_width
    source_height = configuration.image_height
    panel_width = source_width * scale
    panel_height = source_height * scale
    card_padding = 16
    header_height = 25
    panel_label_height = 22
    panel_gap = 12
    card_width = card_padding * 2 + panel_width * 2 + panel_gap
    card_height = card_padding * 2 + header_height + panel_label_height + panel_height
    card_gap_x = 18
    card_gap_y = 16
    margin = 20
    title_height = 42
    row_count = (len(rows) + columns - 1) // columns
    canvas = Image.new(
        "RGB",
        (
            margin * 2 + columns * card_width + (columns - 1) * card_gap_x,
            title_height
            + margin
            + row_count * card_height
            + (row_count - 1) * card_gap_y,
        ),
        (238, 238, 238),
    )
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.load_default(size=20)
    label_font = ImageFont.load_default(size=16)
    coverage = cast(
        float,
        _geometry_summary(configuration)["image_coverage_percent"],
    )
    draw.text(
        (margin, 12),
        (
            f"Final human review - {label} label - train only - "
            f"center=(0.50, 0.58), radii=(0.28, 0.32), "
            f"128x128, ROI={coverage:.2f}%"
        ),
        fill=(0, 0, 0),
        font=title_font,
    )
    for index, row in enumerate(rows):
        card_column = index % columns
        card_row = index // columns
        left = margin + card_column * (card_width + card_gap_x)
        top = title_height + margin + card_row * (card_height + card_gap_y)
        image_id = row["image_id"]
        original = originals[image_id]
        overlay = _make_overlay(original, configuration)
        original_panel = original.resize(
            (panel_width, panel_height),
            Image.Resampling.NEAREST,
        ).convert("RGB")
        overlay_panel = overlay.resize(
            (panel_width, panel_height),
            Image.Resampling.NEAREST,
        )
        draw.text(
            (left + card_padding, top + 2),
            f"Image ID: {image_id}",
            fill=(0, 0, 0),
            font=label_font,
        )
        panel_top = top + card_padding + header_height
        draw.text(
            (left + card_padding, panel_top),
            "Original - no ROI",
            fill=(0, 0, 0),
            font=ImageFont.load_default(size=14),
        )
        overlay_left = left + card_padding + panel_width + panel_gap
        draw.text(
            (overlay_left, panel_top),
            "Narrow Candidate 1 overlay",
            fill=(0, 0, 0),
            font=ImageFont.load_default(size=14),
        )
        panel_top += panel_label_height
        canvas.paste(original_panel, (left + card_padding, panel_top))
        canvas.paste(overlay_panel, (overlay_left, panel_top))
    _save_png_no_overwrite(path, canvas)


def _geometry_summary(configuration: ROIConfiguration) -> dict[str, object]:
    ellipse = configuration.ellipse
    mask = create_ellipse_mask(
        configuration.image_height,
        configuration.image_width,
        ellipse,
    )
    points = mask.nonzero(as_tuple=False)
    y_min, x_min = (int(value) for value in points.min(dim=0).values.tolist())
    y_max, x_max = (int(value) for value in points.max(dim=0).values.tolist())
    denominator_x = max(configuration.image_width - 1, 1)
    denominator_y = max(configuration.image_height - 1, 1)
    pixel_area = int(mask.sum().item())
    total_pixels = configuration.image_width * configuration.image_height
    return {
        "candidate_name": "Narrow Candidate 1",
        "status": configuration.status,
        "approval_status": configuration.approval_status,
        "configuration_sha256": configuration.configuration_sha256,
        "image_dimensions": {
            "width": configuration.image_width,
            "height": configuration.image_height,
        },
        "coordinate_convention": "x/(width-1), y/(height-1)",
        "center_normalized": {
            "x": ellipse.center_x,
            "y": ellipse.center_y,
        },
        "center_pixel": {
            "x": ellipse.center_x * denominator_x,
            "y": ellipse.center_y * denominator_y,
        },
        "radii_normalized": {
            "horizontal": ellipse.radius_x,
            "vertical": ellipse.radius_y,
        },
        "radii_pixel": {
            "horizontal": ellipse.radius_x * denominator_x,
            "vertical": ellipse.radius_y * denominator_y,
        },
        "bounding_box_pixel_inclusive": {
            "x_min": x_min,
            "y_min": y_min,
            "x_max": x_max,
            "y_max": y_max,
        },
        "pixel_area": pixel_area,
        "image_pixel_count": total_pixels,
        "image_coverage_percent": 100.0 * pixel_area / total_pixels,
        "area_convention": "Count of included pixel centers in rasterized ellipse.",
    }


def _configuration_caption(configuration: ROIConfiguration) -> str:
    coverage = cast(float, _geometry_summary(configuration)["image_coverage_percent"])
    return (
        "center=(0.50, 0.58), radii=(0.28, 0.32), 128x128, "
        f"covered={coverage:.2f}%, status=PROVISIONAL"
    )


def _safe_stem(image_id: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", image_id).strip("._-")
    if not stem:
        raise ValueError("Image identifier cannot produce a safe filename")
    return stem


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_no_overwrite(path: Path, payload: dict[str, object]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _save_png_no_overwrite(path: Path, image: Image.Image) -> None:
    with path.open("xb") as stream:
        image.save(stream, format="PNG")
