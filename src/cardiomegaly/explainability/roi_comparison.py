"""Development-only visual and geometric comparison of provisional ROIs."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from cardiomegaly.explainability.roi import (
    EllipseParameters,
    ROIConfiguration,
    create_ellipse_mask,
    save_roi_configuration,
)

_PANEL_SCALE = 2
_PANEL_LABELS = (
    "Original - no ROI",
    "Existing candidate - red",
    "Narrow candidate 1 - cyan",
    "Narrow candidate 2 - yellow",
)
_PANEL_COLORS = ((255, 64, 64), (0, 235, 255), (255, 220, 0))
_CANDIDATE_DESCRIPTIONS = {
    "existing_candidate": (
        "Baseline reviewed candidate. Its broader radii may include more "
        "surrounding thoracic regions."
    ),
    "narrow_candidate_1": (
        "Moderately narrower radii at the same center. Potentially reduces "
        "peripheral inclusion while retaining more tolerance to placement "
        "variation than the tighter option."
    ),
    "narrow_candidate_2": (
        "Most narrowly bounded option at the same center. It may reduce "
        "surrounding inclusion but is more sensitive to rotation, off-centering, "
        "and cropping."
    ),
}


@dataclass(frozen=True)
class ROIComparisonPackage:
    """Paths to a read-only-manifest-based second review package."""

    geometry_report_path: Path
    markdown_report_path: Path
    false_contact_sheet_path: Path
    true_contact_sheet_path: Path
    individual_images_directory: Path


def create_roi_comparison_package(
    *,
    review_manifest_path: Path,
    dataset_root: Path,
    output_directory: Path,
    existing_candidate: ROIConfiguration,
) -> ROIComparisonPackage:
    """Create provisional comparisons from exactly the prior 40 development IDs."""
    if existing_candidate.status != "PROVISIONAL":
        raise ValueError("ROI comparison accepts provisional candidates only")
    manifest_path = Path(review_manifest_path)
    manifest_sha256 = _file_sha256(manifest_path)
    rows = _read_review_manifest(manifest_path, existing_candidate)
    if len(rows) != 40:
        raise ValueError(f"Expected 40 existing review records, found {len(rows)}")
    label_counts = {
        label: sum(row["directory_label"] == label for row in rows)
        for label in ("false", "true")
    }
    if label_counts != {"false": 20, "true": 20}:
        raise ValueError(f"Expected 20 records per label, found {label_counts}")

    candidates = _create_candidates(existing_candidate)
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    individual_directory = output / "individual_comparisons"
    individual_directory.mkdir()
    candidate_paths: dict[str, str] = {}
    for candidate_id, configuration in candidates.items():
        path = output / f"{candidate_id}.json"
        save_roi_configuration(configuration, path)
        candidate_paths[candidate_id] = path.name

    dataset = Path(dataset_root).resolve()
    rendered: dict[str, list[tuple[dict[str, str], Image.Image]]] = {
        "false": [],
        "true": [],
    }
    for index, row in enumerate(rows, start=1):
        image = _open_development_image(
            row=row,
            dataset_root=dataset,
            configuration=existing_candidate,
        )
        comparison = _render_comparison(
            image,
            candidates,
            image_id=row["image_id"],
        )
        image_name = _safe_image_name(row["image_id"], index)
        _save_comparison(comparison, individual_directory / f"{image_name}.png")
        rendered[row["directory_label"]].append((row, comparison))

    geometry = [
        _geometry_entry(candidate_id, configuration, candidate_paths[candidate_id])
        for candidate_id, configuration in candidates.items()
    ]
    report: dict[str, object] = {
        "report_type": "development-only provisional ROI comparison",
        "source_review_manifest": str(manifest_path),
        "source_review_manifest_sha256": manifest_sha256,
        "sample_count": len(rows),
        "label_counts": label_counts,
        "partitions": sorted({row["final_partition"] for row in rows}),
        "test_records_opened": 0,
        "original_images_modified": False,
        "model_predictions_or_car_used_for_selection": False,
        "coordinate_convention": "normalized x/(width-1), y/(height-1)",
        "area_convention": (
            "Count of included pixel centers in the binary rasterized ellipse."
        ),
        "bounding_box_convention": (
            "Inclusive pixel-center coordinates; normalized bounds use "
            "x/(width-1), y/(height-1)."
        ),
        "display_convention": (
            "Original pixels are retained and displayed at 2x nearest-neighbor "
            "scale; ROI outlines are drawn only on separate comparison copies."
        ),
        "qualitative_comparison": _qualitative_comparison(),
        "candidates": geometry,
    }
    report_path = output / "geometry_comparison.json"
    _write_json_no_overwrite(report_path, report)
    markdown_path = output / "geometry_comparison.md"
    _write_markdown_no_overwrite(markdown_path, report)
    false_path = output / "contact_sheet_false.png"
    true_path = output / "contact_sheet_true.png"
    _write_contact_sheet(false_path, rendered["false"], "false")
    _write_contact_sheet(true_path, rendered["true"], "true")

    if _file_sha256(manifest_path) != manifest_sha256:
        raise RuntimeError("The source review manifest changed during comparison")
    return ROIComparisonPackage(
        geometry_report_path=report_path,
        markdown_report_path=markdown_path,
        false_contact_sheet_path=false_path,
        true_contact_sheet_path=true_path,
        individual_images_directory=individual_directory,
    )


def _read_review_manifest(
    path: Path,
    configuration: ROIConfiguration,
) -> list[dict[str, str]]:
    required = {
        "image_id",
        "relative_path",
        "directory_label",
        "final_partition",
        "roi_status",
        "roi_configuration_sha256",
    }
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError("Review manifest lacks required provenance columns")
            rows = [
                {key: (row.get(key) or "").strip() for key in required}
                for row in reader
            ]
    except OSError as error:
        raise OSError(
            f"Cannot read existing review manifest {path}: {error}"
        ) from error
    identifiers = [row["image_id"] for row in rows]
    paths = [row["relative_path"] for row in rows]
    if any(not identifier for identifier in identifiers) or len(
        set(identifiers)
    ) != len(identifiers):
        raise ValueError(
            "Review manifest image identifiers must be non-empty and unique"
        )
    if len(set(paths)) != len(paths):
        raise ValueError("Review manifest image paths must be unique")
    for row in rows:
        if row["final_partition"] not in {"train", "validation"}:
            raise ValueError(
                "The existing review manifest contains a non-development row"
            )
        if row["roi_status"] != "PROVISIONAL":
            raise ValueError("The source review manifest must remain provisional")
        if row["roi_configuration_sha256"] != configuration.configuration_sha256:
            raise ValueError(
                "Existing review manifest does not match the candidate ROI"
            )
        if row["directory_label"] not in {"false", "true"}:
            raise ValueError("Review manifest contains an unknown directory label")
    return rows


def _create_candidates(
    existing: ROIConfiguration,
) -> dict[str, ROIConfiguration]:
    ellipse = existing.ellipse
    if not (0.28 < ellipse.radius_x and 0.32 < ellipse.radius_y):
        raise ValueError(
            "The reviewed candidate must be broader than narrow candidate 1"
        )
    if not (0.24 < ellipse.radius_x and 0.28 < ellipse.radius_y):
        raise ValueError(
            "The reviewed candidate must be broader than narrow candidate 2"
        )
    geometries = (
        ("existing_candidate", ellipse),
        (
            "narrow_candidate_1",
            EllipseParameters(
                ellipse.center_x,
                ellipse.center_y,
                0.28,
                0.32,
            ),
        ),
        (
            "narrow_candidate_2",
            EllipseParameters(
                ellipse.center_x,
                ellipse.center_y,
                0.24,
                0.28,
            ),
        ),
    )
    return {
        candidate_id: ROIConfiguration(
            ellipse=candidate_ellipse,
            image_width=existing.image_width,
            image_height=existing.image_height,
            epsilon=existing.epsilon,
            status="PROVISIONAL",
        )
        for candidate_id, candidate_ellipse in geometries
    }


def _open_development_image(
    *,
    row: dict[str, str],
    dataset_root: Path,
    configuration: ROIConfiguration,
) -> Image.Image:
    relative = Path(row["relative_path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe development image path: {relative}")
    path = (dataset_root / relative).resolve()
    if not path.is_relative_to(dataset_root):
        raise ValueError(f"Development image path escapes dataset root: {relative}")
    with Image.open(path) as source:
        image = source.convert("L").copy()
    expected_size = (configuration.image_width, configuration.image_height)
    if image.size != expected_size:
        raise ValueError(
            f"Review image {relative} has size {image.size}, expected {expected_size}"
        )
    return image


def _render_comparison(
    image: Image.Image,
    candidates: dict[str, ROIConfiguration],
    *,
    image_id: str,
) -> Image.Image:
    width, height = image.size
    scaled_size = (width * _PANEL_SCALE, height * _PANEL_SCALE)
    panels = [image.convert("RGB").resize(scaled_size, Image.Resampling.NEAREST)]
    for candidate_id, color in zip(
        ("existing_candidate", "narrow_candidate_1", "narrow_candidate_2"),
        _PANEL_COLORS,
        strict=True,
    ):
        panel = image.convert("RGB").resize(scaled_size, Image.Resampling.NEAREST)
        ellipse = candidates[candidate_id].ellipse
        bounds = (
            round((ellipse.center_x - ellipse.radius_x) * (width - 1) * _PANEL_SCALE),
            round((ellipse.center_y - ellipse.radius_y) * (height - 1) * _PANEL_SCALE),
            round((ellipse.center_x + ellipse.radius_x) * (width - 1) * _PANEL_SCALE),
            round((ellipse.center_y + ellipse.radius_y) * (height - 1) * _PANEL_SCALE),
        )
        draw = ImageDraw.Draw(panel)
        draw.ellipse(bounds, outline=(0, 0, 0), width=6)
        draw.ellipse(bounds, outline=color, width=3)
        panels.append(panel)

    identity_height = 24
    label_height = 28
    margin = 12
    gap = 10
    panel_width, panel_height = scaled_size
    canvas = Image.new(
        "RGB",
        (
            margin * 2 + panel_width * len(panels) + gap * (len(panels) - 1),
            identity_height + label_height + panel_height + margin,
        ),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin + 2, 4),
        f"Image ID: {image_id}",
        fill=(0, 0, 0),
        font=ImageFont.load_default(),
    )
    x = margin
    for panel, label in zip(panels, _PANEL_LABELS, strict=True):
        draw.text(
            (x + 2, identity_height + 3),
            label,
            fill=(0, 0, 0),
            font=ImageFont.load_default(),
        )
        canvas.paste(panel, (x, identity_height + label_height))
        x += panel_width + gap
    return canvas


def _save_comparison(image: Image.Image, path: Path) -> None:
    image.save(path, format="PNG")


def _write_contact_sheet(
    path: Path,
    records: list[tuple[dict[str, str], Image.Image]],
    label: str,
) -> None:
    if len(records) != 20:
        raise ValueError(f"Expected 20 {label!r} records for contact sheet")
    panel_width, panel_height = records[0][1].size
    margin = 20
    title_height = 44
    row_gap = 12
    identifier_height = 25
    card_height = identifier_height + panel_height
    sheet = Image.new(
        "RGB",
        (
            margin * 2 + panel_width,
            title_height
            + margin
            + len(records) * card_height
            + (len(records) - 1) * row_gap,
        ),
        (238, 238, 238),
    )
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (margin, 12),
        f"Development-only second ROI review - {label} label",
        fill=(0, 0, 0),
        font=ImageFont.load_default(),
    )
    y = title_height
    for row, comparison in records:
        draw.text(
            (margin, y + 3),
            f"Image ID: {row['image_id']}  |  partition: {row['final_partition']}",
            fill=(0, 0, 0),
            font=ImageFont.load_default(),
        )
        y += identifier_height
        sheet.paste(comparison, (margin, y))
        y += panel_height + row_gap
    _write_png_no_overwrite(path, sheet)


def _geometry_entry(
    candidate_id: str,
    configuration: ROIConfiguration,
    configuration_file: str,
) -> dict[str, object]:
    ellipse = configuration.ellipse
    mask = create_ellipse_mask(
        configuration.image_height,
        configuration.image_width,
        ellipse,
    )
    locations = torch.nonzero(mask, as_tuple=False)
    if locations.numel() == 0:
        raise ValueError(f"Candidate {candidate_id} covers no pixel centers")
    y_min, x_min = (int(value) for value in locations.min(dim=0).values.tolist())
    y_max, x_max = (int(value) for value in locations.max(dim=0).values.tolist())
    width_denominator = max(configuration.image_width - 1, 1)
    height_denominator = max(configuration.image_height - 1, 1)
    pixel_area = int(mask.sum().item())
    image_area = configuration.image_width * configuration.image_height
    return {
        "candidate_id": candidate_id,
        "status": configuration.status,
        "configuration_file": configuration_file,
        "configuration_sha256": configuration.configuration_sha256,
        "center_normalized": {
            "x": ellipse.center_x,
            "y": ellipse.center_y,
        },
        "center_pixel": {
            "x": ellipse.center_x * width_denominator,
            "y": ellipse.center_y * height_denominator,
        },
        "radii_normalized": {
            "horizontal": ellipse.radius_x,
            "vertical": ellipse.radius_y,
        },
        "radii_pixel": {
            "horizontal": ellipse.radius_x * width_denominator,
            "vertical": ellipse.radius_y * height_denominator,
        },
        "bounding_box_pixel_inclusive": {
            "x_min": x_min,
            "y_min": y_min,
            "x_max": x_max,
            "y_max": y_max,
        },
        "bounding_box_normalized_inclusive": {
            "x_min": x_min / width_denominator,
            "y_min": y_min / height_denominator,
            "x_max": x_max / width_denominator,
            "y_max": y_max / height_denominator,
        },
        "pixel_area": pixel_area,
        "image_area": image_area,
        "image_coverage_percent": 100.0 * pixel_area / image_area,
        "qualitative_notes": _CANDIDATE_DESCRIPTIONS[candidate_id],
    }


def _qualitative_comparison() -> dict[str, str]:
    return {
        "central_positioning": (
            "All three candidates share the existing center; the comparison "
            "isolates radius changes and does not establish an anatomically "
            "correct center."
        ),
        "apparent_silhouette_coverage": (
            "The narrower ellipses cover less image area. Whether either "
            "captures the apparent cardiac silhouette must be judged visually "
            "across the displayed development images."
        ),
        "surrounding_lung_inclusion": (
            "Smaller radii geometrically reduce inclusion of peripheral lung "
            "and thoracic regions, but can also exclude parts of a silhouette."
        ),
        "rotation_sensitivity": (
            "All masks remain axis-aligned. Rotation of the visible anatomy "
            "relative to the image axes can reduce overlap; narrower candidates "
            "are generally less tolerant of such displacement."
        ),
        "off_centering_sensitivity": (
            "All candidates use the same fixed center. A narrower ellipse "
            "leaves less tolerance for a silhouette shifted from that center."
        ),
        "cropping_sensitivity": (
            "All coordinates are relative to the full fixed image frame. "
            "Different crops or framing can shift or truncate anatomy relative "
            "to the mask; narrowing does not correct this."
        ),
        "selection_policy": (
            "No candidate is selected automatically. No model predictions or "
            "CAR values are used. Visual review is not anatomical validation."
        ),
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_image_name(image_id: str, index: int) -> str:
    safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", image_id).strip("._-") or "image"
    return f"{index:02d}_{safe_id[:80]}"


def _write_json_no_overwrite(path: Path, payload: dict[str, object]) -> None:
    try:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except FileExistsError:
        raise FileExistsError(
            f"Refusing to overwrite ROI comparison report: {path}"
        ) from None


def _write_markdown_no_overwrite(path: Path, payload: dict[str, object]) -> None:
    candidates = payload["candidates"]
    notes = payload["qualitative_comparison"]
    if not isinstance(candidates, list) or not isinstance(notes, dict):
        raise TypeError("ROI comparison report has invalid structure")
    lines = [
        "# Second development-only cardiac ROI review",
        "",
        "All configurations are **PROVISIONAL**. This report does not select,",
        "approve, or freeze a candidate. It uses no model predictions or CAR.",
        "The visual comparison is not anatomical validation.",
        "",
        "- Source review manifest SHA-256: "
        f"`{payload['source_review_manifest_sha256']}`",
        f"- Development images: {payload['sample_count']} (20 per label)",
        "- Test records opened: 0",
        "- Original images modified: no",
        "",
        "## Rasterized geometry",
        "",
        "| Candidate | Center (normalized x, y) | "
        "Radii (normalized x, y) | Pixel area | Image covered | "
        "Pixel bounds (inclusive x, y) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise TypeError("Invalid candidate geometry entry")
        center = candidate["center_normalized"]
        radii = candidate["radii_normalized"]
        bounds = candidate["bounding_box_pixel_inclusive"]
        if not all(isinstance(item, dict) for item in (center, radii, bounds)):
            raise TypeError("Invalid candidate geometry fields")
        lines.append(
            f"| {candidate['candidate_id']} | "
            f"({center['x']:.2f}, {center['y']:.2f}) | "
            f"({radii['horizontal']:.2f}, {radii['vertical']:.2f}) | "
            f"{candidate['pixel_area']} | "
            f"{candidate['image_coverage_percent']:.2f}% | "
            f"({bounds['x_min']}, {bounds['y_min']})-"
            f"({bounds['x_max']}, {bounds['y_max']}) |"
        )
    lines.extend(
        [
            "",
            "Area is the count of included pixel centers in the binary rasterized",
            "ellipse. Bounding coordinates are inclusive pixel-center indices.",
            "",
            "## Qualitative comparison and limitations",
            "",
        ]
    )
    for topic, note in notes.items():
        lines.append(f"- **{topic.replace('_', ' ').capitalize()}:** {note}")
    lines.extend(
        [
            "",
            "The image panels are enlarged with nearest-neighbor display only;",
            "source 128x128 image content is unchanged. ROI outlines appear only",
            "on comparison copies. Review the original and overlays together.",
            "",
        ]
    )
    try:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write("\n".join(lines))
    except FileExistsError:
        raise FileExistsError(
            f"Refusing to overwrite ROI comparison report: {path}"
        ) from None


def _write_png_no_overwrite(path: Path, image: Image.Image) -> None:
    try:
        with path.open("xb") as stream:
            image.save(stream, format="PNG")
    except FileExistsError:
        raise FileExistsError(
            f"Refusing to overwrite ROI comparison image: {path}"
        ) from None
