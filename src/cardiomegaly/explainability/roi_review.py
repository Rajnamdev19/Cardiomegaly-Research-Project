"""Development-only, stratified human review artifacts for a candidate ROI."""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw

from cardiomegaly.explainability.roi import (
    ROIConfiguration,
    save_roi_configuration,
)

_REVIEW_COLUMNS = (
    "image_id",
    "relative_path",
    "directory_label",
    "final_partition",
    "sample_seed",
    "roi_status",
    "roi_configuration_sha256",
    "center_x",
    "center_y",
    "radius_x",
    "radius_y",
    "image_width",
    "image_height",
)


@dataclass(frozen=True)
class ROIReviewArtifacts:
    """Paths produced by one candidate ROI review sampling run."""

    review_manifest_path: Path
    roi_configuration_path: Path
    false_contact_sheet_path: Path
    true_contact_sheet_path: Path


def create_roi_review_artifacts(
    *,
    split_manifest_path: Path,
    dataset_root: Path,
    output_directory: Path,
    roi_configuration: ROIConfiguration,
    sample_count: int = 40,
    seed: int = 42,
) -> ROIReviewArtifacts:
    """Sample 30–50 train/validation images, never opening test image paths."""
    if roi_configuration.status != "PROVISIONAL":
        raise ValueError("ROI review must use a provisional configuration")
    if not 30 <= sample_count <= 50 or sample_count % 2:
        raise ValueError("sample_count must be an even value from 30 through 50")
    if roi_configuration.image_width <= 0 or roi_configuration.image_height <= 0:
        raise ValueError("ROI image dimensions must be positive")

    candidates = _development_candidates(Path(split_manifest_path))
    labels = sorted({str(row["directory_label"]) for row in candidates})
    if len(labels) != 2:
        raise ValueError("Development manifest must contain exactly two labels")
    per_label = sample_count // 2
    by_label = {
        label: [row for row in candidates if row["directory_label"] == label]
        for label in labels
    }
    for label, rows in by_label.items():
        if len(rows) < per_label:
            raise ValueError(
                f"Only {len(rows)} development images are available for {label!r}; "
                f"need {per_label}"
            )
    generator = random.Random(seed)
    selected = [
        row for label in labels for row in generator.sample(by_label[label], per_label)
    ]
    root = Path(dataset_root).resolve()
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    configuration_path = output / "roi_configuration.json"
    save_roi_configuration(roi_configuration, configuration_path)

    image_records: list[tuple[dict[str, str], Image.Image]] = []
    ellipse = roi_configuration.ellipse
    for row in selected:
        relative = Path(row["relative_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe development image path: {relative}")
        image_path = (root / relative).resolve()
        if not image_path.is_relative_to(root):
            raise ValueError(f"Development image path escapes dataset root: {relative}")
        if row["final_partition"] not in {"train", "validation"}:
            raise ValueError("ROI review accepts development images only")
        with Image.open(image_path) as source:
            image = source.convert("L").copy()
        expected_size = (roi_configuration.image_width, roi_configuration.image_height)
        if image.size != expected_size:
            raise ValueError(
                f"ROI review image {relative} has size {image.size}, "
                f"expected {expected_size}"
            )
        image_records.append((row, image))

    review_manifest = output / "review_manifest.csv"
    with review_manifest.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=_REVIEW_COLUMNS)
        writer.writeheader()
        for row in selected:
            writer.writerow(
                {
                    **{column: row[column] for column in _REVIEW_COLUMNS[:4]},
                    "sample_seed": seed,
                    "roi_status": roi_configuration.status,
                    "roi_configuration_sha256": (
                        roi_configuration.configuration_sha256
                    ),
                    **ellipse.to_dict(),
                    "image_width": roi_configuration.image_width,
                    "image_height": roi_configuration.image_height,
                }
            )

    contact_paths: dict[str, Path] = {}
    for label, filename in (
        ("false", "contact_sheet_false.png"),
        ("true", "contact_sheet_true.png"),
    ):
        label_images = [
            (row, image)
            for row, image in image_records
            if row["directory_label"] == label
        ]
        contact_path = output / filename
        _write_contact_sheet(
            contact_path,
            label_images,
            roi_configuration,
        )
        contact_paths[label] = contact_path

    return ROIReviewArtifacts(
        review_manifest_path=review_manifest,
        roi_configuration_path=configuration_path,
        false_contact_sheet_path=contact_paths["false"],
        true_contact_sheet_path=contact_paths["true"],
    )


def _development_candidates(manifest_path: Path) -> list[dict[str, str]]:
    try:
        with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {
                "image_id",
                "relative_path",
                "directory_label",
                "final_partition",
            }
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError("Split manifest lacks required ROI review columns")
            return [
                {key: (row.get(key) or "").strip() for key in required}
                for row in reader
                if row.get("final_partition") in {"train", "validation"}
            ]
    except OSError as error:
        raise OSError(f"Cannot read split manifest {manifest_path}: {error}") from error


def _write_contact_sheet(
    path: Path,
    records: list[tuple[dict[str, str], Image.Image]],
    configuration: ROIConfiguration,
) -> None:
    if not records:
        raise ValueError("Cannot create an empty ROI contact sheet")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite ROI contact sheet: {path}")
    columns = 5
    cell_height = configuration.image_height + 18
    rows = (len(records) + columns - 1) // columns
    sheet = Image.new(
        "RGB",
        (columns * configuration.image_width, rows * cell_height),
        "white",
    )
    ellipse = configuration.ellipse
    width = configuration.image_width
    height = configuration.image_height
    bounds = (
        round((ellipse.center_x - ellipse.radius_x) * (width - 1)),
        round((ellipse.center_y - ellipse.radius_y) * (height - 1)),
        round((ellipse.center_x + ellipse.radius_x) * (width - 1)),
        round((ellipse.center_y + ellipse.radius_y) * (height - 1)),
    )
    for index, (row, grayscale) in enumerate(records):
        column = index % columns
        row_index = index // columns
        origin = (column * width, row_index * cell_height)
        tile = grayscale.convert("RGB")
        draw = ImageDraw.Draw(tile)
        draw.ellipse(bounds, outline=(255, 0, 0), width=1)
        sheet.paste(tile, origin)
        ImageDraw.Draw(sheet).text(
            (origin[0] + 2, origin[1] + height + 2),
            f"{row['image_id']} [{row['final_partition']}]",
            fill=(0, 0, 0),
        )
    sheet.save(path, format="PNG")
