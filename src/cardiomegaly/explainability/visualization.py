"""Dependency-light Grad-CAM map and overlay image output."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor

from cardiomegaly.explainability.gradcam import GradCAMResult

_ARCHITECTURES = ("resnet18", "efficientnet_b0", "mobilenet_v2")
_ERROR_GROUPS = ("TP", "TN", "FP", "FN")
_PANEL_SIZE = (256, 256)


@dataclass(frozen=True)
class ExplainabilityFigureOutputs:
    """Contact sheets and the source images actually used to render them."""

    figures: dict[str, Path]
    source_images: dict[str, dict[str, dict[str, Path]]]


def create_explainability_contact_sheets(
    *,
    metadata_paths: Mapping[str, Path],
    output_directory: Path,
) -> dict[str, Path]:
    """Render deterministic, architecture-specific validation examples."""
    return create_explainability_contact_sheets_with_sources(
        metadata_paths=metadata_paths,
        output_directory=output_directory,
    ).figures


def create_explainability_contact_sheets_with_sources(
    *,
    metadata_paths: Mapping[str, Path],
    output_directory: Path,
) -> ExplainabilityFigureOutputs:
    """Render contact sheets and return paths for the selected source images."""
    if set(metadata_paths) != set(_ARCHITECTURES):
        raise ValueError("Cross-architecture figures require all three architectures")
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    records_by_architecture = {
        architecture: _read_explanation_records(
            metadata_paths[architecture],
            expected_architecture=architecture,
        )
        for architecture in _ARCHITECTURES
    }
    paths: dict[str, Path] = {}
    source_images: dict[str, dict[str, dict[str, Path]]] = {}
    for group in _ERROR_GROUPS:
        selected = _select_group_records(records_by_architecture, group)
        if not any(record is not None for record in selected.values()):
            continue
        panels: list[
            tuple[str, str | None, str | None, tuple[Image.Image, ...] | None]
        ] = []
        group_sources: dict[str, dict[str, Path]] = {}
        for architecture in _ARCHITECTURES:
            record = selected[architecture]
            if record is None:
                panels.append((architecture, None, None, None))
                continue
            panels.append(
                (
                    architecture,
                    record["image_id"],
                    record["explained_class"],
                    tuple(
                        _open_rgb(record[field])
                        for field in ("original_path", "heatmap_path", "overlay_path")
                    ),
                )
            )
            group_sources[architecture] = {
                kind: Path(record[f"{kind}_path"])
                for kind in ("original", "heatmap", "overlay")
            }
        destination = output / f"{group.lower()}_cross_architecture.png"
        if destination.exists():
            raise FileExistsError(
                f"Refusing to overwrite explainability figure: {destination}"
            )
        _save_explainability_sheet(destination, group, panels)
        paths[group] = destination
        source_images[group] = group_sources
    return ExplainabilityFigureOutputs(paths, source_images)


def _select_group_records(
    records_by_architecture: dict[str, dict[str, dict[str, str]]],
    group: str,
) -> dict[str, dict[str, str] | None]:
    candidates = {
        architecture: sorted(
            image_id
            for image_id, record in records_by_architecture[architecture].items()
            if record["prediction_group"] == group
        )
        for architecture in _ARCHITECTURES
    }
    image_ids = sorted({image_id for ids in candidates.values() for image_id in ids})
    shared_preferred_id = min(
        image_ids,
        key=lambda image_id: (
            -sum(image_id in ids for ids in candidates.values()),
            image_id,
        ),
        default=None,
    )
    selected: dict[str, dict[str, str] | None] = {}
    for architecture in _ARCHITECTURES:
        architecture_ids = candidates[architecture]
        image_id = (
            shared_preferred_id
            if shared_preferred_id in architecture_ids
            else architecture_ids[0]
            if architecture_ids
            else None
        )
        selected[architecture] = (
            None
            if image_id is None
            else records_by_architecture[architecture][image_id]
        )
    return selected


def _read_explanation_records(
    path: Path,
    *,
    expected_architecture: str,
) -> dict[str, dict[str, str]]:
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read Grad-CAM metadata {source}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"Grad-CAM metadata must be a JSON object: {source}")
    if payload.get("partition") != "validation":
        raise ValueError("Cross-architecture Grad-CAM figures require validation data")
    raw_records = payload.get("records")
    if not isinstance(raw_records, list):
        raise ValueError(f"Grad-CAM metadata has no records list: {source}")
    records: dict[str, dict[str, str]] = {}
    for raw in raw_records:
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid Grad-CAM record in {source}")
        raw_image_id = raw.get("image_id")
        image_id = str(raw_image_id) if isinstance(raw_image_id, str) else ""
        architecture = str(raw.get("architecture", ""))
        group = str(raw.get("prediction_group", ""))
        if (
            not image_id
            or architecture not in _ARCHITECTURES
            or group not in _ERROR_GROUPS
        ):
            raise ValueError(f"Invalid Grad-CAM identity or error group in {source}")
        if architecture != expected_architecture:
            raise ValueError(f"Grad-CAM architecture mismatch in {source}")
        if image_id in records:
            raise ValueError(f"Duplicate Grad-CAM image ID {image_id!r} in {source}")
        explained_class = raw.get("explained_class")
        if (
            not isinstance(explained_class, int)
            or isinstance(explained_class, bool)
            or explained_class not in (0, 1)
        ):
            raise ValueError("Grad-CAM explained class must be binary")
        truth, predicted = raw.get("true_label"), raw.get("predicted_label")
        if (
            type(truth) is not int
            or type(predicted) is not int
            or truth not in (0, 1)
            or predicted not in (0, 1)
        ):
            raise ValueError("Grad-CAM labels must be binary")
        expected_group = (
            "TP"
            if truth == predicted == 1
            else "TN"
            if truth == predicted == 0
            else "FP"
            if truth == 0
            else "FN"
        )
        if group != expected_group:
            raise ValueError("Grad-CAM prediction group conflicts with its labels")
        for field in ("original_path", "heatmap_path", "overlay_path"):
            path_value = raw.get(field)
            if not isinstance(path_value, str) or not path_value:
                raise ValueError(f"Grad-CAM {field} must be a non-empty path")
            image_path = Path(path_value)
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing Grad-CAM {field}: {image_path}")
        records[image_id] = {
            "image_id": image_id,
            "architecture": architecture,
            "prediction_group": group,
            "explained_class": str(explained_class),
            "original_path": str(raw["original_path"]),
            "heatmap_path": str(raw["heatmap_path"]),
            "overlay_path": str(raw["overlay_path"]),
        }
    return records


def _open_rgb(path: str) -> Image.Image:
    with Image.open(path) as source:
        return source.convert("RGB").resize(_PANEL_SIZE)


def _save_explainability_sheet(
    destination: Path,
    group: str,
    panels: list[tuple[str, str | None, str | None, tuple[Image.Image, ...] | None]],
) -> None:
    width = 3 * (_PANEL_SIZE[0] + 24) + 32
    height = len(panels) * (_PANEL_SIZE[1] + 82) + 120
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    font: Any
    small_font: Any
    try:
        font = ImageFont.truetype("arial.ttf", 22)
        small_font = ImageFont.truetype("arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
        small_font = ImageFont.load_default()
    draw.text(
        (20, 16),
        f"{group} validation examples (shared image where available)",
        fill="black",
        font=font,
    )
    for row_index, (
        architecture,
        image_id,
        explained_class,
        images,
    ) in enumerate(panels):
        x_start = 16
        y_start = 62 + row_index * (_PANEL_SIZE[1] + 82)
        draw.text(
            (x_start, y_start),
            (
                f"{architecture} — image {image_id} — target class {explained_class}"
                if images is not None
                else f"{architecture} — no {group} validation example available"
            ),
            fill="black",
            font=font,
        )
        if images is None:
            continue
        for column_index, (label, image) in enumerate(
            (
                ("Original X-ray", images[0]),
                ("Grad-CAM heatmap", images[1]),
                ("Overlay", images[2]),
            )
        ):
            x = x_start + column_index * (_PANEL_SIZE[0] + 24)
            y = y_start + 30
            sheet.paste(image, (x, y))
            draw.text((x, y + _PANEL_SIZE[1] + 5), label, fill="black", font=small_font)
    with destination.open("xb") as stream:
        sheet.save(stream, format="PNG", dpi=(300, 300))


def save_gradcam_visualizations(
    *,
    original_grayscale: Image.Image,
    result: GradCAMResult,
    output_root: Path,
    filename_stem: str,
    overlay_alpha: float = 0.4,
) -> dict[str, Path]:
    """Save raw/normalized arrays, original image, heatmap, and overlay."""
    if not 0 <= overlay_alpha <= 1:
        raise ValueError("overlay_alpha must be between 0 and 1")
    if original_grayscale.mode != "L":
        raise ValueError("original image must be grayscale")
    expected_size = (result.normalized_map.shape[1], result.normalized_map.shape[0])
    if original_grayscale.size != expected_size:
        raise ValueError("original image and Grad-CAM dimensions must match")
    stem = _safe_stem(filename_stem)
    root = Path(output_root)
    directories = {
        "raw": root / "gradcam" / "raw",
        "normalized": root / "gradcam" / "normalized",
        "original": root / "gradcam" / "original",
        "overlays": root / "gradcam" / "overlays",
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)

    raw_path = directories["raw"] / f"{stem}.npy"
    normalized_array_path = directories["normalized"] / f"{stem}.npy"
    heatmap_path = directories["normalized"] / f"{stem}.png"
    original_path = directories["original"] / f"{stem}.png"
    overlay_path = directories["overlays"] / f"{stem}.png"
    raw_array = result.raw_map.detach().cpu().numpy()
    normalized = result.normalized_map.detach().cpu().numpy()
    _save_numpy_no_overwrite(raw_path, raw_array)
    _save_numpy_no_overwrite(normalized_array_path, normalized)

    heatmap = colorize_heatmap(result.normalized_map)
    _save_image_no_overwrite(heatmap, heatmap_path)
    _save_image_no_overwrite(original_grayscale.copy(), original_path)
    overlay = Image.blend(
        original_grayscale.convert("RGB"),
        heatmap,
        overlay_alpha,
    )
    _save_image_no_overwrite(overlay, overlay_path)
    return {
        "raw_map": raw_path,
        "normalized_map": normalized_array_path,
        "heatmap": heatmap_path,
        "original": original_path,
        "overlay": overlay_path,
    }


def colorize_heatmap(normalized_map: Tensor) -> Image.Image:
    """Apply one fixed blue-cyan-yellow-red map to a normalized 2D tensor."""
    if normalized_map.ndim != 2 or normalized_map.numel() == 0:
        raise ValueError("normalized_map must be a non-empty 2D tensor")
    if not torch.isfinite(normalized_map).all() or torch.any(
        (normalized_map < 0) | (normalized_map > 1)
    ):
        raise ValueError("normalized_map must be finite and within [0, 1]")
    values = normalized_map.detach().cpu().numpy().astype(np.float32, copy=False)
    red = np.clip(1.5 - np.abs(4 * values - 3), 0, 1)
    green = np.clip(1.5 - np.abs(4 * values - 2), 0, 1)
    blue = np.clip(1.5 - np.abs(4 * values - 1), 0, 1)
    rgb = np.stack((red, green, blue), axis=-1)
    return Image.fromarray(np.round(rgb * 255).astype(np.uint8), mode="RGB")


def _safe_stem(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    if not cleaned:
        raise ValueError("filename_stem must contain a safe character")
    return cleaned


def _save_numpy_no_overwrite(path: Path, values: np.ndarray) -> None:
    try:
        with path.open("xb") as stream:
            np.save(stream, values, allow_pickle=False)
    except FileExistsError:
        raise FileExistsError(f"Refusing to overwrite Grad-CAM map: {path}") from None


def _save_image_no_overwrite(image: Image.Image, path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite Grad-CAM image: {path}")
    image.save(path, format="PNG")
