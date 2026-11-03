"""Dependency-light Grad-CAM map and overlay image output."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from cardiomegaly.explainability.gradcam import GradCAMResult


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
