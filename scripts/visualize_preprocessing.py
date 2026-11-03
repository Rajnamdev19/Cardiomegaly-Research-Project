"""Save a four-panel preprocessing and augmentation comparison image."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from cardiomegaly.data.configuration import load_data_pipeline_config
from cardiomegaly.data.preprocessing import (
    build_image_transform,
    load_grayscale_rgb,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment.toml"
OUTPUT_PATH = PROJECT_ROOT / "results" / "figures" / "preprocessing"


def _tensor_to_rgb_image(
    tensor: torch.Tensor,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
) -> Image.Image:
    means = torch.tensor(mean, dtype=tensor.dtype).view(3, 1, 1)
    deviations = torch.tensor(std, dtype=tensor.dtype).view(3, 1, 1)
    pixels = ((tensor * deviations + means).clamp(0, 1) * 255).round()
    array = pixels.to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(np.asarray(array))


def create_comparison_figure(
    *,
    config_path: Path = CONFIG_PATH,
    manifest_path: Path | None = None,
    output_directory: Path = OUTPUT_PATH,
) -> Path:
    """Render one training image without changing its source file."""
    config = load_data_pipeline_config(config_path)
    selected_manifest = manifest_path or config.split_manifest_path
    with selected_manifest.open(encoding="utf-8-sig", newline="") as manifest_file:
        rows = csv.DictReader(manifest_file)
        training_row = next(
            (row for row in rows if row["final_partition"] == "train"),
            None,
        )
    if training_row is None:
        raise ValueError(
            f"No training rows found in split manifest {selected_manifest}"
        )

    image_path = (config.dataset_root / training_row["relative_path"]).resolve()
    if not image_path.is_relative_to(config.dataset_root):
        raise ValueError(f"Manifest image path escapes dataset root: {image_path}")
    rgb_image = load_grayscale_rgb(image_path, config.preprocessing.image_size)

    transform = build_image_transform(
        config.preprocessing,
        training=True,
        horizontal_flip_enabled=False,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        augmented = transform(rgb_image)
    augmented_flipped = torch.flip(augmented, dims=(2,))

    panels = [
        ("Original grayscale", rgb_image.convert("L").convert("RGB")),
        ("Three-channel replication", rgb_image),
        (
            "Training augmentation (flip off)",
            _tensor_to_rgb_image(
                augmented, config.preprocessing.mean, config.preprocessing.std
            ),
        ),
        (
            "Training augmentation + flip",
            _tensor_to_rgb_image(
                augmented_flipped,
                config.preprocessing.mean,
                config.preprocessing.std,
            ),
        ),
    ]

    panel_width, image_height, canvas_height = 160, 144, 196
    canvas = Image.new(
        "RGB",
        (panel_width * len(panels), canvas_height),
        color="white",
    )
    draw = ImageDraw.Draw(canvas)
    captions = (
        "Original\ngrayscale",
        "Three-channel\nreplication",
        "Augmentation;\nflip disabled",
        "Augmentation;\nflip applied",
    )
    for index, (_caption, image) in enumerate(panels):
        x_offset = index * panel_width
        canvas.paste(image, (x_offset + 16, 8))
        draw.multiline_text((x_offset + 4, image_height), captions[index], fill="black")
    draw.text(
        (4, image_height + 38),
        "Illustrative applied flip; training probability remains configured at "
        f"{config.preprocessing.horizontal_flip_probability:g}.",
        fill="black",
    )

    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / "preprocessing_comparison.png"
    canvas.save(output_path, format="PNG")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-directory", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    output_path = create_comparison_figure(
        config_path=args.config,
        manifest_path=args.manifest,
        output_directory=args.output_directory,
    )
    print(f"Preprocessing comparison: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
