from pathlib import Path

from PIL import Image, ImageChops


PACKAGE_DIR = Path(__file__).resolve().parents[1]
FIGURE_DIR = PACKAGE_DIR / "figures"
MARGIN = 24


def crop_white_margins(source_name: str, output_name: str) -> None:
    source_path = FIGURE_DIR / source_name
    output_path = FIGURE_DIR / output_name
    image = Image.open(source_path).convert("RGB")
    difference = ImageChops.difference(image, Image.new("RGB", image.size, "white"))
    bounds = difference.getbbox()
    if bounds is None:
        raise ValueError(f"No plot content found in {source_path}")

    left, top, right, bottom = bounds
    crop = (
        max(0, left - MARGIN),
        max(0, top - MARGIN),
        min(image.width, right + MARGIN),
        min(image.height, bottom + MARGIN),
    )
    display_copy = image.crop(crop)
    if display_copy.size == image.size:
        raise ValueError(f"Whitespace crop did not reduce {source_path}")

    display_copy.save(output_path, dpi=image.info.get("dpi", (300, 300)))
    print(f"Created {output_path} ({image.size} -> {display_copy.size})")


def main() -> None:
    crop_white_margins(
        "car_no_flip_planned_contrasts.png",
        "car_no_flip_planned_contrasts_cropped.png",
    )
    crop_white_margins(
        "car_augmentation_descriptive_differences.png",
        "car_augmentation_descriptive_differences_cropped.png",
    )


if __name__ == "__main__":
    main()
