from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PACKAGE_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = PACKAGE_DIR / "figures" / "gradcam" / "source"
OUTPUT_PATH = PACKAGE_DIR / "figures" / "gradcam_validation_composite.png"

ARCHITECTURES = (
    ("resnet18", "ResNet18"),
    ("efficientnet_b0", "EfficientNet-B0"),
    ("mobilenet_v2", "MobileNetV2"),
)
CONDITIONS = (
    ("no_flip", "No Flip"),
    ("horizontal_flip", "Horizontal Flip"),
)
CASES = (
    (
        "false",
        "Case A",
        "Operational directory label: false (0)",
        "cardiomegaly_set/train/false/10",
    ),
    (
        "true",
        "Case B",
        "Operational directory label: true (1)",
        "cardiomegaly_set/train/true/1000",
    ),
)
PANEL_BOXES = {
    "no_flip": (504, 158, 732, 386),
    "horizontal_flip": (504, 483, 732, 711),
}

LABEL_WIDTH = 400
PANEL_SIZE = 228
HEADER_HEIGHT = 166
ROW_GAP = 24
ROW_HEIGHT = PANEL_SIZE
CANVAS_WIDTH = LABEL_WIDTH + len(ARCHITECTURES) * len(CONDITIONS) * PANEL_SIZE
CANVAS_HEIGHT = HEADER_HEIGHT + 2 * ROW_HEIGHT + ROW_GAP + 24


def load_font(
    size: int, bold: bool = False
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    filename = "arialbd.ttf" if bold else "arial.ttf"
    windows_dir = Path(__import__("os").environ.get("WINDIR", "C:/Windows"))
    candidates = (
        windows_dir / "Fonts" / filename,
        Path("/usr/share/fonts/truetype/dejavu")
        / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
    )
    for candidate in candidates:
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def main() -> None:
    canvas = Image.new("RGB", (CANVAS_WIDTH, CANVAS_HEIGHT), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(32, bold=True)
    subtitle_font = load_font(21)
    architecture_font = load_font(24, bold=True)
    condition_font = load_font(21)
    case_font = load_font(25, bold=True)
    detail_font = load_font(20)

    draw.text(
        (LABEL_WIDTH, 16),
        "Illustrative Grad-CAM heatmap overlays",
        fill="#111111",
        font=title_font,
    )
    draw.text(
        (LABEL_WIDTH, 57),
        "Two selected validation examples; each cell is an archived overlay",
        fill="#333333",
        font=subtitle_font,
    )

    column = 0
    for _, architecture_name in ARCHITECTURES:
        for _, condition_name in CONDITIONS:
            x = LABEL_WIDTH + column * PANEL_SIZE
            draw.text(
                (x + PANEL_SIZE / 2, 101),
                architecture_name,
                fill="#111111",
                font=architecture_font,
                anchor="mm",
            )
            draw.text(
                (x + PANEL_SIZE / 2, 137),
                condition_name,
                fill="#333333",
                font=condition_font,
                anchor="mm",
            )
            column += 1

    for row_index, (case_label, case_name, operational_label, image_id) in enumerate(
        CASES
    ):
        y = HEADER_HEIGHT + row_index * (ROW_HEIGHT + ROW_GAP)
        draw.text((18, y + 34), case_name, fill="#111111", font=case_font)
        draw.text((18, y + 72), operational_label, fill="#222222", font=detail_font)
        draw.text((18, y + 104), image_id, fill="#222222", font=detail_font)
        draw.text(
            (18, y + 132),
            "Final partition: validation",
            fill="#333333",
            font=detail_font,
        )

        column = 0
        for architecture_key, _ in ARCHITECTURES:
            source_path = (
                SOURCE_DIR / f"gradcam_{architecture_key}_{case_label}_validation.png"
            )
            with Image.open(source_path) as source:
                if source.size != (792, 760):
                    raise ValueError(
                        f"Unexpected archived Grad-CAM figure dimensions: {source_path}"
                    )
                for condition_key, _ in CONDITIONS:
                    panel = source.crop(PANEL_BOXES[condition_key])
                    if panel.size != (PANEL_SIZE, PANEL_SIZE):
                        raise ValueError(
                            f"Unexpected overlay panel dimensions: {source_path}"
                        )
                    x = LABEL_WIDTH + column * PANEL_SIZE
                    canvas.paste(panel, (x, y))
                    draw.rectangle(
                        (x, y, x + PANEL_SIZE - 1, y + PANEL_SIZE - 1),
                        outline="#777777",
                        width=1,
                    )
                    column += 1

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUTPUT_PATH, format="PNG", dpi=(300, 300), optimize=True)
    print(f"Created {OUTPUT_PATH} ({CANVAS_WIDTH}x{CANVAS_HEIGHT}, 300 dpi)")


if __name__ == "__main__":
    main()
