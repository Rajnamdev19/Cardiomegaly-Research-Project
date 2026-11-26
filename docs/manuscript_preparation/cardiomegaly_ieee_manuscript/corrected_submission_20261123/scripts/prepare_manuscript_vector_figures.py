import xml.etree.ElementTree as ET
from pathlib import Path

from reportlab.graphics import renderPDF
from svglib.svglib import svg2rlg

PACKAGE_DIR = Path(__file__).resolve().parents[1]
SOURCE_DIR = PACKAGE_DIR / "figures" / "source"
FIGURE_DIR = PACKAGE_DIR / "figures"
SVG_NS = "http://www.w3.org/2000/svg"


def tag(name: str) -> str:
    return f"{{{SVG_NS}}}{name}"


CONDITION_LABELS = (
    "resnet18 / no_flip",
    "resnet18 / horizontal_flip",
    "efficientnet_b0 / no_flip",
    "efficientnet_b0 / horizontal_flip",
    "mobilenet_v2 / no_flip",
    "mobilenet_v2 / horizontal_flip",
)


def move_legend(
    source_name: str,
    output_name: str,
    baseline_y: int,
    row_step: int,
    line_x: tuple[int, int],
    text_x: int,
    font_size: int,
) -> None:
    source_path = SOURCE_DIR / source_name
    output_path = FIGURE_DIR / output_name
    tree = ET.parse(source_path)
    root = tree.getroot()

    polylines_before = [
        tuple(sorted(element.attrib.items())) for element in root.iter(tag("polyline"))
    ]
    parents = {child: parent for parent in root.iter() for child in parent}
    labels = {}
    for element in root.iter(tag("text")):
        content = "".join(element.itertext()).strip()
        for label in CONDITION_LABELS:
            if content.startswith(label):
                labels[label] = element
                break
    if len(labels) != len(CONDITION_LABELS):
        raise ValueError(
            f"Expected six legend labels in {source_path}; found {len(labels)}"
        )

    for index, label in enumerate(CONDITION_LABELS):
        text_element = labels[label]
        parent = parents[text_element]
        siblings = list(parent)
        text_index = siblings.index(text_element)
        line_element = next(
            (
                element
                for element in reversed(siblings[:text_index])
                if element.tag == tag("line")
            ),
            None,
        )
        if line_element is None:
            raise ValueError(
                f"Could not locate legend swatch for {label} in {source_path}"
            )

        y = baseline_y + index * row_step
        text_element.set("x", str(text_x))
        text_element.set("y", str(y))
        text_element.set("font-size", str(font_size))
        line_element.set("x1", str(line_x[0]))
        line_element.set("x2", str(line_x[1]))
        line_element.set("y1", str(y - 5))
        line_element.set("y2", str(y - 5))

    polylines_after = [
        tuple(sorted(element.attrib.items())) for element in root.iter(tag("polyline"))
    ]
    if polylines_before != polylines_after:
        raise ValueError(
            f"Plot curves changed while laying out the legend in {source_path}"
        )

    tree.write(output_path, encoding="utf-8", xml_declaration=True)
    drawing = svg2rlg(str(output_path))
    if drawing is None:
        raise ValueError(f"Could not render SVG source {output_path}")
    renderPDF.drawToFile(drawing, str(output_path.with_suffix(".pdf")))
    print(f"Created {output_path} and {output_path.with_suffix('.pdf')}")


def main() -> None:
    move_legend(
        "stage13_roc_curves.svg",
        "stage13_roc_curves.svg",
        baseline_y=410,
        row_step=40,
        line_x=(1070, 1105),
        text_x=1120,
        font_size=18,
    )
    move_legend(
        "stage13_calibration_reliability.svg",
        "stage13_calibration_reliability.svg",
        baseline_y=430,
        row_step=32,
        line_x=(1060, 1090),
        text_x=1105,
        font_size=18,
    )


if __name__ == "__main__":
    main()
