"""Dependency-free, scalable SVG figures for evaluation outputs."""

from __future__ import annotations

from collections.abc import Mapping
from html import escape
from pathlib import Path

from cardiomegaly.evaluation.comparison import ComparisonRow
from cardiomegaly.evaluation.metrics import (
    ConfusionCounts,
    CurveData,
    PrecisionRecallCurve,
)

_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")


def plot_confusion_matrix(
    matrix: ConfusionCounts,
    output_path: Path,
    *,
    title: str = "Confusion Matrix",
) -> Path:
    """Render a labeled 2x2 confusion matrix as a 1600x1200 SVG."""
    values = matrix.as_rows()
    max_value = max(max(row) for row in values) or 1
    cells: list[str] = []
    for row_index, row in enumerate(values):
        for column_index, value in enumerate(row):
            x = 440 + column_index * 330
            y = 310 + row_index * 270
            shade = int(245 - 100 * value / max_value)
            cells.append(
                f'<rect x="{x}" y="{y}" width="300" height="240" '
                f'fill="rgb({shade},{shade},{shade})" stroke="#333"/>'
                f'<text x="{x + 150}" y="{y + 140}" text-anchor="middle" '
                f'font-size="48">{value}</text>'
            )
    labels = (
        '<text x="605" y="880" text-anchor="middle">Predicted negative</text>'
        '<text x="935" y="880" text-anchor="middle">Predicted positive</text>'
        '<text x="250" y="445" text-anchor="middle">Actual negative</text>'
        '<text x="250" y="715" text-anchor="middle">Actual positive</text>'
        '<text x="800" y="1060" text-anchor="middle">Predicted label</text>'
        '<text x="90" y="580" text-anchor="middle" transform="rotate(-90 90 580)">'
        "True label</text>"
        '<text x="605" y="450" text-anchor="middle" font-size="24">TN</text>'
        '<text x="935" y="450" text-anchor="middle" font-size="24">FP</text>'
        '<text x="605" y="720" text-anchor="middle" font-size="24">FN</text>'
        '<text x="935" y="720" text-anchor="middle" font-size="24">TP</text>'
    )
    svg = _figure(
        title,
        "".join(cells) + labels,
        width=1600,
        height=1200,
        font_size=30,
    )
    return _write_svg(output_path, svg)


def plot_roc_curves(
    curves: Mapping[str, CurveData],
    output_path: Path,
    *,
    title: str = "ROC Curves",
) -> Path:
    """Render combined ROC curves, each labeled with ROC-AUC."""
    body = _chart_axes("False positive rate", "True positive rate")
    for index, (name, curve) in enumerate(curves.items()):
        color = _COLORS[index % len(_COLORS)]
        body += _polyline(curve.x, curve.y, color)
        body += _legend_item(
            name,
            f"AUC={curve.area:.3f}",
            color,
            y=830 + index * 42,
        )
    body += (
        '<line x1="230" y1="790" x2="1050" y2="230" stroke="#999" '
        'stroke-dasharray="10 10"/>'
    )
    return _write_svg(
        output_path,
        _figure(title, body, width=1600, height=1200, font_size=26),
    )


def plot_precision_recall_curves(
    curves: Mapping[str, PrecisionRecallCurve],
    output_path: Path,
    *,
    title: str = "Precision-Recall Curves",
) -> Path:
    """Render combined precision-recall curves labeled with Average Precision."""
    body = _chart_axes("Recall", "Precision")
    for index, (name, curve) in enumerate(curves.items()):
        color = _COLORS[index % len(_COLORS)]
        body += _polyline(curve.recall, curve.precision, color)
        body += _legend_item(
            name,
            f"AP={curve.average_precision:.3f}",
            color,
            y=830 + index * 42,
        )
    return _write_svg(
        output_path,
        _figure(title, body, width=1600, height=1200, font_size=26),
    )


def plot_metric_comparison(
    rows: list[ComparisonRow],
    output_path: Path,
    *,
    title: str = "Model Metric Comparison",
) -> Path:
    """Render grouped metric bars; missing experiments/metrics have no bar."""
    if len(rows) != 6:
        raise ValueError("Metric comparison requires all six experiment rows")
    metrics = (
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "roc_auc",
        "average_precision",
    )
    chart_left, chart_top, chart_width, chart_height = 230, 230, 1170, 560
    body = _axes(chart_left, chart_top, chart_width, chart_height)
    group_width = chart_width / len(metrics)
    bar_width = group_width / 8
    for metric_index, metric in enumerate(metrics):
        base_x = chart_left + metric_index * group_width
        body += (
            f'<text x="{base_x + group_width / 2:.1f}" y="835" '
            f'text-anchor="middle" font-size="19">{escape(metric)}</text>'
        )
        for row_index, row in enumerate(rows):
            value = getattr(row, metric)
            if value is None:
                continue
            x = base_x + (row_index + 0.5) * bar_width
            height = max(0.0, min(1.0, value)) * chart_height
            y = chart_top + chart_height - height
            body += (
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width - 2:.1f}" '
                f'height="{height:.1f}" fill="{_COLORS[row_index]}"/>'
            )
    for index, row in enumerate(rows):
        body += _legend_item(
            f"{row.architecture} / {row.augmentation}",
            "",
            _COLORS[index],
            y=900 + index * 36,
        )
    body += (
        '<text x="100" y="510" text-anchor="middle" '
        'transform="rotate(-90 100 510)">Score (0-1)</text>'
    )
    return _write_svg(
        output_path,
        _figure(title, body, width=1800, height=1400, font_size=24),
    )


def _figure(
    title: str,
    body: str,
    *,
    width: int,
    height: int,
    font_size: int,
) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">'
        '<rect width="100%" height="100%" fill="white"/>'
        f'<g font-family="Arial, sans-serif" font-size="{font_size}" fill="#111">'
        f'<text x="{width / 2}" y="95" text-anchor="middle" '
        f'font-size="{font_size + 12}">{escape(title)}</text>'
        f"{body}</g></svg>"
    )


def _chart_axes(x_label: str, y_label: str) -> str:
    body = _axes(230, 230, 820, 560)
    body += (
        f'<text x="640" y="875" text-anchor="middle">{escape(x_label)}</text>'
        f'<text x="100" y="510" text-anchor="middle" '
        f'transform="rotate(-90 100 510)">{escape(y_label)}</text>'
    )
    for tick in range(6):
        ratio = tick / 5
        x = 230 + ratio * 820
        y = 790 - ratio * 560
        body += (
            f'<text x="{x}" y="820" text-anchor="middle" '
            f'font-size="18">{ratio:.1f}</text>'
        )
        body += (
            f'<text x="200" y="{y + 6}" text-anchor="end" '
            f'font-size="18">{ratio:.1f}</text>'
        )
    return body


def _axes(x: int, y: int, width: int, height: int) -> str:
    return (
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" '
        'fill="none" stroke="#222"/>'
        f'<line x1="{x}" y1="{y + height}" x2="{x + width}" '
        f'y2="{y + height}" stroke="#222"/>'
        f'<line x1="{x}" y1="{y}" x2="{x}" y2="{y + height}" stroke="#222"/>'
    )


def _polyline(
    x_values: tuple[float, ...], y_values: tuple[float, ...], color: str
) -> str:
    points = " ".join(
        f"{230 + x * 820:.2f},{790 - y * 560:.2f}"
        for x, y in zip(x_values, y_values, strict=True)
    )
    return (
        f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="5"/>'
    )


def _legend_item(name: str, value: str, color: str, *, y: int) -> str:
    label = f"{name} {value}".strip()
    return (
        f'<line x1="300" y1="{y}" x2="345" y2="{y}" '
        f'stroke="{color}" stroke-width="6"/>'
        f'<text x="360" y="{y + 8}" font-size="20">{escape(label)}</text>'
    )


def _write_svg(output_path: Path, svg: str) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="\n") as output:
        output.write(svg)
    return destination
