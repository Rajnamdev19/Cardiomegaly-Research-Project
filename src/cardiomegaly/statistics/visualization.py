"""Publication-oriented plots for already-computed statistical analyses."""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from cardiomegaly.evaluation.predictions import PredictionRecord
from cardiomegaly.explainability.roi import ROIConfiguration
from cardiomegaly.statistics.analysis import (
    CARGroupComparison,
    CARRecord,
    StatisticalAnalysisResults,
    mann_whitney_car_comparisons,
    validate_car_prediction_alignment,
)

_SIZE = (1800, 1100)


@dataclass(frozen=True)
class StatisticalFigureOutputs:
    """Figure paths and explicit run state for each statistical visualization."""

    figures: dict[str, Path]
    status: dict[str, str]


def write_statistical_figures(
    *,
    results: StatisticalAnalysisResults | None,
    output_directory: Path,
    roi_configuration: ROIConfiguration | None = None,
    car_comparisons: tuple[CARGroupComparison, ...] = (),
    car_records: tuple[CARRecord, ...] = (),
    car_status_override: str | None = None,
    car_reason_override: str | None = None,
) -> StatisticalFigureOutputs:
    """Render confidence intervals and paired tests without imputing results."""
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    figures: dict[str, Path] = {}
    statuses: dict[str, str] = {}

    intervals = () if results is None else results.bootstrap_intervals
    status = "NOT_RUN" if not intervals else "COMPLETED"
    figures["bootstrap"] = _write_interval_figure(
        output / "bootstrap_confidence_intervals.png",
        "Bootstrap confidence intervals",
        [
            (
                f"{item.experiment} / {item.metric}",
                item.estimate,
                item.lower,
                item.upper,
            )
            for item in intervals
        ],
        status=status,
        note="95% percentile bootstrap intervals; estimates shown only when computed.",
    )
    statuses["bootstrap"] = status

    differences = () if results is None else results.paired_auc_differences
    status = "NOT_RUN" if not differences else "COMPLETED"
    figures["paired_auc"] = _write_interval_figure(
        output / "paired_auc_differences.png",
        "Paired AUC differences",
        [
            (
                f"{item.condition}: {item.model_a} - {item.model_b}",
                item.auc_difference_a_minus_b,
                item.auc_lower,
                item.auc_upper,
            )
            for item in differences
        ],
        status=status,
        note="Paired case-bootstrap 95% intervals; signed differences are A minus B.",
        domain=(-1.0, 1.0),
    )
    statuses["paired_auc"] = status

    tests: list[tuple[str, float | None, bool | None]] = []
    if results is not None:
        tests.extend(
            (
                f"DeLong {row.condition}: {row.model_a} vs {row.model_b}",
                row.corrected_p_value,
                row.significant,
            )
            for row in results.delong_comparisons
        )
        tests.extend(
            (
                f"McNemar {row.condition}: {row.model_a} vs {row.model_b}",
                row.corrected_p_value,
                row.significant,
            )
            for row in results.mcnemar_comparisons
        )
    status = "NOT_RUN" if not tests else "COMPLETED"
    figures["paired_tests"] = _write_pvalue_figure(
        output / "paired_test_comparisons.png",
        tests,
        status=status,
    )
    statuses["delong"] = (
        "NOT_RUN" if results is None or not results.delong_comparisons else "COMPLETED"
    )
    statuses["mcnemar"] = (
        "NOT_RUN" if results is None or not results.mcnemar_comparisons else "COMPLETED"
    )

    car_status, car_reason, verified_car_comparisons = _car_gate(
        roi_configuration,
        results,
        car_records,
        car_comparisons,
    )
    if car_status_override is not None:
        if car_status_override not in {
            "NOT_RUN",
            "BLOCKED",
            "COMPLETED",
            "SYNTHETIC_TEST_ONLY",
        }:
            raise ValueError(
                f"Unsupported CAR visualization status: {car_status_override}"
            )
        synthetic_status = (
            car_status_override == "SYNTHETIC_TEST_ONLY" and car_status == "COMPLETED"
        )
        if (
            car_status_override != car_status
            and car_status_override != "BLOCKED"
            and not synthetic_status
        ):
            raise ValueError(
                "CAR visualization cannot weaken its verified authorization gate"
            )
        if car_reason_override is not None and car_status_override != "BLOCKED":
            if car_reason_override != car_reason:
                raise ValueError(
                    "CAR visualization reason cannot override its verified gate"
                )
        if car_reason_override is not None:
            car_reason = car_reason_override
        if car_status_override in {"BLOCKED", "SYNTHETIC_TEST_ONLY"}:
            car_status = car_status_override
    if car_status in {"COMPLETED", "SYNTHETIC_TEST_ONLY"}:
        if car_status == "SYNTHETIC_TEST_ONLY":
            car_reason = f"SYNTHETIC_TEST_ONLY; {car_reason}"
        figures["car"] = _write_car_figure(
            output / "car_group_comparisons.png",
            verified_car_comparisons,
            car_reason,
        )
    else:
        figures["car"] = _write_status_figure(
            output / "car_group_comparisons.png",
            "CAR comparisons",
            car_status,
            car_reason,
        )
    statuses["car"] = car_status
    return StatisticalFigureOutputs(figures=figures, status=statuses)


def write_validation_car_figures(
    *,
    car_records: Sequence[CARRecord],
    no_flip_comparisons: tuple[CARGroupComparison, ...],
    output_directory: Path,
) -> dict[str, Path]:
    """Render six-condition CAR distributions and planned no-flip contrasts."""
    if not car_records:
        raise ValueError("Validation CAR records must not be empty")
    expected_conditions = {
        (architecture, augmentation)
        for architecture in ("resnet18", "efficientnet_b0", "mobilenet_v2")
        for augmentation in ("no_flip", "horizontal_flip")
    }
    observed_conditions = {
        (record.architecture, record.augmentation) for record in car_records
    }
    if observed_conditions != expected_conditions:
        raise ValueError("Validation CAR figures require all six conditions")
    if len(no_flip_comparisons) != 6:
        raise ValueError("Validation CAR figure requires all six planned contrasts")
    if any(
        record.partition != "validation" or record.roi_status != "FROZEN"
        for record in car_records
    ):
        raise ValueError("Validation CAR figures require frozen validation records")
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    distribution_path = output / "car_condition_distributions.png"
    contrast_path = output / "car_no_flip_planned_contrasts.png"
    augmentation_path = output / "car_augmentation_descriptive_differences.png"
    _write_car_condition_distribution_figure(
        distribution_path,
        car_records,
    )
    _write_car_figure(
        contrast_path,
        no_flip_comparisons,
        "Prespecified no-flip contrasts, applied to validation data; "
        "selection-affected and exploratory.",
    )
    _write_augmentation_car_difference_figure(
        augmentation_path,
        car_records,
    )
    return {
        "condition_distributions": distribution_path,
        "no_flip_planned_contrasts": contrast_path,
        "augmentation_descriptive_differences": augmentation_path,
    }


def _car_gate(
    roi: ROIConfiguration | None,
    results: StatisticalAnalysisResults | None,
    records: tuple[CARRecord, ...],
    comparisons: tuple[CARGroupComparison, ...],
) -> tuple[str, str, tuple[CARGroupComparison, ...]]:
    if roi is None:
        return (
            "BLOCKED",
            "ROI configuration is unavailable; CAR is an exploratory attention proxy.",
            (),
        )
    if roi.status != "FROZEN" or not roi.approval_status:
        return (
            "BLOCKED",
            "ROI is not human-approved and frozen; CAR is an exploratory "
            "attention proxy.",
            (),
        )
    if results is None:
        return (
            "BLOCKED",
            "Authorized prediction artifacts are unavailable; CAR is an "
            "exploratory attention proxy.",
            (),
        )
    if not records:
        if comparisons:
            return (
                "BLOCKED",
                "Raw CAR records are required to verify prediction alignment; "
                "CAR is an exploratory attention proxy.",
                (),
            )
        return (
            "NOT_RUN",
            "No CAR comparisons were computed; CAR is an exploratory attention proxy.",
            (),
        )
    expected_architectures = {"resnet18", "efficientnet_b0", "mobilenet_v2"}
    if {record.architecture for record in records} != expected_architectures:
        return (
            "BLOCKED",
            "CAR records must cover all three architectures; CAR is an "
            "exploratory attention proxy.",
            (),
        )

    authorized_experiments: dict[str, tuple[str, str]] = {}
    predictions: dict[str, tuple[PredictionRecord, ...]] = {}
    for architecture in sorted(expected_architectures):
        metadata = next(
            (
                row
                for row in results.input_metadata
                if row.get("architecture") == architecture
                and row.get("augmentation") == "no_flip"
            ),
            None,
        )
        if metadata is None:
            return (
                "BLOCKED",
                "Authorized no-flip predictions are unavailable; CAR is an "
                "exploratory attention proxy.",
                (),
            )
        experiment_id = str(metadata["experiment_id"])
        checkpoint_hash = str(metadata["checkpoint_sha256"])
        authorized_experiments[architecture] = (experiment_id, checkpoint_hash)
        architecture_records = tuple(
            record for record in records if record.architecture == architecture
        )
        predictions[architecture] = results.prediction_records[(architecture, False)]
        validate_car_prediction_alignment(
            architecture_records,
            predictions[architecture],
            experiment_id=experiment_id,
            checkpoint_sha256=checkpoint_hash,
            roi_configuration_sha256=roi.configuration_sha256,
        )
    verified = mann_whitney_car_comparisons(
        records,
        prediction_records=predictions,
        authorized_experiments=authorized_experiments,
        roi_configuration_sha256=roi.configuration_sha256,
        roi_status=roi.status,
    )
    if comparisons and comparisons != verified:
        raise ValueError("CAR comparisons do not match verified CAR records")
    return (
        "COMPLETED",
        "CAR is an exploratory attention proxy, not clinical evidence.",
        verified,
    )


def _write_interval_figure(
    path: Path,
    title: str,
    rows: list[tuple[str, float, float | None, float | None]],
    *,
    status: str,
    note: str,
    domain: tuple[float, float] = (0.0, 1.0),
) -> Path:
    top, step = 150, 48
    axis_y = top + len(rows) * step + 10 if rows else 990
    image, draw, font, small = _canvas(
        title,
        height=max(_SIZE[1], axis_y + 90),
    )
    if not rows:
        draw.text((100, 180), status, fill="#7C2D12", font=font)
        draw.text(
            (100, 250),
            "No statistical estimates available.",
            fill="#374151",
            font=small,
        )
    else:
        minimum, maximum = domain
        left, right = 820, 1660
        for index, (label, estimate, lower, upper) in enumerate(rows):
            y = top + index * step
            draw.text((35, y - 10), label[:72], fill="#1F2937", font=small)
            if lower is None or upper is None:
                draw.text((left, y - 10), "CI unavailable", fill="#6B7280", font=small)
                continue
            if not minimum <= lower <= estimate <= upper <= maximum:
                raise ValueError("Statistical interval values are invalid for the plot")
            x_low = left + (lower - minimum) / (maximum - minimum) * (right - left)
            x_estimate = left + (estimate - minimum) / (maximum - minimum) * (
                right - left
            )
            x_high = left + (upper - minimum) / (maximum - minimum) * (right - left)
            draw.line((x_low, y, x_high, y), fill="#2563EB", width=4)
            draw.ellipse((x_estimate - 7, y - 7, x_estimate + 7, y + 7), fill="#B91C1C")
        _draw_axis(draw, left, right, axis_y, domain, small)
    draw.text(
        (
            35,
            axis_y + 40,
        ),
        note,
        fill="#374151",
        font=small,
    )
    _save_png(image, path)
    return path


def _write_pvalue_figure(
    path: Path,
    rows: list[tuple[str, float | None, bool | None]],
    *,
    status: str,
) -> Path:
    top, step = 150, 48
    axis_y = top + len(rows) * step + 10 if rows else 990
    image, draw, font, small = _canvas(
        "Paired DeLong and McNemar comparisons",
        height=max(_SIZE[1], axis_y + 90),
    )
    if not rows:
        draw.text((100, 180), status, fill="#7C2D12", font=font)
        draw.text(
            (100, 250),
            "No paired comparison results available.",
            fill="#374151",
            font=small,
        )
    else:
        left, right = 720, 1550
        for index, (label, p_value, significant) in enumerate(rows):
            y = top + index * step
            draw.text((35, y - 10), label[:60], fill="#1F2937", font=small)
            if p_value is None:
                draw.text(
                    (left, y - 10), "p-value unavailable", fill="#6B7280", font=small
                )
                continue
            if not 0 <= p_value <= 1:
                raise ValueError("Paired comparison p-values must be within [0, 1]")
            x = left + p_value * (right - left)
            color = "#B91C1C" if significant else "#2563EB"
            draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=color)
            draw.text(
                (right + 12, y - 10), f"{p_value:.4g}", fill="#1F2937", font=small
            )
        _draw_axis(draw, left, right, axis_y, (0.0, 1.0), small)
        draw.text(
            (left, axis_y + 40),
            "Corrected p-value; red indicates significance under the recorded "
            "correction.",
            fill="#374151",
            font=small,
        )
    _save_png(image, path)
    return path


def _write_car_figure(
    path: Path,
    rows: tuple[CARGroupComparison, ...],
    note: str,
) -> Path:
    image, draw, font, small = _canvas("Cardiac Attention Ratio comparisons")
    available = [
        row
        for row in rows
        if row.available and row.median_a is not None and row.median_b is not None
    ]
    if not available:
        draw.text(
            (100, 180), "No available CAR comparisons.", fill="#7C2D12", font=font
        )
    else:
        for index, row in enumerate(available[:16]):
            y = 150 + index * 48
            draw.text(
                (35, y - 10),
                f"{row.architecture} {row.contrast}: {row.group_a} / {row.group_b}",
                fill="#1F2937",
                font=small,
            )
            for offset, median, lower, upper, color in (
                (0, row.median_a, row.q1_a, row.q3_a, "#2563EB"),
                (1, row.median_b, row.q1_b, row.q3_b, "#E76F51"),
            ):
                if median is not None:
                    point_y = y + offset * 16
                    x = 850 + median * 700
                    if lower is not None and upper is not None:
                        draw.line(
                            (850 + lower * 700, point_y, 850 + upper * 700, point_y),
                            fill=color,
                            width=3,
                        )
                    draw.ellipse(
                        (x - 7, point_y - 7, x + 7, point_y + 7),
                        fill=color,
                    )
        _draw_axis(draw, 850, 1550, 980, (0.0, 1.0), small)
        draw.text(
            (35, 1010),
            "Blue: group A; orange: group B; bars show Q1-Q3.",
            fill="#374151",
            font=small,
        )
        draw.text(
            (850, 1040),
            "Cardiac Attention Ratio (0-1)",
            fill="#374151",
            font=small,
        )
    draw.text((35, 1060), note, fill="#7C2D12", font=small)
    _save_png(image, path)
    return path


def _write_car_condition_distribution_figure(
    path: Path,
    records: Sequence[CARRecord],
) -> Path:
    architectures = (
        ("resnet18", "ResNet18"),
        ("efficientnet_b0", "EfficientNet-B0"),
        ("mobilenet_v2", "MobileNetV2"),
    )
    conditions = (
        ("no_flip", "No flip", "#2563EB"),
        ("horizontal_flip", "Horizontal flip", "#E76F51"),
    )
    image, draw, font, small = _canvas(
        "Validation CAR distributions across six frozen experiment conditions",
        height=800,
    )
    grouped = {
        (architecture, augmentation): sorted(
            record.car
            for record in records
            if record.architecture == architecture
            and record.augmentation == augmentation
        )
        for architecture, _ in architectures
        for augmentation, _, _ in conditions
    }
    left, right = 700, 1560
    top, step = 190, 86
    row_order = [
        (architecture, architecture_label, augmentation, condition_label, color)
        for architecture, architecture_label in architectures
        for augmentation, condition_label, color in conditions
    ]
    for row_index, (
        architecture,
        architecture_label,
        augmentation,
        condition_label,
        color,
    ) in enumerate(row_order):
        values = grouped[(architecture, augmentation)]
        if not values:
            raise ValueError(
                f"No validation CAR values for {architecture}/{augmentation}"
            )
        q1, median, q3 = (
            _linear_quantile(values, 0.25),
            statistics.median(values),
            _linear_quantile(values, 0.75),
        )
        y = top + row_index * step
        draw.text(
            (35, y - 14),
            f"{architecture_label} / {condition_label} (n={len(values)})",
            fill="#1F2937",
            font=small,
        )
        x_min = left + values[0] * (right - left)
        x_max = left + values[-1] * (right - left)
        x_q1 = left + q1 * (right - left)
        x_median = left + median * (right - left)
        x_q3 = left + q3 * (right - left)
        draw.line((x_min, y, x_max, y), fill=color, width=3)
        draw.line((x_min, y - 9, x_min, y + 9), fill=color, width=3)
        draw.line((x_max, y - 9, x_max, y + 9), fill=color, width=3)
        draw.rectangle((x_q1, y - 16, x_q3, y + 16), outline=color, width=3)
        draw.line((x_median, y - 16, x_median, y + 16), fill="#111827", width=4)
    _draw_axis(draw, left, right, 730, (0.0, 1.0), small)
    draw.text(
        (35, 766),
        "Boxes show Q1–Q3; center lines show medians; whiskers show observed "
        "minimum–maximum.",
        fill="#374151",
        font=small,
    )
    _save_png(image, path)
    return path


def _linear_quantile(values: Sequence[float], probability: float) -> float:
    if not values or not 0 <= probability <= 1:
        raise ValueError("Quantiles require values and a probability in [0, 1]")
    position = probability * (len(values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    fraction = position - lower
    return values[lower] * (1 - fraction) + values[upper] * fraction


def _write_augmentation_car_difference_figure(
    path: Path,
    records: Sequence[CARRecord],
) -> Path:
    architectures = (
        ("resnet18", "ResNet18"),
        ("efficientnet_b0", "EfficientNet-B0"),
        ("mobilenet_v2", "MobileNetV2"),
    )
    image, draw, font, small = _canvas(
        "Descriptive CAR mean differences: horizontal flip minus no flip",
        height=600,
    )
    left, right, top, step = 550, 1580, 220, 110
    for index, (architecture, label) in enumerate(architectures):
        no_flip = [
            record.car
            for record in records
            if record.architecture == architecture and record.augmentation == "no_flip"
        ]
        horizontal_flip = [
            record.car
            for record in records
            if record.architecture == architecture
            and record.augmentation == "horizontal_flip"
        ]
        if not no_flip or not horizontal_flip:
            raise ValueError(
                f"CAR augmentation conditions are incomplete for {architecture}"
            )
        difference = statistics.mean(horizontal_flip) - statistics.mean(no_flip)
        y = top + index * step
        draw.text(
            (35, y - 14),
            (
                f"{label}: mean difference={difference:+.4f} "
                f"(n={len(no_flip)} per condition)"
            ),
            fill="#1F2937",
            font=small,
        )
        x = left + (difference + 1) * (right - left) / 2
        draw.line((left, y, right, y), fill="#D1D5DB", width=2)
        draw.ellipse((x - 9, y - 9, x + 9, y + 9), fill="#E76F51")
    _draw_axis(draw, left, right, 540, (-1.0, 1.0), small)
    zero_x = (left + right) / 2
    draw.line((zero_x, top - 35, zero_x, top + 2 * step + 35), fill="#6B7280", width=2)
    draw.text(
        (35, 572),
        "Mean difference only; descriptive, with no inferential augmentation test.",
        fill="#374151",
        font=small,
    )
    _save_png(image, path)
    return path


def _write_status_figure(
    path: Path,
    title: str,
    status: str,
    reason: str,
) -> Path:
    image, draw, font, small = _canvas(title)
    draw.text((100, 180), status, fill="#7C2D12", font=font)
    draw.text((100, 250), reason, fill="#374151", font=small)
    _save_png(image, path)
    return path


def _canvas(
    title: str,
    *,
    height: int = _SIZE[1],
) -> tuple[Image.Image, ImageDraw.ImageDraw, Any, Any]:
    image = Image.new("RGB", (_SIZE[0], height), "white")
    draw = ImageDraw.Draw(image)
    return image, draw, _font(32), _font(19)


def _draw_axis(
    draw: ImageDraw.ImageDraw,
    left: int,
    right: int,
    y: int,
    domain: tuple[float, float],
    font: Any,
) -> None:
    draw.line((left, y, right, y), fill="#374151", width=2)
    for tick in range(6):
        x = left + tick * (right - left) / 5
        value = domain[0] + tick * (domain[1] - domain[0]) / 5
        draw.line((x, y - 8, x, y + 8), fill="#374151", width=2)
        draw.text((x - 18, y + 12), f"{value:.2f}", fill="#374151", font=font)


def _font(size: int) -> Any:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _save_png(image: Image.Image, path: Path) -> None:
    try:
        with path.open("xb") as stream:
            image.save(stream, format="PNG", dpi=(300, 300))
    except FileExistsError:
        raise FileExistsError(
            f"Refusing to overwrite statistical figure: {path}"
        ) from None
