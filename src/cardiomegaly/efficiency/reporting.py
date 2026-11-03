"""Machine-readable efficiency tables, reports, and dependency-free PNG plots."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from cardiomegaly.efficiency.profiling import (
    ComplexityProfile,
    InferenceLatency,
    ModelSizeProfile,
    ParameterProfile,
)
from cardiomegaly.efficiency.training_time import ExperimentTrainingTime
from cardiomegaly.evaluation.comparison import ComparisonRow

_FIGURE_SIZE = (1800, 1200)
_FIGURE_DPI = (300, 300)
TradeoffPoint = tuple[str, float | None, float | None]


@dataclass(frozen=True)
class EfficiencyTradeoffPoints:
    """Matched source observations selected for the efficiency scatter plots."""

    roc_auc_parameters: tuple[TradeoffPoint, ...]
    f1_p95_latency: tuple[TradeoffPoint, ...]
    model_size_latency: tuple[TradeoffPoint, ...]
    parameters_latency: tuple[TradeoffPoint, ...]


def select_efficiency_tradeoff_points(
    *,
    architecture_profiles: Sequence[tuple[ParameterProfile, ComplexityProfile]],
    model_sizes: Sequence[ModelSizeProfile],
    cpu_latencies: Sequence[InferenceLatency],
    diagnostic_rows: Sequence[ComparisonRow],
) -> EfficiencyTradeoffPoints:
    """Select plot observations using architecture and experiment identity."""
    parameters = {
        profile.architecture: profile.total_parameters
        for profile, _ in architecture_profiles
    }
    cpu_by_experiment = {
        (latency.architecture, latency.experiment_id): latency
        for latency in cpu_latencies
        if latency.experiment_id is not None
    }
    cpu_by_architecture = {
        latency.architecture: latency
        for latency in cpu_latencies
        if latency.experiment_id is None
    }
    size_by_condition = {
        (size.architecture, size.horizontal_flip_enabled): size
        for size in model_sizes
        if size.horizontal_flip_enabled is not None
    }

    roc_auc_points = tuple(
        (
            f"{row.architecture}/{row.augmentation}",
            float(parameters[row.architecture]),
            row.roc_auc,
        )
        for row in diagnostic_rows
        if row.roc_auc is not None and row.architecture in parameters
    )
    f1_points: list[TradeoffPoint] = []
    for row in diagnostic_rows:
        size = size_by_condition.get(
            (row.architecture, row.augmentation == "horizontal_flip")
        )
        latency = (
            cpu_by_experiment.get((row.architecture, size.experiment_id))
            if size is not None and size.experiment_id is not None
            else cpu_by_architecture.get(row.architecture)
        )
        if row.f1 is not None and latency is not None:
            f1_points.append(
                (
                    f"{row.architecture}/{row.augmentation}",
                    latency.p95_milliseconds,
                    row.f1,
                )
            )

    size_points: list[TradeoffPoint] = []
    for size in model_sizes:
        latency = (
            cpu_by_experiment.get((size.architecture, size.experiment_id))
            if size.experiment_id is not None
            else cpu_by_architecture.get(size.architecture)
        )
        if latency is not None:
            size_points.append(
                (
                    str(size.experiment_id or size.architecture),
                    float(size.serialized_weights_bytes),
                    latency.p95_milliseconds,
                )
            )
    parameter_latency_points = tuple(
        (
            latency.architecture,
            float(parameters[latency.architecture]),
            latency.p95_milliseconds,
        )
        for latency in cpu_latencies
        if latency.architecture in parameters
    )
    return EfficiencyTradeoffPoints(
        roc_auc_parameters=roc_auc_points,
        f1_p95_latency=tuple(f1_points),
        model_size_latency=tuple(size_points),
        parameters_latency=parameter_latency_points,
    )


def write_efficiency_outputs(
    *,
    architecture_profiles: list[tuple[ParameterProfile, ComplexityProfile]],
    model_sizes: list[ModelSizeProfile],
    cpu_latencies: list[InferenceLatency],
    gpu_latencies: list[InferenceLatency],
    training_times: list[ExperimentTrainingTime],
    metadata: dict[str, Any],
    results_root: Path = Path("results"),
    diagnostic_rows: list[ComparisonRow] | None = None,
) -> dict[str, Path]:
    """Write all Milestone 8 output paths, preserving absent values as null."""
    root = Path(results_root)
    efficiency_dir = root / "efficiency"
    report_dir = root / "reports"
    figure_dir = root / "figures" / "efficiency"
    efficiency_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    architecture_rows = [
        {
            **asdict(parameters),
            "macs": complexity.macs,
            "flops": complexity.flops,
            "partial_macs": complexity.partial_macs,
            "complete_within_conv2d_linear_scope": complexity.is_complete,
            "unsupported_operators": list(complexity.unsupported_operators),
            "excluded_operators": list(complexity.excluded_operators),
            "profiling_tool": complexity.tool_name,
            "profiling_tool_version": complexity.tool_version,
            "input_shape": list(complexity.input_shape),
            "counting_convention": complexity.counting_convention,
        }
        for parameters, complexity in architecture_profiles
    ]
    size_rows = [asdict(size) for size in model_sizes]
    cpu_rows = [asdict(latency) for latency in cpu_latencies]
    gpu_rows = [asdict(latency) for latency in gpu_latencies]
    training_rows = [asdict(record) for record in training_times]
    paths = {
        "architecture_complexity": efficiency_dir / "architecture_complexity.csv",
        "model_size": efficiency_dir / "model_size.csv",
        "latency_cpu": efficiency_dir / "latency_cpu.csv",
        "latency_gpu": efficiency_dir / "latency_gpu.csv",
        "training_time": efficiency_dir / "training_time.csv",
        "benchmark_metadata": efficiency_dir / "benchmark_metadata.json",
        "efficiency_summary": efficiency_dir / "efficiency_summary.json",
        "efficiency_report_json": report_dir / "efficiency_report.json",
        "efficiency_report_markdown": report_dir / "efficiency_report.md",
        "parameters_figure": figure_dir / "parameters_comparison.png",
        "macs_flops_figure": figure_dir / "macs_flops_comparison.png",
        "latency_figure": figure_dir / "latency_comparison.png",
        "model_size_figure": figure_dir / "model_size_comparison.png",
        "training_time_figure": figure_dir / "training_time_comparison.png",
        "roc_auc_parameters_figure": figure_dir / "roc_auc_vs_parameters.png",
        "f1_p95_latency_figure": figure_dir / "f1_vs_p95_latency.png",
        "model_size_latency_figure": figure_dir / "model_size_vs_latency.png",
        "parameters_latency_figure": figure_dir / "parameters_vs_latency.png",
        "pareto_frontier_figure": figure_dir / "roc_auc_parameter_pareto.png",
    }

    _write_csv(
        paths["architecture_complexity"],
        architecture_rows,
        (
            "architecture",
            "total_parameters",
            "trainable_parameters",
            "frozen_parameters",
            "phase1_trainable_parameters",
            "phase2_trainable_parameters",
            "experiment_id",
            "checkpoint_sha256",
            "macs",
            "flops",
            "partial_macs",
            "complete_within_conv2d_linear_scope",
            "unsupported_operators",
            "excluded_operators",
            "profiling_tool",
            "profiling_tool_version",
            "input_shape",
            "counting_convention",
        ),
    )
    _write_csv(
        paths["model_size"],
        size_rows,
        tuple(field.name for field in fields(ModelSizeProfile)),
    )
    latency_columns = tuple(field.name for field in fields(InferenceLatency))
    _write_csv(paths["latency_cpu"], cpu_rows, latency_columns)
    _write_csv(paths["latency_gpu"], gpu_rows, latency_columns)
    _write_csv(
        paths["training_time"],
        training_rows,
        tuple(field.name for field in fields(ExperimentTrainingTime)),
    )

    report = {
        "schema_version": 1,
        "research_benchmark_performed": bool(
            metadata.get("research_benchmark_performed", False)
        ),
        "architecture_complexity": architecture_rows,
        "model_size": size_rows,
        "cpu_latency": cpu_rows,
        "gpu_latency": gpu_rows,
        "training_time": training_rows,
        "architecture_comparison": _architecture_comparison(architecture_rows),
        "cpu_latency_comparison": _latency_comparison(cpu_rows),
        "gpu_latency_comparison": _latency_comparison(gpu_rows),
        "metadata": metadata,
        "limitations": _limitations(
            architecture_rows,
            cpu_rows,
            gpu_rows,
            training_rows,
        ),
    }
    _write_json(paths["benchmark_metadata"], metadata)
    _write_json(paths["efficiency_summary"], report)
    _write_json(paths["efficiency_report_json"], report)
    paths["efficiency_report_markdown"].write_text(
        _markdown_report(report),
        encoding="utf-8",
        newline="\n",
    )

    architecture_labels = [row["architecture"] for row in architecture_rows]
    _draw_chart(
        paths["parameters_figure"],
        "Model parameter counts",
        architecture_labels,
        [
            ("Total", [row["total_parameters"] for row in architecture_rows]),
            (
                "Phase 1 trainable",
                [row["phase1_trainable_parameters"] for row in architecture_rows],
            ),
            (
                "Phase 2 trainable",
                [row["phase2_trainable_parameters"] for row in architecture_rows],
            ),
        ],
        "Parameters",
    )
    _draw_chart(
        paths["macs_flops_figure"],
        "Forward-pass MACs and scoped FLOPs",
        architecture_labels,
        [
            ("MACs", [row["macs"] for row in architecture_rows]),
            ("FLOPs (2 per MAC)", [row["flops"] for row in architecture_rows]),
        ],
        "Operations",
    )
    latency_labels = [
        f"{row['architecture']} ({row['device']})" for row in cpu_rows + gpu_rows
    ]
    latency_values = [row["mean_milliseconds"] for row in cpu_rows + gpu_rows]
    _draw_chart(
        paths["latency_figure"],
        "Batch-one inference latency",
        latency_labels,
        [("Mean latency", latency_values)],
        "Milliseconds",
    )
    _draw_chart(
        paths["model_size_figure"],
        "Serialized model weight size",
        [_size_label(row) for row in size_rows],
        [
            (
                "Serialized weights",
                [row["serialized_weights_bytes"] for row in size_rows],
            ),
            (
                "Full checkpoint",
                [row["checkpoint_file_bytes"] for row in size_rows],
            ),
        ],
        "Bytes",
    )
    _draw_chart(
        paths["training_time_figure"],
        "Recorded training duration",
        [_training_label(row) for row in training_rows],
        [
            ("Phase 1", [row["phase1_total_seconds"] for row in training_rows]),
            ("Phase 2", [row["phase2_total_seconds"] for row in training_rows]),
            ("Overall", [row["overall_total_seconds"] for row in training_rows]),
        ],
        "Seconds",
    )
    tradeoff_paths = write_efficiency_tradeoff_figures(
        architecture_profiles=architecture_profiles,
        model_sizes=model_sizes,
        cpu_latencies=cpu_latencies,
        training_times=training_times,
        diagnostic_rows=diagnostic_rows or [],
        output_directory=figure_dir,
    )
    paths.update(tradeoff_paths)
    return paths


def write_efficiency_tradeoff_figures(
    *,
    architecture_profiles: list[tuple[ParameterProfile, ComplexityProfile]],
    model_sizes: list[ModelSizeProfile],
    cpu_latencies: list[InferenceLatency],
    training_times: list[ExperimentTrainingTime],
    diagnostic_rows: list[ComparisonRow],
    output_directory: Path,
) -> dict[str, Path]:
    """Plot separate efficiency/diagnostic trade-offs without composite scores."""
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "roc_auc_parameters_figure": directory / "roc_auc_vs_parameters.png",
        "f1_p95_latency_figure": directory / "f1_vs_p95_latency.png",
        "model_size_latency_figure": directory / "model_size_vs_latency.png",
        "parameters_latency_figure": directory / "parameters_vs_latency.png",
        "pareto_frontier_figure": directory / "roc_auc_parameter_pareto.png",
    }

    tradeoff_points = select_efficiency_tradeoff_points(
        architecture_profiles=architecture_profiles,
        model_sizes=model_sizes,
        cpu_latencies=cpu_latencies,
        diagnostic_rows=diagnostic_rows,
    )

    _draw_scatter_chart(
        paths["roc_auc_parameters_figure"],
        "ROC-AUC versus parameter count",
        tradeoff_points.roc_auc_parameters,
        x_label="Parameters (structural model count)",
        y_label="ROC-AUC (0-1)",
        maximize_y=True,
        minimize_x=True,
    )
    _draw_scatter_chart(
        paths["f1_p95_latency_figure"],
        "F1 versus P95 CPU inference latency",
        tradeoff_points.f1_p95_latency,
        x_label="P95 latency (milliseconds, measured)",
        y_label="F1 (0-1)",
    )
    _draw_scatter_chart(
        paths["model_size_latency_figure"],
        "Serialized model size versus P95 CPU inference latency",
        tradeoff_points.model_size_latency,
        x_label="Serialized weights (bytes, measured)",
        y_label="P95 latency (milliseconds, measured)",
    )
    _draw_scatter_chart(
        paths["parameters_latency_figure"],
        "Parameter count versus P95 CPU inference latency",
        tradeoff_points.parameters_latency,
        x_label="Parameters (structural model count)",
        y_label="P95 latency (milliseconds, measured)",
    )
    _draw_scatter_chart(
        paths["pareto_frontier_figure"],
        "ROC-AUC / parameter-count Pareto frontier",
        tradeoff_points.roc_auc_parameters,
        x_label="Parameters (structural model count)",
        y_label="ROC-AUC (0-1)",
        maximize_y=True,
        minimize_x=True,
        pareto=True,
    )
    return paths


def _write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: tuple[str, ...],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, separators=(",", ":"))
                    if isinstance(value, (list, dict, tuple))
                    else value
                    for key, value in row.items()
                }
            )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _limitations(
    architecture_rows: list[dict[str, Any]],
    cpu_rows: list[dict[str, Any]],
    gpu_rows: list[dict[str, Any]],
    training_rows: list[dict[str, Any]],
) -> list[str]:
    limitations = []
    if not architecture_rows:
        limitations.append("No architecture complexity profiles were supplied.")
    if any(not row["complete_within_conv2d_linear_scope"] for row in architecture_rows):
        limitations.append(
            "At least one MAC/FLOP result is incomplete; only partial MACs are "
            "reported for those architectures."
        )
    if not cpu_rows:
        limitations.append("No CPU latency benchmark was run.")
    if not gpu_rows:
        limitations.append("No GPU latency benchmark was run.")
    if not training_rows or any(
        row["overall_total_seconds"] is None for row in training_rows
    ):
        limitations.append(
            "Training duration is unavailable for one or more experiment conditions."
        )
    return limitations


def _architecture_comparison(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"status": "not_measured", "mismatches": []}
    expected_shape = rows[0]["input_shape"]
    expected_convention = rows[0]["counting_convention"]
    mismatches = []
    for row in rows[1:]:
        if row["input_shape"] != expected_shape:
            mismatches.append("input_shape")
        if row["counting_convention"] != expected_convention:
            mismatches.append("counting_convention")
        if row["profiling_tool"] != rows[0]["profiling_tool"]:
            mismatches.append("profiling_tool")
        if row["profiling_tool_version"] != rows[0]["profiling_tool_version"]:
            mismatches.append("profiling_tool_version")
    mismatches = sorted(set(mismatches))
    return {
        "status": "matched" if not mismatches else "mismatched",
        "mismatches": mismatches,
    }


def _latency_comparison(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"status": "not_measured", "mismatches": []}
    fields = (
        "device",
        "input_shape",
        "dtype",
        "warmup_iterations",
        "repetitions",
        "cpu_thread_count",
        "p95_interpolation",
    )
    mismatches = sorted(
        field
        for field in fields
        if any(row[field] != rows[0][field] for row in rows[1:])
    )
    return {
        "status": "matched" if not mismatches else "mismatched",
        "mismatches": mismatches,
    }


def _markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Computational efficiency report",
        "",
        f"Research benchmark performed: **{report['research_benchmark_performed']}**",
        "",
        "Missing values indicate measurements that were not available; they are "
        "not estimated.",
        "",
        "## Architecture complexity",
        "",
        "Counting scope: **Conv2d + Linear arithmetic only.**",
        "",
        "Counting convention: **1 MAC = 2 FLOPs** (one multiply and one "
        "accumulation add). Scoped FLOPs are **not whole-network FLOP totals**.",
        "",
        "MAC/FLOP totals are exact only when the result is complete within the "
        "declared scope. Partial MAC counts are diagnostic and are not presented "
        "as exact totals.",
        "",
        "| Architecture | Input shape | MACs | Scoped FLOPs | Partial MACs "
        "| Complete within Conv2d + Linear scope | Profiling tool (version) "
        "| Unsupported operators | Intentionally excluded operators |",
        "|---|---|---:|---:|---:|:---:|---|---|---|",
    ]
    for row in report["architecture_complexity"]:
        lines.append(
            "| {architecture} | {input_shape} | {macs} | {flops} "
            "| {partial_macs} | {complete} | {tool} | {unsupported} "
            "| {excluded} |".format(
                architecture=_markdown_cell(row["architecture"]),
                input_shape=_markdown_cell(
                    "x".join(str(dimension) for dimension in row["input_shape"])
                ),
                macs=_markdown_cell(_display_optional_count(row["macs"])),
                flops=_markdown_cell(_display_optional_count(row["flops"])),
                partial_macs=_markdown_cell(
                    _display_optional_count(
                        row["partial_macs"]
                        if not row["complete_within_conv2d_linear_scope"]
                        else None
                    )
                ),
                complete=(
                    "Yes" if row["complete_within_conv2d_linear_scope"] else "No"
                ),
                tool=_markdown_cell(
                    f"{row['profiling_tool']} {row['profiling_tool_version']}"
                ),
                unsupported=_markdown_cell(
                    _display_operators(row["unsupported_operators"])
                ),
                excluded=_markdown_cell(_display_operators(row["excluded_operators"])),
            )
        )
    lines.extend(
        [
            "",
            "## Inference latency",
            "",
            "| Architecture | Device | Mean ms | Sample SD ms | P95 ms "
            "| Experiment ID | Checkpoint SHA-256 |",
            "|---|---|---:|---:|---:|---|---|",
        ]
    )
    for row in report["cpu_latency"] + report["gpu_latency"]:
        lines.append(
            "| {architecture} | {device} | {mean_milliseconds} "
            "| {standard_deviation_milliseconds} | {p95_milliseconds} "
            "| {experiment_id} | {checkpoint_sha256} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Experiment checkpoint size",
            "",
            "| Experiment | Architecture | Flip | Raw tensor bytes "
            "| Serialized weights bytes | Full checkpoint bytes |",
            "|---|---|:---:|---:|---:|---:|",
        ]
    )
    for row in report["model_size"]:
        lines.append(
            "| {experiment_id} | {architecture} | {horizontal_flip_enabled} "
            "| {raw_tensor_storage_bytes} | {serialized_weights_bytes} "
            "| {checkpoint_file_bytes} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Recorded training time",
            "",
            "| Experiment | Architecture | Flip | Phase 1 s | Phase 1 mean epoch s "
            "| Phase 2 s | Phase 2 mean epoch s | Overall s "
            "| Hardware qualified |",
            "|---|---|:---:|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for row in report["training_time"]:
        lines.append(
            "| {experiment_id} | {architecture} | {horizontal_flip_enabled} "
            "| {phase1_total_seconds} | {phase1_mean_epoch_seconds} "
            "| {phase2_total_seconds} | {phase2_mean_epoch_seconds} "
            "| {overall_total_seconds} | {hardware_comparison_qualified} |".format(
                **row
            )
        )
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {item}" for item in report["limitations"])
    if not report["limitations"]:
        lines.append("- None recorded.")
    lines.append("")
    return "\n".join(lines)


def _draw_chart(
    path: Path,
    title: str,
    labels: list[str],
    series: list[tuple[str, list[int | float | None]]],
    y_label: str,
) -> None:
    image = Image.new("RGB", _FIGURE_SIZE, "white")
    draw = ImageDraw.Draw(image)
    font = _chart_font(28)
    small_font = _chart_font(20)
    draw.text((90, 45), title, fill="#172B4D", font=font)
    left, top, right, bottom = 180, 160, 1660, 930
    draw.line((left, top, left, bottom), fill="#263238", width=3)
    draw.line((left, bottom, right, bottom), fill="#263238", width=3)
    draw.text((50, top), y_label, fill="#263238", font=small_font)

    numeric = [
        float(value) for _, values in series for value in values if value is not None
    ]
    if not numeric or not labels:
        draw.text(
            (left + 30, top + 60),
            "No measurements available",
            fill="#6B7280",
            font=font,
        )
        image.save(path, format="PNG", dpi=_FIGURE_DPI)
        return

    maximum = max(numeric) or 1.0
    grid_count = 5
    for index in range(grid_count + 1):
        y = bottom - ((bottom - top) * index // grid_count)
        draw.line((left, y, right, y), fill="#E5E7EB", width=1)
        draw.text(
            (105, y - 10),
            f"{maximum * index / grid_count:.3g}",
            fill="#4B5563",
            font=small_font,
        )

    group_width = (right - left) / max(1, len(labels))
    bar_count = max(1, len(series))
    bar_width = min(90, group_width * 0.7 / bar_count)
    colors = ("#2563EB", "#E76F51", "#2A9D8F", "#8B5CF6")
    for group_index, label in enumerate(labels):
        center = left + group_width * (group_index + 0.5)
        draw.text(
            (center - 60, bottom + 18), label[:20], fill="#263238", font=small_font
        )
        for series_index, (_, values) in enumerate(series):
            value = values[group_index] if group_index < len(values) else None
            if value is None:
                continue
            height = float(value) / maximum * (bottom - top)
            x0 = (
                center
                + (series_index - (bar_count - 1) / 2) * bar_width
                - bar_width / 2
            )
            x1 = x0 + bar_width * 0.82
            y0 = bottom - height
            draw.rectangle(
                (x0, y0, x1, bottom), fill=colors[series_index % len(colors)]
            )
            draw.text(
                (x0, max(top, y0 - 24)), f"{value:.3g}", fill="#263238", font=small_font
            )
    legend_y = 1030
    for index, (name, _) in enumerate(series):
        x = left + index * 350
        draw.rectangle(
            (x, legend_y, x + 24, legend_y + 24), fill=colors[index % len(colors)]
        )
        draw.text((x + 34, legend_y - 2), name, fill="#263238", font=small_font)
    image.save(path, format="PNG", dpi=_FIGURE_DPI)


def _pareto_frontier(
    points: Sequence[tuple[str, float, float]],
    *,
    maximize_y: bool,
    minimize_x: bool,
) -> tuple[tuple[str, float, float], ...]:
    """Return observations not weakly dominated on both plotted objectives."""
    frontier = []
    for index, point in enumerate(points):
        _, x, y = point
        dominated = any(
            (other_x <= x if minimize_x else other_x >= x)
            and (other_y >= y if maximize_y else other_y <= y)
            and (other_x != x or other_y != y)
            for other_index, (_, other_x, other_y) in enumerate(points)
            if other_index != index
        )
        if not dominated:
            frontier.append(point)
    return tuple(frontier)


def _draw_scatter_chart(
    path: Path,
    title: str,
    points: Sequence[tuple[str, float | None, float | None]],
    *,
    x_label: str,
    y_label: str,
    maximize_y: bool = False,
    minimize_x: bool = False,
    pareto: bool = False,
) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite efficiency figure: {path}")
    image = Image.new("RGB", _FIGURE_SIZE, "white")
    draw = ImageDraw.Draw(image)
    title_font = _chart_font(28)
    label_font = _chart_font(18)
    draw.text((90, 45), title, fill="#172B4D", font=title_font)
    left, top, right, bottom = 220, 160, 1640, 900
    valid_points: list[tuple[str, float, float]] = []
    for label, x_value, y_value in points:
        if x_value is None or y_value is None:
            continue
        x, y = float(x_value), float(y_value)
        if not math.isfinite(x) or not math.isfinite(y) or x < 0 or y < 0:
            raise ValueError("Scatter plot values must be finite and non-negative")
        valid_points.append((label, x, y))

    draw.line((left, top, left, bottom), fill="#263238", width=3)
    draw.line((left, bottom, right, bottom), fill="#263238", width=3)
    draw.text((left, 105), y_label, fill="#263238", font=label_font)
    draw.text((left, 950), x_label, fill="#263238", font=label_font)
    if not valid_points:
        draw.text(
            (left + 30, top + 60),
            "No measurements available",
            fill="#6B7280",
            font=title_font,
        )
        _save_png_no_overwrite(image, path)
        return

    x_values = [point[1] for point in valid_points]
    y_values = [point[2] for point in valid_points]
    x_min, x_max = min(x_values), max(x_values)
    y_min, y_max = min(y_values), max(y_values)
    x_span = x_max - x_min or max(abs(x_max) * 0.1, 1.0)
    y_span = y_max - y_min or max(abs(y_max) * 0.1, 1.0)
    x_min -= x_span * 0.05
    x_max += x_span * 0.05
    y_min -= y_span * 0.05
    y_max += y_span * 0.05

    def position(x: float, y: float) -> tuple[float, float]:
        px = left + (x - x_min) / (x_max - x_min) * (right - left)
        py = bottom - (y - y_min) / (y_max - y_min) * (bottom - top)
        return px, py

    for tick in range(6):
        fraction = tick / 5
        px = left + fraction * (right - left)
        py = bottom - fraction * (bottom - top)
        draw.line((px, top, px, bottom), fill="#E5E7EB", width=1)
        draw.line((left, py, right, py), fill="#E5E7EB", width=1)
        draw.text(
            (px - 30, bottom + 12),
            f"{x_min + fraction * (x_max - x_min):.3g}",
            fill="#4B5563",
            font=label_font,
        )
        draw.text(
            (left - 75, py - 10),
            f"{y_min + fraction * (y_max - y_min):.3g}",
            fill="#4B5563",
            font=label_font,
        )

    frontier: list[tuple[float, float]] = []
    if pareto:
        frontier = [
            (x, y)
            for _, x, y in _pareto_frontier(
                valid_points,
                maximize_y=maximize_y,
                minimize_x=minimize_x,
            )
        ]
        ordered = [position(x, y) for x, y in sorted(frontier)]
        if len(ordered) > 1:
            draw.line(ordered, fill="#111827", width=4)

    colors = ("#2563EB", "#E76F51", "#2A9D8F", "#8B5CF6", "#D97706", "#0891B2")
    for index, (label, x, y) in enumerate(valid_points):
        px, py = position(x, y)
        radius = 8
        color = colors[index % len(colors)]
        draw.ellipse((px - radius, py - radius, px + radius, py + radius), fill=color)
        draw.text((px + 10, py - 12), label[:32], fill="#263238", font=label_font)
    if pareto:
        draw.text(
            (left, 1010),
            "Frontier: non-dominated observations (higher ROC-AUC, fewer parameters).",
            fill="#263238",
            font=label_font,
        )
    _save_png_no_overwrite(image, path)


def _save_png_no_overwrite(image: Image.Image, path: Path) -> None:
    with path.open("xb") as stream:
        image.save(stream, format="PNG", dpi=_FIGURE_DPI)


def _chart_font(size: int) -> Any:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _size_label(row: dict[str, Any]) -> str:
    experiment = row.get("experiment_id")
    return str(experiment or row["architecture"])


def _training_label(row: dict[str, Any]) -> str:
    experiment_id = row.get("experiment_id")
    if experiment_id:
        return str(experiment_id)
    condition = "flip" if row["horizontal_flip_enabled"] else "no_flip"
    return f"{row['architecture']}_{condition}"


def _display_optional_count(value: int | None) -> str:
    return "N/A" if value is None else str(value)


def _display_operators(operators: list[str]) -> str:
    return ", ".join(operators) if operators else "None"


def _markdown_cell(value: str) -> str:
    return value.replace("|", r"\|").replace("\n", " ")
