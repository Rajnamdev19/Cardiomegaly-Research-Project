"""Reproducible, authorization-aware publication report assembly."""

from __future__ import annotations

import hashlib
import json
import shutil
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import torch

from cardiomegaly.evaluation.comparison import (
    ARCHITECTURES,
    ComparisonRow,
    comparison_table,
    export_comparison_csv,
)
from cardiomegaly.evaluation.metrics import (
    CurveData,
    PrecisionRecallCurve,
    calculate_metrics,
    precision_recall_curve_data,
    roc_curve_data,
)
from cardiomegaly.evaluation.visualization import (
    plot_confusion_matrix,
    plot_metric_comparison,
    plot_precision_recall_curves,
    plot_roc_curves,
)
from cardiomegaly.explainability.roi import (
    ROIConfiguration,
    load_configured_roi,
    load_roi_configuration,
)
from cardiomegaly.explainability.visualization import (
    create_explainability_contact_sheets_with_sources,
)
from cardiomegaly.statistics.analysis import (
    CARGroupComparison,
    CARRecord,
    StatisticalAnalysisResults,
    mann_whitney_car_comparisons,
    read_car_csv,
    validate_car_prediction_alignment,
    write_statistical_outputs,
)
from cardiomegaly.statistics.visualization import write_statistical_figures

_CONDITIONS = (False, True)
_EFFICIENCY_FIGURES = (
    "parameters_comparison.png",
    "macs_flops_comparison.png",
    "latency_comparison.png",
    "model_size_comparison.png",
    "training_time_comparison.png",
    "roc_auc_vs_parameters.png",
    "f1_vs_p95_latency.png",
    "model_size_vs_latency.png",
    "parameters_vs_latency.png",
    "roc_auc_parameter_pareto.png",
)


def generate_research_report(
    *,
    output_directory: Path,
    config_path: Path = Path("configs/experiment.toml"),
    statistical_results: StatisticalAnalysisResults | None = None,
    statistical_source: Literal["research", "synthetic_test_only"] = "research",
    efficiency_summary_path: Path | None = None,
    explainability_metadata: Mapping[str, Path] | None = None,
    roi_configuration_path: Path | None = None,
    car_csv_paths: Mapping[str, Path] | None = None,
) -> dict[str, Path]:
    """Create publication figures, tables, provenance, and an integrated report.

    Final-test diagnostics are derived only from StatisticalAnalysisResults,
    whose public constructor in the analysis pipeline verifies the explicit
    experiment lock and authorization before reading the six prediction files.
    """
    root = Path(output_directory)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite research report outputs: {root}")
    root.mkdir(parents=True, exist_ok=True)
    directories = {
        "diagnostic": root / "figures" / "diagnostic",
        "efficiency": root / "figures" / "efficiency",
        "explainability": root / "figures" / "explainability",
        "statistical": root / "figures" / "statistical",
        "tables": root / "tables",
        "reports": root / "reports",
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)

    config_file = Path(config_path)
    configuration = _load_configuration(config_file)
    provenance: dict[str, object] = {
        "schema_version": 1,
        "configuration": _source_record(config_file),
        "sources": {},
    }
    source_records = provenance["sources"]
    assert isinstance(source_records, dict)

    diagnostic_paths: dict[str, Path] = {}
    if statistical_results is not None:
        _record_prediction_sources(statistical_results, source_records)
        _, diagnostic_paths = _write_diagnostic_figures(
            statistical_results,
            directories["diagnostic"],
            directories["tables"] / "diagnostic_metrics.csv",
        )
    diagnostic_status = (
        "NOT_RUN"
        if statistical_results is None
        else (
            "SYNTHETIC_TEST_ONLY"
            if statistical_source == "synthetic_test_only"
            else "COMPLETED"
        )
    )

    efficiency_status, efficiency_paths, efficiency_summary = _copy_efficiency_figures(
        efficiency_summary_path,
        directories["efficiency"],
        source_records,
    )
    efficiency_table_path = None
    if efficiency_summary_path is not None:
        efficiency_copy = directories["tables"] / "efficiency_summary.json"
        _copy_new_file(Path(efficiency_summary_path), efficiency_copy)
        efficiency_table_path = efficiency_copy

    explanation_paths: dict[str, Path] = {}
    explanation_metadata = dict(explainability_metadata or {})
    for architecture, source in explanation_metadata.items():
        source_records[f"gradcam_metadata_{architecture}"] = _source_record(source)
    if explanation_metadata:
        if set(explanation_metadata) != set(ARCHITECTURES):
            explainability_status = "BLOCKED"
        else:
            explanation_outputs = create_explainability_contact_sheets_with_sources(
                metadata_paths=explanation_metadata,
                output_directory=directories["explainability"],
            )
            explanation_paths = explanation_outputs.figures
            for group, architectures in explanation_outputs.source_images.items():
                for architecture, image_kinds in architectures.items():
                    for kind, source in image_kinds.items():
                        source_records[
                            f"gradcam_image_{group}_{architecture}_{kind}"
                        ] = _source_record(source)
            explainability_status = "COMPLETED" if explanation_paths else "BLOCKED"
    else:
        explainability_status = "NOT_RUN"

    roi_configuration, roi_source = _load_roi(
        config_file,
        roi_configuration_path,
    )
    if roi_source is not None:
        source_records["roi_configuration"] = roi_source
    (
        car_comparisons,
        car_records,
        car_gate_status,
        car_reason,
    ) = _authorized_car_comparisons(
        statistical_results=statistical_results,
        roi=roi_configuration,
        car_csv_paths=car_csv_paths,
    )
    if car_csv_paths and car_gate_status == "COMPLETED":
        for architecture, source in car_csv_paths.items():
            source_records[f"car_csv_{architecture}"] = _source_record(source)
    car_status = (
        "SYNTHETIC_TEST_ONLY"
        if (
            car_gate_status == "COMPLETED"
            and statistical_source == "synthetic_test_only"
        )
        else car_gate_status
    )

    statistical_figures = write_statistical_figures(
        results=statistical_results,
        output_directory=directories["statistical"],
        roi_configuration=roi_configuration,
        car_comparisons=car_comparisons,
        car_records=car_records,
        car_status_override=car_status,
        car_reason_override=car_reason,
    )
    car_status = statistical_figures.status["car"]
    statistical_paths = statistical_figures.figures
    statistics_status = (
        "NOT_RUN"
        if statistical_results is None
        else (
            "SYNTHETIC_TEST_ONLY"
            if statistical_source == "synthetic_test_only"
            else "COMPLETED"
        )
    )
    statistical_outputs = write_statistical_outputs(
        statistical_results,
        directories["tables"] / "statistics",
        report_path=directories["reports"] / "statistical_analysis.md",
        car_comparisons=car_comparisons,
        source=statistical_source,
    )
    statistical_paths.update(
        {
            f"table_{name}": path
            for name, path in statistical_outputs.items()
            if name != "report"
        }
    )

    statuses = {
        "diagnostics": diagnostic_status,
        "efficiency": efficiency_status,
        "explainability": explainability_status,
        "statistics": statistics_status,
        "car": car_status,
    }
    metadata_path = root / "provenance.json"
    provenance["analysis_status"] = statuses
    provenance["roi_status"] = roi_configuration.status
    provenance["roi_configuration_sha256"] = roi_configuration.configuration_sha256
    provenance["car_status_reason"] = car_reason
    provenance["statistical_source"] = (
        None if statistical_results is None else statistical_source
    )

    report_path = directories["reports"] / "final_research_report.md"
    with report_path.open("x", encoding="utf-8", newline="\n") as report_stream:
        report_stream.write(
            _render_report(
                configuration=configuration,
                config_path=config_file,
                statuses=statuses,
                car_reason=car_reason,
                roi=roi_configuration,
                diagnostic_paths=diagnostic_paths,
                efficiency_paths=efficiency_paths,
                efficiency_summary=efficiency_summary,
                efficiency_table_path=efficiency_table_path,
                explanation_paths=explanation_paths,
                explanation_status=explainability_status,
                statistical_paths=statistical_paths,
                statistical_results=statistical_results,
                statistical_source=statistical_source,
                car_comparisons=car_comparisons,
            )
        )
    provenance["generated_artifacts"] = {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
    _write_json_new(metadata_path, provenance)
    return {
        "report": report_path,
        "provenance": metadata_path,
        **{f"diagnostic_{key}": value for key, value in diagnostic_paths.items()},
        **{f"efficiency_{key}": value for key, value in efficiency_paths.items()},
        **{f"explainability_{key}": value for key, value in explanation_paths.items()},
        **{f"statistical_{key}": value for key, value in statistical_paths.items()},
        "statistics_report": statistical_outputs["report"],
    }


def _write_diagnostic_figures(
    results: StatisticalAnalysisResults,
    output: Path,
    table_path: Path,
) -> tuple[list[ComparisonRow], dict[str, Path]]:
    expected = {
        (architecture, flip) for architecture in ARCHITECTURES for flip in _CONDITIONS
    }
    if set(results.prediction_records) != expected:
        raise ValueError(
            "Authorized diagnostic results must contain all six conditions"
        )

    metrics_by_condition = {}
    roc_by_condition: dict[bool, dict[str, CurveData]] = {False: {}, True: {}}
    pr_by_condition: dict[bool, dict[str, PrecisionRecallCurve]] = {
        False: {},
        True: {},
    }
    paths: dict[str, Path] = {}
    for architecture in ARCHITECTURES:
        for flip in _CONDITIONS:
            key = (architecture, flip)
            records = results.prediction_records[key]
            labels = torch.tensor([record.true_label for record in records])
            probabilities = torch.tensor(
                [record.predicted_probability for record in records],
                dtype=torch.float64,
            )
            threshold = records[0].classification_threshold
            metric = calculate_metrics(labels, probabilities, threshold=threshold)
            metrics_by_condition[key] = metric
            condition = "horizontal_flip" if flip else "no_flip"
            label = f"{architecture} / {condition}"
            roc_by_condition[flip][label] = roc_curve_data(labels, probabilities)
            pr_by_condition[flip][label] = precision_recall_curve_data(
                labels,
                probabilities,
            )
            matrix_path = output / f"confusion_{architecture}_{condition}.svg"
            plot_confusion_matrix(
                metric.confusion_matrix,
                matrix_path,
                title=f"Confusion matrix — {label} (threshold {threshold:.2f})",
            )
            paths[f"confusion_{architecture}_{condition}"] = matrix_path
    rows = comparison_table(metrics_by_condition)
    comparison_path = table_path
    export_comparison_csv(rows, comparison_path)
    metric_path = output / "model_diagnostic_comparison.svg"
    plot_metric_comparison(rows, metric_path)
    paths["model_comparison"] = metric_path
    for flip in _CONDITIONS:
        condition = "horizontal_flip" if flip else "no_flip"
        roc_path = output / f"roc_{condition}.svg"
        pr_path = output / f"precision_recall_{condition}.svg"
        plot_roc_curves(
            roc_by_condition[flip],
            roc_path,
            title=f"ROC curves — {condition}",
        )
        plot_precision_recall_curves(
            pr_by_condition[flip],
            pr_path,
            title=f"Precision-recall curves — {condition}",
        )
        paths[f"roc_{condition}"] = roc_path
        paths[f"precision_recall_{condition}"] = pr_path
    return rows, paths


def _copy_efficiency_figures(
    summary_path: Path | None,
    output: Path,
    source_records: dict[str, object],
) -> tuple[str, dict[str, Path], dict[str, object] | None]:
    if summary_path is None:
        return "NOT_RUN", {}, None
    source = Path(summary_path)
    try:
        summary = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read efficiency summary {source}: {error}") from error
    try:
        json.dumps(summary, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Efficiency summary has invalid values: {error}") from error
    required_sections = (
        "architecture_complexity",
        "model_size",
        "cpu_latency",
        "gpu_latency",
        "training_time",
    )
    if not isinstance(summary, dict) or any(
        not isinstance(summary.get(section), list)
        or not all(isinstance(row, dict) for row in summary[section])
        for section in required_sections
    ):
        raise ValueError("Efficiency summary has an invalid or incomplete schema")
    source_records["efficiency_summary"] = _source_record(source)
    source_figures = source.parent.parent / "figures" / "efficiency"
    copied: dict[str, Path] = {}
    for name in _EFFICIENCY_FIGURES:
        candidate = source_figures / name
        if candidate.is_file():
            destination = output / name
            _copy_new_file(candidate, destination)
            copied[name.removesuffix(".png")] = destination
            source_records[f"efficiency_figure_{name}"] = _source_record(candidate)
    measured = any(
        summary.get(key)
        for key in ("cpu_latency", "gpu_latency", "training_time", "model_size")
    )
    return (
        (
            "COMPLETED"
            if measured or summary.get("architecture_complexity")
            else "NOT_RUN"
        ),
        copied,
        summary,
    )


def _load_roi(
    config_path: Path,
    roi_path: Path | None,
) -> tuple[ROIConfiguration, dict[str, str] | None]:
    if roi_path is None:
        return load_configured_roi(config_path), None
    source = Path(roi_path)
    roi = load_roi_configuration(source)
    return roi, _source_record(source)


def _authorized_car_comparisons(
    *,
    statistical_results: StatisticalAnalysisResults | None,
    roi: ROIConfiguration,
    car_csv_paths: Mapping[str, Path] | None,
) -> tuple[tuple[CARGroupComparison, ...], tuple[CARRecord, ...], str, str]:
    if roi.status != "FROZEN" or not roi.approval_status:
        return (
            (),
            (),
            "BLOCKED",
            "ROI is provisional; CAR is an exploratory attention proxy.",
        )
    if statistical_results is None:
        return (
            (),
            (),
            "BLOCKED",
            "Authorized prediction artifacts are unavailable; CAR is an "
            "exploratory attention proxy.",
        )
    if not car_csv_paths:
        return (
            (),
            (),
            "NOT_RUN",
            "No CAR artifacts were supplied; CAR is an exploratory attention proxy.",
        )
    if set(car_csv_paths) != set(ARCHITECTURES):
        return (
            (),
            (),
            "BLOCKED",
            "CAR comparisons require one artifact per architecture.",
        )

    records: list[CARRecord] = []
    authorized_experiments: dict[str, tuple[str, str]] = {}
    predictions = {
        architecture: statistical_results.prediction_records[(architecture, False)]
        for architecture in ARCHITECTURES
    }
    for architecture in ARCHITECTURES:
        metadata = next(
            (
                row
                for row in statistical_results.input_metadata
                if row.get("architecture") == architecture
                and row.get("augmentation") == "no_flip"
            ),
            None,
        )
        if metadata is None:
            raise ValueError(f"Missing authorized no-flip metadata for {architecture}")
        experiment_id = str(metadata["experiment_id"])
        checkpoint_sha256 = str(metadata["checkpoint_sha256"])
        authorized_experiments[architecture] = (experiment_id, checkpoint_sha256)
        architecture_records = read_car_csv(
            Path(car_csv_paths[architecture]),
            architecture=architecture,
            augmentation="no_flip",
        )
        validate_car_prediction_alignment(
            architecture_records,
            predictions[architecture],
            experiment_id=experiment_id,
            checkpoint_sha256=checkpoint_sha256,
            roi_configuration_sha256=roi.configuration_sha256,
        )
        records.extend(architecture_records)
    comparisons = mann_whitney_car_comparisons(
        records,
        prediction_records=predictions,
        authorized_experiments=authorized_experiments,
        roi_configuration_sha256=roi.configuration_sha256,
        roi_status=roi.status,
    )
    return (
        comparisons,
        tuple(records),
        "COMPLETED",
        "CAR is an exploratory attention proxy, not clinical evidence.",
    )


def _record_prediction_sources(
    results: StatisticalAnalysisResults,
    sources: dict[str, object],
) -> None:
    for index, row in enumerate(results.input_metadata):
        for key in ("prediction_csv", "metadata_json"):
            path = Path(str(row[key]))
            sources[f"prediction_{index}_{key}"] = _source_record(path)
    sources["experiment_lock_sha256"] = (
        results.verified_authorization.experiment_lock_sha256
    )
    sources["final_test_authorization_sha256"] = (
        results.verified_authorization.final_test_authorization_sha256
    )


def _source_record(path: Path) -> dict[str, str]:
    source = Path(path).resolve(strict=True)
    return {
        "path": str(source),
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }


def _load_configuration(path: Path) -> dict[str, object]:
    try:
        with Path(path).open("rb") as stream:
            payload = tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ValueError(
            f"Cannot load experiment configuration {path}: {error}"
        ) from error
    if not isinstance(payload.get("experiment"), dict) or not isinstance(
        payload.get("data"), dict
    ):
        raise ValueError("Experiment configuration lacks project or dataset metadata")
    return payload


def _copy_new_file(source: Path, destination: Path) -> None:
    with Path(source).open("rb") as input_stream:
        with Path(destination).open("xb") as output_stream:
            shutil.copyfileobj(input_stream, output_stream)


def _write_json_new(path: Path, payload: dict[str, object]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _render_report(
    *,
    configuration: dict[str, object],
    config_path: Path,
    statuses: dict[str, str],
    car_reason: str,
    roi: ROIConfiguration,
    diagnostic_paths: dict[str, Path],
    efficiency_paths: dict[str, Path],
    efficiency_summary: dict[str, object] | None,
    efficiency_table_path: Path | None,
    explanation_paths: dict[str, Path],
    explanation_status: str,
    statistical_paths: dict[str, Path],
    statistical_results: StatisticalAnalysisResults | None,
    statistical_source: str,
    car_comparisons: Sequence[CARGroupComparison],
) -> str:
    experiment = configuration["experiment"]
    data = configuration["data"]
    models = configuration["models"]
    training = configuration["training"]
    preprocessing = configuration.get("preprocessing", {})
    assert isinstance(experiment, dict)
    assert isinstance(data, dict)
    assert isinstance(models, dict)
    assert isinstance(training, dict)
    if not isinstance(preprocessing, dict):
        raise ValueError("Invalid preprocessing configuration")
    label_counts = data.get("expected_partition_counts", {})
    architecture_names = ", ".join(str(item) for item in models["architectures"])
    output_logits = models.get("output_logits", 1)
    logit_label = "raw logit" if output_logits == 1 else "raw logits"
    lines = [
        "# Final research report",
        "",
        f"**Analysis status:** diagnostics {statuses['diagnostics']}; efficiency "
        f"{statuses['efficiency']}; explainability {statuses['explainability']}; "
        f"statistics {statuses['statistics']}; CAR {statuses['car']}.",
        "",
        "- Project: Resource-Efficient Deep Learning for Automated Cardiomegaly "
        "Detection from Chest X-Rays: A Comparative Study of Diagnostic "
        "Performance, Computational Efficiency, and Explainability.",
        "",
        "## Project and dataset",
        "",
        f"- Study: {experiment.get('name', 'unspecified')}.",
        "- Dataset source: Zenodo DOI 10.5281/zenodo.17937122.",
        f"- Configured image count: "
        f"{data.get('expected_image_count', 'not recorded')}.",
        f"- Configured image dimensions: {data.get('image_size', 'not recorded')} "
        "pixels; input channels: "
        f"{preprocessing.get('input_channels', 'not recorded')}.",
        f"- Supplied train/test counts: {label_counts}.",
        "- Labels and archive identity retain the provenance and limitations "
        "documented in the configuration and data card.",
        "- Patient IDs could not be recovered; patient overlap is UNKNOWN. "
        "Patient-level independence and patient-level "
        "generalization are not established.",
        "",
        "## Experimental methodology",
        "",
        f"- Architectures: {architecture_names}; binary classification with "
        f"{output_logits} {logit_label}.",
        f"- Training: two phases ({training.get('phase1_epochs')} and "
        f"{training.get('phase2_epochs')} configured epochs); checkpoint selection "
        f"uses {training.get('checkpoint_selection_metric')}.",
        f"- Batch size: {training.get('batch_size', 'not recorded')}; Phase 1 "
        f"optimizer/rate: {training.get('phase1_optimizer', 'not recorded')} / "
        f"{training.get('phase1_learning_rate', 'not recorded')}; Phase 2 "
        f"optimizer/rate: {training.get('phase2_optimizer', 'not recorded')} / "
        f"{training.get('phase2_learning_rate', 'not recorded')}.",
        "- Conditions: horizontal flip disabled/enabled for each architecture.",
        "- Test predictions and inferential statistics are included only when "
        "the existing experiment-lock and explicit final-test-authorization "
        "verification succeeds.",
        f"- Configuration source: `{config_path}`.",
        "",
        "## Diagnostic results",
        "",
        f"**Status: {statuses['diagnostics']}.**",
    ]
    if diagnostic_paths:
        lines.extend(
            [
                "",
                "Metrics use the existing primary threshold and authorized "
                "predictions. ROC and precision-recall curves use the observed "
                "scores; PR area is "
                "Average Precision.",
                "",
            ]
        )
        lines.append(
            "- Six-condition metric table: "
            "[diagnostic_metrics.csv](<../tables/diagnostic_metrics.csv>)."
        )
        for key, path in diagnostic_paths.items():
            relative = Path("..") / "figures" / path.parent.name / path.name
            lines.append(f"![{key.replace('_', ' ').title()}](<{relative.as_posix()}>)")
    else:
        lines.append(
            "- No authorized six-condition diagnostic predictions were supplied."
        )
    lines.extend(
        [
            "",
            "## Computational efficiency",
            "",
            f"**Status: {statuses['efficiency']}.**",
        ]
    )
    lines.extend(
        [
            "",
            "Parameter count is a structural model estimate; inference latency, "
            "serialized model size, and training duration are measurements and are "
            "reported only when available. No composite efficiency score is used.",
        ]
    )
    if efficiency_paths:
        lines.extend(
            [
                "",
                *[
                    f"![{key.replace('_', ' ').title()}]"
                    f"(<../figures/efficiency/{path.name}>)"
                    for key, path in efficiency_paths.items()
                ],
            ]
        )
    else:
        lines.append("- Efficiency figures are not available.")
    if efficiency_summary is not None:
        lines.extend(
            _efficiency_summary_lines(
                efficiency_summary,
                efficiency_table_path,
            )
        )
    lines.extend(
        [
            "",
            "## Explainability",
            "",
            f"**Status: {explanation_status}.** Grad-CAM is a model-attention "
            "visualization and does not establish clinical validity.",
        ]
    )
    lines.append(
        "- Available groups are descriptive example selections, not clinical findings."
    )
    if explanation_paths:
        lines.extend(
            [
                "",
                "Figures use existing validation-partition Grad-CAM artifacts; "
                "each architecture has its own group-specific example where "
                "available, with matching image IDs shared where possible. "
                "Missing architecture/group examples are labeled in the figures; "
                "each panel preserves the original, heatmap, and overlay.",
                "",
            ]
        )
        lines.extend(
            f"- {group}: `{path}`." for group, path in explanation_paths.items()
        )
        lines.extend(
            f"![{group} cross-architecture validation example]"
            f"(<../figures/explainability/{path.name}>)"
            for group, path in explanation_paths.items()
        )
        missing_groups = sorted({"TP", "TN", "FP", "FN"} - set(explanation_paths))
        if missing_groups:
            lines.append(
                f"- Cross-architecture examples unavailable for: "
                f"{', '.join(missing_groups)}."
            )
    elif explanation_status == "BLOCKED":
        lines.append(
            "- Cross-architecture figures are blocked because all three "
            "architecture metadata sources are required."
        )
    else:
        lines.append("- No validation Grad-CAM metadata was supplied.")
    lines.extend(
        [
            "",
            "## Statistical analysis",
            "",
            f"**Status: {statuses['statistics']}"
            + (
                f" ({statistical_source}).**"
                if statistical_results is not None
                else ".**"
            ),
            "",
            "Bootstrap confidence intervals, paired AUC differences, DeLong and "
            "McNemar comparisons are visualized only when their computed outputs "
            "are available. Missing estimates remain unavailable; no values are "
            "imputed.",
        ]
    )
    if statistical_results is None:
        lines.append("- Bootstrap, paired AUC, DeLong, and McNemar analyses: NOT_RUN.")
    else:
        lines.extend(
            [
                f"- Bootstrap resamples: {statistical_results.resamples}; seed "
                f"{statistical_results.seed}; interval method is the recorded "
                "paired percentile bootstrap.",
                f"- DeLong comparisons: {len(statistical_results.delong_comparisons)}; "
                f"McNemar comparisons: {len(statistical_results.mcnemar_comparisons)}.",
            ]
        )
    for name, path in statistical_paths.items():
        if name in {"bootstrap", "paired_auc", "paired_tests", "car"}:
            lines.append(
                f"![{name.replace('_', ' ').title()} statistical visualization]"
                f"(<../figures/statistical/{path.name}>)"
            )
        elif name.startswith("table_") and name != "table_report":
            lines.append(
                f"- {name.removeprefix('table_')} table: "
                f"[{path.name}](<../tables/statistics/{path.name}>)."
            )
    lines.extend(
        [
            "",
            "## Cardiac Attention Ratio (CAR)",
            "",
            f"**Status: {statuses['car']}.** {car_reason}",
            "",
            f"- ROI status: {roi.status}; configuration SHA-256: "
            f"`{roi.configuration_sha256}`; approved: {roi.approval_status}.",
            f"- CAR comparisons available: {len(car_comparisons)}.",
            "- CAR is an exploratory attention proxy, not a validated anatomical "
            "measure and not evidence of clinical validity.",
            "",
            "## Reproducibility and limitations",
            "",
            "- Source paths and SHA-256 digests are recorded in `../provenance.json`.",
            "- Report outputs use fresh files and refuse to overwrite "
            "existing artifacts.",
            "- Dataset labels and archive identity retain their documented "
            "provenance limitations.",
            "- Image-level splitting was used because patient identifiers were "
            "unavailable; patient overlap remains unknown.",
            "- Grad-CAM and CAR do not establish clinical validity.",
            (
                "- Final test analyses are NOT_RUN until all six experiments are "
                "complete, artifacts are locked, and explicit final-test "
                "authorization is granted."
                if statistical_results is None
                else (
                    "- Synthetic test fixtures only; no real prediction artifacts "
                    "or research results were accessed."
                    if statistical_source == "synthetic_test_only"
                    else "- Final-test analyses in this report derive from the six "
                    "prediction artifacts verified against the experiment lock and "
                    "explicit final-test authorization; no model inference was run "
                    "by report generation."
                )
            ),
            "",
            f"Configuration SHA-256: `{_source_record(config_path)['sha256']}`.",
            "",
        ]
    )
    return "\n".join(lines)


def _efficiency_summary_lines(
    summary: dict[str, object],
    summary_path: Path | None,
) -> list[str]:
    lines = [
        "",
        f"- `research_benchmark_performed`: "
        f"{summary.get('research_benchmark_performed', False)}.",
    ]
    if summary_path is not None:
        lines.append(
            f"- Full machine-readable efficiency report: "
            f"[{summary_path.name}](<../tables/{summary_path.name}>)."
        )
    architecture_rows = summary["architecture_complexity"]
    assert isinstance(architecture_rows, list)
    if architecture_rows:
        lines.extend(
            [
                "",
                "| Architecture | Parameters (structural) | Conv2d/Linear MACs | "
                "Scoped FLOPs | Scope complete |",
                "|---|---:|---:|---:|:---:|",
            ]
        )
        for row in architecture_rows:
            assert isinstance(row, dict)
            lines.append(
                f"| {row.get('architecture')} | "
                f"{row.get('total_parameters', 'NOT_RUN')} | "
                f"{row.get('macs', 'NOT_RUN')} | {row.get('flops', 'NOT_RUN')} | "
                f"{row.get('complete_within_conv2d_linear_scope', 'NOT_RUN')} |"
            )

    latency_rows = summary["cpu_latency"]
    assert isinstance(latency_rows, list)
    if latency_rows:
        lines.extend(
            [
                "",
                "| Architecture | Device | Mean latency (ms) | P95 latency (ms) |",
                "|---|---|---:|---:|",
            ]
        )
        for row in latency_rows:
            assert isinstance(row, dict)
            lines.append(
                f"| {row.get('architecture')} | {row.get('device')} | "
                f"{row.get('mean_milliseconds', 'NOT_RUN')} | "
                f"{row.get('p95_milliseconds', 'NOT_RUN')} |"
            )
    if not latency_rows:
        lines.append("- CPU latency measurements: NOT_RUN.")

    size_rows = summary["model_size"]
    assert isinstance(size_rows, list)
    if size_rows:
        lines.extend(
            [
                "",
                "| Experiment | Architecture | Serialized weights (bytes) | "
                "Checkpoint file (bytes) |",
                "|---|---|---:|---:|",
            ]
        )
        for row in size_rows:
            assert isinstance(row, dict)
            lines.append(
                f"| {row.get('experiment_id') or 'not recorded'} | "
                f"{row.get('architecture')} | "
                f"{row.get('serialized_weights_bytes', 'NOT_RUN')} | "
                f"{row.get('checkpoint_file_bytes', 'NOT_RUN')} |"
            )
    if not size_rows:
        lines.append("- Model-size measurements: NOT_RUN.")

    training_rows = summary["training_time"]
    assert isinstance(training_rows, list)
    if training_rows:
        lines.extend(
            [
                "",
                "| Experiment | Architecture | Training duration (seconds) |",
                "|---|---|---:|",
            ]
        )
        for row in training_rows:
            assert isinstance(row, dict)
            value = row.get("overall_total_seconds")
            lines.append(
                f"| {row.get('experiment_id') or 'not recorded'} | "
                f"{row.get('architecture')} | "
                f"{'NOT_RUN' if value is None else value} |"
            )
    else:
        lines.append("- Recorded training durations: NOT_RUN.")
    return lines
