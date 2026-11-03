"""Generate publication figures/report from existing, provenance-checked artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

from cardiomegaly.evaluation.comparison import ARCHITECTURES
from cardiomegaly.research_report import generate_research_report
from cardiomegaly.statistics.analysis import (
    ExperimentKey,
    StatisticalAnalysisResults,
    analyze_prediction_sets,
)

_CONDITIONS = ("no_flip", "horizontal_flip")
_EXPECTED = {
    (architecture, condition)
    for architecture in ARCHITECTURES
    for condition in _CONDITIONS
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.toml"))
    parser.add_argument(
        "--prediction",
        action="append",
        default=[],
        metavar="ARCH:CONDITION=CSV",
        help=(
            "Existing prediction CSV; use no_flip or horizontal_flip. "
            "Repeat for all six."
        ),
    )
    parser.add_argument(
        "--metadata",
        action="append",
        default=[],
        metavar="ARCH:CONDITION=JSON",
        help="Existing authorization metadata matching each prediction CSV.",
    )
    parser.add_argument(
        "--experiment-lock",
        type=Path,
        help="Existing completed experiment lock required for prediction inputs.",
    )
    parser.add_argument(
        "--final-test-authorization",
        type=Path,
        help="Existing explicit final-test authorization required for predictions.",
    )
    parser.add_argument(
        "--efficiency-summary",
        type=Path,
        help="Existing efficiency_report.json or efficiency_summary.json.",
    )
    parser.add_argument(
        "--explainability-metadata",
        action="append",
        default=[],
        metavar="ARCH=JSON",
        help=("Validation-only Grad-CAM metadata JSON; repeat for each architecture."),
    )
    parser.add_argument(
        "--roi-config",
        type=Path,
        help=(
            "Persisted ROI JSON. Defaults to the configured ROI "
            "(currently provisional)."
        ),
    )
    parser.add_argument(
        "--car-csv",
        action="append",
        default=[],
        metavar="ARCH=CSV",
        help=(
            "Existing CAR results CSV; requires a frozen ROI and aligned "
            "authorized predictions."
        ),
    )
    parser.add_argument("--resamples", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/publication/milestone11"),
    )
    args = parser.parse_args()

    prediction_paths = _condition_paths(args.prediction)
    metadata_paths = _condition_paths(args.metadata)
    if set(prediction_paths) != set(metadata_paths):
        parser.error("--prediction and --metadata keys must match exactly.")
    if bool(prediction_paths) != bool(
        args.experiment_lock and args.final_test_authorization
    ):
        parser.error(
            "Prediction inputs require both --experiment-lock and "
            "--final-test-authorization."
        )
    if prediction_paths and set(prediction_paths) != _EXPECTED:
        parser.error(
            "Provide prediction and metadata artifacts for all six conditions."
        )
    if not prediction_paths and (
        args.experiment_lock is not None or args.final_test_authorization is not None
    ):
        parser.error(
            "Lock and authorization are accepted only with all six predictions."
        )

    statistical_results: StatisticalAnalysisResults | None = None
    if prediction_paths:
        if args.experiment_lock is None or args.final_test_authorization is None:
            parser.error("Authorized prediction inputs require lock and authorization.")
        keyed_inputs: dict[ExperimentKey, tuple[Path, Path]] = {
            (architecture, condition == "horizontal_flip"): (
                prediction_paths[(architecture, condition)],
                metadata_paths[(architecture, condition)],
            )
            for architecture, condition in _EXPECTED
        }
        statistical_results = analyze_prediction_sets(
            keyed_inputs,
            experiment_lock_path=args.experiment_lock,
            authorization_path=args.final_test_authorization,
            resamples=args.resamples,
            seed=args.seed,
        )

    explainability_metadata = _architecture_paths(args.explainability_metadata)
    car_paths = _architecture_paths(args.car_csv)
    outputs = generate_research_report(
        output_directory=args.output_dir,
        config_path=args.config,
        statistical_results=statistical_results,
        efficiency_summary_path=args.efficiency_summary,
        explainability_metadata=explainability_metadata or None,
        roi_configuration_path=args.roi_config,
        car_csv_paths=car_paths or None,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")
    return 0


def _condition_paths(values: list[str]) -> dict[tuple[str, str], Path]:
    result: dict[tuple[str, str], Path] = {}
    for value in values:
        key, separator, raw_path = value.partition("=")
        if not separator or not raw_path:
            raise ValueError(f"Expected KEY=PATH, received {value!r}")
        architecture, condition_separator, condition = key.partition(":")
        if not condition_separator or condition not in _CONDITIONS:
            raise ValueError(f"Invalid experiment condition {key!r}")
        if architecture not in ARCHITECTURES:
            raise ValueError(f"Unsupported architecture in key {key!r}")
        parsed_key = (architecture, condition)
        if parsed_key in result:
            raise ValueError(f"Duplicate input key {key!r}")
        result[parsed_key] = Path(raw_path)
    return result


def _architecture_paths(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        architecture, separator, raw_path = value.partition("=")
        if not separator or not raw_path:
            raise ValueError(f"Expected ARCH=PATH, received {value!r}")
        if architecture not in ARCHITECTURES:
            raise ValueError(f"Unsupported architecture in key {architecture!r}")
        if architecture in result:
            raise ValueError(f"Duplicate input key {architecture!r}")
        result[architecture] = Path(raw_path)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
