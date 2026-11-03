"""Generate paired statistical results or explicit NOT_RUN templates."""

from __future__ import annotations

import argparse
from pathlib import Path

from cardiomegaly.explainability.roi import load_roi_configuration
from cardiomegaly.statistics.analysis import (
    CARGroupComparison,
    ExperimentKey,
    StatisticalAnalysisResults,
    analyze_prediction_sets,
    mann_whitney_car_comparisons,
    read_car_csv,
    write_statistical_outputs,
)

_ARCHITECTURES = ("resnet18", "efficientnet_b0", "mobilenet_v2")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prediction",
        action="append",
        default=[],
        metavar="ARCH:CONDITION=CSV",
        help="Prediction CSV; use no_flip or horizontal_flip. Repeat for all six.",
    )
    parser.add_argument(
        "--metadata",
        action="append",
        default=[],
        metavar="ARCH:CONDITION=JSON",
        help="Authorization metadata JSON matching each prediction input.",
    )
    parser.add_argument(
        "--experiment-lock",
        type=Path,
        help="Milestone 7A complete experiment lock for authorized test inference.",
    )
    parser.add_argument(
        "--final-test-authorization",
        type=Path,
        help="Milestone 7A final-test authorization artifact.",
    )
    parser.add_argument(
        "--car-csv",
        action="append",
        default=[],
        metavar="ARCH=CSV",
        help="No-flip CAR CSV for a model; requires all three and --roi-config.",
    )
    parser.add_argument(
        "--roi-config",
        type=Path,
        help="Frozen, human-approved ROI JSON matching all CAR CSV rows.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resamples", type=int, default=2_000)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/statistics"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("results/reports/statistical_analysis.md"),
    )
    args = parser.parse_args()

    prediction_paths = _parse_keyed_paths(
        args.prediction,
        allowed_conditions={"no_flip", "horizontal_flip"},
        key_separator=":",
    )
    metadata_paths = _parse_keyed_paths(
        args.metadata,
        allowed_conditions={"no_flip", "horizontal_flip"},
        key_separator=":",
    )
    if set(prediction_paths) != set(metadata_paths):
        parser.error("Provide exactly matching --prediction and --metadata keys.")
    if bool(prediction_paths) != bool(
        args.experiment_lock and args.final_test_authorization
    ):
        parser.error(
            "Prediction analysis requires both --experiment-lock and "
            "--final-test-authorization."
        )

    results: StatisticalAnalysisResults | None = None
    expected_keys = {
        (architecture, condition)
        for architecture in _ARCHITECTURES
        for condition in ("no_flip", "horizontal_flip")
    }
    if prediction_paths and set(prediction_paths) != expected_keys:
        parser.error("Provide prediction and metadata inputs for all six conditions.")
    if prediction_paths:
        if args.experiment_lock is None or args.final_test_authorization is None:
            parser.error(
                "Prediction analysis requires both --experiment-lock and "
                "--final-test-authorization."
            )
        keyed_inputs: dict[ExperimentKey, tuple[Path, Path]] = {
            (architecture, condition == "horizontal_flip"): (
                prediction_paths[(architecture, condition)],
                metadata_paths[(architecture, condition)],
            )
            for architecture, condition in expected_keys
        }
        results = analyze_prediction_sets(
            keyed_inputs,
            experiment_lock_path=args.experiment_lock,
            authorization_path=args.final_test_authorization,
            resamples=args.resamples,
            seed=args.seed,
        )

    car_comparisons: tuple[CARGroupComparison, ...] = ()
    if args.car_csv:
        if results is None:
            parser.error("CAR comparisons require all six test prediction inputs.")
        if args.roi_config is None:
            parser.error("CAR comparisons require --roi-config.")
        car_paths = _parse_keyed_paths(
            args.car_csv,
            allowed_conditions=set(),
            key_separator="=",
        )
        if set(car_paths) != {(architecture, "") for architecture in _ARCHITECTURES}:
            parser.error("Provide exactly one --car-csv for each architecture.")
        roi = load_roi_configuration(args.roi_config)
        if roi.status != "FROZEN" or not roi.approval_status:
            parser.error("Research CAR comparisons require an approved frozen ROI.")
        car_records = tuple(
            record
            for architecture in _ARCHITECTURES
            for record in read_car_csv(
                car_paths[(architecture, "")],
                architecture=architecture,
                augmentation="no_flip",
            )
        )
        no_flip_metadata = {
            str(row["architecture"]): (
                str(row["experiment_id"]),
                str(row["checkpoint_sha256"]),
            )
            for row in results.input_metadata
            if row["augmentation"] == "no_flip"
        }
        car_comparisons = mann_whitney_car_comparisons(
            car_records,
            prediction_records={
                architecture: results.prediction_records[(architecture, False)]
                for architecture in _ARCHITECTURES
            },
            authorized_experiments=no_flip_metadata,
            roi_configuration_sha256=roi.configuration_sha256,
            roi_status=roi.status,
        )

    outputs = write_statistical_outputs(
        results,
        args.output_dir,
        report_path=args.report,
        car_comparisons=car_comparisons,
    )
    for label, path in outputs.items():
        print(f"{label}: {path}")
    return 0


def _parse_keyed_paths(
    values: list[str],
    *,
    allowed_conditions: set[str],
    key_separator: str,
) -> dict[tuple[str, str], Path]:
    result: dict[tuple[str, str], Path] = {}
    for value in values:
        key, separator, raw_path = value.partition("=")
        if not separator or not raw_path:
            raise ValueError(f"Expected KEY=PATH, received {value!r}")
        if key_separator == ":":
            architecture, condition_separator, condition = key.partition(":")
            if not condition_separator or condition not in allowed_conditions:
                raise ValueError(f"Invalid condition key {key!r}")
        else:
            architecture, condition = key, ""
        if architecture not in _ARCHITECTURES:
            raise ValueError(f"Unsupported architecture in key {key!r}")
        parsed_key = (architecture, condition)
        if parsed_key in result:
            raise ValueError(f"Duplicate input key {key!r}")
        result[parsed_key] = Path(raw_path)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
