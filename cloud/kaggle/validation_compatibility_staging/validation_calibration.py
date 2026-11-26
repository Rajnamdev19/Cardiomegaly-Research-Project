"""Exploratory calibration analysis for fixed validation predictions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

EXPERIMENTS = (
    ("resnet18_no_flip_84379f5ec71e", "resnet18", False),
    ("resnet18_horizontal_flip_06a436565256", "resnet18", True),
    ("efficientnet_b0_no_flip_172a343a928e", "efficientnet_b0", False),
    ("efficientnet_b0_horizontal_flip_6a975bd7d674", "efficientnet_b0", True),
    ("mobilenet_v2_no_flip_42c7dd238088", "mobilenet_v2", False),
    ("mobilenet_v2_horizontal_flip_98e1f9823674", "mobilenet_v2", True),
)
EXPECTED_SAMPLES = 444
EXPECTED_LABEL_COUNTS = {0: 222, 1: 222}
BIN_COUNT = 10
SIGMOID_RTOL = 1e-6
SIGMOID_ATOL = 1e-7
PREDICTION_COLUMNS = {
    "experiment_id",
    "architecture",
    "horizontal_flip_enabled",
    "image_id",
    "relative_path",
    "raw_logit",
    "positive_probability",
    "true_label",
    "predicted_label",
    "classification_threshold",
}
OUTPUT_NAMES = (
    "validation_calibration_metrics.csv",
    "validation_calibration_bins.csv",
    "validation_calibration_report.md",
    "validation_calibration_reliability.png",
    "validation_calibration_metadata.json",
)


class CalibrationInputError(ValueError):
    """Raised when validation predictions or provenance fail validation."""


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate exploratory calibration summaries from existing "
            "validation predictions; does not run inference or formal tests."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("/kaggle/working/validation_predictions"),
        help="Directory containing six prediction CSV files and inference metadata.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/kaggle/working/validation_predictions"),
        help=(
            "Destination for new calibration outputs; existing outputs are not "
            "overwritten."
        ),
    )
    return parser.parse_args()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_digest(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value.lower())
    ):
        raise CalibrationInputError(f"Invalid SHA-256 value for {label}")
    return value.lower()


def _sigmoid(values: Any) -> Any:
    import numpy as np

    logits = np.asarray(values, dtype=np.float64)
    probabilities = np.empty_like(logits)
    nonnegative = logits >= 0
    probabilities[nonnegative] = 1.0 / (1.0 + np.exp(-logits[nonnegative]))
    exponentials = np.exp(logits[~nonnegative])
    probabilities[~nonnegative] = exponentials / (1.0 + exponentials)
    return probabilities


def _canonical_id(relative_path: str) -> str:
    path = PurePosixPath(relative_path)
    if (
        not relative_path
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in relative_path
        or not path.suffix
    ):
        raise CalibrationInputError(
            f"Invalid prediction relative_path: {relative_path!r}"
        )
    return path.with_suffix("").as_posix()


def _load_metadata(path: Path) -> tuple[dict[str, Any], str]:
    try:
        before_hash = _sha256_file(path)
        metadata = json.loads(path.read_text(encoding="utf-8"))
        after_hash = _sha256_file(path)
    except (OSError, json.JSONDecodeError) as error:
        raise CalibrationInputError(
            f"Cannot read inference metadata: {error}"
        ) from error
    if before_hash != after_hash:
        raise CalibrationInputError("Inference metadata changed while being read")
    if not isinstance(metadata, dict):
        raise CalibrationInputError("Inference metadata must be a JSON object")
    if (
        metadata.get("report_type") != "validation_inference_output"
        or metadata.get("data_scope") != "approved_development_validation_only"
        or metadata.get("partition") != "validation"
        or metadata.get("inference_performed") is not True
        or metadata.get("training_performed") is not False
        or metadata.get("sample_count") != EXPECTED_SAMPLES
        or metadata.get("positive_count") != EXPECTED_LABEL_COUNTS[1]
        or metadata.get("negative_count") != EXPECTED_LABEL_COUNTS[0]
    ):
        raise CalibrationInputError(
            "Inference metadata has an invalid scope or sample count"
        )
    for field in (
        "source_manifest_sha256",
        "split_manifest_sha256",
        "image_integrity_manifest_sha256",
        "configuration_fingerprint",
        "validation_sample_order_sha256",
    ):
        _require_digest(metadata.get(field), field)

    expected_ids = {experiment_id for experiment_id, _, _ in EXPERIMENTS}
    for field in ("checkpoint_sha256", "experiment_configuration_fingerprints"):
        mapping = metadata.get(field)
        if not isinstance(mapping, dict) or set(mapping) != expected_ids:
            raise CalibrationInputError(
                f"Metadata {field} does not contain all six runs"
            )
        for experiment_id, digest in mapping.items():
            _require_digest(digest, f"{field}.{experiment_id}")
    if not isinstance(metadata.get("environment"), dict):
        raise CalibrationInputError("Inference metadata has no environment object")
    return metadata, before_hash


def _read_predictions(
    path: Path,
    *,
    experiment_id: str,
    architecture: str,
    horizontal_flip_enabled: bool,
) -> tuple[dict[str, Any], str]:
    import numpy as np

    try:
        before_hash = _sha256_file(path)
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            fieldnames = reader.fieldnames or []
            if len(fieldnames) != len(
                set(fieldnames)
            ) or not PREDICTION_COLUMNS.issubset(fieldnames):
                raise CalibrationInputError(
                    f"Prediction CSV schema is incomplete or ambiguous: {path.name}"
                )
            rows = list(reader)
        after_hash = _sha256_file(path)
    except OSError as error:
        raise CalibrationInputError(
            f"Cannot read prediction CSV {path}: {error}"
        ) from error
    if before_hash != after_hash:
        raise CalibrationInputError(
            f"Prediction CSV changed while being read: {path.name}"
        )
    if len(rows) != EXPECTED_SAMPLES:
        raise CalibrationInputError(
            f"{path.name} has {len(rows)} rows; expected {EXPECTED_SAMPLES}"
        )

    ids: list[str] = []
    relative_paths: list[str] = []
    labels: list[int] = []
    logits: list[float] = []
    probabilities: list[float] = []
    for row_number, row in enumerate(rows, start=2):
        if (
            row.get("experiment_id") != experiment_id
            or row.get("architecture") != architecture
            or row.get("horizontal_flip_enabled")
            != ("True" if horizontal_flip_enabled else "False")
        ):
            raise CalibrationInputError(
                f"Experiment metadata differs at {path.name}:{row_number}"
            )
        try:
            label = int(row["true_label"])
            prediction = int(row["predicted_label"])
            logit = float(row["raw_logit"])
            probability = float(row["positive_probability"])
            threshold = float(row["classification_threshold"])
        except (TypeError, ValueError) as error:
            raise CalibrationInputError(
                f"Invalid numeric value at {path.name}:{row_number}"
            ) from error
        if label not in (0, 1) or prediction not in (0, 1):
            raise CalibrationInputError(f"Non-binary label/prediction in {path.name}")
        if not math.isfinite(logit):
            raise CalibrationInputError(f"Non-finite logit in {path.name}")
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise CalibrationInputError(f"Invalid probability in {path.name}")
        if threshold != 0.5:
            raise CalibrationInputError(
                f"Unexpected classification threshold in {path.name}"
            )
        if prediction != int(probability >= 0.5):
            raise CalibrationInputError(
                f"Prediction does not match fixed threshold in {path.name}"
            )
        relative_path = row.get("relative_path", "")
        image_id = row.get("image_id", "")
        if _canonical_id(relative_path) != image_id:
            raise CalibrationInputError(
                f"Non-canonical image ID at {path.name}:{row_number}"
            )
        ids.append(image_id)
        relative_paths.append(relative_path)
        labels.append(label)
        logits.append(logit)
        probabilities.append(probability)

    if len(set(ids)) != EXPECTED_SAMPLES:
        raise CalibrationInputError(f"Duplicate canonical image IDs in {path.name}")
    counts = {label: labels.count(label) for label in (0, 1)}
    if counts != EXPECTED_LABEL_COUNTS:
        raise CalibrationInputError(f"Unbalanced labels in {path.name}: {counts}")
    expected_probabilities = _sigmoid(logits)
    if not np.allclose(
        np.asarray(probabilities, dtype=np.float64),
        expected_probabilities,
        rtol=SIGMOID_RTOL,
        atol=SIGMOID_ATOL,
    ):
        raise CalibrationInputError(
            f"Probabilities do not match sigmoid(logits): {path.name}"
        )
    return (
        {
            "experiment_id": experiment_id,
            "architecture": architecture,
            "horizontal_flip_enabled": horizontal_flip_enabled,
            "image_ids": ids,
            "relative_paths": relative_paths,
            "labels": np.asarray(labels, dtype=np.int64),
            "logits": np.asarray(logits, dtype=np.float64),
            "probabilities": np.asarray(probabilities, dtype=np.float64),
        },
        before_hash,
    )


def _load_inputs(
    input_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    root = input_dir.resolve(strict=True)
    if not root.is_dir():
        raise CalibrationInputError(f"Input is not a directory: {root}")
    metadata, metadata_hash = _load_metadata(
        root / "validation_inference_metadata.json"
    )
    predictions: dict[str, Any] = {}
    hashes = {"validation_inference_metadata.json": metadata_hash}
    for experiment_id, architecture, flip in EXPERIMENTS:
        filename = f"{experiment_id}.validation_predictions.csv"
        result, digest = _read_predictions(
            root / filename,
            experiment_id=experiment_id,
            architecture=architecture,
            horizontal_flip_enabled=flip,
        )
        predictions[experiment_id] = result
        hashes[filename] = digest

    first = predictions[EXPERIMENTS[0][0]]
    for experiment_id, _, _ in EXPERIMENTS[1:]:
        current = predictions[experiment_id]
        if (
            current["image_ids"] != first["image_ids"]
            or current["relative_paths"] != first["relative_paths"]
        ):
            raise CalibrationInputError(
                f"Canonical validation paths/IDs/order differ for {experiment_id}"
            )
        if not (current["labels"] == first["labels"]).all():
            raise CalibrationInputError(f"Validation labels differ for {experiment_id}")

    ordered_samples = [
        {
            "image_id": image_id,
            "relative_path": relative_path,
            "true_label": int(label),
        }
        for image_id, relative_path, label in zip(
            first["image_ids"],
            first["relative_paths"],
            first["labels"],
            strict=True,
        )
    ]
    order_hash = hashlib.sha256(
        json.dumps(
            ordered_samples, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()
    if order_hash != metadata["validation_sample_order_sha256"]:
        raise CalibrationInputError(
            "Prediction ID order differs from inference metadata"
        )
    return metadata, predictions, hashes


def _calibration_intercept(logits: Any, labels: Any) -> float:
    """Fit the offset in logit(y) = offset + supplied logit, with slope fixed to 1."""
    import numpy as np

    values = np.asarray(logits, dtype=np.float64)
    outcomes = np.asarray(labels, dtype=np.float64)
    center = float(np.median(values))
    centered = values - center
    target = float(outcomes.sum())

    def score(offset: float) -> float:
        return float(_sigmoid(centered + offset).sum() - target)

    low, high = -1.0, 1.0
    for _ in range(1024):
        if score(low) <= 0.0 and score(high) >= 0.0:
            break
        low *= 2.0
        high *= 2.0
        if not math.isfinite(low) or not math.isfinite(high):
            raise ValueError("could not bracket finite intercept")
    else:
        raise ValueError("could not bracket finite intercept")

    for _ in range(256):
        midpoint = low + (high - low) / 2.0
        residual = score(midpoint)
        if abs(residual) <= 1e-10 or high - low <= 1e-12 * (1.0 + abs(midpoint)):
            result = midpoint - center
            if not math.isfinite(result):
                raise ValueError("fitted intercept is non-finite")
            return result
        if residual < 0:
            low = midpoint
        else:
            high = midpoint
    raise ValueError("intercept fitting did not converge")


def _joint_calibration(logits: Any, labels: Any) -> tuple[float, float]:
    """Fit unpenalized logistic calibration: logit(y) = intercept + slope * logit(p)."""
    import numpy as np

    values = np.asarray(logits, dtype=np.float64)
    outcomes = np.asarray(labels, dtype=np.float64)
    with np.errstate(over="raise", invalid="raise"):
        mean = float(values.mean())
        scale = float(values.std())
    if not math.isfinite(mean) or not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("predictor has no finite variation")
    standardized = (values - mean) / scale
    design = np.column_stack((np.ones(values.size, dtype=np.float64), standardized))
    parameters = np.array([0.0, 1.0], dtype=np.float64)

    def objective(candidate: Any) -> float:
        linear = design @ candidate
        return float(np.sum(outcomes * linear - np.logaddexp(0.0, linear)))

    current_objective = objective(parameters)
    for _ in range(200):
        linear = design @ parameters
        fitted = _sigmoid(linear)
        residual = outcomes - fitted
        gradient = design.T @ residual
        if float(np.max(np.abs(gradient))) <= 1e-8:
            slope = float(parameters[1] / scale)
            intercept = float(parameters[0] - slope * mean)
            if not math.isfinite(intercept) or not math.isfinite(slope):
                raise ValueError("fitted calibration parameters are non-finite")
            return intercept, slope

        weights = fitted * (1.0 - fitted)
        information = design.T @ (design * weights[:, None])
        if not np.isfinite(information).all():
            raise ValueError("non-finite information matrix")
        if float(np.linalg.cond(information)) > 1e12:
            raise ValueError("calibration fit is singular or ill-conditioned")
        try:
            step = np.linalg.solve(information, gradient)
        except np.linalg.LinAlgError as error:
            raise ValueError("calibration fit is singular") from error

        accepted = False
        factor = 1.0
        for _ in range(60):
            candidate = parameters + factor * step
            if np.isfinite(candidate).all():
                candidate_objective = objective(candidate)
                if candidate_objective >= current_objective:
                    accepted = True
                    break
            factor *= 0.5
        if not accepted:
            raise ValueError("likelihood optimization stalled before convergence")
        parameters = candidate
        current_objective = candidate_objective
        if float(np.max(np.abs(factor * step))) <= 1e-10:
            raise ValueError("likelihood optimization stalled before convergence")
    raise ValueError("calibration slope fit did not converge")


def _calculate(
    predictions: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import numpy as np

    metric_rows: list[dict[str, Any]] = []
    bin_rows: list[dict[str, Any]] = []
    edges = np.linspace(0.0, 1.0, BIN_COUNT + 1)
    for experiment_id, architecture, flip in EXPERIMENTS:
        result = predictions[experiment_id]
        labels = result["labels"]
        probabilities = result["probabilities"]
        logits = result["logits"]
        indices = np.minimum((probabilities * BIN_COUNT).astype(int), BIN_COUNT - 1)
        gaps: list[tuple[int, float]] = []
        ece = 0.0
        for bin_index in range(BIN_COUNT):
            selected = indices == bin_index
            count = int(selected.sum())
            mean_probability: float | None = None
            observed_fraction: float | None = None
            absolute_gap: float | None = None
            if count:
                mean_probability = float(probabilities[selected].mean())
                observed_fraction = float(labels[selected].mean())
                absolute_gap = abs(observed_fraction - mean_probability)
                gaps.append((count, absolute_gap))
                ece += count / EXPECTED_SAMPLES * absolute_gap
            bin_rows.append(
                {
                    "experiment_id": experiment_id,
                    "architecture": architecture,
                    "horizontal_flip_enabled": flip,
                    "bin_index": bin_index,
                    "bin_lower": float(edges[bin_index]),
                    "bin_upper": float(edges[bin_index + 1]),
                    "bin_interval": (
                        "[lower, upper)"
                        if bin_index < BIN_COUNT - 1
                        else "[lower, upper]"
                    ),
                    "count": count,
                    "mean_predicted_probability": mean_probability,
                    "observed_positive_fraction": observed_fraction,
                    "absolute_calibration_error": absolute_gap,
                }
            )
        mce = max((gap for _, gap in gaps), default=0.0)
        try:
            calibration_intercept = _calibration_intercept(logits, labels)
            intercept_status = "ok"
        except (ValueError, FloatingPointError, OverflowError) as error:
            calibration_intercept = None
            intercept_status = f"failed: {error}"
        try:
            joint_intercept, calibration_slope = _joint_calibration(logits, labels)
            slope_status = "ok"
        except (ValueError, FloatingPointError, OverflowError) as error:
            joint_intercept = None
            calibration_slope = None
            slope_status = f"failed: {error}"
        brier = float(np.mean((probabilities - labels) ** 2))
        bounded_probabilities = np.clip(
            probabilities,
            np.finfo(np.float64).eps,
            1.0 - np.finfo(np.float64).eps,
        )
        log_loss = float(
            np.mean(
                -labels * np.log(bounded_probabilities)
                - (1 - labels) * np.log1p(-bounded_probabilities)
            )
        )
        if not all(math.isfinite(value) for value in (ece, mce, brier, log_loss)):
            raise CalibrationInputError(
                f"Non-finite calibration metric for {experiment_id}"
            )
        metric_rows.append(
            {
                "experiment_id": experiment_id,
                "architecture": architecture,
                "horizontal_flip_enabled": flip,
                "sample_count": EXPECTED_SAMPLES,
                "ece_10_equal_width_bins": ece,
                "mce_10_equal_width_bins": mce,
                "calibration_intercept": calibration_intercept,
                "calibration_intercept_status": intercept_status,
                "calibration_slope": calibration_slope,
                "calibration_slope_status": slope_status,
                "joint_calibration_intercept": joint_intercept,
                "brier_score": brier,
                "binary_log_loss": log_loss,
            }
        )
    return metric_rows, bin_rows


def _csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    import io

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _build_report(
    metric_rows: list[dict[str, Any]],
    bin_rows: list[dict[str, Any]],
    hashes: dict[str, str],
    metadata: dict[str, Any],
) -> str:
    lines = [
        "# Exploratory development-validation calibration",
        "",
        "**These calibration results are exploratory, not an independent final",
        "performance estimate. Checkpoints were selected using validation ROC-AUC,",
        "so assessing calibration on the same validation set is subject to selection",
        "optimism. No inference, retraining, threshold optimization, or significance",
        "testing was performed by this analysis.**",
        "",
        f"- Scope: `{metadata['data_scope']}` / `{metadata['partition']}`",
        f"- Samples: {EXPECTED_SAMPLES} (222 positive, 222 negative)",
        f"- Configuration fingerprint: `{metadata['configuration_fingerprint']}`",
        f"- Split-manifest SHA-256: `{metadata['split_manifest_sha256']}`",
        f"- Image-integrity-manifest SHA-256: "
        f"`{metadata['image_integrity_manifest_sha256']}`",
        "",
        "## Definitions",
        "",
        "- Ten fixed equal-width bins partition `[0, 1]` into width-0.1 intervals; "
        "the final bin includes probability 1. Empty bins are retained in the bins CSV "
        "with blank means and are excluded from MCE.",
        "- ECE is `sum_b (n_b / N) * abs(observed_fraction_b - mean_probability_b)`. "
        "MCE is the maximum absolute gap over non-empty bins.",
        "- Calibration intercept (calibration-in-the-large) is the offset `a` fitted "
        "with slope fixed at 1 in `logit(P(Y=1)) = a + raw_logit`; it is found by "
        "solving the logistic likelihood score equation.",
        "- Calibration slope is the slope in an unpenalized logistic recalibration "
        "fit `logit(P(Y=1)) = a + b * raw_logit`. The reported slope is `b`; a "
        "separate joint-fit intercept is included for clarity. Singular, separated, "
        "or non-convergent fits are reported with a blank estimate and "
        "explicit status.",
        "- Brier score is the mean squared error of the original probabilities. "
        "Binary log loss is the mean Bernoulli negative log likelihood from the "
        "original probabilities, bounded to `[machine epsilon, 1 - machine "
        "epsilon]` only to keep endpoint losses finite.",
        "",
        "## Calibration metrics",
        "",
        "| Experiment | ECE | MCE | Intercept | Intercept status | Slope | "
        "Slope status | Brier | Log loss |",
        "|---|---:|---:|---:|---|---:|---|---:|---:|",
    ]
    for row in metric_rows:
        intercept = (
            f"{row['calibration_intercept']:.6f}"
            if row["calibration_intercept"] is not None
            else "NA"
        )
        slope = (
            f"{row['calibration_slope']:.6f}"
            if row["calibration_slope"] is not None
            else "NA"
        )
        lines.append(
            f"| {row['experiment_id']} | {row['ece_10_equal_width_bins']:.6f} | "
            f"{row['mce_10_equal_width_bins']:.6f} | {intercept} | "
            f"{row['calibration_intercept_status']} | {slope} | "
            f"{row['calibration_slope_status']} | {row['brier_score']:.6f} | "
            f"{row['binary_log_loss']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Calibration bins",
            "",
            "Rows below list each non-empty bin's count and observed/predicted mean; "
            "empty-bin rows remain in `validation_calibration_bins.csv`.",
            "",
            "| Experiment | Bin | Count | Mean predicted | Observed positive "
            "fraction |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in bin_rows:
        if row["count"] == 0:
            continue
        lines.append(
            f"| {row['experiment_id']} | {row['bin_index']} | {row['count']} | "
            f"{row['mean_predicted_probability']:.6f} | "
            f"{row['observed_positive_fraction']:.6f} |"
        )
    lines.extend(["", "## Input SHA-256", ""])
    lines.extend(f"- `{name}`: `{digest}`" for name, digest in sorted(hashes.items()))
    lines.append("")
    return "\n".join(lines)


def _plot_reliability(bin_rows: list[dict[str, Any]], path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise CalibrationInputError(
            "Reliability diagram generation requires matplotlib"
        ) from error

    figure, axis = plt.subplots(figsize=(8, 7))
    for experiment_id, _, _ in EXPERIMENTS:
        rows = [
            row
            for row in bin_rows
            if row["experiment_id"] == experiment_id and row["count"] > 0
        ]
        axis.plot(
            [row["mean_predicted_probability"] for row in rows],
            [row["observed_positive_fraction"] for row in rows],
            marker="o",
            label=experiment_id,
        )
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    axis.set(
        xlabel="Mean predicted probability",
        ylabel="Observed positive fraction",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.set_title("Validation reliability diagrams (exploratory)")
    axis.legend(fontsize="small", loc="best")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _write_outputs(
    output_dir: Path,
    *,
    metric_rows: list[dict[str, Any]],
    bin_rows: list[dict[str, Any]],
    report: str,
    output_metadata: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    destinations = {name: output_dir / name for name in OUTPUT_NAMES}
    existing = [path for path in destinations.values() if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite calibration outputs: {existing}")

    with tempfile.TemporaryDirectory(
        prefix=".validation-calibration-", dir=output_dir
    ) as temporary:
        temporary_root = Path(temporary)
        _plot_reliability(
            bin_rows, temporary_root / "validation_calibration_reliability.png"
        )
        payloads = {
            "validation_calibration_metrics.csv": _csv_bytes(metric_rows),
            "validation_calibration_bins.csv": _csv_bytes(bin_rows),
            "validation_calibration_report.md": report.encode("utf-8"),
            "validation_calibration_reliability.png": (
                temporary_root / "validation_calibration_reliability.png"
            ).read_bytes(),
            "validation_calibration_metadata.json": (
                json.dumps(output_metadata, indent=2, allow_nan=False) + "\n"
            ).encode("utf-8"),
        }
        for name, payload in payloads.items():
            (temporary_root / name).write_bytes(payload)
        for name in OUTPUT_NAMES:
            destination = destinations[name]
            if destination.exists():
                raise FileExistsError(
                    f"Refusing to overwrite calibration output: {destination}"
                )
            os.link(temporary_root / name, destination)


def main() -> int:
    args = _arguments()
    try:
        metadata, predictions, input_hashes = _load_inputs(args.input_dir)
        metric_rows, bin_rows = _calculate(predictions)
        report = _build_report(metric_rows, bin_rows, input_hashes, metadata)
        output_metadata = {
            "report_type": "exploratory_validation_calibration",
            "data_scope": metadata["data_scope"],
            "partition": metadata["partition"],
            "sample_count": EXPECTED_SAMPLES,
            "label_counts": {"negative": 222, "positive": 222},
            "bin_count": BIN_COUNT,
            "binning": "fixed equal-width bins over [0, 1], final bin includes 1",
            "ece_definition": (
                "sum over non-empty bins of (bin_count / sample_count) "
                "times absolute observed-positive-fraction minus mean-probability"
            ),
            "mce_definition": "maximum absolute calibration gap over non-empty bins",
            "calibration_intercept_definition": (
                "logistic offset with slope fixed at 1 against raw_logit"
            ),
            "calibration_slope_definition": (
                "unpenalized joint logistic fit of label against intercept and "
                "raw_logit"
            ),
            "binary_log_loss_definition": (
                "mean Bernoulli negative log likelihood from original probabilities, "
                "clipped only to float64 machine epsilon and one minus epsilon"
            ),
            "checkpoint_selection_metric": "validation_roc_auc",
            "interpretation": (
                "Exploratory only; checkpoints were selected using validation "
                "ROC-AUC, so results are not an independent final performance estimate."
            ),
            "formal_inference_performed": False,
            "threshold_optimized": False,
            "input_metadata": metadata,
            "input_sha256": input_hashes,
        }
        _write_outputs(
            args.output_dir,
            metric_rows=metric_rows,
            bin_rows=bin_rows,
            report=report,
            output_metadata=output_metadata,
        )
    except (CalibrationInputError, FileExistsError, OSError) as error:
        print(f"ERROR: {error}")
        return 2
    print(f"Calibration outputs written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
