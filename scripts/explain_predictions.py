"""Generate development-only Grad-CAM/CAR artifacts from validation predictions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from cardiomegaly.data.configuration import load_data_pipeline_config
from cardiomegaly.evaluation.predictions import PredictionRecord
from cardiomegaly.explainability.pipeline import explain_validation_predictions
from cardiomegaly.explainability.roi import load_roi_configuration
from cardiomegaly.models.factory import create_model
from cardiomegaly.training.checkpoint import CheckpointManager


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Explain validation predictions only; test partition is rejected."
    )
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--experiment-directory", type=Path, required=True)
    parser.add_argument("--roi-config", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.toml"))
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--explained-class", type=int, choices=(0, 1))
    args = parser.parse_args()

    metadata = _read_json(args.metadata)
    if metadata.get("partition") != "validation":
        raise ValueError("Explanation CLI accepts validation predictions only")
    summary = _read_json(args.experiment_directory / "experiment_summary.json")
    architecture = summary.get("architecture")
    experiment_id = summary.get("experiment_id")
    if not isinstance(architecture, str) or not isinstance(experiment_id, str):
        raise ValueError("Experiment summary lacks architecture or experiment_id")
    if (
        metadata.get("architecture") != architecture
        or metadata.get("experiment_id") != experiment_id
    ):
        raise ValueError("Prediction metadata does not match the selected experiment")
    payload = CheckpointManager().load(
        args.experiment_directory / "best_overall.pth",
        map_location="cpu",
    )
    if (
        payload.get("architecture") != architecture
        or payload.get("experiment_id") != experiment_id
    ):
        raise ValueError("Selected checkpoint does not match experiment summary")
    state_dict = payload.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("Selected checkpoint lacks model_state_dict")
    model = create_model(architecture, pretrained=False, device=args.device)
    model.load_state_dict(state_dict, strict=True)

    data_configuration = load_data_pipeline_config(args.config)
    roi_configuration = load_roi_configuration(args.roi_config)
    records = _read_predictions(args.predictions)
    artifacts = explain_validation_predictions(
        records,
        partition=str(metadata["partition"]),
        model=model,
        image_root=data_configuration.dataset_root,
        preprocessing=data_configuration.preprocessing,
        roi_configuration=roi_configuration,
        experiment_identifier=experiment_id,
        checkpoint_sha256=_sha256_file(args.experiment_directory / "best_overall.pth"),
        output_root=args.output_root,
        device=args.device,
        explained_class=args.explained_class,
    )
    print(f"Grad-CAM metadata: {artifacts.gradcam_metadata}")
    print(f"CAR results: {artifacts.car_results}")
    print(f"Error-group summary: {artifacts.error_group_summary}")
    return 0


def _read_predictions(path: Path) -> list[PredictionRecord]:
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        return [
            PredictionRecord(
                image_id=row["image_id"],
                relative_path=row["relative_path"],
                true_label=int(row["true_label"]),
                predicted_probability=float(row["predicted_probability"]),
                predicted_label=int(row["predicted_label"]),
                classification_threshold=float(row["classification_threshold"]),
                prediction_group=row["prediction_group"],
            )
            for row in rows
        ]
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"Cannot read validation predictions {path}: {error}"
        ) from error


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read JSON artifact {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"JSON artifact must contain an object: {path}")
    return payload


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
