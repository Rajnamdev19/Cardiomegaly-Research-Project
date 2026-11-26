"""Validation-only end-to-end explanation and CAR artifact generation."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from PIL import Image

from cardiomegaly.data.preprocessing import (
    PreprocessingConfig,
    build_image_transform,
    load_grayscale_rgb,
)
from cardiomegaly.evaluation.predictions import PredictionRecord
from cardiomegaly.explainability.car import calculate_cardiac_attention_ratio
from cardiomegaly.explainability.error_analysis import summarize_error_groups
from cardiomegaly.explainability.gradcam import generate_gradcam
from cardiomegaly.explainability.roi import (
    ROIConfiguration,
    create_ellipse_mask,
    save_roi_configuration,
)
from cardiomegaly.explainability.visualization import save_gradcam_visualizations
from cardiomegaly.models.base import TransferLearningModel


@dataclass(frozen=True)
class ExplainabilityArtifacts:
    """Paths for Grad-CAM, CAR, and error-group outputs."""

    gradcam_metadata: Path
    car_results: Path
    error_group_summary: Path
    roi_mask: Path
    roi_configuration: Path


def explain_validation_predictions(
    records: list[PredictionRecord],
    *,
    partition: str,
    model: TransferLearningModel,
    image_root: Path,
    preprocessing: PreprocessingConfig,
    roi_configuration: ROIConfiguration,
    experiment_identifier: str,
    checkpoint_sha256: str,
    augmentation: str = "no_flip",
    output_root: Path = Path("results"),
    device: str | torch.device = "cpu",
    explained_class: int | None = None,
    split_manifest_sha256: str | None = None,
    visualization_image_ids: frozenset[str] | None = None,
    source_image_sha256_by_id: Mapping[str, str] | None = None,
    original_partition_by_image_id: Mapping[str, str] | None = None,
    directory_label_by_image_id: Mapping[str, str] | None = None,
    probability_tolerance: float = 1e-5,
) -> ExplainabilityArtifacts:
    """Create explanation artifacts only for explicitly identified validation rows."""
    if partition != "validation":
        raise ValueError("Explainability artifacts are restricted to validation data")
    if roi_configuration.status != "FROZEN" or not roi_configuration.approval_status:
        raise ValueError("CAR requires an explicitly frozen ROI configuration")
    if roi_configuration.approval_record is None:
        raise ValueError("CAR requires a bound ROI approval record")
    if split_manifest_sha256 is not None and not re.fullmatch(
        r"[0-9a-f]{64}", split_manifest_sha256
    ):
        raise ValueError("split_manifest_sha256 must be a lowercase SHA-256")
    if (
        roi_configuration.image_height,
        roi_configuration.image_width,
    ) != preprocessing.image_size:
        raise ValueError("ROI and preprocessing image dimensions must match")
    if not experiment_identifier or not checkpoint_sha256:
        raise ValueError("experiment and checkpoint identifiers are required")
    if augmentation not in {"no_flip", "horizontal_flip"}:
        raise ValueError("augmentation must be no_flip or horizontal_flip")
    if not math.isfinite(probability_tolerance) or probability_tolerance < 0:
        raise ValueError("probability_tolerance must be finite and non-negative")
    image_ids = [record.image_id for record in records]
    if len(set(image_ids)) != len(image_ids):
        raise ValueError("Validation prediction image IDs must be unique")
    if source_image_sha256_by_id is not None:
        if set(source_image_sha256_by_id) != set(image_ids) or any(
            not re.fullmatch(r"[0-9a-f]{64}", digest)
            for digest in source_image_sha256_by_id.values()
        ):
            raise ValueError(
                "Validation source image hashes must cover every prediction ID"
            )
    if original_partition_by_image_id is not None and set(
        original_partition_by_image_id
    ) != set(image_ids):
        raise ValueError("Original partitions must cover every validation ID")
    if directory_label_by_image_id is not None and set(
        directory_label_by_image_id
    ) != set(image_ids):
        raise ValueError("Directory labels must cover every validation ID")
    if explained_class not in (None, 0, 1):
        raise ValueError("explained_class must be 0, 1, or None")
    summaries = summarize_error_groups(records)
    root = Path(output_root)
    values_directory = root / "car" / "values"
    masks_directory = root / "car" / "masks"
    values_directory.mkdir(parents=True, exist_ok=True)
    masks_directory.mkdir(parents=True, exist_ok=True)

    roi_config_path = root / "car" / "roi_configuration.json"
    save_roi_configuration(roi_configuration, roi_config_path)
    mask = create_ellipse_mask(
        roi_configuration.image_height,
        roi_configuration.image_width,
        roi_configuration.ellipse,
    )
    mask_path = masks_directory / (
        f"cardiac_roi_{roi_configuration.configuration_sha256[:12]}.png"
    )
    if mask_path.exists():
        raise FileExistsError(f"Refusing to overwrite ROI mask: {mask_path}")
    Image.fromarray(mask.numpy() * 255, mode="L").save(mask_path, format="PNG")

    transform = build_image_transform(preprocessing, training=False)
    image_directory = Path(image_root).resolve()
    metadata_rows: list[dict[str, object]] = []
    car_rows: list[dict[str, object]] = []
    for record in records:
        relative = Path(record.relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe validation image path: {record.relative_path}")
        source_path = (image_directory / relative).resolve()
        if not source_path.is_relative_to(image_directory):
            raise ValueError("Validation image path escapes image_root")
        original = load_grayscale_rgb(
            source_path,
            preprocessing.image_size,
        ).convert("L")
        tensor = transform(original.convert("RGB")).unsqueeze(0)
        cam = generate_gradcam(
            model,
            tensor,
            target_class=explained_class,
            checkpoint_identifier=experiment_identifier,
            checkpoint_sha256=checkpoint_sha256,
        )
        if record.classification_threshold != 0.5:
            raise ValueError(
                "Prediction record threshold must be 0.5 to match Grad-CAM "
                "predicted-class convention"
            )
        probability_difference = abs(
            cam.predicted_probability - record.predicted_probability
        )
        if probability_difference > probability_tolerance:
            raise ValueError(
                f"Checkpoint prediction does not match record for {record.image_id}"
            )
        if cam.predicted_class != record.predicted_label:
            raise ValueError(
                "Checkpoint predicted class does not match record for "
                f"{record.image_id}"
            )
        if cam.target_class != record.predicted_label and explained_class is None:
            raise RuntimeError("Default explanation target must be the predicted class")

        filename = _explanation_stem(
            model.architecture,
            experiment_identifier,
            record,
            cam.target_class,
        )
        image_paths = None
        if (
            visualization_image_ids is None
            or record.image_id in visualization_image_ids
        ):
            image_paths = save_gradcam_visualizations(
                original_grayscale=original,
                result=cam,
                output_root=root,
                filename_stem=filename,
            )
        car = calculate_cardiac_attention_ratio(
            cam.normalized_map,
            mask,
            epsilon=roi_configuration.epsilon,
        )
        metadata_rows.append(
            {
                "architecture": model.architecture,
                "augmentation": augmentation,
                "partition": partition,
                "final_partition": partition,
                "original_partition": (
                    ""
                    if original_partition_by_image_id is None
                    else original_partition_by_image_id[record.image_id]
                ),
                "directory_label": (
                    ""
                    if directory_label_by_image_id is None
                    else directory_label_by_image_id[record.image_id]
                ),
                "split_manifest_sha256": split_manifest_sha256 or "",
                "experiment_identifier": experiment_identifier,
                "checkpoint_sha256": checkpoint_sha256,
                "source_image_sha256": (
                    ""
                    if source_image_sha256_by_id is None
                    else source_image_sha256_by_id[record.image_id]
                ),
                "roi_geometry_sha256": roi_configuration.geometry_sha256,
                "roi_configuration_sha256": roi_configuration.configuration_sha256,
                "approval_record_sha256": (
                    roi_configuration.approval_record_sha256 or ""
                ),
                "approval_record_reference": (
                    roi_configuration.approval_record_reference or ""
                ),
                "image_id": record.image_id,
                "relative_path": record.relative_path,
                "true_label": record.true_label,
                "predicted_label": cam.predicted_class,
                "predicted_probability": record.predicted_probability,
                "classification_threshold": record.classification_threshold,
                "gradcam_forward_probability": cam.predicted_probability,
                "gradcam_probability_abs_diff": probability_difference,
                "prediction_group": record.prediction_group,
                "explained_class": cam.target_class,
                "raw_logit": record.raw_logit,
                "gradcam_forward_logit": cam.logit,
                "target_layer": cam.target_layer_name,
                "raw_map_path": (
                    "" if image_paths is None else str(image_paths["raw_map"])
                ),
                "normalized_map_path": (
                    ""
                    if image_paths is None
                    else str(image_paths["normalized_map"])
                ),
                "heatmap_path": (
                    "" if image_paths is None else str(image_paths["heatmap"])
                ),
                "original_path": (
                    "" if image_paths is None else str(image_paths["original"])
                ),
                "overlay_path": (
                    "" if image_paths is None else str(image_paths["overlay"])
                ),
            }
        )
        car_rows.append(
            {
                **metadata_rows[-1],
                "car": car,
                "roi_configuration_sha256": roi_configuration.configuration_sha256,
                "roi_status": roi_configuration.status,
            }
        )

    metadata_path = root / "gradcam" / "gradcam_metadata.json"
    _write_json_no_overwrite(
        metadata_path,
        {
            "partition": partition,
            "split_manifest_sha256": split_manifest_sha256 or "",
            "roi_geometry_sha256": roi_configuration.geometry_sha256,
            "roi_configuration_sha256": roi_configuration.configuration_sha256,
            "approval_record_sha256": roi_configuration.approval_record_sha256,
            "approval_record_reference": (
                roi_configuration.approval_record_reference
            ),
            "gradcam_probability_tolerance": probability_tolerance,
            "records": metadata_rows,
        },
    )
    car_path = values_directory / "car_results.csv"
    _write_csv_no_overwrite(car_path, car_rows)
    summary_path = values_directory / "error_group_summary.csv"
    _write_csv_no_overwrite(
        summary_path,
        [asdict(summary) for summary in summaries],
    )
    return ExplainabilityArtifacts(
        gradcam_metadata=metadata_path,
        car_results=car_path,
        error_group_summary=summary_path,
        roi_mask=mask_path,
        roi_configuration=roi_config_path,
    )


def _explanation_stem(
    architecture: str,
    experiment_identifier: str,
    record: PredictionRecord,
    explained_class: int,
) -> str:
    group = record.prediction_group
    raw = (
        f"{architecture}_{experiment_identifier}_{record.image_id}_"
        f"{group}_class{explained_class}_"
        f"{hashlib.sha256(record.relative_path.encode()).hexdigest()[:8]}"
    )
    return re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._")


def _write_json_no_overwrite(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except FileExistsError:
        raise FileExistsError(
            f"Refusing to overwrite explainability JSON: {path}"
        ) from None


def _write_csv_no_overwrite(
    path: Path,
    rows: list[dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        columns: tuple[str, ...] = (
            "architecture",
            "experiment_identifier",
            "image_id",
            "prediction_group",
            "car",
            "roi_configuration_sha256",
        )
    else:
        columns = tuple(rows[0])
    try:
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    except FileExistsError:
        raise FileExistsError(
            f"Refusing to overwrite explainability CSV: {path}"
        ) from None
