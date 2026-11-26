"""Generate report-only ROI review figures and validation Grad-CAM examples."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import zipfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torchvision
from PIL import Image, ImageDraw, ImageFont

from cardiomegaly.data.configuration import load_data_pipeline_config
from cardiomegaly.data.preprocessing import (
    build_image_transform,
    load_grayscale_rgb,
)
from cardiomegaly.explainability.gradcam import generate_gradcam
from cardiomegaly.explainability.visualization import save_gradcam_visualizations
from cardiomegaly.models.factory import create_model
from cardiomegaly.training.checkpoint import CheckpointManager

ROOT = Path(__file__).resolve().parents[1]
VALIDATION_ARCHIVE = (
    ROOT
    / "cloud"
    / "kaggle"
    / "validation_outputs"
    / "backups"
    / "validation_analysis_bundle.zip"
)
RUN_ROOT = ROOT / "results" / "stage13_experiment_runs"
OUTPUT_ROOT = ROOT / "results" / "gradcam" / "stage14_review_examples"
REPORT_EVIDENCE = ROOT / "docs" / "comprehensive_report" / "evidence"
REPORT_FIGURES = ROOT / "docs" / "comprehensive_report" / "figures" / "gradcam"
REPORT_TABLE = REPORT_EVIDENCE / "gradcam_validation_examples.csv"
REPORT_MANIFEST = REPORT_EVIDENCE / "gradcam_validation_generation.json"

EXPERIMENTS = (
    ("resnet18", "resnet18_no_flip_84379f5ec71e", False),
    ("resnet18", "resnet18_horizontal_flip_06a436565256", True),
    ("efficientnet_b0", "efficientnet_b0_no_flip_172a343a928e", False),
    ("efficientnet_b0", "efficientnet_b0_horizontal_flip_6a975bd7d674", True),
    ("mobilenet_v2", "mobilenet_v2_no_flip_42c7dd238088", False),
    ("mobilenet_v2", "mobilenet_v2_horizontal_flip_98e1f9823674", True),
)

CSV_FIELDS = (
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
    "checkpoint_sha256",
    "gradcam_logit",
    "gradcam_probability",
    "explained_class",
    "target_layer",
    "raw_map_path",
    "normalized_map_path",
    "original_path",
    "heatmap_path",
    "overlay_path",
    "report_figure_path",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_validation_predictions() -> tuple[
    dict[str, dict[str, dict[str, str]]], dict[str, Any], dict[str, str]
]:
    archive_hash = sha256_file(VALIDATION_ARCHIVE)
    with zipfile.ZipFile(VALIDATION_ARCHIVE) as archive:
        metadata_bytes = archive.read("validation_inference_metadata.json")
        metadata = json.loads(metadata_bytes)
        if metadata.get("partition") != "validation":
            raise ValueError("The archived prediction metadata is not validation-only")
        expected_hashes = metadata.get("checkpoint_sha256")
        if not isinstance(expected_hashes, dict):
            raise ValueError("Validation metadata lacks checkpoint hashes")

        predictions: dict[str, dict[str, dict[str, str]]] = {}
        member_hashes: dict[str, str] = {}
        for architecture, experiment_id, _flip in EXPERIMENTS:
            member_name = f"{experiment_id}.validation_predictions.csv"
            member_bytes = archive.read(member_name)
            member_hashes[member_name] = hashlib.sha256(member_bytes).hexdigest()
            reader = csv.DictReader(io.StringIO(member_bytes.decode("utf-8-sig")))
            rows = list(reader)
            by_id: dict[str, dict[str, str]] = {}
            for row in rows:
                image_id = row["image_id"]
                if image_id in by_id:
                    raise ValueError(f"Duplicate validation image ID: {image_id}")
                if row["experiment_id"] != experiment_id:
                    raise ValueError(f"Prediction experiment mismatch: {member_name}")
                if row["architecture"] != architecture:
                    raise ValueError(f"Prediction architecture mismatch: {member_name}")
                relative_path = Path(row["relative_path"])
                if (
                    relative_path.is_absolute()
                    or ".." in relative_path.parts
                    or len(relative_path.parts) < 4
                    or relative_path.parts[1] != "train"
                ):
                    raise ValueError(
                        f"Expected a training-source validation path: "
                        f"{row['relative_path']}"
                    )
                by_id[image_id] = row
            predictions[experiment_id] = by_id
    return (
        predictions,
        metadata,
        {
            "archive_sha256": archive_hash,
            "metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
            **member_hashes,
        },
    )


def select_validation_examples(
    predictions: Mapping[str, Mapping[str, Mapping[str, str]]],
) -> dict[int, dict[str, str]]:
    common_ids = set.intersection(
        *(set(predictions[experiment_id]) for _, experiment_id, _ in EXPERIMENTS)
    )
    selected: dict[int, dict[str, str]] = {}
    for label in (0, 1):
        matching = sorted(
            image_id
            for image_id in common_ids
            if all(
                int(predictions[experiment_id][image_id]["true_label"]) == label
                for _, experiment_id, _ in EXPERIMENTS
            )
        )
        if not matching:
            raise ValueError(f"No shared validation example for label {label}")
        image_id = matching[0]
        rows = [
            predictions[experiment_id][image_id] for _, experiment_id, _ in EXPERIMENTS
        ]
        if len({row["relative_path"] for row in rows}) != 1:
            raise ValueError(f"Validation path differs across predictions: {image_id}")
        relative_path = rows[0]["relative_path"]
        directory_label = Path(relative_path).parts[-2]
        if directory_label not in {"false", "true"}:
            raise ValueError(f"Unexpected operational label in {relative_path}")
        if (directory_label == "true") != (label == 1):
            raise ValueError(f"Prediction label conflicts with directory: {image_id}")
        selected[label] = {
            "image_id": image_id,
            "relative_path": relative_path,
            "directory_label": directory_label,
            "true_label": str(label),
        }
    return selected


def load_font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def render_architecture_sheet(
    destination: Path,
    architecture: str,
    label: int,
    selected: Mapping[int, Mapping[str, str]],
    row_outputs: Mapping[tuple[str, str], Mapping[str, str]],
) -> None:
    panel_size = 228
    margin = 20
    header_height = 112
    row_label_height = 46
    panel_label_height = 30
    gap = 14
    width = 3 * panel_size + 4 * margin + 2 * gap
    height = header_height + 2 * (
        row_label_height + panel_size + panel_label_height + margin
    )
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    title_font = load_font(20)
    label_font = load_font(15)
    provenance_font = load_font(13)
    example = selected[label]
    draw.text(
        (margin, 5),
        f"Validation-only Grad-CAM - {architecture} - directory label "
        f"{example['directory_label']}",
        fill="black",
        font=title_font,
    )
    draw.text(
        (margin, 32),
        f"Original image ID: {example['image_id']}",
        fill="black",
        font=provenance_font,
    )
    draw.text(
        (margin, 49),
        f"Original dataset-relative path: {example['relative_path']}",
        fill="black",
        font=provenance_font,
    )
    draw.text(
        (margin, 66),
        "Final partition (split manifest): validation",
        fill="black",
        font=provenance_font,
    )
    column_names = ("Original image", "Grad-CAM heatmap", "Heatmap overlay")
    for column, name in enumerate(column_names):
        x = margin + column * (panel_size + gap)
        draw.text((x, 88), name, fill="black", font=label_font)

    for row_index, (experiment_id, flip) in enumerate(
        (
            (next(i for a, i, f in EXPERIMENTS if a == architecture and not f), False),
            (next(i for a, i, f in EXPERIMENTS if a == architecture and f), True),
        )
    ):
        record = row_outputs[(experiment_id, example["image_id"])]
        y = header_height + row_index * (
            row_label_height + panel_size + panel_label_height + margin
        )
        condition = "Horizontal Flip" if flip else "No Flip"
        row_text = (
            f"{condition} | saved prediction={record['predicted_label']} | "
            f"P(label 1)={float(record['positive_probability']):.6f} | "
            f"Grad-CAM target={record['explained_class']}"
        )
        draw.text((margin, y), row_text, fill="black", font=label_font)
        paths = (
            Path(record["original_path"]),
            Path(record["heatmap_path"]),
            Path(record["overlay_path"]),
        )
        for column, path in enumerate(paths):
            with Image.open(path) as source:
                image = source.convert("RGB").resize(
                    (panel_size, panel_size),
                    resample=Image.Resampling.NEAREST,
                )
            x = margin + column * (panel_size + gap)
            image_y = y + row_label_height
            sheet.paste(image, (x, image_y))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        sheet.save(stream, format="PNG", dpi=(300, 300))


def main() -> int:
    for path in (OUTPUT_ROOT, REPORT_TABLE, REPORT_MANIFEST):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite report evidence: {path}")
    if not VALIDATION_ARCHIVE.is_file():
        raise FileNotFoundError(VALIDATION_ARCHIVE)

    predictions, inference_metadata, source_hashes = read_validation_predictions()
    selected = select_validation_examples(predictions)
    data_config = load_data_pipeline_config(ROOT / "configs" / "experiment.toml")
    transform = build_image_transform(data_config.preprocessing, training=False)
    output_root = OUTPUT_ROOT
    output_root.mkdir(parents=True, exist_ok=False)

    csv_rows: list[dict[str, str]] = []
    row_outputs: dict[tuple[str, str], dict[str, str]] = {}
    checkpoint_hashes: dict[str, str] = {}
    image_hashes: dict[str, str] = {}
    for architecture, experiment_id, flip in EXPERIMENTS:
        experiment_directory = RUN_ROOT / experiment_id
        summary = json.loads(
            (experiment_directory / "experiment_summary.json").read_text(
                encoding="utf-8"
            )
        )
        if (
            summary.get("experiment_id") != experiment_id
            or summary.get("architecture") != architecture
            or summary.get("horizontal_flip_enabled") is not flip
        ):
            raise ValueError(f"Frozen experiment summary mismatch: {experiment_id}")

        checkpoint_path = experiment_directory / "best_overall.pth"
        checkpoint_hash = sha256_file(checkpoint_path)
        if (
            inference_metadata["checkpoint_sha256"].get(experiment_id)
            != checkpoint_hash
        ):
            raise ValueError(f"Checkpoint hash mismatch: {experiment_id}")
        checkpoint_hashes[experiment_id] = checkpoint_hash
        payload = CheckpointManager().load(checkpoint_path, map_location="cpu")
        if (
            payload.get("architecture") != architecture
            or payload.get("experiment_id") != experiment_id
        ):
            raise ValueError(f"Checkpoint identity mismatch: {experiment_id}")
        state_dict = payload.get("model_state_dict")
        if not isinstance(state_dict, dict):
            raise ValueError(f"Checkpoint lacks model_state_dict: {experiment_id}")
        model = create_model(architecture, pretrained=False, device="cpu")
        model.load_state_dict(state_dict, strict=True)
        model.eval()

        for _, example in selected.items():
            prediction = predictions[experiment_id][example["image_id"]]
            source_path = (
                data_config.dataset_root / example["relative_path"]
            ).resolve()
            if not source_path.is_relative_to(data_config.dataset_root.resolve()):
                raise ValueError("Validation image path escapes dataset root")
            if not source_path.is_file():
                raise FileNotFoundError(f"Missing validation image: {source_path}")
            image_hashes[example["image_id"]] = sha256_file(source_path)
            original = load_grayscale_rgb(
                source_path,
                data_config.preprocessing.image_size,
            ).convert("L")
            inputs = transform(original.convert("RGB")).unsqueeze(0)
            cam = generate_gradcam(
                model,
                inputs,
                checkpoint_identifier=experiment_id,
                checkpoint_sha256=checkpoint_hash,
            )
            archived_probability = float(prediction["positive_probability"])
            if cam.predicted_class != int(
                prediction["predicted_label"]
            ) or not math.isclose(
                cam.predicted_probability,
                archived_probability,
                rel_tol=0.0,
                abs_tol=1e-4,
            ):
                raise ValueError(
                    f"Frozen checkpoint output does not match archived validation "
                    f"prediction for {experiment_id}, {example['image_id']}"
                )

            safe_id = example["image_id"].replace("/", "_")
            stem = f"{experiment_id}_{safe_id}_target{cam.target_class}"
            saved = save_gradcam_visualizations(
                original_grayscale=original,
                result=cam,
                output_root=output_root,
                filename_stem=stem,
            )
            report_figure = (
                Path("figures")
                / "gradcam"
                / f"gradcam_{architecture}_{example['directory_label']}_validation.png"
            )
            record = {
                **prediction,
                "experiment_id": experiment_id,
                "architecture": architecture,
                "horizontal_flip_enabled": str(flip).lower(),
                "checkpoint_sha256": checkpoint_hash,
                "gradcam_logit": f"{cam.logit:.12g}",
                "gradcam_probability": f"{cam.predicted_probability:.12g}",
                "explained_class": str(cam.target_class),
                "target_layer": cam.target_layer_name,
                "raw_map_path": saved["raw_map"].relative_to(ROOT).as_posix(),
                "normalized_map_path": saved["normalized_map"]
                .relative_to(ROOT)
                .as_posix(),
                "original_path": saved["original"].relative_to(ROOT).as_posix(),
                "heatmap_path": saved["heatmap"].relative_to(ROOT).as_posix(),
                "overlay_path": saved["overlay"].relative_to(ROOT).as_posix(),
                "report_figure_path": report_figure.as_posix(),
            }
            row_outputs[(experiment_id, example["image_id"])] = record
            csv_rows.append(record)

    for architecture in ("resnet18", "efficientnet_b0", "mobilenet_v2"):
        for label in (0, 1):
            destination = REPORT_FIGURES / (
                f"gradcam_{architecture}_{selected[label]['directory_label']}_validation.png"
            )
            render_architecture_sheet(
                destination,
                architecture,
                label,
                selected,
                row_outputs,
            )

    REPORT_EVIDENCE.mkdir(parents=True, exist_ok=True)
    with REPORT_TABLE.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(csv_rows)

    manifest = {
        "report_type": "Stage 14 validation-only Grad-CAM figure generation",
        "status": "GENERATED",
        "partition": "validation",
        "classification_evaluation_rerun": False,
        "training_performed": False,
        "held_out_test_images_accessed": False,
        "CAR_analysis_performed": False,
        "model_selection_or_tuning_performed": False,
        "target_class_policy": "the archived predicted class for that checkpoint",
        "example_selection": (
            "Lexicographically smallest shared validation image ID for each "
            "true binary label; selection did not use prediction correctness "
            "or Grad-CAM maps."
        ),
        "selected_examples": list(selected.values()),
        "validation_prediction_archive": (
            "cloud/kaggle/validation_outputs/backups/validation_analysis_bundle.zip"
        ),
        "source_hashes": source_hashes,
        "split_manifest": "data/manifests/split_manifest.csv",
        "split_manifest_sha256": sha256_file(
            ROOT / "data" / "manifests" / "split_manifest.csv"
        ),
        "experiment_configuration": "configs/experiment.toml",
        "experiment_configuration_sha256": sha256_file(
            ROOT / "configs" / "experiment.toml"
        ),
        "experiments": [
            {
                "architecture": architecture,
                "experiment_id": experiment_id,
                "horizontal_flip_enabled": flip,
                "checkpoint_path": (
                    Path("results")
                    / "stage13_experiment_runs"
                    / experiment_id
                    / "best_overall.pth"
                ).as_posix(),
                "checkpoint_sha256": checkpoint_hashes[experiment_id],
            }
            for architecture, experiment_id, flip in EXPERIMENTS
        ],
        "source_image_sha256": image_hashes,
        "generation_script": Path(__file__).relative_to(ROOT).as_posix(),
        "generation_script_sha256": sha256_file(Path(__file__)),
        "runtime": {
            "python": __import__("platform").python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "device": "cpu",
        },
        "outputs": {
            "example_table": "evidence/gradcam_validation_examples.csv",
            "figures": [
                (
                    Path("figures")
                    / "gradcam"
                    / f"gradcam_{architecture}_{directory}_validation.png"
                ).as_posix()
                for architecture in ("resnet18", "efficientnet_b0", "mobilenet_v2")
                for directory in ("false", "true")
            ],
            "maps_and_overlays": "results/gradcam/stage14_review_examples/",
        },
        "limitations": [
            "The examples are illustrative validation samples, not a population "
            "summary.",
            "Grad-CAM does not establish clinical reasoning, correct anatomical "
            "localization, or diagnostic correctness.",
            "The outputs were not used to select models, alter predictions, or "
            "tune the ROI.",
            "No CAR values were calculated because the ROI remains unapproved.",
        ],
        "generated_at_utc": datetime.now(UTC).isoformat(),
    }
    REPORT_MANIFEST.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (OUTPUT_ROOT / "gradcam_validation_generation.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Generated {len(csv_rows)} validation-only Grad-CAM records.")
    print(f"Example table: {REPORT_TABLE}")
    print(f"Generation manifest: {REPORT_MANIFEST}")
    print(f"Report figures: {REPORT_FIGURES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
