"""Synthetic Grad-CAM, ROI, CAR, review, and error-group tests."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn

from cardiomegaly.evaluation.predictions import PredictionRecord
from cardiomegaly.explainability.car import calculate_cardiac_attention_ratio
from cardiomegaly.explainability.error_analysis import summarize_error_groups
from cardiomegaly.explainability.gradcam import (
    TARGET_LAYER_PATHS,
    generate_gradcam,
    normalize_activation_map,
    resolve_target_layer,
)
from cardiomegaly.explainability.roi import (
    EllipseParameters,
    ROIConfiguration,
    assert_narrow_candidate_1,
    create_ellipse_mask,
    create_researcher_reported_verbal_approval,
    freeze_roi_configuration,
    load_roi_configuration,
    save_roi_configuration,
)
from cardiomegaly.explainability.roi_comparison import (
    create_roi_comparison_package,
)
from cardiomegaly.explainability.roi_human_review import (
    create_final_roi_review_package,
)
from cardiomegaly.explainability.roi_review import create_roi_review_artifacts
from cardiomegaly.models.base import TransferLearningModel


class _ToyBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer4 = nn.Sequential(
            nn.Conv2d(3, 2, kernel_size=1, bias=False),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(2, 1)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.fc(self.pool(self.layer4(inputs)).flatten(1))


def _toy_model() -> TransferLearningModel:
    return TransferLearningModel(
        architecture="resnet18",
        backbone=_ToyBackbone(),
        classifier_path="fc",
        fine_tuning_modules=("layer4",),
    )


def _roi(status: str = "PROVISIONAL") -> ROIConfiguration:
    return ROIConfiguration(
        ellipse=EllipseParameters(
            center_x=0.5,
            center_y=0.5,
            radius_x=0.4,
            radius_y=0.4,
        ),
        image_width=8,
        image_height=8,
        epsilon=1e-8,
        status=status,
    )


def _frozen_roi(configuration: ROIConfiguration) -> ROIConfiguration:
    approval = create_researcher_reported_verbal_approval(
        configuration,
        record_entry_date="2026-01-02",
    )
    return freeze_roi_configuration(
        configuration,
        approval_record=approval,
        approval_record_reference="tests/approval.json",
        expected_geometry_sha256=approval.approved_geometry_sha256,
        expected_configuration_sha256=approval.approved_configuration_sha256,
    )


class GradCAMTests(unittest.TestCase):
    def test_target_layer_adapters_match_architecture_contract(self) -> None:
        self.assertEqual(
            TARGET_LAYER_PATHS,
            {
                "resnet18": "layer4.1",
                "efficientnet_b0": "features.8",
                "mobilenet_v2": "features.18",
            },
        )
        self.assertIsInstance(resolve_target_layer(_toy_model()), nn.Module)

    def test_production_target_layers_return_spatial_activations_without_weights(
        self,
    ) -> None:
        from cardiomegaly.models.factory import create_model

        for architecture in TARGET_LAYER_PATHS:
            with self.subTest(architecture=architecture):
                model = create_model(architecture, pretrained=False, device="cpu")
                layer = resolve_target_layer(model)
                captured: list[Tensor] = []
                handle = layer.register_forward_hook(
                    lambda _module, _inputs, output, target=captured: target.append(
                        output
                    )
                )
                try:
                    with torch.no_grad():
                        model(torch.zeros(1, 3, 128, 128))
                finally:
                    handle.remove()
                self.assertEqual(len(captured), 1)
                self.assertEqual(captured[0].ndim, 4)
                self.assertEqual(captured[0].shape[0], 1)
                self.assertGreater(captured[0].shape[1], 0)
                self.assertGreater(captured[0].shape[2], 1)
                self.assertGreater(captured[0].shape[3], 1)

    def test_positive_and_negative_class_maps_and_metadata(self) -> None:
        model = _toy_model()
        inputs = torch.rand(1, 3, 8, 8)

        positive = generate_gradcam(
            model,
            inputs,
            target_class=1,
            checkpoint_identifier="run-1",
            checkpoint_sha256="abc123",
        )
        negative = generate_gradcam(model, inputs, target_class=0)

        self.assertEqual(positive.raw_map.shape, (8, 8))
        self.assertEqual(positive.normalized_map.shape, (8, 8))
        self.assertTrue(torch.isfinite(positive.raw_map).all())
        self.assertTrue(torch.all(positive.raw_map >= 0))
        self.assertTrue(torch.all(positive.normalized_map >= 0))
        self.assertTrue(torch.all(positive.normalized_map <= 1))
        self.assertEqual(positive.target_class, 1)
        self.assertEqual(negative.target_class, 0)
        self.assertEqual(positive.target_layer_name, "layer4.1")
        self.assertEqual(positive.checkpoint_identifier, "run-1")
        self.assertEqual(positive.checkpoint_sha256, "abc123")

    def test_default_target_is_predicted_class_and_no_parameter_grads_accumulate(
        self,
    ) -> None:
        model = _toy_model()
        for parameter in model.parameters():
            parameter.grad = None

        result = generate_gradcam(model, torch.rand(1, 3, 8, 8))

        self.assertEqual(result.target_class, result.predicted_class)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        self.assertFalse(model.training)

    def test_hook_is_removed_after_forward_failure(self) -> None:
        model = _toy_model()
        model.backbone.fc = _FailingLinear()

        with self.assertRaisesRegex(RuntimeError, "synthetic forward failure"):
            generate_gradcam(model, torch.rand(1, 3, 8, 8), target_class=1)

        self.assertEqual(len(model.backbone.layer4[1]._forward_hooks), 0)

    def test_normalization_handles_zero_and_rejects_nonfinite(self) -> None:
        zero = normalize_activation_map(torch.zeros(4, 4))

        self.assertTrue(torch.equal(zero, torch.zeros_like(zero)))
        with self.assertRaisesRegex(ValueError, "finite"):
            normalize_activation_map(torch.tensor([[float("nan")]]))


class _FailingLinear(nn.Module):
    def forward(self, inputs: Tensor) -> Tensor:
        raise RuntimeError("synthetic forward failure")


class ROITests(unittest.TestCase):
    def test_ellipse_mask_has_dimensions_binary_values_and_expected_center(
        self,
    ) -> None:
        mask = create_ellipse_mask(8, 8, _roi().ellipse)

        self.assertEqual(tuple(mask.shape), (8, 8))
        self.assertTrue(torch.all((mask == 0) | (mask == 1)))
        self.assertEqual(int(mask[3, 3]), 1)
        self.assertEqual(int(mask[0, 0]), 0)

    def test_invalid_dimensions_or_ellipse_parameters_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            create_ellipse_mask(0, 8, _roi().ellipse)
        invalid_parameters = (
            (0.5, 0.5, 0.0, 0.2),
            (1.1, 0.5, 0.2, 0.2),
            (0.5, 0.5, float("nan"), 0.2),
            (0.9, 0.5, 0.2, 0.2),
        )
        for parameters in invalid_parameters:
            with self.subTest(parameters=parameters):
                with self.assertRaises(ValueError):
                    EllipseParameters(*parameters)

    def test_roi_configuration_roundtrip_hash_and_explicit_freeze(self) -> None:
        provisional = _roi()
        self.assertEqual(provisional.status, "PROVISIONAL")
        self.assertNotEqual(provisional.configuration_sha256, "")

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "roi.json"
            save_roi_configuration(provisional, path)
            loaded = load_roi_configuration(path)
            approval = create_researcher_reported_verbal_approval(
                loaded,
                record_entry_date="2026-01-01",
            )
            frozen = freeze_roi_configuration(
                loaded,
                approval_record=approval,
                approval_record_reference="roi_approval.json",
                expected_geometry_sha256=approval.approved_geometry_sha256,
                expected_configuration_sha256=approval.approved_configuration_sha256,
            )
            self.assertEqual(frozen.status, "FROZEN")
            self.assertTrue(frozen.approval_status)
            self.assertEqual(
                frozen.configuration_sha256,
                provisional.configuration_sha256,
            )
            self.assertEqual(frozen.geometry_sha256, provisional.geometry_sha256)
            self.assertEqual(frozen.review_date, None)
            self.assertEqual(frozen.review_image_ids, ())
            self.assertIsNone(frozen.approval_record.reviewer_name)
            self.assertIsNone(frozen.approval_record.written_signature)
            frozen_path = Path(temporary) / "frozen.json"
            save_roi_configuration(frozen, frozen_path)
            loaded_frozen = load_roi_configuration(frozen_path)
            self.assertEqual(loaded_frozen.status, "FROZEN")
            self.assertEqual(
                loaded_frozen.approval_record_sha256,
                approval.approval_record_sha256,
            )
            with self.assertRaises(FileExistsError):
                save_roi_configuration(frozen, path)
        with self.assertRaisesRegex(ValueError, "explicit ROI approval"):
            ROIConfiguration(
                ellipse=EllipseParameters(0.5, 0.5, 0.4, 0.4),
                image_width=8,
                image_height=8,
                epsilon=1e-8,
                status="FROZEN",
                review_image_ids=("image-a",),
                review_date="2026-01-01",
                approval_status=True,
            )

    def test_approval_metadata_does_not_change_geometry_or_config_hash(self) -> None:
        candidate = _roi()
        first_record = create_researcher_reported_verbal_approval(
            candidate,
            record_entry_date="2026-01-01",
        )
        second_record = create_researcher_reported_verbal_approval(
            candidate,
            record_entry_date="2026-01-02",
        )
        first = freeze_roi_configuration(
            candidate,
            approval_record=first_record,
            approval_record_reference="approval-one.json",
            expected_geometry_sha256=first_record.approved_geometry_sha256,
            expected_configuration_sha256=first_record.approved_configuration_sha256,
        )
        second = freeze_roi_configuration(
            candidate,
            approval_record=second_record,
            approval_record_reference="approval-two.json",
            expected_geometry_sha256=second_record.approved_geometry_sha256,
            expected_configuration_sha256=second_record.approved_configuration_sha256,
        )

        self.assertEqual(first.geometry_sha256, second.geometry_sha256)
        self.assertEqual(first.configuration_sha256, second.configuration_sha256)
        self.assertNotEqual(
            first.approval_record_sha256,
            second.approval_record_sha256,
        )

    def test_freeze_rejects_geometry_and_approval_binding_mismatches(self) -> None:
        candidate = _roi()
        approval = create_researcher_reported_verbal_approval(
            candidate,
            record_entry_date="2026-01-02",
        )
        with self.assertRaisesRegex(ValueError, "geometry SHA-256"):
            freeze_roi_configuration(
                candidate,
                approval_record=approval,
                approval_record_reference="approval.json",
                expected_geometry_sha256="0" * 64,
                expected_configuration_sha256=approval.approved_configuration_sha256,
            )
        changed = ROIConfiguration(
            ellipse=EllipseParameters(0.5, 0.5, 0.3, 0.4),
            image_width=8,
            image_height=8,
            epsilon=1e-8,
        )
        with self.assertRaisesRegex(ValueError, "geometry SHA-256"):
            freeze_roi_configuration(
                changed,
                approval_record=approval,
                approval_record_reference="approval.json",
                expected_geometry_sha256=approval.approved_geometry_sha256,
                expected_configuration_sha256=approval.approved_configuration_sha256,
            )

    def test_legacy_provisional_hash_is_verified_without_rewriting(self) -> None:
        candidate_path = (
            Path(__file__).resolve().parents[1]
            / "fixtures"
            / "legacy_roi_candidate.json"
        )
        original_bytes = candidate_path.read_bytes()
        candidate = load_roi_configuration(candidate_path)

        self.assertEqual(
            candidate.configuration_sha256,
            "536a5a4987b1d02a89a3161748233b21ab68d9f469d501ae96964d924381927d",
        )
        self.assertEqual(candidate.status, "PROVISIONAL")
        self.assertEqual(candidate.geometry_payload["mask_pixels"], 4540)
        self.assertEqual(candidate_path.read_bytes(), original_bytes)
        with self.assertRaisesRegex(ValueError, "Narrow Candidate 1"):
            assert_narrow_candidate_1(_roi())


class CardiacAttentionRatioTests(unittest.TestCase):
    def test_known_activation_energy_ratio(self) -> None:
        activation = torch.tensor([[0.5, 0.0], [0.5, 1.0]])
        mask = torch.tensor([[1, 0], [0, 1]])

        result = calculate_cardiac_attention_ratio(
            activation,
            mask,
            epsilon=1e-8,
        )

        self.assertAlmostEqual(result, 3.0 / 4.0)
        self.assertGreaterEqual(result, 0.0)
        self.assertLessEqual(result, 1.0)

    def test_zero_activation_empty_mask_and_full_mask(self) -> None:
        activation = torch.ones(3, 3)

        self.assertEqual(
            calculate_cardiac_attention_ratio(
                torch.zeros_like(activation),
                torch.ones_like(activation),
            ),
            0.0,
        )
        self.assertEqual(
            calculate_cardiac_attention_ratio(
                activation,
                torch.zeros_like(activation),
            ),
            0.0,
        )
        self.assertAlmostEqual(
            calculate_cardiac_attention_ratio(
                activation,
                torch.ones_like(activation),
                epsilon=1e-12,
            ),
            1.0,
        )

    def test_invalid_maps_masks_shapes_and_epsilon_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "binary"):
            calculate_cardiac_attention_ratio(
                torch.ones(2, 2),
                torch.tensor([[0, 1], [1, 2]]),
            )
        with self.assertRaisesRegex(ValueError, "same shape"):
            calculate_cardiac_attention_ratio(torch.ones(2, 2), torch.ones(1, 4))
        with self.assertRaisesRegex(ValueError, "finite"):
            calculate_cardiac_attention_ratio(
                torch.tensor([[float("inf")]]),
                torch.ones(1, 1),
            )
        with self.assertRaisesRegex(ValueError, "epsilon"):
            calculate_cardiac_attention_ratio(
                torch.ones(1, 1),
                torch.ones(1, 1),
                epsilon=0,
            )


class ErrorGroupTests(unittest.TestCase):
    def test_all_prediction_groups_are_summarized_without_fabrication(self) -> None:
        records = [
            PredictionRecord("a", "a.png", 1, 0.9, 1, 0.5, "TP"),
            PredictionRecord("b", "b.png", 0, 0.1, 0, 0.5, "TN"),
            PredictionRecord("c", "c.png", 0, 0.8, 1, 0.5, "FP"),
        ]

        summary = summarize_error_groups(records)

        self.assertEqual(
            {row.group: row.count for row in summary},
            {"TP": 1, "TN": 1, "FP": 1, "FN": 0},
        )
        unavailable = next(row for row in summary if row.group == "FN")
        self.assertFalse(unavailable.available)
        self.assertIsNone(unavailable.representative_image_id)

    def test_tp_tn_fp_and_fn_assignments(self) -> None:
        records = [
            PredictionRecord("tp", "tp.png", 1, 0.9, 1, 0.5, "TP"),
            PredictionRecord("tn", "tn.png", 0, 0.1, 0, 0.5, "TN"),
            PredictionRecord("fp", "fp.png", 0, 0.8, 1, 0.5, "FP"),
            PredictionRecord("fn", "fn.png", 1, 0.2, 0, 0.5, "FN"),
        ]

        summary = summarize_error_groups(records)

        self.assertTrue(all(row.count == 1 and row.available for row in summary))


class ROIReviewTests(unittest.TestCase):
    def test_review_samples_only_development_records_and_writes_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            rows = []
            for label in ("false", "true"):
                for index in range(20):
                    partition = "train" if index % 2 == 0 else "validation"
                    relative = f"{partition}/{label}/{index}.png"
                    image_path = dataset / relative
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(
                        np.full((8, 8), index, dtype=np.uint8),
                        mode="L",
                    ).save(image_path)
                    rows.append(
                        {
                            "image_id": f"{label}-{index}",
                            "relative_path": relative,
                            "directory_label": label,
                            "final_partition": partition,
                        }
                    )
            rows.append(
                {
                    "image_id": "test-not-created",
                    "relative_path": "test/true/never-open.png",
                    "directory_label": "true",
                    "final_partition": "test",
                }
            )
            manifest = root / "split.csv"
            with manifest.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=(
                        "image_id",
                        "relative_path",
                        "directory_label",
                        "final_partition",
                    ),
                )
                writer.writeheader()
                writer.writerows(rows)

            roi = ROIConfiguration(
                ellipse=EllipseParameters(0.5, 0.5, 0.4, 0.4),
                image_width=8,
                image_height=8,
                epsilon=1e-8,
            )
            artifacts = create_roi_review_artifacts(
                split_manifest_path=manifest,
                dataset_root=dataset,
                output_directory=root / "results" / "car" / "roi_review",
                roi_configuration=roi,
                sample_count=30,
                seed=42,
            )
            with artifacts.review_manifest_path.open(
                encoding="utf-8", newline=""
            ) as stream:
                review_rows = list(csv.DictReader(stream))
            config_data = json.loads(
                artifacts.roi_configuration_path.read_text(encoding="utf-8")
            )
            self.assertTrue(artifacts.false_contact_sheet_path.is_file())
            self.assertTrue(artifacts.true_contact_sheet_path.is_file())

        self.assertEqual(len(review_rows), 30)
        self.assertEqual(
            {row["directory_label"] for row in review_rows},
            {"false", "true"},
        )
        self.assertTrue(
            all(
                row["final_partition"] in {"train", "validation"} for row in review_rows
            )
        )
        self.assertEqual(config_data["status"], "PROVISIONAL")
        self.assertFalse(config_data["approval_status"])

    def test_second_review_package_uses_only_existing_development_manifest(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dataset = root / "dataset"
            rows: list[dict[str, str]] = []
            for label in ("false", "true"):
                for index in range(20):
                    relative = f"train/{label}/{index}.png"
                    image_path = dataset / relative
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(
                        np.full((8, 8), index, dtype=np.uint8),
                        mode="L",
                    ).save(image_path)
                    rows.append(
                        {
                            "image_id": f"{label}-{index}",
                            "relative_path": relative,
                            "directory_label": label,
                            "final_partition": "train",
                        }
                    )
            rows.append(
                {
                    "image_id": "test-not-opened",
                    "relative_path": "test/true/missing.png",
                    "directory_label": "true",
                    "final_partition": "test",
                }
            )
            manifest = root / "existing-review.csv"
            with manifest.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

            candidate = ROIConfiguration(
                ellipse=EllipseParameters(0.5, 0.58, 0.32, 0.36),
                image_width=8,
                image_height=8,
                epsilon=1e-8,
            )
            review_manifest = root / "review_manifest.csv"
            with review_manifest.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=(
                        "image_id",
                        "relative_path",
                        "directory_label",
                        "final_partition",
                        "roi_status",
                        "roi_configuration_sha256",
                    ),
                )
                writer.writeheader()
                for row in rows[:40]:
                    writer.writerow(
                        {
                            **row,
                            "roi_status": "PROVISIONAL",
                            "roi_configuration_sha256": (
                                candidate.configuration_sha256
                            ),
                        }
                    )

            manifest_bytes = review_manifest.read_bytes()
            source_image_bytes = {
                dataset / row["relative_path"]: (
                    dataset / row["relative_path"]
                ).read_bytes()
                for row in rows[:40]
            }
            package = create_roi_comparison_package(
                review_manifest_path=review_manifest,
                dataset_root=dataset,
                output_directory=root / "comparison",
                existing_candidate=candidate,
            )
            report = json.loads(
                package.geometry_report_path.read_text(encoding="utf-8")
            )
            with review_manifest.open(encoding="utf-8", newline="") as stream:
                unchanged_rows = list(csv.DictReader(stream))
            self.assertEqual(review_manifest.read_bytes(), manifest_bytes)
            self.assertTrue(
                all(
                    path.read_bytes() == contents
                    for path, contents in source_image_bytes.items()
                )
            )
            self.assertEqual(len(unchanged_rows), 40)
            self.assertEqual(len(report["candidates"]), 3)
            self.assertEqual(
                len(list(package.individual_images_directory.glob("*.png"))), 40
            )
            self.assertEqual(
                len(list(package.false_contact_sheet_path.parent.glob("*.png"))), 2
            )
            self.assertTrue(package.false_contact_sheet_path.is_file())
            self.assertTrue(package.true_contact_sheet_path.is_file())
            for candidate_id in (
                "existing_candidate",
                "narrow_candidate_1",
                "narrow_candidate_2",
            ):
                candidate_config = json.loads(
                    (root / "comparison" / f"{candidate_id}.json").read_text(
                        encoding="utf-8"
                    )
                )
                self.assertEqual(candidate_config["status"], "PROVISIONAL")
                loaded = load_roi_configuration(
                    root / "comparison" / f"{candidate_id}.json"
                )
                self.assertEqual(loaded.status, "PROVISIONAL")
                geometry = next(
                    entry
                    for entry in report["candidates"]
                    if entry["candidate_id"] == candidate_id
                )
                radii = candidate_config["ellipse"]
                expected_area = sum(
                    (
                        ((x / 7 - radii["center_x"]) / radii["radius_x"]) ** 2
                        + ((y / 7 - radii["center_y"]) / radii["radius_y"]) ** 2
                    )
                    <= 1
                    for y in range(8)
                    for x in range(8)
                )
                self.assertEqual(geometry["pixel_area"], expected_area)
            self.assertTrue(
                all(
                    config["status"] == "PROVISIONAL" for config in report["candidates"]
                )
            )
            self.assertEqual(report["sample_count"], 40)
            self.assertEqual(report["test_records_opened"], 0)
            self.assertIn("pixel_area", report["candidates"][0])

    def test_final_human_review_package_copies_verified_train_images(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dataset = root / "dataset"
            candidate = ROIConfiguration(
                ellipse=EllipseParameters(0.5, 0.58, 0.28, 0.32),
                image_width=128,
                image_height=128,
                epsilon=1e-8,
            )
            config_path = root / "narrow_candidate.json"
            save_roi_configuration(candidate, config_path)
            rows: list[dict[str, str]] = []
            for label in ("false", "true"):
                for index in range(20):
                    relative = f"cardiomegaly_set/train/{label}/{index}.png"
                    image_path = dataset / relative
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(
                        np.full((128, 128), index, dtype=np.uint8),
                        mode="L",
                    ).save(image_path)
                    rows.append(
                        {
                            "image_id": f"cardiomegaly_set/train/{label}/{index}",
                            "relative_path": relative,
                            "directory_label": label,
                            "final_partition": "train",
                            "roi_status": "PROVISIONAL",
                            "roi_configuration_sha256": (
                                "8f542b6a550bbbb97dc6a507f2dcc4bbd3cd6b98095291ac66850dcf34a00539"
                            ),
                        }
                    )
            manifest = root / "review_manifest.csv"
            with manifest.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=(
                        "image_id",
                        "relative_path",
                        "directory_label",
                        "final_partition",
                        "roi_status",
                        "roi_configuration_sha256",
                    ),
                )
                writer.writeheader()
                writer.writerows(rows)
            review_document = root / "human_review.md"
            review_document.write_text("# Human review\n", encoding="utf-8")
            source_image_hashes = sorted(
                hashlib.sha256(
                    (dataset / row["relative_path"]).read_bytes()
                ).hexdigest()
                for row in rows
            )
            manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()

            package = create_final_roi_review_package(
                review_manifest_path=manifest,
                candidate_configuration_path=config_path,
                dataset_root=dataset,
                output_directory=root / "final_human_review",
                expected_manifest_sha256=manifest_hash,
                expected_candidate_sha256=candidate.configuration_sha256,
                human_review_document_path=review_document,
            )
            report = json.loads(package.sha256_report_path.read_text(encoding="utf-8"))
            summary = json.loads(
                package.geometry_summary_path.read_text(encoding="utf-8")
            )
            self.assertEqual(report["review_manifest_sha256"], manifest_hash)
            self.assertEqual(report["sample_count"], 40)
            self.assertEqual(report["train_partition_count"], 40)
            self.assertEqual(report["test_images_opened"], 0)
            self.assertTrue(report["all_source_images_unchanged"])
            self.assertEqual(
                summary["configuration_sha256"],
                candidate.configuration_sha256,
            )
            self.assertEqual(summary["status"], "PROVISIONAL")
            self.assertFalse(summary["approval_status"])
            self.assertEqual(len(list(package.originals_directory.glob("*.png"))), 40)
            self.assertEqual(len(list(package.overlays_directory.glob("*.png"))), 40)
            self.assertEqual(
                len(list(package.individual_comparisons_directory.glob("*.png"))),
                40,
            )
            copied_hashes = sorted(
                hashlib.sha256(path.read_bytes()).hexdigest()
                for path in package.originals_directory.glob("*.png")
            )
            self.assertEqual(copied_hashes, source_image_hashes)
            self.assertEqual(
                (root / "final_human_review" / "review_manifest.csv").read_bytes(),
                manifest.read_bytes(),
            )
            self.assertEqual(
                (
                    root / "final_human_review" / "candidate_configuration.json"
                ).read_bytes(),
                config_path.read_bytes(),
            )

    def test_final_human_review_rejects_manifest_hash_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest = root / "manifest.csv"
            manifest.write_text("image_id\n", encoding="utf-8")
            config = _roi()
            config_path = root / "roi.json"
            save_roi_configuration(config, config_path)
            document = root / "review.md"
            document.write_text("# Review\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "manifest SHA-256"):
                create_final_roi_review_package(
                    review_manifest_path=manifest,
                    candidate_configuration_path=config_path,
                    dataset_root=root,
                    output_directory=root / "package",
                    expected_manifest_sha256="0" * 64,
                    expected_candidate_sha256=config.configuration_sha256,
                    human_review_document_path=document,
                )


if __name__ == "__main__":
    unittest.main()
