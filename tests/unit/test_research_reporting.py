"""Synthetic output tests for Milestone 11 reporting and visualization."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from cardiomegaly.evaluation.predictions import (
    build_prediction_records,
    export_predictions_csv,
)
from cardiomegaly.explainability.roi import (
    EllipseParameters,
    ROIConfiguration,
    create_researcher_reported_verbal_approval,
    freeze_roi_configuration,
    save_roi_configuration,
)
from cardiomegaly.explainability.visualization import (
    _select_group_records,
    create_explainability_contact_sheets,
)
from cardiomegaly.research_report import generate_research_report
from cardiomegaly.statistics.analysis import (
    CARGroupComparison,
    StatisticalAnalysisResults,
    VerifiedStatisticalAuthorization,
    analyze_prediction_sets,
    read_car_csv,
)
from cardiomegaly.statistics.visualization import write_statistical_figures

_ARCHITECTURES = ("resnet18", "efficientnet_b0", "mobilenet_v2")


def _roi() -> ROIConfiguration:
    return ROIConfiguration(
        ellipse=EllipseParameters(0.5, 0.5, 0.4, 0.4),
        image_width=8,
        image_height=8,
        epsilon=1e-8,
    )


def _frozen_roi() -> ROIConfiguration:
    configuration = _roi()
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


def _synthetic_authorized_results(
    root: Path,
) -> tuple[StatisticalAnalysisResults, dict[str, Path]]:
    identifiers = tuple(f"image-{index}" for index in range(8))
    labels = (0, 0, 0, 0, 1, 1, 1, 1)
    probabilities = (0.1, 0.2, 0.8, 0.3, 0.9, 0.8, 0.2, 0.7)
    locked_records = []
    experiment_inputs = {}
    for architecture in _ARCHITECTURES:
        for flip in (False, True):
            experiment_id = f"{architecture}_{'flip' if flip else 'no_flip'}"
            checkpoint_hash = f"{architecture}-{int(flip)}-checkpoint"
            locked_records.append(
                {
                    "architecture": architecture,
                    "horizontal_flip_enabled": flip,
                    "experiment_id": experiment_id,
                    "best_checkpoint_sha256": checkpoint_hash,
                }
            )
            scores = tuple(
                min(0.99, score + (0.03 if flip and label else 0))
                for score, label in zip(probabilities, labels, strict=True)
            )
            records = build_prediction_records(
                image_ids=identifiers,
                relative_paths=tuple(f"{image_id}.png" for image_id in identifiers),
                true_labels=torch.tensor(labels),
                probabilities=torch.tensor(scores, dtype=torch.float64),
                threshold=0.5,
                threshold_provenance="synthetic",
            )
            prediction_path = root / f"{experiment_id}.csv"
            export_predictions_csv(records, prediction_path)
            metadata_path = root / f"{experiment_id}.metadata.json"
            metadata_path.write_text(
                json.dumps(
                    {
                        "partition": "test",
                        "test_evaluation_authorized": True,
                        "architecture": architecture,
                        "horizontal_flip_enabled": flip,
                        "experiment_id": experiment_id,
                        "checkpoint_sha256": checkpoint_hash,
                        "classification_threshold": 0.5,
                        "threshold_provenance": "synthetic",
                    }
                ),
                encoding="utf-8",
            )
            experiment_inputs[(architecture, flip)] = (
                prediction_path,
                metadata_path,
            )

    authorization = VerifiedStatisticalAuthorization(
        experiment_lock_sha256="synthetic-lock-hash",
        final_test_authorization_sha256="synthetic-authorization-hash",
        classification_threshold=0.5,
        threshold_provenance="synthetic",
        experiment_records=tuple(locked_records),
    )
    with patch(
        "cardiomegaly.statistics.analysis.verify_statistical_authorization",
        return_value=authorization,
    ):
        results = analyze_prediction_sets(
            experiment_inputs,
            experiment_lock_path=root / "synthetic-lock.json",
            authorization_path=root / "synthetic-authorization.json",
            resamples=30,
            seed=42,
        )

    roi = _frozen_roi()
    car_paths = {}
    for architecture in _ARCHITECTURES:
        prediction_records = results.prediction_records[(architecture, False)]
        metadata = next(
            row
            for row in results.input_metadata
            if row["architecture"] == architecture and row["augmentation"] == "no_flip"
        )
        car_path = root / f"{architecture}_car.csv"
        columns = (
            "architecture",
            "image_id",
            "true_label",
            "predicted_label",
            "car",
            "roi_configuration_sha256",
            "roi_status",
            "prediction_group",
            "experiment_identifier",
            "checkpoint_sha256",
        )
        with car_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for index, record in enumerate(prediction_records):
                writer.writerow(
                    {
                        "architecture": architecture,
                        "image_id": record.image_id,
                        "true_label": record.true_label,
                        "predicted_label": record.predicted_label,
                        "car": 0.2 + index / 20,
                        "roi_configuration_sha256": roi.configuration_sha256,
                        "roi_status": "FROZEN",
                        "prediction_group": record.prediction_group,
                        "experiment_identifier": metadata["experiment_id"],
                        "checkpoint_sha256": metadata["checkpoint_sha256"],
                    }
                )
        car_paths[architecture] = car_path
    return results, car_paths


class ResearchReportTests(unittest.TestCase):
    def test_latex_title_generator_passes_text_to_write_text(self) -> None:
        generator_path = (
            Path(__file__).resolve().parents[2]
            / "docs"
            / "comprehensive_report"
            / "latex"
            / "generate_project.py"
        )
        tree = ast.parse(generator_path.read_text(encoding="utf-8"))
        title_arguments = [
            node.args[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "write_text"
            and node.args
            and isinstance(node.func.value, ast.BinOp)
            and isinstance(node.func.value.right, ast.Constant)
            and node.func.value.right.value == "title.tex"
        ]

        self.assertEqual(len(title_arguments), 1)
        title_argument = title_arguments[0]
        if not isinstance(title_argument, ast.Constant):
            self.fail("title.tex write_text argument must be a string literal")
        title_text = title_argument.value
        if not isinstance(title_text, str):
            self.fail("title.tex write_text argument must be text")
        self.assertTrue(title_text.startswith("\\begin{titlepage}\n"))
        self.assertTrue(title_text.endswith("\\end{titlepage}\n"))

    def test_empty_report_is_explicit_reproducible_and_provenanced(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            outputs_a = generate_research_report(
                output_directory=root / "report_a",
                config_path=Path("configs/experiment.toml"),
            )
            outputs_b = generate_research_report(
                output_directory=root / "report_b",
                config_path=Path("configs/experiment.toml"),
            )
            report_a = outputs_a["report"].read_bytes()
            report_b = outputs_b["report"].read_bytes()
            provenance = json.loads(outputs_a["provenance"].read_text(encoding="utf-8"))

            self.assertEqual(report_a, report_b)
            self.assertEqual(
                hashlib.sha256(
                    (
                        root
                        / "report_a"
                        / "figures"
                        / "statistical"
                        / "car_group_comparisons.png"
                    ).read_bytes()
                ).digest(),
                hashlib.sha256(
                    (
                        root
                        / "report_b"
                        / "figures"
                        / "statistical"
                        / "car_group_comparisons.png"
                    ).read_bytes()
                ).digest(),
            )
            report = report_a.decode("utf-8")
            self.assertIn("patient overlap is UNKNOWN", report)
            self.assertIn("diagnostics NOT_RUN", report)
            self.assertIn("CAR BLOCKED", report)
            self.assertIn("not evidence of clinical validity", report)
            provenance_reference = "../provenance.json"
            self.assertIn(f"`{provenance_reference}`", report)
            self.assertEqual(
                (outputs_a["report"].parent / provenance_reference).resolve(),
                outputs_a["provenance"].resolve(),
            )
            self.assertEqual(provenance["analysis_status"]["statistics"], "NOT_RUN")
            self.assertEqual(provenance["analysis_status"]["car"], "BLOCKED")
            self.assertEqual(
                len(provenance["configuration"]["sha256"]),
                64,
            )
            report_relative = str(Path("reports") / "final_research_report.md")
            self.assertEqual(
                provenance["generated_artifacts"][report_relative],
                hashlib.sha256(report_a).hexdigest(),
            )
            self.assertTrue(outputs_a["statistics_report"].is_file())
            with self.assertRaises(FileExistsError):
                generate_research_report(
                    output_directory=root / "report_a",
                    config_path=Path("configs/experiment.toml"),
                )

    def test_missing_efficiency_file_and_malformed_metadata_are_not_silent(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(ValueError):
                generate_research_report(
                    output_directory=root / "missing",
                    efficiency_summary_path=root / "absent.json",
                )
            malformed_efficiency = root / "malformed-efficiency.json"
            malformed_efficiency.write_text(
                json.dumps({"latency": []}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "schema"):
                generate_research_report(
                    output_directory=root / "malformed-efficiency-report",
                    efficiency_summary_path=malformed_efficiency,
                )
            bad_config = root / "bad.toml"
            bad_config.write_text("invalid [", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "configuration"):
                generate_research_report(
                    output_directory=root / "bad",
                    config_path=bad_config,
                )

    def test_selected_gradcam_image_sources_are_provenanced_and_rehashed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            metadata: dict[str, Path] = {}
            selected_paths: dict[str, dict[str, Path]] = {}
            unused_path = root / "unused_gradcam.png"
            Image.new("RGB", (8, 8), (1, 2, 3)).save(unused_path)

            for architecture in _ARCHITECTURES:
                record: dict[str, object] = {
                    "architecture": architecture,
                    "image_id": "validation-tp",
                    "true_label": 1,
                    "predicted_label": 1,
                    "prediction_group": "TP",
                    "explained_class": 1,
                }
                selected_paths[architecture] = {}
                for kind, color in (
                    ("original", 40),
                    ("heatmap", 120),
                    ("overlay", 200),
                ):
                    image_path = root / f"{architecture}_{kind}.png"
                    Image.new("RGB", (8, 8), (color, color, color)).save(image_path)
                    record[f"{kind}_path"] = str(image_path)
                    selected_paths[architecture][kind] = image_path
                tn_record: dict[str, object] = {
                    **record,
                    "image_id": "a-validation-tn",
                    "prediction_group": "TN",
                    "true_label": 0,
                    "predicted_label": 0,
                    "explained_class": 0,
                }
                for kind, color in (
                    ("original", 60),
                    ("heatmap", 140),
                    ("overlay", 220),
                ):
                    image_path = root / f"{architecture}_tn_{kind}.png"
                    Image.new("RGB", (8, 8), (color, color, color)).save(image_path)
                    tn_record[f"{kind}_path"] = str(image_path)
                metadata_path = root / f"{architecture}.json"
                metadata_path.write_text(
                    json.dumps(
                        {
                            "partition": "validation",
                            "records": [
                                record,
                                tn_record,
                                {
                                    **tn_record,
                                    "image_id": "z-unused-tn",
                                    "original_path": str(unused_path),
                                    "heatmap_path": str(unused_path),
                                    "overlay_path": str(unused_path),
                                },
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                metadata[architecture] = metadata_path

            first = generate_research_report(
                output_directory=root / "report-first",
                config_path=Path("configs/experiment.toml"),
                explainability_metadata=metadata,
            )
            first_sources = json.loads(first["provenance"].read_text(encoding="utf-8"))[
                "sources"
            ]

            for architecture in _ARCHITECTURES:
                for kind, image_path in selected_paths[architecture].items():
                    source_key = f"gradcam_image_TP_{architecture}_{kind}"
                    self.assertEqual(
                        first_sources[source_key]["path"],
                        str(image_path.resolve()),
                    )
                    self.assertEqual(
                        first_sources[source_key]["sha256"],
                        hashlib.sha256(image_path.read_bytes()).hexdigest(),
                    )
            self.assertNotIn(
                str(unused_path.resolve()),
                {source["path"] for source in first_sources.values()},
            )

            changed_path = selected_paths["resnet18"]["original"]
            original_hash = first_sources["gradcam_image_TP_resnet18_original"][
                "sha256"
            ]
            Image.new("RGB", (8, 8), (250, 10, 10)).save(changed_path)
            second = generate_research_report(
                output_directory=root / "report-second",
                config_path=Path("configs/experiment.toml"),
                explainability_metadata=metadata,
            )
            second_sources = json.loads(
                second["provenance"].read_text(encoding="utf-8")
            )["sources"]
            self.assertNotEqual(
                second_sources["gradcam_image_TP_resnet18_original"]["sha256"],
                original_hash,
            )

    def test_synthetic_authorized_results_generate_all_diagnostic_plots_and_car_gate(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results, car_paths = _synthetic_authorized_results(root)
            frozen = _frozen_roi()
            roi_path = save_roi_configuration(frozen, root / "frozen_roi.json")
            outputs = generate_research_report(
                output_directory=root / "publication",
                statistical_results=results,
                statistical_source="synthetic_test_only",
                roi_configuration_path=roi_path,
                car_csv_paths=car_paths,
            )
            metrics_path = root / "publication" / "tables" / "diagnostic_metrics.csv"
            with metrics_path.open(encoding="utf-8", newline="") as stream:
                metrics_rows = list(csv.DictReader(stream))
            provenance = json.loads(outputs["provenance"].read_text(encoding="utf-8"))
            report = outputs["report"].read_text(encoding="utf-8")

            self.assertEqual(len(metrics_rows), 6)
            self.assertEqual(
                provenance["analysis_status"]["diagnostics"], "SYNTHETIC_TEST_ONLY"
            )
            self.assertEqual(
                provenance["analysis_status"]["statistics"], "SYNTHETIC_TEST_ONLY"
            )
            self.assertEqual(
                provenance["analysis_status"]["car"], "SYNTHETIC_TEST_ONLY"
            )
            self.assertTrue(outputs["diagnostic_model_comparison"].is_file())
            self.assertTrue(outputs["statistical_bootstrap"].is_file())
            self.assertTrue(outputs["statistical_paired_tests"].is_file())
            self.assertTrue(outputs["statistical_car"].is_file())
            self.assertIn("Synthetic test fixtures only", report)
            self.assertIn("CAR is an exploratory attention proxy", report)

            other_candidate = ROIConfiguration(
                ellipse=EllipseParameters(0.5, 0.5, 0.3, 0.4),
                image_width=8,
                image_height=8,
                epsilon=1e-8,
            )
            other_approval = create_researcher_reported_verbal_approval(
                other_candidate,
                record_entry_date="2026-01-02",
            )
            other_frozen = freeze_roi_configuration(
                other_candidate,
                approval_record=other_approval,
                approval_record_reference="tests/other_approval.json",
                expected_geometry_sha256=other_approval.approved_geometry_sha256,
                expected_configuration_sha256=(
                    other_approval.approved_configuration_sha256
                ),
            )
            wrong_roi_path = save_roi_configuration(
                other_frozen,
                root / "other_roi.json",
            )
            with self.assertRaisesRegex(ValueError, "ROI"):
                generate_research_report(
                    output_directory=root / "wrong_roi_report",
                    statistical_results=results,
                    statistical_source="synthetic_test_only",
                    roi_configuration_path=wrong_roi_path,
                    car_csv_paths=car_paths,
                )

            misaligned_csv = root / "misaligned_car.csv"
            with car_paths["resnet18"].open(
                encoding="utf-8",
                newline="",
            ) as source:
                rows = list(csv.DictReader(source))
            rows[0]["experiment_identifier"] = "unlocked-experiment"
            with misaligned_csv.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            misaligned_paths = dict(car_paths)
            misaligned_paths["resnet18"] = misaligned_csv
            with self.assertRaisesRegex(ValueError, "experiment ID"):
                generate_research_report(
                    output_directory=root / "misaligned_report",
                    statistical_results=results,
                    statistical_source="synthetic_test_only",
                    roi_configuration_path=roi_path,
                    car_csv_paths=misaligned_paths,
                )


class ExplainabilityFigureTests(unittest.TestCase):
    def test_same_validation_examples_are_compared_across_architectures(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            metadata: dict[str, Path] = {}
            for architecture in _ARCHITECTURES:
                records = []
                for group, truth, predicted in (
                    ("TP", 1, 1),
                    ("TN", 0, 0),
                    ("FP", 0, 1),
                    ("FN", 1, 0),
                ):
                    image_paths = {}
                    for kind, color in (
                        ("original", 80),
                        ("heatmap", 120),
                        ("overlay", 160),
                    ):
                        image_path = root / f"{architecture}_{group}_{kind}.png"
                        Image.new("RGB", (8, 8), (color, color, color)).save(image_path)
                        image_paths[f"{kind}_path"] = str(image_path)
                    records.append(
                        {
                            "architecture": architecture,
                            "image_id": f"case-{group}",
                            "true_label": truth,
                            "predicted_label": predicted,
                            "prediction_group": group,
                            "explained_class": predicted,
                            **image_paths,
                        }
                    )
                metadata_path = root / f"{architecture}.json"
                metadata_path.write_text(
                    json.dumps({"partition": "validation", "records": records}),
                    encoding="utf-8",
                )
                metadata[architecture] = metadata_path

            outputs = create_explainability_contact_sheets(
                metadata_paths=metadata,
                output_directory=root / "figures",
            )
            self.assertEqual(set(outputs), {"TP", "TN", "FP", "FN"})
            with Image.open(outputs["TP"]) as sheet:
                self.assertEqual(
                    sheet.size,
                    (3 * (256 + 24) + 32, 3 * (256 + 82) + 120),
                )
            with self.assertRaises(FileExistsError):
                create_explainability_contact_sheets(
                    metadata_paths=metadata,
                    output_directory=root / "figures",
                )

    def test_architecture_specific_groups_preserve_available_shared_images(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            metadata: dict[str, Path] = {}
            predictions = {
                "resnet18": {"shared-case": 1},
                "efficientnet_b0": {"shared-case": 0, "efficient-only": 1},
                "mobilenet_v2": {"shared-case": 1},
            }
            records_by_architecture: dict[str, dict[str, dict[str, str]]] = {}
            for architecture in _ARCHITECTURES:
                records = []
                for image_id, predicted in predictions.get(architecture, {}).items():
                    images = {}
                    for kind, color in (
                        ("original", 80),
                        ("heatmap", 120),
                        ("overlay", 160),
                    ):
                        image_path = root / f"{architecture}_{image_id}_{kind}.png"
                        Image.new(
                            "RGB",
                            (8, 8),
                            (color, color, color),
                        ).save(image_path)
                        images[f"{kind}_path"] = str(image_path)
                    records.append(
                        {
                            "architecture": architecture,
                            "image_id": image_id,
                            "true_label": 1,
                            "predicted_label": predicted,
                            "prediction_group": "TP" if predicted else "FN",
                            "explained_class": predicted,
                            **images,
                        }
                    )
                metadata_path = root / f"{architecture}.json"
                metadata_path.write_text(
                    json.dumps({"partition": "validation", "records": records}),
                    encoding="utf-8",
                )
                metadata[architecture] = metadata_path
                records_by_architecture[architecture] = {
                    record["image_id"]: {
                        "image_id": record["image_id"],
                        "prediction_group": record["prediction_group"],
                    }
                    for record in records
                }

            selected = _select_group_records(records_by_architecture, "TP")
            self.assertEqual(selected["resnet18"]["image_id"], "shared-case")
            self.assertEqual(
                selected["efficientnet_b0"]["image_id"],
                "efficient-only",
            )
            self.assertEqual(selected["mobilenet_v2"]["image_id"], "shared-case")
            fn_selected = _select_group_records(records_by_architecture, "FN")
            self.assertEqual(fn_selected["efficientnet_b0"]["image_id"], "shared-case")
            self.assertIsNone(fn_selected["resnet18"])
            self.assertIsNone(fn_selected["mobilenet_v2"])

            outputs = create_explainability_contact_sheets(
                metadata_paths=metadata,
                output_directory=root / "figures",
            )
            self.assertEqual(set(outputs), {"TP", "FN"})
            with Image.open(outputs["TP"]) as sheet:
                self.assertEqual(
                    sheet.size,
                    (3 * (256 + 24) + 32, 3 * (256 + 82) + 120),
                )
            with self.assertRaises(FileExistsError):
                create_explainability_contact_sheets(
                    metadata_paths=metadata,
                    output_directory=root / "figures",
                )

    def test_test_partition_and_misaligned_model_inputs_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            metadata = {}
            for architecture in _ARCHITECTURES:
                path = root / f"{architecture}.json"
                path.write_text(
                    json.dumps({"partition": "test", "records": []}),
                    encoding="utf-8",
                )
                metadata[architecture] = path
            with self.assertRaisesRegex(ValueError, "validation"):
                create_explainability_contact_sheets(
                    metadata_paths=metadata,
                    output_directory=root / "figures",
                )
            with self.assertRaisesRegex(ValueError, "all three"):
                create_explainability_contact_sheets(
                    metadata_paths={"resnet18": metadata["resnet18"]},
                    output_directory=root / "other",
                )


class StatisticalFigureTests(unittest.TestCase):
    def test_missing_results_and_provisional_roi_are_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            outputs = write_statistical_figures(
                results=None,
                output_directory=Path(temporary),
                roi_configuration=_roi(),
            )
            self.assertEqual(outputs.status["bootstrap"], "NOT_RUN")
            self.assertEqual(outputs.status["paired_auc"], "NOT_RUN")
            self.assertEqual(outputs.status["delong"], "NOT_RUN")
            self.assertEqual(outputs.status["mcnemar"], "NOT_RUN")
            self.assertEqual(outputs.status["car"], "BLOCKED")
            self.assertTrue(all(path.is_file() for path in outputs.figures.values()))

    def test_precomputed_car_values_cannot_bypass_authorization_alignment(self) -> None:
        roi = _frozen_roi()
        comparison = CARGroupComparison(
            architecture="resnet18",
            contrast="TP_vs_FN",
            group_a="TP",
            group_b="FN",
            n_a=2,
            n_b=2,
            median_a=0.25,
            median_b=0.5,
            q1_a=0.2,
            q3_a=0.3,
            q1_b=0.4,
            q3_b=0.6,
            iqr_a=0.1,
            iqr_b=0.2,
            mean_a=0.25,
            mean_b=0.5,
            u_statistic=1.0,
            p_value=0.2,
            corrected_p_value=1.0,
            corrected_alpha=0.05 / 6,
            significant=False,
            available=True,
            roi_configuration_sha256=roi.configuration_sha256,
        )
        with tempfile.TemporaryDirectory() as temporary:
            outputs = write_statistical_figures(
                results=None,
                output_directory=Path(temporary) / "frozen",
                roi_configuration=roi,
                car_comparisons=(comparison,),
            )
            self.assertEqual(outputs.status["car"], "BLOCKED")
            self.assertTrue(outputs.figures["car"].is_file())
            with self.assertRaisesRegex(ValueError, "weaken"):
                write_statistical_figures(
                    results=None,
                    output_directory=Path(temporary) / "status-bypass",
                    roi_configuration=roi,
                    car_comparisons=(comparison,),
                    car_status_override="NOT_RUN",
                )

    def test_frozen_roi_without_authorized_predictions_is_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            outputs = write_statistical_figures(
                results=None,
                output_directory=Path(temporary),
                roi_configuration=_frozen_roi(),
            )
        self.assertEqual(outputs.status["car"], "BLOCKED")

    def test_incomplete_architecture_car_artifacts_are_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results, car_paths = _synthetic_authorized_results(root)
            partial_records = tuple(
                record
                for architecture in _ARCHITECTURES[:2]
                for record in read_car_csv(
                    car_paths[architecture],
                    architecture=architecture,
                    augmentation="no_flip",
                )
            )
            outputs = write_statistical_figures(
                results=results,
                output_directory=root / "figures",
                roi_configuration=_frozen_roi(),
                car_records=partial_records,
            )
        self.assertEqual(outputs.status["car"], "BLOCKED")

    def test_upstream_blocked_car_status_propagates_to_figure_and_status(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results, car_paths = _synthetic_authorized_results(root)
            records = tuple(
                record
                for architecture in _ARCHITECTURES
                for record in read_car_csv(
                    car_paths[architecture],
                    architecture=architecture,
                    augmentation="no_flip",
                )
            )
            with patch(
                "cardiomegaly.statistics.visualization._write_status_figure"
            ) as write_status_figure:
                outputs = write_statistical_figures(
                    results=results,
                    output_directory=root / "figures",
                    roi_configuration=_frozen_roi(),
                    car_records=records,
                    car_status_override="BLOCKED",
                    car_reason_override="Upstream authorization gate blocked CAR.",
                )
            write_status_figure.assert_called_once()
            self.assertEqual(write_status_figure.call_args.args[2], "BLOCKED")
        self.assertEqual(outputs.status["car"], "BLOCKED")

    def test_report_and_provenance_match_frozen_roi_blocked_status(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            outputs = generate_research_report(
                output_directory=Path(temporary) / "report",
                config_path=Path("configs/experiment.toml"),
                roi_configuration_path=save_roi_configuration(
                    _frozen_roi(),
                    Path(temporary) / "roi.json",
                ),
            )
            report = outputs["report"].read_text(encoding="utf-8")
            provenance = json.loads(outputs["provenance"].read_text(encoding="utf-8"))
            self.assertTrue(outputs["statistical_car"].is_file())
        self.assertEqual(provenance["analysis_status"]["car"], "BLOCKED")
        self.assertIn("CAR BLOCKED", report)


if __name__ == "__main__":
    unittest.main()
