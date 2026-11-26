"""Synthetic tests for the registered paired statistical analysis methods."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from cardiomegaly.evaluation.predictions import (
    PredictionRecord,
    build_prediction_records,
    export_predictions_csv,
)
from cardiomegaly.statistics.analysis import (
    CARRecord,
    VerifiedStatisticalAuthorization,
    analyze_prediction_sets,
    bootstrap_confidence_intervals,
    exact_mcnemar_test,
    mann_whitney_car_comparisons,
    paired_delong_test,
    paired_percentile_auc_difference,
    read_car_csv,
    validate_car_prediction_alignment,
    write_statistical_outputs,
)
from cardiomegaly.statistics.visualization import write_validation_car_figures


def _records(
    ids: tuple[str, ...],
    labels: tuple[int, ...],
    probabilities: tuple[float, ...],
    *,
    threshold: float = 0.5,
) -> list[PredictionRecord]:
    return build_prediction_records(
        image_ids=ids,
        relative_paths=tuple(f"{image_id}.png" for image_id in ids),
        true_labels=torch.tensor(labels),
        probabilities=torch.tensor(probabilities),
        threshold=threshold,
        threshold_provenance="synthetic_test",
    )


def _car_alignment_data(
    records: list[CARRecord],
) -> tuple[
    list[CARRecord],
    dict[str, tuple[PredictionRecord, ...]],
    dict[str, tuple[str, str]],
]:
    expanded = list(records)
    for architecture in ("resnet18", "efficientnet_b0", "mobilenet_v2"):
        if not any(record.architecture == architecture for record in expanded):
            for index, (truth, predicted, group) in enumerate(
                ((1, 1, "TP"), (1, 0, "FN"), (0, 0, "TN"), (0, 1, "FP"))
            ):
                expanded.append(
                    CARRecord(
                        image_id=f"{architecture}-{group}-{index}",
                        architecture=architecture,
                        augmentation="no_flip",
                        true_label=truth,
                        predicted_label=predicted,
                        car=0.25,
                        roi_configuration_sha256="frozen-roi-hash",
                        roi_status="FROZEN",
                        experiment_identifier=f"{architecture}_0",
                        checkpoint_sha256="checkpoint-hash",
                    )
                )
    predictions: dict[str, tuple[PredictionRecord, ...]] = {}
    experiments: dict[str, tuple[str, str]] = {}
    for architecture in ("resnet18", "efficientnet_b0", "mobilenet_v2"):
        rows = [
            record
            for record in expanded
            if record.architecture == architecture and record.augmentation == "no_flip"
        ]
        predictions[architecture] = tuple(
            _records(
                tuple(record.image_id for record in rows),
                tuple(record.true_label for record in rows),
                tuple(0.9 if record.predicted_label else 0.1 for record in rows),
            )
        )
        experiments[architecture] = (
            f"{architecture}_0",
            "checkpoint-hash",
        )
    return expanded, predictions, experiments


class BootstrapTests(unittest.TestCase):
    def test_intervals_are_reproducible_and_record_undefined_auc_draws(self) -> None:
        records = _records(
            ("a", "b", "c", "d"),
            (0, 0, 0, 1),
            (0.1, 0.2, 0.3, 0.9),
        )
        first = bootstrap_confidence_intervals(
            records,
            resamples=500,
            seed=42,
        )
        second = bootstrap_confidence_intervals(
            records,
            resamples=500,
            seed=42,
        )
        self.assertEqual(first, second)
        by_metric = {interval.metric: interval for interval in first}
        self.assertEqual(
            set(by_metric), {"accuracy", "f1", "roc_auc", "average_precision"}
        )
        self.assertEqual(by_metric["accuracy"].valid_resamples, 500)
        self.assertGreater(by_metric["roc_auc"].undefined_resamples, 0)
        self.assertEqual(
            by_metric["roc_auc"].valid_resamples
            + by_metric["roc_auc"].undefined_resamples,
            500,
        )
        self.assertLessEqual(by_metric["roc_auc"].lower, by_metric["roc_auc"].upper)

    def test_degenerate_single_class_source_is_rejected(self) -> None:
        records = _records(("a", "b"), (1, 1), (0.2, 0.8))
        with self.assertRaisesRegex(ValueError, "both classes"):
            bootstrap_confidence_intervals(records, resamples=10, seed=42)


class PairedComparisonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ids = ("n1", "n2", "p1", "p2")
        self.labels = (0, 0, 1, 1)
        self.model_a = _records(self.ids, self.labels, (0.1, 0.6, 0.35, 0.8))
        self.model_b = _records(self.ids, self.labels, (0.1, 0.2, 0.3, 0.4))

    def test_paired_delong_known_example(self) -> None:
        result = paired_delong_test(self.model_a, self.model_b, alpha=0.05 / 6)
        self.assertAlmostEqual(result.auc_a, 0.75)
        self.assertAlmostEqual(result.auc_b, 1.0)
        self.assertAlmostEqual(result.auc_difference_a_minus_b, -0.25)
        self.assertAlmostEqual(result.test_statistic, -(2**-0.5), places=12)
        self.assertAlmostEqual(result.p_value, 0.4795001221869535, places=12)
        self.assertEqual(result.corrected_alpha, 0.05 / 6)
        self.assertFalse(result.significant)

    def test_equal_models_have_auc_difference_zero_and_p_one(self) -> None:
        result = paired_delong_test(self.model_a, self.model_a, alpha=0.05 / 6)
        self.assertEqual(result.auc_difference_a_minus_b, 0.0)
        self.assertEqual(result.test_statistic, 0.0)
        self.assertEqual(result.p_value, 1.0)
        self.assertEqual(result.inference_status, "DEGENERATE_EQUAL_AUC")

    def test_zero_variance_nonzero_auc_difference_is_unavailable(self) -> None:
        labels = (0, 0, 1, 1)
        ids = ("n1", "n2", "p1", "p2")
        model_a = _records(ids, labels, (0.1, 0.2, 0.8, 0.9))
        model_b = _records(ids, labels, (0.9, 0.8, 0.2, 0.1))
        result = paired_delong_test(model_a, model_b, alpha=0.05 / 6)
        self.assertNotEqual(result.auc_difference_a_minus_b, 0)
        self.assertEqual(result.inference_status, "DEGENERATE_UNAVAILABLE")
        self.assertIsNone(result.test_statistic)
        self.assertIsNone(result.p_value)
        self.assertIsNone(result.corrected_p_value)
        self.assertIsNone(result.significant)

    def test_delong_requires_at_least_two_cases_per_class(self) -> None:
        records = _records(("n", "p"), (0, 1), (0.1, 0.9))
        with self.assertRaisesRegex(ValueError, "at least two cases per class"):
            paired_delong_test(records, records, alpha=0.05 / 6)

    def test_paired_inputs_require_same_image_ids_and_labels(self) -> None:
        reordered = _records(
            ("n2", "n1", "p1", "p2"),
            self.labels,
            (0.2, 0.1, 0.3, 0.4),
        )
        aligned = paired_delong_test(self.model_a, reordered, alpha=0.05)
        self.assertAlmostEqual(aligned.auc_b, 1.0)

        missing_case = _records(("n1", "n2", "p1"), (0, 0, 1), (0.1, 0.2, 0.3))
        with self.assertRaisesRegex(ValueError, "same image identifiers"):
            paired_delong_test(self.model_a, missing_case, alpha=0.05)

    def test_delong_rejects_missing_class(self) -> None:
        one_class = _records(("a", "b"), (0, 0), (0.1, 0.9))
        with self.assertRaisesRegex(ValueError, "at least two cases per class"):
            paired_delong_test(one_class, one_class, alpha=0.05)

    def test_exact_mcnemar_discordance_and_zero_cases(self) -> None:
        result = exact_mcnemar_test(
            self.model_a,
            self.model_b,
            alpha=0.05 / 6,
        )
        self.assertEqual(result.correct_a, 2)
        self.assertEqual(result.correct_b, 2)
        self.assertEqual(result.a_correct_b_incorrect, 1)
        self.assertEqual(result.a_incorrect_b_correct, 1)
        self.assertEqual(result.p_value, 1.0)

        identical = exact_mcnemar_test(self.model_a, self.model_a, alpha=0.05)
        self.assertEqual(identical.discordant_pairs, 0)
        self.assertEqual(identical.p_value, 1.0)

    def test_mcnemar_exact_binomial_probability(self) -> None:
        labels = (0,) * 4
        ids = tuple(f"i{index}" for index in range(4))
        model_a = _records(ids, labels, (0.9, 0.9, 0.9, 0.9))
        model_b = _records(ids, labels, (0.1, 0.1, 0.1, 0.1))
        result = exact_mcnemar_test(model_a, model_b, alpha=0.05 / 6)
        self.assertEqual(result.a_correct_b_incorrect, 0)
        self.assertEqual(result.a_incorrect_b_correct, 4)
        self.assertAlmostEqual(result.p_value, 0.125)

    def test_paired_bootstrap_reports_all_undefined_auc_draws(self) -> None:
        records = _records(("n", "p"), (0, 1), (0.1, 0.9))
        result = paired_percentile_auc_difference(
            records,
            records,
            resamples=1,
            seed=42,
        )
        self.assertEqual(result.valid_auc_resamples, 0)
        self.assertEqual(result.undefined_auc_resamples, 1)
        self.assertIsNone(result.auc_lower)
        self.assertIsNone(result.auc_upper)

    def test_paired_auc_bootstrap_uses_reproducible_shared_draws(self) -> None:
        first = paired_percentile_auc_difference(
            self.model_a,
            self.model_b,
            resamples=500,
            seed=42,
        )
        second = paired_percentile_auc_difference(
            self.model_a,
            self.model_b,
            resamples=500,
            seed=42,
        )
        self.assertEqual(first, second)
        self.assertAlmostEqual(first.auc_difference_a_minus_b, -0.25)
        self.assertEqual(first.valid_auc_resamples + first.undefined_auc_resamples, 500)
        self.assertGreaterEqual(first.auc_lower, -1.0)
        self.assertLessEqual(first.auc_upper, 1.0)


class CARStatisticsTests(unittest.TestCase):
    @staticmethod
    def _car_records(
        architecture: str, values: dict[str, list[float]]
    ) -> list[CARRecord]:
        correct_labels = {"TP": 1, "TN": 0, "FP": 0, "FN": 1}
        predicted_labels = {"TP": 1, "TN": 0, "FP": 1, "FN": 0}
        records = []
        index = 0
        for group, group_values in values.items():
            for value in group_values:
                records.append(
                    CARRecord(
                        image_id=f"{architecture}-{group}-{index}",
                        architecture=architecture,
                        augmentation="no_flip",
                        true_label=correct_labels[group],
                        predicted_label=predicted_labels[group],
                        car=value,
                        roi_configuration_sha256="frozen-roi-hash",
                        roi_status="FROZEN",
                        experiment_identifier=f"{architecture}_0",
                        checkpoint_sha256="checkpoint-hash",
                    )
                )
                index += 1
        return records

    def test_car_summary_medians_iqr_and_mann_whitney(self) -> None:
        records = self._car_records(
            "resnet18",
            {
                "TP": [0.1, 0.2, 0.3, 0.4],
                "FN": [0.6, 0.7, 0.8, 0.9],
                "TN": [0.2, 0.3, 0.4, 0.5],
                "FP": [0.2, 0.3, 0.4, 0.5],
            },
        )
        aligned_records, prediction_records, authorized_experiments = (
            _car_alignment_data(records)
        )
        results = mann_whitney_car_comparisons(
            aligned_records,
            prediction_records=prediction_records,
            authorized_experiments=authorized_experiments,
            roi_configuration_sha256="frozen-roi-hash",
            roi_status="FROZEN",
        )
        self.assertEqual(len(results), 6)
        tp_fn = next(
            result
            for result in results
            if result.architecture == "resnet18" and result.contrast == "TP_vs_FN"
        )
        self.assertEqual(tp_fn.n_a, 4)
        self.assertEqual(tp_fn.n_b, 4)
        self.assertAlmostEqual(tp_fn.median_a, 0.25)
        self.assertAlmostEqual(tp_fn.iqr_a, 0.15)
        self.assertEqual(tp_fn.u_statistic, 0.0)
        self.assertAlmostEqual(tp_fn.p_value, 0.03038282197657749, places=12)
        self.assertAlmostEqual(tp_fn.corrected_alpha, 0.05 / 6)
        self.assertEqual(tp_fn.roi_configuration_sha256, "frozen-roi-hash")

    def test_planned_tests_ignore_horizontal_flip_records(self) -> None:
        no_flip = self._car_records(
            "resnet18",
            {
                "TP": [0.2, 0.3],
                "FN": [0.6, 0.7],
                "TN": [0.2, 0.3],
                "FP": [0.6, 0.7],
            },
        )
        horizontal_flip = [
            CARRecord(
                **{
                    **record.__dict__,
                    "augmentation": "horizontal_flip",
                    "image_id": f"flip-{record.image_id}",
                    "experiment_identifier": "resnet18_1",
                    "car": 0.99,
                }
            )
            for record in no_flip
        ]
        all_records = no_flip + horizontal_flip
        aligned_records, prediction_records, authorized_experiments = (
            _car_alignment_data(all_records)
        )
        results = mann_whitney_car_comparisons(
            aligned_records,
            prediction_records=prediction_records,
            authorized_experiments=authorized_experiments,
            roi_configuration_sha256="frozen-roi-hash",
            roi_status="FROZEN",
        )

        self.assertEqual(len(results), 6)
        tp_fn = next(
            result
            for result in results
            if result.architecture == "resnet18" and result.contrast == "TP_vs_FN"
        )
        self.assertAlmostEqual(tp_fn.median_a, 0.25)
        self.assertAlmostEqual(tp_fn.median_b, 0.65)

    def test_validation_car_figures_render_all_six_conditions(self) -> None:
        records, prediction_records, authorized_experiments = _car_alignment_data([])
        no_flip = [
            replace(
                record,
                partition="validation",
                split_manifest_sha256="split-hash",
            )
            for record in records
        ]
        horizontal_flip = [
            replace(
                record,
                augmentation="horizontal_flip",
                experiment_identifier=f"{record.architecture}_flip",
                partition="validation",
                split_manifest_sha256="split-hash",
            )
            for record in no_flip
        ]
        all_records = no_flip + horizontal_flip
        comparisons = mann_whitney_car_comparisons(
            all_records,
            prediction_records=prediction_records,
            authorized_experiments=authorized_experiments,
            roi_configuration_sha256="frozen-roi-hash",
            roi_status="FROZEN",
        )
        with tempfile.TemporaryDirectory() as temporary:
            figures = write_validation_car_figures(
                car_records=all_records,
                no_flip_comparisons=comparisons,
                output_directory=Path(temporary),
            )
            self.assertEqual(
                set(figures),
                {
                    "condition_distributions",
                    "no_flip_planned_contrasts",
                    "augmentation_descriptive_differences",
                },
            )
            self.assertTrue(
                all(
                    path.is_file() and path.stat().st_size > 0
                    for path in figures.values()
                )
            )

    def test_missing_group_is_reported_without_fabricated_values(self) -> None:
        records = self._car_records("resnet18", {"TP": [0.2], "TN": [0.3]})
        aligned_records, prediction_records, authorized_experiments = (
            _car_alignment_data(records)
        )
        results = mann_whitney_car_comparisons(
            aligned_records,
            prediction_records=prediction_records,
            authorized_experiments=authorized_experiments,
            roi_configuration_sha256="frozen-roi-hash",
            roi_status="FROZEN",
        )
        tp_fn = next(result for result in results if result.contrast == "TP_vs_FN")
        self.assertFalse(tp_fn.available)
        self.assertEqual(tp_fn.n_a, 1)
        self.assertEqual(tp_fn.n_b, 0)
        self.assertIsNone(tp_fn.p_value)
        self.assertIsNone(tp_fn.median_b)

    def test_car_comparisons_reject_provisional_roi(self) -> None:
        records = self._car_records("resnet18", {"TP": [0.2], "FN": [0.3]})
        with self.assertRaisesRegex(ValueError, "frozen"):
            aligned_records, prediction_records, authorized_experiments = (
                _car_alignment_data(records)
            )
            mann_whitney_car_comparisons(
                aligned_records,
                prediction_records=prediction_records,
                authorized_experiments=authorized_experiments,
                roi_configuration_sha256="frozen-roi-hash",
                roi_status="PROVISIONAL",
            )

    def test_car_configuration_hash_mismatch_is_rejected(self) -> None:
        records = self._car_records("resnet18", {"TP": [0.2], "FN": [0.3]})
        with self.assertRaisesRegex(ValueError, "hash"):
            aligned_records, prediction_records, authorized_experiments = (
                _car_alignment_data(records)
            )
            mann_whitney_car_comparisons(
                aligned_records,
                prediction_records=prediction_records,
                authorized_experiments=authorized_experiments,
                roi_configuration_sha256="different-hash",
                roi_status="FROZEN",
            )

    def test_car_csv_rows_are_loaded_and_bound_to_the_run_condition(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "car.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=(
                        "architecture",
                        "image_id",
                        "true_label",
                        "predicted_label",
                        "prediction_group",
                        "car",
                        "roi_configuration_sha256",
                        "roi_status",
                        "experiment_identifier",
                        "checkpoint_sha256",
                    ),
                )
                writer.writeheader()
                for index, (truth, predicted, group, car) in enumerate(
                    (
                        (1, 1, "TP", 0.25),
                        (1, 0, "FN", 0.75),
                        (0, 0, "TN", 0.30),
                        (0, 1, "FP", 0.65),
                    )
                ):
                    writer.writerow(
                        {
                            "architecture": "resnet18",
                            "image_id": f"case-{index}",
                            "true_label": truth,
                            "predicted_label": predicted,
                            "prediction_group": group,
                            "car": car,
                            "roi_configuration_sha256": "frozen-roi-hash",
                            "roi_status": "FROZEN",
                            "experiment_identifier": "resnet18_0",
                            "checkpoint_sha256": "checkpoint-hash",
                        }
                    )
            records = read_car_csv(
                path,
                architecture="resnet18",
                augmentation="no_flip",
            )
            self.assertEqual(records[0].image_id, "case-0")
            self.assertEqual(records[0].car, 0.25)
            self.assertEqual(records[0].augmentation, "no_flip")
            aligned_records, prediction_records, authorized_experiments = (
                _car_alignment_data(list(records))
            )
            comparisons = mann_whitney_car_comparisons(
                aligned_records,
                prediction_records=prediction_records,
                authorized_experiments=authorized_experiments,
                roi_configuration_sha256="frozen-roi-hash",
                roi_status="FROZEN",
            )
            self.assertEqual(len(comparisons), 6)
            tp_fn = next(row for row in comparisons if row.contrast == "TP_vs_FN")
            self.assertTrue(tp_fn.available)
            validate_car_prediction_alignment(
                records,
                _records(
                    ("case-0", "case-1", "case-2", "case-3"),
                    (1, 1, 0, 0),
                    (0.9, 0.1, 0.1, 0.9),
                ),
                experiment_id="resnet18_0",
                checkpoint_sha256="checkpoint-hash",
                roi_configuration_sha256="frozen-roi-hash",
            )

    def test_car_prediction_alignment_rejects_missing_or_inconsistent_records(
        self,
    ) -> None:
        car_records = self._car_records(
            "resnet18",
            {"TP": [0.2], "FN": [0.3]},
        )
        predictions = _records(
            ("resnet18-TP-0", "resnet18-FN-1"),
            (1, 1),
            (0.9, 0.1),
        )
        for altered, expected_message in (
            (car_records[:1], "image ID"),
            (
                [
                    car_records[0],
                    CARRecord(
                        **{
                            **car_records[1].__dict__,
                            "true_label": 0,
                        }
                    ),
                ],
                "labels",
            ),
            (
                [
                    car_records[0],
                    CARRecord(
                        **{
                            **car_records[1].__dict__,
                            "predicted_label": 1,
                        }
                    ),
                ],
                "labels",
            ),
            (
                [
                    car_records[0],
                    CARRecord(
                        **{
                            **car_records[1].__dict__,
                            "experiment_identifier": "other-run",
                        }
                    ),
                ],
                "experiment ID",
            ),
            (
                [
                    car_records[0],
                    CARRecord(
                        **{
                            **car_records[1].__dict__,
                            "checkpoint_sha256": "other-checkpoint",
                        }
                    ),
                ],
                "checkpoint",
            ),
        ):
            with self.subTest(expected_message=expected_message):
                with self.assertRaisesRegex(ValueError, expected_message):
                    validate_car_prediction_alignment(
                        altered,
                        predictions,
                        experiment_id="resnet18_0",
                        checkpoint_sha256="checkpoint-hash",
                        roi_configuration_sha256="frozen-roi-hash",
                    )

    def test_duplicate_car_image_ids_are_rejected(self) -> None:
        records = self._car_records(
            "resnet18",
            {"TP": [0.2, 0.3]},
        )
        records[1] = CARRecord(
            **{**records[1].__dict__, "image_id": records[0].image_id}
        )
        predictions = _records(
            ("resnet18-TP-0", "resnet18-TP-1"),
            (1, 1),
            (0.9, 0.8),
        )
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_car_prediction_alignment(
                records,
                predictions,
                experiment_id="resnet18_0",
                checkpoint_sha256="checkpoint-hash",
                roi_configuration_sha256="frozen-roi-hash",
            )

    def test_additional_car_image_id_is_rejected(self) -> None:
        records = self._car_records(
            "resnet18",
            {"TP": [0.2], "FN": [0.3]},
        )
        records.append(
            CARRecord(**{**records[0].__dict__, "image_id": "unexpected-image"})
        )
        predictions = _records(
            ("resnet18-TP-0", "resnet18-FN-1"),
            (1, 1),
            (0.9, 0.1),
        )
        with self.assertRaisesRegex(ValueError, "image ID sets"):
            validate_car_prediction_alignment(
                records,
                predictions,
                experiment_id="resnet18_0",
                checkpoint_sha256="checkpoint-hash",
                roi_configuration_sha256="frozen-roi-hash",
            )

    def test_unknown_car_architecture_is_rejected(self) -> None:
        records = self._car_records("resnet18", {"TP": [0.2], "FN": [0.3]})
        records[0] = CARRecord(**{**records[0].__dict__, "architecture": "unknown"})
        aligned_records, prediction_records, authorized_experiments = (
            _car_alignment_data(records)
        )
        with self.assertRaisesRegex(ValueError, "unsupported architecture"):
            mann_whitney_car_comparisons(
                aligned_records,
                prediction_records=prediction_records,
                authorized_experiments=authorized_experiments,
                roi_configuration_sha256="frozen-roi-hash",
                roi_status="FROZEN",
            )


class StatisticalIntegrationTests(unittest.TestCase):
    def test_prediction_csvs_produce_paired_analysis_and_nonempty_report(self) -> None:
        ids = ("n1", "n2", "p1", "p2")
        labels = (0, 0, 1, 1)
        experiment_records = {
            ("resnet18", False): _records(ids, labels, (0.1, 0.4, 0.35, 0.8)),
            ("efficientnet_b0", False): _records(ids, labels, (0.1, 0.2, 0.3, 0.4)),
            ("mobilenet_v2", False): _records(ids, labels, (0.1, 0.2, 0.8, 0.9)),
            ("resnet18", True): _records(ids, labels, (0.1, 0.4, 0.35, 0.8)),
            ("efficientnet_b0", True): _records(ids, labels, (0.1, 0.2, 0.3, 0.4)),
            ("mobilenet_v2", True): _records(ids, labels, (0.1, 0.2, 0.8, 0.9)),
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_paths = {}
            locked_experiments = tuple(
                {
                    "architecture": architecture,
                    "horizontal_flip_enabled": flip,
                    "experiment_id": f"{architecture}_{int(flip)}",
                    "best_checkpoint_sha256": f"{architecture}-{int(flip)}-hash",
                }
                for architecture in (
                    "resnet18",
                    "efficientnet_b0",
                    "mobilenet_v2",
                )
                for flip in (False, True)
            )
            verified_authorization = VerifiedStatisticalAuthorization(
                experiment_lock_sha256="lock-hash",
                final_test_authorization_sha256="authorization-hash",
                classification_threshold=0.5,
                threshold_provenance="synthetic",
                experiment_records=locked_experiments,
            )
            for key, records in experiment_records.items():
                architecture, flip = key
                path = root / f"{architecture}_{int(flip)}.csv"
                metadata_path = root / f"{architecture}_{int(flip)}.metadata.json"
                export_predictions_csv(records, path)
                metadata_path.write_text(
                    json.dumps(
                        {
                            "partition": "test",
                            "test_evaluation_authorized": True,
                            "experiment_id": f"{architecture}_{int(flip)}",
                            "architecture": architecture,
                            "horizontal_flip_enabled": flip,
                            "classification_threshold": 0.5,
                            "threshold_provenance": "synthetic",
                            "checkpoint_sha256": (f"{architecture}-{int(flip)}-hash"),
                        }
                    ),
                    encoding="utf-8",
                )
                input_paths[key] = (path, metadata_path)

            with patch(
                "cardiomegaly.statistics.analysis.verify_statistical_authorization",
                return_value=verified_authorization,
            ):
                results = analyze_prediction_sets(
                    input_paths,
                    experiment_lock_path=root / "experiment_lock.json",
                    authorization_path=root / "authorization.json",
                    resamples=100,
                    seed=42,
                )
            self.assertEqual(len(results.delong_comparisons), 6)
            self.assertEqual(len(results.mcnemar_comparisons), 6)
            self.assertEqual(len(results.paired_auc_differences), 6)
            self.assertEqual(len(results.augmentation_differences), 12)
            self.assertEqual(results.comparison_family_size, 6)
            paths = write_statistical_outputs(
                results,
                root / "statistics",
                source="synthetic_test_only",
            )
            for path in paths.values():
                self.assertTrue(path.is_file())
            with (root / "statistics" / "delong_comparisons.csv").open(
                encoding="utf-8", newline=""
            ) as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            summary = json.loads(
                (root / "statistics" / "statistical_summary.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(summary["status"], "SYNTHETIC_TEST_ONLY")
            self.assertEqual(summary["research_values_generated"], False)
            self.assertEqual(
                results.delong_comparisons[0].auc_a,
                0.75,
            )

    def test_empty_template_generation_labels_results_not_run(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            paths = write_statistical_outputs(
                None,
                Path(temporary_directory) / "statistics",
            )
            summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "NOT_RUN")
            self.assertFalse(summary["research_values_generated"])
            self.assertIn(
                "awaiting", paths["report"].read_text(encoding="utf-8").lower()
            )


if __name__ == "__main__":
    unittest.main()
