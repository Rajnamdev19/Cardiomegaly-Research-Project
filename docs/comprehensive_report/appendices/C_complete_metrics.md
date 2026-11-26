# Appendix C. Complete Validation and Test Metrics

## C.1 Validation tables

The aggregate validation tables are exact byte-copies of archive members:

- [Six-model performance metrics](../tables/validation_per_model_metrics.csv) — ROC-AUC, AP, accuracy, balanced accuracy, precision, sensitivity, specificity, F1, Brier and log loss.
- [Six confusion matrices](../tables/validation_confusion_matrices.csv) — TN/FP/FN/TP at 0.5.
- [Calibration summaries](../tables/validation_calibration_metrics.csv) — ECE/MCE, calibration intercept/slope, Brier and log loss.
- [Calibration bins](../tables/validation_calibration_bins.csv).
- [Per-model error counts](../tables/validation_per_model_error_summary.csv).
- [Flip comparison](../tables/validation_flip_comparison.csv), descriptive only.

Original sources are members of `cloud/kaggle/validation_outputs/backups/validation_analysis_bundle.zip`, `validation_calibration_backup.zip`, and `validation_error_analysis_backup.zip`. Per-image predictions, high-confidence-case rows, and identifier-bearing error records are not included in this report.

## C.2 Test tables

- [Stage 13 per-model metrics](../tables/stage13_per_model_metrics.csv), including fixed-threshold counts, calibration metrics, sample size, threshold, checkpoint hash, and log-loss clip.
- [Stage 13 classification comparison](../tables/stage13_classification_comparison.csv).
- [Reliability-bin values](../tables/stage13_reliability_bins.csv).
- [Per-model percentile-bootstrap intervals](../tables/stage13_model_bootstrap_intervals.csv).
- [Paired AUC/accuracy difference intervals](../tables/stage13_paired_bootstrap_differences.csv).
- [Paired DeLong results](../tables/stage13_paired_delong.csv).
- [Exact McNemar results](../tables/stage13_exact_mcnemar.csv).

These are copied from `results/stage13_independent_test_evaluation_analysis/`. The source prediction files are not copied. The copied tables are derived outputs and should be checked against the source inventory before external release.

## C.3 Accuracy of copies

Files in `tables/` are supplemental convenience copies. They do not replace original archive members or output inventories. No metrics were recomputed to create the tables. The report creation operation copied source bytes or selected aggregate ZIP members and preserved their CSV formatting.
