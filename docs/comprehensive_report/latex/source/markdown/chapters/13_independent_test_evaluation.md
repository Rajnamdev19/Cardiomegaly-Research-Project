# 13. Stage 13 Independent Test Evaluation

## 13.1 Frozen protocol

Stage 13 is complete. All six checkpoint identities were frozen; final evaluation required a verified test dataset reconstructed from audit/image/split manifests, a complete six-run experiment lock, explicit authorization, matching hashes, deterministic preprocessing, and threshold 0.5. No test tuning, retraining, threshold selection, recalibration, checkpoint replacement, or test-based model selection was allowed. The authorization JSON is a local unsigned workflow control, not a cryptographic signature.

The test partition contains 1,114 images, balanced by recorded directory label (557/557). This is an image-level held-out sample. Patient-level independence, external validation, and natural-prevalence performance are not established.

## 13.2 Attempt 01 and Attempt 02 chronology

The authorized evaluator loaded each checkpoint for inference once and generated Attempt 01 CSVs and sidecars under `results/stage13_independent_test_evaluation/`. Post-export validation found 1,114 rows but only 557 unique basename-stem IDs per model because the same stems occur in the two class folders. The failed outputs remain preserved as the original inference record.

Attempt 02 under `results/stage13_independent_test_evaluation_attempt_02/` joined the approved test manifest’s relative paths to canonical IDs and changed only the identifier column. The validation report records the full 1,114 unique-ID coverage, aligned path order and labels, and unchanged non-ID prediction values. This was an offline correction—not a second inference and not a result alteration.

Stage 13 analysis consumed Attempt 02 exports; its metadata records Attempt 01 as prediction origin, no checkpoint loading, no test-image access, and no inference during analysis.

## 13.3 All-six test results

The original copied machine-readable aggregate table is [stage13_per_model_metrics.csv](../tables/stage13_per_model_metrics.csv). Confusion counts and derived classification measures are in [stage13_classification_comparison.csv](../tables/stage13_classification_comparison.csv).

| Model / condition | ROC-AUC | AP | Accuracy | Precision | Sensitivity | Specificity | F1 | TN/FP/FN/TP |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| ResNet18, no flip | 0.814036 | 0.811804 | 0.720826 | 0.697749 | 0.779174 | 0.662478 | 0.736217 | 369/188/123/434 |
| ResNet18, flip | 0.813044 | 0.807194 | 0.739677 | 0.723618 | 0.775583 | 0.703770 | 0.748700 | 392/165/125/432 |
| EfficientNet-B0, no flip | 0.786633 | 0.766317 | 0.711849 | 0.696013 | 0.752244 | 0.671454 | 0.723037 | 374/183/138/419 |
| EfficientNet-B0, flip | 0.784209 | 0.765109 | 0.710054 | 0.729412 | 0.667864 | 0.752244 | 0.697282 | 419/138/185/372 |
| MobileNetV2, no flip | 0.780393 | 0.770355 | 0.701077 | 0.694444 | 0.718133 | 0.684022 | 0.706090 | 381/176/157/400 |
| MobileNetV2, flip | 0.766249 | 0.756959 | 0.701077 | 0.693103 | 0.721724 | 0.680431 | 0.707124 | 379/178/155/402 |

ResNet18 without flip led ROC-AUC and AP; ResNet18 with flip led accuracy and F1. No single model led every metric. This describes the supplied test sample, not clinical deployment.

## 13.4 Figures and calibration

**Figure 18.** [Stage 13 ROC curves](../figures/stage13/roc_curves.svg).  
**Figure 19.** [Stage 13 precision–recall curves](../figures/stage13/precision_recall_curves.svg).  
**Figure 20.** [Stage 13 calibration reliability](../figures/stage13/calibration_reliability.svg).  
**Figure 21.** [All-model metric comparison](../figures/stage13/metric_comparison.svg).  
**Figures 22–27.** Six [confusion matrices](../figures/stage13/), each at the fixed 0.5 threshold.

**Figure 28.** [Paired bootstrap differences](../figures/stage13/paired_bootstrap_differences.svg), directly visualized from the recorded interval CSV.  
**Figure 29.** [Bonferroni-adjusted paired-test p-values](../figures/stage13/corrected_pairwise_p_values.svg), directly visualized from the recorded DeLong and McNemar CSVs. Neither chart recomputes statistics.

The ten-bin calibration rows are in [stage13_reliability_bins.csv](../tables/stage13_reliability_bins.csv). MobileNetV2 with flip had the lowest ECE (0.033361); EfficientNet-B0 without flip had the lowest MCE (0.096949), Brier score (0.189300), and log loss (0.559767). The log-loss calculation clipped probabilities at `1e-15`. No recalibration was fitted.

## 13.5 Paired comparisons and uncertainty

There are six architecture-pair comparisons (three pairs within each flip condition) for each test family. DeLong compares paired ROC-AUC; exact McNemar compares paired correctness at 0.5. Bonferroni controls family-wise alpha at 0.05 across six comparisons. Thus, the raw-p comparison cutoff is `0.05/6 = 0.008333…`; equivalently, Bonferroni-adjusted p-values are compared with 0.05.

ResNet18 versus MobileNetV2 ROC-AUC differences passed Bonferroni correction in both conditions (raw p=0.006808760 and adjusted p=0.040852562 without flip; raw p=0.000273172 and adjusted p=0.001639033 with flip). No McNemar comparison passed correction. These are paired image-level outcomes; unknown patient clustering could affect uncertainty.

All six per-model bootstrap intervals and all paired difference intervals (2,000 image resamples, seed 42, percentile 95% with linear interpolation) are preserved in [per-model intervals](../tables/stage13_model_bootstrap_intervals.csv) and [paired intervals](../tables/stage13_paired_bootstrap_differences.csv). One-class draws are handled as documented in Appendix D. Intervals are not multiplicity adjusted and do not account for patient clustering or between-seed/site variation.

## 13.6 Provenance records

Primary analysis records are `results/stage13_independent_test_evaluation_analysis/provenance/analysis_metadata.json`, `output_inventory.json`, and `reports/stage13_test_evaluation_report.md`. Corrected-export validation and inventory reside in Attempt 02. The full 63-payload backup archive is `cloud/kaggle/validation_outputs/backups/stage13_independent_test_evaluation_backup.zip`; its SHA-256 is recorded in `RESEARCH_LOG.md` as `dead2b350a01d615b5a7b39cbf73800ecfacf8b2429a2bb9bc7a5f020ccef4e9`. Preserve the exact source metadata/inventory when distributing results.
