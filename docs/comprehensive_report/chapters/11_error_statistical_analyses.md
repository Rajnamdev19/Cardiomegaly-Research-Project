# 11. Comparative Error and Statistical Analyses

## 11.1 Stage 10 comparative error analysis

Stage 10 used six verified validation prediction sets, 444 images, and threshold 0.5. The analysis is descriptive and did not tune thresholds or make inferential/causal claims.

| Model / condition | TP | TN | FP | FN | Errors | Error rate |
|---|---:|---:|---:|---:|---:|---:|
| ResNet18, no flip | 169 | 160 | 62 | 53 | 115 | 0.259009 |
| ResNet18, flip | 170 | 151 | 71 | 52 | 123 | 0.277027 |
| EfficientNet-B0, no flip | 170 | 152 | 70 | 52 | 122 | 0.274775 |
| EfficientNet-B0, flip | 155 | 170 | 52 | 67 | 119 | 0.268018 |
| MobileNetV2, no flip | 154 | 163 | 59 | 68 | 127 | 0.286036 |
| MobileNetV2, flip | 163 | 157 | 65 | 59 | 124 | 0.279279 |

Aggregate results: 30 images misclassified by all six models; 59 misclassified by at least five; 47 misclassified by exactly one; 242 with unanimous binary predictions; 202 with any prediction disagreement; and **135 high-confidence wrong-class model-image records**. A high-confidence wrong-class record is a model-image pair for which the incorrect predicted class has probability at least 0.90. The 135 count is not a unique-image count. These data do not establish radiographic causes, pathology, patient counts, or error causality.

**Figures 12–15.** [Common-error overlap](../figures/validation/common_error_overlap.png), [per-model error distribution](../figures/validation/model_wise_error_distribution.png), [prediction disagreement](../figures/validation/prediction_disagreement_distribution.png), and [FP/FN comparison](../figures/validation/false_positive_false_negative_comparison.png). Exact aggregates are copied in [validation_per_model_error_summary.csv](../tables/validation_per_model_error_summary.csv); per-image case files remain in the archive and are not reproduced here.

## 11.2 Stage 11 validation statistical analysis

The frozen validation-only plan uses the same 444 paired validation images and separates three architecture comparisons within each flip condition. ROC-AUC differences use the project paired DeLong implementation with two-sided normal approximation and half-credit ties. Threshold correctness uses a two-sided exact McNemar test at 0.5. Each test family has six comparisons and Bonferroni-adjusted alpha 0.008333… . The plan additionally uses 2,000 paired case-bootstrap draws, seed 42, percentile 95% intervals with linear interpolation; one-class draws are counted and excluded only for undefined ROC-AUC/AP intervals. Paired differences use shared sampled indices.

The archived validation comparison table and bootstrap output are copied to [validation_statistical_comparisons.csv](../tables/validation_statistical_comparisons.csv) and [validation_bootstrap_results.csv](../tables/validation_bootstrap_results.csv). Their matching original files are in `cloud/kaggle/validation_outputs/backups/validation_statistical_backup.zip`. The archived summary states that no architecture comparison passed its corrected test threshold and all 12 paired ROC-AUC and accuracy bootstrap intervals included zero. Validation is selection-affected, and all inference is image-level.

**Figures 16–17.** [Validation paired ROC-AUC intervals](../figures/validation/validation_paired_auc_differences.png) and [paired accuracy intervals](../figures/validation/validation_paired_accuracy_differences.png). They visualize estimation intervals, not a replacement for corrected tests.

## 11.3 Stage 13 test statistical analysis

Stage 13 follows the frozen same-family comparison plan on corrected prediction exports. The full six DeLong rows, six McNemar rows, model bootstrap intervals, and paired AUC/accuracy intervals are copied to Appendix C tables. Results include two corrected DeLong findings (ResNet18 vs MobileNetV2 under each flip condition); no McNemar comparison passed correction. Non-significance is not evidence of equivalence. Patient clustering was not modeled because patient linkage is unknown.

## 11.4 Interpretation safeguards

Do not treat validation tests as confirmatory, because validation selected the checkpoints. Do not infer a flip effect from descriptive between-condition differences. Do not equate image-level bootstrap uncertainty with patient-level uncertainty. Do not interpret error overlap as an independent set of patients or explanations for model behavior. Keep the results for each model, outcome, and test family separate.
