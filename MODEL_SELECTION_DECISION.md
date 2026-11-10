# Final Model-Selection Decision — Approved

**Status: APPROVED. Stage 12 is COMPLETE. Stage 13 is COMPLETE; this document
preserves its frozen authorization protocol.**

This document records the approved Stage 12 model-selection decision and the
frozen Stage 13 protocol. The validation results supporting selection were
reviewed from Kaggle outputs. Stage 13 was subsequently completed; its
execution, results, and provenance are recorded in the report linked from
[`RESEARCH_LOG.md`](./RESEARCH_LOG.md). This decision record does not replace
that report or alter the frozen selection.

## Evidence and provenance

The approved methodology and exploratory validation statistical plan were
reviewed alongside the user-provided Kaggle results. The local archived
experiment summary, [`analysis_summary.md`](./cloud/kaggle/experiment_exports/analysis_outputs/analysis_summary.md),
independently states that six experiments have 15 completed history entries,
the highest validation ROC-AUC is 0.824061 for ResNet18 without flip, and
held-out test evaluation had not yet been performed when that validation
summary was created.

At the time this Stage 12 decision was prepared, the detailed per-model
performance, calibration, error-analysis, and statistical values below were
supplied from results reviewed in Kaggle outputs; corresponding detailed
reports were not present at their expected exact-name paths. This preserves
the decision's original result provenance. Subsequent validation-backup and
Stage 13 verification is recorded in [`RESEARCH_LOG.md`](./RESEARCH_LOG.md).
Therefore:

- The numbers are recorded as **Kaggle-reviewed, user-supplied results**.
- This decision does not claim that its individual validation tables were
  recomputed or independently hash-verified here; consult the verified
  validation archives and manifests referenced by the research log.
- The statistical summary includes no individual raw/adjusted p-values or
  numeric bootstrap limits; only the supplied family-level findings are
  recorded. Do not infer missing individual values.
- The six local experiment ZIPs contain `artifact_provenance.json` entries
  that record the `best_overall.pth` SHA-256 values listed in the test
  protocol below. All six provenance-recorded values were cross-checked
  against the successful Kaggle compatibility report and match. Checkpoint
  bytes were not rehashed or loaded for the Stage 12 decision; the frozen
  protocol required a pre-load rehash, completed and recorded for Stage 13.

## Validation performance comparison

All metrics are for 444 development-validation samples at the fixed 0.5
classification threshold, as supplied from Kaggle outputs. Label 1 is
positive. ECE/calibration details are in the next table. Counts and metrics
are validation-only, selection-affected results.

| Experiment | ROC-AUC | Average Precision | Accuracy | Sensitivity | Specificity | F1 | Brier | Log loss | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet18, no flip (`resnet18_no_flip_84379f5ec71e`) | 0.824061 | 0.827209 | 0.740991 | 0.761261 | 0.720721 | 0.746137 | 0.204206 | 0.807379 | 62 | 53 |
| ResNet18, flip (`resnet18_horizontal_flip_06a436565256`) | 0.805495 | 0.803890 | 0.722973 | 0.765766 | 0.680180 | 0.734341 | 0.203316 | 0.713968 | 71 | 52 |
| EfficientNet-B0, no flip (`efficientnet_b0_no_flip_172a343a928e`) | 0.796486 | 0.770747 | 0.725225 | 0.765766 | 0.684685 | 0.735931 | 0.184413 | 0.553108 | 70 | 52 |
| EfficientNet-B0, flip (`efficientnet_b0_horizontal_flip_6a975bd7d674`) | 0.797784 | 0.779046 | 0.731982 | 0.698198 | 0.765766 | 0.722611 | 0.185288 | 0.560046 | 52 | 67 |
| MobileNetV2, no flip (`mobilenet_v2_no_flip_42c7dd238088`) | 0.792428 | 0.779210 | 0.713964 | 0.693694 | 0.734234 | 0.708046 | 0.188141 | 0.559467 | 59 | 68 |
| MobileNetV2, flip (`mobilenet_v2_horizontal_flip_98e1f9823674`) | 0.785651 | 0.782588 | 0.720721 | 0.734234 | 0.707207 | 0.724444 | 0.189367 | 0.560145 | 65 | 59 |

## Calibration comparison

Calibration metrics below are likewise the supplied Kaggle-reviewed
validation results.

| Experiment | ECE | MCE | Calibration slope | Brier |
|---|---:|---:|---:|---:|
| ResNet18, no flip | 0.173038 | 0.366023 | 0.296060 | 0.204206 |
| ResNet18, flip | 0.151327 | 0.265043 | 0.368833 | 0.203316 |
| EfficientNet-B0, no flip | 0.045812 | 0.094716 | 0.860659 | 0.184413 |
| EfficientNet-B0, flip | 0.066807 | 0.151436 | 0.755184 | 0.185288 |
| MobileNetV2, no flip | 0.054160 | 0.106051 | 0.751810 | 0.188141 |
| MobileNetV2, flip | 0.054928 | 0.138764 | 0.900294 | 0.189367 |

## Error analysis and paired comparisons

The reviewed error-analysis output reports:

- Misclassified by all six models: **30** images.
- Misclassified by at least five: **59** images.
- Misclassified by exactly one: **47** images.
- Any binary prediction disagreement: **202** images.
- High-confidence incorrect model-image records: **135**, using confidence
  in the wrong predicted class >= 0.90.

Per-model FP/FN totals are shown in the performance table. Flip/no-flip
error-count effects are descriptive; no inferential augmentation comparison
is used.

The reviewed statistical analysis covered the six architecture-pair
comparisons within the two flip conditions using paired DeLong and two-sided
exact McNemar tests, with 2,000 paired image-level bootstrap resamples and
seed 42. Each six-comparison test family used Bonferroni alpha
`0.05/6 = 0.008333...`. As supplied:

- No architecture comparison passed its Bonferroni-adjusted threshold.
- All 12 paired ROC-AUC and accuracy bootstrap difference intervals include
  zero.
- Horizontal-flip versus no-flip comparisons remain descriptive.
- Patient overlap is **UNKNOWN**.

These are exploratory validation comparisons because validation ROC-AUC
selected each checkpoint. They are selection-affected and do not establish
confirmatory statistical significance, equivalence, or independent
generalization. The exact individual p-values, adjusted p-values, and
interval endpoints are not supplied here and are not invented.

## Discrimination, calibration, and candidate trade-offs

ROC-AUC and Average Precision measure discrimination/ranking. They do not
establish that predicted probability magnitudes are calibrated. ECE,
calibration slope, Brier score, and log loss characterize probability
calibration or probabilistic prediction quality. Fixed-threshold accuracy,
sensitivity, specificity, F1, FP, and FN describe decisions at threshold
0.5. These measures answer different questions and should not be collapsed
into one claim of overall or clinical superiority.

### Approved primary model: ResNet18 without horizontal flipping

**Approved primary model:** `resnet18_no_flip_84379f5ec71e`.

It leads the six validation experiments on ROC-AUC (0.824061), Average
Precision (0.827209), accuracy (0.740991), and F1 (0.746137). Its sensitivity
is 0.761261; the highest sensitivity is 0.765766, tied between ResNet18 with
flip and EfficientNet-B0 without flip. Its specificity is 0.720721 and its
calibration is poorer than EfficientNet-B0 without flip (ECE 0.173038 versus
0.045812; Brier 0.204206 versus 0.184413; log loss 0.807379 versus 0.553108).
Its 62 FP and 53 FN total 115 errors, the fewest of the six supplied counts.

### Approved secondary model: EfficientNet-B0 without horizontal flipping

**Approved secondary model:** `efficientnet_b0_no_flip_172a343a928e`,
retained for research comparison, not as a statistically established winner.

It leads on calibration among the six reported results (ECE 0.045812, MCE
0.094716, slope 0.860659, and lowest Brier 0.184413 and log loss 0.553108).
Its threshold accuracy is 0.725225, sensitivity 0.765766, specificity
0.684685, and it has 70 FP plus 52 FN (122 errors). These trade-offs are
weaker on the reported discrimination and error-count summary than ResNet18
without flip, while probability calibration is better.

**Approved decision:** use ResNet18 without flip as the primary research
model for discrimination and fixed-threshold classification; retain
EfficientNet-B0 without flip as the secondary calibration-focused research
comparison. This is not a claim of statistically established superiority:
no comparison passed adjusted alpha, and validation-based checkpoint
selection makes these results exploratory. Neither designation implies
clinical suitability.

## Frozen independent-test protocol

The user approved this protocol and authorized Stage 13 evaluation of all
six existing checkpoints on the 1,114 held-out test images. This section
preserves the frozen authorization and procedure; Stage 13 is now
**COMPLETE**. The resulting report and provenance are linked from
[`RESEARCH_LOG.md`](./RESEARCH_LOG.md).

### Checkpoints

To preserve the original objective of comparing all three architectures
under both augmentation conditions, evaluate all six existing
`best_overall.pth` checkpoints—not only the primary and secondary candidates:

1. `resnet18_no_flip_84379f5ec71e/best_overall.pth`
2. `resnet18_horizontal_flip_06a436565256/best_overall.pth`
3. `efficientnet_b0_no_flip_172a343a928e/best_overall.pth`
4. `efficientnet_b0_horizontal_flip_6a975bd7d674/best_overall.pth`
5. `mobilenet_v2_no_flip_42c7dd238088/best_overall.pth`
6. `mobilenet_v2_horizontal_flip_98e1f9823674/best_overall.pth`

The SHA-256 values below are copied from each local experiment archive's
`artifact_provenance.json` metadata. This task did not rehash or load
checkpoint bytes. All six values were cross-checked against the successful
Kaggle compatibility report and match. These experiment IDs, checkpoint
paths, and hashes are frozen for Stage 13. Rehash each checkpoint immediately
before loading it and fail closed on any mismatch.

| Experiment ID | Checkpoint | Provenance-recorded SHA-256 |
|---|---|---|
| `resnet18_no_flip_84379f5ec71e` | `best_overall.pth` | `0994f13ff50e230ed0f042b0fe5f67394b33d58b926e45b8737d9bfe189f1c48` |
| `resnet18_horizontal_flip_06a436565256` | `best_overall.pth` | `fc6a34320c80f21daf35565530101efeed9b5267f6e7a9ea8e37e56aee518998` |
| `efficientnet_b0_no_flip_172a343a928e` | `best_overall.pth` | `1b0a46b4db8eda4b01619215baa4ef8cfd6f75c211e1ea203cb8f2eec8e2071d` |
| `efficientnet_b0_horizontal_flip_6a975bd7d674` | `best_overall.pth` | `b2e48ada981ee95a57c69093036e6ba72d19a80a09e388bfc3c2bc8bba57d3e6` |
| `mobilenet_v2_no_flip_42c7dd238088` | `best_overall.pth` | `dee7bf8508e7fe67824c4e74b100cbd5e9b9242dc586a8d61dcd743209e97a96` |
| `mobilenet_v2_horizontal_flip_98e1f9823674` | `best_overall.pth` | `aaae3fee9efdd06caa197f26bc85a475f1e99f67608c5b365c85f4654de3a168` |

### Fixed procedure and reporting

- Dataset: the authorized 1,114-image held-out test partition.
- Models/source/preprocessing: use the frozen, verified source snapshot and
  exactly the six hash-matched checkpoints listed above. Apply the approved
  deterministic evaluation preprocessing; no training augmentation at
  evaluation.
- Threshold: fixed at **0.5** (`probability >= 0.5` predicts positive).
  No threshold optimization, test-time tuning, recalibration, retraining,
  checkpoint replacement, or model selection using test results.
- Per-model metrics: ROC-AUC, non-interpolated Average Precision, accuracy,
  precision, sensitivity/recall, specificity, F1, TN/FP/FN/TP confusion
  counts, FPR, FNR, ECE using ten fixed equal-width bins, Brier score, and
  binary log loss.
- Uncertainty/comparisons: use 2,000 case-level bootstrap resamples with seed
  42 and linear-interpolated percentile 95% intervals for accuracy, F1,
  ROC-AUC, and Average Precision; count one-class draws and exclude them only
  for undefined ROC-AUC/AP intervals. Use paired DeLong and two-sided exact
  McNemar for the three architecture pairs separately within each flip
  condition, with six-comparison Bonferroni correction per test family
  (`0.05/6`). Keep flip/no-flip comparisons descriptive. Do not perform CAR
  unless its separately required human ROI approval and frozen-hash gate is
  satisfied.
- Report all six models and their provenance together. Candidate labels are
  interpretive only and cannot be used to omit any of the six experiments.
  Patient-level independence remains unverified and patient overlap unknown.

## Approval record and remaining limitations

The user explicitly approved ResNet18 without horizontal flip as primary,
EfficientNet-B0 without horizontal flip as secondary, and the frozen Stage 13
protocol evaluating all six listed checkpoints. Stage 12 and Stage 13 are
**COMPLETE**. Stage 13 results and provenance are recorded in the linked
execution report; test findings are image-level, and patient-level
independence is **UNKNOWN**. No clinical suitability claims are made.
