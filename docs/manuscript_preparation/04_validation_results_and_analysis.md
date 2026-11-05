# Validation Results and Analysis

## Scope and evidence

Validation uses 444 manifest-defined samples (222 per class) split from the
provided training set; each checkpoint was selected using validation ROC-AUC.
Consequently, these are selection-affected exploratory results, not
independent confirmation. Five validation backup ZIPs were verified in the
prior backup audit; the main comparison and calibration numbers below are
also recorded in [`MODEL_SELECTION_DECISION.md`](../../MODEL_SELECTION_DECISION.md).
That document's historical introduction still says local report copies were
unverified; subsequent backup verification superseded that status, but the
old text remains unchanged.

### Fixed-threshold results

At probability threshold 0.5; label 1 is positive. Rates and counts below
come from the reviewed validation outputs; no new calculations were run for
this document.

| Experiment | ROC-AUC | AP | Accuracy | Sensitivity | Specificity | F1 | Brier | Log loss | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet18, no flip | 0.824061 | 0.827209 | 0.740991 | 0.761261 | 0.720721 | 0.746137 | 0.204206 | 0.807379 | 62 | 53 |
| ResNet18, flip | 0.805495 | 0.803890 | 0.722973 | 0.765766 | 0.680180 | 0.734341 | 0.203316 | 0.713968 | 71 | 52 |
| EfficientNet-B0, no flip | 0.796486 | 0.770747 | 0.725225 | 0.765766 | 0.684685 | 0.735931 | 0.184413 | 0.553108 | 70 | 52 |
| EfficientNet-B0, flip | 0.797784 | 0.779046 | 0.731982 | 0.698198 | 0.765766 | 0.722611 | 0.185288 | 0.560046 | 52 | 67 |
| MobileNetV2, no flip | 0.792428 | 0.779210 | 0.713964 | 0.693694 | 0.734234 | 0.708046 | 0.188141 | 0.559467 | 59 | 68 |
| MobileNetV2, flip | 0.785651 | 0.782588 | 0.720721 | 0.734234 | 0.707207 | 0.724444 | 0.189367 | 0.560145 | 65 | 59 |

Complete validation reports also provide confusion matrices, precision,
FPR/FNR and ROC/PR curves. Do not equate these validation predictions with
test results. Validation IDs and pairing should be traced to the archived
prediction verification reports; the Stage 13 basename-ID defect is a
separate later export failure.

### Calibration

| Experiment | ECE | MCE | Calibration slope | Brier |
|---|---:|---:|---:|---:|
| ResNet18, no flip | 0.173038 | 0.366023 | 0.296060 | 0.204206 |
| ResNet18, flip | 0.151327 | 0.265043 | 0.368833 | 0.203316 |
| EfficientNet-B0, no flip | 0.045812 | 0.094716 | 0.860659 | 0.184413 |
| EfficientNet-B0, flip | 0.066807 | 0.151436 | 0.755184 | 0.185288 |
| MobileNetV2, no flip | 0.054160 | 0.106051 | 0.751810 | 0.188141 |
| MobileNetV2, flip | 0.054928 | 0.138764 | 0.900294 | 0.189367 |

Calibration report uses ten equal-width bins and includes reliability
analysis. EfficientNet-B0 without flip has the lowest recorded ECE, MCE,
Brier and log loss among these validation outputs. ECE depends on binning
and sample composition; it is not proof of calibration on another cohort.

## Error analysis

Stage 10 descriptive counts: 30 images misclassified by all six models; 59
by at least five; 47 by exactly one; 202 with any binary prediction
disagreement; and 135 high-confidence wrong-class model-image records
(wrong-class confidence >= 0.90). These do not identify clinical causes or
independent cases. Patient clustering was not modeled.

## Statistical analysis

The frozen validation-only plan uses 2,000 paired image-level bootstrap
resamples (seed 42), percentile 95% intervals, paired DeLong and two-sided
exact McNemar tests. Three architecture comparisons are made within each of
two flip conditions. Bonferroni alpha is 0.05/6 = 0.008333... per test
family. Flip/no-flip is descriptive only. Validation was used for checkpoint
selection; results are exploratory.

The archived/reviewed summary reports no architecture comparison passed
Bonferroni correction and all 12 paired ROC-AUC and accuracy bootstrap
difference intervals include zero. Exact individual validation p-values
and interval endpoints are not reproduced here because they were not
available in the checked local summary; do not infer them.

## Interpretation boundary

ResNet18 no-flip leads on reported validation ROC-AUC, AP, accuracy and F1;
EfficientNet-B0 no-flip leads on reported calibration metrics. This supports
the approved primary/secondary comparison rationale, but not a claim that
one model is statistically superior. These same data influenced checkpoint
selection, and no patient-level independence is established.
