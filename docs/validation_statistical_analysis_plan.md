# Exploratory validation statistical analysis plan

**Status:** Frozen for exploratory validation analysis before validation
inference. This is a separate, non-confirmatory plan; it does not amend the
test-set protocol in `methodology.md`.

## Scope and interpretation

The analysis concerns only the 444 records in the manifest-defined validation
partition. These same records were used to select the best checkpoint in each
training condition. Consequently, validation estimates and tests are
selection-affected and exploratory; they are not independent confirmation,
unbiased final-performance estimates, or a basis for choosing a new model for
test evaluation. No test partition data may be read, enumerated, hashed, or
analyzed by this plan.

The six conditions are the three architectures (`resnet18`, `efficientnet_b0`,
and `mobilenet_v2`) under no-flip and horizontal-flip training. Validation
preprocessing is identical for all conditions and includes no augmentation.
The primary classification threshold is 0.50 and label 1 is positive.

## Input and pairing requirements

Before any statistic is calculated, require six prediction exports with 444
rows each. Match records by the canonical path-relative image identifier
(relative path with its image extension removed), not a basename. Each export
must have unique identifiers, the same exact identifier set and manifest order,
and identical labels. Reject duplicate, missing, extra, non-finite, or
misaligned records. Use full-precision probabilities and logits as exported;
do not round before any metric or test.

All model comparisons are paired on these identical validation records.
Compare the three architecture pairs separately within each flip condition:

1. ResNet18 vs EfficientNet-B0
2. ResNet18 vs MobileNetV2
3. EfficientNet-B0 vs MobileNetV2

This yields six architecture-pair-by-condition comparisons. Do not pool flip
conditions. Flip versus no-flip differences remain descriptive only; no
augmentation inferential tests are planned.

## Prespecified tests and multiplicity

For each of the six comparisons:

- Test paired ROC-AUC differences with the existing paired DeLong
  implementation, using its two-sided normal approximation and half-credit
  tie handling. Require at least two records in each class. Preserve the
  implementation's explicit degenerate-variance outcomes; do not convert an
  unavailable result to a non-significant result.
- Test paired threshold-0.50 correctness differences with the existing
  two-sided exact McNemar test.

Control family-wise alpha at 0.05 using Bonferroni correction across the six
architecture-pair-by-condition comparisons for each test family. Report raw
and adjusted p-values, adjusted alpha (`0.05 / 6 = 0.008333...`), family size,
effect direction, and inference status. The DeLong and McNemar results address
different prespecified outcomes and must be presented separately. Do not add
augmentation contrasts or unplanned subgroups.

## Uncertainty

Use 2,000 paired image-level bootstrap resamples with seed 42 and percentile
95% intervals with linear interpolation, consistent with the existing
methodology. Sample complete validation records with replacement and use one
shared index draw for both models in each comparison. Report paired accuracy
and ROC-AUC difference intervals. For standalone model summaries, retain the
methodology's accuracy, F1, ROC-AUC, and Average Precision interval definitions.
Count one-class resamples; ROC-AUC and Average Precision are undefined for
those draws and are omitted only from their corresponding intervals. Report
the number of valid and undefined resamples. These intervals are not
multiplicity-adjusted and do not remove checkpoint-selection bias.

## CAR and implementation boundary

CAR and its six TP/FN and TN/FP contrasts remain blocked unless a human
explicitly approves and freezes the ROI under the existing methodology.
Validation inference alone does not approve the ROI.

Do not invoke the existing test-only statistical CLI for this work. Any
future validation analysis must be a separate validation-only entry point
that enforces the pairing requirements above, does not require or read
test-authorization artifacts, and has no code path that accesses the test
partition. This plan specifies analyses only; it reports no inferential
results.
