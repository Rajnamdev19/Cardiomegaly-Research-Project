# Independent Test Evaluation — Stage 13

## Frozen selection and evaluation gate

Stage 12 approved ResNet18 no-flip as primary and EfficientNet-B0 no-flip as
secondary; all six architecture/flip conditions were nevertheless frozen for
evaluation. The threshold is 0.5. No test-based model selection, tuning,
retraining, fine-tuning or recalibration was allowed. The experiment lock
SHA-256 is
`8a3517d26cfe104d442eddd2d0ef0ac625d7f0512bf4043a33d3ad6b727d729b`;
authorization SHA-256 is
`7da741c02a01a295b868329ab988c6fac53bc9f2c5cc7f6aedf4472fcb99cece`.
Both bind the approved split/image manifests and six experiment identities.

The test set contains 1,114 images, balanced by recorded class (557/557).
The paired test analysis is at image level. Patient-level independence is
**UNKNOWN**.

## Attempt 01: authorized inference and post-export failure

The approved runner performed inference once for each of the six approved
`best_overall.pth` checkpoints after its hash/provenance checks. It created
six CSVs, six metadata sidecars and six completion markers. A downstream
validation failed because the generic exporter used `Path.stem` rather than
the canonical manifest `image_id`. The CSVs had 1,114 rows in the expected
relative-path order and labels, but filename stems were not unique across
class folders (557 distinct IDs). The failed attempt was preserved; no files
were overwritten or deleted.

Attempt directory:
`results/stage13_independent_test_evaluation/`.
Its prediction origin is actual first-attempt inference, not the later
offline analysis. The corrected analysis must not be described as a second
inference.

## Attempt 02: offline canonical-ID correction

The approved correction used the test-only rows of the split manifest and a
deterministic `relative_path -> canonical image_id` lookup. It changed only
the `image_id` column and preserved every other prediction value. It wrote
six new CSVs and six correction metadata sidecars in
`results/stage13_independent_test_evaluation_attempt_02/predictions/`,
plus `validation_report.json` and `output_inventory.json`.

All corrected exports passed: 1,114 rows and 1,114 unique canonical IDs per
model; all test manifest paths/IDs/labels appeared exactly once; no missing
or extra paths; all six image orders and labels agreed; manifest labels
matched; and all non-ID prediction values matched the original files.
The source attempt and its completion markers remained intact.

## Metrics from corrected predictions

The following results were computed offline from accepted Attempt 02 CSVs;
checkpoints were not loaded and images were not accessed in the analysis
stage. Prediction origin remains Attempt 01. Threshold is fixed at 0.5.

| Experiment | ROC-AUC | AP | Accuracy | Precision | Sensitivity | Specificity | F1 | ECE | MCE | Brier | Log loss | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EfficientNet-B0, flip | 0.784209 | 0.765109 | 0.710054 | 0.729412 | 0.667864 | 0.752244 | 0.697282 | 0.051659 | 0.112440 | 0.192502 | 0.571439 | 419 | 138 | 185 | 372 |
| EfficientNet-B0, no flip | 0.786633 | 0.766317 | 0.711849 | 0.696013 | 0.752244 | 0.671454 | 0.723037 | 0.041795 | 0.096949 | 0.189300 | 0.559767 | 374 | 183 | 138 | 419 |
| MobileNetV2, flip | 0.766249 | 0.756959 | 0.701077 | 0.693103 | 0.721724 | 0.680431 | 0.707124 | 0.033361 | 0.111206 | 0.197441 | 0.576238 | 379 | 178 | 155 | 402 |
| MobileNetV2, no flip | 0.780393 | 0.770355 | 0.701077 | 0.694444 | 0.718133 | 0.684022 | 0.706090 | 0.055288 | 0.093631 | 0.193806 | 0.571939 | 381 | 176 | 157 | 400 |
| ResNet18, flip | 0.813044 | 0.807194 | 0.739677 | 0.723618 | 0.775583 | 0.703770 | 0.748700 | 0.149154 | 0.226154 | 0.201659 | 0.671750 | 392 | 165 | 125 | 432 |
| ResNet18, no flip | 0.814036 | 0.811804 | 0.720826 | 0.697749 | 0.779174 | 0.662478 | 0.736217 | 0.174326 | 0.308862 | 0.214033 | 0.795073 | 369 | 188 | 123 | 434 |

FPR = FP/(FP+TN); FNR = FN/(FN+TP); they are derivable from the displayed
confusion counts but are not separately printed in the report table. Avoid
rounding source values in any reanalysis.

## Prespecified paired comparisons

2,000 paired image-level bootstrap resamples, seed 42, percentile 95%
intervals with linear interpolation were used. Paired DeLong and exact
two-sided McNemar were applied to the three architecture pairs separately
within each flip condition. Bonferroni-adjusted alpha is 0.008333... per
six-comparison test family. Flip/no-flip comparisons are descriptive.

| Flip condition | Pair | DeLong AUC difference | DeLong raw p | Adjusted p | McNemar discordant A-only / B-only | McNemar raw p | Adjusted p |
|---|---|---:|---:|---:|---:|---:|---:|
| No flip | ResNet18 vs EfficientNet-B0 | 0.027404 | 0.036200211 | 0.21720126 | 162 / 152 | 0.6115945 | 1 |
| No flip | ResNet18 vs MobileNetV2 | 0.033644 | 0.0068087604 | 0.040852562 | 151 / 129 | 0.20940486 | 1 |
| No flip | EfficientNet-B0 vs MobileNetV2 | 0.006240 | 0.63208152 | 1 | 147 / 135 | 0.5125135 | 1 |
| Flip | ResNet18 vs EfficientNet-B0 | 0.028835 | 0.02401531 | 0.14409186 | 163 / 130 | 0.061374142 | 0.36824485 |
| Flip | ResNet18 vs MobileNetV2 | 0.046795 | 0.00027317212 | 0.0016390327 | 156 / 113 | 0.010310707 | 0.061864242 |
| Flip | EfficientNet-B0 vs MobileNetV2 | 0.017960 | 0.15517769 | 0.93106614 | 138 / 128 | 0.58115102 | 1 |

The ResNet18/MobileNetV2 DeLong comparisons are significant after the
specified correction in both conditions; no McNemar comparison is. These
are image-level comparisons and remain subject to the unknown patient
structure. Statistical significance does not establish clinical value or
external generalization.

## Final report and provenance

- Report SHA-256:
  `8347ea6471895d01accdd5b03670f6b2feb28f864c15f60433cf67805ab9b0df`
- Analysis `output_inventory.json` SHA-256:
  `ebfbd7f789705544417323e1276107b9e71d8cdd24d8a90cb7b01e301cf52b87`
- Corrected-export validation report SHA-256:
  `c0dd892773e9153e01ebb97a69657f9a56b9fb613538315a5eff03e567b57b76`
- Corrected-export inventory SHA-256:
  `b43fa0c4ef35cad91f11272937b073a30172e7092ab20a6b54ccffde925949eb`
- Combined Stage 13 backup ZIP SHA-256:
  `dead2b350a01d615b5a7b39cbf73800ecfacf8b2429a2bb9bc7a5f020ccef4e9`

The analysis inventory covers 21 payload files (metrics, calibration,
statistics, plots, metadata and report), excluding the inventory itself.
See [`08_reproducibility_and_artifact_inventory.md`](08_reproducibility_and_artifact_inventory.md)
for the complete output list.

## Claims to avoid

Do not call the six test estimates patient-independent, external validation,
clinical validation, or evidence of deployable diagnostic performance.
Do not claim the corrected CSVs were generated by a second inference. Do not
use this test set to alter the model-selection decision or threshold.
