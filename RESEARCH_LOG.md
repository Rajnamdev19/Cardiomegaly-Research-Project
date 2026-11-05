# Cardiomegaly Research Log

This log records the research workflow using the project owner's approved
14-stage roadmap. Stage status is the status supplied by the project owner.
The older engineering milestone plan in
[`docs/implementation_plan.md`](./docs/implementation_plan.md) remains
supplementary technical documentation and is not replaced or renumbered here.

## Fixed 14-stage roadmap and status

The stage names and order below are authoritative and are preserved exactly:

1. Dataset preparation and research setup — **COMPLETE**
2. Model development — **COMPLETE**
3. Model training — **COMPLETE**
4. Reproducibility and checkpoint verification — **COMPLETE**
5. Validation inference — **COMPLETE**
6. Prediction verification — **COMPLETE**
7. Performance evaluation — **COMPLETE**
8. Calibration analysis — **COMPLETE**
9. Prediction and analysis backups — **COMPLETE**
10. Comparative error analysis — **COMPLETE**
11. Statistical comparative analysis — **COMPLETE**
12. Final model-selection decision — **COMPLETE**
13. Independent test evaluation — **COMPLETE**
14. Research paper preparation — **NOT STARTED**

Stage 13 evaluated all six approved checkpoints on the 1,114-image held-out
test dataset under the frozen protocol in
[`MODEL_SELECTION_DECISION.md`](./MODEL_SELECTION_DECISION.md). Predictions
originated in the first authorized inference attempt; canonical image IDs
were corrected offline from the approved manifest, and the failed first
attempt was preserved unchanged. The final report and analysis-output
inventory hashes are recorded below. Stage 9 backup verification is
complete; Stage 14 has NOT STARTED.

## Stage evidence and record

### Stage 1. Dataset preparation and research setup — COMPLETE

- The project documentation records a dataset audit of 5,552 valid 128 x 128
  grayscale PNG files, no corrupt or wrong-sized images, and no exact
  duplicate groups. The audit and identity limitations are documented in
  [`docs/PROJECT_STATUS.md`](./docs/PROJECT_STATUS.md) and
  [`docs/data_card.md`](./docs/data_card.md).
- The development split has 3,994 training and 444 validation records, with
  222 records per label in validation. The approved split-manifest SHA-256 is
  `12f2eca66411719680e6da0659a36e45e9def46cdf9e683e3d0f3e7cc70fb59a`;
  the image-integrity-manifest SHA-256 is
  `06d27664abba6e1de274851deca9b263cf5836aecca434f112205607dd70d7d8`.
- Patient identity and patient-level independence remain unverified; this
  limitation is not resolved by the image-level split.

### Stage 2. Model development — COMPLETE

- The implemented model set is ResNet18, EfficientNet-B0, and MobileNetV2,
  each with a one-logit binary classifier head. Architecture and trainability
  choices are recorded in [`docs/architecture.md`](./docs/architecture.md)
  and [`docs/methodology.md`](./docs/methodology.md).
- The training/evaluation source and tests are maintained under
  [`src/cardiomegaly`](./src/cardiomegaly).

### Stage 3. Model training — COMPLETE

- Six Kaggle experiments cover the three architectures with horizontal flip
  enabled and disabled. The archived analysis summary records 15 completed
  history records per experiment and states that held-out test evaluation was
  not performed:
  [`analysis_summary.md`](./cloud/kaggle/experiment_exports/analysis_outputs/analysis_summary.md).
- The archived summary reports highest validation ROC-AUC `0.824061` for
  ResNet18 without horizontal flip. Its descriptive horizontal-flip ROC-AUC
  deltas are ResNet18 `-0.018566`, EfficientNet-B0 `+0.001299`, and
  MobileNetV2 `-0.006777`; validation-loss deltas are `-0.093409`,
  `+0.006938`, and `+0.000678`, respectively. These are validation results
  from a single seed, not independent test estimates or significance results.
- Training protocol and checkpoint selection details are also documented in
  [`docs/PROJECT_STATUS.md`](./docs/PROJECT_STATUS.md). Do not infer patient-
  level independence or clinical validity from these runs.

### Stage 4. Reproducibility and checkpoint verification — COMPLETE

- The packaged source snapshot was independently verified against its own
  manifest and identified as the training runtime source; its Git commit field
  is not treated as a byte-for-byte description of that packaged snapshot.
- The project records a successful load-only Kaggle checkpoint compatibility
  report: `overall_status: PASS` for all six `best_overall.pth` checkpoints,
  including strict state-dictionary and architecture/classifier checks. This
  is the reported Kaggle artifact
  `/kaggle/working/validation_checkpoint_compatibility.json`; this
  compatibility report describes load-only checks, not a forward pass.
- The standalone verifier is
  [`validation_checkpoint_compatibility.py`](./cloud/kaggle/validation_compatibility_staging/validation_checkpoint_compatibility.py).
  Compatibility testing did not perform a forward pass.
- The six local experiment ZIPs also contain `artifact_provenance.json`
  metadata recording SHA-256 values for their `best_overall.pth` files. Those
  six recorded values are listed in
  [`MODEL_SELECTION_DECISION.md`](./MODEL_SELECTION_DECISION.md). All six
  provenance-recorded values were cross-checked against the successful
  Kaggle compatibility report and match. Checkpoint bytes were not rehashed
  or loaded during the Stage 12 decision revision; during Stage 13, each
  checkpoint was rehashed immediately before loading and checked against
  its frozen SHA-256.

### Stage 5. Validation inference — COMPLETE

- Validation inference was separately gated to the approved development
  validation partition and its exact 444 manifest-ordered records. The
  separately staged runner is
  [`validation_inference.py`](./cloud/kaggle/validation_compatibility_staging/validation_inference.py).
- The runner records prediction outputs and provenance in
  `/kaggle/working/validation_predictions/`, including
  `validation_inference_metadata.json`. Validation inference is not repeated
  by the current error-analysis script.

### Stage 6. Prediction verification — COMPLETE

- Prior Phase A checks report matching validation membership/order and labels
  across the six experiments, canonical relative-path IDs, and the balanced
  222/222 label counts. The analysis scripts revalidate the input files rather
  than trusting a prior report alone.
- The approved development split and image manifest hashes are checked by the
  inference workflow. No held-out test image path is used by the Stage 10
  script.

### Stage 7. Performance evaluation — COMPLETE

- Detailed six-experiment performance metrics were reviewed from Kaggle
  outputs and are recorded in
  [`MODEL_SELECTION_DECISION.md`](./MODEL_SELECTION_DECISION.md): ROC-AUC,
  Average Precision, accuracy, sensitivity, specificity, F1, Brier score,
  log loss, FP, and FN. ResNet18 without flip had the highest reported
  ROC-AUC (0.824061), AP (0.827209), accuracy (0.740991), and F1 (0.746137).
- These are development-validation metrics and are selection-affected because
  validation ROC-AUC was used to select checkpoints. The metrics report and
  prediction outputs are included in the Stage 9 verified validation backup
  archives.

### Stage 8. Calibration analysis — COMPLETE

- [`validation_calibration.py`](./cloud/kaggle/validation_compatibility_staging/validation_calibration.py)
  defines ten equal-width probability bins, ECE/MCE, calibration intercept
  and slope, Brier score, log loss, failure reporting, and reliability plots.
- Calibration results were reviewed from Kaggle outputs and are in
  [`MODEL_SELECTION_DECISION.md`](./MODEL_SELECTION_DECISION.md). EfficientNet-
  B0 without flip had ECE 0.045812 and slope 0.860659; ResNet18 without flip
  had ECE 0.173038 and slope 0.296060. This shows a calibration/discrimination
  trade-off, not clinical suitability.
- The calibration report, metrics, bins, metadata, and reliability plot are
  included in the Stage 9 verified calibration backup archive.

### Stage 9. Prediction and analysis backups — COMPLETE

- The available local experiment export directory contains six experiment
  archives and a consolidated `analysis_outputs.zip`; its human-readable
  summary is [`analysis_summary.md`](./cloud/kaggle/experiment_exports/analysis_outputs/analysis_summary.md).
- The Stage 10 runner and prior metrics/calibration runners are staged in
  [`validation_compatibility_staging`](./cloud/kaggle/validation_compatibility_staging)
  with Python-file hashes in
  [`SHA256SUMS.txt`](./cloud/kaggle/validation_compatibility_staging/SHA256SUMS.txt).
- All five original validation backup archives were read-only verified.
  Their embedded SHA-256 manifests matched the archive members for the
  consolidated analysis, calibration, comparative error, and statistical
  archives. The standalone prediction archive has no embedded manifest; its
  seven files were byte-identical to their copies in the verified analysis
  bundle.
- The consolidated Stage 13 backup is
  [`stage13_independent_test_evaluation_backup.zip`](./cloud/kaggle/validation_outputs/backups/stage13_independent_test_evaluation_backup.zip).
  It contains 63 payload files, separating the preserved failed attempt,
  corrected exports, complete Stage 13 analysis, and frozen provenance
  artifacts. Its SHA-256 is
  `dead2b350a01d615b5a7b39cbf73800ecfacf8b2429a2bb9bc7a5f020ccef4e9`.
  The archive's SHA-256 manifest and ZIP CRC checks passed, its membership
  matched the expected inventory, and all 63 payload hashes matched.
- Per project-owner confirmation, all six backup ZIP archives (the five
  validation archives and the Stage 13 archive) were copied to a second,
  physically separate laptop, and SHA-256 verification there completed
  successfully. The original research artifacts remain preserved. No
  medical research outputs were uploaded to third-party cloud storage.
- Stage 9 is COMPLETE. This records the project owner's confirmation of the
  separate-laptop copy and verification; no such drive was connected during
  the local read-only storage inspection.

### Stage 10. Comparative error analysis — COMPLETE

- Added
  [`validation_error_analysis.py`](./cloud/kaggle/validation_compatibility_staging/validation_error_analysis.py),
  which validates all six fixed-threshold prediction CSVs and emits
  descriptive per-model/per-image error tables, common-error and FP/FN
  overlaps, disagreement summaries, high-confidence errors, paired
  flip/no-flip count comparisons, visualizations, and provenance metadata.
- High-confidence error is defined as confidence in the incorrect predicted
  class of at least 0.90: false negatives have positive probability at most
  0.10; false positives have positive probability at least 0.90. This avoids
  contradictory criteria under the fixed 0.5 threshold.
- Actual comparative error results were reviewed from Kaggle outputs:
  FP/FN by experiment are listed in
  [`MODEL_SELECTION_DECISION.md`](./MODEL_SELECTION_DECISION.md); 30 images
  were errors for all six models, 59 for at least five, 47 for exactly one,
  202 showed prediction disagreement, and 135 model-image records met the
  high-confidence wrong-class criterion. The Stage 10 script also passed
  static and synthetic-only checks during preparation.
- The report, metadata, tables, and plots are included in the verified
  Stage 9 comparative-error backup archive.

### Stage 11. Statistical comparative analysis — COMPLETE

- The existing exploratory plan is
  [`docs/validation_statistical_analysis_plan.md`](./docs/validation_statistical_analysis_plan.md).
  It freezes six architecture comparisons (three pairs within each flip
  condition), paired DeLong and two-sided exact McNemar tests, separate
  six-comparison Bonferroni families, and 2,000 paired image-level bootstrap
  resamples with seed 42. The methodology details half-credit DeLong ties,
  normal approximation and degenerate statuses, exact McNemar, and linear
  percentile interpolation.
- Added
  [`validation_statistical_analysis.py`](./cloud/kaggle/validation_compatibility_staging/validation_statistical_analysis.py)
  as a standalone validation-only runner. It does not invoke the test-only
  statistics CLI and includes no test authorization or CAR/ROI analysis path.
  The staging README documents the inputs, methods, outputs, and future
  command.
- The runner implements 2,000 paired image-level bootstrap resamples with
  seed 42, standalone accuracy/F1/ROC-AUC/non-interpolated AP intervals, and
  paired AUC/accuracy difference intervals using shared sampled indices.
  Percentiles use linear interpolation; one-class draws are counted and
  excluded only from AUC/AP interval calculations. Both test families use
  Bonferroni alpha 0.05/6. Horizontal-flip/no-flip inferential tests and CAR
  remain excluded.
- The six paired DeLong and six exact McNemar comparisons, 2,000 paired
  image-level bootstrap resamples (seed 42), and Bonferroni correction
  (`0.008333...` per six-comparison family) were reviewed from Kaggle outputs.
  No architecture comparison passed the adjusted threshold, and all 12
  paired ROC-AUC and accuracy bootstrap difference intervals included zero.
  The results are exploratory because checkpoints were selected using
  validation ROC-AUC; patient overlap remains UNKNOWN.
- Individual p-values and interval endpoints were not supplied in the
  previously reviewed validation results and are not reconstructed or
  invented here. The report, metadata, tables, and plots are included in the
  verified Stage 9 statistical-analysis backup archive. The Stage 11 runner's
  static and synthetic tests are separate from the Kaggle analysis.

### Stage 12. Final model-selection decision — COMPLETE

- Added
  [`MODEL_SELECTION_DECISION.md`](./MODEL_SELECTION_DECISION.md) as a
  decision using the detailed validation metrics reviewed from Kaggle
  outputs. The user approved ResNet18 without flip as primary for
  discrimination and fixed-threshold classification and EfficientNet-B0
  without flip as secondary for calibration-focused research comparison.
  This is not a claim of statistically established superiority; no
  comparison passed adjusted alpha and all 12 paired bootstrap difference
  intervals included zero.
- The frozen independent-test protocol includes all six existing
  `best_overall.pth` checkpoints to preserve the original comparison,
  threshold 0.5, predeclared metrics/statistics, and no test-time tuning,
  retraining, recalibration, or selection. Provenance-recorded checkpoint
  SHA-256 values from the six local ZIP metadata files are listed in the
  decision document; all six were cross-checked against the successful
  Kaggle compatibility report and match. During Stage 13, each checkpoint
  was rehashed immediately before loading and checked against its frozen
  SHA-256.
  The user approved the primary and secondary designations and the six-model
  test protocol. Stage 12 is complete. No test data was accessed for this
  decision or documentation update.

### Stage 13. Independent test evaluation — COMPLETE

- All six approved checkpoints were evaluated on the 1,114 manifest-approved
  held-out test images at the frozen threshold of 0.5. Prediction outputs
  originated in the first authorized inference attempt. After post-inference
  validation found non-canonical filename-stem IDs, the image IDs were
  corrected offline using the approved manifest's `relative_path` to
  `image_id` mapping. No inference was rerun, and the failed first-attempt
  prediction exports, metadata sidecars, and completion markers were
  preserved unchanged. The corrected exports were checked for complete
  manifest coverage, unique canonical IDs, common order, and matching labels.
- The complete report is
  [`stage13_test_evaluation_report.md`](./results/stage13_independent_test_evaluation_analysis/reports/stage13_test_evaluation_report.md),
  SHA-256
  `8347ea6471895d01accdd5b03670f6b2feb28f864c15f60433cf67805ab9b0df`.
  The output inventory is
  [`output_inventory.json`](./results/stage13_independent_test_evaluation_analysis/output_inventory.json),
  SHA-256
  `ebfbd7f789705544417323e1276107b9e71d8cdd24d8a90cb7b01e301cf52b87`;
  all 21 inventoried outputs matched their recorded hashes.
- Discrimination: ResNet18 without flip had the highest ROC-AUC (0.8140)
  and Average Precision (0.8118); ResNet18 with flip had the highest
  accuracy (0.7397) and F1 (0.7487). Paired DeLong comparisons for ResNet18
  versus MobileNetV2 were significant after Bonferroni correction in both
  flip conditions (adjusted p=0.0409 without flip; 0.0016 with flip).
  Other DeLong comparisons were not significant after correction.
- Calibration differed across models: EfficientNet-B0 without flip had the
  lowest ECE (0.0418), MCE (0.0969), Brier score (0.1893), and log loss
  (0.5598). ResNet18 without flip had ECE 0.1743, MCE 0.3089, Brier score
  0.2140, and log loss 0.7951. Calibration analysis used ten fixed-width
  bins; no recalibration was performed.
- The analysis included 2,000 paired image-level bootstrap resamples with
  seed 42, paired DeLong tests, exact McNemar tests, and Bonferroni
  correction at alpha 0.05/6. None of the six McNemar comparisons was
  significant after correction. Flip/no-flip effects remain descriptive.
  Patient-level independence remains **UNKNOWN**; these results do not
  establish patient-level independence or broader generalization. Test
  results did not change model selection or the frozen threshold.

### Stage 14. Research paper preparation — NOT STARTED

- No paper claims, final tables, or final performance conclusions are
  prepared by this log. Drafting must reflect the completed analyses and
  limitations without overstating independence, significance, or clinical
  applicability.

## Current-work restrictions and provenance

- Detailed Stages 7, 8, 10, and 11 results in this log were reviewed from
  Kaggle outputs as supplied by the user; their validation reports and
  outputs are now covered by the Stage 9 verified backup archives.
  Stage 13 outputs are separately preserved and their analysis-output
  inventory and consolidated-backup integrity were verified as recorded
  above.
- The Stage 10 error-analysis command and Stage 11 statistical-analysis
  command are documented in the staging README. Stage 11 reads only
  `/kaggle/working/validation_predictions/` and writes to the separate
  `/kaggle/working/validation_statistical_analysis/` directory.
- All validation-set analyses remain exploratory: validation ROC-AUC was
  used for checkpoint selection. No Stage 10 or Stage 11 output constitutes
  an independent final performance estimate.
