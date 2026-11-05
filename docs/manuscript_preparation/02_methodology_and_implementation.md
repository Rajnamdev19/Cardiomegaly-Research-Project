# Methodology and Implementation Trace

This describes both the frozen protocol and the observed execution. Protocol
settings are not assumed to be executed unless supported by experiment
artifacts. Primary source: [`../../configs/experiment.toml`](../../configs/experiment.toml),
[`../../docs/methodology.md`](../methodology.md), and the code locations below.

## Data pipeline

1. `scripts/audit_dataset.py` invokes the PNG integrity audit. The data module
   records file SHA-256, decoded-pixel SHA-256, dimensions and intensity
   summaries; duplicate groups are checked. See
   [`audit.py`](../../src/cardiomegaly/data/audit.py#L147-L180) and
   [`audit_dataset.py`](../../scripts/audit_dataset.py#L60-L103).
2. `scripts/verify_splits.py` investigates metadata and emits mapping/split
   reports. The recorded result is zero NIH filename matches and unknown
   patient overlap. See
   [`patient_mapping.py`](../../src/cardiomegaly/data/patient_mapping.py)
   and [`splitting.py`](../../src/cardiomegaly/data/splitting.py#L61-L110).
3. `ManifestImageDataset` filters by `final_partition`, validates relative
   paths remain within the dataset root, maps directory labels, and loads
   images on item access. See
   [`dataset.py`](../../src/cardiomegaly/data/dataset.py#L25-L101).
4. `load_grayscale_rgb` validates native dimensions and creates three
   identical RGB channels; `build_image_transform` applies stochastic
   augmentation only in training, then tensor conversion and normalization.
   See [`preprocessing.py`](../../src/cardiomegaly/data/preprocessing.py#L49-L110).
5. Configuration values: 128x128, three input channels, ImageNet mean
   `[0.485,0.456,0.406]` and std `[0.229,0.224,0.225]`; random rotation
   ±10°, brightness/contrast delta 0.1, flip p=0.5 when enabled, no vertical
   flip or hue. Native images are not resized.

## Model initialization and two-phase training

- `create_model` selects one of three supported Torchvision architectures;
  configured research uses the `*_Weights.DEFAULT` ImageNet initialization.
  Each classifier is replaced with one logit. See
  [`factory.py`](../../src/cardiomegaly/models/factory.py#L22-L58),
  [`resnet18.py`](../../src/cardiomegaly/models/resnet18.py#L10-L24),
  [`efficientnet.py`](../../src/cardiomegaly/models/efficientnet.py#L13-L30),
  [`mobilenet.py`](../../src/cardiomegaly/models/mobilenet.py#L13-L30).
- Phase 1 freezes the backbone and trains the head for three epochs. Phase 2
  unfreezes the final architecture-specific feature block/projection and
  head for 12 additional epochs. See
  [`trainability.py`](../../src/cardiomegaly/models/trainability.py#L10-L24)
  and [`trainer.py`](../../src/cardiomegaly/training/trainer.py#L188-L256).
- Both phases use Adam, with a fresh optimizer for Phase 2 (LR 0.001 then
  0.0001); unweighted `BCEWithLogitsLoss` is used. Phase 2 scheduler is
  `ReduceLROnPlateau` monitoring validation loss, using the explicitly
  approved settings in `configs/experiment.toml`.
- Batch size 32, seed 42, six architecture/flip conditions. One seed only.
  The Kaggle notebook runs one chosen condition per execution; experiment
  archives document all six were executed. Notebook cells mount and verify
  source/data/weights, insert the package `src` into `sys.path`, then import
  `Trainer`; see notebook cells 1, 6, 8, 10, 12 and 14.
- Checkpoint selection uses validation ROC-AUC; lower validation loss breaks
  exact ties. `best_phase1`, `best_phase2`, `best_overall`, and atomic latest
  recovery checkpoints are retained. The test partition is excluded from
  training and selection. See `trainer.py` and
  [`checkpoint.py`](../../src/cardiomegaly/training/checkpoint.py).

## Validation and prediction generation

`evaluation.metrics` validates binary labels and probabilities, calculates
threshold metrics, ROC-AUC and stepwise/non-interpolated Average Precision.
The positive class is 1 and thresholding is `p >= threshold`. Threshold is
0.5. The archived validation predictions and reports are in the five verified
validation backup archives. Validation results are selection-affected
because the same validation split selected checkpoints.

`evaluation.predictions` requires a sequential, non-dropping loader and
explicit partition metadata. It exports labels, logits/probabilities,
predicted class, threshold and prediction group. Its current ID assignment
uses `path.stem`; this is not canonical where filenames repeat across
folders, and caused the first Stage 13 post-inference validation failure.
Do not claim the initial test IDs were valid. See
[`predictions.py`](../../src/cardiomegaly/evaluation/predictions.py#L57-L95)
and [#L158-L211](../../src/cardiomegaly/evaluation/predictions.py#L158-L211).

## Test dataset, authorization and inference

`create_verified_test_dataset` binds the audit report, image manifest and
split manifest; verifies test rows/count and selected image file hashes, then
returns a gated dataset. `create_experiment_lock.py` binds the six experiment
identities/configuration/checkpoint/training records. `authorize_final_test.py`
creates a separate local approval bound to the lock and split hashes.

`TestEvaluator` verifies lock, authorization, test dataset and checkpoint
hash before loading; strictly loads state dictionaries; sets inference mode;
generates predictions and metadata; and creates completion markers. See
[`provenance.py`](../../src/cardiomegaly/evaluation/provenance.py#L92-L150)
and [`authorization.py`](../../src/cardiomegaly/evaluation/authorization.py#L49-L190).
The standalone approved runner is
[`run_authorized_stage13_evaluation.py`](../../scripts/run_authorized_stage13_evaluation.py#L248-L430).

The first attempt wrote all six CSVs and sidecars and completion markers,
then failed post-inference validation because `image_id` values came from
stems rather than canonical manifest IDs. The evaluator's verification checks
row count, uniqueness, order and labels after exporting; metrics/reporting
was gated behind that check. The original files were preserved.

## Metrics, calibration and statistical analysis

- Classification: accuracy, precision, sensitivity/recall, specificity,
  F1, confusion counts, FPR/FNR, ROC-AUC and Average Precision.
- Calibration: fixed ten equal-width bins; ECE/MCE, calibration intercept
  and slope for validation, Brier and binary log loss. Test analysis used the
  frozen ten-bin ECE/MCE, Brier and log loss; no recalibration.
- Statistical comparisons: 2,000 case/image-level paired bootstrap
  resamples, seed 42, percentile 95% intervals with linear interpolation;
  paired DeLong with half-tie handling and two-sided normal approximation;
  exact two-sided McNemar; Bonferroni across six architecture-pair-by-flip
  comparisons per test family (alpha 0.05/6). Flip/no-flip is descriptive.
  No CAR comparison was done.

Implementations: [`metrics.py`](../../src/cardiomegaly/evaluation/metrics.py),
[`analysis.py`](../../src/cardiomegaly/statistics/analysis.py#L199-L390),
[`analyze_statistics.py`](../../scripts/analyze_statistics.py), and the
validation-only runner
[`validation_statistical_analysis.py`](../../cloud/kaggle/validation_compatibility_staging/validation_statistical_analysis.py).
Stage 13 offline analysis uses
[`analyze_stage13_corrected_predictions.py`](../../scripts/analyze_stage13_corrected_predictions.py#L244-L547)
and its calculation/output section at
[#L547-L955](../../scripts/analyze_stage13_corrected_predictions.py#L547-L955).

## Explainability and efficiency (not Stage 13 outcomes)

The source implements Grad-CAM and provisional ellipse-based Cardiac
Attention Ratio. ROI status is provisional; a separate human review/freeze
is required and test images are prohibited from ROI selection. No test CAR
results are part of Stage 13. Efficiency profiling is a separate workflow
and is not evidence of diagnostic performance.

## Research execution caveats

The private Kaggle notebook source snapshot was manifest-verified and imported
by inserting `SOURCE_PACKAGE_ROOT/src` into `sys.path`. Training environment
metadata records Python 3.13.16, Torch 2.11.0+cu130, Torchvision 0.26.0+cu130,
CUDA 13.0 and Tesla T4. It records Git commit unavailable in the Kaggle
worktree, while recording the source package's commit field and manifest
hash. The source package manifest's Git commit is base-revision metadata,
not proof that all packaged files equal that commit.
