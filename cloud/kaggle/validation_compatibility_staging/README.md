# Validation checkpoint compatibility staging bundle

This bundle supports **load-only compatibility verification** of the six
existing `best_overall.pth` checkpoints in the recorded Kaggle environment. It
does not authorize validation inference. Do not train, run a forward pass, or
access the held-out test dataset.

## Files

- `_validation_common.py` — manifest, metadata, hash, and runtime checks.
- `validation_checkpoint_compatibility.py` — verifies the six checkpoint
  files, loads each with the original package's `CheckpointManager`, checks
  model architecture and one-logit classifier, and strictly loads each state
  dictionary. It does not perform a forward pass.
- `validation_inference.py` — included only for a later, separately
  authorized phase. **Do not run it during compatibility verification.**
- `validation_preflight.py` — metadata-only check of Kaggle mounts, runtime,
  manifests, experiment metadata, and the compatibility report. It neither
  loads checkpoints nor accesses image contents and does not authorize or run
  inference.
- `validation_metrics.py` — exploratory summaries from the six completed
  validation prediction CSVs; does not load models or access images.
- `validation_calibration.py` — exploratory calibration summaries and
  reliability diagrams from those prediction CSVs; does not load models or
  access images.
- `validation_error_analysis.py` — descriptive per-model, per-image,
  disagreement, overlap, confidence, and flip-condition analysis; does not
  load models or access images.
- `validation_statistical_analysis.py` — separate validation-only paired
  DeLong, exact McNemar, and paired bootstrap comparisons; does not load
  models, access images, or read test authorization.
- `SHA256SUMS.txt` — SHA-256 and byte size for the eight Python files.

Keep the staging bundle private. Do not modify the source package, experiment
files, checkpoints, or provenance JSON.

## Kaggle input paths

The existing verified source package is mounted at:

```text
/kaggle/input/datasets/rajnamdev19/cardiomegaly-research-source/source_package
```

The existing extracted experiment folders are mounted under:

```text
/kaggle/input/datasets/rajnamdev19/cardiomegaly-validation-checkpoints/experiment_exports
```

That directory must contain these exact subdirectories:

```text
resnet18_no_flip_84379f5ec71e
resnet18_horizontal_flip_06a436565256
efficientnet_b0_no_flip_172a343a928e
efficientnet_b0_horizontal_flip_6a975bd7d674
mobilenet_v2_no_flip_42c7dd238088
mobilenet_v2_horizontal_flip_98e1f9823674
```

Each folder must contain `best_overall.pth`, `artifact_provenance.json`,
`experiment_summary.json`, `effective_config.json`, and `environment.json`.
The verifier reads those four JSON files, computes the checkpoint hash from
`best_overall.pth`, and loads only that checkpoint. It does not open
`best_phase1.pth`, `best_phase2.pth`, or `latest_checkpoint.pth`.

The verifier requires no development image or manifest input. Leave the
development dataset detached for this stage. Do not attach, upload, enumerate,
or access the held-out test dataset or pretrained-weight dataset.

### ZIP fallback

Archive-based verification remains supported. If using the original ZIP
layout instead, `--archives-dir` must point to a directory containing the six
ZIP files directly. The extracted-folder workflow below uses
`--experiments-dir`; do not provide both options.

## Kaggle setup and exact command

1. Use a private Kaggle Notebook with GPU enabled. Confirm the runtime is
   Python `3.13.16`, PyTorch `2.11.0+cu130`, Torchvision `0.26.0+cu130`,
   CUDA `13.0`, and Tesla T4. Do not install or upgrade packages.
2. Attach the private source-package dataset, the existing
   `cardiomegaly-validation-checkpoints` dataset, and a private Kaggle Dataset
   containing this staging bundle. Do not attach the development dataset,
   held-out test dataset, or pretrained-weight dataset for this compatibility
   run.
3. Keep `_validation_common.py` in the same directory as both Python scripts.
   Do not copy any staging files into `source_package`.
4. In a notebook cell, set the paths and assert the inputs exist. If Kaggle
   assigned a different staging-dataset slug, update `STAGING_DIR`:

   ```python
   from pathlib import Path

   STAGING_DIR = Path(
       "/kaggle/input/datasets/rajnamdev19/"
       "cardiomegaly-validation-compatibility-staging"
   )
   SOURCE_PACKAGE = Path(
       "/kaggle/input/datasets/rajnamdev19/"
       "cardiomegaly-research-source/source_package"
   )
   EXPERIMENTS_DIR = Path(
       "/kaggle/input/datasets/rajnamdev19/"
       "cardiomegaly-validation-checkpoints/experiment_exports"
   )
   REPORT = Path("/kaggle/working/validation_checkpoint_compatibility.json")

   for name in (
       "_validation_common.py",
       "validation_checkpoint_compatibility.py",
       "validation_inference.py",
       "validation_preflight.py",
       "SHA256SUMS.txt",
   ):
       assert (STAGING_DIR / name).is_file(), f"Missing staged file: {name}"
   assert (SOURCE_PACKAGE / "source_manifest.json").is_file()
   for experiment_id in (
       "resnet18_no_flip_84379f5ec71e",
       "resnet18_horizontal_flip_06a436565256",
       "efficientnet_b0_no_flip_172a343a928e",
       "efficientnet_b0_horizontal_flip_6a975bd7d674",
       "mobilenet_v2_no_flip_42c7dd238088",
       "mobilenet_v2_horizontal_flip_98e1f9823674",
   ):
       assert (EXPERIMENTS_DIR / experiment_id).is_dir(), experiment_id
   ```

5. Verify the staged Python files against `SHA256SUMS.txt` before
   execution. Use Python's standard library:

   ```python
   import hashlib

   for line in (STAGING_DIR / "SHA256SUMS.txt").read_text(
       encoding="utf-8"
   ).splitlines():
       expected, size_text, name = line.split("  ", 2)
       path = STAGING_DIR / name
       actual = hashlib.sha256(path.read_bytes()).hexdigest()
       assert path.stat().st_size == int(size_text), f"Size mismatch: {name}"
       assert actual == expected, f"SHA-256 mismatch: {name}"
   ```

6. Execute **only** the compatibility verifier with the actual extracted
   experiment root:

   ```python
   import subprocess
   import sys

   result = subprocess.run(
       [
           sys.executable,
           str(STAGING_DIR / "validation_checkpoint_compatibility.py"),
           "--source-package",
           str(SOURCE_PACKAGE),
           "--experiments-dir",
           str(EXPERIMENTS_DIR),
           "--report",
           str(REPORT),
       ],
       check=False,
       text=True,
       capture_output=True,
   )
   print(result.stdout)
   if result.stderr:
       print(result.stderr)
   print("exit code:", result.returncode)
   ```

   The actual CLI arguments are `--source-package`, exactly one of
   `--experiments-dir` or `--archives-dir`, and `--report`.
   `--source-package` points to the directory containing `source_manifest.json`
   and `src/`. `--experiments-dir` points to the parent of the six experiment
   directories, as shown above. The report path must be new and writable; the
   verifier will not overwrite an existing report.

7. Review the complete report. A `PASS` requires exact source integrity,
   matching current and recorded Kaggle environment, matching experiment IDs,
   architecture and flip-condition fields across provenance/summary/effective
   configuration, checkpoint hash and size matching provenance, successful
   `CheckpointManager` load, correct classifier head, and strict
   state-dictionary loading for all six runs. Check that the report states
   `"inference_performed": false`, `"training_performed": false`, and that
   every run has
   `"forward_pass": {"status": "PROHIBITED_NOT_RUN"}`. The report retains the
   `archive_provenance_and_checkpoint_sha256` check key and is compatible with
   the separately gated inference runner when it is later explicitly
   authorized.
8. Save the JSON report as a Kaggle output and stop. **Do not execute
   `validation_inference.py`.**

## Separately gated validation inference

This is a later step, not part of checkpoint compatibility verification. Run it
only after every remaining Phase A requirement is cleared and validation-only
inference is explicitly authorized. Keep the notebook private and attach these
private Kaggle datasets:

- `cardiomegaly-research-source`
- `cardiomegaly-validation-checkpoints`
- `cardiomegaly-development-data`
- `cardiomegaly-validation-compatibility-staging`

Do **not** attach or mount the held-out test dataset or pretrained-weight
dataset. The runner does not accept a dataset-root, split-manifest, config, or
partition CLI argument. It pins the development package to
`/kaggle/input/datasets/rajnamdev19/cardiomegaly-development-data/development_dataset`,
uses `metadata/split_manifest.csv` and
`metadata/image_integrity_manifest.csv`, and requires their approved SHA-256
values. It verifies the package role, the exact development 3,994/444
training/validation counts, 222 validation labels per class, canonical ID
uniqueness, containment of each validation path within the approved
development root, and the image hash/size for each of the 444 validation
records before the image loader runs. Only those 444 manifest-selected
validation images are hashed and loaded.

The script consumes the six extracted folders directly through
`--experiments-dir`; it does not need the original ZIP archives. It hashes
`best_overall.pth` against its `artifact_provenance.json` entry and the
successful compatibility report before loading. Do not edit that report.
The source-package TOML and every archived effective configuration must agree
after only the three known data-path substitutions (dataset root, split
manifest, and image manifest) are normalized. Input size, ImageNet
normalization, model inventory, label mapping, and preprocessing settings are
checked explicitly. The inference pipeline calls the original dataset loader
for `partition="validation"` with training augmentation disabled, uses
sequential sampling, `model.eval()`, and `torch.inference_mode()`.

The final command below is provided for a future, separately authorized run;
**do not execute it until the gates above are cleared**. It assumes the
successful compatibility report was saved at the shown working path:

```bash
python /kaggle/input/datasets/rajnamdev19/cardiomegaly-validation-compatibility-staging/validation_inference.py \
  --source-package /kaggle/input/datasets/rajnamdev19/cardiomegaly-research-source/source_package \
  --experiments-dir /kaggle/input/datasets/rajnamdev19/cardiomegaly-validation-checkpoints/experiment_exports \
  --compatibility-report /kaggle/working/validation_checkpoint_compatibility.json \
  --output-dir /kaggle/working/validation_predictions \
  --confirm-phase-a-pass \
  --authorize-validation-inference
```

The output directory receives six non-overwriting CSVs and
`validation_inference_metadata.json`. The metadata records the source,
split-manifest, image-integrity-manifest, and checkpoint hashes; shared and
per-experiment configuration fingerprints; environment details; sample
counts; and the ordered validation-sample fingerprint. Each CSV exports
canonical relative-path IDs without extensions, raw logits, unrounded
positive-class probabilities, labels, and threshold-0.5 predictions.

### Metadata-only readiness preflight

Before any separately authorized inference, the new preflight may be run to
check readiness. Attach exactly the four datasets listed in the inference
section above. It checks Kaggle dataset mount names and paths, but reads no
image contents and does not open or hash checkpoints. Its split-manifest reader
uses only partition and label columns and skips test rows before inspecting
labels; it never resolves or opens any image path. Any extra attached dataset
mount blocks the check. It requires `validation_inference.py` directly at the
staging dataset root. It checks for each `best_overall.pth` by existence only
and does not read checkpoint bytes.

Run this command only to perform the metadata-only preflight; it does not
authorize or trigger inference:

```bash
python /kaggle/input/datasets/rajnamdev19/cardiomegaly-validation-compatibility-staging/validation_preflight.py
```

`PASS` means only that the checked runtime and metadata inputs meet the
preflight requirements. It is not Phase A approval or permission to run
`validation_inference.py`.

### Exploratory validation metrics

After authorized validation inference has produced its six CSV files and
`validation_inference_metadata.json`, run the metrics script separately. This
script verifies the shared ordered 444 IDs and labels, class counts,
probability/logit consistency, and fixed threshold predictions before
calculating metrics. It performs no threshold selection, formal tests, or
significance claims. Checkpoints were selected using validation ROC-AUC, so
the resulting metrics are exploratory and are not an independent final
performance estimate. It does not read images, checkpoints, or test data and
refuses to overwrite any existing metrics output.

```bash
python /kaggle/input/datasets/rajnamdev19/cardiomegaly-validation-compatibility-staging/validation_metrics.py \
  --input-dir /kaggle/working/validation_predictions \
  --output-dir /kaggle/working/validation_predictions
```

Outputs include model metrics, descriptive horizontal-flip differences,
confusion counts, a Markdown report, ROC and precision-recall plots, and
`validation_metrics_metadata.json` with input file hashes and inference
metadata.

### Exploratory validation calibration

After authorized validation inference has produced its six prediction CSVs and
`validation_inference_metadata.json`, run the calibration script separately.
It validates the shared canonical ID order, balanced labels, probabilities,
logits, and fixed-threshold predictions. It reports ECE/MCE using ten
predefined equal-width bins and documents its calibration-intercept and
calibration-slope fits. Empty bins remain in the bins CSV; fitting failures
are reported explicitly rather than replaced with fallback estimates.
Checkpoints were selected using validation ROC-AUC, so these results are
exploratory and are not an independent final performance estimate. No
significance tests are performed, and existing outputs are never overwritten.

```bash
python /kaggle/input/datasets/rajnamdev19/cardiomegaly-validation-compatibility-staging/validation_calibration.py \
  --input-dir /kaggle/working/validation_predictions \
  --output-dir /kaggle/working/validation_predictions
```

Outputs are `validation_calibration_metrics.csv`,
`validation_calibration_bins.csv`, `validation_calibration_report.md`,
`validation_calibration_reliability.png`, and
`validation_calibration_metadata.json`. The metadata records input SHA-256
hashes and the complete inference metadata.

### Exploratory validation error analysis

After authorized validation inference has produced the six prediction CSVs
and `validation_inference_metadata.json`, run this standalone descriptive
analysis. It verifies all six ordered canonical IDs and labels, the balanced
class counts, finite logits/probabilities, sigmoid consistency, and the fixed
0.5 predictions. It does not access images, checkpoints, or the held-out test
dataset; it performs no inference, retraining, threshold optimization, or
hypothesis testing. Checkpoints were selected using validation ROC-AUC, so
results are exploratory rather than an independent final performance
estimate. High-confidence error means confidence in the incorrect predicted
class is at least 0.90 (false-negative probability <= 0.10; false-positive
probability >= 0.90). The output directory is separate from the prediction
input directory and existing named outputs are never overwritten.

```bash
python /kaggle/input/datasets/rajnamdev19/cardiomegaly-validation-compatibility-staging/validation_error_analysis.py \
  --input-dir /kaggle/working/validation_predictions \
  --output-dir /kaggle/working/validation_error_analysis
```

Outputs include per-model and per-image error tables, common-error and
false-positive/false-negative overlap tables, prediction disagreement and
high-confidence-error tables, descriptive flip/no-flip comparisons, a
Markdown report, four PNG visualizations, and
`validation_error_analysis_metadata.json` with input SHA-256 hashes and
inference metadata.

### Exploratory validation statistical comparisons

The statistical runner is separate from the test-only statistical CLI. It
requires the six existing validation prediction CSVs and inference metadata
under `/kaggle/working/validation_predictions`; it does not read images,
checkpoints, test data, or test authorization artifacts. It verifies all
444 canonical IDs in manifest order, the shared labels and 222/222 class
counts, finite logits/probabilities, sigmoid consistency, and the declared
threshold-0.50 predictions before computing any statistic.

The runner implements the frozen validation plan: three architecture pairs
within each of the two flip conditions; paired DeLong ROC-AUC tests with
half-credit ties and two-sided normal approximation; two-sided exact
McNemar tests on paired correctness; and 2,000 paired image-level bootstrap
resamples with seed 42. Each DeLong and McNemar family is Bonferroni-adjusted
over six comparisons (`0.05/6`). Bootstrap intervals are 95% percentile
intervals with linear interpolation and are not multiplicity-adjusted.
Standalone accuracy, F1, ROC-AUC, and non-interpolated Average Precision
intervals are also included; one-class draws are counted and excluded only
for ROC-AUC and Average Precision. DeLong degenerate variance states are
preserved explicitly.

Flip-versus-no-flip comparisons remain descriptive only. No CAR/ROI analysis,
threshold selection, training, inference, or significance claim is part of
this exploratory validation analysis. Checkpoints were selected using
validation ROC-AUC, so these results are selection-affected, not confirmatory,
and not an independent performance estimate. Outputs are written to a
separate directory, and any pre-existing named output blocks the run.

```bash
python /kaggle/input/datasets/rajnamdev19/cardiomegaly-validation-compatibility-staging/validation_statistical_analysis.py \
  --input-dir /kaggle/working/validation_predictions \
  --output-dir /kaggle/working/validation_statistical_analysis
```

Outputs are `validation_statistical_comparisons.csv`,
`validation_bootstrap_results.csv`, `validation_statistical_report.md`,
`validation_statistical_metadata.json`,
`validation_paired_auc_differences.png`, and
`validation_paired_accuracy_differences.png`.

## Safety and scope

The compatibility verifier reads the verified source package, the six
experiment metadata JSON files, and only each folder's `best_overall.pth`.
It does not read images, training checkpoints, or the held-out test dataset.
It performs no forward pass, inference, evaluation, or training. Do not use
Git to stage, commit, or push this bundle.
