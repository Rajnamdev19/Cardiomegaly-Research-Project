# Reproducibility

## Current environment snapshot

The project environment is Windows 11 x64 with CPython 3.13.14 and pip 26.1.2,
on AMD Ryzen 5 5625U (6 cores / 12 logical processors), 7.34 GiB reported
physical memory, and integrated AMD Radeon graphics (512 MiB reported by the
driver). `nvidia-smi` is unavailable. The installed framework is CPU-only:
torch 2.6.0+cpu and torchvision 0.21.0+cpu; `torch.cuda.is_available()` is
false.

Installed image/numerical packages:

| Package | Version |
|---|---:|
| Python | 3.13.14 |
| PyTorch | 2.6.0+cpu |
| Torchvision | 0.21.0+cpu |
| Pillow | 13.0.0 |
| NumPy | 2.3.1 |

Installed development tools:

| Package | Version |
|---|---:|
| pytest | 9.2.0 |
| pytest-cov | 7.1.0 |
| Ruff | 0.17.3 |
| mypy | 2.4.1 |
| pre-commit | 4.7.0 |

The complete pinned environment (including resolved transitive dependencies)
is recorded in [`../requirements-cpu-py313.txt`](../requirements-cpu-py313.txt).
It captures the Windows x64 / CPython 3.13 CPU environment used for Milestone
4 and matches the versions verified for the Milestone 12 review; it is not a
cross-platform lockfile. The project does not declare scikit-learn because
the current metrics and evaluation paths do not import it.

## Recreating the CPU environment

Use CPython 3.13 x64 on Windows. The matched PyTorch CPU wheels come from the
official PyTorch CPU wheel index
`https://download.pytorch.org/whl/cpu`; do not install CUDA wheels on this
CPU-only setup. Create a fresh environment and install the pinned lock:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-cpu-py313.txt
python -m pip install -e .
python -m pip check
```

The lock pins the compatible pair `torch==2.6.0+cpu` and
`torchvision==0.21.0+cpu`, plus Pillow, NumPy, development tools, and their
resolved dependencies. In this environment the torch wheel is approximately
206 MB. The `--extra-index-url` directive in the lock uses PyPI as the normal
index and the official PyTorch CPU index for the `+cpu` wheels.

For manual installation outside the lock, install the matched framework pair
from the CPU index and then Pillow, without requesting CUDA:

```powershell
python -m pip install torch==2.6.0+cpu torchvision==0.21.0+cpu `
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install Pillow==13.0.0 numpy==2.3.1
python -m pip check
```

Do not install `.[research]` on top of this lock without deliberately
resolving and recording a new environment: that optional extra uses minimum
version ranges. No pretrained weights are part of the CPU environment
specification.

## Efficiency profiling

The fixed efficiency protocol is recorded in `[efficiency]` in
`configs/experiment.toml`: input `(1, 3, 128, 128)`, float32, 10 warm-ups,
100 repetitions, sample standard deviation, and linear P95 interpolation.
PyTorch FX is the profiling tool; it ships with the already-required PyTorch
and does not require installing a separate profiler. No dependencies were
added. The profiler counts Conv2d/Linear MACs and reports two FLOPs per MAC;
normalization, activation, pooling, residual addition, bias, and memory work
are excluded from the scoped FLOP value. Unknown operators are listed and
prevent totals from being marked complete.

Run after all six experiment directories exist and the execution environment
is frozen:

```powershell
python scripts\profile_efficiency.py `
  --experiment-dir results\RUN_RESNET18_NO_FLIP `
  --experiment-dir results\RUN_RESNET18_FLIP `
  --experiment-dir results\RUN_EFFICIENTNET_B0_NO_FLIP `
  --experiment-dir results\RUN_EFFICIENTNET_B0_FLIP `
  --experiment-dir results\RUN_MOBILENET_V2_NO_FLIP `
  --experiment-dir results\RUN_MOBILENET_V2_FLIP
```

Replace the example directory names with the six actual run directories.
The command loads selected checkpoints but does not train models, download
weights, load images, or evaluate the test partition. It creates architecture
complexity and parameter tables, checkpoint weight/full-file sizes, recorded
training-time summaries, JSON/Markdown reports, and 300-DPI PNG figures under
`results/`. Add `--run-latency` only when intentionally running the full
10/100 forward-only benchmark; CPU and CUDA results are separate, and CUDA is
skipped unless available. No timed benchmark is run by automated tests.

Training time comes only from `training_history.csv` and is checked against
the configured epoch counts. The reported sum is the trainer's recorded epoch
time (training, validation, scheduler), excluding checkpoint writes/setup.
Missing or failed epoch records are null. Cross-run time comparisons require
matching OS/CPU/RAM, thread settings, device, Python, PyTorch, Torchvision,
NumPy, CUDA, and GPU metadata; missing metadata or any mismatch is flagged.
Each per-experiment result carries the run identifier and selected checkpoint
hash. Architecture-level counts are recorded once for one representative
checkpoint per architecture rather than copied as six measurements.

## Explainability and ROI review

The configured ROI is a provisional ellipse, not an anatomically validated
region. Reproduce the fixed-seed development review set with:

```powershell
python scripts\prepare_roi_review.py
```

The command takes 40 images balanced by directory label from train/validation
records only and writes a CSV manifest, candidate configuration, and separate
label contact sheets below `results/car/roi_review/`. Only selected
development image paths are opened; test records are filtered out before
sampling. The source images are read without resizing or modification. Review
the contact sheets outside the automated workflow. Generating artifacts does
not approve or freeze the ROI. Freezing requires the separate
`scripts\freeze_roi.py` command, the matching review manifest, a review date,
and explicit `--approve`; do not run it before human review. The frozen
configuration hash identifies the reviewed geometry and review metadata.

For a second visual comparison on the same 40 reviewed development images,
run:

```powershell
python scripts\compare_roi_candidates.py `
  --review-manifest results\car\roi_review\candidate_8f542b6a550b\review_manifest.csv
```

The command verifies the manifest's provisional status and hash against the
configured existing ellipse, then creates the existing candidate
(`0.32 x 0.36` radii), a moderately narrower candidate (`0.28 x 0.32`), and a
narrower candidate (`0.24 x 0.28`), all at center `(0.50, 0.58)`. It writes
three still-provisional configuration JSON files, individual comparison
images, separate false/true label contact sheets, and JSON/Markdown geometry
reports beside the source review manifest in `second_review/`. All image
panels show the unmodified 128x128 source content enlarged with nearest
neighbor; ellipse outlines are only on derived copies. The geometry report
counts rasterized pixel centers and reports inclusive pixel bounding boxes.
Narrowing is only a geometric comparison: rotation, off-centering, and crop
variation can reduce overlap, and visual inspection is not anatomical
validation. No candidate is chosen using predictions or CAR, and this command
does not approve or freeze any ROI.

Grad-CAM/CAR generation is a separate validation-only process and requires a
frozen ROI plus validation predictions and matching experiment metadata. It
does not support test-partition explanations. No real test images, model
training, pretrained downloads, or timed benchmarks are required for ROI
review artifact generation.

## Experiment requirements

Before each run, record the complete configuration, unique run identifier,
Python and library versions, operating system, CPU/GPU/CUDA/RAM information,
dataset and split manifest hashes, and Git commit when available. The runtime
snapshot records Python, PyTorch, Torchvision, NumPy, Pillow, and project
versions. It records Git worktree cleanliness separately; if the worktree is
dirty, the commit alone does not identify all source changes. Missing Git
information is marked unavailable rather than assumed. Preserve configuration
snapshots, structured logs, validation metrics, selected checkpoints,
predictions, hardware details, and timing outputs without overwriting prior
runs.

Use `Trainer.from_experiment_config` for research runs. It reads seed 42 from
the central TOML, seeds Python, NumPy, PyTorch CPU and available CUDA RNGs
before constructing the model. The same centrally configured scheduler
parameters are used for each architecture and augmentation condition:
`ReduceLROnPlateau(mode="min", factor=0.5, patience=3, threshold=0.0001,
threshold_mode="rel", cooldown=0, min_lr=0.0000001, eps=0.00000001)`.
It monitors validation loss only and runs in Phase 2 only. The trainer seeds
again at run startup before the first DataLoader iteration.
Training loaders use a dedicated seeded generator for shuffle; workers seed
Python and NumPy from PyTorch's worker seed. With `num_workers=0`, stochastic
transforms use the seeded main-process PyTorch RNG. Validation loaders preserve
order. Checkpoints preserve Python, NumPy, PyTorch/CUDA, and training-loader
generator state for recovery.

The seed helper disables cuDNN benchmarking and requests deterministic cuDNN
behavior, but does not enable PyTorch's global
`use_deterministic_algorithms` mode. Some operators/backends may remain
nondeterministic. These controls support repeatability within a fixed
environment; they do not guarantee bitwise equality across hardware or
library versions.

Phase 1 uses Adam at 0.001 and Phase 2 uses a separate Adam at 0.0001, each
over only that phase's trainable parameters; optimizer state is reset at the
transition. Phase 2 begins from the best Phase 1 checkpoint by validation
ROC-AUC (validation loss breaks exact ties). Phase-best and overall-best
checkpoints are retained, and the test partition is never used for selection.

Each run writes a unique architecture/augmentation-specific directory,
effective config, environment metadata, append-only `training_history.csv`,
phase-best and overall-best checkpoints, and an atomic latest recovery
checkpoint. The configuration-based factory derives dataset and split
manifest hashes from the audited image manifest and configured split manifest.
Environment snapshots record Python/platform, CPU/GPU, CUDA, NumPy, PyTorch,
Torchvision, and project versions. They also record the Git commit when the
source checkout is available and whether its worktree was dirty at capture
time; otherwise those fields are explicitly unavailable.
The standalone `save_effective_configuration` helper remains available for
data-pipeline-only snapshots.

Final test evaluation is a separate, manually authorized workflow. First,
reconstruct the test dataset through `create_verified_test_dataset` from the
current audit/image and split manifests; this checks exact selected records,
test-image file hashes, expected count, factory output, and partition
disjointness. After all six runs are complete, `scripts/create_experiment_lock.py`
creates a non-overwriting lock of manifest hashes, all six conditions,
effective-configuration hashes, selected-checkpoint hashes and validation
selection metadata. Lock verification checks the referenced files again.
Only after reviewing the lock, run `scripts/authorize_final_test.py` and type
the exact phrase `AUTHORIZE FINAL TEST EVALUATION`. This creates a separate
authorization referencing the lock and split hashes; it does not run
evaluation. The artifact is unsigned local workflow evidence, not cryptographic
authentication. It must not be copied to another lock or split. Signing is a
possible future extension, not a current guarantee.

The evaluator loads the locked selected checkpoint, checks its phase, epoch,
and validation metrics, then freezes parameters and sets `eval()` before
inference. It records those selection details and checkpoint hash in metadata.
A locked checkpoint hash identifies bytes; it does not encode parameter
trainability or independently prove a complete training history. All six run
artifacts and training history are revalidated against the lock. Test outcomes
are not fed back into model or threshold selection.

Seeds do not guarantee bitwise determinism across hardware, software versions,
or all CUDA kernels. cuDNN benchmarking is disabled and deterministic cuDNN is
requested; some operations can remain nondeterministic on other backends.
Separate deterministic research runs from performance profiling runs where
determinism settings affect timing. Seed 42 is frozen as an implementation
choice; the supplied protocol does not specify a seed value. No research
experiment has run, and no claim of deterministic model results is made.

## Statistical analysis

The statistics implementation adds no dependency: it reuses the project
prediction CSV/metadata schema and metric helpers, and uses Python's standard
library for resampling, DeLong, exact McNemar, and the tie-corrected
Mann–Whitney approximation. The default is 2,000 case-level resamples with seed 42. All six
authorized test prediction CSVs and their matching metadata JSON files are
required for classification inference. Metadata must declare the test
partition, explicit test authorization, architecture, augmentation condition,
primary threshold 0.50, and threshold provenance. In addition, the workflow
requires the Milestone 7A experiment-lock and final-test-authorization files;
it calls their existing verifier, checks the authorization's lock hash, and
matches each prediction's experiment ID and checkpoint hash to the verified
lock. A metadata authorization boolean by itself is insufficient. Paired
inputs are aligned by image ID and checked for identical labels and threshold.

With no final predictions available, create schema-only output templates:

```powershell
python scripts\analyze_statistics.py
```

The command writes `results/statistics/bootstrap_intervals.csv`,
`delong_comparisons.csv`, `mcnemar_comparisons.csv`,
`paired_auc_differences.csv`, `car_group_comparisons.csv`, and
`statistical_summary.json`, plus `results/reports/statistical_analysis.md`.
All writers refuse to overwrite existing files. The template is marked
`NOT_RUN`; it contains no research estimates or p-values.

For a future authorized analysis, provide a matching `--prediction
ARCH:CONDITION=CSV` and `--metadata ARCH:CONDITION=JSON` for each of the six
architecture/condition combinations (conditions are `no_flip` and
`horizontal_flip`) and provide `--experiment-lock` and
`--final-test-authorization`. Override defaults only if an approved plan requires it:
`--seed` defaults to 42 and `--resamples` to 2,000. The analysis reports three
architecture pairs within each augmentation condition. The original plan's
three-pair family is conservatively extended to six tests (three pairs × two
augmentation conditions) for DeLong and McNemar, with Bonferroni alpha
0.05/6 = 0.008333; this is explicitly an extension rather than a silent change
to the original plan. Zero-variance DeLong results with equal AUC are labeled
`DEGENERATE_EQUAL_AUC` and p=1 (non-informative); a nonzero AUC difference with
zero estimated variance is reported as unavailable, with null inference
statistics. Augmentation contrasts remain descriptive; inferential
augmentation testing requires approval and a documented multiplicity plan.

CAR inference is separately guarded: `--car-csv ARCH=CSV` must be supplied for
all three architectures along with `--roi-config` pointing to an approved,
frozen ROI artifact. Every row must match that exact configuration hash and
FROZEN status, and CAR rows must exactly match their authorized no-flip
prediction records by image IDs, true and predicted labels, experiment IDs,
and checkpoint hashes. No-flip is the primary planned CAR comparison
condition. The six planned CAR contrasts use alpha 0.05/6. The current ROI
remains provisional, so do not provide CAR inputs or run CAR inference. No
real test prediction CSVs exist yet; this statistical workflow has not been
run on research values. Patient overlap remains unknown, and image-level
intervals/tests do not correct for patient clustering.

## Publication figures and automated research report

The report assembler consumes existing outputs; it does not train a model or
run model inference. With no analysis inputs it writes a report with
diagnostics/statistics marked `NOT_RUN`, explainability marked `NOT_RUN`, and
CAR marked `BLOCKED` while the configured ROI is provisional:

```powershell
python scripts\generate_research_report.py `
  --output-dir results\publication\milestone11
```

The output is organized under `figures\diagnostic`,
`figures\efficiency`, `figures\explainability`, `figures\statistical`,
`tables`, and `reports`. It includes source paths and SHA-256 digests in
`provenance.json` and the consolidated
`reports\final_research_report.md`. Files are created without overwriting;
use a new empty output directory for each report build.

Efficiency figures are copied from the supplied efficiency report's
established `results\figures\efficiency` sibling. Parameter counts are
structural model estimates; latency, serialized size, and training duration
are measured values only when present. The plots do not define a composite
efficiency score.

Cross-architecture Grad-CAM comparison figures use the existing metadata
artifacts and require all three architecture metadata sources. Each
architecture selects its own deterministic validation example for each
available TP/TN/FP/FN group; matching image IDs are shared where the group
matches across models, and missing architecture/group examples are labeled.
The figures preserve the original, heatmap, and overlay. No Grad-CAM or CAR
output establishes clinical validity.

For diagnostic and inferential figures, pass all six existing prediction
exports and matching metadata along with the completed experiment lock and
explicit final-test authorization. The reporting script invokes the existing
statistical analysis verifier and refuses incomplete or unauthorized input:

```powershell
python scripts\generate_research_report.py `
  --prediction resnet18:no_flip=PATH `
  --metadata resnet18:no_flip=PATH `
  --prediction resnet18:horizontal_flip=PATH `
  --metadata resnet18:horizontal_flip=PATH `
  --prediction efficientnet_b0:no_flip=PATH `
  --metadata efficientnet_b0:no_flip=PATH `
  --prediction efficientnet_b0:horizontal_flip=PATH `
  --metadata efficientnet_b0:horizontal_flip=PATH `
  --prediction mobilenet_v2:no_flip=PATH `
  --metadata mobilenet_v2:no_flip=PATH `
  --prediction mobilenet_v2:horizontal_flip=PATH `
  --metadata mobilenet_v2:horizontal_flip=PATH `
  --experiment-lock PATH `
  --final-test-authorization PATH `
  --efficiency-summary results\reports\efficiency_report.json `
  --output-dir results\publication\authorized-report
```

Do not run this prediction-input form until all six experiments are complete,
artifacts are locked, and final-test authorization has explicitly been granted.
For CAR, additionally provide one `--car-csv ARCH=PATH` per architecture and
`--roi-config PATH` for the persisted approved/frozen ROI. The report loader
verifies the ROI file hash and each CAR row's image IDs, labels, experiment,
checkpoint, and ROI hash against the authorized no-flip predictions.
Provisional ROI yields `BLOCKED`; missing authorized CAR values are `NOT_RUN`.
Neither state is silently converted into a plot of values.
