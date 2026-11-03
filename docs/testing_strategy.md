# Testing strategy

## Tools and execution

Use pytest and pytest-cov for tests and coverage, Ruff for linting/formatting,
mypy for static type checking, and pre-commit for the configured Ruff hooks.
For the pinned Windows CPU environment, install
`requirements-cpu-py313.txt`, then run `python -m pip install -e .`. Run:

```powershell
ruff check .
ruff format --check .
mypy
pytest --cov=cardiomegaly --cov-branch --cov-report=term-missing:skip-covered
pre-commit run --all-files
```

CI is CPU-only and must not require the private/local dataset or pretrained
weights. The GitHub Actions workflow uses Ubuntu and CPython 3.13, explicitly
installs NumPy 2.3.1, Pillow 13.0.0, and the PyTorch 2.6.0 /
Torchvision 0.21.0 CPU wheel pair, then installs the project development
extra. It runs lint, formatting, mypy, and the full test suite with coverage.
It does not run pre-commit; pre-commit is a local check. The workflow is
configured but was not executed as a GitHub Actions run during the Milestone
12 review. Expensive and GPU-dependent tests use the configured `slow` and
`gpu` markers.

## Test layers

- `tests/unit/`: isolated logic and protocol/configuration invariants.
- `tests/integration/`: module-to-module flows using small synthetic fixtures.
- There is no separate `tests/e2e/` directory; CPU smoke workflows are
  included in the integration suite.
- Synthetic data and temporary files are created by test helpers; raw dataset
  images are not committed as test fixtures.

Add these suites alongside the components they exercise. Coverage reports are
collected in CI; the protocol's initial 85% target applies to implemented,
testable core business logic, not to an empty scaffold.

The dataset-audit unit tests use tiny generated PNGs and cover file discovery,
CRC/decompression checks, PNG row filters, dimensions, and duplicate pixels.
They never read the local research dataset.

Patient mapping and split tests use temporary CSV metadata and synthetic image
records. The integration tests cover metadata-to-overlap analysis and
mapping-to-split-manifest validation; they do not depend on NIH metadata or the
full local dataset.

Preprocessing tests generate small grayscale PNGs and synthetic manifests.
They cover native-dimension rejection, RGB channel replication, ImageNet
normalization, augmentation configuration, deterministic evaluation
transforms, manifest partition/label behavior, DataLoader shuffling, and
effective configuration snapshots. Visualization smoke checks may read one
local training image but must never modify source images or split manifests.

Model tests instantiate ResNet18, EfficientNet-B0, and MobileNetV2 with
`weights=None`; they check CPU output shapes for batch sizes 1 and 4, one-logit
raw outputs, dynamic parameter counts, classifier replacement, and exact
phase-specific trainability. A mocked constructor verifies each pretrained
weight enum without downloading weights. Synthetic optimization tests exercise
BCEWithLogitsLoss, classifier updates, frozen-parameter invariance, BatchNorm
running-stat stability, and Phase 2 gradients/updates in each selected final
module. All model tests use 128 × 128 RGB tensors and do not load the research
dataset.

Training-engine tests use synthetic tensors or generated image transforms.
They cover unweighted BCEWithLogitsLoss, phase-specific Adam parameter sets,
scheduler configuration, missing-field rejection, and parameter-range
validation, validation loss and ROC-AUC (including undefined single-class
cases), explicit train/validation partition enforcement, finite-output checks,
learning-rate changes after the configured patience, atomic checkpoint round
trips, seed-repeatable model initialization and augmented outputs, restoration
of the best Phase 1 weights, fresh optimizer state at the phase transition,
best-overall selection, frozen BatchNorm, failed-epoch logging, resumption,
and a CPU ResNet18 two-phase smoke run. Synthetic trainer fixtures identify
their partitions explicitly; missing, test, and unknown partition labels are
rejected at trainer and validation boundaries. No test uses the local research
data or requests pretrained weights.

Evaluation tests use synthetic labels, probabilities, images, and model
checkpoints only. Unit coverage includes every threshold metric, positive-label
and confusion-matrix ordering, ROC coordinates, non-interpolated Average
Precision, invalid/empty/non-finite input, one-class AUC behavior, explicit
undefined values, validation-only threshold selection, TP/TN/FP/FN assignment,
per-image CSV fields, all-six-condition comparison exports, and SVG generation.
Integration coverage follows validation model -> partition-checked loader ->
predictions -> metrics/curves/confusion matrix, then checks the locked test
path against temporary manifests, generated images, and synthetic experiment
artifacts. Metric edge cases include tied scores, balanced and imbalanced
classes, both single-class label cases, threshold equality at 0 and 1, NaN,
positive/negative infinity, empty inputs, and out-of-range probabilities.
Provenance tests reject non-test inputs, stale/modified manifests and images,
altered test IDs/paths/counts, missing or additional records, overlapping
partitions, missing/incomplete six-condition runs or checkpoints, modified
locks/checkpoints, absent or mismatched approval, and unfrozen models. A
successful authorized synthetic run verifies inference mode, frozen
parameters, selected-checkpoint metadata, output artifacts, and the
one-evaluation completion lock. No test evaluates the real held-out partition.

The evaluation implementation uses PyTorch and the standard library, including
SVG output, and does not import scikit-learn or matplotlib. Scikit-learn was
initially declared in the optional `research` extra, but the Milestone 12
dependency audit removed it because no current code path requires it. No
research dependency is needed for the synthetic evaluation tests.

Efficiency tests use small randomly initialized synthetic models and temporary
files only. They cover exact Linear/Conv2d MAC arithmetic, including grouped
and depthwise convolutions, non-unit stride, dilation, and batched Linear
inputs; the explicit 2-FLOPs-per-MAC convention; unsupported-op invalidation;
incomplete-count Markdown reporting; and parameter invariants and phase
counts. CPU smoke tests construct ResNet18, EfficientNet-B0, and MobileNetV2
with `weights=None` and verify complete tracing within the Conv2d + Linear
scope. Tests also cover unique raw storage versus serialized state-dict and
full checkpoint sizes, exact latency warm-up/repetition counts and summary
statistics, CUDA synchronization via mocks, CPU/GPU metadata and missing
hardware facts, phase duration aggregation, incomplete records, and
hardware/software mismatches. Integration coverage runs model -> complexity
and size -> latency -> log aggregation -> CSV/JSON/Markdown/PNG artifacts.
The tests do not load trained research checkpoints, run six-model research
benchmarks, or use dataset images. CUDA is not claimed or required.

Explainability unit tests use small synthetic models and generated images.
They verify binary-class Grad-CAM scores, target adapters and spatial outputs,
gradient extraction without parameter-gradient accumulation, hook cleanup,
upsampling, normalization and non-finite handling; ellipse geometry,
configuration hashing and explicit freeze; CAR edge cases; deterministic
TP/TN/FP/FN summaries; and report artifact fields. ROI-review tests include
test-partition manifest rows whose test image files do not exist, proving only
development image paths are opened. CPU production-adapter tests instantiate
ResNet18, EfficientNet-B0, and MobileNetV2 using `weights=None`. Integration
tests cover validation predictions -> Grad-CAM -> normalized map -> frozen ROI
mask -> CAR CSV/report and reject test partition or provisional ROI input.
No pretrained weights, research checkpoint, training run, or test data is
required.

Second-review tests use synthetic 40-record development manifests plus a
nonexistent test-image row in the surrounding split fixture. They verify the
comparison consumes and preserves only the existing manifest, emits three
provisional configurations and per-image/contact-sheet artifacts, and
declares that test records were not opened. No image content or model output is
used to select an ROI.

Statistical framework tests use only synthetic predictions and CAR rows.
They cover fixed-seed case bootstrap intervals and explicit one-class draw
counts; paired DeLong rankings/ties and class validation; exact McNemar
discordances including zero and 4-to-0 cases; shared-index paired AUC and
accuracy bootstrap intervals; CAR medians, linearly interpolated IQRs,
tie-corrected Mann–Whitney results, missing groups, hash/status guards, and
CSV ingestion. Integration tests exercise authorized prediction CSV/metadata
loading, six-condition paired comparisons, bootstrap outputs, consolidated
JSON/CSV/Markdown generation, CAR CSV comparisons, and NOT_RUN templates.
Synthetic output is isolated in temporary directories. No real test
predictions or CAR values are read or generated by these tests.

## Required coverage as components are added

Test dataset discovery, labels, corruption, duplicates, dimensions, and
grayscale conversion; preprocessing and deterministic transforms; patient
disjointness and reproducible splits; model outputs and freeze/unfreeze
behavior; loss, optimizer, scheduling and checkpointing; metrics and edge
cases; Grad-CAM and CAR numerical behavior; and statistical validation and
correction.

Integration coverage must exercise the data-to-model, training/checkpoint,
evaluation, Grad-CAM/CAR, statistical, and visualization flows described in
the research requirements. Keep ordinary CI independent of the complete
dataset.
