# Architecture

## Project structure

The project uses a `src/` layout and central TOML configuration under
`configs/`. Implemented components include:

- `data/`: dataset discovery and audit, patient mapping and split integrity,
  grayscale preprocessing, augmentation, and manifest-backed loading.
- `models/`: three Torchvision transfer-learning implementations, a centralized
  model factory, phase-specific trainability controls, and model metadata.
- `training/`: two-phase orchestration, loss/optimizer/scheduler helpers,
  gradient-free validation, atomic checkpoint/resume support, reproducibility,
  and append-only experiment logging.
- `evaluation/`: validated binary metrics, validation-only threshold selection,
  provenance-preserving prediction export, comparison tables, SVG figures, and
  authorization-gated final test evaluation.
- `explainability/`: architecture-specific Grad-CAM, provisional/frozen
  cardiac ROI, development-only ROI review artifacts, CAR, validation
  prediction error-group summaries, and validation-only publication figures.
- `efficiency/`: structural parameter/MAC profiling, measured benchmark
  summaries, and trade-off/Pareto figures from existing measurements.
- `statistics/`: authorized paired prediction analysis, bootstrap intervals,
  DeLong/McNemar comparisons, ROI-gated CAR comparisons, and statistical
  figures.
- `research_report.py`: orchestration of existing diagnostic, efficiency,
  explainability, and statistical outputs into a report with source
  provenance; it performs no model inference.
- `scripts/`: command-line entry points for dataset audit/splits, efficiency,
  explainability/ROI workflows, statistics, authorization, and publication
  reporting. Training is exposed through the Python API rather than a CLI.

The immutable manifest-backed dataset pipeline feeds three-channel 128 × 128
image tensors into a selected CNN. Validation and test transforms are
deterministic. Training and model selection use development data only; the
held-out test partition is reserved for final evaluation.

## Model interface

`cardiomegaly.models.factory.create_model` accepts `resnet18`,
`efficientnet_b0`, or `mobilenet_v2`, selects random initialization or the
architecture's Torchvision ImageNet weight enum, and places the model on the
requested device. `create_configured_model` uses the validated architecture
allowlist and initialization from the central model configuration. The
replacement head is a `Linear` layer with one output. The model returns raw
logits; sigmoid belongs only in downstream probability conversion, not in
`forward`.

The trainer accepts only training and validation loaders and rejects a
manifest-backed test partition in either role. It runs the configured 3-epoch
Phase 1 and 12-epoch Phase 2 schedule, creates a fresh Adam optimizer for
Phase 2, updates `ReduceLROnPlateau` from validation loss, and selects best
checkpoints only by validation ROC-AUC with lower validation loss as an exact
tie-breaker. Missing ROC-AUC (for example, one-class validation) is recorded
as a failed epoch and raised rather than treated as a successful selection.
Phase 2 begins from the best Phase 1 checkpoint and uses a fresh Adam
optimizer. The shared `ReduceLROnPlateau` configuration is
`mode=min`, `factor=0.5`, `patience=3`, `threshold=0.0001`,
`threshold_mode=rel`, `cooldown=0`, `min_lr=0.0000001`, and
`eps=0.00000001`; it monitors validation loss only and runs in Phase 2 only.
These are explicit implementation decisions because the methodology does not
specify the scheduler parameters.

The reported trainable counts below were measured from instantiated Torch
2.6.0 / Torchvision 0.21.0 models with random initialization and one-logit
heads. Phase counts come from the implemented freeze helpers, not hardcoded
estimates.

| Architecture | Classifier replacement | Phase 2 final convolutional modules | Total parameters | Phase 1 trainable | Phase 2 trainable |
|---|---|---|---:|---:|---:|
| ResNet18 | `fc`: Linear(512, 1) | `layer4` | 11,177,025 | 513 | 8,394,241 |
| EfficientNet-B0 | `classifier.1`: Linear(1280, 1) | `features.7` final MBConv stage; `features.8` final convolutional projection | 4,008,829 | 1,281 | 1,130,673 |
| MobileNetV2 | `classifier.1`: Linear(1280, 1) | `features.17` final InvertedResidual stage; `features.18` final convolutional projection | 2,225,153 | 1,281 | 887,361 |

These are exact counts for the installed Torchvision implementations and
replacement heads; the `get_model_info` utility recomputes them from each model
instance. Torchvision enum values used for optional pretrained initialization
are `ResNet18_Weights.DEFAULT`, `EfficientNet_B0_Weights.DEFAULT`, and
`MobileNet_V2_Weights.DEFAULT`. No pretrained weights were downloaded during
Milestone 5.

## Evaluation architecture

`evaluation.metrics` validates non-empty one-dimensional binary labels and
finite probabilities in `[0, 1]`. Label `1` is the positive class.
`calculate_metrics` returns accuracy, precision, recall/sensitivity,
specificity, F1, ROC-AUC, Average Precision, and confusion counts. Confusion
matrix ordering is `[[TN, FP], [FN, TP]]`. Precision is `None` when no
positive prediction exists; ROC-AUC and Average Precision require both labels
to occur. ROC-AUC delegates to the same implementation used by training
validation. Average Precision uses the non-interpolated stepwise convention
and is the primary PR-AUC convention across all six experiments.

`evaluation.predictions` provides validation-only prediction generation and
CSV export. It requires a sequential, non-dropping loader with explicit
partition metadata and dataset sample/path metadata. Exported rows preserve
the image filename stem and dataset-relative path; patient identifiers are
never inferred. Every row records the threshold and its provenance. The
primary threshold is 0.50; the optional F1 threshold selector accepts only
validation labels and marks the result `validation_f1`.

The six-condition comparison table is ordered by the three supported
architectures and the two horizontal-flip conditions. Missing results remain
blank rather than being fabricated. Visualization functions generate SVG
confusion matrices, combined ROC and precision-recall curves, and grouped
metric comparisons without a plotting-library runtime dependency.

`evaluation.provenance.create_verified_test_dataset` builds the test dataset
from the current image audit manifest and split manifest. It verifies both
manifest contents, the audit report, partition disjointness, exact test IDs
and paths, the expected test count, dataset-factory output, and each selected
test image's SHA-256. `VerifiedTestDataset` is the evaluator's required input;
an arbitrary DataLoader or mutable partition label is not sufficient.

The explicit lock-creation step binds the audit report, image and split
manifest hashes; all six completed experiment conditions; effective-config
and selected-checkpoint hashes; selected phase/epoch; validation ROC-AUC/loss;
and completion state. Lock verification rechecks current manifests and run
artifacts. Final test approval is a separate, non-overwriting local workflow
that requires the exact approval phrase and binds its timestamp, threshold,
split hash, and lock hash. The JSON is unsigned and is an auditable workflow
control, not cryptographic authentication.

`evaluation.authorization.TestEvaluator` is separate from training
validation. It accepts only a verified test dataset and matching complete
lock/authorization, verifies the locked checkpoint, loads it, freezes all
parameters, and sets evaluation mode before inference. The selected training
phase, epoch, validation metrics, architecture, augmentation setting, and
checkpoint hash are recorded with output metadata. A completion marker
prevents a second test evaluation for an experiment. A frozen checkpoint means
the checkpoint bytes are identified by a verified hash and experiment lock;
it does not itself encode `requires_grad` state or prove full training history.
Trainer and ValidationEngine partition restrictions are unchanged. Synthetic
tests cover both evaluation paths; no real test-set evaluation was run.

## Computational efficiency profiling

`cardiomegaly.efficiency` profiles instantiated models without training. It
counts total/currently trainable/frozen parameters and derives Phase 1 and
Phase 2 trainable counts from the existing classifier and fine-tuning module
definitions. The experiment CLI loads each `best_overall.pth` with
`weights=False` model construction, restores the selected checkpoint's phase
trainability, and records the experiment ID and checkpoint SHA-256.

The dependency-free MAC profiler uses PyTorch FX symbolic tracing and shape
propagation for `(1, 3, 128, 128)`. It counts `Conv2d` and `Linear`
multiply-accumulates; one MAC is explicitly reported as two FLOPs. FLOPs
therefore mean only the counted convolution/linear arithmetic, not total
whole-network scalar operations. Bias additions, normalization, activation,
pooling, residual elementwise operations, and memory traffic are excluded and
listed. Unknown computational operators make exact totals unavailable rather
than silently dropping their work.

Weight size distinguishes unique raw tensor storage bytes, `torch.save` size
for a CPU state dictionary, and the complete selected checkpoint file. The
latency benchmark loads the model and prepares input before timing, uses
`eval()` and `inference_mode()`, ten warm-ups, and 100 forward-only
measurements. CPU uses `perf_counter_ns`; CUDA synchronizes immediately before
and after each timed forward. Mean, sample standard deviation, and linear
P95 interpolation at `(n-1)*0.95` are reported.

Experiment-level training-time summaries use only complete recorded epoch
durations, checked against effective phase epoch counts. They sum and average
Phase 1 and Phase 2 independently and do not estimate missing times. Runs are
qualified for comparison only when hardware and software metadata match;
mismatches or incomplete metadata remain flagged. Runtime metadata includes
Pillow as well as the framework and numerical-library versions because image
decoding is part of the training input path. Architecture counts and latency
are emitted once per architecture; checkpoint sizes and training durations
remain per experiment. The runner writes separate CSVs, JSON
summaries/reports, and 300-DPI PNG figures. No external profiling or plotting
dependency is required.

## Explainability architecture

`cardiomegaly.explainability` resolves architecture-specific Grad-CAM target
blocks: `backbone.layer4.1` for ResNet18 (`layer4[-1]`), `backbone.features.8`
for EfficientNet-B0, and `backbone.features.18` for MobileNetV2. Grad-CAM runs
in eval mode with gradients enabled only for the input/feature path and uses
`torch.autograd.grad`; it does not accumulate parameter `.grad` values. Hooks
are removed with `finally`. The binary one-logit convention is score `logit`
for class 1 and `-logit` for class 0; the default target is the predicted class
at threshold 0.5.

Maps are ReLUed, bilinearly upsampled to input dimensions without resizing the
original image, and normalized by dividing by their maximum. All-zero maps
remain all zero. The same normalized map is used in visualizations and CAR.
Raw and normalized arrays, color heatmaps, original grayscale panels, and
overlays are written below `results/gradcam/`.

The ROI is a normalized-coordinate ellipse with explicit center and radii,
pixel-center conversion, image dimensions, and epsilon. Configuration hashes
bind geometry, dimensions, coordinate convention, epsilon, status, review IDs,
date, and approval state. The checked-in ellipse is provisional only. The
development review CLI samples a fixed-seed, label-balanced set of 40 records
from train/validation only and writes contact sheets plus a manifest under
`results/car/roi_review/`. A separate explicit `--approve` freeze command
records reviewer IDs/date; generating review sheets never freezes the ROI.
CAR generation requires a frozen ROI and validation prediction metadata. The
explanation pipeline rejects test partition metadata; this milestone does not
generate test explanations.

The second-review comparison consumes the exact existing 40-image development
review manifest, verifies its candidate hash and development-only records, and
does not resample or modify that manifest. It produces separate originals and
overlay panels for the existing ellipse and two narrower provisional
candidates, individual comparisons, label-separated contact sheets, candidate
configuration JSON, and rasterized geometry reports. It does not read model
predictions or CAR, and it does not approve or freeze a candidate.

CAR output includes the ROI configuration hash and checkpoint hash. Error
group summaries enumerate TP/TN/FP/FN and leave absent representatives
unavailable. Neither Grad-CAM nor CAR establishes clinical localization
accuracy; patient overlap remains unknown and the candidate ellipse is not
anatomically validated until human review.

## Fine-tuning and BatchNorm behavior

Phase 1 freezes every backbone parameter and trains only the binary head.
Phase 2 freezes the backbone again, then unfreezes only the architecture-specific
modules listed above plus the head. The last-block interpretation is based on
the installed Torchvision feature indices; it does not presume identical
structure across networks.

The wrapper overrides `train()` so frozen BatchNorm layers are returned to
evaluation mode after the recursive mode change. This prevents frozen running
statistics from updating in Phase 1 and in earlier Phase 2 blocks. BatchNorm
layers in unfrozen final modules remain in training mode during training.

## Configuration and experiment flow

Architecture selection, initialization, and output width are recorded under
`[models]` in `configs/experiment.toml`. The model configuration loader validates
those settings. `save_effective_configuration` can additionally record the
architecture and selected initialization for each run. TOML is parsed with the
Python standard library; see
[`decisions/001-configuration-format.md`](decisions/001-configuration-format.md).

The intended flow is immutable local images -> audit and split manifest ->
deterministic preprocessing / controlled training augmentation -> two-phase
model training and validation-only checkpoint selection -> authorized
held-out test evaluation -> efficiency and explainability artifacts ->
statistical analysis and reports. Evaluation utilities are implemented, but
actual research training and real test evaluation have not been started.
Implementing this workflow does not imply that dataset licensing, patient
independence, clinical validity, or permission to publish results has been
established.
