# Methodology

This document records the supplied research protocol and its implementation.
It is not the authority for stage status or result values; consult
[`../RESEARCH_LOG.md`](../RESEARCH_LOG.md) and its linked reports for execution
evidence. The approved six-condition training and frozen Stage 13 evaluation
are complete. No inference or evaluation should be rerun to update this
documentation.

## Dataset and split integrity

The protocol expects a training/development partition and a held-out test
partition. Inspect image filenames and cross-reference NIH ChestX-ray14
`Data_Entry_2017.csv` if available. Determine patient overlap before making
claims about independence. Preserve a patient-disjoint supplied split; create
validation data inside the development partition. If overlap is found,
reconstruct patient-disjoint partitions targeting approximately 72%/8%/20%.
If patient identifiers cannot be recovered, report overlap as unknown. Record
the split in an immutable manifest and investigate duplicate files and image
content across partitions.

Split decision rules:

- If all image patient IDs are verified and the supplied train/test partitions
  are patient-disjoint, preserve test and create validation from supplied
  training data with patient grouping.
- If all image patient IDs are verified and overlap exists, reconstruct
  patient-disjoint train/validation/test partitions targeting 72%/8%/20%,
  grouping by patient and preserving directory-label balance as far as
  possible.
- If mapping is incomplete, keep the supplied test images unchanged and make
  an approximately 10% validation split from supplied training images only.
  Stratify on literal directory labels, use the configured seed, and report
  `patient_overlap_status = UNKNOWN`, `split_unit = IMAGE`, and
  `patient_level_generalization_verified = FALSE`.

An observed cross-partition patient ID is reported as `OVERLAP_DETECTED` even
if other images remain unmapped; that partial evidence does not establish
complete identity coverage. Patient-level repartitioning requires complete
verified IDs. Numeric derivative filenames must never be treated as NIH
filename positions or patient IDs.

For the current local dataset, none of the derivative numeric filenames
matched the NIH `########_###.png` pattern, and no NIH mapping metadata or
original image index was available. Consequently, mapping coverage is zero,
patient overlap is unknown, and the prescribed image-level fallback is in
effect. Seed 42 is frozen as an implementation choice for this benchmark;
the protocol did not specify a seed value.

The dataset audit and split verification are complete. Seed 42 remains an
implementation choice rather than a protocol-specified value. Research
execution and results are recorded in the research log and linked evidence;
dataset provenance and patient-independence limitations remain in force.

## Preprocessing and augmentation

Load each image as grayscale and replicate it into three identical RGB
channels. Check the configured native 128 x 128 dimensions and reject
mismatches rather than resizing. Convert 8-bit pixels to float tensors in
[0, 1], then apply ImageNet normalization with mean
`[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.
Validation and test use the same deterministic transform: channel
replication, tensor conversion, and normalization only.

Training augmentation applies a random rotation in [-10, +10] degrees and
Torchvision `ColorJitter` brightness and contrast factors of 0.1 (each sampled
as a multiplier in [0.9, 1.1]). A horizontal flip is an independent condition,
applied with probability 0.5 when enabled. The two training configurations
otherwise use identical transforms. Vertical flipping and hue transforms are
prohibited. The rotation uses Torchvision's default interpolation and fill
behavior; no resizing, CLAHE, denoising, or additional image operations are
applied.

The loader maps directory `true` to positive label 1 and `false` to negative
label 0, as an operational mapping reported by the user from an external 2026
publication said to have matching class counts. The publication citation was
not supplied for this repository. This is corroborating label context, not
independent proof that the local archive is the same dataset or that its labels
are clinically valid. The mapping and this provenance limitation are recorded
in `configs/experiment.toml`.

## Models and training

Compare ImageNet-pretrained ResNet18, EfficientNet-B0, and MobileNetV2, using
Torchvision's `ResNet18_Weights.DEFAULT`, `EfficientNet_B0_Weights.DEFAULT`,
and `MobileNet_V2_Weights.DEFAULT`, respectively. Each original classification
head is replaced with a one-output `Linear` layer. Models return raw logits for
`BCEWithLogitsLoss`; sigmoid is applied only when converting logits to
probabilities. The model factory also supports random initialization for tests.

The Phase 2 final convolutional modules are architecture-specific:

- ResNet18: `layer4`.
- EfficientNet-B0: `features.7` (the final MBConv stage) and `features.8` (the
  final convolutional projection).
- MobileNetV2: `features.17` (the final InvertedResidual stage) and
  `features.18` (the final convolutional projection).

This interprets “final convolutional block” as the terminal convolutional
feature stage plus the explicit final projection where Torchvision exposes
them separately. Phase 1 freezes the complete backbone and trains only the
classifier. Phase 2 unfreezes only the listed modules and classifier; all
earlier modules remain frozen. Frozen BatchNorm modules are held in evaluation
mode so their running statistics do not drift, including after `model.train()`.
BatchNorm modules within the selected Phase 2 modules remain trainable.

For each architecture and each horizontal-flip condition:

1. Freeze the pretrained backbone and train the head with Adam at 0.001 for
   3 epochs, batch size 32.
2. Unfreeze the architecture-specific final modules and head; train with Adam
   at 0.0001 for 12 additional epochs, batch size 32, using
   `ReduceLROnPlateau` on validation loss.
3. Select the checkpoint by validation ROC-AUC.

These frozen experiment settings were used for the six archived training
conditions; their run records and results are summarized in
[`../RESEARCH_LOG.md`](../RESEARCH_LOG.md) and
[`../MODEL_SELECTION_DECISION.md`](../MODEL_SELECTION_DECISION.md). The
research methodology specifies
`ReduceLROnPlateau` on validation loss but does not specify its parameters.
Accordingly, these are explicit implementation decisions, shared by every
architecture and augmentation condition: `mode="min"`, `factor=0.5`,
`patience=3`, `threshold=0.0001`, `threshold_mode="rel"`, `cooldown=0`,
`min_lr=0.0000001`, and `eps=0.00000001`. The scheduler monitors validation
loss exclusively and steps only in Phase 2. Phase 1 uses Adam at 0.001 and
Phase 2 uses a separate fresh Adam at 0.0001, containing only that phase's
trainable parameters; Adam state is reset at the phase transition. Phase 2
starts from the best Phase 1 validation checkpoint. These operational choices
do not change class weighting or the loss. The engine uses unweighted
`BCEWithLogitsLoss`; no focal loss, oversampling, or undocumented sampler is
introduced. Parameter counts are reported from measured model instances in
[`architecture.md`](architecture.md).

Validation ROC-AUC is the primary checkpoint criterion; lower validation loss
breaks exact ROC-AUC ties. Best Phase 1, best Phase 2, and best overall
checkpoints are retained, alongside an atomic latest recovery checkpoint.
Test data is excluded from selection. These choices and recovery details are
recorded in
[`decisions/003-training-engine-policy.md`](decisions/003-training-engine-policy.md).

## Evaluation

The evaluation implementation reports accuracy, precision, sensitivity/recall,
specificity, F1, ROC-AUC, and Average Precision for each architecture and
augmentation condition. The positive class is label `1` (cardiomegaly); the
confusion matrix is `[[TN, FP], [FN, TP]]`. Thresholded predictions use
`probability >= threshold`. The protocol's primary threshold is 0.50. An
optional secondary F1 threshold may be selected using validation predictions
only; its value and `validation_f1` provenance are stored with prediction
artifacts. Test labels must never be used to select a threshold.

Average Precision, computed as the non-interpolated stepwise sum of precision
times each recall increment, is the primary PR-AUC convention. ROC-AUC uses
the same implementation as training validation and is undefined unless both
classes are present. Average Precision likewise requires both classes.
Undefined threshold metrics (for example, precision when there are no
positive predictions) are represented explicitly as missing, not silently
replaced with zero. Inputs must be non-empty, one-dimensional binary labels
and finite probabilities in `[0, 1]`.

Produce confusion matrices, ROC and precision-recall curves, and per-image
prediction CSVs for the six configured experiments. CSVs preserve image IDs
and relative paths and do not infer patient IDs. The consolidated comparison
table leaves unmeasured metrics blank and does not compute a composite score.
Threshold and provenance are stored in evaluation metadata.

Validation prediction generation accepts only an explicitly identified,
sequential validation loader. Final test evaluation is a separate path and
requires a controlled dataset reconstructed from the verified audit/image and
split manifests. Before inference, verify exact test image IDs and paths,
expected count, selected source-image hashes, and no overlap between split
partitions. A mutable `partition` attribute alone is not evidence of
provenance.

The final evaluation lock is created separately from training and only after
all six architecture/augmentation runs are complete. It binds dataset audit,
image and split manifest hashes; each effective configuration and selected
checkpoint hash; selected checkpoint phase/epoch; validation ROC-AUC/loss;
and completion status. Final test evaluation additionally requires explicit
local user approval referencing the exact lock and split hashes. Authorization
records a timestamp and threshold provenance and is non-overwriting. This
unsigned local artifact is an auditable workflow control, not cryptographic
authentication. A cryptographic signature may be considered as a future
extension; no signing dependency is introduced.

A frozen checkpoint is a finalized checkpoint whose bytes are identified by a
verified SHA-256 and experiment lock; the state dictionary alone does not
encode `requires_grad` settings or prove training history. A frozen inference
model is loaded from that selected checkpoint, placed in evaluation mode, and
has all parameters set to `requires_grad=False`. The evaluator records phase,
selected epoch, validation metrics, architecture, augmentation condition, and
checkpoint hash. It writes a completion marker and refuses repeated evaluation
for an experiment. Test labels are never used for checkpoint selection or
threshold selection. Calculate confidence intervals with 2,000 bootstrap
resamples.

## Efficiency

Measure each architecture using the fixed batch-one input `(1, 3, 128, 128)`
and float32 unless a later protocol amendment is approved. Parameter values
come from instantiated classifier-replaced models, not published approximate
counts. Report total/current trainable/frozen parameters and phase-specific
trainable counts; the current trainability state and selected checkpoint
phase are recorded so the counts are interpretable.

The implementation uses PyTorch FX, available in the existing PyTorch
dependency, with symbolic tracing and shape propagation. MACs cover Conv2d and
Linear only. The stated convention is **1 MAC = 2 FLOPs**, counting one
multiply and its accumulation add. Thus the reported FLOP value is a scoped
Conv2d/Linear arithmetic count, not a whole-network total. Bias terms,
BatchNorm, activations, pooling, residual additions, and memory operations are
excluded and listed. Any unrecognized operator that may add MAC work prevents
exact MAC/FLOP totals from being reported; a partial count is labeled as such.
The Markdown report names the Conv2d + Linear scope and 1 MAC = 2 FLOPs
convention, labels completeness specifically within that scope, and includes
partial MACs and unsupported/excluded operators. It records the FX tool version
for each architecture. A partial count is never labeled as a whole-network
total; incomplete MAC/FLOP totals are shown as unavailable. All architecture
comparisons must use the same tool version, input shape, and counting
convention.

Report raw unique tensor-storage bytes, serialized CPU `state_dict` file
bytes (`torch.save` zip serialization), and complete training checkpoint
bytes as separate measures. The full checkpoint can include optimizer,
scheduler, RNG, and training metadata; it is not deployment-weight size.

Inference latency is forward-only. Load the selected model and prepare its
input before timing; set `eval()` and use `torch.inference_mode()`. Run 10
warm-ups and 100 timed repetitions for each architecture. CPU timing uses the
monotonic high-resolution `perf_counter_ns` timer. GPU runs are separate and
synchronize immediately before and after each timed forward. Exclude image
loading, preprocessing, and checkpoint loading. Report arithmetic mean,
sample standard deviation (`n-1` denominator), and P95 using linear
interpolation at rank `(n-1)*0.95`. Keep device, thread count, shape, dtype,
warm-ups, repetitions, and software versions identical within each
architecture comparison.

Use recorded training-history epoch durations only. Sum and average Phase 1
and Phase 2 independently and report their sum as recorded overall epoch
duration. The trainer's epoch timer includes training, validation, and
scheduler work, and excludes checkpoint writes and experiment setup. Missing
or incomplete epoch records remain missing, never estimated. Qualify
cross-experiment training-time comparisons only when all required hardware and
software metadata match; otherwise mark the comparison unqualified and list
the differences.

Report architecture-level parameters/MACs/FLOPs/latency once per architecture.
Report experiment-level augmentation, selected checkpoint identifier/hash,
serialized weight size, full checkpoint size, training duration, and hardware
metadata for each of the six conditions. Do not copy one architecture count
into six rows as though independently measured. Run profiling only after the
execution environment is selected and frozen. No efficiency result is a
clinical performance result or grounds for test-set selection.

## Explainability and statistics

Grad-CAM targets the architecture-specific final spatial block: ResNet18
`layer4.1` (`layer4[-1]`), EfficientNet-B0 `features.8`, and MobileNetV2
`features.18`. For a one-logit classifier, class 1 uses the positive logit and
class 0 uses its negative; by default the predicted class at threshold 0.5 is
explained. Grad-CAM uses the ReLU of the gradient-weighted activation, spatially
averages gradients for channel weights, and bilinearly upsamples to the input
dimensions. Normalize all architectures by dividing the nonnegative map by
its maximum; an all-zero map remains zero. Save raw and normalized arrays,
heatmap, unmodified-size original grayscale image, and overlay as separate
artifacts.

The cardiac ROI is a binary ellipse with explicit center/radius parameters in
normalized pixel-center coordinates `x/(width-1), y/(height-1)`, fixed image
dimensions, and an explicit epsilon. The configured starting geometry is a
**provisional candidate**, not an anatomical claim. Before freezing, sample 40
images reproducibly and equally across the two directory labels from
train/validation records only. Generate contact sheets and a review manifest
for human inspection. No test image may be used for ROI selection or review.
Manual approval is a separate explicit action; freeze records the ellipse,
dimensions, exact reviewed identifiers, review date, status, and a
configuration SHA-256. A changed geometry or review state changes the hash.
Contact-sheet generation alone never freezes the ROI.

Calculate CAR as
`sum(A_i * M_i) / (sum(A_i) + epsilon)` using the exact same normalized
Grad-CAM map as visualization and a validated binary mask. Zero activation or
an empty mask yields zero; malformed/non-finite maps and masks are rejected.
CAR results record the ROI configuration and checkpoint hashes. Error analysis
reports TP, TN, FP, and FN counts and representative validation examples;
missing groups remain unavailable. High CAR does not imply clinical
correctness, and neither Grad-CAM nor CAR is a clinically validated
localization measure. Test-set explainability is not generated at this stage.

The primary classification threshold is 0.50 and cardiomegaly is positive
(label 1). Compute 95% case-level percentile confidence intervals for accuracy,
F1, ROC-AUC, and Average Precision from 2,000 ordinary bootstrap resamples
using seed 42. Each draw resamples complete image-level test records so labels,
scores, and paired model outputs remain together. Use linear interpolation for
percentiles. ROC-AUC and Average Precision are undefined when a draw contains
only one class; count and report those draws and exclude them only from the
corresponding intervals. Do not silently drop such draws.

Compare each architecture pair with paired DeLong ROC-AUC testing and exact
two-sided McNemar testing on identical image IDs, labels, and thresholds.
Although the original comparison family specified three architecture pairs,
the implementation conservatively extends each inferential family across both
augmentation conditions: three pairs × two conditions = six tests, with
Bonferroni-corrected alpha 0.05/6 = 0.008333. This is a conservative extension,
not a silent replacement of the original three-comparison plan. DeLong uses
paired positive and negative placement values, including half-credit for ties,
and a two-sided normal approximation. If its estimated variance is zero and
the AUCs are equal, report `DEGENERATE_EQUAL_AUC`, p=1, and explicitly treat
the result as non-informative; if the variance is zero but the AUC difference
is nonzero, inference is degenerate/unavailable and statistic and p-values are
null (not p=1). DeLong inference requires at least two cases per class.
McNemar uses the exact binomial discordance probability; zero discordances
yield p=1. Report both raw and Bonferroni-adjusted p-values, effect
differences, and uncertainty. Paired bootstrap AUC-difference intervals
resample one shared set of test-case indices for both models; accuracy
difference intervals use the same paired draws. These 95% effect intervals are
not multiplicity-adjusted.

Horizontal-flip versus no-flip results are paired descriptive differences
only. No augmentation inferential tests are included in the registered primary
analysis; adding them requires explicit approval and a documented multiplicity
plan.

The six planned CAR contrasts remain TP vs FN and TN vs FP for each
architecture, using the no-flip condition as the primary planned CAR analysis.
No-flip CAR must match the corresponding authorized no-flip prediction records
exactly by image ID, labels, experiment ID, checkpoint hash, and frozen ROI
configuration hash; duplicates, omissions, and extra records are rejected.
Use two-sided Mann–Whitney U tests
with tie-corrected normal approximation and continuity correction, and apply
Bonferroni alpha 0.05/6. Report group sizes, medians, linearly interpolated
quartiles/IQRs, means, U, raw/adjusted p-values, and the exact ROI configuration
hash. Reject CAR inference unless the ROI status is FROZEN, approval is true,
and every CAR row has the same configuration hash. The current ROI is
PROVISIONAL, so no research CAR analysis may run. CAR is an application-specific
attention proxy: higher CAR is not inherently better, does not establish
diagnostic correctness, and is not clinically validated. No expert cardiac
segmentation masks or clinical localization reference standard are available;
visual review of a fixed ellipse is not expert anatomical validation.

Statistical prediction analysis must first verify the Milestone 7A experiment
lock and final-test authorization artifacts, including their SHA-256 linkage;
a metadata boolean alone is insufficient. No SciPy dependency is required;
the analysis uses the standard library,
existing prediction/metric structures, and already-required PyTorch metric
helpers. The Mann–Whitney
normal approximation can be inaccurate for small groups, and the ordinary
image-level bootstrap and tests assume independent cases. Patient overlap is
unknown and patient identifiers are unavailable, so these analyses cannot
account for within-patient dependence. Report statistical and practical
significance separately; a larger point estimate alone does not establish
architecture superiority. No research test predictions currently exist.

## Unresolved protocol details

The protocol does not specify a validation fraction where the supplied split
is already patient-disjoint, `ReduceLROnPlateau` parameters, or the numerical
CAR epsilon. The project interprets brightness and contrast deltas of 0.1 as
Torchvision `ColorJitter` factor ranges [0.9, 1.1]. Seed 42 is frozen as an
implementation choice, not a protocol-specified value. Resolve the remaining
details before affected experiments; do not infer them from test results.
