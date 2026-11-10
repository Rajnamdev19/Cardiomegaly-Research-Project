# Project status

## Current research status

The authoritative roadmap is the fixed 14-stage ledger in
[`../RESEARCH_LOG.md`](../RESEARCH_LOG.md): Stages 1–13 are COMPLETE and Stage
14, Research Paper Preparation, is IN PROGRESS. The approved primary model is
ResNet18 without horizontal flip; the approved secondary model is
EfficientNet-B0 without horizontal flip. Stage 13 test evaluation is complete
and its outputs are preserved; do not rerun inference or alter its results.

Dataset identity and label provenance remain uncertain. Patient-level
independence is UNKNOWN, and external and clinical validation have not been
performed. This status document is an engineering-history record, not the
authority for research-stage status or results.

## Historical engineering milestone record (through Milestone 12)

The following milestone entries preserve their recorded point-in-time state.
Statements that research training or final-test evaluation had not occurred
describe those earlier milestones and are superseded by the current status
above and the evidence linked from `RESEARCH_LOG.md`.

## Historical reconnaissance findings (Milestone 0)

- Workspace: `D:\DSN_Project`. At Milestone 0, Git reported that this was not
  a repository. Git was initialized later; the current baseline is the
  Milestone 11 commit recorded above.
- Existing non-dataset file: `.vscode/settings.json` (left unchanged).
- Dataset tree and comprehensive image audit results are recorded below and
  in `docs/data_card.md`.
- Project environment: Windows x64, Python 3.13.14. For Milestone 4,
  CPU-only torch 2.6.0, torchvision 0.21.0, Pillow 13.0.0, and NumPy 2.3.1
  are installed in `.venv`; CUDA is unavailable.
- CPU: AMD Ryzen 5 5625U, 6 cores / 12 logical processors; 7.34 GiB reported
  RAM. Graphics: integrated AMD Radeon (512 MiB reported); `nvidia-smi` absent.
  The selected CPU-only PyTorch build reports CUDA unavailable.

## Foundation created

- `src/cardiomegaly/`: minimal installable source package.
- `configs/experiment.toml`: protocol settings; seed 42 is frozen as an
  implementation choice (not specified by the research protocol).
- `tests/unit/test_experiment_config.py`: checks specified model/ablation,
  training, and evaluation settings.
- `pyproject.toml`, `.gitignore`, `.pre-commit-config.yaml`, and
  `.github/workflows/ci.yml`.
- Initial README and architecture, methodology, data, model, testing,
  reproducibility, experiment-log, implementation-plan, and status documents.
- TOML configuration-format decision record.

## Dataset audit

- Implemented reusable recursive file discovery and a standard-library PNG
  integrity decoder in `src/cardiomegaly/data/`.
- Added `scripts/audit_dataset.py`; it reads expected counts/dimensions from
  the experiment TOML and creates a new JSON report and CSV manifest without
  changing the source dataset.
- Full audit of 5,552 files found: 5,552 PNGs; 5,552 valid 128 x 128
  8-bit grayscale images; 0 corrupt, unsupported, or wrong-sized images;
  0 non-image files, sidecars, archives, or symlinks; 0 byte duplicate groups;
  0 exact decoded-pixel duplicate groups; 0 constant-intensity images.
- Dataset image bytes total 63,759,806 (about 60.8 MiB); file sizes range from
  4,758 to 14,436 bytes. All 5,552 filename stems are numeric.
- Counts matched the configured protocol: train 4,438 (2,219 each in `false`
  and `true`), test 1,114 (557 each). Class-directory meaning is unverified.
- No files matched NIH's standard `########_###.png` pattern; numeric basenames
  are present but do not establish patient identity. No `Data_Entry_2017.csv`
  was found in the dataset or workspace search. Patient overlap remains
  unknown; split independence has not been verified.
- The final report and image manifest are local under
  `results/data_audit/milestone2-final/` and are excluded by `.gitignore`.

## Patient identity and split integrity

- Searched the workspace/dataset for the specified NIH files, other CSV/JSON/
  text mapping files, README files, and archives. No NIH metadata or
  dataset-local README/archive was found. The only JSON candidate was
  `.vscode/settings.json`; it contains no patient/image mapping fields.
- Inspected the existing generated Milestone 2 image manifest: its
  `patient_id_candidate` and `image_index_candidate` columns are blank for all
  5,552 records; it does not provide an original-filename mapping.
- All 5,552 filenames are numeric stems; none match `########_###.png`.
  Exact-normalized-basename mapping recovered **0/5,552** patient IDs.
  Directory order and numeric position were not used.
- Original NIH images and a suitable local image index were unavailable;
  image-based matching was not attempted and no complete NIH dataset was
  downloaded.
- Supplied train/test patient overlap: **UNKNOWN** (0 mapped train, 0 mapped
  test, 4,438 unmapped train, 1,114 unmapped test). Unique patient counts and
  overlap are not estimable. Patient-level generalization is **not verified**.
- Applied the incomplete-mapping fallback: preserve test unchanged and split
  supplied train by image, stratified by literal `false`/`true` directory
  names, using configured seed 42 (now frozen as an implementation choice,
  not a protocol-specified value).
- Final split: train 3,994 (1,997/folder), validation 444 (222/folder,
  10.0045% of supplied train), test 1,114 (557/folder, unchanged).
- Manifest: `data/manifests/split_manifest.csv`; reports:
  `results/reports/split_integrity_report.json` and
  `results/reports/split_integrity_report.md`. They are local and ignored by
  Git.

## Validation

- Installed the `dev` extra in `.venv`; resolved versions include pytest 9.2.0,
  pytest-cov 7.1.0, Ruff 0.17.3, mypy 2.4.1, and pre-commit 4.7.0. Research
  optional scikit-learn is not installed; pretrained weights were not
  downloaded.
- TDD red check: `python tests\unit\test_experiment_config.py` ran 2 tests and
  failed as expected because `configs/experiment.toml` did not yet exist.
- Milestone 1 baseline: 3 tests passed; the then-empty package entry point had
  100% statement coverage. This is superseded by the Milestone 2 tests below.
- Milestone 2 `pytest --cov=cardiomegaly --cov-report=term-missing tests -q`:
  14 passed, 12 subtests passed; 88% overall coverage.
- Milestone 3 mapping/split-focused suite: **18 passed** (unit and integration
  tests using synthetic metadata and image records).
- Final `pytest --cov=cardiomegaly --cov-report=term-missing tests -q`:
  **32 passed, 12 subtests passed**; **86% overall coverage**. New-module
  coverage: patient mapping **80%**, splitting **87%**.
- `ruff check .`, `ruff format --check .`, and `mypy`: passed.
- `pre-commit validate-config`: passed.
- Read-back checks validated all **5,552** unique manifest paths, null patient
  IDs, partition/label counts, and that every original test path and all
  original train paths are preserved in test and train/validation,
  respectively.
- `pre-commit validate-config`, project/config TOML parsing, and CI YAML parsing:
  passed. The project installed editable into `.venv`.
- Dataset audit command completed successfully:

  ```powershell
  .\.venv\Scripts\python.exe scripts\audit_dataset.py --output-dir results\data_audit\milestone2-final
  ```

  The report confirms all image counts and dimensions match the protocol.
- Artifact SHA-256: report
  `d2324ece375312cec2c6966c6ddb2c322b763753bdb893474cdfddaa55a6d805`;
  manifest
  `06d27664abba6e1de274851deca9b263cf5836aecca434f112205607dd70d7d8`.
- Focused dataset audit/protocol tests: **14 passed, 12 subtests passed**.
  Coverage run: **88% overall**, including **88%** for `data/audit.py` and
  **92%** for `data/discovery.py`.

## Image preprocessing and augmentation

- No existing image loader or dataset class was present. Implemented
  `data/configuration.py`, `data/preprocessing.py`, and `data/dataset.py` to
  load the central TOML values, read the immutable split manifest, map labels
  explicitly, reject invalid images/dimensions, replicate grayscale to RGB,
  convert to float tensors, and apply ImageNet normalization.
- Training augmentation is ±10° rotation and brightness/contrast factors
  [0.9, 1.1]. Horizontal flip is independently enabled at probability 0.5.
  Validation and test use identical deterministic transforms with no random
  operations. The loader preserves manifest partitions and shuffles only
  training; seed 42 is frozen as an implementation choice.
- Configured label mapping: `true` → positive 1, `false` → negative 0. The
  provenance is a user-reported external 2026 publication with matching class
  counts; no citation was supplied, and it is corroborating evidence only,
  not independent archive-identity verification.
- Effective TOML and run-condition snapshots can be saved as
  `effective_config.json` in an experiment directory. At Milestone 4 there
  was not yet a training runner to wire this helper into; the reusable
  training engine was implemented later, and no research model training was
  run.
- Generated comparison figure:
  `results/figures/preprocessing/preprocessing_comparison.png`. The source
  image and split manifest were not modified.
- Dependency installation used the matched Windows CPU wheels
  `torch==2.6.0+cpu` and `torchvision==0.21.0+cpu`, plus `Pillow==13.0.0`.
  The torchvision resolver temporarily proposed NumPy 2.5.4; NumPy was
  restored to its prior version 2.3.1. No dependency manifest was changed and
  no pretrained weights were downloaded.
- Full suite: **56 passed, 33 subtests passed**; coverage is **89% overall**.
  Milestone 4 module coverage: configuration **100%**, dataset **98%**,
  preprocessing **97%**.
- Focused preprocessing/configuration/data-pipeline tests:
  **24 passed, 21 subtests passed**.
- `ruff check .`, `ruff format --check .`, `mypy`, and
  `pre-commit validate-config`: passed.
- The split manifest SHA-256 is unchanged from its Milestone 3 value. The
  visualization was created from one training image; its file hash still
  matches the Milestone 2 audit manifest.

## Decisions and open issues

- TOML is used instead of the proposed YAML to keep configuration parsing
  available in Python's standard library; see
  [`decisions/001-configuration-format.md`](decisions/001-configuration-format.md).
- The dataset was read only. No pretrained weights were downloaded and no
  training was performed.
- The validation allocation and scheduler configuration are finalized. Resolve
  CAR epsilon before the relevant analysis.
- Patient overlap remains unknown; patient-level generalization is not
  verified. No model training has begun.

## Environment maintenance before Milestone 5

- Inspected `pyproject.toml`: runtime/research dependencies are optional
  ranges; the `dev` extra is also specified with minimum versions, not pins.
- Recorded the active Windows x64 / CPython 3.13.14 environment. Installed
  image stack: torch **2.6.0+cpu**, torchvision **0.21.0+cpu**, Pillow
  **13.0.0**, NumPy **2.3.1**. Development tools: pytest **9.2.0**,
  pytest-cov **7.1.0**, Ruff **0.17.3**, mypy **2.4.1**, pre-commit
  **4.7.0**. pip is **26.1.2**. scikit-learn is not installed.
- Added `requirements-cpu-py313.txt`, a pinned Windows/Python 3.13 CPU
  environment specification using the official PyTorch CPU wheel index. No
  package was installed or upgraded during this maintenance task.
- CPU-wheel installation and fresh-environment instructions are documented in
  `docs/reproducibility.md`. The active environment passes `pip check`.
- Verified all **37** pinned requirements against installed distribution
  metadata; all version pins match. Existing full tests pass: **56 passed,
  33 subtests passed**, with **89% coverage**.
- Added `docs/references.md` with Guo (2026), DOI
  `10.1007/s10791-026-10434-0`. Matching counts, 128 × 128 resolution, and
  reported `true`/`false` label semantics are described as external
  corroboration only, not independent verification of the Zenodo archive's
  identity or provenance.
- At the time of this dependency-maintenance checkpoint, Milestone 5 model
  implementation and training had not started.

## Milestone 5: CNN architecture implementation

- Added separate ResNet18, EfficientNet-B0, and MobileNetV2 builders, a
  centralized factory, model configuration validation, phase-specific
  trainability helpers, and measured model-information utilities.
- All classifiers are linear one-logit heads. Forward returns raw logits,
  compatible with `BCEWithLogitsLoss`; no sigmoid is embedded in the model.
  The factory supports each architecture's Torchvision ImageNet weight enum,
  random initialization, and explicit device placement. No pretrained weights
  were downloaded.
- Phase 1 freezes the full backbone and trains only the classifier. Phase 2
  unfreezes ResNet18 `layer4`, EfficientNet-B0 `features.7` and `features.8`,
  or MobileNetV2 `features.17` and `features.18`, plus the classifier.
  Frozen BatchNorm modules remain in evaluation mode after `model.train()`;
  synthetic optimization tests confirm their running statistics stay fixed.
- Measured parameter counts (total / Phase 1 trainable / Phase 2 trainable):
  ResNet18 **11,177,025 / 513 / 8,394,241**; EfficientNet-B0
  **4,008,829 / 1,281 / 1,130,673**; MobileNetV2
  **2,225,153 / 1,281 / 887,361**. Counts were computed from instantiated
  Torch 2.6.0 / Torchvision 0.21.0 models and are also detailed in
  `docs/architecture.md`.
- TDD red check: model tests initially failed collection because the model
  package was absent. After implementation, full suite:
  **69 passed, 54 subtests passed; 90% overall coverage**.
- Final validation: `ruff check src tests`, `ruff format --check src tests`,
  `mypy`, and pre-commit hooks (Ruff and Ruff format) all passed.
- All model tests used CPU and random initialization or mocked model
  constructors; no pretrained downloads, dataset changes, or model training
  occurred. Existing split partitions and the immutable manifest were not
  changed.
- Patient overlap remains **UNKNOWN** and patient-level generalization remains
  unverified.

## Milestone 6: reproducible training engine

- Implemented reusable loss, optimizer, scheduler, validation, checkpoint,
  logging, reproducibility, and trainer components under
  `src/cardiomegaly/training/`.
- The trainer consumes training and validation DataLoaders only; it rejects
  loaders unless their datasets explicitly identify as `train` and
  `validation`, respectively. The validation engine independently accepts
  only explicitly identified validation datasets. Missing, test, and unknown
  partition metadata are rejected. Each epoch performs training,
  gradient-free validation, Phase 2 validation-loss scheduler stepping,
  validation-only checkpoint selection, and append-only metric logging.
  Invalid/non-finite output and one-class validation are reported explicitly;
  failed epochs are recorded before the error is re-raised.
- Phase 1 uses the configured Adam at 0.001 for 3 epochs with only the
  classifier trainable. Phase 2 uses a **fresh Adam** at 0.0001 for 12
  additional epochs over the architecture-specific final feature modules and
  classifier. Adam state resets at the transition. Configured batch size
  remains 32. No loss weighting, oversampling, or early stopping was
  introduced.
- Scheduler decisions are finalized in `configs/experiment.toml` and apply
  identically to all six architecture/augmentation conditions:
  `ReduceLROnPlateau(mode="min", factor=0.5, patience=3, threshold=0.0001,
  threshold_mode="rel", cooldown=0, min_lr=0.0000001, eps=0.00000001)`.
  Validation loss is the exclusive monitor; the scheduler runs in Phase 2 only.
  These are explicit implementation decisions because the original
  methodology does not specify these parameters.
- Phase 2 restores the best Phase 1 validation checkpoint before fine-tuning.
  A resumed Phase 2 run instead continues from its latest Phase 2 recovery
  checkpoint.
- Checkpoint policy: keep best Phase 1, best Phase 2, best overall, and
  atomic latest recovery checkpoints. Highest validation ROC-AUC wins; exact
  ROC-AUC ties use lower validation loss. Checkpoints include model,
  optimizer/scheduler, run state, configuration, environment, manifest hashes,
  selection state, and RNG states. Resume validates the architecture,
  condition, seed, training/scheduler settings, and available manifest hashes.
  Test data is never used for checkpoint selection.
- Reproducibility: configured seed 42 is applied before model construction by
  `Trainer.from_experiment_config` and again at run startup. Python, NumPy,
  PyTorch CPU/CUDA, worker RNGs, and DataLoader generator state are handled.
  Repeatability is not claimed across hardware, software versions, or every
  CUDA operation.
- Six architecture/flip conditions receive unique run IDs through the
  experiment-directory helper. Per-run artifacts include effective
  configuration, environment, training history, phase/overall checkpoints,
  latest recovery state, and summary. Existing nonempty run directories are
  not overwritten.
- Class counts are balanced by literal directory label: **2,776 per label**
  overall (1,997 train, 222 validation, 557 test per label). This does not
  validate clinical label meaning or patient-level independence.
- TDD red check: training-engine tests initially failed collection because
  the package did not exist. Scheduler tests verify exact settings and
  reduction after the configured patience; integration tests verify best
  Phase 1 restoration and best-overall selection. Integrity-hardening tests
  verify explicit partition enforcement and rejection of missing or invalid
  scheduler parameters. Final full suite: **95 passed, 78 subtests passed;
  87% overall statement coverage**. Ruff lint, Ruff formatting, and mypy
  passed. Smoke tests use `weights=None` and synthetic tensors only. No
  pretrained weights were downloaded and no research training was started.
- Decision record: `docs/decisions/003-training-engine-policy.md`.

## Milestone 7: diagnostic performance evaluation system

- Implemented reusable binary metrics, threshold-based predictions, ROC and
  precision-recall coordinates, confusion counts, image-level prediction CSVs,
  six-condition comparison tables, and SVG visualization under
  `src/cardiomegaly/evaluation/`.
- Label `1` is the positive class; confusion matrix ordering is
  `[[TN, FP], [FN, TP]]`. ROC-AUC reuses the training validation
  implementation; Average Precision uses the non-interpolated stepwise
  convention as the primary PR-AUC measure. One-class inputs for AUC/AP are
  rejected, and otherwise undefined threshold metrics are represented as
  missing.
- The primary threshold is 0.50. Optional F1 threshold selection accepts only
  validation labels. Prediction records include threshold provenance, source
  image ID and relative path, and TP/TN/FP/FN group; no patient IDs are
  inferred.
- Validation predictions require an explicitly identified validation loader.
  Final test evaluation uses a separate evaluator and requires an explicitly
  authorized frozen experiment, a matching SHA-256 for `best_overall.pth`,
  complete phase/recovery checkpoints and training history, and an explicitly
  identified test loader. It writes a completion marker and refuses repeated
  test evaluation. Trainer and ValidationEngine restrictions remain intact.
- At Milestone 7, scikit-learn was assessed but not added as a pinned or
  mandatory dependency: evaluation used PyTorch and standard-library code and
  did not import it. The optional declaration was removed during the
  Milestone 12 dependency audit because no current code path requires it.
- Validation uses synthetic CPU data only. No pretrained weights were
  downloaded, no research training or real test evaluation was run, and the
  dataset and split manifest were not modified.
- Final validation: `pytest --cov=cardiomegaly --cov-report=term-missing tests
  -q` — **104 passed, 87 subtests passed; 87% overall coverage**. Evaluation
  module statement coverage: authorization **78%**, comparison **92%**, metrics
  **93%**, predictions **79%**, visualization **98%**. `ruff check .`, `ruff
  format --check .`, and `mypy` passed. Pre-commit Ruff hooks passed for all
  changed Python files; `pre-commit validate-config` passed.
- At Milestone 7, scikit-learn was neither installed nor upgraded; the
  Milestone 12 dependency audit subsequently removed its unused optional
  declaration. Evaluation has no scikit-learn or matplotlib runtime
  dependency.

## Milestone 7A: final evaluation provenance and metric hardening

- Added controlled test-dataset construction from the audit report, image
  manifest, and split manifest. Verification checks actual manifest hashes,
  exact test IDs/paths/count, image hashes, partition disjointness, and that
  the dataset factory returns precisely the selected records. The test
  evaluator no longer accepts arbitrary DataLoaders or trusts a mutable
  partition attribute.
- Added a non-overwriting experiment lock. It requires all six completed
  architecture/augmentation conditions and binds audit/image/split manifest
  hashes, effective-config and selected-checkpoint hashes, architecture,
  augmentation, validation ROC-AUC/loss, selected phase/epoch, and completion
  status. Lock verification rechecks those current files and training history.
- Added a separate exact-phrase approval CLI and non-overwriting final-test
  authorization artifact bound to the lock and split hashes. It records
  approval status/time and threshold provenance. This unsigned local workflow
  control is not cryptographic authentication; signing remains a possible
  future extension.
- The final evaluator loads the selected locked checkpoint, checks its
  validation/phase/epoch metadata, freezes every parameter and enters eval
  mode. Output metadata records phase, epoch, validation metrics, architecture,
  augmentation condition, and checkpoint hash. A checkpoint hash identifies
  bytes; a state dictionary alone does not establish trainability settings or
  complete training history.
- Added synthetic metric edge-case and provenance/security coverage, including
  tied and imbalanced scores, missing classes, threshold equality at 0/1,
  non-finite/out-of-range values, empty inputs, manifest/image/list/count
  mismatches, missing or incomplete experiment artifacts, authorization
  mismatches, modified checkpoints, and unfrozen models. No real test image
  was evaluated and no model was trained.
- Final validation: full suite **114 passed, 110 subtests passed; 86% overall
  coverage**. Focused provenance suite: **6 passed, 18 subtests passed**.
  `ruff check .`, `ruff format --check .`, and `mypy` passed. Pre-commit Ruff
  and Ruff-format hooks passed when run on the changed Python files. The
  repository has no tracked files yet, so `pre-commit --all-files` found no
  files; changed files were therefore passed explicitly to pre-commit.
- Evaluation coverage: provenance **76%**, authorization **81%**, metrics
  **93%**, predictions **80%**. The wider suite coverage is **86%**. No
  dependencies were installed or upgraded. The split manifest and source
  images were not changed.
- Decision record: `docs/decisions/004-final-evaluation-provenance.md`.

## Milestone 8: computational efficiency profiling framework

- Added `cardiomegaly.efficiency` APIs for instantiated total/current/phase
  parameter counts, traced Conv2d/Linear MACs, raw and serialized state-dict
  size, full checkpoint size, forward-only latency, machine metadata,
  training-time aggregation, comparison qualification, and CSV/JSON/Markdown/
  PNG outputs. `scripts/profile_efficiency.py` loads all six selected
  checkpoints; it never trains or evaluates a dataset. The complete timed
  benchmark is explicit opt-in via `--run-latency`.
- PyTorch FX (PyTorch 2.6.0) is used without a new dependency. `fvcore`,
  `ptflops`, `thop`, and Matplotlib were not installed in the active `.venv`;
  no packages were installed. FX shape propagation succeeded for all three
  architectures at `(1, 3, 128, 128)`. The explicitly scoped count is 1 MAC =
  2 FLOPs for Conv2d/Linear arithmetic; non-scope operations are listed and
  unknown operations invalidate exact totals.
- Weight bytes distinguish unique raw tensor storage, serialized CPU
  `state_dict`, and complete checkpoint. Latency uses 10 warmups, 100 forward
  repetitions, CPU high-resolution timing or CUDA synchronization, sample
  standard deviation, and linear P95 interpolation.
- Training time reads successful history rows only, validates epoch
  completeness against effective configuration, and compares hardware and
  software signatures before marking results qualified. Missing/incomplete
  measurements remain null; result tables separate three architecture-level
  records from six experiment-level records.
- Updated the central efficiency protocol, shared training environment
  metadata, architecture/methodology/reproducibility/testing documentation,
  and added `docs/decisions/005-efficiency-profiling.md`.
- No experiment checkpoint directories or training histories are currently in
  `results/`. No six-run efficiency report or latency benchmark was generated;
  no real experiment times/checkpoint sizes are invented. The current host
  metadata probe reports Python 3.13.14, PyTorch 2.6.0+cpu, Torchvision
  0.21.0+cpu, CPU AMD64 Family 25 Model 80 Stepping 0, 6 PyTorch CPU threads,
  7,885,889,536 bytes RAM, and no CUDA/GPU. No pretrained weights or dataset
  images were used.
- Final validation: **130 tests passed**, including unit and integration
  coverage; full-suite branch coverage **85%**. Milestone 8 module coverage:
  profiling **88%**, reporting **86%**, training-time aggregation **78%**,
  shared environment metadata **58%**. `ruff check .`, `ruff format --check .`,
  and project `mypy` passed. Both configured pre-commit hooks passed on all
  changed Python files. Pre-commit was run with explicit file paths because
  this repository currently has no tracked files for `--all-files`. CLI
  `--help` passed. No research latency run, training run, test evaluation,
  dependency installation, split-manifest change, image change, or checkpoint
  modification was performed.

### Milestone 8 review corrections

- The Markdown report now explicitly states the Conv2d + Linear arithmetic
  scope, 1 MAC = 2 FLOPs convention, and that scoped FLOPs are not whole-network
  totals. It reports completeness within that specific scope, exact counts
  when complete, partial MACs only when incomplete, unsupported and
  intentionally excluded operators, and the profiling tool/version. The JSON
  and CSV completeness field is now named
  `complete_within_conv2d_linear_scope`.
- Added synthetic arithmetic tests for grouped/depthwise convolutions,
  non-unit stride, dilation, batched Linear, and MAC-to-FLOP conversion;
  incomplete-profile/report preservation checks; and CPU FX smoke tests for
  ResNet18, EfficientNet-B0, and MobileNetV2 using `weights=None`.
- Validation after these corrections: **137 tests passed**, full-suite branch
  coverage **85%** (efficiency profiling **89%**, reporting **87%**).
  `ruff check .`, `ruff format --check .`, project `mypy`, and pre-commit
  Ruff/Ruff-format hooks on changed Python files passed. The focused efficiency
  unit/integration run passed **22 tests with 3 subtests**. No timed research
  benchmark, pretrained-weight download, or data/test-set evaluation was
  performed.

## Milestone 9: explainability infrastructure

- Implemented Grad-CAM target adapters for ResNet18 `layer4.1`
  (`layer4[-1]`), EfficientNet-B0 `features.8`, and MobileNetV2 `features.18`.
  Grad-CAM uses the positive logit for class 1, the negative logit for class 0,
  and defaults to the threshold-0.5 predicted class. It captures spatial
  activations/gradients, computes ReLU Grad-CAM, upsamples to input dimensions,
  max-normalizes to [0, 1], and preserves zero maps as zero. Hooks are always
  removed and model parameter gradients are not accumulated.
- Added raw/normalized NPY maps, deterministic heatmaps, original grayscale
  images, and overlays under `results/gradcam/`; image dimensions are checked
  and source images are never resized or modified.
- Added normalized-coordinate elliptical ROI geometry and binary-mask
  generation. The configured candidate (center 0.5, 0.58; radii 0.32, 0.36;
  128x128; epsilon 1e-8) remains **PROVISIONAL** and is not anatomically
  validated. The seed-42 review workflow samples 40 development images evenly
  across both directory labels, reads only train/validation records, and emits
  contact sheets, a review manifest, and candidate config under
  `results/car/roi_review/`. A distinct `freeze_roi.py --approve` action
  requires the matching candidate manifest, review date, and explicit approval;
  frozen artifacts bind geometry, dimensions, epsilon, review identifiers,
  date, status, and approval state by SHA-256.
- CAR validates normalized finite activations and binary mask dimensions,
  computes the configured activation-energy ratio in float64, handles empty
  maps/masks as zero, and records the ROI hash. Validation-only explainability
  joins prediction records, selected model/checkpoint, Grad-CAM, ROI mask,
  CAR CSV, metadata JSON, and TP/TN/FP/FN summaries. The pipeline rejects
  non-validation partition metadata and provisional ROIs; it cannot emit test
  explanation artifacts.
- Added CPU synthetic unit/integration tests, including architecture target
  shape checks with `weights=None`, hook cleanup, numerical edge cases,
  development-only ROI sampling with nonexistent test-image paths, manual
  freeze controls, and end-to-end validation explanation artifact checks.
- Updated architecture, methodology, reproducibility, data-card, and testing
  documentation.
  Patient overlap is still unknown; attention heatmaps/CAR are not clinical
  localization validation. No real test image was opened for explainability,
  no model was trained, and no pretrained weights were downloaded.
- Generated the development-only review artifacts at
  `results/car/roi_review/candidate_8f542b6a550b/`: 40 images (20 per label),
  review manifest, two contact sheets, and a candidate ROI configuration.
  The selected images are train-partition images; test records were excluded
  before selection and no test-image path was opened. The candidate remains
  **PROVISIONAL** and has not been frozen or approved. Review-manifest
  SHA-256: `DA63F02C8528AD809AFE1C90F03AF31CF9E2472187C51F60220974F925ECBFFE`;
  candidate-configuration file SHA-256:
  `28306FBAB42EE3284C5BDCB1C6CC1EBE26C20FC199D7207E08F87F51A2E15483`.
- Added a second-review comparison workflow that consumes the same verified
  40-image manifest without resampling or modifying it. It compares the
  existing `(0.32, 0.36)` radii with `(0.28, 0.32)` and `(0.24, 0.28)` radius
  options at the same center, creates larger labeled image panels and
  label-separated contact sheets, stores per-candidate provisional configs,
  and reports pixel area, image coverage, centers, radii, and inclusive bounds.
  Rotation, off-centering, and cropping sensitivities are documented as
  qualitative limitations. Candidate choice is not based on predictions or
  CAR; no option is approved or frozen.
- Generated the second review package at
  `results/car/roi_review/candidate_8f542b6a550b/second_review/`, including
  three candidate JSON configurations, 40 individual comparisons, two
  label-separated contact sheets, and JSON/Markdown geometry reports. The
  rasterized area coverages are 35.66%, 27.71%, and 20.69% respectively.
  The original review manifest remains unchanged with SHA-256
  `DA63F02C8528AD809AFE1C90F03AF31CF9E2472187C51F60220974F925ECBFFE`.
- Validation after the second-review changes: full suite **156 passed,
  120 subtests passed**; total branch coverage **85%**. Repository-wide Ruff
  check and formatting passed; Mypy passed for all 49 source files. Pre-commit
  Ruff and formatting hooks passed for all changed source, script, test, and
  documentation files. The comparison CLI help command succeeded.
- Prepared the final human-review package for Narrow Candidate 1 at
  `results/car/roi_review/final_human_review/`, with byte-identical copies of
  the 40-row manifest and provisional candidate configuration, source original
  PNGs, separate overlay copies, 40 side-by-side comparisons, label-separated
  contact sheets, a geometry summary, a human review form, and SHA-256
  verification. Manifest SHA-256 matches the expected
  `DA63F02C8528AD809AFE1C90F03AF31CF9E2472187C51F60220974F925ECBFFE`;
  candidate canonical configuration SHA-256 is
  `536a5a4987b1d02a89a3161748233b21ab68d9f469d501ae96964d924381927d`.
  The 40 source images are all training-partition images (20 per label);
  their before/after hashes and copied-original hashes match. No test images,
  predictions, Grad-CAM maps, or CAR values were accessed or used.
- Added `docs/roi_human_review.md` with review criteria, limitations, and a
  blank human approval section. The candidate remains **PROVISIONAL** with
  `approval_status=false`. No freeze configuration or final-test
  authorization was created. Human review—including reviewer qualifications
  and whether expert review is available—remains pending.
- Final human-review package validation: **158 passed, 120 subtests passed**;
  total branch coverage **84%**. Repository-wide Ruff and formatting passed;
  Mypy passed for all 50 source files; configured pre-commit hooks passed for
  the changed implementation, test, and documentation files. Independent
  package checks found zero source-image or package-artifact hash mismatches.
- No training, final-test evaluation, timed benchmark, pretrained-weight
  download, or test-image access was performed. Human review of the generated
  contact sheets is still required before freezing the ROI. Patient overlap
  remains unknown, and the explainability measures do not establish clinical
  localization validity.

### Milestone 10: statistical analysis framework

- Implemented image-ID-paired test prediction ingestion and validation against
  the existing prediction CSV schema and test-authorization metadata.
- Added 2,000-resample, seed-42 percentile bootstrap intervals for accuracy,
  F1, ROC-AUC, and Average Precision; one-class ROC-AUC/AP draws are explicitly
  counted and reported as undefined rather than silently discarded.
- Added paired DeLong and exact McNemar tests for all three architecture pairs
  in both augmentation conditions. Each test family has six comparisons with
  Bonferroni alpha 0.05/6. Added paired 95% bootstrap AUC and accuracy
  difference intervals using shared case indices.
- Augmentation effects are descriptive only. CAR inference provides the six
  registered no-flip TP/FN and TN/FP contrasts, records the ROI hash, and
  rejects provisional or mismatched ROI configurations. No research CAR
  values were calculated.
- Added `scripts/analyze_statistics.py` and generated explicit `NOT_RUN`
  schemas at `results/statistics/` plus
  `results/reports/statistical_analysis.md`. The summary confirms that no
  research values were generated and reports the 2,000-resample, seed-42
  settings and comparison correction.
- Added 17 synthetic statistical tests, including prediction CSV/metadata,
  CAR CSV, report, and output integrations. No test images, real test
  predictions, or research CAR values were accessed. No model training,
  pretrained-weight downloads, timed benchmarks, or dependencies were added;
  SciPy was not installed.
- Final validation: **175 tests passed, 120 subtests passed**; total branch
  coverage **85%**, with the new statistical analysis module at **86%**.
  Repository Ruff check and formatting passed (95 files); Mypy passed for all
  **52 source files**; both configured pre-commit hooks passed on all changed
  task files.
- The ROI configuration remains **PROVISIONAL** with `approval_status=false`.
  No final test authorization or research statistical analysis was created.

### Milestone 10A: statistical integrity maintenance

- DeLong zero-variance handling now distinguishes equal-AUC degenerate results
  (`DEGENERATE_EQUAL_AUC`, p=1 and explicitly non-informative) from nonzero
  AUC differences with unavailable inference (null statistic and p-values).
  DeLong inference rejects fewer than two observations in either class.
- Statistical analysis now requires the existing Milestone 7A experiment-lock
  and final-test-authorization verification, including the authorization's
  lock-hash linkage. Prediction experiment IDs and checkpoint hashes must
  match the verified lock; a metadata authorization boolean alone is
  insufficient. No authorization logic was duplicated.
- CAR inference now requires exact correspondence to the authorized no-flip
  prediction records: unique and identical image-ID sets, matching true and
  predicted labels, authorized experiment IDs and checkpoint hashes, and the
  same frozen ROI configuration hash. No-flip CAR is explicitly documented
  as the primary planned condition.
- Documentation now identifies the six-comparison correction (three
  architecture pairs × two augmentation conditions, alpha 0.008333) as a
  conservative extension of the original three-comparison methodology.
  Augmentation effect comparisons remain descriptive, and CAR interpretations
  remain non-clinical.
- Added synthetic regression and integration coverage for both DeLong
  degenerate cases, insufficient class counts, CAR alignment, actual
  Milestone 7A lock/authorization verification, rejection of metadata whose
  experiment ID does not match that lock, and rejection of extra or
  unsupported CAR records.
- Final validation: **183 tests passed, 125 subtests passed**; total branch
  coverage **85%**, including **85%** for the statistical analysis module.
  Ruff check and formatting passed (95 files); Mypy passed for all **52 source
  files**; both configured pre-commit hooks passed on the changed task files.
- All validation used synthetic fixtures. No actual test dataset or
  predictions were accessed, no research statistics or CAR values were
  generated, and no training, weight downloads, or ROI freeze occurred.

Milestone 10A maintenance is complete. Milestone 11 visualization and report
automation is described below.

## Milestone 11: publication visualization and automated report

- Extended efficiency reports with ROC-AUC versus parameter count, F1 versus
  measured CPU P95 latency, serialized model size versus measured latency,
  parameter count versus latency, and an explicitly non-dominated
  ROC-AUC/parameter Pareto frontier. Existing training-time comparison remains
  in seconds. Structural parameter counts and measured quantities are labeled
  separately; no composite score is calculated.
- Added statistical figures for bootstrap intervals, paired AUC differences,
  DeLong and McNemar corrected p-values, and CAR group comparisons. Missing
  analyses are visibly marked `NOT_RUN`; CAR remains `BLOCKED` unless a
  persisted ROI is frozen and hash-matched and the records align to the
  authorized prediction artifacts.
- Added validation-only TP/TN/FP/FN Grad-CAM comparison sheets across ResNet18,
  EfficientNet-B0, and MobileNetV2. Each architecture uses its own
  deterministic group example where available; matching image IDs are shared
  when possible, and missing architecture/group examples are labeled.
  Each panel preserves the original image, heatmap, and overlay from existing
  Grad-CAM metadata.
- Added `scripts/generate_research_report.py`, organized output under
  `results/publication/milestone11/`, source-artifact SHA-256 provenance, and
  an automated `reports/final_research_report.md`. Existing output directories
  are not overwritten. Test prediction inputs require the existing
  experiment-lock and explicit final-test-authorization verification.
- No research training, model inference, final-test evaluation, real results,
  or ROI freeze was performed for this milestone. CAR remains an exploratory
  attention proxy; Grad-CAM and CAR do not establish clinical validity.

## Milestone 12: reproducibility and release-readiness preparation

- Corrected current setup, architecture, methodology, model card, experiment
  log, reproducibility, testing, implementation-plan, and status
  documentation. Historical milestone observations remain identified as
  historical where dependency or workflow state changed.
- Audited project dependencies and removed the unused `scikit-learn` research
  extra. Updated CPU CI installation to explicitly provide the matching
  CPython 3.13 CPU versions of NumPy, Pillow, PyTorch, and Torchvision before
  installing the development extra.
- Experiment environment snapshots now record Pillow in addition to Python,
  PyTorch, Torchvision, NumPy, project version, hardware, and Git revision.
  Git worktree cleanliness is recorded separately and unavailable states are
  explicit. Training-time comparisons require matching Pillow versions.
- Verified all local Markdown links in 17 README/documentation files, parsed
  `pyproject.toml` and the CI workflow YAML, confirmed referenced command-line
  scripts exist, and ran `git diff --check`. `pip check` reported no broken
  requirements. The project and core runtime libraries imported successfully.
- Full synthetic test suite: **201 passed** in 74.05 seconds; branch coverage
  was **85%** (5,606 statements and 1,754 branches measured). Ruff lint passed,
  `ruff format --check .` reported 99 files already formatted, mypy passed for
  all 54 source files, and both configured pre-commit hooks passed.
- Repository output audit found no tracked dataset, `data/`, `results/`,
  checkpoint, model, or `.env` artifacts. The pre-existing tracked
  `.vscode/settings.json` contains only the Python environment-manager setting
  and was not changed. No repository LICENSE/COPYING/NOTICE file or package
  license declaration was found; do not infer a grant. Dataset licensing and
  redistribution rights remain unverified.
- This environment was Windows x64 / CPython 3.13.14 with CPU-only PyTorch.
  Python 3.11/3.12 and the configured Ubuntu GitHub Actions workflow were not
  exercised. All tests used synthetic fixtures and temporary directories.
  No research training, real dataset access, final-test access/evaluation,
  ROI freeze, or research-result generation occurred. No commit was created.
