# Complete Project Structure Audit

Read-only repository inventory prepared for Stage 14 planning. The root is
`D:\DSN_Project`. No image content or checkpoint payload was opened or loaded.
Counts below describe filesystem entries at audit time; ignored/generated
outputs are mutable and may change.

## Repository state

- Branch: `master`.
- HEAD: `de9109d4ff6e57c69f0b67e13ec75183b2ce43b5`
  (`Finalize Kaggle deployment and CUDA checkpoint recovery`, 2026-11-04).
- Recent history: `862b348` (reproducibility/release preparation),
  `c98c5c1` (publication reporting/visualizations), and `14e632d` (initial
  research pipeline through milestone 10).
- 111 tracked files. The worktree was already dirty before this documentation
  task: seven modified tracked files and ten untracked path groups, including
  experiment exports and prior Stage 13 scripts/results. See
  `git status --short`; those changes are not attributed to this audit.
- Untracked research documentation includes `MODEL_SELECTION_DECISION.md`,
  `RESEARCH_LOG.md`, and `docs/validation_statistical_analysis_plan.md`.
- Ignored/generated areas include `.venv/`, Python/test/linter caches,
  `.coverage`, `cardiomegaly_set/`, `data/`, `results/`, Kaggle private
  uploads, export ZIPs, staged compatibility tools, and Python bytecode.
  Their presence is not equivalent to tracked or archival provenance.

## Directory map

| Directory | Purpose and observed contents |
|---|---|
| `.github/workflows/` | CI automation. |
| `.vscode/` | Workspace/editor settings. |
| `cardiomegaly_set/cardiomegaly_set/{train,test}/{false,true}/` | Ignored local dataset tree; documented 5,552 PNG files. Image contents were not accessed in this audit. |
| `cloud/kaggle/` | Kaggle deployment notebook, package builder, private upload bundles, experiment exports, and validation staging/backups. |
| `cloud/kaggle/private_upload/source_package/` | 77-file training source snapshot plus `source_manifest.json`. |
| `cloud/kaggle/private_upload/development_dataset/` | Private training-image package and metadata; not read as image content here. |
| `cloud/kaggle/private_upload/held_out_test/` | Separate held-out package and metadata; test image contents were not accessed. |
| `cloud/kaggle/private_upload/pretrained_weights/` | Three pretrained model weight files and manifest. |
| `cloud/kaggle/experiment_exports/` | Six original experiment ZIPs, duplicate checkpoint archive copies, consolidated analysis ZIP, summaries, histories, plots, and builder. These files are untracked/ignored locally. |
| `cloud/kaggle/validation_compatibility_staging/` | Validation-specific helpers, compatibility/inference/metrics/calibration/error/statistical runners, README, and hash list. |
| `cloud/kaggle/validation_outputs/backups/` | Five original validation backup ZIPs and the newly verified Stage 13 backup ZIP. |
| `configs/` | Central experiment protocol snapshot, `experiment.toml`. |
| `data/manifests/` | Ignored split manifest. |
| `docs/` | Data card, methodology, architecture, model/reproducibility/testing docs, project status, decisions, statistical plan, and stage log. |
| `docs/decisions/` | Configuration, patient identity/split, training-engine, final-evaluation provenance, and efficiency decisions. |
| `docs/manuscript_preparation/` | This audit's ten new manuscript-reference documents. |
| `results/data_audit/milestone2-final/` | Ignored dataset audit JSON and image-integrity manifest. |
| `results/reports/` | Split and statistical report outputs/templates. |
| `results/stage13_experiment_runs/<experiment_id>/` | Six staged experiments: configs, summaries, histories, provenance, checkpoint files, inference metadata/completion markers. Checkpoint contents were not loaded. |
| `results/stage13_independent_test_evaluation/` | Preserved first inference attempt: six CSVs and six sidecars. |
| `results/stage13_independent_test_evaluation_attempt_02/` | Offline-corrected CSVs, six sidecars, validation report, and inventory. |
| `results/stage13_independent_test_evaluation_analysis/` | Final metrics, calibration, statistical outputs, plots, report, metadata, and inventory. |
| `results/car/roi_review/` | Human-review candidate manifests and derived review/geometry artifacts; ROI status remains provisional. Image contents were not examined. |
| `results/figures/`, `results/statistics/` | Generated figures and analysis templates/summaries. |
| `scripts/` | Audit/split, lock/authorization, evaluation, statistics, explainability, profiling, and report entry points. |
| `src/cardiomegaly/data/` | Discovery, audit, patient mapping, splitting, preprocessing, configuration, and manifest-backed dataset. |
| `src/cardiomegaly/models/` | Three Torchvision model definitions, factory, metadata, and phase trainability. |
| `src/cardiomegaly/training/` | Trainer, config, optimizer/loss/scheduler, validation, RNG reproducibility, logging, and checkpoints. |
| `src/cardiomegaly/evaluation/` | Metrics, predictions, provenance/lock verification, authorization, comparisons, and visualization. |
| `src/cardiomegaly/statistics/` | Bootstrap, paired comparisons, CAR statistics, and output writers. |
| `src/cardiomegaly/explainability/` | Grad-CAM, provisional/frozen ROI, CAR, review and error analysis. |
| `src/cardiomegaly/efficiency/`, `visualization/` | Efficiency measurements/reporting and reusable figures. |
| `tests/unit/`, `tests/integration/` | 16 unit-test modules and eight integration-test modules (24 tracked test files). |

Filesystem inspection counted 11,677 files excluding `.git`, `.venv`, and
common Python caches. Among them were 5,552 ignored local dataset images,
27 `.pth` files (three base weights plus 24 staged experiment checkpoints),
and 21 ZIP archives. These are counts only; image and checkpoint payloads were
not read. `results/` had 300 files at inventory time.

## Manuscript-critical file catalogue

### Research definition and provenance

- `README.md`, `docs/PROJECT_STATUS.md`, `docs/data_card.md`,
  `docs/methodology.md`, `docs/architecture.md`,
  `docs/reproducibility.md`, `docs/model_card.md`,
  `docs/references.md`, `docs/experiment_log.md`.
- `docs/decisions/001-configuration-format.md` through
  `docs/decisions/005-efficiency-profiling.md`.
- `configs/experiment.toml`, `MODEL_SELECTION_DECISION.md`,
  `RESEARCH_LOG.md`, `docs/validation_statistical_analysis_plan.md`.

### Code and tests

- Data: `src/cardiomegaly/data/{audit,configuration,dataset,discovery,patient_mapping,preprocessing,splitting}.py`.
- Models: `src/cardiomegaly/models/` (factory, three architectures, phase
  trainability, configuration and model information).
- Training: `src/cardiomegaly/training/` (trainer, checkpoint, validation,
  loss, optimizer, scheduler, RNG, logging/configuration).
- Evaluation/statistics: `src/cardiomegaly/evaluation/`,
  `src/cardiomegaly/statistics/`.
- Entry points: `scripts/audit_dataset.py`, `verify_splits.py`,
  `create_experiment_lock.py`, `authorize_final_test.py`,
  `run_authorized_stage13_evaluation.py`,
  `analyze_stage13_corrected_predictions.py`, `analyze_statistics.py`,
  `generate_research_report.py`.
- Tests: `tests/unit/` and `tests/integration/`; the most relevant are data
  pipeline, patient split, training engine, model, evaluation provenance,
  evaluation pipeline, and statistics tests.

### Results and primary records

- Audit and split: `results/data_audit/milestone2-final/`,
  `data/manifests/split_manifest.csv`.
- Training source and archives: `cloud/kaggle/private_upload/source_package/`,
  `cloud/kaggle/experiment_exports/`, `results/stage13_experiment_runs/`.
- Validation reports/backups: `cloud/kaggle/validation_outputs/backups/`.
- Stage 13: the three distinct directories named
  `stage13_independent_test_evaluation`,
  `stage13_independent_test_evaluation_attempt_02`, and
  `stage13_independent_test_evaluation_analysis` under `results/`.
- Frozen controls: `results/experiment_lock.json`,
  `results/final_test_authorization.json`,
  `MODEL_SELECTION_DECISION.md`.

## Scope and known stale descriptions

The root `README.md`, `docs/PROJECT_STATUS.md`, `docs/model_card.md`,
`docs/experiment_log.md`, `MODEL_SELECTION_DECISION.md`, and parts of
`docs/methodology.md` include pre-experiment status text (for example, no
research training or Stage 13 not started). The current user-approved stage
record is `RESEARCH_LOG.md`: Stages 1–13 complete and Stage 14 not started.
Do not treat historical status paragraphs as current execution evidence.
The model-selection decision also says detailed report copies/backups were
unverified and Stage 13 not started; this is superseded by later verified
artifacts and the research log, but has not been edited.

No manuscript prose should claim patient-level independence, clinical
validity, or verified source-dataset identity. Specific unresolved items are
listed in `06_scientific_findings_and_limitations.md`.
