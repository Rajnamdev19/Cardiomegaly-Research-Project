# Appendix F. Software Module, Script and Test Catalog

## F.1 Package modules

| Package area | Files | Responsibility |
|---|---|---|
| Package entry points | `src/cardiomegaly/__init__.py`, `environment.py`, `research_report.py` | Package metadata/environment capture and aggregation of already-produced research evidence |
| Data (8) | `data/__init__.py`, `audit.py`, `configuration.py`, `dataset.py`, `discovery.py`, `patient_mapping.py`, `preprocessing.py`, `splitting.py` | File discovery, PNG integrity, configuration, manifest-backed datasets, identifier mapping, transforms and split checks |
| Models (9) | `models/__init__.py`, `base.py`, `configuration.py`, `efficientnet.py`, `factory.py`, `information.py`, `mobilenet.py`, `resnet18.py`, `trainability.py` | Torchvision model construction, one-logit heads, model metadata, phase freezing and frozen BatchNorm handling |
| Training (10) | `training/__init__.py`, `checkpoint.py`, `configuration.py`, `logging.py`, `loss.py`, `optimizer.py`, `reproducibility.py`, `scheduler.py`, `trainer.py`, `validation.py` | Config validation, two-phase training, loss/optimizer/scheduler, validation selection, seeding, run history, checkpoints and resume |
| Evaluation (7) | `evaluation/__init__.py`, `authorization.py`, `comparison.py`, `metrics.py`, `predictions.py`, `provenance.py`, `visualization.py` | Metrics, prediction records, aggregate comparisons, figures, test lock/authorization and provenance checks |
| Statistics (3) | `statistics/__init__.py`, `analysis.py`, `visualization.py` | Paired bootstrap, DeLong, McNemar, multiplicity, gated CAR comparisons and statistical visualizations |
| Explainability (10) | `explainability/__init__.py`, `car.py`, `error_analysis.py`, `gradcam.py`, `pipeline.py`, `roi.py`, `roi_comparison.py`, `roi_human_review.py`, `roi_review.py`, `visualization.py` | Development-only review, Grad-CAM/CAR, ROI handling and error/visualization workflows |
| Efficiency (4) | `efficiency/__init__.py`, `profiling.py`, `reporting.py`, `training_time.py` | Structural model counts, runtime measurements and recorded training-time summaries |

## F.2 Scripts (17)

| Script | Purpose and boundary |
|---|---|
| `scripts/analyze_stage13_corrected_predictions.py` | Offline analysis of accepted corrected Stage 13 exports; no inference |
| `scripts/analyze_statistics.py` | Paired statistical outputs or explicit NOT_RUN templates; authorization/input gated |
| `scripts/audit_dataset.py` | Read-only dataset audit; creates new reports/manifests |
| `scripts/authorize_final_test.py` | Records explicit local final-test authorization; does not evaluate |
| `scripts/compare_roi_candidates.py` | Development-only visual geometry comparison; does not approve ROI |
| `scripts/create_experiment_lock.py` | Binds six runs to manifest/config/checkpoint evidence |
| `scripts/explain_predictions.py` | Development/validation-only Grad-CAM/CAR with ROI gates |
| `scripts/freeze_roi.py` | Explicit human approval workflow; must not be run without review |
| `scripts/generate_research_report.py` | Assembles existing provenance-checked figures/reports; no inference |
| `scripts/generate_stage14_explainability_review.py` | Generates a bounded validation-only Grad-CAM visual review from hash-verified frozen checkpoints; checks against archived predictions, without rerunning classification evaluation or CAR |
| `scripts/prepare_final_roi_human_review.py` | Prepares human-review package; does not approve ROI |
| `scripts/prepare_roi_review.py` | Prepares development-only provisional ROI sheets |
| `scripts/profile_efficiency.py` | Profiles existing checkpoint artifacts; latency opt-in |
| `scripts/refresh_kaggle_source_package.py` | Refreshes/checks private source package and manifest |
| `scripts/run_authorized_stage13_evaluation.py` | Authorization-gated Stage 13 inference runner; completed once |
| `scripts/verify_splits.py` | Investigates metadata mapping and verifies split manifests |
| `scripts/visualize_preprocessing.py` | Creates preprocessing/augmentation illustration |

## F.3 Tests

There are 16 unit modules and 8 integration modules; all are listed in `tests/unit/` and `tests/integration/`. Unit coverage includes configurations, data/audit, mapping/splitting, preprocessing, models, training, evaluation, statistics, explainability, efficiency, reporting, and Kaggle source package validation. Integration tests exercise data/model/training/evaluation/provenance/explainability/statistics/efficiency pipelines with synthetic fixtures.

The test strategy states that tests do not require local research images, pretrained weights, or the real test partition. Historical test outcomes are recorded in `docs/PROJECT_STATUS.md`; no tests were run for this report.

## F.4 Configuration and continuous integration

- `configs/experiment.toml`: protocol and implementation parameters.
- `pyproject.toml`: packaging, optional dependencies, Ruff, pytest and mypy settings.
- `.pre-commit-config.yaml`: local hooks.
- `.github/workflows/ci.yml`: CPU-oriented CI checks; historical documentation notes it was configured but not executed during one review.
- `requirements-cpu-py313.txt`: Windows CPU environment lock, distinct from Kaggle GPU runtime.
