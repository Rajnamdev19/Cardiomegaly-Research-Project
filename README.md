# Resource-Efficient Cardiomegaly Detection Research

This repository implements a controlled research pipeline for comparing
ResNet18, EfficientNet-B0, and MobileNetV2 on binary cardiomegaly
classification from chest X-rays. The protocol evaluates diagnostic
performance, computational efficiency, and explainability separately; it does
not combine them into a composite score. Research training and the frozen
Stage 13 test evaluation are complete. Stage 14, Research Paper Preparation,
is in progress; see [`RESEARCH_LOG.md`](RESEARCH_LOG.md) for the authoritative
14-stage status and evidence links.

**Research software only. Not for clinical use or diagnosis.**

## Current research status

Stages 1–13 are complete; Stage 14 is in progress. ResNet18 without horizontal
flip is the approved primary model, and EfficientNet-B0 without horizontal
flip is the approved secondary model. Stage 13 evaluated all six frozen
conditions; its report and provenance are linked from [`RESEARCH_LOG.md`](RESEARCH_LOG.md).
Patient-level independence remains unknown. Dataset identity and label
provenance are uncertain, and external and clinical validation have not been
performed. See [`PROJECT_MASTER_REFERENCE.md`](PROJECT_MASTER_REFERENCE.md)
for the documentation hierarchy. Engineering milestone notes in
[`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) are historical records, not
the current research-stage ledger.

## Dataset

The local dataset was audited at `cardiomegaly_set/cardiomegaly_set/`; keep
the raw data immutable and out of version control. The dataset source
specified by the protocol is
[Zenodo record 17937122](https://doi.org/10.5281/zenodo.17937122). The audit
found 5,552 valid 128 x 128 grayscale PNGs and no exact duplicates. The operational input mapping is `true` → positive and `false` → negative,
based on reported external-publication context. This does not establish that
the negative class is clinically normal. Archive identity, label provenance,
license, and patient-level split integrity remain uncertain. See
[`docs/data_card.md`](docs/data_card.md).

## Setup

Python 3.11 or newer is declared. The pinned environment below is specifically
for Windows x64 / CPython 3.13 and CPU-only PyTorch. Create and activate a
virtual environment, install the recorded dependencies, then install the
project editable:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-cpu-py313.txt
python -m pip install -e .
python -m pip check
```

The pinned requirements file records the tested Windows CPU stack and its
transitive packages; it is not a cross-platform lock. On another platform,
install the project with `.[research,dev]` and select a PyTorch build
compatible with the hardware. The dataset audit itself uses only the Python
standard library. Setup does not download pretrained model weights.

## Architecture and configuration

The installable `src/cardiomegaly/` package separates data processing, models,
training, evaluation and authorization, efficiency profiling, explainability,
statistics, and report assembly. See
[`docs/architecture.md`](docs/architecture.md) for module responsibilities
and data flow, and [`docs/methodology.md`](docs/methodology.md) for the
implemented protocol and unresolved decisions.

The protocol snapshot is [`configs/experiment.toml`](configs/experiment.toml).
Seed 42 is an implementation choice, not a protocol-specified value. Paths
are relative to that configuration file. Do not silently change parameters or
resolve open methodological decisions using test results.

## Experimental workflow

The fixed research roadmap and its completion status are tracked in
[`RESEARCH_LOG.md`](RESEARCH_LOG.md); engineering milestones are listed in
[`docs/implementation_plan.md`](docs/implementation_plan.md). Patient overlap
remains unknown, so no patient-level independence claim is justified. The
Stage 13 evaluation is complete and must not be rerun or changed; its frozen
results and provenance are preserved and linked from the research log.

No standalone training command is provided; training is exposed through the
Python API. The following dataset audit is read-only and writes new reports
and manifests under `results/`:

```powershell
.\.venv\Scripts\python.exe scripts\audit_dataset.py
```

The split verification workflow is:

```powershell
.\.venv\Scripts\python.exe scripts\verify_splits.py
```

It uses exact NIH filename matching only, preserves the supplied test
partition when mapping is incomplete, and does not infer patient IDs from
numeric filenames. Existing artifacts are not overwritten.

## Available command-line tools

Commands use repository-root paths and require the relevant local inputs:

| Script | Purpose |
|---|---|
| `scripts\audit_dataset.py` | Read-only image integrity audit and manifest. |
| `scripts\verify_splits.py` | Patient-mapping investigation and split-manifest workflow. |
| `scripts\visualize_preprocessing.py` | Inspect preprocessing on development data. |
| `scripts\profile_efficiency.py` | Summarize existing checkpoints; timed latency is opt-in. |
| `scripts\prepare_roi_review.py` | Prepare development-only provisional ROI review artifacts. |
| `scripts\prepare_final_roi_human_review.py` | Assemble a human review package; does not approve the ROI. |
| `scripts\compare_roi_candidates.py` | Compare provisional ROI geometry on the fixed review manifest. |
| `scripts\freeze_roi.py` | Explicit human approval workflow; do not run without review. |
| `scripts\explain_predictions.py` | Generate validation-only Grad-CAM/CAR artifacts under existing gates. |
| `scripts\analyze_statistics.py` | Emit `NOT_RUN` templates or analyze explicitly authorized predictions. |
| `scripts\create_experiment_lock.py` | Lock completed run artifacts; requires all six conditions. |
| `scripts\authorize_final_test.py` | Record explicit final-test authorization; does not evaluate. |
| `scripts\generate_research_report.py` | Assemble figures, provenance, and a report from existing artifacts. |

For report usage and integrity gates, see
[`docs/reproducibility.md`](docs/reproducibility.md).

## Testing and quality checks

In the pinned environment:

```powershell
ruff check .
ruff format --check .
mypy
pytest --cov=cardiomegaly --cov-branch --cov-report=term-missing:skip-covered
pre-commit run --all-files
```

Tests use synthetic data and temporary files; CI is CPU-only and must not
require local dataset contents or pretrained weights. See
[`docs/testing_strategy.md`](docs/testing_strategy.md).

## Limitations and citation

Patient IDs could not be recovered; patient overlap is **UNKNOWN**. Dataset
license and redistribution terms are unverified, so do not redistribute
dataset images or derived data without permission. The ROI remains provisional;
CAR is blocked until the documented human approval and authorization
requirements are satisfied. Neither Grad-CAM nor CAR establishes clinical
validity.

Dataset source: [Zenodo, DOI 10.5281/zenodo.17937122](https://doi.org/10.5281/zenodo.17937122).
The label-mapping corroboration cited by the project is Guo (2026), listed in
[`docs/references.md`](docs/references.md); it does not independently establish
this local archive's identity. Verify license and citation requirements before
redistribution.
