# Resource-Efficient Cardiomegaly Detection Research

This repository is being developed for a controlled comparison of ResNet18,
EfficientNet-B0, and MobileNetV2 on binary cardiomegaly classification from
chest X-rays. The planned study evaluates diagnostic performance,
computational efficiency, and explainability separately; it does not combine
them into a composite score.

**Research software only. Not for clinical use or diagnosis.**

## Current status

Milestones 0–11 are implemented; review is pending. Patient-level overlap
remains unknown and the split unit is image; no models have been trained.
See
[`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md).

## Dataset

The expected local dataset location is `cardiomegaly_set/`. Keep the raw data
immutable and out of version control. The dataset source specified by the
study protocol is [Zenodo record 17937122](https://zenodo.org/records/17937122).
The local audit confirmed 5,552 valid 128 x 128 grayscale PNGs and no exact
duplicates. The input mapping is `true` → positive and `false` → negative,
based on user-reported external publication context; archive identity and
patient-level split integrity remain unverified. See
[`docs/data_card.md`](docs/data_card.md).

## Setup

Python 3.11 or newer is required. Create and activate a virtual environment,
then install the project and development tools:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

The `research` extra declares the libraries needed by later pipeline
milestones. PyTorch installation can depend on the target hardware; choose an
appropriate supported build before installing `.[research]`. The dataset
audit uses only the Python standard library; model weights are not downloaded
by setup or audit commands.

## Configuration and workflow

The protocol snapshot is
[`configs/experiment.toml`](configs/experiment.toml). Seed 42 is frozen as an
implementation choice. Resolve the remaining documented protocol ambiguities
before training. Paths in the file are relative to the configuration file.

Milestones are ordered and tracked in
[`docs/implementation_plan.md`](docs/implementation_plan.md). Do not train or
select models using test-set results. Dataset auditing and split verification
must precede model implementation and training.

Run the read-only dataset audit from the repository root with:

```powershell
.\.venv\Scripts\python.exe scripts\audit_dataset.py
```

The script reads the dataset path and expected counts from the experiment TOML
and writes a timestamped report plus per-image CSV manifest under `results/`.
Use `--dataset-root` to override the configured dataset directory, `--config`
to select another TOML config, or `--output-dir` to choose a new output
directory. Existing output directories are never overwritten.

After the dataset audit, create the patient-mapping decision and split
artifacts with:

```powershell
.\.venv\Scripts\python.exe scripts\verify_splits.py
```

This uses exact NIH filename matching only and writes a CSV manifest under
`data/manifests/` and JSON/Markdown reports under `results/reports/`. It
preserves the original test set if mapping is incomplete and does not infer
patient IDs from numeric filenames. Output paths can be overridden with the
CLI options; existing artifacts are not overwritten.

## Publication reporting

Generate a report template and `NOT_RUN`/`BLOCKED` status figures without
accessing model or test data:

```powershell
.\.venv\Scripts\python.exe scripts\generate_research_report.py `
  --output-dir results\publication\milestone11
```

The output includes diagnostic, efficiency, explainability, and statistical
figure directories, tables, SHA-256 provenance, and
`reports\final_research_report.md`. Existing output directories containing
files are rejected. Optional prediction inputs are accepted only as all six
existing architecture/augmentation exports and require the experiment lock and
explicit final-test authorization. Grad-CAM inputs must be validation
artifacts. CAR stays blocked while the configured ROI is provisional; enabling
CAR requires a persisted, human-approved frozen ROI and exact alignment with
authorized predictions. See [`docs/reproducibility.md`](docs/reproducibility.md)
for complete usage and integrity constraints.

## Checks

After installing the development extra, run:

```powershell
ruff check .
ruff format --check .
mypy
pytest --cov=cardiomegaly --cov-report=term-missing
```

Test strategy and marker definitions are in
[`docs/testing_strategy.md`](docs/testing_strategy.md). CI runs on CPU and does
not require the local dataset.

## Citation

Dataset source: [Zenodo, DOI 10.5281/zenodo.17937122](https://doi.org/10.5281/zenodo.17937122).
Verify the dataset's license and citation requirements before redistributing
any data or derived artifacts.
