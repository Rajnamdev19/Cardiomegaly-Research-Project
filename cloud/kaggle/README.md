# Private Kaggle deployment package

This directory prepares the existing research implementation for a private
Kaggle GPU environment. It does not upload data, run training, or authorize
final-test evaluation.

## Private upload bundles

`private_upload/` is generated locally and excluded from Git. It contains:

- `source_package/`: the existing `src/`, experiment configuration, scripts,
  project metadata, dependency reference, and source checksums.
- `development_dataset/`: the supplied training images, their existing
  train/validation assignments, and integrity/audit metadata.
- `pretrained_weights/`: the three verified official Torchvision checkpoints.
- `held_out_test/`: the supplied test images and their metadata, kept separate.

Refresh the source bundle from the active checkout with
`python scripts/refresh_kaggle_source_package.py`. The refresh copies only the
77 manifest-listed files, regenerates their size/SHA-256 records, and rejects
missing inputs or an invalid exact inventory. It excludes `__pycache__/`,
`*.pyc`, and `*.pyo`; the notebook independently enforces the exact 78-file
inventory (77 listed files plus `source_manifest.json`) and rejects extra
files or directories.

Training checkpoints save only the configured training device's CUDA RNG state
and identify that device by its index, model name, and compute capability.
Resume requires the same device type and a compatible CUDA GPU; legacy
checkpoints with ambiguous CUDA RNG lists and CPU/CUDA cross-device resumes
are rejected rather than silently substituting RNG state.

Create separate **private** Kaggle Datasets for the source package, development
data, and weights. Create a separate private dataset for `held_out_test/` only
if/when a later, separately authorized final-test workflow requires it. Do not
attach that dataset to this training notebook. Keep the notebook itself private.
Never add Kaggle credentials or tokens to these bundles.

The split manifest preserves the original image-level assignments. The
development bundle contains only images originally in the supplied training
partition; validation membership is selected through `final_partition` in the
unchanged manifest. The test bundle contains the original supplied test
images. Patient identifiers are absent in the source split manifest; patient
overlap remains UNKNOWN.

## Notebook setup

Open `cardiomegaly_research.ipynb` as a private Kaggle Notebook, enable a GPU,
and attach only the private source, development-data, and weight datasets.
Update the three input-root constants in the notebook to the actual Kaggle
input mount paths. The notebook intentionally contains no test dataset path.
It checks CUDA, source/data/weight hashes, exact protocol settings, and data
partition boundaries before allowing a run.

`RUN_EXPERIMENT` defaults to `False`. Select one architecture and one
horizontal-flip condition, review the verified readiness output, and change
the flag only when separately authorized to train. Each execution handles
only that one condition. Results, recovery checkpoints, and per-experiment export archives are written
under `/kaggle/working/results/`.

The notebook copies the verified checkpoints into a private working Torch
cache and does not install dependencies or download weights. Its dependency
check validates supported Python/library floors, NumPy's major version, and
known matched PyTorch/Torchvision pairs. The verified Kaggle runtime is Python
3.13.16, NumPy 2.1.3, Pillow 13.0.0, PyTorch 2.11.0+cu130, Torchvision
0.26.0+cu130, and CUDA 13.0. Exact runtime versions and GPU metadata are
recorded in experiment provenance. Do not replace Kaggle's CUDA-enabled
PyTorch stack or silently change the research configuration.

The package records provenance, not permission to redistribute. Dataset
licensing and redistribution rights remain unverified. Keep all datasets and
the notebook private, and do not claim patient-level independence or clinical
validity.
