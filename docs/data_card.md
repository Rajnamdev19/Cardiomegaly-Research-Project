# Data card

## Provenance and intended use

The research protocol names Zenodo record 17937122
(DOI 10.5281/zenodo.17937122) and NIH ChestX-ray14 as the original source.
This local audit did not independently verify the source, license, labels, or
redistribution terms. No data was downloaded or redistributed.
The externally reported correspondence to Guo (2026) is documented in
[`references.md`](references.md); it is corroborative, not independent
verification of this local archive's identity or provenance.

The dataset is intended for a controlled research comparison only. It is not
validated for clinical diagnosis, triage, or patient-care decisions.

## Local dataset structure

The audited directory is `cardiomegaly_set/cardiomegaly_set/`:

```text
train/
  false/
  true/
test/
  false/
  true/
```

Folder names are recorded literally. An external 2026 publication was
reported to describe matching class counts and `true` as cardiomegaly and
`false` as normal; this supports the operational mapping but does not
independently verify that the local archive is the same dataset. The
publication citation was not supplied, and class semantics remain
unverified against the archive itself.

| Partition | `false` folder | `true` folder | Total |
|---|---:|---:|---:|
| train | 2,219 | 2,219 | 4,438 |
| test | 557 | 557 | 1,114 |
| Total | 2,776 | 2,776 | 5,552 |

These counts match the research protocol's expected image and partition
counts. The folder balance does not independently confirm labels or the
clinical meaning of the classes.

## Integrity and image checks

The read-only audit inspected 5,552 files. All were PNG files; all decoded
successfully as 128 x 128, 8-bit grayscale, non-interlaced images. PNG chunk
CRCs and compressed image data were validated. No corrupt, unsupported,
wrong-sized, constant-intensity, or non-image files were found. No archives,
sidecars, or symlinks were found in the dataset directory.

The total image data size is 63,759,806 bytes (approximately 60.8 MiB);
individual PNG files range from 4,758 to 14,436 bytes.

There were no duplicate files by SHA-256 and no exact pixel duplicates after
decoding, including across train and test. Near-duplicate image content was
not evaluated.

All 5,552 files have numeric stems such as `1.png`. None matched the standard
NIH `########_###.png` filename pattern. No `Data_Entry_2017.csv` was found in
the dataset tree or workspace filename search. The numeric names alone do not
establish patient identity.

## Split integrity and limitations

The structural train/test counts were verified, but patient IDs could not be
established from available filenames/metadata. **Patient overlap is unknown**;
the supplied split must not be described as patient-disjoint. Cross-partition
duplicate-content checks found no exact duplicates, but this does not prove
patient independence.

Milestone 3 searched the project and dataset tree for `Data_Entry_2017.csv`,
`Data_Entry_2017_v2020.csv`, `BBox_List_2017.csv`, `train_val_list.txt`,
`test_list.txt`, other CSV/JSON/text mapping files, README files, and
archives. No independent NIH metadata or source mapping file was present.
The existing generated Milestone 2 `image_manifest.csv` was inspected; all
5,552 values in its `patient_id_candidate` and `image_index_candidate`
columns are blank. The only JSON candidate was `.vscode/settings.json`, which
did not contain image/patient mapping fields. The project README is
documentation, not a dataset provenance manifest.

All 5,552 derivative filenames have numeric stems (`1.png`, etc.); none match
the NIH `########_###.png` pattern. Exact normalized filename matching
therefore mapped 0 of 5,552 images. No IDs were assigned by numeric position
or directory order. Original NIH images and a suitable local image index were
not available, so image-based mapping was not attempted and no full NIH
download was made.

The supplied train/test partitions are preserved. Because patient mapping
coverage is incomplete (zero), patient overlap status is **UNKNOWN**, with 0
mapped train/test images and 5,552 unmapped images. Unique patient counts and
patient overlap cannot be determined; patient-level generalization is not
verified.

Following the protocol's unknown-mapping case, validation was stratified by
the literal directory names within supplied training data only, using the
configured seed 42. The resulting image-level split has train 3,994 (1,997
per folder), validation 444 (222 per folder; 10.0045% of supplied training),
and the original test 1,114 (557 per folder) unchanged. Seed 42 is frozen as
an implementation choice; it was not specified by the research protocol.

Image pixel values, labels, provenance, source license, and clinical
representativeness have not been independently validated.

For model input labels, the configuration maps `true` to positive (1) and
`false` to negative (0), based on that user-reported publication. The source
and limitation are recorded in `configs/experiment.toml`; this label mapping
must not be treated as independent dataset-identity or clinical validation.

## Explainability ROI status

The configured elliptical cardiac ROI is a provisional development aid only.
Its candidate center and radii are explicitly stored in
`configs/experiment.toml`; they are not derived from test images and have not
been anatomically validated. The review workflow samples only train and
validation records, stratified across the two literal directory labels, and
creates human-inspection contact sheets without modifying source images. A
separate manual approval is required to freeze the ROI, recording reviewed
image IDs, review date, and configuration hash. Test images are prohibited
from ROI sampling, review, and configuration changes.

Grad-CAM and Cardiac Attention Ratio are exploratory attention measures, not
evidence of clinical correctness or validated localization. Patient overlap
remains unknown; image-level explanations do not establish patient-level
independence.

## Audit artifacts

The full per-image audit manifest (including relative path, SHA-256,
decoded-pixel hash, dimensions, and intensity summary) and JSON report are
under `results/data_audit/`. The split manifest is at
`data/manifests/split_manifest.csv`; its JSON and Markdown decision reports are
under `results/reports/`. These paths are ignored by Git because they contain
dataset-derived metadata. The reports do not copy image data.

Final artifact checksums:

- `audit_report.json`: `d2324ece375312cec2c6966c6ddb2c322b763753bdb893474cdfddaa55a6d805`
- `image_manifest.csv`: `06d27664abba6e1de274851deca9b263cf5836aecca434f112205607dd70d7d8`
