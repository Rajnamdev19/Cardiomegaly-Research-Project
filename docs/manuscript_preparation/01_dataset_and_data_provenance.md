# Dataset and Data Provenance

## Source attribution and identity

The project protocol names Zenodo record 17937122
(DOI `10.5281/zenodo.17937122`) and NIH ChestX-ray14 as the purported source.
The project says a 2026 external publication corroborates `true` =
cardiomegaly and `false` = normal and matching class counts, but the
publication citation was not supplied. Neither the local archive identity,
clinical label semantics, license nor redistribution rights was independently
verified. See [`../data_card.md`](../data_card.md), `README.md`, and
`configs/experiment.toml`.

## Local organization and documented audit

The local tree is `cardiomegaly_set/cardiomegaly_set/{train,test}/{false,true}/`.
The documented audit describes 5,552 PNGs, each 128 x 128, 8-bit grayscale.
It reports successful decoding, PNG CRC/compressed-data checks, no corrupt,
unsupported, wrong-size or non-image entries, no SHA-256 duplicate files,
and no exact decoded-pixel duplicates. Near-duplicates were not evaluated.
This manuscript-preparation audit did not open, display, decode, or copy image
contents; these observations are from the existing audit artifacts and
documentation.

| Supplied partition/class folder | Count |
|---|---:|
| train/false | 2,219 |
| train/true | 2,219 |
| test/false | 557 |
| test/true | 557 |
| Total | 5,552 |

The binary loader maps directory `true` to label 1 (positive) and `false` to
label 0 (negative). This is an operational convention supported by reported
external context, not independent validation of archive identity or labels.
The held-out test partition therefore contains 557 positive and 557 negative
images. This observed class distribution is balanced, but real-world
prevalence is unknown. Precision, Average Precision, F1, accuracy, and
probability-calibration metrics must be interpreted in the context of this
balanced sample and must not be presented as expected real-world clinical
performance.

## Patient identity and split

Manifest: [`../../data/manifests/split_manifest.csv`](../../data/manifests/split_manifest.csv).

- SHA-256: `12f2eca66411719680e6da0659a36e45e9def46cdf9e683e3d0f3e7cc70fb59a`.
- 5,552 unique image IDs and relative paths; 3,994 train, 444 validation,
  1,114 held-out test.
- Each final partition is balanced by literal directory label: train 1,997
  per class, validation 222 per class, test 557 per class.
- Every record is marked `split_unit=IMAGE`, `mapping_status=UNMATCHED`;
  available patient-ID fields are blank.
- NIH filename matching mapped 0/5,552 records. Numeric derivative names do
  not encode verified patient IDs. No NIH metadata/image index was available
  locally in the recorded investigation.
- Original supplied test membership was retained. Validation was split from
  supplied training only, stratified by literal folder label with seed 42.
  This is an implementation choice, not a protocol-specified seed.
- Patient overlap and patient-level independence are **UNKNOWN**. No
  patient-disjointness or patient-level generalization claim is supported.

The audit image manifest is
[`../../results/data_audit/milestone2-final/image_manifest.csv`](../../results/data_audit/milestone2-final/image_manifest.csv);
SHA-256 `06d27664abba6e1de274851deca9b263cf5836aecca434f112205607dd70d7d8`.
It records per-file relative path, dimensions, file and decoded-pixel hashes,
and intensity metadata. `audit_report.json` SHA-256 is
`d2324ece375312cec2c6966c6ddb2c322b763753bdb893474cdfddaa55a6d805`.
The image manifest has 5,552 rows and blank `patient_id_candidate` and
`image_index_candidate` values.

## Image ID and path conventions

The split manifest `image_id` is the canonical relative path without the
image extension (for example, a class/partition-qualified path); `relative_path`
includes `.png`. Basenames such as `1` are not unique across class folders.
The training notebook verifies manifest membership and uses the mounted
dataset root. The current generic prediction exporter stores `path.stem` in
`image_id` (see
[`predictions.py`](../../src/cardiomegaly/evaluation/predictions.py#L183-L211));
this caused the first Stage 13 export validation failure. The accepted
correction used `relative_path -> canonical image_id` from the approved test
manifest. For manuscript tables, describe IDs as manifest-relative IDs only
for corrected Stage 13 exports.

## Preprocessing and label handling

Native dimensions are checked and mismatches rejected; there is no resize.
Images are converted to grayscale then replicated into three RGB channels.
Tensor conversion maps 8-bit values to [0,1] and ImageNet mean/std
normalization is applied. Train transformations add random rotation and
brightness/contrast jitter; the selected flip condition independently enables
horizontal flipping. Validation/test transformations are deterministic and
do not augment. Details and code references are in
[`02_methodology_and_implementation.md`](02_methodology_and_implementation.md).

## Private package and manifest hashes

The Kaggle notebook's source-package manifest hash is
`60aae9e07cfd75a42bf6d176dc111735a50ee85a41dea3fe8492389a11550423`;
it lists 77 files. Its `git_commit` field is
`862b348bd0123006a8977fa732a9ef9b67d1b305`. Prior provenance work found
the package internally verified and the notebook imports the package after
checking the manifest; the commit field is not an exact source snapshot
identity.

Additional local package manifests:

| Manifest | SHA-256 |
|---|---|
| Development dataset package | `72518d1fd5d4fdba00fd129f9f102089be6dc6423663224ab419621887071331` |
| Held-out test dataset package | `f29217ebf851233853d9d97e0015d0338e6729afb2d83edc5ceff517b5956084` |
| Development/held-out split manifest copies | `12f2eca66411719680e6da0659a36e45e9def46cdf9e683e3d0f3e7cc70fb59a` |
| Image-integrity manifest copies | `06d27664abba6e1de274851deca9b263cf5836aecca434f112205607dd70d7d8` |

## Unresolved data questions

1. Verify the archive against the intended source record and obtain the exact
   authoritative dataset/version metadata.
2. Obtain a citable source for label semantics and independently establish
   label quality.
3. Recover reliable patient linkage and reassess split leakage/independence.
4. Resolve license, consent, redistribution and derived-data permissions.
5. Assess near-duplicates and representativeness using an approved, privacy-
   preserving method. These were not established by exact-duplicate checks.
