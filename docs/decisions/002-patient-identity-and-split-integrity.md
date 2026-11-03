# Decision 002: patient identity and split integrity

- Status: accepted for the current dataset snapshot.
- Date: 2026-11-03.

## Evidence inspected

- Milestone 2 audit report and 5,552-row image manifest.
- Complete local project and dataset search for `Data_Entry_2017.csv`,
  `Data_Entry_2017_v2020.csv`, `BBox_List_2017.csv`, `train_val_list.txt`,
  `test_list.txt`, other CSV/JSON/text mapping files, README files, and
  archives. No independent NIH patient metadata or source mapping manifest,
  dataset README, or archive was found. The existing generated Milestone 2
  image manifest was inspected: its `patient_id_candidate` and
  `image_index_candidate` fields are blank for all 5,552 records. The only JSON
  candidate was `.vscode/settings.json`; it contained no mapping-field signal.
- All 5,552 derivative filename stems are numeric (for example `1.png`);
  none match the NIH `########_###.png` format. No numeric ordering or
  directory ordering was used to infer original filenames or patient IDs.
- No original NIH images or suitable local image index were present. No
  image-based matching was attempted and no full NIH dataset was downloaded.

## Mapping result

The mapping module accepts verified metadata with image-filename and patient-ID
columns, normalizes only standard NIH filenames, and maps on exact normalized
basename equality. Conflicting metadata assignments remain unmapped and are
reported. Mapping provenance includes metadata source path and SHA-256.

For this dataset, exact matches: **0 / 5,552**. Mapped images: **0**.
Unmatched images: **5,552**. Conflicting images: **0**. Mapping coverage:
**0%**.

## Patient overlap result

- `patient_overlap_status`: **UNKNOWN**
- Mapped train images: **0**; mapped test images: **0**
- Unmapped train images: **4,438**; unmapped test images: **1,114**
- Unique mapped train/test patients: **0 / 0** (not estimable)
- Observed train/test patient overlap: **0 IDs observed**, not evidence of
  disjointness
- `patient_level_generalization_verified`: **FALSE**

Zero observed overlap under zero mapping coverage must not be interpreted as a
verified disjoint split. Patient overlap remains unknown.

## Split decision

The supplied test partition is preserved exactly. Per the protocol's
incomplete-mapping case, a deterministic stratified image-level validation
split was created only within supplied training data, stratifying by the
literal `false` and `true` directory names. At Milestone 3, seed **42** was
provisional because the protocol did not set a value.

Milestone 4 later froze seed 42 as an implementation choice. This does not
change the fact that the research protocol itself did not specify the seed.

| Final partition | `false` | `true` | Total |
|---|---:|---:|---:|
| train | 1,997 | 1,997 | 3,994 |
| validation | 222 | 222 | 444 |
| test (unchanged) | 557 | 557 | 1,114 |

- `patient_overlap_status = UNKNOWN`
- `split_unit = IMAGE`
- `patient_level_generalization_verified = FALSE`
- Validation size is 444/4,438 = 10.0045% of the supplied training
  partition.

## Limitations

Class-directory semantics and data provenance/license remain unverified.
Exact file/pixel duplicate checks do not exclude near-duplicates or common
patients with different images. A later verified metadata source can be
supplied to the exact-name mapping workflow; any resulting mapping must be
audited and the split decision regenerated before training. Do not claim
patient-level generalization for current results.
