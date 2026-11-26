# 6. Dataset, Provenance and Governance

## 6.1 Local inventory and recorded class counts

The audited local collection is under `cardiomegaly_set/cardiomegaly_set/` and contains 5,552 PNG files. The audit report records 5,552 valid 128×128, 8-bit grayscale images; 0 corrupt, unsupported, or wrong-sized images; 0 constant-intensity files; and no byte-level or decoded-pixel exact duplicates. Total file size is 63,759,806 bytes; individual files range from 4,758 to 14,436 bytes.

| Preserved partition | Literal `false` | Literal `true` | Total |
|---|---:|---:|---:|
| Supplied training partition before validation split | 2,219 | 2,219 | 4,438 |
| Derived training partition | 1,997 | 1,997 | 3,994 |
| Validation subset | 222 | 222 | 444 |
| Supplied held-out test partition | 557 | 557 | 1,114 |
| Entire image set | 2,776 | 2,776 | 5,552 |

**Figure 1.** [Image-level dataset partitions by literal directory label](../figures/diagrams/dataset_split_counts.svg). The values are copied from the audit/split records; `false` and `true` are intentionally shown as directory labels, not clinically adjudicated classes.

## 6.2 Provenance and class semantics

Project documentation identifies Zenodo record 17937122 and NIH ChestX-ray14 context as intended provenance; a 2026 external article is described as having matching aggregate counts and mapping `true` to cardiomegaly and `false` to normal. This is corroborative context only. No local source archive, authoritative image-level crosswalk, or independent label adjudication was found. Consequently:

- The local archive’s exact identity and membership relative to Kaggle/Zenodo/NIH are uncertain.
- `true`→positive and `false`→negative are operational mappings for modeling.
- The negative class is **not established as clinically normal**.
- Label-generation method, prevalence, demographics, acquisition sites, and selection mechanism are unknown.
- Dataset licensing and redistribution rights remain unresolved.

See `docs/data_card.md`, `docs/references.md`, and `docs/decisions/002-patient-identity-and-split-integrity.md`.

## 6.3 Integrity and patient mapping

The dataset audit checked PNG integrity, decoding, dimensions, modes, file/pixel duplicates, and numeric filename stems. No filename matched the standard NIH `########_###.png` pattern, and no NIH `Data_Entry_2017.csv` or equivalent original mapping metadata was available locally. The manifest’s candidate patient/image identity fields were blank. Exact metadata matching mapped 0/5,552 images. No IDs were inferred from numeric order or directory order.

As required by the incomplete-mapping fallback, the supplied train/test partition was preserved and a deterministic, stratified image-level validation split was created within the supplied training data using seed 42. The seed is an implementation choice, not a value specified by the research protocol. Patient-level independence and cross-partition overlap remain **UNKNOWN**; zero observed mapped overlap under zero mapping coverage is not evidence of disjointness.

## 6.4 Manifests and audit provenance

- Split manifest: `data/manifests/split_manifest.csv`; 5,552 rows, exact partition membership and literal labels.
- Image-integrity manifest: `results/data_audit/milestone2-final/image_manifest.csv`.
- Audit report: `results/data_audit/milestone2-final/audit_report.json`.
- Split reports: `results/reports/split_integrity_report.json` and `.md`.
- Run provenance binds dataset and split manifests; test lock and authorization bind the frozen Stage 13 scope.

Project logs record the split-manifest hash `12f2eca66411719680e6da0659a36e45e9def46cdf9e683e3d0f3e7cc70fb59a` and image-manifest hash `06d27664abba6e1de274851deca9b263cf5836aecca434f112205607dd70d7d8`. These are transcribed from the existing log, inference source, and Stage 13 metadata; no hashes were recomputed for the scientific data in this report.

## 6.5 Preprocessing and label handling

The training loader reads grayscale PNGs at configured native dimensions and rejects dimension mismatches rather than resizing. It replicates one grayscale channel into three channels, converts pixels to tensors, and applies ImageNet normalization. Training augmentation adds rotation and brightness/contrast jitter to all conditions; optional horizontal reflection distinguishes the two conditions. Validation/test transforms are deterministic and contain no augmentation. Label values are produced from literal folder names according to configuration; they are not independently verified clinical reference standards.

No raw image, including held-out image content, is copied into this report. Dataset size and audit values are included as metadata only.

## 6.6 Governance and access

Private Kaggle deployment documentation separates source package, development data, pretrained weights, and held-out test data. The test dataset is not attached to the training notebook by default. Local data and private bundles are ignored by Git. Public availability of the repository would not grant rights to redistribute source images or derived records. Ethics/data-use authorization, privacy authorization, and rights-cleared release scope require author/institutional resolution before publication or distribution.
