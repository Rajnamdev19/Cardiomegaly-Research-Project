# Dataset Identity, Label Provenance, and Licensing Investigation

**Investigation type:** read-only. No images were opened, decoded, displayed,
or copied. No dataset was downloaded. No manifests, results, checkpoints, or
previously completed research stages were changed.

## Executive findings

- **Dataset identity: UNKNOWN at byte level.** The Zenodo record identifies a
  single file, `cardiomegaly_set.zip`, and publishes size 64,831,375 bytes
  and MD5 `dfd9a9441b87f6bcf177f315a8b0465b`. That original archive is not
  present in the inspected project tree. The local tree and package manifests
  match the record's reported counts and dimensions, but these common
  characteristics do not establish that the local images are byte-identical
  to, or even exactly the same members as, the deposited archive.
- **CardioGraphFormer correspondence: strong aggregate similarity, identity
  still UNKNOWN.** The publisher article identifies a public Kaggle
  repository and reports 5,552 PNG images with 2,219 per class in training
  and 557 per class in testing. It says the images were resized to 128 x 128
  during preprocessing; this is the article's preprocessed/model-input
  resolution, not evidence of the original Kaggle source-image resolution.
  These aggregate characteristics strongly suggest a common source with
  the supplied local data, but do not establish byte-level identity or
  image-level overlap among local, Kaggle, and Zenodo files.
- **Label provenance: UNKNOWN for the 5,552-image derivative.** The record
  describes the folders as images “with or without diagnosed cardiomegaly.”
  Project code maps literal `true` to 1 and `false` to 0; a project config
  cites a user-reported publication for `true=cardiomegaly` and
  `false=normal`, but this is not an inspected labeling or conversion
  protocol. NIH ChestX-ray labels in the original research are report-text-
  mined and multi-label; that background cannot establish how the derivative
  binary labels were assigned. In particular, `false` must not be presented
  as clinically adjudicated normal.
- **Patient independence: UNKNOWN.** The source Zenodo description reports
  only partition sizes. The derivative filenames and local manifests do not
  preserve patient identifiers. The local project marks partitions as
  image-level for its workflow; this does not prove how the derivative
  creator formed the original train/test split.
- **Licensing: PARTIALLY VERIFIED.** Zenodo metadata declares CC BY 4.0 for
  the deposited record. The original NIH dataset terms were not retrievable
  from the referenced Box page during this investigation, and no NIH terms
  file was present locally. Whether the Zenodo license adequately covers
  redistribution of the derivative and underlying source images is
  unresolved. This report is not a legal conclusion.

## Evidence table

| Question | Evidence | Source | Confidence | Conclusion |
|---|---|---|---|---|
| What does the referenced Zenodo record describe? | Record title “Cardiomegaly Chest X-Ray image dataset”; description reports 5,552 grayscale 128 x 128 images, two cardiomegaly classes, 4,438 train and 1,114 test, and says images were taken from the NIH Clinical Center website. | [Zenodo record](https://doi.org/10.5281/zenodo.17937122); [Zenodo public metadata API](https://zenodo.org/api/records/17937122) | High for the published metadata | **VERIFIED** as record metadata, not as proof about this local copy. |
| What archive and checksum does Zenodo publish? | One listed file, `cardiomegaly_set.zip`, size 64,831,375 bytes, MD5 `dfd9a9441b87f6bcf177f315a8b0465b`. | [Zenodo file record](https://zenodo.org/records/17937122) | High | **VERIFIED** as the published checksum and size. |
| Is the original archive present locally? | The project search found no `cardiomegaly_set.zip` or matching source archive; the dataset directory contains image files but no non-image files. Present ZIPs are Kaggle packages/experiment backups, not the Zenodo source archive. | Local search; [`data_card.md`](../data_card.md); [`002-patient-identity-and-split-integrity.md`](../decisions/002-patient-identity-and-split-integrity.md); local `cloud/kaggle/private_upload/` package manifests | High for inspected project scope | **VERIFIED** that no original Zenodo archive was found in the project tree. |
| Was the published archive MD5 compared with the project archive? | The Zenodo archive is unavailable locally. `development_dataset_kaggle.zip` is a separately assembled development package, with 4,438 images and attached manifests, not the original 5,552-image ZIP. It is not a valid substitute for an archive checksum comparison. No dataset was downloaded. | Local development package manifest at `cloud/kaggle/private_upload/development_dataset/metadata/dataset_package_manifest.json`; Zenodo file record | High | **UNKNOWN** whether local image bytes match the Zenodo archive. No MD5 comparison was possible. |
| Do local counts/dimensions match the record? | The local audit reports 5,552 PNG files, each 128 x 128, grayscale; the folders contain 4,438 supplied train and 1,114 supplied test images. Zenodo reports the same aggregate counts/dimensions. | [`data_card.md`](../data_card.md); local audit report and image manifest under `results/data_audit/milestone2-final/`; [Zenodo record](https://zenodo.org/records/17937122) | High for aggregate descriptions | **VERIFIED** as aggregate similarity. It does not establish exact archive or image-member identity. |
| What does CardioGraphFormer report about its dataset and resolution? | The publisher article identifies the public [Kaggle dataset](https://www.kaggle.com/datasets/rahimanshu/cardiomegaly-disease-prediction-using-cnn), reports 5,552 PNG images, 2,219 per class in training and 557 per class in testing, and states that images were resized to 128 x 128 during preprocessing. These counts, class balance, format, and preprocessed resolution match the project's aggregate characteristics. The article does not establish the Kaggle source images' original resolution or prove byte-level/member identity with the local files or Zenodo archive. | [CardioGraphFormer publisher article](https://link.springer.com/article/10.1007/s10791-026-10434-0) | High for what the article reports; insufficient for local identity | Strongly suggests a common dataset source; exact local/Kaggle/Zenodo identity and image-level overlap remain **UNKNOWN**. |
| Does CardioGraphFormer verify patient-wise separation or external clinical performance? | The article states that its anonymized records were not patient-wise and that independent verification of patient-wise train/test separation was not possible. It reports no external or multicenter validation and no prospective clinical validation or expert radiologist assessment. | [CardioGraphFormer publisher article](https://link.springer.com/article/10.1007/s10791-026-10434-0) | High for the article's stated limitations | Applies to CardioGraphFormer's reported study only. Patient-level independence for the project's local files remains independently **UNKNOWN**. |
| Are CardioGraphFormer's performance reports internally consistent? | The article reports accuracy 95.28%, sensitivity 95.02%, specificity 94.61%, ROC-AUC 98.37%, MCC 90.94%, and Brier 0.056. It also reports 545 normal and 546 cardiomegaly correct, 12 false positives, and 11 false negatives. If these confusion counts refer to the full 557-per-class test set, they imply 1,091/1,114 correct (97.94% accuracy), 546/557 sensitivity (98.03%), and 545/557 specificity (97.85%). The article does not explain the difference. | [CardioGraphFormer publisher article](https://link.springer.com/article/10.1007/s10791-026-10434-0) | High for published statements and arithmetic conditional on full-test interpretation | **APPARENT INTERNAL REPORTING INCONSISTENCY**; different runs, aggregation, or evaluation conditions are not documented as an explanation. Do not select one set as authoritative or use these numbers as a direct benchmark. |
| Do local per-image hashes establish Zenodo identity? | Local image manifest and package manifests record SHA-256 values for local image files; the source archive is absent, and no Zenodo member-level manifest is published in the record metadata. | `results/data_audit/milestone2-final/image_manifest.csv`; `cloud/kaggle/private_upload/{development_dataset,held_out_test}/metadata/dataset_package_manifest.json` | High | **UNKNOWN** for correspondence to Zenodo members. Local hashes protect the local snapshot only. |
| Are there local acquisition records or source README files? | No dataset README, acquisition log, downloaded archive, NIH metadata CSV, or source image-index file was found in the local dataset/project provenance search. Zenodo lists only its ZIP payload, not a separate README. | [`data_card.md`](../data_card.md); [`002-patient-identity-and-split-integrity.md`](../decisions/002-patient-identity-and-split-integrity.md); Zenodo file list | High within inspected repository/record metadata | **VERIFIED** that inspected records lack these materials; external acquisition history remains **UNKNOWN**. |
| What is the operational meaning of local labels? | Dataset loader maps directory labels using configured mapping; config says `true` -> positive 1 and `false` -> negative 0. Zenodo describes “with or without diagnosed cardiomegaly”; the CardioGraphFormer article describes its own source classes as cardiomegaly (True) and normal (False), but local correspondence and label derivation have not been verified. | [`experiment.toml`](../../configs/experiment.toml); [`dataset.py`](../../src/cardiomegaly/data/dataset.py); [Zenodo record](https://zenodo.org/records/17937122); [CardioGraphFormer publisher article](https://link.springer.com/article/10.1007/s10791-026-10434-0) | High for code/config behavior and each source's stated descriptions; low for local label validity | **PARTIALLY VERIFIED** operational encoding. CardioGraphFormer does not establish the clinical semantics or adjudication of local labels; these remain **UNKNOWN**. |
| How were the derivative's binary labels originally generated? | No 5,552-image conversion script, source label table, dataset README, or derivation protocol is present. The local project consumes directory labels but does not generate them. | Local source/config search; [`dataset.py`](../../src/cardiomegaly/data/dataset.py); `docs/data_card.md` | High for absent project evidence | **UNKNOWN**. Do not claim expert adjudication or infer the derivation from folder names. |
| How were labels in the original NIH research dataset generated? | The ChestX-ray8 paper describes image-level labels mined from radiology reports using NLP (DNorm and MetaMap), with methods to remove negation and uncertainty. It describes multi-label images. Radiologists informed the disease keyword list and a board-certified radiologist verified concept mappings; that is not evidence that each image label was independently adjudicated. | Wang et al., 2017, [arXiv HTML](https://arxiv.org/html/1705.02315v5), sections “Construction” and “Labeling Disease Names by Text Mining”; [arXiv abstract](https://arxiv.org/abs/1705.02315) | High for the paper's description of its NIH corpus | **VERIFIED** for the cited NIH research-method description; application to the specific 5,552-image derivative is **UNKNOWN**. |
| How were multiple findings and uncertain labels handled in the 5,552-image derivative? | NIH source paper describes multi-label image labels and report-text filtering; Zenodo only describes two derivative classes. No derivative label-conversion rules or row-level source-label file are available. | Wang et al. (2017); Zenodo record; local project files | High for absence of derivative rules in inspected evidence | NIH treatment of report mentions is documented in that paper; derivative mapping of co-occurring findings, missing/uncertain labels, and “normal” is **UNKNOWN**. |
| Were images independently clinically adjudicated? | No derivative adjudication protocol or review results were found. The NIH paper discusses report-derived weak labels and radiologist involvement in keyword/concept mapping, not case-by-case reference-standard labeling. | Wang et al. (2017); local data card and source search | High for the distinction | **UNKNOWN** for the derivative; no evidence supports independent per-image clinical adjudication. |
| Were original NIH patient identifiers available in the derivative? | Local filenames are numeric stems, not the NIH `########_###.png` pattern; there is no NIH `Data_Entry_2017.csv` or patient mapping file. The 5,552-row local manifest has blank patient-ID candidates and maps 0/5,552 images. | [`data_card.md`](../data_card.md); [`002-patient-identity-and-split-integrity.md`](../decisions/002-patient-identity-and-split-integrity.md); `results/data_audit/milestone2-final/image_manifest.csv` | High | **VERIFIED** that usable patient identifiers are absent locally. Whether the derivative creator had and used identifiers is **UNKNOWN**. |
| Was the Zenodo train/test split patient-level? | Zenodo gives partition counts but no split unit, subject IDs, grouping protocol, or split manifest. Local patient mapping is unavailable. | Zenodo record; local split/audit manifests | High | **UNKNOWN**. The supplied split cannot be described as patient-disjoint or as a confirmed image-level split by its original creator. |
| What split unit does this project use? | Project split manifest marks records `split_unit=IMAGE`. The original supplied test partition is kept; validation is stratified within supplied training data by literal folder class using seed 42, without patient grouping. | [`methodology.md`](../methodology.md); [`002-patient-identity-and-split-integrity.md`](../decisions/002-patient-identity-and-split-integrity.md); `data/manifests/split_manifest.csv` | High | **VERIFIED** for the project's subsequent split workflow. Patient overlap and patient-level independence remain **UNKNOWN**. |
| What license is declared for the Zenodo record? | Zenodo's published metadata sets license ID `cc-by-4.0`; record access is open. The record's declared creators include NIH Clinical Center and “Sergei, German.” | [Zenodo metadata API](https://zenodo.org/api/records/17937122); [CC BY 4.0 legal code](https://creativecommons.org/licenses/by/4.0/legalcode) | High for metadata declaration | **VERIFIED** as the record's declared license. The correctness/scope of that declaration for underlying material is not independently established here. |
| What are the original NIH terms and attribution requirements? | The record points to NIH's Box folder, but the public Box page did not expose its file-level documentation/terms in this investigation. No NIH terms file is local. Wang et al. 2017 is the source research citation; the Zenodo record attributes source material to NIH Clinical Center. | [NIH Clinical Center Box folder](https://nihcc.app.box.com/v/ChestXray-NIHCC); [Wang et al. (2017)](https://doi.org/10.1109/CVPR.2017.369); Zenodo record | Moderate | **UNKNOWN** for the applicable original NIH terms and mandatory attribution wording. Cite NIH and the original paper as scholarly attribution, but do not assert that this resolves permission. |
| Does Zenodo's CC BY 4.0 metadata establish permission to redistribute this derivative? | The Zenodo record declares CC BY 4.0 for its deposit. The project has no separate derivative license or rights record; the NIH source terms and authority to relicense the underlying images were not established. | Zenodo record; local `README.md` and `docs/data_card.md` | High for distinction | **PARTIALLY VERIFIED**: a license is declared for the Zenodo deposit; whether it authorizes redistribution of the derivative images or supersedes/coordinates with source conditions is **UNKNOWN**. No legal conclusion. |
| What citation should identify the exact 5,552-image dataset? | Zenodo supplies a specific version DOI, title, publication date, creator metadata and file. It does not identify a peer-reviewed paper describing the derivative's selection, labeling, resizing or split process. | [Zenodo version 1](https://doi.org/10.5281/zenodo.17937122); [Zenodo metadata API](https://zenodo.org/api/records/17937122) | High for citation metadata | **PARTIALLY VERIFIED**. Cite the Zenodo record, but obtain a creator-confirmed citation and derivation paper/protocol before claiming its specific label-generation method. |

## What can and cannot be established

### Identity

The local structure is consistent with the high-level Zenodo description:
5,552 images, 128 x 128 grayscale, with the same aggregate supplied train/test
counts. The local dataset audit and image-integrity manifest provide SHA-256
hashes for this local snapshot. The development and held-out Kaggle package
manifests record 5,552 source manifest rows and hashes for the local files
they package. These hashes are not the published MD5 of the Zenodo ZIP and do
not bind local images to Zenodo archive members.

The original `cardiomegaly_set.zip` was not found. The available
`development_dataset_kaggle.zip` is a later project package containing 4,438
development images and metadata, not the 5,552-image Zenodo archive. Therefore
the published MD5 could not be calculated against the local archive, and
exact file identity is **UNKNOWN**. No dataset download was made; downloading
the 64.8 MB archive would be required for a direct byte comparison if the
original file cannot be located through acquisition records.

### Label provenance

The local implementation's label mapping is an encoding rule, not evidence of
how the source labels were created. The Zenodo description itself says
“with or without diagnosed cardiomegaly”; it does not say that the negative
class is clinically normal. The project's configuration separately cites a
2026 publication as support for `false=normal`, while
[`references.md`](../references.md) explicitly says that publication is
corroborative and has not established this local archive's identity or
clinical label validity. The two descriptions are not enough to reconstruct
the derivative's binarization rule.

The NIH ChestX-ray8 paper describes text-mined report labels and multi-label
images. It discusses NLP detection and negation/uncertainty handling, plus
radiologist feedback for the pathology vocabulary and radiologist verification
of concept mappings. This is not equivalent to independent radiologist
adjudication of every image. The derivative's source table, label-conversion
script, handling of co-occurring findings, uncertain mentions, and normal
class rule are missing. Thus neither the NIH label methodology nor an expert
reference standard can be attributed to the 5,552-image derivative without
additional evidence.

### Patient and split provenance

The Zenodo metadata has no patient IDs or split manifest and does not state
whether its 80/20 split was grouped by patient. Locally, all 5,552 records are
unmatched to NIH patient identifiers. The project keeps the supplied test
folder and splits the supplied train folder into train/validation by image,
stratifying on literal directory labels with seed 42. Neither the original
train/test split unit nor patient-level independence is established.
**Patient-level independence remains UNKNOWN.**

The cited NIH source study reports 32,717 unique patients, and the original
NIH naming convention encodes patient and image indices (the local mapping
audit checked for the standard `########_###.png` form). This supports that
patient identifiers exist in the source dataset ecosystem; it does not show
that identifiers or an original patient mapping were included with, or used
to split, the Zenodo derivative. The derivative's numeric filenames do not
retain that demonstrated identifier format.

### Licensing and reuse

The Zenodo version's metadata explicitly declares CC BY 4.0. If relying on
that license for material covered by the deposit, the license requires
appropriate credit, a link to the license, and indication of changes; see
the [license text](https://creativecommons.org/licenses/by/4.0/legalcode).
However, a metadata declaration is not proof that the depositor had authority
to license every embedded source image or that the derivative's processing
and labels have no separate conditions.

The NIH source's applicable terms, attribution language, and any restrictions
were not established from the referenced Box folder or local files. Permission
to access or use NIH-origin images and permission to redistribute this
particular preprocessed, relabeled 5,552-image archive are distinct questions.
No conclusion is made about either question. Do not redistribute the local
images or derivative archive based only on the Zenodo metadata until the
rights chain and applicable terms are confirmed.

## Recommended citations

### The specific 5,552-image deposit

Use the version-specific data citation and preserve the creator names as
returned by Zenodo; the second creator's name order is ambiguous in its
metadata and should be confirmed before final publication:

> NIH Clinical Center, & German, S. (2025). *Cardiomegaly Chest X-Ray image
> dataset* (Version 1) [Data set]. Zenodo.
> https://doi.org/10.5281/zenodo.17937122

The Zenodo record's description attributes the source images to the NIH
Clinical Center and says the images were used in an image-analysis showcase
by early FLAME federated-platform users. The record does not cite a
peer-reviewed derivation/preprocessing paper for this binary 5,552-image
subset.

### Original NIH ChestX-ray8/ChestX-ray14 publication

> Wang, X., Peng, Y., Lu, L., Lu, Z., Bagheri, M., & Summers, R. M. (2017).
> ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on
> weakly-supervised classification and localization of common thorax
> diseases. *Proceedings of the IEEE Conference on Computer Vision and
> Pattern Recognition (CVPR)*, 3462–3471.
> https://doi.org/10.1109/CVPR.2017.369

The paper is also available as [arXiv:1705.02315v5](https://arxiv.org/abs/1705.02315).
It describes NIH report-derived weak labels; cite it when discussing the
underlying NIH dataset or NLP labeling methodology. Do not imply it validates
the derivative subset's binary labels or patient split.

For publication, cite both the version-specific Zenodo dataset and the
original NIH methods paper. Acknowledge the NIH Clinical Center as the image
source as stated by the Zenodo record. Confirm the original NIH dataset's
formal reuse/attribution terms and the Zenodo creators' preferred citation
before asserting any legally required wording.

### Additional NIH attribution note, independently cross-checked

The Zenodo record identifies the NIH Clinical Center as a creator and as a
`DataCollector`, states that the images were taken from the NIH Clinical
Center website, and links to the NIH Clinical Center Box collection. The
original NIH methods paper is Wang et al. (2017), “ChestX-ray8:
Hospital-Scale Chest X-Ray Database and Benchmarks on Weakly-Supervised
Classification and Localization of Common Thorax Diseases,” CVPR 2017,
pages 3462–3471, DOI `10.1109/CVPR.2017.369`. Its authors and publication
record were cross-checked against the paper landing page and bibliographic
metadata. The paper describes NIH Clinical Center PACS images and
report-derived weak labels; it is an appropriate scholarly citation for the
original NIH dataset and labeling method, not proof of this derivative's
membership or label conversion.

For a future manuscript, a factual attribution may state that the **Zenodo
record attributes the source images to the NIH Clinical Center** and cite
both the version-specific Zenodo record and Wang et al. This is scholarly
attribution, not a conclusion that NIH terms require a particular wording.
The linked NIH Box collection did not expose a readable terms/attribution
document during this investigation, and no NIH terms file exists in the
project records. Therefore the exact NIH reuse conditions and mandatory
attribution statement remain **UNKNOWN**. Do not treat the Zenodo CC BY 4.0
declaration as establishing the rights or license of the original NIH images;
rights over the derivative Zenodo deposit and underlying NIH source material
remain separate, unresolved questions. This note is not a legal
determination.

## Unresolved questions requiring independent review

1. Can the original archive or acquisition receipt be located, and does its
   MD5 equal the published Zenodo MD5?
2. Can the local image set be matched to the Zenodo archive member-by-member
   without exposing image contents?
3. Who created the 5,552-image derivative, and what exact source version and
   preprocessing/selection pipeline was used?
4. What source label file generated `true` and `false`? Does `false` mean no
   cardiomegaly finding, no text-mined label, or clinically normal?
5. How were multiple positive findings, uncertain mentions, missing labels,
   and patients with multiple images handled?
6. Were any image-level labels independently reviewed/adjudicated by
   radiologists?
7. Does the original 4,438/1,114 split group by patient, and can original
   patient identifiers be recovered lawfully?
8. What exact NIH source terms applied at acquisition, and did the Zenodo
   depositor have authority to apply CC BY 4.0 to the derivative package and
   all embedded images?
9. Can the Zenodo creators confirm the preferred citation, creator-name
   formatting, and required acknowledgements?

Until these are resolved, describe dataset identity and binary label
provenance as **UNKNOWN**, patient-level independence as **UNKNOWN**, and
redistribution rights as **UNRESOLVED**. The current model results do not
provide evidence that changes these conclusions.

## Sources

- Zenodo record and metadata: https://doi.org/10.5281/zenodo.17937122;
  https://zenodo.org/api/records/17937122.
- NIH Clinical Center source folder cited by the record:
  https://nihcc.app.box.com/v/ChestXray-NIHCC (page referenced but its
  file-level terms were not retrievable during this review).
- Wang et al. 2017: https://doi.org/10.1109/CVPR.2017.369;
  https://arxiv.org/abs/1705.02315; bibliographic details cross-checked
  against https://api.crossref.org/works/10.1109/CVPR.2017.369.
- CC BY 4.0 legal code: https://creativecommons.org/licenses/by/4.0/legalcode.
- Local project records: [`data_card.md`](../data_card.md),
  [`methodology.md`](../methodology.md),
  [`experiment.toml`](../../configs/experiment.toml),
  [`references.md`](../references.md), and
  [`002-patient-identity-and-split-integrity.md`](../decisions/002-patient-identity-and-split-integrity.md).
