# 14. Engineering, Deployment and Verification History

## 14.1 Engineering milestones are not research stages

The engineering plan uses Milestones 0–12 and is kept distinct from the fixed research stages 1–14. The plan in `docs/implementation_plan.md` covered workspace reconnaissance; package/configuration foundation; dataset audit; patient mapping/splitting; preprocessing; model implementation; training; evaluation; efficiency; Grad-CAM/CAR; error/statistics; reporting; and reproducibility/release. Historical status prose in `docs/PROJECT_STATUS.md` is time-stamped by its milestone context. Its earlier statements that training or final evaluation had not occurred must not be used as current status.

## 14.2 Local engineering environment and CI

The documented local development system was Windows x64, CPython 3.13.14, CPU-only PyTorch 2.6.0+cpu/Torchvision 0.21.0+cpu, Pillow 13.0.0, NumPy 2.3.1, with no CUDA. Kaggle training used a different environment: Python 3.13.16, Torch 2.11.0+cu130, Torchvision 0.26.0+cu130, NumPy 2.1.3, CUDA 13.0, and a Tesla T4. Environment metadata is in each run archive and should not be conflated.

The repository includes Ruff, mypy, pytest/coverage, pre-commit configuration and a GitHub Actions workflow. `docs/testing_strategy.md` describes a synthetic-data test design covering PNG audit, split mapping, transform behavior, model heads/trainability, training/resume, metric edge cases, evaluation provenance gates, statistics, efficiency, and explainability. Historical pass/fail records are in `docs/PROJECT_STATUS.md`. They are reported as historical checks; this report did not rerun them.

## 14.3 Kaggle and GPU deployment controls

`cloud/kaggle/cardiomegaly_research.ipynb` checks GPU/runtime conditions, source package and hashes, development data, pretrained weights, and training readiness before optional one-condition execution. `RUN_EXPERIMENT` defaults to false. The private deployment instructions separate source, development data, weights, and held-out test data; the held-out package is not attached to the training notebook by default.

The validation compatibility verifier checks checkpoint hash, architecture, head, and strict state-dictionary compatibility without a forward pass. A separate, explicitly authorized validation inference runner reads only the approved validation partition. The training checkpoint system also records the training-device CUDA RNG state and device identity; resume checks device compatibility rather than silently substituting CPU/CUDA RNG state.

## 14.4 Test-evaluation authorization and export correction

`docs/decisions/004-final-evaluation-provenance.md` records strict test reconstruction, six-run lock creation, explicit approval, checkpoint hash checking, and one-evaluation completion markers. These are local workflow controls, not signatures. Stage 13’s first prediction export exposed a basename-ID collision. The correction generated a new export from the manifest path-to-ID mapping and changed only IDs. Both attempts remain preserved; this correction is a data-lineage event and should be documented rather than hidden.

## 14.5 Source-package revision discrepancy

The private Kaggle source package manifest `cloud/kaggle/private_upload/source_package/source_manifest.json` lists 77 source files and records `git_commit=862b348bd0123006a8977fa732a9ef9b67d1b305`. The repository reviewed for this report is later (`af36c26`), so the package’s recorded revision is historical relative to the current repository. Local inspection also found five unmanifested bytecode files in that package directory; their exact paths are listed in Section 14.8 and Appendix I. The manifest-listed 77 paths were present, but the exact inventory would reject these extra files. This is an unresolved packaging issue; this report did not refresh the package, alter its manifest, remove bytecode, or assert that the recorded Git revision is byte-identical to packaged contents.

## 14.6 Explainability, ROI review and efficiency profiling

These are auxiliary activities, not additional roadmap stages. Their implementation, successful synthetic checks, research-data execution and retained outputs are distinguished in [Appendix I](../appendices/I_auxiliary_research_engineering_ledger.md).

### 14.6.1 Grad-CAM

Architecture-specific Grad-CAM target adapters are implemented in `src/cardiomegaly/explainability/gradcam.py` for ResNet18 (`layer4.1`), EfficientNet-B0 (`features.8`) and MobileNetV2 (`features.18`). The orchestration and validation-only execution gates are in `src/cardiomegaly/explainability/pipeline.py`; unit and integration test sources are `tests/unit/test_explainability.py` and `tests/integration/test_explainability_pipeline.py`. The historical tests use synthetic models/data and establish test coverage only. This report update separately executed a small, provenance-checked validation-only visualization run, described below; it does not claim that Grad-CAM was previously executed on research images.

This report update generated a bounded set of validation-only visualizations from the six retained `best_overall.pth` checkpoints. The input data were two shared validation examples, chosen deterministically as the lexicographically smallest shared image ID for each true label, without selecting on prediction correctness or on any heatmap: `cardiomegaly_set/train/false/10` and `cardiomegaly_set/train/true/1000`. Although the source files reside beneath the dataset's `train` directory, the archived prediction records and split manifest identify them as members of the **validation partition**. No other validation image was opened for this visualization task, and no held-out test image was accessed.

The six checkpoint SHA-256 values match those recorded in `validation_inference_metadata.json` inside `cloud/kaggle/validation_outputs/backups/validation_analysis_bundle.zip`. The frozen models were reconstructed with `pretrained=False`, loaded strictly, and run in evaluation mode on CPU using the configured deterministic preprocessing. For each of the 12 image/experiment pairs, the Grad-CAM forward-pass class and probability were checked against the already archived validation prediction (absolute probability tolerance 1e-4); the classification evaluation was not rerun. No checkpoint, prediction, metric, training or model-selection artifact was changed. The new execution script is `scripts/generate_stage14_explainability_review.py`; the exact predictions, model identifiers, checkpoint hashes, image hashes, outputs and runtime are preserved in `evidence/gradcam_validation_examples.csv` and `evidence/gradcam_validation_generation.json`.

The explanation target is each checkpoint's archived predicted class. Figures show the 128 × 128 input image, normalized Grad-CAM heatmap and overlay for the same two examples under both flip conditions. A Grad-CAM map is a model- and target-dependent visualization of class-score gradients at the specified final spatial feature block. It is not a segmentation, proof of clinical reasoning, evidence of correct anatomical localization, or proof of diagnostic correctness. These illustrative examples were not used to tune a model, choose an experiment, or set the ROI.

**Figure 30.** [ResNet18 Grad-CAM, false directory label](../figures/gradcam/gradcam_resnet18_false_validation.png). The two rows compare the no-flip and horizontal-flip conditions for the same validation image; the row annotations retain the archived prediction and target class.

**Figure 31.** [ResNet18 Grad-CAM, true directory label](../figures/gradcam/gradcam_resnet18_true_validation.png). Same-image comparison across both flip conditions for the selected validation example.

**Figure 32.** [EfficientNet-B0 Grad-CAM, false directory label](../figures/gradcam/gradcam_efficientnet_b0_false_validation.png). Same-image comparison across both flip conditions for the selected validation example.

**Figure 33.** [EfficientNet-B0 Grad-CAM, true directory label](../figures/gradcam/gradcam_efficientnet_b0_true_validation.png). Same-image comparison across both flip conditions for the selected validation example.

**Figure 34.** [MobileNetV2 Grad-CAM, false directory label](../figures/gradcam/gradcam_mobilenet_v2_false_validation.png). Same-image comparison across both flip conditions for the selected validation example.

**Figure 35.** [MobileNetV2 Grad-CAM, true directory label](../figures/gradcam/gradcam_mobilenet_v2_true_validation.png). Same-image comparison across both flip conditions for the selected validation example.

The table gives the archived validation predictions used to preserve the example provenance. It distinguishes each original path-like image ID and dataset-relative source path from the final partition recorded in the split manifest; both examples are in the validation partition despite the original paths containing `train`. Figures 30–35 carry the same three-part provenance annotation. Full precision, archived logits and probabilities, thresholds, generated logits/probabilities, target-layer names, output paths and checkpoint hashes are in the bundled CSV/JSON evidence records.

| Architecture / flip condition | Experiment ID | Original image ID | Original dataset-relative path | Directory label (true value) | Archived prediction (class; P(label 1)) | CAM target / layer | Final partition (split manifest) |
|---|---|---|---|---|---|---:|---|
| ResNet18 / No flip | `resnet18_no_flip_84379f5ec71e` | `cardiomegaly_set/train/false/10` | `cardiomegaly_set/train/false/10.png` | false (0) | 0; 0.0000533968 | 0 / `layer4.1` | validation |
| ResNet18 / No flip | `resnet18_no_flip_84379f5ec71e` | `cardiomegaly_set/train/true/1000` | `cardiomegaly_set/train/true/1000.png` | true (1) | 1; 0.9864969850 | 1 / `layer4.1` | validation |
| ResNet18 / Horizontal flip | `resnet18_horizontal_flip_06a436565256` | `cardiomegaly_set/train/false/10` | `cardiomegaly_set/train/false/10.png` | false (0) | 0; 0.0046021091 | 0 / `layer4.1` | validation |
| ResNet18 / Horizontal flip | `resnet18_horizontal_flip_06a436565256` | `cardiomegaly_set/train/true/1000` | `cardiomegaly_set/train/true/1000.png` | true (1) | 1; 0.9763216376 | 1 / `layer4.1` | validation |
| EfficientNet-B0 / No flip | `efficientnet_b0_no_flip_172a343a928e` | `cardiomegaly_set/train/false/10` | `cardiomegaly_set/train/false/10.png` | false (0) | 0; 0.0703237504 | 0 / `features.8` | validation |
| EfficientNet-B0 / No flip | `efficientnet_b0_no_flip_172a343a928e` | `cardiomegaly_set/train/true/1000` | `cardiomegaly_set/train/true/1000.png` | true (1) | 1; 0.6421200037 | 1 / `features.8` | validation |
| EfficientNet-B0 / Horizontal flip | `efficientnet_b0_horizontal_flip_6a975bd7d674` | `cardiomegaly_set/train/false/10` | `cardiomegaly_set/train/false/10.png` | false (0) | 0; 0.0394201726 | 0 / `features.8` | validation |
| EfficientNet-B0 / Horizontal flip | `efficientnet_b0_horizontal_flip_6a975bd7d674` | `cardiomegaly_set/train/true/1000` | `cardiomegaly_set/train/true/1000.png` | true (1) | 1; 0.5766369104 | 1 / `features.8` | validation |
| MobileNetV2 / No flip | `mobilenet_v2_no_flip_42c7dd238088` | `cardiomegaly_set/train/false/10` | `cardiomegaly_set/train/false/10.png` | false (0) | 0; 0.0492404066 | 0 / `features.18` | validation |
| MobileNetV2 / No flip | `mobilenet_v2_no_flip_42c7dd238088` | `cardiomegaly_set/train/true/1000` | `cardiomegaly_set/train/true/1000.png` | true (1) | 1; 0.9046092629 | 1 / `features.18` | validation |
| MobileNetV2 / Horizontal flip | `mobilenet_v2_horizontal_flip_98e1f9823674` | `cardiomegaly_set/train/false/10` | `cardiomegaly_set/train/false/10.png` | false (0) | 0; 0.0769883692 | 0 / `features.18` | validation |
| MobileNetV2 / Horizontal flip | `mobilenet_v2_horizontal_flip_98e1f9823674` | `cardiomegaly_set/train/true/1000` | `cardiomegaly_set/train/true/1000.png` | true (1) | 1; 0.8751240373 | 1 / `features.18` | validation |

### 14.6.2 CAR, frozen ROI identity and researcher-reported verbal approval

CAR scoring is implemented in `src/cardiomegaly/explainability/car.py` and the validation-only pipeline in `src/cardiomegaly/explainability/pipeline.py`. For a normalized activation map \(A\) and binary ROI mask \(M\), the calculation is:

\[\mathrm{CAR}(A,M)=\frac{\sum_{i,j}A_{ij}M_{ij}}{\sum_{i,j}A_{ij}+\epsilon}.\]

The positive epsilon stabilizer and the existing zero-activation/empty-mask behavior were not changed. CAR is an activation-distribution proxy for a particular model and predicted class within a fixed mask. It is not anatomical segmentation, does not demonstrate cardiac localization, and does not establish diagnostic correctness or clinical utility.

#### Approval evidence and configuration identity

The researcher reports that the reviewer verbally agreed to Narrow Candidate 1 after reviewing the methodology and visual evidence. The approval is recorded as **approved on the basis of researcher-reported verbal confirmation**, with approval provenance `researcher_attestation` and scope “Narrow Candidate 1 for exploratory CAR analysis.” The record-entry date is 2026-11-20; the actual review date is undocumented. Reviewer name, qualifications, affiliation and written signature were not supplied. No reviewed-image IDs were supplied, and the record does not claim that all 40 sampled training images—or any specified set—were individually reviewed. This is not signed documentary approval or independent corroboration.

The original provisional record was preserved. Its historical configuration hash `536a5a4987b1d02a89a3161748233b21ab68d9f469d501ae96964d924381927d` and raw candidate JSON file hash `4930fa7a7744d8538a420a847af1e30a0f2106daa1cbea6e71632f756998e413` were verified against their original records. The old schema-1 canonical hash includes provisional status and review/approval fields; it remains a historical identifier, not the new geometry identity.

The version-2 hashing migration separates (1) immutable geometry, (2) CAR configuration and (3) approval evidence. Geometry identity includes the coordinate convention, dimensions, ellipse and derived raster metrics. The frozen Narrow Candidate 1 geometry SHA-256 is `d1db22cea497c25b32c3b1c0d74dfaa7fc78e71197838b05a515cfcf85d2e845`. The CAR configuration hash additionally binds the formula and epsilon but excludes approval metadata; the frozen configuration SHA-256 is `0680d0c5e7e6c55b241cef0ccf48a36a35ae346ca5a8483b9664d4c575ae192b`. The versioned approval record separately hashes its evidence, limitations and geometry/configuration bindings (SHA-256 `38f55d1773fc87b12f53dbbb240e3bf9400e765f06cf54004d0c605c8db8adc3`). Legacy schema-1 records continue to load with their original hashes; downstream checks must distinguish the historical hash, geometry hash, CAR configuration hash and approval-record hash.

The frozen configuration is `results/car/roi_review/final_human_review/frozen_narrow_candidate_1.json`; the separate approval record is `results/car/roi_review/final_human_review/researcher_reported_verbal_approval.json`. The earlier `candidate_configuration.json`, original blank review form, manifests and 126/126 integrity record were not rewritten. Narrow Candidate 1 is 128 × 128, center `(0.50, 0.58)`, radii `(0.28, 0.32)`, 4,540 pixels, 27.7099609375% geometric coverage, and inclusive bounds x=28–99/y=34–114. The ROI development comparison remains available in `results/car/roi_review/candidate_8f542b6a550b/second_review/geometry_comparison.md` and `.json`; geometric coverage is not cardiac-silhouette coverage.

#### Validation-only data, execution and outputs

Before CAR, the frozen geometry, approval binding, historical hashes, dataset split, archived prediction IDs/paths/labels/thresholds, source-image hashes and all six checkpoint hashes/state dictionaries were verified. Each condition had 444 prediction rows aligned exactly to the split manifest. All 444 source images used for CAR were from the final validation partition (222 per literal directory label) and were hash-verified; no held-out test image was opened. The split-manifest SHA-256 is `12f2eca66411719680e6da0659a36e45e9def46cdf9e683e3d0f3e7cc70fb59a`.

The two retained Grad-CAM examples preserve their original image IDs and dataset-relative paths—`cardiomegaly_set/train/false/10` and `cardiomegaly_set/train/true/1000`—while the split manifest assigns both to `final_partition=validation` (their recorded `original_partition` is `train`). Table 14.1 and Figures 30–35 retain that distinction. The CAR representative contact sheet reuses those same examples; it does not select or substitute images.

CAR was computed for all six existing conditions using the frozen checkpoints and archived prediction records. The pipeline generated 2,664 per-image Grad-CAM forward/gradient passes to calculate activation maps and verified their predicted class/probability against saved prediction outputs; this was not a rerun of classification evaluation. Training, retraining, checkpoint modification, classification metric changes, model selection, threshold tuning, Stage 13 analysis and held-out test evaluation did not occur. Per-image CSVs, the combined 2,664-row file, run summary, output hashes and execution provenance are retained under `results/car/analysis/20261120T145139Z_d1db22cea497/`.

| Model | Training condition | n | Mean CAR | Median [Q1, Q3] | Observed range |
|---|---|---:|---:|---:|---:|
| ResNet18 | No flip | 444 | 0.3638 | 0.3756 [0.3413, 0.4009] | 0.1281–0.5275 |
| ResNet18 | Horizontal flip | 444 | 0.3605 | 0.3687 [0.3320, 0.3987] | 0.1139–0.5150 |
| EfficientNet-B0 | No flip | 444 | 0.4075 | 0.4249 [0.3263, 0.4990] | 0.0490–0.7436 |
| EfficientNet-B0 | Horizontal flip | 444 | 0.4000 | 0.4205 [0.3279, 0.4893] | 0.0448–0.6794 |
| MobileNetV2 | No flip | 444 | 0.5171 | 0.5289 [0.4492, 0.5995] | 0.0821–0.8140 |
| MobileNetV2 | Horizontal flip | 444 | 0.5193 | 0.5336 [0.4385, 0.6234] | 0.0701–0.7981 |

#### Protocol-specified no-flip contrasts

The existing CAR protocol specifies no-flip CAR contrasts between TP and FN and between TN and FP for each architecture. These six two-sided Mann–Whitney U tests use a tie-corrected normal approximation with continuity correction and Bonferroni family size six (\(\alpha=0.00833\)). The tests were applied to validation data, which had already informed model selection; results are therefore selection-affected and should be treated as exploratory validation evidence, not independent confirmation. No inferential six-condition or flip-versus-no-flip comparison was prespecified or performed. The augmentation summaries below are descriptive only.

| Model | Contrast | n A / n B | Median A [Q1, Q3] | Median B [Q1, Q3] | U | p | Bonferroni-adjusted p |
|---|---|---:|---:|---:|---:|---:|---:|
| ResNet18 | TP vs FN | 169 / 53 | 0.3795 [0.3526, 0.3973] | 0.3592 [0.3093, 0.4024] | 5,271 | 0.05223 | 0.31337 |
| ResNet18 | TN vs FP | 160 / 62 | 0.3713 [0.3402, 0.3980] | 0.3862 [0.3511, 0.4097] | 4,150 | 0.05938 | 0.35627 |
| EfficientNet-B0 | TP vs FN | 170 / 52 | 0.4600 [0.3647, 0.5328] | 0.3256 [0.2633, 0.4285] | 6,332 | 0.00000240 | 0.00001442 |
| EfficientNet-B0 | TN vs FP | 152 / 70 | 0.4223 [0.3374, 0.4844] | 0.4240 [0.3223, 0.4694] | 5,550 | 0.60577 | 1.00000 |
| MobileNetV2 | TP vs FN | 154 / 68 | 0.4777 [0.4076, 0.5363] | 0.5578 [0.4940, 0.6278] | 2,901 | 0.0000001210 | 0.0000007260 |
| MobileNetV2 | TN vs FP | 163 / 59 | 0.5876 [0.5348, 0.6419] | 0.4485 [0.3244, 0.4944] | 8,205 | 0.000000000000000950 | 0.000000000000005700 |

The three adjusted p-values below 0.05 are descriptive inferential outputs of the specified validation contrasts; they do not establish clinical localization, diagnostic performance, causal effects or test-set generalization. No separate effect-size or confidence-interval procedure was specified or added.

The flip-minus-no-flip mean CAR differences were -0.0033 for ResNet18, -0.0074 for EfficientNet-B0 and +0.0022 for MobileNetV2. These are aggregate descriptive differences only; no inferential augmentation test was run.

**Figure 41.** [CAR distributions across the six validation conditions](../figures/car/condition_distributions.png). Box ranges, medians and observed extrema are computed from the 444 per-image values in each condition.

**Figure 42.** [Protocol-specified no-flip group contrasts](../figures/car/no_flip_planned_contrasts.png). Comparisons are validation-only and selection-affected.

**Figure 43.** [Descriptive horizontal-flip versus no-flip mean differences](../figures/car/augmentation_descriptive_differences.png). No inferential augmentation comparison was performed.

**Figure 44.** [Representative CAR examples across the six validation conditions](../figures/car/representative_examples.png). The compact two-example-by-six-condition layout shows per-image CAR values and Grad-CAM overlays with the fixed ROI; original `train` paths and final validation partition are distinguished.

The initial CAR run completed the six condition CSVs, statistics and three aggregate plots, then stopped at contact-sheet generation because the representative-ID mapping was passed incorrectly. The outputs were checked for completeness and provenance; report finalization reused the already retained Grad-CAM assets for the same two manifest-verified validation images and did not recompute CAR or classification predictions. PDF inspection later found that the original 12-row contact sheet was clipped in the report. It was replaced by a compact two-example-by-six-condition grid using the same existing validation overlays and per-image CAR CSV rows; the guarded refresh verified the output integrity manifest, geometry/approval binding and validation provenance, then updated the figure hashes. No CAR values or model predictions were recomputed. The final run inventory is `results/car/analysis/20261120T145139Z_d1db22cea497/output_integrity_manifest.json`; report tables and figure hashes are listed in `docs/comprehensive_report/evidence/car_report_tables.json` and `car_report_visuals.json`.

The fixed ellipse uses normalized pixel-center coordinates \(u_x=\frac{x}{W-1}\) and \(u_y=\frac{y}{H-1}\). Included centers satisfy:

\[\left(\frac{u_x-c_x}{r_x}\right)^2+\left(\frac{u_y-c_y}{r_y}\right)^2\leq1.\]

The mask is identical for every image and does not adapt to anatomy. Geometric mask coverage is the fraction of all image pixel centers inside the ellipse; it is not measured heart coverage. No expert segmentation masks or anatomical overlap validation are available.

The sampling manifest records 40 training-partition images (20 per literal directory label, `false` and `true`) and seed 42. That package documents the geometry-development sample; no reviewed-image IDs were supplied in the verbal approval record, and this report does not imply that all 40 images were individually reviewed. Its integrity report records PASS and 126/126 package-artifact hash matches. The initial and final sample manifests are byte-identical (SHA-256 `da63f02c8528ad809afe1c90f03af31cf9e2472187c51f60220974f925ecbffe`); their row-level ROI fields describe the Existing Candidate, not the final Narrow Candidate 1. The source package, manifests and original blank review form were not rewritten.

**Figure 36.** [Three candidate geometries on a false-label training image](../figures/roi/roi_candidate_geometry_false_1409.png). The original is compared with the Existing Candidate, Narrow Candidate 1 and Narrow Candidate 2; overlays are visual aids, not segmentations.

**Figure 37.** [Three candidate geometries on a true-label training image](../figures/roi/roi_candidate_geometry_true_2023.png). The same image and center are used for each geometry.

**Figure 38.** [Narrow Candidate 1 overlay, false-label training example](../figures/roi/roi_final_overlay_false_1090.png). This full-size review image shows the original and the proposed fixed ellipse.

**Figure 39.** [Narrow Candidate 1 overlay, true-label training example](../figures/roi/roi_final_overlay_true_2023.png). This is a separate training sample from the other operational directory label.

**Figure 40.** [Overview of all 40 training-partition ROI review samples](../figures/roi/roi_contact_sheet_40_training_samples.png). Each card pairs an original with its Narrow Candidate 1 overlay; the 20 `false` and 20 `true` records are identified by their exact image IDs.

Figures 36–40 preserve review visuals generated while the candidate record was provisional. Any embedded `PROVISIONAL` text records the status at image-generation time; it does not override the subsequent, separately recorded frozen configuration and verbal-approval evidence.

The historical provisional configuration remains unchanged and is not the frozen configuration. The version-2 frozen configuration and separate approval record bind the exact geometry and CAR settings; a geometry or CAR-setting change requires a new configuration hash and a new approval decision for that exact identity.

> **HUMAN REVIEW STATUS: APPROVED ON THE BASIS OF RESEARCHER-REPORTED VERBAL CONFIRMATION; NO SIGNED DOCUMENTARY EVIDENCE**

> **CAR STATUS: COMPLETED FOR VALIDATION DATA ONLY; INTERPRETATION REMAINS EXPLORATORY AND SELECTION-AFFECTED**

#### Reviewer assessment and approval form

This is the original documentary form and remains unfilled. The separate versioned approval record captures the researcher's report of verbal confirmation without inventing reviewer identity, qualification, affiliation, review date, reviewed-image IDs, or signature.

| Review item | Proposed configuration / reviewer entry |
|---|---|
| Historical candidate configuration SHA-256 | `536a5a4987b1d02a89a3161748233b21ab68d9f469d501ae96964d924381927d` |
| Raw candidate JSON file SHA-256 | `4930fa7a7744d8538a420a847af1e30a0f2106daa1cbea6e71632f756998e413` |
| Frozen geometry SHA-256 | `d1db22cea497c25b32c3b1c0d74dfaa7fc78e71197838b05a515cfcf85d2e845` |
| Frozen CAR configuration SHA-256 | `0680d0c5e7e6c55b241cef0ccf48a36a35ae346ca5a8483b9664d4c575ae192b` |
| Approval record SHA-256 | `38f55d1773fc87b12f53dbbb240e3bf9400e765f06cf54004d0c605c8db8adc3` |
| Reviewer name | ____________________ |
| Professional role / relevant experience | ____________________ |
| Affiliation, if applicable | ____________________ |
| Date of review | ____________________ |
| Is this ROI acceptable for the intended exploratory research analysis? | [ ] Yes  [ ] No  [ ] Uncertain |
| Decision for this exact configuration | [ ] Approved  [ ] Approved with modifications  [ ] Not approved |
| Do you approve use of this exact configuration for CAR analysis? | [ ] Yes  [ ] No |
| Comments, concerns, or required modifications | ____________________ |
| Additional comments | ____________________ |
| Reviewer signature / documented confirmation reference | ____________________ |

Any future geometry modification requires a new geometry identity and a separate approval decision bound to that identity. The blank form above is preserved as the original historical form; the subsequent approval is recorded separately as researcher-reported verbal confirmation. Its missing reviewer and review-date details are explicit evidence limitations, not values inferred from the blank form. The schema-2 frozen configuration and approval binding were verified before CAR execution; the historical provisional hash remains unchanged and is not reused as the new geometry or configuration hash.

### 14.6.3 Efficiency profiling

`src/cardiomegaly/efficiency/profiling.py` and `scripts/profile_efficiency.py` implement parameter counting, Torch FX estimates of scoped Conv2d/Linear operations, checkpoint-size and recorded training-time aggregation, and optional forward-only inference latency. The methodology is described in `docs/decisions/005-efficiency-profiling.md`; synthetic arithmetic and CPU FX smoke-test coverage is recorded in `docs/PROJECT_STATUS.md`. No verified comparative MAC/FLOP, checkpoint-size or inference-latency result was found in retained outputs. GPU-memory profiling is unresolved. Logged epoch durations describe training time, not inference benchmarking; checkpoint byte sizes, if present in run artifacts, are not a comparative efficiency result.

## 14.7 Reproducibility and source-tracking correction

The repository records a source-tracking correction that anchored the root `data/` ignore pattern so `src/cardiomegaly/data/` modules could be tracked, with the eight source modules restored and verified against source-package hashes. Later formatting changed a trailing blank line in package initializers and updated the package manifest hash. The code/source correction is a software-integrity event, not a scientific-method change.

The training environment snapshot and source package are provenance evidence, but they do not prove that the local current worktree is identical to the training snapshot. Claims about reproducibility should report the recorded revision, manifest hashes, runtime metadata, and this discrepancy.

## 14.8 Additional auxiliary activity and evidence limits

`scripts/visualize_preprocessing.py` produced `results/figures/preprocessing/preprocessing_comparison.png`, a preprocessing comparison/QC illustration, not a model-performance result. The saved state of `cloud/kaggle/cardiomegaly_research.ipynb` has no recorded cell executions or outputs. It is not evidence that the archived training runs were executed. Actual training is evidenced by the six individual run archives: `cloud/kaggle/experiment_exports/resnet18_no_flip_84379f5ec71e.zip`, `cloud/kaggle/experiment_exports/resnet18_horizontal_flip_06a436565256.zip`, `cloud/kaggle/experiment_exports/efficientnet_b0_no_flip_172a343a928e.zip`, `cloud/kaggle/experiment_exports/efficientnet_b0_horizontal_flip_6a975bd7d674.zip`, `cloud/kaggle/experiment_exports/mobilenet_v2_no_flip_42c7dd238088.zip` and `cloud/kaggle/experiment_exports/mobilenet_v2_horizontal_flip_98e1f9823674.zip`. Each retains a 15-epoch history and run metadata; these archives, not the notebook, are the training execution evidence.

The Stage 4 compatibility record in `RESEARCH_LOG.md` reports a successful load-only check of all six checkpoints, including architecture and strict state-dictionary compatibility. The verifier is `cloud/kaggle/validation_compatibility_staging/validation_checkpoint_compatibility.py`; the reported compatibility output was `/kaggle/working/validation_checkpoint_compatibility.json`. This was not inference. Checkpoint recovery and resume behavior are implemented and covered by historical synthetic tests; `docs/PROJECT_STATUS.md` documents Phase 1/Phase 2 recovery behavior and later CUDA RNG/device-compatibility corrections. The existence of recovery checkpoints in run archives does not establish that a research run was resumed from one.

Historical software checks are reported in `docs/PROJECT_STATUS.md`, not rerun for this report. The later synthetic suite is recorded as 201 tests passed with 85% branch coverage; Ruff lint, formatting checks (99 files), mypy (54 source files), and both configured pre-commit hooks were also recorded as passing. An earlier focused efficiency run records 22 tests and 3 subtests passed. These are point-in-time records; they do not establish current-environment results or module-specific research-data tests, and synthetic tests did not use held-out images.

`results/reports/statistical_analysis.md` is an earlier `NOT_RUN` template that says it awaits test exports. It is stale as a current Stage 13 status source; the later Stage 13 provenance and analysis records govern that activity. The local private source package also remains a historical package revision: `cloud/kaggle/private_upload/source_package/source_manifest.json` records commit `862b348bd0123006a8977fa732a9ef9b67d1b305`, and the local package contains five unmanifested bytecode files: `cloud/kaggle/private_upload/source_package/src/cardiomegaly/__pycache__/__init__.cpython-313.pyc`, `cloud/kaggle/private_upload/source_package/src/cardiomegaly/data/__pycache__/__init__.cpython-313.pyc`, `cloud/kaggle/private_upload/source_package/src/cardiomegaly/data/__pycache__/configuration.cpython-313.pyc`, `cloud/kaggle/private_upload/source_package/src/cardiomegaly/data/__pycache__/dataset.cpython-313.pyc` and `cloud/kaggle/private_upload/source_package/src/cardiomegaly/data/__pycache__/preprocessing.cpython-313.pyc`. This is an unresolved packaging discrepancy, not evidence that any source was changed in this report update.
