# Research Question, Contribution, and Provisional Manuscript Outline

**Status:** Planning document only. It is not an abstract or manuscript.
No results, model-selection decisions, data, or experiments were changed.
Stage 13 predictions originated in the first authorized inference attempt;
canonical IDs were corrected offline before the accepted analysis, without
rerunning inference.

## 1. Central research question

> On the project's supplied, balanced binary-labelled chest X-ray dataset,
> how do ResNet18, EfficientNet-B0, and MobileNetV2 trained under the two
> horizontal-flip conditions compare in discrimination, classification at
> the prespecified 0.5 threshold, and probability calibration, and what
> prespecified paired image-level architecture comparisons are supported
> within each flip condition?

This is a dataset-specific technical question. It does not ask whether a
model is clinically effective, generalizes to other institutions or
populations, or performs independently at the patient level. Patient-level
independence remains **UNKNOWN**. “Positive” and “negative” refer to the
project's operational directory-label mapping; negative must not be called
clinically normal without further provenance evidence.

The six conditions are three architectures crossed with horizontal flip
enabled/disabled. All training conditions also used the shared rotation and
brightness/contrast augmentation. The prespecified inferential comparisons
are the three architecture pairs separately within each flip condition.
Flip/no-flip effects remain descriptive; there is no inferential augmentation
effect claim.

## 2. Research objectives

### Primary objective

Compare all six completed architecture/flip conditions on the frozen
1,114-image held-out partition using discrimination metrics and prespecified
paired architecture comparisons. Report the full six-model results without
using test results to change selection or claim a newly selected winner.

**Supporting experiment:** all six locked `best_overall.pth` checkpoints;
Stage 13 corrected prediction exports and paired DeLong analyses.

### Secondary objectives

1. **Describe fixed-threshold classification at 0.5.** Report accuracy,
   precision, sensitivity, specificity, F1, confusion counts, FPR and FNR
   for each model.
   - Supporting experiment: all six models evaluated at the frozen threshold.
2. **Compare probability-calibration summaries.** Report ECE/MCE, Brier
   score, log loss and reliability-bin outputs for all six models, keeping
   metric-specific rankings distinct.
   - Supporting experiment: all six test predictions and the fixed
     ten-bin calibration analysis.
3. **Quantify prespecified paired model differences.** Report paired DeLong
   tests for ROC-AUC and exact McNemar tests for threshold-0.5 correctness,
   with the frozen Bonferroni correction across the six architecture-pair
   comparisons in each test family.
   - Supporting experiment: three architecture pairs within each of two
     flip conditions; 2,000 paired image-level bootstrap resamples are also
     available for specified uncertainty intervals.
4. **Describe validation behavior and checkpoint selection context.** Summarize
   six validation experiments, their validation-selected checkpoints and
   training histories; clearly mark validation results as selection-affected
   and exploratory.
   - Supporting experiment: 444-image validation set, six training histories,
     validation metrics, calibration and error-analysis artifacts.

These objectives only describe analyses already completed. Do not add a
new augmentation significance test, patient-clustered inference, subgroup
analysis, prevalence adjustment, or external-validation objective without a
new protocol and authorization.

## 3. Defensible contribution

### Strongest scientific contribution

A transparent, dataset-specific comparison of three CNN architectures under
two training horizontal-flip conditions, reporting image-level
discrimination, fixed-threshold classification, calibration, and
prespecified paired architecture comparisons on one supplied held-out
partition. Interpret results as exploratory performance on this particular
balanced sample, with dataset identity and binary-label provenance
unresolved.

### Methodological contribution

The study defines a controlled six-condition comparison with shared
preprocessing/training settings, validation-based checkpoint selection,
fixed-threshold test evaluation, separate discrimination/calibration
reporting, and a prespecified paired statistical procedure. It also
distinguishes architecture comparisons from descriptive flip/no-flip
contrasts.

### Reproducibility contribution

The project preserves a source-package manifest, run provenance, effective
configuration, checkpoint hashes, experiment lock, test authorization,
prediction/export-correction metadata, analysis metadata and output
inventories. It documents the Git base-revision caveat and the distinct
first inference attempt, offline correction, and final analysis.

### Evaluation contribution

The completed Stage 13 analysis reports all six frozen models on 1,114
manifest-matched rows at threshold 0.5, with common image order and labels,
calibration summaries, confusion counts, paired DeLong/McNemar tests, and
paired image-level bootstrap outputs. These records establish reproducible
analysis of the accepted prediction exports, not patient independence,
clinical ground truth, external validation, or correct source-label
provenance.

No claim of novelty is established. Conduct and document a systematic
literature review before using “novel,” “first,” or similar language.

## 4. Provisional titles

1. **A Dataset-Specific Comparison of ResNet18, EfficientNet-B0, and
   MobileNetV2 With and Without Horizontal-Flip Augmentation for Chest
   X-Ray Classification**
   - Most explicit about the comparison and bounded dataset scope. “Dataset-
     specific” avoids implying external validation. Recommended title.
2. **Discrimination, Threshold-Based Classification, and Calibration of
   Three CNN Architectures Under Two Horizontal-Flip Conditions on a
   Chest X-Ray Dataset**
   - Emphasizes measured outcome dimensions and the experimental factor;
     avoids architecture superiority language.
3. **Image-Level Evaluation of ResNet18, EfficientNet-B0, and MobileNetV2
   for Binary-Labeled Chest X-Ray Classification**
   - Makes the unit of analysis and operational label nature visible, but
     does not signal the flip comparison in the title.
4. **Comparing Three Convolutional Neural Networks and Horizontal-Flip
   Training Augmentation on a Balanced Chest X-Ray Classification Dataset**
   - Concise and explicit about balance and augmentation; “balanced” must
     not be construed as population prevalence.
5. **A Reproducible Six-Condition CNN Comparison for Dataset-Specific
   Chest X-Ray Classification**
   - Highlights provenance and design rather than performance; it is less
     informative about the architectures and augmentation in the title.

**Recommendation:** Title 1. In the manuscript, describe the dataset as the
“project’s supplied 5,552-image binary-labelled dataset, referenced to
Zenodo record 10.5281/zenodo.17937122” and state that local archive identity
was not byte-verified. Do not imply confirmed identity, clinical label
validity, clinical validation, or generalization.

## 5. Detailed manuscript outline

The outline is a writing plan. “Evidence required” names artifacts to consult;
it does not authorize publishing restricted files. All numbers should be
rechecked against the machine-readable output immediately before drafting.

### 1. Abstract

- **Purpose:** Summarize the bounded research question, six-condition
  design, dataset scope, evaluation methods, principal metric-specific
  findings, and limitations.
- **Subsections/content:** Background; objective; design/data; models and
  measures; results; conclusion. State image-level evaluation, balanced
  sample, and unresolved patient independence in concise form.
- **Evidence/files:** [`02_methodology_and_implementation.md`](02_methodology_and_implementation.md);
  [`03_model_training_and_experiments.md`](03_model_training_and_experiments.md);
  [`05_independent_test_evaluation.md`](05_independent_test_evaluation.md);
  [`06_scientific_findings_and_limitations.md`](06_scientific_findings_and_limitations.md);
  final Stage 13 report.
- **Tables/figures:** None in abstract.
- **Limitations:** No clinical or external-validation claim; patient
  independence **UNKNOWN**; disclose 557/557 balance, unknown prevalence,
  unresolved dataset/label provenance, and offline ID correction where
  required by venue abstract rules.

### 2. Keywords

- **Purpose:** Enable accurate indexing.
- **Provisional terms:** Chest radiography; image classification;
  convolutional neural networks; ResNet18; EfficientNet-B0; MobileNetV2;
  data augmentation; calibration; reproducibility.
- **Evidence/files:** Research question and model methods.
- **Tables/figures:** None.
- **Limitations:** Avoid “clinical validation,” “screening,” and
  “patient-level” terms that overstate evidence. Include “cardiomegaly”
  only if the dataset-label meaning is clearly qualified.

### 3. Introduction

- **Purpose:** Explain the technical problem, comparison rationale and
  bounded contribution.
- **Subsections:** Chest X-ray classification context; CNN comparison and
  augmentation motivation; calibration alongside discrimination; study
  question and objectives.
- **Evidence/files:** Wang et al. (2017) source paper; Zenodo record;
  `docs/references.md`; source package model definitions; systematic
  literature review to be completed.
- **Tables/figures:** Optional Fig. 1 workflow overview.
- **Limitations:** Do not call the comparison novel before a systematic
  review. Do not describe the derivative as confirmed NIH membership or
  imply clinically validated targets.

### 4. Related Work

- **Purpose:** Establish prior work and justify the comparison without
  unsupported novelty.
- **Subsections:** NIH ChestX-ray8/ChestX-ray14 and report-derived labels;
  transfer learning/CNN classification; augmentation in chest X-ray work;
  calibration and paired evaluation.
- **Evidence/files:** Wang et al. (2017), Zenodo record, existing
  `docs/references.md`, and additional independently verified primary
  literature to be gathered.
- **Tables/figures:** Optional literature comparison table only after
  systematic search and citation verification.
- **Limitations:** The current reference list is incomplete for all
  architectures and methods. Do not invent references or portray the NIH
  source paper as validating this binary derivative.

### 5. Dataset and Data Provenance

- **Purpose:** Describe the supplied data, partitioning and limitations
  sufficient for readers to understand the experimental sample.
- **Subsections:** Zenodo description and local archive status; directory
  labels and operational encoding; counts/dimensions; local integrity audit;
  split manifest and later validation split; patient-ID mapping;
  provenance/license/ethics caveats.
- **Evidence/files:** [`01_dataset_and_data_provenance.md`](01_dataset_and_data_provenance.md);
  [`09_dataset_identity_label_provenance_and_licensing.md`](09_dataset_identity_label_provenance_and_licensing.md);
  `docs/data_card.md`; audit report/image manifest; split manifest;
  package manifests.
- **Tables/figures:** Table 1 dataset counts (false/true and partitions);
  optional Fig. 2 record-accounting diagram from manifest counts only.
- **Limitations:** 557 positive/557 negative test images; prevalence unknown;
  source archive not locally available for MD5 check; binary-label creation
  and negative-class clinical meaning unknown; original patient grouping
  unknown; no patient-level independence claim. Distinguish NIH source
  terms from Zenodo’s declared CC BY 4.0 and unresolved derivative rights.

### 6. Methodology

- **Purpose:** Specify preprocessing, architectures, loss, training and
  evaluation pipeline.
- **Subsections:** Input validation and grayscale-to-RGB handling;
  normalization; shared and condition-specific augmentation; model
  initialization/heads; two training phases; optimization/scheduler;
  validation/checkpoint selection; inference and prediction export.
- **Evidence/files:** [`02_methodology_and_implementation.md`](02_methodology_and_implementation.md);
  [`configs/experiment.toml`](../../configs/experiment.toml);
  `src/cardiomegaly/data/preprocessing.py`,
  `src/cardiomegaly/models/`,
  `src/cardiomegaly/training/`,
  `src/cardiomegaly/evaluation/`.
- **Tables/figures:** Table 2 shared model/training settings; Fig. 1
  workflow diagram.
- **Limitations:** Native 128x128 input; one seed; validation-based
  checkpoint selection; exact training replay across hardware is not
  established. Explain train/test split unit uncertainty.

### 7. Experimental Setup

- **Purpose:** Define the six conditions and frozen evaluation procedure.
- **Subsections:** 3 x 2 design; data partitions; primary/secondary decision
  recorded before test; checkpoint identities; frozen threshold; metrics;
  paired comparisons/multiplicity; software/hardware.
- **Evidence/files:** [`03_model_training_and_experiments.md`](03_model_training_and_experiments.md);
  `MODEL_SELECTION_DECISION.md`; experiment lock and authorization;
  run `artifact_provenance.json` files; analysis metadata.
- **Tables/figures:** Table 2 experiment matrix; optional Table 3 environment
  and provenance.
- **Limitations:** One run per condition; selection was validation-based;
  test set is balanced and patient grouping is unknown. Approved primary
  remains ResNet18 no-flip; approved secondary remains EfficientNet-B0
  no-flip. Test outcomes must not be used to claim that either was selected
  as statistically superior.

### 8. Results

- **Purpose:** Present observed validation and held-out sample results
  without causal or clinical overreach.
- **Subsections:** Training completion/history; validation performance;
  test performance; threshold confusion counts; protocol adherence and
  export-correction chronology.
- **Evidence/files:** [`04_validation_results_and_analysis.md`](04_validation_results_and_analysis.md);
  [`05_independent_test_evaluation.md`](05_independent_test_evaluation.md);
  training histories; Stage 13 per-model metrics/report; model-selection
  decision; lock/authorization.
- **Tables/figures:** Table 3 validation metrics; Table 4 test metrics;
  ROC and PR plots; six confusion matrices; optional existing validation
  training/validation curve figures.
- **Limitations:** Validation results are selection-affected. Test sample
  is balanced, real-world prevalence unknown, and image-level independence
  unresolved. Explicitly say predictions came from first inference attempt;
  failed stem-ID validation; canonical IDs were added offline and no
  inference rerun.

### 9. Calibration Analysis

- **Purpose:** Report probability-quality metrics separately from ranking
  and threshold classification.
- **Subsections:** Reliability-bin definition; ECE/MCE; Brier/log loss;
  validation versus test; metric-specific model comparisons.
- **Evidence/files:** Stage 13 `calibration/reliability_bins.csv`,
  calibration reliability SVG, per-model metrics; validation calibration
  archive and reports.
- **Tables/figures:** Table 5 calibration metrics; reliability diagram for
  all six models or clearly legible panels.
- **Limitations:** ECE/MCE are bin-dependent; observed test balance is not
  known real-world prevalence; no calibration was fitted on test data;
  no single model leads every calibration metric.

### 10. Statistical Analysis

- **Purpose:** Explain paired design, uncertainty and multiplicity.
- **Subsections:** Unit of resampling; DeLong test; exact McNemar; bootstrap
  CIs and undefined one-class draws; Bonferroni families; flip/no-flip
  descriptive-only rule.
- **Evidence/files:** `docs/validation_statistical_analysis_plan.md`;
  Stage 13 `statistics/paired_delong.csv`,
  `exact_mcnemar.csv`, `model_bootstrap_intervals.csv`,
  `paired_auc_accuracy_bootstrap.csv`,
  `src/cardiomegaly/statistics/analysis.py`.
- **Tables/figures:** Table 6 paired DeLong tests; Table 7 McNemar tests;
  optional forest plot of paired differences only if generated from existing
  interval outputs without additional unplanned analysis.
- **Limitations:** Image-level resampling/tests cannot account for
  unknown patient clustering. Significance is not clinical importance or
  equivalence. Validation tests are exploratory due to checkpoint selection.

### 11. Discussion

- **Purpose:** Interpret architecture trade-offs in direct relation to the
  question and prior work.
- **Subsections:** Discrimination versus threshold behavior; metric-specific
  calibration; paired comparison interpretation; relation to literature;
  practical meaning limited to dataset-specific computational evidence.
- **Evidence/files:** Stage 13 report, validation comparison, claim-evidence
  matrix and verified literature.
- **Tables/figures:** Refer to Tables 3–7 and Figs. 3–8; no new
  unverified figure.
- **Limitations:** ResNet18 no-flip remains the approved primary and
  EfficientNet-B0 no-flip the approved secondary based on the prior
  validation decision. Test results are not selection evidence. Avoid
  clinical explanations unsupported by labels or patient metadata.

### 12. Limitations

- **Purpose:** Make study validity boundaries prominent and specific.
- **Subsections:** Dataset identity; binary-label provenance; patient
  grouping/leakage; class balance/prevalence; single seed; validation
  selection; no external clinical validation; calibration transport;
  Stage 13 ID correction; ethics and rights.
- **Evidence/files:** [`06_scientific_findings_and_limitations.md`](06_scientific_findings_and_limitations.md);
  [`09_dataset_identity_label_provenance_and_licensing.md`](09_dataset_identity_label_provenance_and_licensing.md);
  [`10_publication_readiness_assessment.md`](10_publication_readiness_assessment.md).
- **Tables/figures:** No figure required; optionally a concise limitations
  summary table if the venue supports it.
- **Limitations:** Explicitly preserve patient independence **UNKNOWN**,
  unknown real-world prevalence, unknown negative-class meaning, lack of
  independent external clinical validation, one seed, and unresolved
  rights/ethics. Do not omit these to shorten the paper.

### 13. Conclusion and Future Work

- **Purpose:** Answer only the dataset-specific technical question and
  identify evidence needed next.
- **Subsections:** Concise comparison summary; source/label/patient linkage
  work; external or patient-disjoint replication only as future authorized
  work.
- **Evidence/files:** Claim-to-evidence matrix; Stage 13 report; publication
  readiness assessment.
- **Tables/figures:** None beyond references to results.
- **Limitations:** No clinical efficacy, diagnostic validation, or
  patient-level generalization conclusion. Future work is not a result of
  the current study.

### 14. References

- **Purpose:** Provide traceable sources for methods, original NIH context,
  derivative dataset, model architectures, statistics and related work.
- **Subsections:** Dataset record; NIH source paper; model/method sources;
  statistical methods; literature context.
- **Evidence/files:** `docs/references.md`; Zenodo DOI
  10.5281/zenodo.17937122; Wang et al. 2017 DOI
  10.1109/CVPR.2017.369; Crossref publication record.
- **Tables/figures:** None.
- **Limitations:** Verify all bibliographic details, creator-name format,
  licensing language and missing architecture/method citations. The Box
  page did not expose authoritative NIH terms during this investigation.
  Do not invent an attribution requirement or legal conclusion.

## 6. Figures and tables plan

### Proposed tables

| Item | Content | Existing supporting inputs | Notes / missing inputs |
|---|---|---|---|
| Table 1 | Dataset composition: supplied train/test counts by literal directory label; project train/validation/test counts. | Split manifest, audit report, `01_dataset_and_data_provenance.md`. | Present as image records, not patients. Clarify `true`/`false` are directory labels; provenance and meaning unresolved. |
| Table 2 | Six-experiment matrix with architecture, flip condition, shared preprocessing/training, selected checkpoint ID. | `experiment.toml`, experiment lock, six provenance records, `03_model_training_and_experiments.md`. | Cite one seed and that flip is additional to other shared augmentation. Do not list checkpoint binaries in public supplement absent rights review. |
| Table 3 | Validation discrimination and threshold-0.5 results. | Verified validation archives/reports and decision record. | State n=444; validation selected checkpoints; exploratory/selection-affected. |
| Table 4 | Test discrimination, classification and confusion counts for all six models. | Stage 13 report and `metrics/per_model_metrics.csv`. | State n=1,114, class balance 557/557, threshold 0.5, image-level unit and unknown prevalence. |
| Table 5 | Validation/test calibration metrics (ECE/MCE/Brier/log loss; slope only where available). | Validation calibration outputs and Stage 13 per-model/reliability outputs. | Distinguish metric-specific leaders; report bin definition. |
| Table 6 | Paired DeLong comparisons. | `statistics/paired_delong.csv`. | Report raw/adjusted p, difference, test family alpha. |
| Table 7 | Exact McNemar comparisons. | `statistics/exact_mcnemar.csv`. | State no comparison passed correction; no equivalence claim. |
| Table 8 (optional) | Run environment, source-package hash, effective-config and manifest bindings. | Six artifact provenance records and analysis metadata. | Ensure no secrets or restricted internal paths are disclosed. |

### Proposed figures

| Figure | Content | Existing support | Readiness/caveat |
|---|---|---|---|
| Fig. 1 | Study workflow from supplied dataset/manifests through preprocessing, six runs, validation selection, locked test inference, offline export-ID correction, and corrected-export analysis. | Methodology/source code, notebook, lock/authorization, correction report and Stage 13 metadata. | Diagram can be prepared from existing records. Mark source identity/label provenance as unresolved; do not imply patient-level split or a second inference. |
| Fig. 2 (optional) | Dataset partition-count diagram. | Split manifest and audit reports. | Counts exist, but show image counts and literal labels only; not patient flow or verified archive lineage. |
| Fig. 3 | Training/validation loss and ROC-AUC curves across epochs/conditions. | `cloud/kaggle/experiment_exports/analysis_outputs/{all_training_history.csv,training_curve_diagnostics.csv,*_training_curves.png,validation_loss_comparison.png,validation_roc_auc_comparison.png}`. | Existing artifacts cover recorded histories. Verify labels/scales and source hash before reuse; validation checkpoint selection must be noted. |
| Fig. 4 | ROC curves, six models. | `plots/roc_curves.svg`; prediction exports. | Existing test plot. State same 1,114 balanced sample and image-level limitations. |
| Fig. 5 | Precision-recall curves, six models. | `plots/precision_recall_curves.svg`; prediction exports. | Existing test plot. AP is prevalence-sensitive; do not claim expected deployment AP. |
| Fig. 6 | Calibration reliability curves/bins, six models. | `plots/calibration_reliability.svg`, `calibration/reliability_bins.csv`. | Existing test plot. Report fixed ten equal-width bins; no recalibration. Balanced-sample calibration does not establish real-world calibration. |
| Fig. 7 | Six confusion matrices at threshold 0.5. | Six existing `plots/confusion_*.svg` files. | Existing test figures; label by architecture/condition and include class balance. |
| Fig. 8 (optional) | Overall metric comparison panels. | `plots/metric_comparison.svg`, `classification_comparison.csv`. | Existing artifact; preserve metric-specific interpretation, avoid an aggregated “winner.” |

### Figures not supported by current evidence

- Patient flow, patient characteristics, or patient-disjoint partition
  diagram: no patient identifiers or demographics.
- Dataset member-level provenance map from original NIH archive to Zenodo
  derivative: original archive/acquisition records are absent.
- Class-label adjudication flow or label-quality figure: no derivative
  label-generation script, source label table, or adjudication record.
- External-site/generalization figure: no external cohort.
- Clinical utility or decision-curve plot: no clinical workflow or
  utility/cost data.
- Saliency examples or ROI/CAR results as evidence of diagnostic validity:
  no approved clinical/localization ground truth; ROI remains outside
  Stage 13 outcomes.

## 7. Claim-consistency checklist

- The test results are descriptive evaluation of the six frozen models, not
  evidence for changing the prior selection.
- **Approved primary:** ResNet18 without flip.
- **Approved secondary:** EfficientNet-B0 without flip.
- Calibration conclusions are metric-specific: MobileNetV2 with flip has
  the lowest test ECE; EfficientNet-B0 no-flip has the lowest test MCE,
  Brier score and log loss. No single model leads every calibration metric.
- Test partition: 557 positive and 557 negative images; real-world
  prevalence is unknown. Precision, AP, F1, accuracy and calibration must
  not be represented as expected real-world clinical performance.
- Patient-level independence and overlap remain **UNKNOWN**. Statistical
  resampling is image-level.
- The Stage 13 prediction CSVs originated in the first authorized inference
  attempt. That attempt's basename IDs failed validation; canonical IDs were
  restored offline through the approved manifest's relative-path mapping;
  all other prediction values were preserved; no inference was rerun.
- The local archive's byte identity to Zenodo is not verified. The
  derivative label-generation process is unknown. The negative label must
  not be assumed to mean clinically normal.
- Zenodo declares CC BY 4.0 for its deposit. NIH source terms, the
  depositor's rights chain and derivative redistribution rights are
  unresolved; this is not a legal determination.
- No independent external clinical validation or clinical efficacy was
  performed. Ethics/privacy/institutional requirements remain subject to
  written determination.
- Do not claim novelty absent a systematic literature review.

## 8. NIH attribution update recorded in provenance reference

[`09_dataset_identity_label_provenance_and_licensing.md`](09_dataset_identity_label_provenance_and_licensing.md)
now records the independently cross-checked NIH attribution:

- The Zenodo record identifies NIH Clinical Center as creator/DataCollector,
  says the source images came from its website, and links the NIH Clinical
  Center Box collection.
- Wang et al. (2017), CVPR pages 3462–3471, DOI
  `10.1109/CVPR.2017.369`, is cited as the original NIH ChestX-ray8 methods
  paper. It describes PACS images and report-derived weak labels.
- Cite the Zenodo version and Wang et al. as scholarly attribution, subject
  to final bibliographic verification.
- The NIH Box page did not provide readable terms in this investigation.
  NIH source-use terms and derivative Zenodo rights remain distinct and
  unresolved. No license/permission conclusion is made.

## Remaining evidence gaps

1. Original archive/acquisition evidence and a valid MD5/member-level
   comparison to the Zenodo deposit.
2. Derivative creator's label-generation and class-conversion method,
   including negative-class meaning, co-occurring findings, uncertainty,
   missing labels and any independent adjudication.
3. Original patient identifiers/split grouping and patient-level overlap;
   otherwise independence remains **UNKNOWN**.
4. Written institutional ethics/privacy/data-use determination.
5. Authoritative NIH terms/attribution and clarification of the rights chain
   for derivative images; no redistribution until reviewed.
6. Systematic literature review and missing verified citations for all
   model/method background; no novelty claim until then.
7. Additional seeds or an external/patient-disjoint cohort only if pursued
   as separately authorized future work; none is part of the completed
   experiments.

