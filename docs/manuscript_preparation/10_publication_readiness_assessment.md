# Publication Readiness Assessment

**Scope:** Evidence-based assessment for the completed Cardiomegaly project,
prepared for Stage 14. This is not a manuscript, journal recommendation, or
legal/ethics determination. No experiments were rerun, no medical images
were accessed, and no scientific results or model-selection decisions were
changed.

## Assessment approach

For each area, **Evidence status** describes how well the underlying fact is
supported: **VERIFIED**, **PARTIALLY VERIFIED**, or **UNKNOWN**. **Readiness
classification** identifies the publication consequence: **PUBLICATION
BLOCKER**, **DISCLOSABLE LIMITATION**, or **RECOMMENDED IMPROVEMENT**. These
are separate axes: a verified limitation can still be a blocker for a
particular claim or intended use. A blocker here means the issue must be
resolved, or the corresponding claim/scope must be removed, before
submission; it does not mean every item requires new model experiments.

## Area-by-area assessment

### 1. Research contribution and potential novelty

- **Evidence status: PARTIALLY VERIFIED**
- **Readiness classification: RECOMMENDED IMPROVEMENT**
- **Evidence currently exists:** The project compares six conditions formed
  by three transfer-learning CNN architectures (ResNet18, EfficientNet-B0,
  MobileNetV2) and the presence/absence of horizontal-flip augmentation.
  It reports discrimination, threshold metrics, calibration, paired
  comparisons, and a documented reproducibility/provenance workflow.
- **Evidence currently exists:** The publisher article for Guo (2026)
  describes CardioGraphFormer, a cardiomegaly classifier using a publicly
  available Kaggle dataset with 5,552 PNG images, 2,219 images per class in
  training, and 557 per class in testing. It states the images were resized
  to 128 x 128 during preprocessing. These aggregate characteristics match
  the supplied local data and strongly suggest a common source, but do not
  prove exact local/Kaggle/Zenodo identity or image-level overlap. The
  article reports its own results and limitations, including inability to
  independently verify patient-wise separation.
- **Missing or uncertain:** No systematic literature review or verified
  novelty analysis establishes that this particular comparison or workflow
  is novel. Exact dataset identity/overlap and local label provenance remain
  unknown. CardioGraphFormer reports metrics that do not agree with its
  stated full-test confusion counts if those counts are interpreted as
  covering all 1,114 test images; the article does not explain the apparent
  internal reporting inconsistency.
- **Recommended action:** Frame contribution narrowly as the six-condition
  architecture/augmentation comparison, calibration assessment, and paired
  architecture comparisons on the supplied data. Acknowledge CardioGraphFormer
  as prior cardiomegaly-classification work with matching aggregate dataset
  characteristics. Do not claim novelty or compare its reported metrics
  numerically with this project.
- **Supporting files:** [`02_methodology_and_implementation.md`](02_methodology_and_implementation.md),
  [`03_model_training_and_experiments.md`](03_model_training_and_experiments.md),
  [`04_validation_results_and_analysis.md`](04_validation_results_and_analysis.md),
  [`05_independent_test_evaluation.md`](05_independent_test_evaluation.md),
  [`docs/references.md`](../references.md).

### 2. Dataset identity and source verification

- **Evidence status: UNKNOWN at byte/member level; VERIFIED only for matching
  aggregate descriptors**
- **Readiness classification: PUBLICATION BLOCKER** for asserting that the
  local files are the Zenodo deposit or for a definitive dataset identity.
- **Evidence currently exists:** Zenodo record 10.5281/zenodo.17937122
  describes 5,552 grayscale 128 x 128 images and a 4,438/1,114 split, which
  match local aggregate audit counts. The record lists an archive MD5, but
  the original archive was not found locally and no checksum comparison was
  possible. Local image manifests hash the local files, not their equivalence
  to Zenodo members. CardioGraphFormer reports matching aggregate counts,
  class balance, PNG format, and a 128 x 128 preprocessing/model-input
  resolution for its Kaggle-sourced data. The article does not establish
  original Kaggle source-image resolution. The matching characteristics
  strongly suggest a common source but do not establish file identity.
- **Missing or uncertain:** Acquisition/download records, original archive,
  exact image-member mapping, archive checksum match, local/Kaggle overlap,
  and authoritative confirmation from the derivative creator.
- **Recommended action:** Locate the original archive or acquisition
  receipt; if available, verify the published MD5 and compare archive
  contents using hashes without displaying image content. If not, contact
  the Zenodo creators and identify the local copy as an unverified derivative.
  Do not state byte identity from matching counts/dimensions.
- **Supporting files:** [`09_dataset_identity_label_provenance_and_licensing.md`](09_dataset_identity_label_provenance_and_licensing.md),
  [`01_dataset_and_data_provenance.md`](01_dataset_and_data_provenance.md),
  [`docs/data_card.md`](../data_card.md),
  [`docs/decisions/002-patient-identity-and-split-integrity.md`](../decisions/002-patient-identity-and-split-integrity.md),
  local audit artifacts under `results/data_audit/milestone2-final/`.

### 3. Binary-label provenance and clinical meaning

- **Evidence status: UNKNOWN for original derivative label generation;
  PARTIALLY VERIFIED for local numerical encoding**
- **Readiness classification: PUBLICATION BLOCKER** for claims that labels
  are clinically adjudicated or that the negative class means normal.
- **Evidence currently exists:** Project code/configuration maps `true` to
  label 1 and `false` to label 0. Zenodo describes two classes as with or
  without diagnosed cardiomegaly. The NIH ChestX-ray8 paper describes
  report-text-mined, weak, multi-label findings, including NLP treatment of
  negation/uncertainty; it does not establish how the 5,552-image derivative
  was created.
- **Missing or uncertain:** Source label table, transformation/binarization
  script, handling of co-occurring findings, missing/uncertain labels,
  negative-class definition, and per-image clinical adjudication evidence.
  The cited external label-corroboration publication does not establish local
  identity or a clinical reference standard.
- **Recommended action:** Obtain the derivative creator’s labeling protocol,
  source metadata, conversion code and any adjudication records. Until then,
  describe folder labels as operational dataset labels and avoid
  “normal,” “confirmed,” “ground truth,” or equivalent clinical semantics
  unless qualified as dataset-assigned.
- **Supporting files:** [`09_dataset_identity_label_provenance_and_licensing.md`](09_dataset_identity_label_provenance_and_licensing.md),
  [`configs/experiment.toml`](../../configs/experiment.toml),
  [`src/cardiomegaly/data/dataset.py`](../../src/cardiomegaly/data/dataset.py),
  [`docs/data_card.md`](../data_card.md),
  [`docs/references.md`](../references.md).

### 4. Patient-level independence and possible leakage

- **Evidence status: UNKNOWN**
- **Readiness classification: PUBLICATION BLOCKER** for patient-independent
  or patient-level generalization claims; **DISCLOSABLE LIMITATION** for a
  narrowly scoped image-level report if the risk is explicit.
- **Evidence currently exists:** Local filename matching to standard NIH
  filenames mapped 0/5,552; patient-ID fields are blank. The project split
  manifest marks `split_unit=IMAGE`. The source Zenodo record does not state
  split unit or provide patient IDs. The local development train/validation
  split is stratified by image-level directory labels.
- **Missing or uncertain:** Original derivative patient IDs, source split
  grouping protocol, train/validation/test patient overlap, and whether
  different images from a patient cross partitions.
- **Recommended action:** Seek authorized patient linkage and creator/source
  split documentation. If linkage cannot be obtained, preserve **UNKNOWN**,
  state that image-level dependence may invalidate nominal uncertainty
  estimates, and do not call the test set patient-independent or external.
- **Supporting files:** [`09_dataset_identity_label_provenance_and_licensing.md`](09_dataset_identity_label_provenance_and_licensing.md),
  [`01_dataset_and_data_provenance.md`](01_dataset_and_data_provenance.md),
  [`docs/decisions/002-patient-identity-and-split-integrity.md`](../decisions/002-patient-identity-and-split-integrity.md),
  [`data/manifests/split_manifest.csv`](../../data/manifests/split_manifest.csv).

### 5. Representativeness and class balance

- **Evidence status: VERIFIED** for observed local counts; **UNKNOWN** for
  real-world representativeness and prevalence.
- **Readiness classification: DISCLOSABLE LIMITATION**
- **Evidence currently exists:** The test partition contains 1,114 images,
  557 labeled positive and 557 labeled negative. The observed sample is
  balanced; local audit information describes image dimensions and counts.
- **Missing or uncertain:** Source population, sampling frame, patient
  demographics, acquisition sites/devices, inclusion/exclusion process,
  disease prevalence, and representativeness of intended-use populations.
- **Recommended action:** Report the fixed sample composition and state
  real-world prevalence is unknown. Interpret precision, Average Precision,
  F1, accuracy, and probability calibration in the context of this balanced
  sample; do not present them as expected clinical performance. Do not
  calculate prevalence-adjusted results without a defensible target
  prevalence and prespecified method.
- **Supporting files:** [`01_dataset_and_data_provenance.md`](01_dataset_and_data_provenance.md),
  [`06_scientific_findings_and_limitations.md`](06_scientific_findings_and_limitations.md),
  [`05_independent_test_evaluation.md`](05_independent_test_evaluation.md),
  [`docs/data_card.md`](../data_card.md).

### 6. Experimental design and reproducibility

- **Evidence status: PARTIALLY VERIFIED**
- **Readiness classification: DISCLOSABLE LIMITATION**
- **Evidence currently exists:** A three-architecture by two-flip-condition
  design; frozen configuration; 5,552-row split and image-integrity
  manifests; source-package manifest; six run provenance records; lock,
  authorization, prediction exports, analysis metadata and output hashes.
  Six runs record the same source-package manifest hash.
- **Missing or uncertain:** Exact equivalence of the local dataset to the
  Zenodo deposit; training package's recorded Git commit is base-revision
  metadata, not a byte-for-byte package Git match. Reproduction of the
  original Kaggle training environment may require access to original
  private inputs and hardware/software artifacts.
- **Recommended action:** Describe the immutable package manifest and
  recorded environment as the training provenance; avoid claiming the
  recorded Git commit alone identifies the exact package. Publish or provide
  lawful access to scripts, configs and metadata sufficient for audit, and
  retain the hash-linked records. Do not expose private data or credentials.
- **Supporting files:** [`08_reproducibility_and_artifact_inventory.md`](08_reproducibility_and_artifact_inventory.md),
  [`03_model_training_and_experiments.md`](03_model_training_and_experiments.md),
  [`PROJECT_MASTER_REFERENCE.md`](../../PROJECT_MASTER_REFERENCE.md),
  [`docs/reproducibility.md`](../reproducibility.md),
  `cloud/kaggle/private_upload/source_package/source_manifest.json`,
  [`RESEARCH_LOG.md`](../../RESEARCH_LOG.md).

### 7. Model training and checkpoint selection

- **Evidence status: VERIFIED** for documented configuration and hash-bound
  selected checkpoints; **PARTIALLY VERIFIED** for exact training replay.
- **Readiness classification: DISCLOSABLE LIMITATION**
- **Evidence currently exists:** Six experiments, three ImageNet-initialized
  architectures, two augmentation conditions, two-phase training
  (3+12 epochs), Adam, BCEWithLogitsLoss, configured scheduler, seed 42, and
  validation ROC-AUC checkpoint selection with validation-loss tie break.
  Checkpoint identities and hashes are frozen in provenance and lock.
- **Missing or uncertain:** One seed only; no estimate of between-seed
  variation. Exact bitwise repeatability across different GPU/software
  environments is not established. Validation-based selection induces
  selection optimism in validation summaries.
- **Recommended action:** Report complete settings and all six runs.
  Distinguish recorded run facts from configuration. State one-seed design
  and selection procedure. Multi-seed training would strengthen robustness
  but must be a separately authorized extension, not silently folded into
  the completed study.
- **Supporting files:** [`03_model_training_and_experiments.md`](03_model_training_and_experiments.md),
  [`configs/experiment.toml`](../../configs/experiment.toml),
  [`src/cardiomegaly/training/trainer.py`](../../src/cardiomegaly/training/trainer.py),
  [`src/cardiomegaly/training/checkpoint.py`](../../src/cardiomegaly/training/checkpoint.py),
  [`results/experiment_lock.json`](../../results/experiment_lock.json).

### 8. Validation and independent test evaluation

- **Evidence status: VERIFIED** for recorded workflow and prediction
  validation; **PARTIALLY VERIFIED** for broader independence.
- **Readiness classification: DISCLOSABLE LIMITATION**, with the export
  correction as a mandatory reporting item.
- **Evidence currently exists:** Validation was performed on 444
  development images and influenced checkpoint selection. Stage 13 evaluated
  six locked checkpoints on 1,114 test rows at frozen threshold 0.5. The
  initial authorized inference produced six exports, but post-export ID
  validation failed because IDs were filename stems. The first attempt was
  preserved. A separate offline correction remapped canonical IDs by
  `relative_path`, preserved other prediction fields, and passed row/order/
  label/manifest checks. Metrics were calculated from corrected exports;
  inference was not rerun.
- **Missing or uncertain:** Patient independence, source label validity,
  and external cohort independence remain unknown. The prediction correction
  establishes identifier alignment, not correctness of model outputs or
  clinical truth.
- **Recommended action:** Keep the attempt-01/attempt-02/analysis distinction
  explicit in Methods, Data availability, and supplement. Cite the
  correction validation report and output hashes. Do not imply the
  corrected CSVs came from a second inference or that image-ID validation
  resolves other provenance limitations.
- **Supporting files:** [`05_independent_test_evaluation.md`](05_independent_test_evaluation.md),
  [`results/stage13_independent_test_evaluation_analysis/reports/stage13_test_evaluation_report.md`](../../results/stage13_independent_test_evaluation_analysis/reports/stage13_test_evaluation_report.md),
  [`scripts/analyze_stage13_corrected_predictions.py`](../../scripts/analyze_stage13_corrected_predictions.py),
  [`src/cardiomegaly/evaluation/predictions.py`](../../src/cardiomegaly/evaluation/predictions.py),
  [`RESEARCH_LOG.md`](../../RESEARCH_LOG.md).

### 9. Calibration and classification performance

- **Evidence status: VERIFIED** as calculations on recorded prediction
  exports; **UNKNOWN** for transport to clinical prevalence/populations.
- **Readiness classification: DISCLOSABLE LIMITATION**
- **Evidence currently exists:** ROC-AUC, AP, fixed-threshold metrics,
  confusion counts, ECE/MCE, Brier and log loss are available. Calibration
  leadership is metric-specific: MobileNetV2 flip had lowest test ECE
  (0.033361), while EfficientNet-B0 no-flip had lowest MCE (0.096949),
  Brier (0.189300), and log loss (0.559767). ResNet18 no-flip had the
  highest test ROC-AUC/AP; ResNet18 flip had highest accuracy/F1 at 0.5.
- **Missing or uncertain:** Real-world prevalence and calibration transport
  are unknown; ECE/MCE depend on binning; no external calibration or
  prospective assessment exists. Observed class balance is artificial or
  at least not shown to reflect deployment prevalence.
- **Recommended action:** Report metric definitions and bins, sample
  balance, fixed threshold and distinct metric-specific results. Avoid
  “best calibrated overall” unless the metric and qualification are explicit.
  Do not interpret threshold metrics as clinical utility.
- **Supporting files:** [`05_independent_test_evaluation.md`](05_independent_test_evaluation.md),
  [`04_validation_results_and_analysis.md`](04_validation_results_and_analysis.md),
  [`results/stage13_independent_test_evaluation_analysis/reports/stage13_test_evaluation_report.md`](../../results/stage13_independent_test_evaluation_analysis/reports/stage13_test_evaluation_report.md),
  [`results/stage13_independent_test_evaluation_analysis/metrics/per_model_metrics.csv`](../../results/stage13_independent_test_evaluation_analysis/metrics/per_model_metrics.csv),
  [`results/stage13_independent_test_evaluation_analysis/calibration/reliability_bins.csv`](../../results/stage13_independent_test_evaluation_analysis/calibration/reliability_bins.csv).

### 10. Statistical comparisons and uncertainty

- **Evidence status: PARTIALLY VERIFIED**
- **Readiness classification: DISCLOSABLE LIMITATION**
- **Evidence currently exists:** Six architecture-pair comparisons (three
  pairs within each flip condition), paired DeLong and exact McNemar tests,
  2,000 paired image-level bootstrap resamples, seed 42, percentile
  intervals, and Bonferroni correction across six comparisons per test
  family. Two ResNet18-vs-MobileNetV2 DeLong comparisons passed corrected
  alpha; no McNemar comparison did. Flip/no-flip remained descriptive.
- **Missing or uncertain:** Resampling/tests treat images as independent;
  patient clustering is unknown and unmodeled. Small sample and possible
  selection effects limit precision. The p-values do not establish clinical
  relevance or equivalence. Validation tests are exploratory due to
  checkpoint selection on validation.
- **Recommended action:** State image-level unit and exact multiplicity
  procedure; report effect estimates and intervals, not significance alone.
  Explicitly note the unknown clustering. Consider patient-clustered
  uncertainty only if verified patient identifiers are obtained; do not
  manufacture clusters from numeric filenames.
- **Supporting files:** [`docs/validation_statistical_analysis_plan.md`](../validation_statistical_analysis_plan.md),
  [`results/stage13_independent_test_evaluation_analysis/statistics/paired_delong.csv`](../../results/stage13_independent_test_evaluation_analysis/statistics/paired_delong.csv),
  [`results/stage13_independent_test_evaluation_analysis/statistics/exact_mcnemar.csv`](../../results/stage13_independent_test_evaluation_analysis/statistics/exact_mcnemar.csv),
  [`results/stage13_independent_test_evaluation_analysis/statistics/paired_auc_accuracy_bootstrap.csv`](../../results/stage13_independent_test_evaluation_analysis/statistics/paired_auc_accuracy_bootstrap.csv),
  [`src/cardiomegaly/statistics/analysis.py`](../../src/cardiomegaly/statistics/analysis.py).

### 11. Single-seed limitation

- **Evidence status: VERIFIED**
- **Readiness classification: DISCLOSABLE LIMITATION**
- **Evidence currently exists:** All six conditions used seed 42; run
  records represent one training run per condition.
- **Missing or uncertain:** Between-seed variance and robustness of model
  ordering/checkpoint selection.
- **Recommended action:** Disclose prominently. If the intended paper makes
  claims about stable architecture rankings or training robustness, conduct
  a prespecified multi-seed replication as new work with appropriate
  authorization; otherwise limit claims to these runs.
- **Supporting files:** [`03_model_training_and_experiments.md`](03_model_training_and_experiments.md),
  [`configs/experiment.toml`](../../configs/experiment.toml),
  [`06_scientific_findings_and_limitations.md`](06_scientific_findings_and_limitations.md).

### 12. Clinical applicability and external generalization

- **Evidence status: VERIFIED** that no independent external clinical
  validation is recorded; generalization is **UNKNOWN**.
- **Readiness classification: PUBLICATION BLOCKER** for clinical-validity,
  diagnostic-readiness, or external-generalization claims; **DISCLOSABLE
  LIMITATION** for a retrospective technical comparison.
- **Evidence currently exists:** One supplied held-out image partition,
  no prospective cohort, external site, reader study, clinical workflow, or
  intended-use evaluation. The project states research-only and not for
  clinical use.
- **Missing or uncertain:** Independent external cohort, patient-disjoint
  evaluation, clinical reference standard, clinical workflow, subgroup
  behavior, and clinical benefit/safety assessment.
- **Recommended action:** Position results as internal image-level
  evaluation on the supplied dataset only. Remove clinical performance,
  clinical validation, diagnostic efficacy, screening, safety, and
  deployment claims. Any clinical claim requires new appropriately designed
  validation and governance.
- **Supporting files:** [`06_scientific_findings_and_limitations.md`](06_scientific_findings_and_limitations.md),
  [`05_independent_test_evaluation.md`](05_independent_test_evaluation.md),
  [`README.md`](../../README.md),
  [`docs/model_card.md`](../model_card.md).

### 13. Dataset licensing and redistribution rights

- **Evidence status: PARTIALLY VERIFIED** for Zenodo's declared license;
  **UNKNOWN** for underlying NIH terms and rights chain.
- **Readiness classification: PUBLICATION BLOCKER** for redistributing
  dataset images or derivative archives; publication of descriptions and
  results still requires a rights/attribution review.
- **Evidence currently exists:** Zenodo metadata declares CC BY 4.0 for the
  deposited record. The local project has no separate derivative license.
  The NIH source terms were not available in local records or retrievable
  from the linked source page during the provenance investigation.
- **Missing or uncertain:** Whether the depositor had authority to license
  all source images under CC BY 4.0, applicable NIH conditions and required
  attribution wording, and derivative-data redistribution permissions.
- **Recommended action:** Obtain written clarification or authoritative
  terms from the dataset/Zenodo creators and NIH source documentation.
  Do not redistribute images or derivative package until reviewed. The
  assessment is not legal advice.
- **Supporting files:** [`09_dataset_identity_label_provenance_and_licensing.md`](09_dataset_identity_label_provenance_and_licensing.md),
  [`docs/data_card.md`](../data_card.md),
  [`README.md`](../../README.md),
  [Zenodo record](https://doi.org/10.5281/zenodo.17937122).

### 14. Ethics, privacy, and institutional requirements

- **Evidence status: UNKNOWN**
- **Readiness classification: PUBLICATION BLOCKER** until the authors'
  institution or relevant research governance authority determines whether
  review, exemption, data-use approval, or other documentation is required.
- **Evidence currently exists:** The described images are said by Zenodo to
  originate from the NIH Clinical Center website. The local project does not
  include a documented ethics/IRB determination, consent basis, data-use
  agreement, privacy assessment, or institutional approval record in the
  reviewed manuscript-preparation evidence.
- **Missing or uncertain:** Human-subjects determination, consent/waiver
  status, dataset access conditions, de-identification/privacy risk, local
  institutional approvals, and obligations for publication of derived
  records. Absence of a record is not proof that approval was unnecessary.
- **Recommended action:** Obtain a written determination from the
  responsible institutional ethics/IRB/privacy office and document the
  applicable data-use/consent basis before submission. Do not claim
  “IRB-exempt,” “de-identified,” “consent waived,” or “no ethics approval
  required” without documentary support.
- **Supporting files:** [`09_dataset_identity_label_provenance_and_licensing.md`](09_dataset_identity_label_provenance_and_licensing.md),
  [`docs/data_card.md`](../data_card.md),
  [`README.md`](../../README.md),
  [`RESEARCH_LOG.md`](../../RESEARCH_LOG.md).

### 15. Reporting completeness and manuscript reproducibility

- **Evidence status: PARTIALLY VERIFIED**
- **Readiness classification: RECOMMENDED IMPROVEMENT**
- **Evidence currently exists:** The project has source-traced methodology,
  detailed configuration, experiment provenance, frozen model-selection
  record, lock/authorization hashes, prediction and analysis inventories,
  output hashes, and a completed manuscript-preparation evidence set.
  Stage 13 report records the inference/correction/analysis sequence.
- **Missing or uncertain:** A final manuscript has not been drafted; exact
  dataset provenance, label construction, ethics, rights, demographics/site
  characteristics, full definitive citation for the derivative, and lawful
  data/code availability statements remain unresolved. Historical project
  documentation contains stale “not started/no training” text; the current
  roadmap is `RESEARCH_LOG.md`. Some validation individual statistics are
  summarized rather than reproduced in the preparation docs.
- **Recommended action:** Before submission, reconcile historical status
  statements in manuscript wording (do not silently edit research records),
  verify every number against machine-readable outputs, include the
  offline-ID-correction disclosure, provide a reporting checklist
  appropriate to the eventual venue/design, and prepare a reproducibility
  supplement from lawful artifacts only.
- **Supporting files:** [`PROJECT_MASTER_REFERENCE.md`](../../PROJECT_MASTER_REFERENCE.md),
  [`00_complete_project_structure.md`](00_complete_project_structure.md),
  [`08_reproducibility_and_artifact_inventory.md`](08_reproducibility_and_artifact_inventory.md),
  [`RESEARCH_LOG.md`](../../RESEARCH_LOG.md),
  [`MODEL_SELECTION_DECISION.md`](../../MODEL_SELECTION_DECISION.md),
  [`results/stage13_independent_test_evaluation_analysis/output_inventory.json`](../../results/stage13_independent_test_evaluation_analysis/output_inventory.json).

### 16. Potential reviewer objections

- **Evidence status: PARTIALLY VERIFIED** as an assessment of likely
  objections; actual reviewer reactions are unknowable.
- **Readiness classification: RECOMMENDED IMPROVEMENT**
- **Evidence currently exists:** The records make the following issues
  apparent: uncertain dataset identity and binary label derivation; unknown
  patient-level overlap; balanced class distribution; one seed; validation-
  based checkpoint selection; no external clinical cohort; image-level
  statistics; unresolved rights/ethics; and the Stage 13 offline ID
  correction. CardioGraphFormer is a prior study with matching aggregate
  dataset characteristics; its publisher-reported metrics and confusion
  counts appear inconsistent if the counts refer to the full test partition,
  without an explanation in the article.
- **Missing or uncertain:** Target journal scope and standards, complete
  literature novelty assessment, definitive source/rights documentation,
  and additional cohorts/replications.
- **Recommended action:** Preempt these objections with restrained claims,
  a precise provenance/limitations section, transparent correction
  reporting, and complete supporting artifacts. Resolve ethical/rights and
  label/source blockers before submission. Do not imply that transparent
  disclosure itself resolves a blocker.
- **Supporting files:** [`07_claim_to_evidence_matrix.md`](07_claim_to_evidence_matrix.md),
  [`09_dataset_identity_label_provenance_and_licensing.md`](09_dataset_identity_label_provenance_and_licensing.md),
  [`06_scientific_findings_and_limitations.md`](06_scientific_findings_and_limitations.md),
  [`05_independent_test_evaluation.md`](05_independent_test_evaluation.md),
  [`RESEARCH_LOG.md`](../../RESEARCH_LOG.md).

## A. Overall publication-readiness assessment

**Not ready for submission as a clinical diagnostic-performance paper.**
The project has a substantial, hash-linked computational record and a
completed, frozen six-model comparison, but central validity and governance
questions remain unresolved: the local dataset is not byte-verified against
the cited Zenodo archive; the derivative's binary-label construction is
unknown; patient-level independence is unknown; original NIH/derivative
redistribution rights are unresolved; and no institutional ethics/privacy
determination is present in the reviewed records. These issues block claims
that require those facts.

A narrowly scoped technical manuscript may be drafted as an exploratory,
single-dataset, image-level comparison only if it explicitly presents the
dataset and labels as unverified, avoids clinical-normal/reference-standard
claims, keeps patient independence **UNKNOWN**, discloses the balanced
sample and single seed, transparently reports the Stage 13 offline
ID-correction sequence, and obtains institutional and rights determinations
before submission. If the intended publication requires confirmed data
identity, validated labels, or patient-disjoint independent testing, those
requirements cannot be met by wording alone; additional evidence or new
authorized research is needed.

## B. Strongest defensible research contribution

The strongest supported contribution is a documented comparison of six
ImageNet-initialized CNN/augmentation conditions on the supplied 5,552-image
binary-labelled dataset, with validation-based checkpoint selection, a
frozen threshold, calibration assessment, hash-bound checkpoint/protocol
provenance, and paired image-level architecture comparisons. CardioGraphFormer
is prior cardiomegaly-classification work with matching aggregate dataset
characteristics; therefore the contribution is the project's particular
six-condition comparison and evaluation, not a claim of a new task or
dataset. It includes a transparent record of an export identifier validation
failure and an offline correction that preserved prediction values before
analysis.

This is a technical, dataset-specific comparison, not a new clinical
reference standard, validated cardiomegaly diagnosis system, patient-level
study, or demonstrated generalizable model. Novelty is not established.

## C. Critical publication blockers

1. **Dataset identity and derivative origin:** no original archive or
   acquisition record is available for exact checksum/member verification.
2. **Binary label provenance:** no derivation protocol establishes how the
   two folders were made, what negative means, how multiple/uncertain
   findings were handled, or whether cases were clinically adjudicated.
3. **Patient-level independence:** the supplied split's patient grouping and
   cross-partition overlap are **UNKNOWN**. Patient-independent claims are
   prohibited; journals requiring patient-disjoint evaluation may require
   new authorized analysis/data.
4. **Ethics/privacy governance:** no ethics/IRB, consent, data-use, or privacy
   determination was found in the reviewed project evidence. Obtain a
   written institutional determination; do not assume exemption.
5. **Rights chain:** Zenodo declares CC BY 4.0, but NIH source terms and the
   depositor's authority over derivative images are unresolved. Do not
   redistribute image data or the derivative archive pending review.
6. **Clinical/external claims:** no external clinical validation exists.
   Clinical validity, deployment readiness, screening efficacy and
   patient-level generalization claims are unsupported and must be omitted.

These are publication blockers for the affected claims and/or submission
until appropriate determinations are obtained. The project may still be
written up as an explicitly limited computational study if the eventual
venue permits these scope limitations and institutional review confirms
the work/data may be reported.

## D. Limitations that can be transparently disclosed

- The test sample is balanced (557 positive, 557 negative); real-world
  prevalence is unknown. Precision, AP, F1, accuracy and calibration
  metrics do not estimate expected clinical performance at unknown
  prevalence.
- Patient-level independence and patient overlap remain **UNKNOWN**.
- Dataset identity is supported only by aggregate count/dimension similarity,
  not archive checksum or member-level match.
- Derivative label generation and clinical meaning are unknown; do not call
  the negative category “normal” without qualification.
- The NIH source paper describes weak, report-derived multi-labels; it does
  not establish derivative label provenance or independent per-image
  adjudication.
- One seed and one supplied partition limit robustness; validation results
  are selection-affected.
- Statistical resampling/tests are image-level and do not account for
  unknown within-patient dependence.
- No independent external clinical evaluation, reader study, prospective
  validation, or clinical utility assessment was performed.
- Calibration results are metric-specific and depend on the sample and
  binning; no single model leads every calibration metric.
- Stage 13 predictions came from first authorized inference. Its first
  exports failed canonical-ID validation; the preserved files were
  corrected offline by manifest relative path. Metrics use corrected
  exports; inference was not repeated.
- Exact repeatability across hardware/software environments is not
  established, despite the detailed package and artifact hashes.

## E. Recommended additional work, ranked

1. **Obtain governance and rights determinations.** Secure written
   institutional ethics/privacy/data-use assessment and clarify NIH and
   Zenodo/derivative rights and attribution. Do not redistribute images
   until resolved.
2. **Recover dataset identity and labeling provenance.** Locate original
   archive/acquisition records and compare published MD5; obtain the
   derivative creator's preprocessing, source-label, binary mapping, and
   split documentation. Confirm whether `false` can be interpreted as
   absence of cardiomegaly, and on what evidence.
3. **Resolve patient linkage/split grouping.** Obtain authorized patient IDs
   or source split documentation. If feasible, design patient-disjoint
   evaluation; never infer identifiers from numeric filenames.
4. **Define permissible manuscript claims and data availability.** Identify
   what source data, derived data, predictions, checkpoints, and code may
   be shared under verified terms and institutional policy.
5. **Consider additional robustness work only after authorization.** A
   prespecified multi-seed study and/or independent patient-disjoint or
   external-site cohort would address key scientific limitations. This is
   new work and must not be retroactively represented as part of the
   completed Stage 13 evaluation.
6. **Complete reporting and citation review.** Verify the Zenodo version
   citation/creator formatting, cite Wang et al. for original NIH
   ChestX-ray8 methods, conduct a literature review before any novelty
   claim, and ensure the manuscript states all six experiments, fixed
   threshold, correction, and image-level statistical methods.

## F. Recommended manuscript positioning

If governance and rights review permits publication, position the work as a
**retrospective, exploratory, image-level comparison of three
ImageNet-initialized CNN architectures under two training augmentation
conditions on a 5,552-image binary-labelled dataset whose local identity
and derivative label provenance could not be independently verified**.
Report internal validation and the frozen held-out image-sample results as
dataset-specific estimates. Describe the test set's 557/557 balance and
unknown real-world prevalence. State patient-level independence as
**UNKNOWN**, describe statistical comparisons as image-level, and disclose
the offline canonical-ID correction.

Do not position this as a clinical validation, external validation,
patient-independent study, study of clinically adjudicated normal vs
cardiomegaly, or evidence of expected deployment performance. No novelty
claim is currently established.

## G. Can manuscript drafting begin?

**Conditional decision: limited drafting can begin; submission-ready
manuscript drafting should wait.**

Writers may prepare a provisional technical-study outline or carefully
qualified Methods/Results draft from the verified configuration and reports,
without filling provenance gaps by assumption. Before a complete submission
draft is finalized, obtain:

1. written institutional ethics/privacy/data-use determination;
2. rights/redistribution and attribution clarification;
3. creator/source evidence for dataset identity and binary label derivation,
   or explicit agreement that the manuscript will identify these as
   unresolved and avoid clinical label claims;
4. a decision on whether unknown patient grouping is acceptable for the
   intended study scope and venue, with patient-independent claims excluded;
5. verified citations and a literature review before describing novelty.

If those determinations cannot be obtained, a draft may still be developed
only as a transparent technical record, but whether it is publishable
remains **UNKNOWN** and no journal should be selected at this stage. This
assessment does not change Stage 14's roadmap status or authorize new
experiments.

## Classification summary

| Area | Evidence status | Readiness classification |
|---|---|---|
| Research contribution / novelty | PARTIALLY VERIFIED | RECOMMENDED IMPROVEMENT |
| Dataset identity | UNKNOWN at byte/member level | PUBLICATION BLOCKER for identity claims |
| Binary-label provenance | UNKNOWN | PUBLICATION BLOCKER for clinical-label claims |
| Patient independence | UNKNOWN | PUBLICATION BLOCKER for patient-independent claims |
| Representativeness / class balance | Counts VERIFIED; prevalence UNKNOWN | DISCLOSABLE LIMITATION |
| Design / reproducibility | PARTIALLY VERIFIED | DISCLOSABLE LIMITATION |
| Training / checkpoint selection | Settings and hashes VERIFIED; one-seed reproducibility limited | DISCLOSABLE LIMITATION |
| Validation / test evaluation | Workflow VERIFIED; independence unknown | DISCLOSABLE LIMITATION |
| Calibration / classification | Metrics VERIFIED for sample; transport UNKNOWN | DISCLOSABLE LIMITATION |
| Statistical analysis | Planned method/results documented; image dependence unresolved | DISCLOSABLE LIMITATION |
| Single seed | VERIFIED | DISCLOSABLE LIMITATION |
| Clinical / external generalization | No external clinical validation recorded | PUBLICATION BLOCKER for clinical claims |
| Licensing / redistribution | Zenodo license declaration VERIFIED; rights chain UNKNOWN | PUBLICATION BLOCKER for redistribution |
| Ethics / privacy | UNKNOWN | PUBLICATION BLOCKER pending institutional determination |
| Reporting / reproducibility | PARTIALLY VERIFIED | RECOMMENDED IMPROVEMENT |
| Reviewer objections | Likely issues identified; outcome unknown | RECOMMENDED IMPROVEMENT |
