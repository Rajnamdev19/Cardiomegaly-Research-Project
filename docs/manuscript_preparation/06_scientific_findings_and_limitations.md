# Scientific Findings, Interpretation, and Limitations

This is an evidence summary, not a manuscript discussion. Numerical evidence
is reported in the validation and Stage 13 reports and summarized in
[`04_validation_results_and_analysis.md`](04_validation_results_and_analysis.md)
and [`05_independent_test_evaluation.md`](05_independent_test_evaluation.md).

## Supported findings

### Validation

- ResNet18 without horizontal flip had the highest reported validation
  ROC-AUC (0.824061), Average Precision (0.827209), accuracy (0.740991) and
  F1 (0.746137).
- EfficientNet-B0 without flip had the lowest reported validation ECE
  (0.045812), MCE (0.094716), Brier score (0.184413) and log loss (0.553108).
- None of the planned paired architecture comparisons passed validation
  Bonferroni correction; reported bootstrap intervals include zero.
- Those validation findings are exploratory and selection-affected because
  validation ROC-AUC selected the checkpoints.

### Held-out image evaluation

- Among the six evaluated conditions, ResNet18 without flip had the highest
  test ROC-AUC (0.814036) and AP (0.811804).
- ResNet18 with flip had the highest threshold-0.5 accuracy (0.739677) and
  F1 (0.748700).
- MobileNetV2 with horizontal flip had the lowest test ECE (0.033361).
- EfficientNet-B0 without horizontal flip had the lowest test MCE (0.096949),
  Brier score (0.189300), and log loss (0.559767).
- Calibration findings are metric-specific: no single model led every
  calibration metric. These values describe this sample and do not establish
  calibration at real-world prevalence.
- Paired DeLong comparisons for ResNet18 vs MobileNetV2 passed
  Bonferroni-corrected alpha in both no-flip (adjusted p=0.040852562) and
  horizontal-flip (adjusted p=0.0016390327) conditions. No McNemar
  comparison passed correction.
- These are per-image estimates from a single supplied held-out partition;
  patient-level independence is **UNKNOWN**. They are not patient-independent
  external validation or clinical validation.

## Model-selection rationale and trade-offs

ResNet18 without flip is the approved primary research model because its
validation discrimination and fixed-threshold summary led among the six
conditions. EfficientNet-B0 without flip is the approved secondary
calibration-focused comparison. The first is not uniformly better: its
validation and test calibration metrics are materially poorer, while the
second has better reported probability-calibration summaries. The test
results are reported after the frozen selection, not used to change it.

No evidence proves one architecture clinically superior, that scores are
well-calibrated in another population, or that flipping causes a reliable
performance change. Flip/no-flip is descriptive only.

## Major limitations and bias risks

1. **Unresolved patient linkage.** Every split row is image-level; no reliable
   patient IDs were matched. Images from the same person may occur across
   partitions. Patient-level independence remains UNKNOWN, so confidence
   intervals and paired tests may understate uncertainty if image
   clustering exists.
2. **Dataset identity and labeling.** The intended Zenodo/NIH source and
   class semantics have documentation support but not sufficient local
   archival/source verification or a complete authoritative citation.
   Label quality and clinical adjudication are unknown.
3. **Sampling/representativeness.** The test partition is the supplied
   folder's 1,114 images: 557 positive and 557 negative. The observed class
   distribution is balanced, but real-world prevalence is unknown. Precision,
   Average Precision, F1, accuracy, and probability-calibration metrics must
   be interpreted in this balanced-sample context, not presented as expected
   real-world clinical performance. This is not a demonstrated prospective
   or external cohort. Demographics, acquisition sites, and selection
   mechanism are not established here.
4. **Single split/seed.** Six conditions use seed 42 on one image-level
   validation/test partition. No multi-seed or external-site robustness
   analysis is recorded.
5. **Selection and multiplicity.** Checkpoints use validation ROC-AUC; the
   validation estimates are selection-affected. The six architecture
   comparisons use the frozen family-wise procedure, but this does not
   correct patient clustering or establish equivalence.
6. **Test export correction.** Attempt 01's basename IDs failed validation.
   Attempt 02 repaired IDs offline using the approved manifest and preserved
   non-ID columns. Metrics are computed from those corrected exports; the
   event must be transparently described. It is not a second inference.
7. **Calibration.** ECE/MCE depend on binning and cohort composition. No
   calibration model or threshold was fitted on test data.
8. **Clinical use.** No reader study, clinical workflow, prospective
   validation, subgroup fairness study, regulatory assessment, or intended-
   use evaluation is evidenced.

## Claims supported vs not supported

Supported with stated scope:

- The six frozen checkpoints produced the tabulated image-level estimates
  on the approved 1,114-image held-out partition.
- The corrected prediction exports passed the recorded manifest/ID/label/
  order checks and retained prediction values.
- Under the prespecified tests, two ResNet18/MobileNetV2 paired DeLong
  comparisons passed the stated correction; none of the McNemar comparisons
  did.
- Calibration results were metric-specific: MobileNetV2 with horizontal flip
  had the lowest test ECE (0.033361), while EfficientNet-B0 without horizontal
  flip had the lowest test MCE (0.096949), Brier score (0.189300), and log
  loss (0.559767). No single model led every calibration metric.

Not supported:

- Patient-independent performance, patient-level generalization, or freedom
  from train/test patient leakage.
- External, prospective, clinical, or population-wide validation.
- Clinical utility, diagnosis, screening efficacy, safety, or readiness for
  deployment.
- That the model selection is statistically conclusive, that no-flip is
  causally better than flip, or that test performance will reproduce in a
  different cohort.
- Verified archive identity, label accuracy, rights to redistribute, or
  documented demographic/site representation.

## Questions requiring resolution before publication

- Can the source dataset archive and version be proved to match the named
  Zenodo/NIH resource, with a complete citation and license?
- Can patient IDs be recovered from an authorized source so partition
  overlap and patient-level uncertainty can be assessed?
- What was the source population, selection process, and label-generation/
  adjudication procedure?
- Are external images and checkpoint/result dissemination permitted by the
  applicable license, privacy commitments, and institutional approvals?
- Is an additional patient-disjoint or external-site cohort available?
- Are calibration bins/definitions and all historical validation output
  versions sufficiently documented for a journal's methods and supplement?
