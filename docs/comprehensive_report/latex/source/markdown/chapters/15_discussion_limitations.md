# 15. Integrated Discussion and Limitations

## 15.1 What the evidence supports

The records support that six CNN training conditions were run for 15 epochs each under one shared configuration and one seed; validation-based checkpoints and model roles were recorded; validation and Stage 13 results were preserved; and Stage 13 evaluated all six frozen checkpoints once on 1,114 supplied images at threshold 0.5. The project preserved predictions, derived metrics, statistics, figures, configuration and provenance sufficient to describe the recorded execution.

Within those exact bounds, test discrimination leaders and fixed-threshold leaders differ; calibration metrics also identify different leaders. Two paired DeLong ResNet18/MobileNetV2 comparisons passed the stated correction. These are observations on an image-level balanced sample and do not resolve patient-level dependence or establish clinical value.

## 15.2 Limitations that condition all interpretation

1. **Dataset identity:** aggregate correspondence to external descriptions is not proof of byte/member-level identity or membership.
2. **Labels:** directory names are operational labels; label generation and independent adjudication are unknown. `false` is not established as clinically normal.
3. **Patient linkage:** mapping coverage was zero; patient-level independence and cross-partition patient overlap are unknown. Image-level paired tests and bootstrap intervals may understate uncertainty if images cluster by patient.
4. **Sampling:** the test sample is balanced; natural clinical prevalence, demographics, acquisition sites, and selection mechanism are unknown. Prevalence-sensitive summaries are not deployment estimates.
5. **Replication:** one seed, one split, and one run per condition; no multi-seed or multi-site variation estimate.
6. **Validation selection:** validation metrics and tests are selection-affected because checkpoints were selected by validation ROC-AUC.
7. **External/clinical evidence:** no external, prospective, reader, workflow, clinical, or deployment validation was performed.
8. **Calibration:** bin-based metrics depend on binning and sample; no calibration transfer or recalibration was validated externally.
9. **Statistical inference:** non-significance does not show equivalence; image-level statistics do not handle unknown patient clusters. The flip effect was descriptive only.
10. **Governance:** dataset license, redistribution rights, ethics/data-use determinations, and privacy authorization remain unresolved.
11. **Engineering provenance:** source package revision is historical relative to the current repository, and five extra bytecode files are unmanifested locally.
12. **Literature:** the review is focused, not exhaustive; no systematic novelty claim is justified.

## 15.3 No diagnostic or clinical claim

The models are research software only. Reported metrics do not establish diagnosis, screening, clinical effectiveness, safety, fairness, workflow benefit, or deployment readiness. Neither a high ROC-AUC nor exploratory heatmaps/CAR can be interpreted as clinical validity.

## 15.4 Reporting implications

Every result should be identified as validation or test and be tied to the exact source table. Keep the 14-stage ledger separate from milestone history. Preserve all six conditions in results. State the Attempt 01/Attempt 02 chronology. Describe the unit as images, not patients. Keep provisional ROI/CAR and restricted artifacts internal. Carry unresolved author/governance items to publication review rather than fabricating declarations.
