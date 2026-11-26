# 12. Stage 12 Model-Selection Rationale

## 12.1 Evidence available at selection

Stage 12 used the six-condition validation comparison on 444 images at threshold 0.5. Validation ROC-AUC was the checkpoint-selection metric during training; the resulting validation metrics are selection-affected. The formal decision record is `MODEL_SELECTION_DECISION.md`; the decision was made before Stage 13 test evaluation.

ResNet18 without flip had the highest reported validation ROC-AUC (0.824061), AP (0.827209), accuracy (0.740991), and F1 (0.746137). Its total threshold errors were 115 (62 FP, 53 FN). EfficientNet-B0 without flip had the best reported calibration summaries among the six: ECE 0.045812, MCE 0.094716, slope 0.860659, Brier 0.184413, and log loss 0.553108.

## 12.2 Approved roles

- **Primary:** `resnet18_no_flip_84379f5ec71e` — selected as the discrimination- and fixed-threshold-focused research model.
- **Secondary:** `efficientnet_b0_no_flip_172a343a928e` — retained as the calibration-focused research comparison.

The labels are research roles reflecting stated objectives and trade-offs, not a claim of statistically established superiority, clinical suitability, or uniform best performance.

## 12.3 Statistical evidence and safeguards

The validation report summarizes six paired architecture comparisons (three pairs per flip condition), separate Bonferroni-corrected DeLong and McNemar families, and 2,000 image-level paired bootstrap resamples with seed 42. The archived summary reports no corrected architecture comparison as significant and all 12 paired ROC-AUC/accuracy intervals including zero. The statistical method/outcome tables and definitions are linked in Chapter 11 and Appendix D.

Selection was not based on test metrics. The frozen Stage 13 protocol included all six checkpoints, not only the two designated models. Stage 13 findings described later in this report cannot retrospectively justify the earlier decision.

## 12.4 Decision source and limitations

`MODEL_SELECTION_DECISION.md` preserves the approved rationale and frozen protocol. Its original validation numbers were documented as Kaggle-reviewed/user-supplied at the time of writing; later Stage 9 backup verification documented preservation of the corresponding archives. Exact source data should be preferred for new tables. No corrected comparison established equivalence or a universally best architecture.
