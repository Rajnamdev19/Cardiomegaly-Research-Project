# 2. Executive Summary

## 2.1 Project in brief

The project implemented a reproducible software pipeline and conducted a controlled comparison of three ImageNet-initialized convolutional neural networks—ResNet18, EfficientNet-B0, and MobileNetV2—each trained with and without additional random horizontal reflection. There are six archived runs, each with a 15-epoch history. The supplied data contains 5,552 grayscale PNG images, split at the image level into 3,994 training, 444 validation, and 1,114 held-out test images.

The fixed project roadmap contains 14 stages. Stages 1–13 are documented complete; Stage 14, Research Paper Preparation, is in progress. This report is the comprehensive project-history deliverable and is separate from the IEEE publication draft.

## 2.2 Main results and decisions

Validation ROC-AUC selected checkpoints. On the 444-image validation partition, ResNet18 without flip had the highest reported ROC-AUC (0.824061), Average Precision (0.827209), accuracy (0.740991), and F1 (0.746137). EfficientNet-B0 without flip had the lowest reported validation ECE (0.045812), MCE (0.094716), Brier score (0.184413), and log loss (0.553108). These estimates are selection-affected. The validation statistical summary reports no architecture comparison passing the Bonferroni-adjusted threshold and all 12 paired ROC-AUC and accuracy bootstrap difference intervals including zero.

Stage 12 approved ResNet18 without flip as the primary, discrimination-focused research model and EfficientNet-B0 without flip as the secondary, calibration-focused model. This decision preceded test evaluation and is not based on test results.

Stage 13 evaluated all six frozen checkpoints on 1,114 supplied held-out images at threshold 0.5. ResNet18 without flip had the highest test ROC-AUC (0.814036) and AP (0.811804); ResNet18 with flip had the highest accuracy (0.739677) and F1 (0.748700). Calibration leaders were metric-dependent. Under the six-comparison correction, paired DeLong comparisons between ResNet18 and MobileNetV2 passed the threshold for both flip conditions; no exact McNemar comparison did. These are image-level estimates on a balanced supplied sample, not patient-independent or clinical estimates.

## 2.3 Research and engineering contribution

The project created an audited image inventory and manifests; a package with data, model, training, evaluation, statistics, explainability, and efficiency modules; configuration-controlled two-phase training; six archived runs and checkpoint provenance; validation prediction/calibration/error/statistical analyses; explicit test lock and authorization controls; a one-time Stage 13 evaluation with post-export ID-only correction; software tests and CI configuration; Kaggle execution packaging; and preserved research and historical engineering records.

## 2.4 Principal evidence constraints

Dataset source identity and label provenance are not independently established. The `false` directory is not verified to mean clinically normal. Exact duplicate checks do not establish patient independence; mapped patient coverage was zero and cross-partition overlap remains unknown. The test data are balanced; natural clinical prevalence, external performance, and clinical value were not assessed. The benchmark uses one seed and one split. No external, prospective, reader, workflow, or clinical validation was performed.

## 2.5 Executive evidence pointers

- Stage ledger: `RESEARCH_LOG.md`.
- Dataset evidence: `results/data_audit/milestone2-final/`, `data/manifests/`, `docs/data_card.md`.
- Six runs: `cloud/kaggle/experiment_exports/<experiment-id>.zip`.
- Validation archives: `cloud/kaggle/validation_outputs/backups/`.
- Stage 12 decision: `MODEL_SELECTION_DECISION.md`.
- Stage 13: `results/stage13_independent_test_evaluation*/` and `results/stage13_independent_test_evaluation_analysis/`.
- Complete claim map: [Evidence Register](../EVIDENCE_REGISTER.md).
