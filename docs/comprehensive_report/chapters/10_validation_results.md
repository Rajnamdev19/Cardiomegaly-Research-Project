# 10. Validation Results

## 10.1 Scope and selection effect

Validation contains 444 manifest-defined images, 222 per literal directory label. The same partition was used for model checkpoint selection by validation ROC-AUC. All validation performance and calibration results are therefore exploratory and selection-affected; they are not independent confirmation or final unbiased estimates.

## 10.2 Six-model performance

The exact copied aggregate table is [validation_per_model_metrics.csv](../tables/validation_per_model_metrics.csv); confusion counts are in [validation_confusion_matrices.csv](../tables/validation_confusion_matrices.csv). The per-model rows include ROC-AUC, non-interpolated AP, accuracy, precision, sensitivity, specificity, F1, Brier score and log loss.

| Model / condition | ROC-AUC | AP | Accuracy | Precision | Sensitivity | Specificity | F1 | TN/FP/FN/TP |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| ResNet18, no flip | 0.824061 | 0.827209 | 0.740991 | 0.731602 | 0.761261 | 0.720721 | 0.746137 | 160/62/53/169 |
| ResNet18, flip | 0.805495 | 0.803890 | 0.722973 | 0.705394 | 0.765766 | 0.680180 | 0.734341 | 151/71/52/170 |
| EfficientNet-B0, no flip | 0.796486 | 0.770747 | 0.725225 | 0.708333 | 0.765766 | 0.684685 | 0.735931 | 152/70/52/170 |
| EfficientNet-B0, flip | 0.797784 | 0.779046 | 0.731982 | 0.748792 | 0.698198 | 0.765766 | 0.722611 | 170/52/67/155 |
| MobileNetV2, no flip | 0.792428 | 0.779210 | 0.713964 | 0.723005 | 0.693694 | 0.734234 | 0.708046 | 163/59/68/154 |
| MobileNetV2, flip | 0.785651 | 0.782588 | 0.720721 | 0.714912 | 0.734234 | 0.707207 | 0.724444 | 157/65/59/163 |

At threshold 0.5, ResNet18 without flip led reported ROC-AUC, AP, accuracy and F1, while the other measures show trade-offs across conditions. No table represents a clinically validated reference-label comparison.

## 10.3 ROC and precision–recall

**Figure 7.** [Validation ROC curves](../figures/validation/validation_roc_comparison.png). The curves describe ranking on the checkpoint-selection partition.  
**Figure 8.** [Validation precision–recall curves](../figures/validation/validation_precision_recall_comparison.png). AP is reported using the project’s non-interpolated stepwise convention.

The curves are descriptive; the report does not re-compute AUC/AP. No inferential test of the flip factor was specified.

## 10.4 Calibration

Calibration uses ten equal-width bins. The full table, including calibration intercept/slope statuses, is [validation_calibration_metrics.csv](../tables/validation_calibration_metrics.csv); bin-level values are [validation_calibration_bins.csv](../tables/validation_calibration_bins.csv).

| Model / condition | ECE | MCE | Slope | Brier | Log loss |
|---|---:|---:|---:|---:|---:|
| ResNet18, no flip | 0.173038 | 0.366023 | 0.296060 | 0.204206 | 0.807379 |
| ResNet18, flip | 0.151327 | 0.265043 | 0.368833 | 0.203316 | 0.713968 |
| EfficientNet-B0, no flip | 0.045812 | 0.094716 | 0.860659 | 0.184413 | 0.553108 |
| EfficientNet-B0, flip | 0.066807 | 0.151436 | 0.755184 | 0.185288 | 0.560046 |
| MobileNetV2, no flip | 0.054160 | 0.106051 | 0.751810 | 0.188141 | 0.559467 |
| MobileNetV2, flip | 0.054928 | 0.138764 | 0.900294 | 0.189367 | 0.560145 |

**Figure 9.** [Validation reliability diagram](../figures/validation/validation_calibration_reliability.png). Calibration estimates depend on bins and sample composition; they do not prove calibration on another population.

## 10.5 Validation comparisons and limitations

**Figure 10.** [Validation loss comparison](../figures/validation/validation_loss_comparison.png).  
**Figure 11.** [Validation ROC-AUC comparison](../figures/validation/validation_roc_auc_comparison.png).

The archived Stage 11 statistical report states no architecture comparison passed the prespecified Bonferroni threshold and all 12 paired ROC-AUC/accuracy difference bootstrap intervals included zero. Individual values are retained in the statistical appendix tables rather than inferred from this summary. As validation selected each checkpoint, these observations are exploratory. They do not prove equivalence or justify claims about expected external performance.
