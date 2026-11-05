# Cardiomegaly CNN Experiment Analysis

Six archived training experiments were processed.
Each experiment contains 15 completed history records.
Held-out test evaluation was not performed.

Highest validation ROC-AUC: resnet18 (horizontal flip: False) = 0.824061.

## Horizontal flip differences
- resnet18: ROC-AUC delta = -0.018566; validation-loss delta = -0.093409.
- efficientnet_b0: ROC-AUC delta = +0.001299; validation-loss delta = +0.006938.
- mobilenet_v2: ROC-AUC delta = -0.006777; validation-loss delta = +0.000678.

## Important limitations
- These are validation results, not held-out test results.
- A single seed was used for these six runs.
- These results alone do not establish statistical significance.
- Patient-level independence must be confirmed separately.