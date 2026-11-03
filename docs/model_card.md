# Model card: cardiomegaly comparison models

## Status

The three model implementations, configuration, and training/evaluation
pipelines are present and tested with synthetic inputs and random
initialization. No research model has been trained or evaluated; no performance
results are available.

## Intended use and model scope

These models are intended only for the planned comparative research study,
not for clinical decision-making:

- ResNet18
- EfficientNet-B0
- MobileNetV2

The factory supports Torchvision ImageNet initialization and random
initialization for software testing. Each architecture replaces its classifier
with a single raw-logit output for binary classification.

## Training and evaluation protocol

The configured protocol uses two transfer-learning phases, validation-based
checkpoint selection, batch size 32, and six conditions (the three
architectures, each with horizontal flip disabled/enabled). Training settings
and known implementation decisions are recorded in
[`../configs/experiment.toml`](../configs/experiment.toml) and
[`methodology.md`](methodology.md). The evaluation implementation provides
threshold metrics, ROC-AUC, Average Precision, confusion matrices, and
authorization-gated final-test evaluation. No real prediction artifacts or
final-test results exist.

## Data and limitations

The local dataset has 5,552 audited grayscale images, but archive identity,
license/redistribution permissions, and class semantics are not independently
verified. Patient identifiers could not be recovered; patient overlap is
**UNKNOWN**, and patient-level independence/generalization is not established.
The held-out test partition remains protected by an explicit authorization
workflow.

The configured cardiac ROI remains provisional and has not been approved or
frozen. Grad-CAM and CAR are exploratory attention measures and do not
establish clinical localization or validity. No external clinical validation,
prospective evaluation, subgroup analysis, or intended-use assessment has
been performed.

**Non-clinical use only:** do not use these models or outputs to diagnose,
triage, or guide patient care.
