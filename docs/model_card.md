# Model card: cardiomegaly comparison models

## Status

The six configured training conditions and the Stage 13 test evaluation are
complete. ResNet18 without horizontal flip is the approved primary research
model; EfficientNet-B0 without horizontal flip is the approved secondary
research model. The Stage 12 selection decision and Stage 13 results are
linked from [`../RESEARCH_LOG.md`](../RESEARCH_LOG.md). This card summarizes
scope and limitations; it is not a substitute for the recorded reports.

## Intended use and model scope

These models were developed for a comparative research study, not for
clinical decision-making:

- ResNet18
- EfficientNet-B0
- MobileNetV2

The factory supports Torchvision ImageNet initialization and random
initialization for software testing. Each architecture replaces its classifier
with a single raw-logit output for binary classification. The operational
folder mapping is `true` to positive and `false` to negative; the negative
class must not be interpreted as clinically normal.

## Training and evaluation protocol

The protocol used two transfer-learning phases, validation-based checkpoint
selection, batch size 32, and six conditions (the three architectures, each
with horizontal flip disabled/enabled). Training settings and known
implementation decisions are recorded in
[`../configs/experiment.toml`](../configs/experiment.toml) and
[`methodology.md`](methodology.md). The evaluation implementation provides
threshold metrics, ROC-AUC, Average Precision, confusion matrices, and
authorization-gated final-test evaluation. Stage 13 results and provenance
are recorded in the report linked from the research log.

## Data and limitations

The local dataset has 5,552 audited grayscale images, but dataset identity,
label provenance, license/redistribution permissions, and class semantics
remain uncertain. Patient identifiers could not be recovered; patient
overlap is **UNKNOWN**, and patient-level independence/generalization is not
established. Stage 13 evaluation is complete under its authorization and
frozen protocol; its results do not establish external or clinical
performance.

The configured cardiac ROI remains provisional and has not been approved or
frozen. Grad-CAM and CAR are exploratory attention measures and do not
establish clinical localization or validity. External and clinical
validation, prospective evaluation, subgroup analysis, and intended-use
assessment have not been performed.

**Non-clinical use only:** do not use these models or outputs to diagnose,
triage, or guide patient care.
