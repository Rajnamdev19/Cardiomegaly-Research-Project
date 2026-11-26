# 3. Project Background and Research Questions

## 3.1 Motivation and intended scope

The project concerns binary image classification of chest radiographs using three established CNN architectures and a controlled training augmentation contrast. It also aimed to create an engineering pipeline that separates data preparation, training, evaluation, statistical analysis, reproducibility, efficiency, and exploratory explainability rather than combining them into a single score.

The study is bounded to a supplied image collection with literal `true` and `false` directory names. An external publication reportedly describes matching aggregate counts and associates those labels with cardiomegaly and normal, but that report does not independently establish the identity or clinical meaning of the local images. The project therefore treats the classes operationally and does not use “clinically normal” as a validated target description.

## 3.2 Research questions represented by the completed runs

1. How do ResNet18, EfficientNet-B0, and MobileNetV2 compare on the same supplied image-level development and test partitions under a common training protocol?
2. How do the recorded results differ descriptively when additional training-time horizontal reflection is enabled or disabled?
3. How do discrimination, fixed-threshold classification, and probability calibration differ across all six conditions?
4. What do the prespecified paired architecture tests and image-level bootstrap intervals show, subject to the design’s unknown patient linkage?
5. Can the six runs and subsequent analyses be reconstructed from their configuration, history, environment, checkpoint, prediction, and output-provenance records?

The six conditions differ by architecture and optional horizontal flip; the basic training pipeline also uses rotation and brightness/contrast jitter in both conditions. No inferential test of the flip factor was specified, and the results do not establish a causal or general augmentation effect.

## 3.3 Intended contribution and claims boundary

The defensible contribution is a documented six-condition comparison with archived run and evaluation provenance, supported by explicit separation of validation-based model selection and frozen test evaluation. The project does not establish novel architecture methodology, patient-level generalization, external transportability, diagnosis effectiveness, or clinical deployment readiness.

## 3.4 Literature context and dataset identity

NIH ChestX-ray8/14 and CheXpert demonstrate the scale and label complexities of chest-radiograph research; they do not prove this derivative dataset’s identity or its label-generation process. A 2026 CardioGraphFormer report describes a Kaggle dataset with matching aggregate counts, class balance, PNG format, and 128×128 model input, but exact image membership/bytes across the local, Kaggle, and referenced Zenodo resources are unverified. Its own reported metrics and confusion counts appear inconsistent if interpreted as the same full stated test partition; the project does not use those published values as a numerical comparator.

The detailed focused literature review is `docs/manuscript_preparation/12_related_literature_review.md`; the reference list is `docs/references.md` and the separate IEEE bibliography. The review is not systematic or exhaustive and cannot support an exhaustive novelty claim.
