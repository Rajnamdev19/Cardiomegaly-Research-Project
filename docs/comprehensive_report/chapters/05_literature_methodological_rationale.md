# 5. Literature Review and Methodological Rationale

## 5.1 Scope of the review

The project’s Stage 14 literature review covers cardiomegaly classification and chest-radiograph datasets; CNN architectures and transfer learning; medical-image augmentation; probability calibration; paired classifier comparisons; and orientation-related confounders. The review used bibliographic/publisher records and focused supplementary searches. It did not maintain a database-complete search strategy, PRISMA flow, formal risk-of-bias assessment, or exhaustive screening record. It is a focused narrative evidence review, not a systematic review.

The source is `docs/manuscript_preparation/12_related_literature_review.md`; bibliographic entries and links are in `docs/references.md` and `docs/manuscript_preparation/ieee_latex/references.bib`.

## 5.2 Dataset and labels in context

NIH ChestX-ray8 and CheXpert illustrate large-scale chest-radiograph classification and weak/uncertain labels. They are context, not proof that this local 5,552-image collection is byte-identical to NIH or carries NIH report-derived labels. The project cites the intended Zenodo record 17937122 and notes a reported Guo (2026) paper describing aggregate-matching Kaggle data. Matching counts and resolution suggest a possible common source but do not establish the local archive’s membership, bytes, label construction, or licensing.

The CardioGraphFormer article’s reported metrics and confusion counts have an apparent internal discrepancy under the full stated test-count interpretation. This remains unresolved, and the project does not use those reported values as a numerical baseline. Other cardiomegaly papers use different datasets, tasks, or architectures. No claim of novelty follows from the focused review.

## 5.3 Architecture and transfer-learning rationale

ResNet18, EfficientNet-B0, and MobileNetV2 represent residual, compound-scaled, and mobile inverted-residual CNN families. The project used Torchvision ImageNet weight defaults, replacing each classification head with one logit. This is a controlled comparison of implemented model families, not a comprehensive search over architecture versions, initialization schemes, or hyperparameters.

Exact implementation details and architecture-specific fine-tuning modules are in Chapter 7 and Appendix B. Parameter counts are version-dependent and are reported in `docs/architecture.md`; they should not be treated as measured performance.

## 5.4 Horizontal reflection rationale

Horizontal reflection is a controlled additional training augmentation, not a universally valid transformation for chest radiographs. Prior chest-radiograph studies may include flipping among multiple transformations without isolating its effect; POTHER is relevant separately for orientation-related cues such as laterality markers. The project’s two augmentation conditions allow descriptive comparisons under the implemented setup, but only one run per condition was executed and no inferential flip-factor analysis was planned.

## 5.5 Calibration and paired statistics rationale

ROC-AUC and Average Precision characterize ranking/discrimination; threshold metrics describe decisions at a fixed operating point; ECE/MCE, calibration intercept/slope, Brier score and log loss address probability calibration or scoring. They are not interchangeable. Paired DeLong compares ROC-AUC for predictions on the same images; exact McNemar compares paired correctness at the fixed threshold. Paired image bootstrap intervals describe resampling uncertainty conditional on those images, not patient-level or between-site uncertainty.

The Stage 11 validation plan and frozen Stage 13 method apply three architecture pairs separately in each of two flip conditions, with six comparisons per test family and Bonferroni alpha 0.05/6. Flip/no-flip differences remain descriptive. The image-level pairing cannot account for unknown patient clustering.

## 5.6 Rationale and limitations in one view

The methodological choices aim at a repeatable six-condition comparison and traceable test evaluation. They do not remedy uncertainty about the data source/labels or patient-level split. Appropriate reporting therefore emphasizes the bounded protocol, full six-model outcomes, selection chronology, image-level unit, and uncertainty. Related methodological references and their intended claim scope are listed in the cited literature review; manuscript citations should not be copied as evidence of archive identity.
