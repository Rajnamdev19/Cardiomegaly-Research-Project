# 16. Conclusions and Future Research

## 16.1 Conclusions from the project record

The project completed a six-condition architecture/augmentation comparison, validation-based model selection, exploratory error and paired statistical analyses, and a frozen Stage 13 image-level test evaluation with recorded provenance. It also implemented substantial data, training, evaluation, reproducibility, testing, Kaggle deployment, and report-generation infrastructure.

The approved Stage 12 roles remain ResNet18 without flip (primary) and EfficientNet-B0 without flip (secondary). Stage 13 included all six checkpoints and did not change those roles. All reported findings remain limited to the supplied data and the recorded image-level protocol.

## 16.2 What remains unknown

The report cannot resolve the archive’s exact source identity, derivative label provenance, clinical meaning of the negative class, patient-level independence, cross-partition patient overlap, natural clinical prevalence, licensing, redistribution rights, external performance, or clinical utility. It also cannot substitute for author-provided governance statements.

## 16.3 Future work (not new roadmap stages)

The following are recommendations for research planning, not additions or renumbering of the fixed 14 stages:

- Establish source archive/member identity, authoritative dataset citation, label-generation provenance, and license/redistribution terms.
- Recover an authorized patient crosswalk if possible and determine whether any partition overlap exists; do not infer IDs from filenames or ordering.
- If appropriate and authorized, design a prospectively specified patient-disjoint and/or external-site replication before making generalization claims.
- Assess variation across seeds and cohorts using a predeclared protocol.
- Resolve ethics/data-use, privacy, and author declarations before publication or release.
- Resolve the source-package revision/manifest discrepancy before claiming exact source-package reproducibility.
- Complete manuscript compilation and visual review in an IEEEtran-capable LaTeX environment; retain the manuscript as a separate publication artifact.

These are not results, and none authorizes rerunning the completed Stage 13 evaluation.
