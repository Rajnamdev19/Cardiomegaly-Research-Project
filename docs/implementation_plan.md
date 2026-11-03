# Implementation plan

Milestones are sequential. Dataset-dependent model work remains blocked until
the audit and split checks are complete.

| Milestone | Objective and acceptance criteria |
|---|---|
| 0. Workspace reconnaissance | Record existing files, dataset shape, Git state, Python, dependencies, and hardware without modifying raw data. |
| 1. Engineering foundation | Establish package layout, packaging/tool configuration, CI, initial protocol config, docs, and tests; run checks and record exact outcomes. |
| 2. Dataset discovery and audit | Test discovery, validate all files/labels/modes/dimensions, check corruption and duplicates, and save an audit report without changing source data. |
| 3. Leakage and split verification | Recover/cross-reference patient IDs where possible, quantify overlap, create validation split only within development data, and save an immutable manifest. |
| 4. Preprocessing and augmentation | Implement tested RGB replication, ImageNet normalization, deterministic evaluation transforms, and controlled training augmentation. |
| 5. Model architectures | Implement the three specified pretrained models, one-logit heads, and documented final convolutional blocks with freeze/unfreeze tests. |
| 6. Training engine | Implement and test the two training phases, validation-based checkpoint selection, scheduling, logging, and resumable checkpoints. |
| 7. Evaluation | Produce test predictions and diagnostic metrics/plots with bootstrap intervals after model selection is frozen. |
| 8. Efficiency profiling | Measure parameters, model size, MACs/FLOPs, latency, and training time with documented hardware and conventions. |
| 9. Grad-CAM and CAR | Implement architecture-specific Grad-CAM, validate/freeze the ROI on development data, and calculate CAR without test-set tuning. |
| 10. Error analysis and statistics | Generate TP/TN/FP/FN analysis and the specified paired tests with multiple-comparison correction. |
| 11. Visualization and reporting | Generate diagnostic, efficiency, Pareto, explainability, statistical, and reproducibility outputs without a composite score; report unavailable analyses explicitly and gate CAR on a frozen, hash-verified ROI. |
| 12. Reproducibility and release | Verify documentation, licensing, artifact handling, tests, and traceability; prepare release without claiming clinical readiness. |

## Current completion

Milestones 0–12 implementation work is complete and awaits human
release-readiness review. This does not authorize distribution, research
training, ROI approval, or final-test evaluation. No research model has been
trained and no final-test evaluation has been run.
