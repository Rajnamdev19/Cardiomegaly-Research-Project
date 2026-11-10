# Implementation plan

This is the historical engineering implementation plan, not the fixed
14-stage research roadmap or a source of current stage status. Its original
dataset-audit and split-verification prerequisites are complete. See
[`../RESEARCH_LOG.md`](../RESEARCH_LOG.md) for the authoritative research
ledger and current evidence.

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

## Historical completion record

The engineering milestones 0–12 were recorded complete at the time of this
plan's last status update. The statements in that historical update about
training and final-test evaluation predate the completed research runs and
Stage 13 evaluation. They do not supersede `RESEARCH_LOG.md` or authorize
rerunning Stage 13.
