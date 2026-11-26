# Comprehensive Research Project Report

## Cardiomegaly Classification Research Project

**Stage 14 deliverable — research project record**  
**Roadmap status:** Stages 1–13 complete; Stage 14 in progress.  
**Report status:** Evidence-based report with an auxiliary research and engineering activity ledger.  
**CAR status:** Narrow Candidate 1 was frozen with researcher-reported verbal approval; validation-only CAR and protocol-specified no-flip comparisons were completed for all six conditions.  
**Repository revision reviewed:** `af36c26` (`master`); pre-existing manuscript worktree changes are not part of this report.

> **Scope and safety statement.** This report documents the research and engineering journey through Stage 13 and the current Stage 14 work. It is not the separate IEEE manuscript, a clinical validation, or a claim of diagnostic effectiveness. Training, classification evaluation, classification metrics, and Stage 13 analyses were not rerun. Validation-only CAR calculations used per-image Grad-CAM forward/gradient passes with existing frozen checkpoints and archived prediction outputs; the CAR contrasts are selection-affected. Selected training-partition ROI review images are included as qualitative evidence only. Held-out test image contents, full prediction exports, credentials, and restricted dataset files are not included.

## How to read this report

This report is one continuous document split into linked chapters and appendices. Read chapters 1–16 in order. Original artifacts and machine-readable data take precedence over narrative summaries; see [Evidence Register](EVIDENCE_REGISTER.md) for each claim’s evidence class and uncertainty. Figures and their provenance are catalogued in [Visual Asset Register](VISUAL_ASSET_REGISTER.md).

## Chapters

1. [Front Matter and Record Control](chapters/01_front_matter_record_control.md)
2. [Executive Summary](chapters/02_executive_summary.md)
3. [Project Background and Research Questions](chapters/03_background_research_questions.md)
4. [Complete 14-Stage Research Chronology](chapters/04_research_chronology.md)
5. [Literature Review and Methodological Rationale](chapters/05_literature_methodological_rationale.md)
6. [Dataset, Provenance and Governance](chapters/06_dataset_provenance_governance.md)
7. [Software Architecture and Implementation](chapters/07_software_architecture_implementation.md)
8. [Experimental Protocol and Reproducibility](chapters/08_protocol_reproducibility.md)
9. [Complete Records of All Six Experiments](chapters/09_six_experiments.md)
10. [Validation Results](chapters/10_validation_results.md)
11. [Comparative Error and Statistical Analyses](chapters/11_error_statistical_analyses.md)
12. [Stage 12 Model-Selection Rationale](chapters/12_model_selection.md)
13. [Stage 13 Independent Test Evaluation](chapters/13_independent_test_evaluation.md)
14. [Engineering, Deployment and Verification History](chapters/14_engineering_deployment_verification.md)
15. [Integrated Discussion and Limitations](chapters/15_discussion_limitations.md)
16. [Conclusions and Future Research](chapters/16_conclusions_future_research.md)

## Appendices

- [A. Stage-to-Evidence Index](appendices/A_stage_evidence_index.md)
- [B. Six-Run Configurations and Full Epoch Histories](appendices/B_experiment_configurations_histories.md)
- [C. Complete Validation and Test Metrics](appendices/C_complete_metrics.md)
- [D. Statistical Methods and Results](appendices/D_statistical_methods_results.md)
- [E. Checkpoint, Manifest, Archive and Stage 13 Provenance](appendices/E_provenance.md)
- [F. Software Module, Script and Test Catalog](appendices/F_software_catalog.md)
- [G. Visual Evidence Catalog](appendices/G_visual_catalog.md)
- [H. Glossary and Unresolved Author Inputs](appendices/H_glossary_open_inputs.md)
- [I. Auxiliary Research and Engineering Activity Ledger](appendices/I_auxiliary_research_engineering_ledger.md)

## Evidence and visual registers

- [Claim-to-source Evidence Register](EVIDENCE_REGISTER.md)
- [Visual Asset Register](VISUAL_ASSET_REGISTER.md)
- [Report organization and usage notes](REPORT_README.md)

## Principal conclusions, narrowly stated

The project completed a six-condition comparison of three ImageNet-initialized convolutional architectures under two training-time horizontal-flip conditions, using one seed and an image-level train/validation/test partition. Validation results informed the Stage 12 roles: ResNet18 without flip is the approved primary model; EfficientNet-B0 without flip is the approved secondary calibration-focused model. Stage 13 evaluated all six frozen checkpoints on 1,114 balanced held-out images at threshold 0.5. Its analysis used corrected prediction identifiers after the first inference export’s basename IDs failed uniqueness checks; prediction values were preserved and inference was not repeated.

Results are bounded to this supplied sample and protocol. Dataset identity and label provenance remain uncertain; the negative directory label is not established as clinically normal; patient-level independence and cross-partition patient overlap are unknown; natural clinical prevalence is unknown; no external or clinical validation or multi-seed/multi-site assessment was performed.

## Report-specific visual evidence

The figure copies under `figures/` do not alter original figures. They are embedded in the corresponding compiled chapters and individually traceable in the Visual Asset Register. Three report-specific SVG diagrams were generated from the audited partition counts, the recorded workflow, and the source-module architecture; two statistical charts visualize preserved Stage 13 aggregate CSV values without recalculating results. Selected training-partition ROI review examples and two validation Grad-CAM examples are included; no held-out test image was used.
