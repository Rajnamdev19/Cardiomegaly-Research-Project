# Appendix A. Stage-to-Evidence Index

The stage numbering and completion status are taken from `RESEARCH_LOG.md`. “Evidence” links identify primary records where present and narrative documentation otherwise. Historical engineering milestones are distinct.

| Stage | Status | Primary evidence paths | Main report location |
|---|---|---|---|
| 1. Dataset preparation and research setup | Complete | `results/data_audit/milestone2-final/audit_report.json`; `results/data_audit/milestone2-final/image_manifest.csv`; `data/manifests/split_manifest.csv`; `results/reports/split_integrity_report.json` | Chapters 4, 6 |
| 2. Model development | Complete | `src/cardiomegaly/models/`; `docs/architecture.md`; model tests | Chapters 4, 7 |
| 3. Model training | Complete | Six ZIP archives in `cloud/kaggle/experiment_exports/`; `analysis_outputs/all_training_history.csv`; `analysis_outputs/consolidated_experiment_results.csv` | Chapters 4, 8, 9; Appendix B |
| 4. Reproducibility and checkpoint verification | Complete | `cloud/kaggle/private_upload/source_package/source_manifest.json`; each run `artifact_provenance.json`; compatibility workflow source and historical PASS record | Chapters 4, 14; Appendix E |
| 5. Validation inference | Complete | `validation_outputs/backups/validation_predictions_backup.zip`; validation analysis bundle; inference runner and metadata | Chapters 4, 10 |
| 6. Prediction verification | Complete | Validation inference metadata and verification report in archived bundle; `RESEARCH_LOG.md` Stage 6 | Chapters 4, 10 |
| 7. Performance evaluation | Complete | Validation `validation_model_metrics.csv`, `validation_confusion_matrices.csv`, report and prediction archives | Chapters 4, 10; Appendix C |
| 8. Calibration analysis | Complete | `validation_calibration_backup.zip`: metrics, bins, report, metadata and figure | Chapters 4, 10; Appendix C |
| 9. Prediction and analysis backups | Complete | Five validation ZIPs and `stage13_independent_test_evaluation_backup.zip`; archive integrity record in `RESEARCH_LOG.md` | Chapters 4, 14; Appendix E |
| 10. Comparative error analysis | Complete | `validation_error_analysis_backup.zip`: aggregate report/metadata/tables/plots | Chapters 4, 11; Appendix C |
| 11. Statistical comparative analysis | Complete | `validation_statistical_backup.zip`; `docs/validation_statistical_analysis_plan.md`; statistical code | Chapters 4, 11; Appendix D |
| 12. Final model-selection decision | Complete | `MODEL_SELECTION_DECISION.md`; `RESEARCH_LOG.md` Stage 12 | Chapters 4, 12 |
| 13. Independent test evaluation | Complete | lock/authorization; Attempt 01/02 directories; analysis metadata, output inventory, machine-readable outputs/report; consolidated backup ZIP | Chapters 4, 13; Appendices C–E |
| 14. Research paper preparation | In progress | `docs/manuscript_preparation/`; this report directory; `RESEARCH_LOG.md` Stage 14 | Chapters 1–16 |

## A.1 Stage outputs versus verification

The ledger distinguishes producing an artifact from verifying it. For example, Stage 4 compatibility was load-only and did not run inference; Stage 13 did run authorized inference once. Stage 9 preservation includes owner-reported off-machine copying, which was not independently inspected in this workspace. The evidence register labels those boundaries.

## A.2 Separate engineering milestone scheme

Engineering milestones 0–12 are listed in `docs/implementation_plan.md` and historical `docs/PROJECT_STATUS.md`; they are not appended to this stage table and do not change the fixed 14-stage roadmap.
