# Content preservation checklist

All Markdown inputs are copied byte-for-byte under `source/markdown/`; the generated TeX is a conversion and does not modify report originals. Tables use exact source CSV cell strings. The checklist maps each source file and heading to its generated TeX destination.

| Source Markdown | Section / heading | Generated TeX |
|---|---|---|
| `COMPREHENSIVE_RESEARCH_PROJECT_REPORT.md` | Comprehensive Research Project Report | `frontmatter/report_overview.tex` |
| `COMPREHENSIVE_RESEARCH_PROJECT_REPORT.md` | Cardiomegaly Classification Research Project | `frontmatter/report_overview.tex` |
| `COMPREHENSIVE_RESEARCH_PROJECT_REPORT.md` | How to read this report | `frontmatter/report_overview.tex` |
| `COMPREHENSIVE_RESEARCH_PROJECT_REPORT.md` | Chapters | `frontmatter/report_overview.tex` |
| `COMPREHENSIVE_RESEARCH_PROJECT_REPORT.md` | Appendices | `frontmatter/report_overview.tex` |
| `COMPREHENSIVE_RESEARCH_PROJECT_REPORT.md` | Evidence and visual registers | `frontmatter/report_overview.tex` |
| `COMPREHENSIVE_RESEARCH_PROJECT_REPORT.md` | Principal conclusions, narrowly stated | `frontmatter/report_overview.tex` |
| `COMPREHENSIVE_RESEARCH_PROJECT_REPORT.md` | Report-specific visual evidence | `frontmatter/report_overview.tex` |
| `EVIDENCE_REGISTER.md` | Evidence Register | `frontmatter/evidence_register.tex` |
| `REPORT_README.md` | Comprehensive report: organization and use | `frontmatter/report_readme.tex` |
| `REPORT_README.md` | Evidence hierarchy | `frontmatter/report_readme.tex` |
| `REPORT_README.md` | Supplied report tables and figures | `frontmatter/report_readme.tex` |
| `REPORT_README.md` | Reproducibility and compilation | `frontmatter/report_readme.tex` |
| `REPORT_README.md` | Exclusions | `frontmatter/report_readme.tex` |
| `REPORT_README.md` | Status and open work | `frontmatter/report_readme.tex` |
| `VISUAL_ASSET_REGISTER.md` | Visual Asset Register | `frontmatter/visual_asset_register.tex` |
| `VISUAL_ASSET_REGISTER.md` | Report-specific figure numbering and source map | `frontmatter/visual_asset_register.tex` |
| `VISUAL_ASSET_REGISTER.md` | Original repository visual locations | `frontmatter/visual_asset_register.tex` |
| `VISUAL_ASSET_REGISTER.md` | Internal-only visual material | `frontmatter/visual_asset_register.tex` |
| `VISUAL_ASSET_REGISTER.md` | Files and paths | `frontmatter/visual_asset_register.tex` |
| `appendices/A_stage_evidence_index.md` | Appendix A. Stage-to-Evidence Index | `appendices/appendix_A.tex` |
| `appendices/A_stage_evidence_index.md` | A.1 Stage outputs versus verification | `appendices/appendix_A.tex` |
| `appendices/A_stage_evidence_index.md` | A.2 Separate engineering milestone scheme | `appendices/appendix_A.tex` |
| `appendices/B_experiment_configurations_histories.md` | Appendix B. Six-Run Configurations and Full Epoch Histories | `appendices/appendix_B.tex` |
| `appendices/B_experiment_configurations_histories.md` | B.1 Shared configuration | `appendices/appendix_B.tex` |
| `appendices/B_experiment_configurations_histories.md` | B.2 Run-level record | `appendices/appendix_B.tex` |
| `appendices/B_experiment_configurations_histories.md` | B.3 Full epoch records | `appendices/appendix_B.tex` |
| `appendices/C_complete_metrics.md` | Appendix C. Complete Validation and Test Metrics | `appendices/appendix_C.tex` |
| `appendices/C_complete_metrics.md` | C.1 Validation tables | `appendices/appendix_C.tex` |
| `appendices/C_complete_metrics.md` | C.2 Test tables | `appendices/appendix_C.tex` |
| `appendices/C_complete_metrics.md` | C.3 Accuracy of copies | `appendices/appendix_C.tex` |
| `appendices/D_statistical_methods_results.md` | Appendix D. Statistical Methods and Results | `appendices/appendix_D.tex` |
| `appendices/D_statistical_methods_results.md` | D.1 Outcome definitions | `appendices/appendix_D.tex` |
| `appendices/D_statistical_methods_results.md` | D.2 Validation protocol | `appendices/appendix_D.tex` |
| `appendices/D_statistical_methods_results.md` | D.3 Stage 13 protocol and output tables | `appendices/appendix_D.tex` |
| `appendices/D_statistical_methods_results.md` | D.4 Interpretation | `appendices/appendix_D.tex` |
| `appendices/E_provenance.md` | Appendix E. Checkpoint, Manifest, Archive and Stage 13 Provenance | `appendices/appendix_E.tex` |
| `appendices/E_provenance.md` | E.1 Dataset manifests and source package | `appendices/appendix_E.tex` |
| `appendices/E_provenance.md` | E.2 Checkpoint identities | `appendices/appendix_E.tex` |
| `appendices/E_provenance.md` | E.3 Stage 13 lock, authorization, and artifacts | `appendices/appendix_E.tex` |
| `appendices/E_provenance.md` | E.4 Attempt chronology and source-output chain | `appendices/appendix_E.tex` |
| `appendices/E_provenance.md` | E.5 Limits on provenance | `appendices/appendix_E.tex` |
| `appendices/F_software_catalog.md` | Appendix F. Software Module, Script and Test Catalog | `appendices/appendix_F.tex` |
| `appendices/F_software_catalog.md` | F.1 Package modules | `appendices/appendix_F.tex` |
| `appendices/F_software_catalog.md` | F.2 Scripts (17) | `appendices/appendix_F.tex` |
| `appendices/F_software_catalog.md` | F.3 Tests | `appendices/appendix_F.tex` |
| `appendices/F_software_catalog.md` | F.4 Configuration and continuous integration | `appendices/appendix_F.tex` |
| `appendices/G_visual_catalog.md` | Appendix G. Complete Visual Asset Catalog | `appendices/appendix_G.tex` |
| `appendices/G_visual_catalog.md` | G.1 Inventory conventions | `appendices/appendix_G.tex` |
| `appendices/G_visual_catalog.md` | G.2 Existing repository and report figure files | `appendices/appendix_G.tex` |
| `appendices/G_visual_catalog.md` | G.3 Coverage and handling notes | `appendices/appendix_G.tex` |
| `appendices/G_visual_catalog.md` | G.4 CAR/ROI development comparison and review evidence | `appendices/appendix_G.tex` |
| `appendices/G_visual_catalog.md` | G.5 CAR result visualizations and provenance | `appendices/appendix_G.tex` |
| `appendices/H_glossary_open_inputs.md` | Appendix H. Glossary and Unresolved Author Inputs | `appendices/appendix_H.tex` |
| `appendices/H_glossary_open_inputs.md` | H.1 Glossary | `appendices/appendix_H.tex` |
| `appendices/H_glossary_open_inputs.md` | H.2 Unresolved scientific and governance questions | `appendices/appendix_H.tex` |
| `appendices/H_glossary_open_inputs.md` | H.3 Author-supplied publication inputs | `appendices/appendix_H.tex` |
| `appendices/I_auxiliary_research_engineering_ledger.md` | Appendix I. Auxiliary Research and Engineering Activity Ledger | `appendices/appendix_I.tex` |
| `chapters/01_front_matter_record_control.md` | 1. Front Matter and Record Control | `chapters/chapter_01.tex` |
| `chapters/01_front_matter_record_control.md` | 1.1 Report purpose | `chapters/chapter_01.tex` |
| `chapters/01_front_matter_record_control.md` | 1.2 Record scope and control | `chapters/chapter_01.tex` |
| `chapters/01_front_matter_record_control.md` | 1.3 Evidence classes | `chapters/chapter_01.tex` |
| `chapters/01_front_matter_record_control.md` | 1.4 Record-preservation rules | `chapters/chapter_01.tex` |
| `chapters/01_front_matter_record_control.md` | 1.5 Scope exclusions | `chapters/chapter_01.tex` |
| `chapters/02_executive_summary.md` | 2. Executive Summary | `chapters/chapter_02.tex` |
| `chapters/02_executive_summary.md` | 2.1 Project in brief | `chapters/chapter_02.tex` |
| `chapters/02_executive_summary.md` | 2.2 Main results and decisions | `chapters/chapter_02.tex` |
| `chapters/02_executive_summary.md` | 2.3 Research and engineering contribution | `chapters/chapter_02.tex` |
| `chapters/02_executive_summary.md` | 2.4 Principal evidence constraints | `chapters/chapter_02.tex` |
| `chapters/02_executive_summary.md` | 2.5 Executive evidence pointers | `chapters/chapter_02.tex` |
| `chapters/03_background_research_questions.md` | 3. Project Background and Research Questions | `chapters/chapter_03.tex` |
| `chapters/03_background_research_questions.md` | 3.1 Motivation and intended scope | `chapters/chapter_03.tex` |
| `chapters/03_background_research_questions.md` | 3.2 Research questions represented by the completed runs | `chapters/chapter_03.tex` |
| `chapters/03_background_research_questions.md` | 3.3 Intended contribution and claims boundary | `chapters/chapter_03.tex` |
| `chapters/03_background_research_questions.md` | 3.4 Literature context and dataset identity | `chapters/chapter_03.tex` |
| `chapters/04_research_chronology.md` | 4. Complete 14-Stage Research Chronology | `chapters/chapter_04.tex` |
| `chapters/04_research_chronology.md` | 4.1 Chronological interpretation | `chapters/chapter_04.tex` |
| `chapters/04_research_chronology.md` | 4.2 Distinct engineering milestones | `chapters/chapter_04.tex` |
| `chapters/05_literature_methodological_rationale.md` | 5. Literature Review and Methodological Rationale | `chapters/chapter_05.tex` |
| `chapters/05_literature_methodological_rationale.md` | 5.1 Scope of the review | `chapters/chapter_05.tex` |
| `chapters/05_literature_methodological_rationale.md` | 5.2 Dataset and labels in context | `chapters/chapter_05.tex` |
| `chapters/05_literature_methodological_rationale.md` | 5.3 Architecture and transfer-learning rationale | `chapters/chapter_05.tex` |
| `chapters/05_literature_methodological_rationale.md` | 5.4 Horizontal reflection rationale | `chapters/chapter_05.tex` |
| `chapters/05_literature_methodological_rationale.md` | 5.5 Calibration and paired statistics rationale | `chapters/chapter_05.tex` |
| `chapters/05_literature_methodological_rationale.md` | 5.6 Rationale and limitations in one view | `chapters/chapter_05.tex` |
| `chapters/06_dataset_provenance_governance.md` | 6. Dataset, Provenance and Governance | `chapters/chapter_06.tex` |
| `chapters/06_dataset_provenance_governance.md` | 6.1 Local inventory and recorded class counts | `chapters/chapter_06.tex` |
| `chapters/06_dataset_provenance_governance.md` | 6.2 Provenance and class semantics | `chapters/chapter_06.tex` |
| `chapters/06_dataset_provenance_governance.md` | 6.3 Integrity and patient mapping | `chapters/chapter_06.tex` |
| `chapters/06_dataset_provenance_governance.md` | 6.4 Manifests and audit provenance | `chapters/chapter_06.tex` |
| `chapters/06_dataset_provenance_governance.md` | 6.5 Preprocessing and label handling | `chapters/chapter_06.tex` |
| `chapters/06_dataset_provenance_governance.md` | 6.6 Governance and access | `chapters/chapter_06.tex` |
| `chapters/07_software_architecture_implementation.md` | 7. Software Architecture and Implementation | `chapters/chapter_07.tex` |
| `chapters/07_software_architecture_implementation.md` | 7.1 Package organization | `chapters/chapter_07.tex` |
| `chapters/07_software_architecture_implementation.md` | 7.2 Data pipeline | `chapters/chapter_07.tex` |
| `chapters/07_software_architecture_implementation.md` | 7.3 Model implementations | `chapters/chapter_07.tex` |
| `chapters/07_software_architecture_implementation.md` | 7.4 Training engine | `chapters/chapter_07.tex` |
| `chapters/07_software_architecture_implementation.md` | 7.5 Evaluation and provenance gates | `chapters/chapter_07.tex` |
| `chapters/07_software_architecture_implementation.md` | 7.6 Statistics, efficiency and explainability | `chapters/chapter_07.tex` |
| `chapters/07_software_architecture_implementation.md` | 7.7 Scripts, tests and report support | `chapters/chapter_07.tex` |
| `chapters/07_software_architecture_implementation.md` | 7.8 Architecture and data-flow diagram | `chapters/chapter_07.tex` |
| `chapters/08_protocol_reproducibility.md` | 8. Experimental Protocol and Reproducibility | `chapters/chapter_08.tex` |
| `chapters/08_protocol_reproducibility.md` | 8.1 Design | `chapters/chapter_08.tex` |
| `chapters/08_protocol_reproducibility.md` | 8.2 Data path and preprocessing | `chapters/chapter_08.tex` |
| `chapters/08_protocol_reproducibility.md` | 8.3 Architecture, objective and optimization | `chapters/chapter_08.tex` |
| `chapters/08_protocol_reproducibility.md` | 8.4 Evaluation and statistical protocol | `chapters/chapter_08.tex` |
| `chapters/08_protocol_reproducibility.md` | 8.5 Reproducibility records | `chapters/chapter_08.tex` |
| `chapters/08_protocol_reproducibility.md` | 8.6 Reproducibility boundaries | `chapters/chapter_08.tex` |
| `chapters/09_six_experiments.md` | 9. Complete Records of All Six Experiments | `chapters/chapter_09.tex` |
| `chapters/09_six_experiments.md` | 9.1 Experiment set and common protocol | `chapters/chapter_09.tex` |
| `chapters/09_six_experiments.md` | 9.2 Six run identities and selected records | `chapters/chapter_09.tex` |
| `chapters/09_six_experiments.md` | 9.3 Run-specific interpretation | `chapters/chapter_09.tex` |
| `chapters/09_six_experiments.md` | Experiment 1 — ResNet18 without horizontal flip | `chapters/chapter_09.tex` |
| `chapters/09_six_experiments.md` | Experiment 2 — ResNet18 with horizontal flip | `chapters/chapter_09.tex` |
| `chapters/09_six_experiments.md` | Experiment 3 — EfficientNet-B0 without horizontal flip | `chapters/chapter_09.tex` |
| `chapters/09_six_experiments.md` | Experiment 4 — EfficientNet-B0 with horizontal flip | `chapters/chapter_09.tex` |
| `chapters/09_six_experiments.md` | Experiment 5 — MobileNetV2 without horizontal flip | `chapters/chapter_09.tex` |
| `chapters/09_six_experiments.md` | Experiment 6 — MobileNetV2 with horizontal flip | `chapters/chapter_09.tex` |
| `chapters/09_six_experiments.md` | 9.4 Training-history interpretation | `chapters/chapter_09.tex` |
| `chapters/10_validation_results.md` | 10. Validation Results | `chapters/chapter_10.tex` |
| `chapters/10_validation_results.md` | 10.1 Scope and selection effect | `chapters/chapter_10.tex` |
| `chapters/10_validation_results.md` | 10.2 Six-model performance | `chapters/chapter_10.tex` |
| `chapters/10_validation_results.md` | 10.3 ROC and precision–recall | `chapters/chapter_10.tex` |
| `chapters/10_validation_results.md` | 10.4 Calibration | `chapters/chapter_10.tex` |
| `chapters/10_validation_results.md` | 10.5 Validation comparisons and limitations | `chapters/chapter_10.tex` |
| `chapters/11_error_statistical_analyses.md` | 11. Comparative Error and Statistical Analyses | `chapters/chapter_11.tex` |
| `chapters/11_error_statistical_analyses.md` | 11.1 Stage 10 comparative error analysis | `chapters/chapter_11.tex` |
| `chapters/11_error_statistical_analyses.md` | 11.2 Stage 11 validation statistical analysis | `chapters/chapter_11.tex` |
| `chapters/11_error_statistical_analyses.md` | 11.3 Stage 13 test statistical analysis | `chapters/chapter_11.tex` |
| `chapters/11_error_statistical_analyses.md` | 11.4 Interpretation safeguards | `chapters/chapter_11.tex` |
| `chapters/12_model_selection.md` | 12. Stage 12 Model-Selection Rationale | `chapters/chapter_12.tex` |
| `chapters/12_model_selection.md` | 12.1 Evidence available at selection | `chapters/chapter_12.tex` |
| `chapters/12_model_selection.md` | 12.2 Approved roles | `chapters/chapter_12.tex` |
| `chapters/12_model_selection.md` | 12.3 Statistical evidence and safeguards | `chapters/chapter_12.tex` |
| `chapters/12_model_selection.md` | 12.4 Decision source and limitations | `chapters/chapter_12.tex` |
| `chapters/13_independent_test_evaluation.md` | 13. Stage 13 Independent Test Evaluation | `chapters/chapter_13.tex` |
| `chapters/13_independent_test_evaluation.md` | 13.1 Frozen protocol | `chapters/chapter_13.tex` |
| `chapters/13_independent_test_evaluation.md` | 13.2 Attempt 01 and Attempt 02 chronology | `chapters/chapter_13.tex` |
| `chapters/13_independent_test_evaluation.md` | 13.3 All-six test results | `chapters/chapter_13.tex` |
| `chapters/13_independent_test_evaluation.md` | 13.4 Figures and calibration | `chapters/chapter_13.tex` |
| `chapters/13_independent_test_evaluation.md` | 13.5 Paired comparisons and uncertainty | `chapters/chapter_13.tex` |
| `chapters/13_independent_test_evaluation.md` | 13.6 Provenance records | `chapters/chapter_13.tex` |
| `chapters/14_engineering_deployment_verification.md` | 14. Engineering, Deployment and Verification History | `chapters/chapter_14.tex` |
| `chapters/14_engineering_deployment_verification.md` | 14.1 Engineering milestones are not research stages | `chapters/chapter_14.tex` |
| `chapters/14_engineering_deployment_verification.md` | 14.2 Local engineering environment and CI | `chapters/chapter_14.tex` |
| `chapters/14_engineering_deployment_verification.md` | 14.3 Kaggle and GPU deployment controls | `chapters/chapter_14.tex` |
| `chapters/14_engineering_deployment_verification.md` | 14.4 Test-evaluation authorization and export correction | `chapters/chapter_14.tex` |
| `chapters/14_engineering_deployment_verification.md` | 14.5 Source-package revision discrepancy | `chapters/chapter_14.tex` |
| `chapters/14_engineering_deployment_verification.md` | 14.6 Explainability, ROI review and efficiency profiling | `chapters/chapter_14.tex` |
| `chapters/14_engineering_deployment_verification.md` | 14.6.1 Grad-CAM | `chapters/chapter_14.tex` |
| `chapters/14_engineering_deployment_verification.md` | 14.6.2 CAR, frozen ROI identity and researcher-reported verbal approval | `chapters/chapter_14.tex` |
| `chapters/14_engineering_deployment_verification.md` | Approval evidence and configuration identity | `chapters/chapter_14.tex` |
| `chapters/14_engineering_deployment_verification.md` | Validation-only data, execution and outputs | `chapters/chapter_14.tex` |
| `chapters/14_engineering_deployment_verification.md` | Protocol-specified no-flip contrasts | `chapters/chapter_14.tex` |
| `chapters/14_engineering_deployment_verification.md` | Reviewer assessment and approval form | `chapters/chapter_14.tex` |
| `chapters/14_engineering_deployment_verification.md` | 14.6.3 Efficiency profiling | `chapters/chapter_14.tex` |
| `chapters/14_engineering_deployment_verification.md` | 14.7 Reproducibility and source-tracking correction | `chapters/chapter_14.tex` |
| `chapters/14_engineering_deployment_verification.md` | 14.8 Additional auxiliary activity and evidence limits | `chapters/chapter_14.tex` |
| `chapters/15_discussion_limitations.md` | 15. Integrated Discussion and Limitations | `chapters/chapter_15.tex` |
| `chapters/15_discussion_limitations.md` | 15.1 What the evidence supports | `chapters/chapter_15.tex` |
| `chapters/15_discussion_limitations.md` | 15.2 Limitations that condition all interpretation | `chapters/chapter_15.tex` |
| `chapters/15_discussion_limitations.md` | 15.3 No diagnostic or clinical claim | `chapters/chapter_15.tex` |
| `chapters/15_discussion_limitations.md` | 15.4 Reporting implications | `chapters/chapter_15.tex` |
| `chapters/16_conclusions_future_research.md` | 16. Conclusions and Future Research | `chapters/chapter_16.tex` |
| `chapters/16_conclusions_future_research.md` | 16.1 Conclusions from the project record | `chapters/chapter_16.tex` |
| `chapters/16_conclusions_future_research.md` | 16.2 What remains unknown | `chapters/chapter_16.tex` |
| `chapters/16_conclusions_future_research.md` | 16.3 Future work (not new roadmap stages) | `chapters/chapter_16.tex` |

## Machine-readable tables

All 22 aggregate CSV files are copied unchanged under `tables/`, converted to full-row longtable TeX, and grouped into Appendices B (four experiment/history tables), C (nine metrics/calibration tables), D (six Stage 13 statistical tables), and the Stage 14 CAR result summaries. `all_training_history.csv` contains all 90 history rows with its original 13 columns and precision.

## Figures and known conversion constraints

All 44 report figures are included under `figures/`, including four CAR plots generated from validation-only results. Nine previously corrected report-local Stage 13 SVGs are preserved rather than overwritten from their source copies; corresponding PNG renderings are included. All 15 SVG figures are embedded from pre-rendered PNG assets under `figures/raster/`. The report uses no manuscript PDF figures. Overleaf can compile the bundled PNG assets with pdfLaTeX; no shell escape or external converter is needed.

The `evidence/` folder contains the exact validation-only Grad-CAM prediction table and generation manifest cited in Chapter 14. It contains selected validation-example records, not the full validation prediction exports.

Appendix G's source header has five fields while its data rows have six; the TeX conversion corrects the header to `Numerical source` and `Origin / status`, then emits three coordinated landscape longtables keyed by a stable record number. Appendix I is emitted as four coordinated landscape longtables keyed by activity ID. These generated views preserve each complete Markdown row and improve wrapping without duplicating or shortening source evidence.

The source of Chapter 6 abbreviated the split-integrity report reference to `.md`; no corresponding Markdown file exists in the repository. The TeX conversion explicitly records that no companion Markdown report was found, while preserving the original Markdown unchanged.

Chapter 7's shorthand source-module names are expanded to `src/cardiomegaly/` paths in TeX. Appendix F identifies package-relative module filenames explicitly, and Appendix G's visual-register link is converted to the repository-root path.

Validation performed: source Markdown byte comparisons, exact CSV and evidence-sidecar copy comparisons, unchanged image copy comparisons and preserved visual-correction asset checks, CSV/TeX row-count checks, citation-key and cross-reference membership checks, expected chapter/appendix counts, figure, caption, heading, and asset-path checks, and Overleaf ZIP integrity/inventory checks. Source paths are kept outside captions, generated section prefixes defer to LaTeX numbering, and table widths account for inter-column padding. The regenerated project was compiled locally with MiKTeX using pdfLaTeX, BibTeX, pdfLaTeX, and pdfLaTeX, producing a 290-page PDF. The ZIP passed archive integrity and inventory checks; a hosted Overleaf PDF was not verified.
