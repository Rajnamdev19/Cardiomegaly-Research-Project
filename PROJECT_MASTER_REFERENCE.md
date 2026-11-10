# Cardiomegaly Project Master Reference

This index organizes Stage 14 Research Paper Preparation. It is not a
manuscript and does not replace the approved 14-stage roadmap. The
authoritative stage ledger is [`RESEARCH_LOG.md`](./RESEARCH_LOG.md): Stages
1–13 COMPLETE; Stage 14 IN PROGRESS.

## Documentation hierarchy

1. [`RESEARCH_LOG.md`](./RESEARCH_LOG.md) is authoritative for the fixed
   14-stage roadmap, stage status, and evidence/provenance links.
2. Machine-readable manifests and outputs, plus their verified backups, are
   primary evidence for counts, results, and reproducibility. The research
   log identifies the relevant artifacts; do not rerun Stage 13.
3. [`MODEL_SELECTION_DECISION.md`](./MODEL_SELECTION_DECISION.md) preserves
   the Stage 12 model-selection decision and frozen test protocol. Stage 13
   execution and results are recorded in the report linked from the research
   log.
4. [`docs/methodology.md`](./docs/methodology.md) and
   [`configs/experiment.toml`](./configs/experiment.toml) describe the
   methodology and configuration, not stage status or result authority.
5. The manuscript-preparation documents synthesize evidence for Stage 14;
   verify their claims against the artifacts above before publication.
6. [`README.md`](./README.md) is the user-facing overview.
   [`docs/PROJECT_STATUS.md`](./docs/PROJECT_STATUS.md) and
   [`docs/implementation_plan.md`](./docs/implementation_plan.md) retain
   historical engineering-milestone records and are not current research
   status authorities.

## Reading order

1. [`00_complete_project_structure.md`](./docs/manuscript_preparation/00_complete_project_structure.md) —
   repository/Git state, directory purposes, generated and ignored areas,
   catalogue, and historical documentation context.
2. [`01_dataset_and_data_provenance.md`](./docs/manuscript_preparation/01_dataset_and_data_provenance.md) —
   dataset source evidence, split, label semantics, IDs, manifests, and
   patient-identity limitations.
3. [`02_methodology_and_implementation.md`](./docs/manuscript_preparation/02_methodology_and_implementation.md) —
   source-traced data/model/training/evaluation workflow and exact code
   locations.
4. [`03_model_training_and_experiments.md`](./docs/manuscript_preparation/03_model_training_and_experiments.md) —
   six experimental conditions, observed run metadata and checkpoint hashes.
5. [`04_validation_results_and_analysis.md`](./docs/manuscript_preparation/04_validation_results_and_analysis.md) —
   validation metrics, calibration, error analysis, statistical protocol and
   results.
6. [`05_independent_test_evaluation.md`](./docs/manuscript_preparation/05_independent_test_evaluation.md) —
   selection/authorization, failed attempt, offline correction, final
   prediction-only analysis, outputs and hashes.
7. [`06_scientific_findings_and_limitations.md`](./docs/manuscript_preparation/06_scientific_findings_and_limitations.md) —
   supported interpretations, prohibited claims, bias risks, and publication
   questions.
8. [`07_claim_to_evidence_matrix.md`](./docs/manuscript_preparation/07_claim_to_evidence_matrix.md) —
   claim-level evidence and status.
9. [`08_reproducibility_and_artifact_inventory.md`](./docs/manuscript_preparation/08_reproducibility_and_artifact_inventory.md) —
   hashes, environments, archives, artifacts and reproduction boundaries.
10. [`09_dataset_identity_label_provenance_and_licensing.md`](./docs/manuscript_preparation/09_dataset_identity_label_provenance_and_licensing.md) —
    Zenodo/NIH source identity, derivative labels, patient/split provenance,
    license boundaries and attribution.
11. [`10_publication_readiness_assessment.md`](./docs/manuscript_preparation/10_publication_readiness_assessment.md) —
    publication blockers, disclosure requirements and readiness decision.
12. [`11_research_question_contribution_and_outline.md`](./docs/manuscript_preparation/11_research_question_contribution_and_outline.md) —
    proposed research question, objectives, paper outline and figure/table
    plan; not a manuscript.
13. [`12_related_literature_review.md`](./docs/manuscript_preparation/12_related_literature_review.md) —
    verified related literature, cross-study comparison, reference roles,
    differentiation assessment, and remaining literature gaps; not an
    Introduction or novelty claim.

## Manuscript section consultation map

| Manuscript section | Consult first | Primary evidence to check |
|---|---|---|
| Abstract | 06, 07 | Stage 13 report and explicitly limited claims; avoid broad generalization. |
| Introduction/background and Related Work | 12, `docs/references.md`, `docs/data_card.md` | Use verified references and respect the distinction between NIH datasets and the unverified local derivative; verify metadata again before submission. |
| Dataset and cohort | Dataset and identity/licensing references | Split manifest, audit report, data card; no patient-level independence claim. |
| Preprocessing | Methodology reference | `configs/experiment.toml`; `src/cardiomegaly/data/preprocessing.py`. |
| Model architecture | Methodology and training references | Model builders, Torchvision version and approved classifier-head descriptions. |
| Training | Training reference | Six experiment archives, `training_history.csv`, effective configs, environment metadata, `artifact_provenance.json`. |
| Validation | Validation reference | Five verified validation backup ZIPs and embedded reports/manifests. |
| Test protocol | Test reference | `MODEL_SELECTION_DECISION.md`, experiment lock, authorization, test manifests. |
| Test results | Test and limitations references | Final Stage 13 report, analysis metadata/inventory and per-model/statistical CSVs. |
| Calibration | Validation and test references | Validation calibration report/archive and Stage 13 reliability-bin metrics. |
| Statistical analysis | Validation and test references | Frozen validation plan; test report, DeLong/McNemar/bootstrap CSVs. |
| Explainability/ROI | 06 and `docs/roi_human_review.md` | ROI is provisional; CAR not part of Stage 13. Do not report CAR as a validated result. |
| Reproducibility | 08 | Source package manifest, run provenance, hashes, local/second-laptop backup confirmation. |
| Limitations | 01, 06 | Patient overlap UNKNOWN, dataset provenance/licensing, image-level sampling and selection. |
| Research question and outline | 11 | Six completed conditions, frozen selection decision, all stated claim boundaries. |

## Evidence hierarchy

1. Raw machine-readable artifact plus its verified hash/manifest.
2. Generated report with matching input/output inventory.
3. Frozen protocol/configuration and source implementation.
4. User-approved research log for stage completion and user-provided
   confirmations (for example, second-laptop copy).
5. Historical milestone notes and validation-phase summaries, which describe
   their recorded point in time and must not override later evidence.

Keep three Stage 13 artifact classes distinct:

- **Attempt 01:** actual first-authorized inference CSVs/sidecars and completion
  markers; IDs used filename stems and validation failed.
- **Attempt 02:** offline ID-corrected copies and correction provenance; no
  new inference and no computed metrics.
- **Analysis output:** metrics/statistics/plots/report computed only after
  accepted corrected exports.

The validated backup ZIP contains all three classes in separate prefixes.
It contains no image or checkpoint payloads.

## Key cross-cutting caveats

- Test findings are at image level. Patient-level independence remains
  **UNKNOWN**.
- The six experiments use one seed. Results do not establish between-seed
  robustness.
- The local archive's source identity, label semantics, license, and
  redistribution rights are not independently established by the available
  records.
- The Stage 13 authorization wording in `MODEL_SELECTION_DECISION.md` is a
  historical protocol snapshot. Stage 13 is complete; use the execution
  report linked in `RESEARCH_LOG.md` for its outcome and results.
- No document in this directory is publication-ready scientific prose. Check
  every numerical value against the linked machine-readable artifact before
  submission.
