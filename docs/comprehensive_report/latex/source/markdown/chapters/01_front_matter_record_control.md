# 1. Front Matter and Record Control

## 1.1 Report purpose

This report is the comprehensive research and technical record for the Cardiomegaly Classification Research Project. It documents the project from dataset preparation through the completed independent image-level evaluation and current Stage 14 work. It is intentionally broader than the publication manuscript: it includes implementation, engineering controls, six experiment records, exploratory validation analyses, model selection, test provenance, and limitations.

The report is not a clinical performance assessment and does not establish that the local archive is a specific public dataset. It preserves uncertainty where original identity, label, patient, rights, or author evidence is unavailable.

## 1.2 Record scope and control

- Fixed roadmap: **14 research stages exactly**.
- Status at this edition: **Stages 1–13 complete; Stage 14 in progress**.
- Approved Stage 12 roles: **ResNet18 without horizontal flip, primary**; **EfficientNet-B0 without horizontal flip, secondary**.
- Stage 13: completed once on six existing checkpoints; accepted metrics derive from corrected exports, not a second inference.
- Reviewed repository revision: `af36c26` on `master`. The working tree already contained unrelated-to-this-report manuscript changes.
- Report scope: source and documentation inspection; copy of existing aggregate CSVs/figures; generation of three report-specific diagrams and two Stage 13 statistical charts from preserved counts, outputs, and architecture. The charts only visualize existing aggregate values; no experiment, metric, or statistical analysis was rerun.

The repository root research ledger, `RESEARCH_LOG.md`, is the status authority. Archived run records and machine-readable outputs are the strongest sources for experiment values. Decision and manuscript-preparation documents are useful for interpretation and cross-checking but are not substitutes for source outputs.

## 1.3 Evidence classes

The report labels evidence as:

1. **Verified from original evidence:** a claim directly supported by a source configuration, manifest, archive member, run record, prediction export, lock/authorization, or machine-readable analysis output.
2. **Supported by derived analysis:** a metric, table, report, or figure computed from original evidence and preserved with its source.
3. **Supported only by documentation:** a documented event or interpretation for which the corresponding raw artifact is not present in the inspected repository.
4. **Unverified or unresolved:** evidence is absent, incomplete, conflicting, or unable to establish the claim.

Evidence class does not imply scientific validity. For example, an image-level metric can be verified as an output while patient-level independence remains unverified.

## 1.4 Record-preservation rules

Historical records, including failed exports and earlier project statuses, remain point-in-time evidence. A failed or corrected artifact must not be silently replaced by its successor. Report copies of tables and figures are derivatives; source files remain in their original locations. Raw images, held-out images, credentials, per-image identifiers, and checkpoint payloads are not included here.

## 1.5 Scope exclusions

This report does not modify or reproduce the separate IEEE manuscript, research methodology, configurations, results, checkpoints, data, manifests, or historical logs. It does not claim that TeX compilation succeeded, that author declarations are resolved, or that exploratory explanation/ROI work is scientifically validated.
