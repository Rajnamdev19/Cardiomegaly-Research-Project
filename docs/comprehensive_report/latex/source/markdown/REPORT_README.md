# Comprehensive report: organization and use

The report covers 16 chapters and appendices A–I, plus the evidence and visual registers. Its compiled master document is `latex/main.tex`; the Markdown files remain readable reference sources and are preserved in the generated LaTeX project under `latex/source/markdown/`. Relative links assume the directory structure is preserved.

## Evidence hierarchy

1. Original configuration, manifest, archive member, checkpoint metadata, prediction export, machine-readable evaluation output, authorization/lock, or test record.
2. Derived analysis generated from those original records, including reports, consolidated tables, and plots.
3. Current methodology, decision, and research-log documents.
4. Historical milestone notes and manuscript-preparation syntheses.

The hierarchy is claim-specific: the Stage 12 decision is authoritative for the approved model roles, while Stage 13 execution metadata and outputs are authoritative for the independent test analysis. Stage 14 CAR execution and its versioned approval/configuration records are authoritative for the auxiliary validation-only CAR analysis. Historical documents are retained as point-in-time records and are not rewritten as current evidence.

## Supplied report tables and figures

The `tables/` CSVs are report-specific copies of aggregate source data. They exclude per-image prediction rows and held-out images. Each copied table is linked to its origin in the relevant chapter or appendix. The `figures/` directory contains 44 report figures, including four CAR visualizations derived from actual validation-only results, three explanatory diagrams, two Stage 13 statistical charts, five ROI-review visuals, and six validation-only Grad-CAM figures. Two selected validation examples are represented across six frozen model conditions; their provenance is bundled under `latex/evidence/`. CAR output summaries are copied in `tables/`; the per-image CAR results and execution integrity manifest remain in the source run directory. Stage 13 metrics and statistical results were not recalculated; Stage 14 CAR summaries and protocol-specified validation comparisons were computed as documented. No held-out test image or full classification prediction export is included.

## Reproducibility and compilation

The Markdown sources can be read directly in a Markdown viewer, but the compiled deliverable is built from `latex/main.tex`. Compile with pdfLaTeX, BibTeX, pdfLaTeX, and pdfLaTeX. This report revision compiled locally with MiKTeX and produced a 290-page PDF; the Overleaf ZIP passed integrity and inventory checks, but a hosted Overleaf PDF was not verified. The CAR figures are embedded in Chapter 14. The separate IEEE sources under `docs/manuscript_preparation/ieee_latex/` are not a build dependency and were not modified as part of this report update.

## Exclusions

The report bundle excludes held-out test images, full per-image prediction exports, credentials, private upload bundles, and model checkpoint payloads. The selected ROI figures show training-partition samples only; the Grad-CAM figures show two validation-partition examples across six conditions. They are illustrative visual evidence, not clinical validation. The complete set of 166 ROI-review PNG derivatives remains in the source review package; these are not 166 unique cases. The report does not repair the Kaggle source-package revision or its unmanifested bytecode files.

## Status and open work

The report includes the preserved machine-readable summary tables and figures and an auxiliary activity ledger in Appendix I. It does not resolve source-data provenance, label semantics, patient linkage, rights, or author declarations. See Appendix H.
