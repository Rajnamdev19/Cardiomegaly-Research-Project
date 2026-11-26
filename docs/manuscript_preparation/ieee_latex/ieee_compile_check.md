# IEEE manuscript validation status

## Current source set

- `main.tex`: rewritten IEEEtran conference paper.
- `supplementary.tex`: standalone supporting-material source.
- `references.bib`: existing bibliography, unchanged.
- `figures/latex/roc_curves.pdf` and `figures/latex/calibration_reliability.pdf`: existing result figures referenced by the main paper.
- `../manuscript_draft.md`: historical Markdown draft, with Stage 14 scope revisions documented separately.
- `generate_study_workflow.py`: publication workflow-vector source.
- `figures/latex/study_workflow.pdf` and `.svg`: study workflow assets.

## Static checks performed

- Main manuscript and supplement have balanced braces and matched LaTeX environments.
- All 19 distinct citation keys used by `main.tex` are present in `references.bib`.
- All included figure paths resolve to existing files.
- The main paper discusses all six trained conditions and includes validation results, calibration, Stage 10 comparative error findings, Stage 13 point estimates and paired tests, the model-selection rationale, the frozen evaluation chronology, and the known limitations.
- Supplement tables contain detailed per-model errors, confusion counts, validation and test confidence intervals, paired statistical outputs, and archived checkpoint identities.
- The EfficientNet-B0/no-flip AP bootstrap upper endpoint is written as `0.803427` to six decimal places, matching the archived source value `0.8034274028540531`.
- The Markdown draft, bibliography, experimental results, methodology/configuration files, checkpoints, and historical records were not modified.
- The workflow, manuscript figures, and source have been checked for the required partition, six-condition, two-phase, frozen-evaluation, and Attempt 01/02 lineage details.

## Compilation status and remaining review

Both `main.tex` and `supplementary.tex` compiled successfully with MiKTeX, and first-page and figure-page PDFs were visually inspected. Clean verification was performed from a temporary copy without using the pre-existing protected 404-response `grfext.sty`; the official `grfext` MiKTeX package was installed for verification. Static file and citation checks supplement, but do not replace final camera-ready float-placement review.

Author input remains required for names, affiliations and correspondence; funding; conflicts; ethics/data-use and privacy determinations; data and code availability; author contributions; and acknowledgments. No declarations were invented. Bibliography accuracy and manuscript scientific claims still require author review.
