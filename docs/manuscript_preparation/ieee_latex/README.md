# IEEE conference manuscript

## Files

- `main.tex` is the rewritten IEEEtran conference manuscript and the authoritative paper source for Stage 14.
- `supplementary.tex` is the standalone supplementary-material source. It contains detailed interval tables, paired statistical results, Stage 10 error-analysis definitions and counts, confusion counts, and checkpoint/run provenance.
- `references.bib` preserves the existing 19 bibliography records.
- `figures/latex/` contains the existing vector PDF result plots used by the paper. `main.tex` uses the workflow, ROC, and calibration figures; detailed plots, confusion matrices, and precision-recall curves are used in the supplement.
- `generate_study_workflow.py` is the source for the publication-quality workflow PDF and SVG.
- `../manuscript_draft.md` is the historical Markdown draft; manuscript revisions are tracked in it separately from the authoritative TeX sources.

The study-workflow vector figure is generated from the local manuscript source and is not fabricated from held-out images or analysis outputs. Author identities and institutional, ethics, privacy, funding, conflict, availability, contribution, and acknowledgment statements remain explicit inputs for the authors.

## Compile

From this directory, compile the paper and supplement independently with an IEEEtran-capable LaTeX distribution:

```text
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex

pdflatex supplementary.tex
pdflatex supplementary.tex
```

Required components include IEEEtran, BibTeX, and the LaTeX packages loaded in each source. Figures are existing PDF assets; SVG conversion, shell escape, training, inference, and evaluation are not required. To regenerate only the workflow vector figure, run:

```text
python generate_study_workflow.py
```

## Overleaf settings

- Upload `overleaf_submission.zip` as a new Overleaf project, or upload its contents while preserving the directory structure.
- Set `main.tex` as the main document and select pdfLaTeX as the compiler.
- The main paper uses BibTeX with `IEEEtran` bibliography style and `references.bib`. Overleaf's automatic bibliography processing may be used; if configuring it explicitly, select BibTeX for `main`.
- To build the supplementary material separately, select `supplementary.tex` as the main document. It has no bibliography and does not require a BibTeX run.
- Keep the `figures/latex/` directory intact; `main.tex` references the workflow, ROC, and calibration PDFs by relative path.

## Status

Both manuscript PDFs compiled successfully and were visually inspected. Structural, citation-key, and referenced-asset checks are recorded in `ieee_compile_check.md`; author review remains required for final camera-ready float placement and scientific claims.
