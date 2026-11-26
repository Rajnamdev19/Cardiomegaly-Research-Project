# Comprehensive report LaTeX project

This self-contained project converts the audited Markdown report while preserving the original Markdown under `source/markdown/`. The 22 aggregate CSVs remain in `tables/`; each is also included as a full-row LaTeX longtable in the report appendices. All 90 training-history records are included.

## Compile on Overleaf

Upload `overleaf_submission.zip` and choose **pdfLaTeX**. All 15 SVGs use their pre-rendered PNGs under `figures/raster/`; SVG sources are retained, including the nine previously corrected report-local Stage 13 variants. The LaTeX document has no manuscript PDF figure dependency and needs no shell escape or external SVG conversion. The report also includes its PNG figures.

In Overleaf, set the compiler to **pdfLaTeX** and the bibliography processor to **BibTeX** (not Biber). The required sequence is pdfLaTeX, BibTeX, pdfLaTeX, pdfLaTeX; Overleaf may perform these passes automatically. The master uses `\bibliographystyle{plainnat}` and `\bibliography{references}` with `natbib`; the bundled `references.bib` file contains the report citations. Local MiKTeX compilation succeeded using the required sequence and produced a 290-page PDF; visual inspection was performed on the locally compiled PDF. The Overleaf ZIP passed archive integrity and inventory checks, but a hosted Overleaf PDF was not verified.

## Project map

- `main.tex`: master document.
- `frontmatter/`: title page, abstract, author/governance placeholders, report overview, README, and registers.
- `chapters/chapter_01.tex`–`chapter_16.tex`: 16 report chapters.
- `appendices/appendix_A.tex`–`appendix_I.tex`: nine appendices.
- `tables/*.csv` and `tables/*.tex`: exact aggregate sources and complete TeX tables.
- `figures/`: all 44 report figures, including the four CAR plots, SVG/PNG sources, the nine preserved Stage 13 SVG corrections, and the 15 pre-rendered SVG PNGs.
- `evidence/`: selected validation-only Grad-CAM prediction records and generation provenance cited by the report.
- `source/markdown/`: byte-identical source Markdown files.
- `content_preservation_checklist.md`: per-file and per-heading mapping.
- `generate_project.py`: standard-library conversion/build script.

All source paths in the report are repository-root-relative unless identified as archive members. Selected training-partition ROI review images and validation-only Grad-CAM examples are included; no held-out test images, credentials, or full per-image prediction exports are included.
