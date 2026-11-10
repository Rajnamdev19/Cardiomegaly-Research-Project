# IEEE LaTeX compile check

## Conversion report

- **Method:** Converted each SVG with `svglib` 2.4.0 and ReportLab 5.1.0, registering the installed Arial TrueType font. Converted content uses PDF vector paths and text; PDF files contain no raster image XObjects.
- **Output:** Nine PDFs are stored in `figures/latex/`. All nine SVG inputs remain in `figures/` unchanged. The three existing PNG figures also remain unchanged.
- **Converted files:** `calibration_reliability.pdf`, `confusion_efficientnet_b0_horizontal_flip.pdf`, `confusion_efficientnet_b0_no_flip.pdf`, `confusion_mobilenet_v2_horizontal_flip.pdf`, `confusion_mobilenet_v2_no_flip.pdf`, `confusion_resnet18_horizontal_flip.pdf`, `confusion_resnet18_no_flip.pdf`, `precision_recall_curves.pdf`, and `roc_curves.pdf`.
- **Verification:** Each converted file has a PDF header and EOF marker, vector drawing/text operators, and no image XObjects. Original SVG SHA-256 hashes were checked before and after conversion and are unchanged. No converter warnings were emitted.
- **LaTeX references:** `main.tex` references the nine PDFs in `figures/latex/`; all referenced PDF and PNG assets exist. All seven numbered figure environments are preserved. The workflow figure remains a labeled placeholder because no approved source figure exists.

## Compilation status

- **Compilation status:** Not compiled. `pdflatex`, `bibtex`, and `latexmk` are not available in the current environment.
- **PDF/page count:** Not available because no full paper PDF was produced.
- **LaTeX structural checks:** `IEEEtran` conference class; nine table environments; seven figure environments; all LaTeX environments and braces balance.
- **Referenced assets:** All 14 `\includegraphics` paths (nine converted PDFs and five PNGs) resolve. The five PNGs and nine SVG inputs remain unchanged copies of the approved source artifacts.
- **References:** 19 BibTeX entries and 19 distinct cited keys; no unresolved citations or uncited entries.
- **Dependencies:** The document no longer loads the `svg` package and does not require Inkscape or shell escape. LaTeX compilation still requires an IEEEtran-capable TeX distribution, BibTeX, and the packages listed in `README.md`.
- **Remaining blockers:** The TeX compiler and BibTeX are unavailable here, so bibliography execution, final PDF generation, and float placement/page count remain unverified. A TeX distribution with IEEEtran and the listed LaTeX packages plus BibTeX is required to compile. Author-input placeholders remain in the paper. The workflow figure is unavailable and remains a placeholder.
- **Errors and warnings:** No compiler diagnostics are available; compilation-dependent errors and warnings remain unverified.
- **Source preservation:** `manuscript_draft.md` was not edited. Its SHA-256 remains `c739ed8d0242b7367e22018a907692b269cf2bf6a21d8152e1eeab13521dc810`.
- **Experimental-artifact preservation:** Only PDF derivatives were added. Original SVG/PNG files, experimental data, results, checkpoints, and predictions were not modified.
