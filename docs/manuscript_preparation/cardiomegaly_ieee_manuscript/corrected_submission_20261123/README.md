# IEEE Journal-Style Manuscript Draft

This directory contains a new, independent Stage 14 journal-style draft. It does not replace or edit the existing manuscript in `../ieee_latex/` or the internal research report.

## Files

- `main.tex`, `references.bib`: main manuscript source and bibliography.
- `supplementary.tex`: standalone supporting document.
- `figures/`: aggregate figures and the two selected development-validation examples with archived Grad-CAM overlays. No held-out test images or ROI review images are included.
- `figures/confusion_efficientnet_b0_horizontal_flip_rendered.png`: 900-dpi manuscript-only raster copy of the archived vector confusion matrix. Both TeX sources use this copy because the original PDF triggers Poppler font/glyph diagnostics; the original PDF remains in the package, and the plotted counts and labels are unchanged.
- `tables/`: machine-readable aggregate source tables and the six-run training history; no per-image predictions are included.
- `CLAIM_EVIDENCE_MAP.md`: traceability from manuscript claims to existing evidence.
- `AUTHOR_INPUT_CHECKLIST.md`: unresolved author, governance, and permission items.
- `FIGURE_TABLE_INVENTORY.md`: inventory and publication status of figures and tables.
- `scripts/build_gradcam_composite.py`: builds the two-row, six-condition overlay composite by cropping the six archived figure copies; it does not run Grad-CAM.
- `scripts/prepare_manuscript_vector_figures.py`: repositions only the ROC and calibration legend elements in copied archived SVGs and exports clean vector PDFs.
- `scripts/prepare_car_display_figures.py`: creates display-only CAR figure copies by trimming white margins; source plot pixels within the retained content are not changed.

`main.pdf`, `supplementary.pdf`, and `overleaf_submission.zip` are generated deliverables. The source remains a review draft because author and governance inputs remain unresolved.

## Compile

Use pdfLaTeX and BibTeX from this directory:

```text
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex

pdflatex supplementary.tex
pdflatex supplementary.tex
```

The local `IEEEtran.cls`, `IEEEtran.bst`, and `cite.sty` are copied from the existing manuscript-preparation workspace. No malformed `grfext.sty` file is used. LaTeX figure paths are relative to this directory.

The manuscript-only precision--recall figure is a presentation correction derived from the archived test SVG: the existing initial point `(recall=0, precision=1)` was moved to the start of each curve polyline to avoid a spurious closing segment, and the legend was repositioned to avoid overlapping the recall-axis label. The six curve point sequences, AP values, predictions, and archived source figure were not otherwise changed or recalculated. The ROC and calibration PDFs are regenerated from copied archived SVG sources with their legends moved into unused right margins; the plotted curves, AUCs, bins, and calibration values are unchanged, and the resulting PDFs contain no masked legacy text.

The six Grad-CAM source figure PNGs in `figures/gradcam/source/` are byte-identical copies of the report assets. They already contain the original radiograph, predicted-class heatmap, and overlay panels for both flip conditions and both selected validation examples. The main composite crops only the existing overlay panels. No Grad-CAM map or underlying result was regenerated or altered.

Figures 9 and 10 use cropped display copies of the existing aggregate CAR plots so their labels and intervals occupy more of the page. Only whitespace margins are trimmed; original plot files, plotted values, and interpretations remain unchanged.

The user confirmed that permission was obtained to include these selected examples in the manuscript and supplement. No separate permission record or correspondence documenting the grantor, original permission date, exact scope, attribution requirements, or restrictions was found in the workspace. See `AUTHOR_INPUT_CHECKLIST.md`; no broader dataset redistribution right is inferred.

## Research-integrity boundaries

This manuscript was assembled from existing aggregate evidence. No model was retrained; no classification inference or evaluation was rerun; no held-out test image contents were accessed; and no CAR or Grad-CAM computation was rerun. No historical result, frozen ROI, approval record, or internal report was edited. No commit or push was made.

The ZIP is a review package, not authorization to submit or redistribute the dataset. The user-confirmed Grad-CAM permission is limited to the selected examples; the authors must verify the underlying permission terms and any required attribution before submission. Broader dataset provenance, rights, privacy/ethics, and other governance decisions remain unresolved. Consult `AUTHOR_INPUT_CHECKLIST.md`.
