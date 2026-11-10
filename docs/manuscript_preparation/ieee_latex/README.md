# IEEE conference LaTeX project

## Project structure

- `main.tex` - IEEEtran conference paper converted from the complete manuscript draft.
- `references.bib` - BibTeX records for all 19 cited sources.
- `figures/` - copies of 14 available approved project plots; the original SVG and PNG files are unchanged.
- `figures/latex/` - vector-preserving PDF conversions of all nine SVG plots, used by `main.tex`.
- `ieee_compile_check.md` - current validation and compilation status.

The workflow figure is unavailable in the project artifacts and is represented by a clearly labelled placeholder in the paper. No figure was fabricated.

The SVG-to-PDF figures were converted with `svglib` and ReportLab using vector drawing operations and the installed Arial font. The PDF files are separate from the original SVGs; no plot labels, data, or captions were edited.

## Compile with pdfLaTeX and BibTeX

The source uses the official `IEEEtran` class with `\documentclass[conference]{IEEEtran}`. Install a LaTeX distribution that includes IEEEtran and BibTeX. The figures are included as PDF/PNG files using `graphicx`; no SVG package, Inkscape, or shell escape is required. From this directory run:

```text
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Required packages/tools

- IEEEtran class (included in TeX Live/MiKTeX distributions)
- `cite`, `graphicx`, `subfig`, `url`, `microtype`, `array`, `amsmath`
- BibTeX

SVG conversion was performed during project preparation and is not required to compile the LaTeX project.

## Unresolved author inputs

Author names and affiliations, corresponding-author identity/contact, funding, conflicts of interest, ethics/data-use and privacy determinations, data access/availability, code/artifact release scope, author contributions, and acknowledgments remain placeholders where applicable. These are not assertions of approval, authorization, funding status, or public availability.

The manuscript remains a draft and is not represented as accepted or ready for submission. The workflow figure placeholder requires an approved source workflow figure if one is to be included.
