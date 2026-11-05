# IEEE conference LaTeX project

## Project structure

- `main.tex` - IEEEtran conference paper converted from the complete manuscript draft.
- `references.bib` - BibTeX records for all 19 cited sources.
- `figures/` - copies of 14 available approved project plots; the originals remain in their source locations.
- `ieee_compile_check.md` - current validation and compilation status.

The workflow figure is unavailable in the project artifacts and is represented by a clearly labelled placeholder in the paper. No figure was fabricated.

## Compile with pdfLaTeX and BibTeX

The source uses the official `IEEEtran` class with `\documentclass[conference]{IEEEtran}`. Install a LaTeX distribution that includes IEEEtran, BibTeX, and the packages listed below. SVG inclusion uses the `svg` package and Inkscape conversion; Inkscape must be installed and shell escape enabled. From this directory run:

```text
pdflatex -shell-escape main.tex
bibtex main
pdflatex -shell-escape main.tex
pdflatex -shell-escape main.tex
```

## Required packages/tools

- IEEEtran class (included in TeX Live/MiKTeX distributions)
- `cite`, `graphicx`, `svg`, `subfig`, `url`, `microtype`, `array`, `amsmath`
- BibTeX and Inkscape (for the copied SVG figures)

## Unresolved author inputs

Author names and affiliations, corresponding-author identity/contact, funding, conflicts of interest, ethics/data-use and privacy determinations, data access/availability, code/artifact release scope, author contributions, and acknowledgments remain placeholders where applicable. These are not assertions of approval, authorization, funding status, or public availability.

The manuscript remains a draft and is not represented as accepted or ready for submission. The workflow figure placeholder requires an approved source workflow figure if one is to be included.
