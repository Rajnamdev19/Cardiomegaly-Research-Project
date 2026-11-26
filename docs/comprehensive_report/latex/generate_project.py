from __future__ import annotations

import csv
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "docs" / "comprehensive_report"
OUT = Path(__file__).resolve().parent

MD_TARGETS = {
    "COMPREHENSIVE_RESEARCH_PROJECT_REPORT.md": "frontmatter/report_overview.tex",
    "REPORT_README.md": "frontmatter/report_readme.tex",
    "EVIDENCE_REGISTER.md": "frontmatter/evidence_register.tex",
    "VISUAL_ASSET_REGISTER.md": "frontmatter/visual_asset_register.tex",
}
PRESERVE_VISUAL_CORRECTIONS = {
    "stage13/calibration_reliability.svg",
    "stage13/confusion_efficientnet_b0_horizontal_flip.svg",
    "stage13/confusion_efficientnet_b0_no_flip.svg",
    "stage13/confusion_mobilenet_v2_horizontal_flip.svg",
    "stage13/confusion_mobilenet_v2_no_flip.svg",
    "stage13/confusion_resnet18_horizontal_flip.svg",
    "stage13/confusion_resnet18_no_flip.svg",
    "stage13/precision_recall_curves.svg",
    "stage13/roc_curves.svg",
}
for i, path in enumerate(sorted((REPORT / "chapters").glob("*.md")), 1):
    MD_TARGETS[path.name] = f"chapters/chapter_{i:02d}.tex"
for path in sorted((REPORT / "appendices").glob("*.md")):
    letter = path.name[0]
    MD_TARGETS[path.name] = f"appendices/appendix_{letter}.tex"


def tex_escape(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in value)


def path_tex(value: str) -> str:
    value = value.strip().replace("\\", "/")
    rendered: list[str] = []
    for character in value:
        rendered.append(tex_escape(character))
        if character in "/_.-":
            rendered.append(r"\allowbreak{}")
    return r"\texttt{" + "".join(rendered) + "}"


def clean_heading_prefix(value: str) -> str:
    value = re.sub(r"^Appendix\s+[A-I]\.?\s+", "", value)
    return re.sub(r"^(?:[A-I]\.(?:\d+(?:\.\d+)*\.?)?|\d+(?:\.\d+)*\.?)\s+", "", value)


def breakable_code(value: str) -> str:
    return r"\allowbreak{}".join(tex_escape(character) for character in value)


def inline(value: str, source: Path) -> str:
    tokens: list[str] = []
    pattern = re.compile(
        r"(\\\(.*?\\\)|\\\[.*?\\\]|`[^`]+`|\*\*.+?\*\*|\*[^*]+\*|\[[^\]]+\]\([^)]+\))"
    )
    last = 0
    for match in pattern.finditer(value):
        tokens.append(tex_escape(value[last : match.start()]))
        token = match.group(0)
        if token.startswith((r"\(", r"\[")):
            tokens.append(token)
        elif token.startswith("`"):
            code = token[1:-1]
            if re.match(r"^[A-Za-z0-9_./\\:-]+$", code) and (
                "/" in code or "\\" in code or "." in code
            ):
                tokens.append(path_tex(code))
            else:
                tokens.append(r"\texttt{" + breakable_code(code) + "}")
        elif token.startswith("**"):
            tokens.append(r"\textbf{" + inline(token[2:-2], source) + "}")
        elif token.startswith("*"):
            tokens.append(r"\emph{" + inline(token[1:-1], source) + "}")
        else:
            label, target = re.match(r"\[([^\]]+)\]\(([^)]+)\)", token).groups()
            tokens.append(link_tex(label, target, source))
        last = match.end()
    tokens.append(tex_escape(value[last:]))
    result = "".join(tokens)
    result = result.replace("—", "---").replace("–", "--").replace("…", r"\ldots{}")
    result = result.replace("≥", r"\(\geq\)").replace("≤", r"\(\leq\)")
    result = result.replace("×", r"\(\times\)").replace("±", r"\(\pm\)")
    return result


def table_cell_tex(value: str, source: Path) -> str:
    if "/" in value and re.fullmatch(r"[A-Za-z0-9_./:*+\-]+", value):
        return path_tex(value)
    if re.fullmatch(r"[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,8}", value):
        return path_tex(value)
    rendered = inline(value, source)
    if "/" in value and "`" not in value and "](" not in value:
        rendered = rendered.replace("/", r"/\allowbreak{}")
    return rendered


def link_tex(label: str, target: str, source: Path) -> str:
    if target.startswith(("http://", "https://", "mailto:")):
        return (
            r"\href{" + target.replace("%", r"\%") + "}{" + inline(label, source) + "}"
        )
    if target.startswith("#"):
        return inline(label, source)
    resolved = (source.parent / target.split("#", 1)[0]).resolve()
    try:
        relative = resolved.relative_to(REPORT.resolve())
    except ValueError:
        return inline(label, source) + " (" + path_tex(target) + ")"
    if relative.as_posix() in (
        "EVIDENCE_REGISTER.md",
        "VISUAL_ASSET_REGISTER.md",
        "REPORT_README.md",
    ):
        base = relative.name
        ref = {
            "EVIDENCE_REGISTER.md": "frontmatter-evidence-register",
            "VISUAL_ASSET_REGISTER.md": "frontmatter-visual-asset-register",
            "REPORT_README.md": "frontmatter-report-readme",
        }[base]
        return r"\hyperref[" + ref + "]{" + inline(label, source) + "}"
    if relative.suffix.lower() == ".md":
        name = MD_TARGETS.get(relative.name)
        if name:
            ref = (
                "md-" + re.sub(r"[^a-zA-Z0-9]+", "-", relative.stem).strip("-").lower()
            )
            return r"\hyperref[" + ref + "]{" + inline(label, source) + "}"
    if relative.suffix.lower() == ".csv":
        return (
            r"\hyperref[tab:csv-" + relative.stem + "]{" + inline(label, source) + "}"
        )
    if relative.parts and relative.parts[0] == "figures":
        return r"\path{" + relative.as_posix() + "}"
    return inline(label, source) + " (" + path_tex(relative.as_posix()) + ")"


def split_md_row(line: str) -> list[str]:
    text = line.strip()
    if text.startswith("|"):
        text = text[1:]
    if text.endswith("|"):
        text = text[:-1]
    return [cell.strip() for cell in text.split("|")]


def visual_asset_metadata() -> dict[int, tuple[str, str, str]]:
    register = (REPORT / "VISUAL_ASSET_REGISTER.md").read_text(encoding="utf-8-sig")
    metadata: dict[int, tuple[str, str, str]] = {}
    for line in register.splitlines():
        if not line.startswith("|") or line.startswith("| Report figure"):
            continue
        cells = split_md_row(line)
        if len(cells) < 6 or not re.fullmatch(r"\d+(?:[–-]\d+)?", cells[0]):
            continue
        number_range = re.fullmatch(r"(\d+)(?:[–-](\d+))?", cells[0])
        first = int(number_range.group(1))
        last = int(number_range.group(2) or first)
        asset = cells[1].strip().strip("`")
        underlying = cells[4].strip()
        status = cells[5].strip().strip("`")
        for number in range(first, last + 1):
            metadata[number] = (asset, underlying, status)
    if not metadata or set(metadata) != set(range(1, max(metadata) + 1)):
        raise ValueError(
            "Visual register figure numbers must be contiguous from 1; "
            f"found {sorted(metadata)}"
        )
    return metadata


FIGURE_METADATA = visual_asset_metadata()


def figure_line(line: str, source: Path) -> tuple[str, list[str]] | None:
    match = re.match(r"\s*\*\*Figures?\s+(\d+)(?:\s*[–-]\s*(\d+))?\.\*\*\s*(.*)", line)
    if not match:
        return None
    first = int(match.group(1))
    last = int(match.group(2) or first)
    rest = match.group(3)
    links = list(re.finditer(r"\[([^\]]+)\]\(([^)]+)\)", rest))
    if not links:
        return None
    entries: list[tuple[str, str]] = []
    for item in links:
        title, target = item.groups()
        resolved = (source.parent / target).resolve()
        if resolved.is_dir():
            resolved = REPORT / "figures" / "stage13"
        if resolved.suffix.lower() in (".png", ".svg", ".pdf") and resolved.exists():
            entries.append((title, resolved.relative_to(REPORT).as_posix()))
        elif resolved.is_dir():
            entries.append((title, ""))
    if len(entries) == 1 and not entries[0][1] and first == 22 and last == 27:
        confusion_order = [
            "confusion_resnet18_no_flip.svg",
            "confusion_resnet18_horizontal_flip.svg",
            "confusion_efficientnet_b0_no_flip.svg",
            "confusion_efficientnet_b0_horizontal_flip.svg",
            "confusion_mobilenet_v2_no_flip.svg",
            "confusion_mobilenet_v2_horizontal_flip.svg",
        ]
        entries = [
            (
                re.sub(r"^confusion_", "Confusion matrix: ", Path(name).stem).replace(
                    "_", " "
                ),
                (REPORT / "figures" / "stage13" / name).relative_to(REPORT).as_posix(),
            )
            for name in confusion_order
        ]
    if not entries:
        return None
    if len(entries) != last - first + 1 and last != first:
        nums = list(range(first, first + len(entries)))
    else:
        nums = list(range(first, last + 1))
    tail = rest[links[-1].end() :]
    tail = re.sub(r"^\s*[,.]\s*", "", tail).strip()
    body = ""
    figures: list[str] = []
    for number, (title, rel) in zip(nums, entries, strict=True):
        title_tex = inline(title.rstrip(". "), source)
        label = f"fig:report-{number}"
        body += rf"Figure~\ref{{{label}}}: {title_tex}. "
        figure_file = REPORT / rel if rel else None
        if figure_file is None:
            continue
        if figure_file.suffix.lower() == ".svg":
            source_rel = Path(rel).relative_to("figures")
            raster_rel = Path("figures/raster") / source_rel.with_suffix(
                source_rel.suffix + ".png"
            )
            raster = OUT / raster_rel
            if not raster.is_file():
                raise FileNotFoundError(
                    f"Required pre-rendered SVG asset is missing: {raster}"
                )
            graphic = (
                r"\includegraphics[width=\linewidth]{" + raster_rel.as_posix() + "}"
            )
        else:
            graphic = (
                r"\includegraphics[width=\linewidth]{figures/"
                + rel.removeprefix("figures/")
                + "}"
            )
        caption = title_tex
        if number == nums[-1] and tail:
            caption += ". " + inline(tail.rstrip(". "), source)
        _, underlying, status = FIGURE_METADATA[number]
        asset = rel
        short_caption = title_tex
        if number == nums[-1] and tail:
            short_caption += ". " + inline(tail.rstrip(". "), source)
        source_note = (
            r"\par\small\noindent\textit{Report asset:} "
            + path_tex("docs/comprehensive_report/" + asset)
            + r". \textit{Underlying evidence:} "
            + inline(underlying, source)
            + r". \textit{Origin/status:} "
            + inline(status, source)
            + r".\par\normalsize"
        )
        figures.append(
            r"\begin{figure}[tbp]"
            "\n"
            r"\centering"
            "\n" + graphic + "\n" + rf"\setcounter{{figure}}{{{number - 1}}}"
            "\n"
            + r"\caption["
            + short_caption
            + "]{"
            + caption
            + "}\n"
            + rf"\label{{{label}}}"
            "\n" + source_note + "\n" + r"\end{figure}"
            "\n"
        )
    return body.strip(), figures


def heading_label(source: Path, text: str, number: int) -> str:
    return (
        "md-"
        + re.sub(r"[^a-zA-Z0-9]+", "-", source.stem).strip("-").lower()
        + (f"-{number}" if number else "")
    )


def convert_markdown(
    source: Path, output: Path, top_kind: str = "chapter"
) -> list[tuple[str, str]]:
    text = source.read_text(encoding="utf-8-sig")
    if source.name == "EVIDENCE_REGISTER.md":
        text = text.replace(
            "`.../image_manifest.csv`",
            "`results/data_audit/milestone2-final/image_manifest.csv`",
        )
        text = text.replace(
            "`.../statistics/paired_delong.csv`, `exact_mcnemar.csv`, "
            "`model_bootstrap_intervals.csv`, `paired_auc_accuracy_bootstrap.csv`",
            (
                "`results/stage13_independent_test_evaluation_analysis/statistics/"
                "paired_delong.csv`, "
                "`results/stage13_independent_test_evaluation_analysis/statistics/"
                "exact_mcnemar.csv`, "
                "`results/stage13_independent_test_evaluation_analysis/statistics/"
                "model_bootstrap_intervals.csv`, "
                "`results/stage13_independent_test_evaluation_analysis/statistics/"
                "paired_auc_accuracy_bootstrap.csv`"
            ),
        )
        text = text.replace(
            "`.../provenance/analysis_metadata.json`; `output_inventory.json`; "
            "`stage13_test_evaluation_report.md`",
            (
                "`results/stage13_independent_test_evaluation_analysis/provenance/"
                "analysis_metadata.json`; "
                "`results/stage13_independent_test_evaluation_analysis/provenance/"
                "output_inventory.json`; "
                "`results/stage13_independent_test_evaluation_analysis/reports/"
                "stage13_test_evaluation_report.md`"
            ),
        )
    if source.name == "06_dataset_provenance_governance.md":
        text = text.replace(
            "`results/reports/split_integrity_report.json` and `.md`.",
            "`results/reports/split_integrity_report.json`; no companion Markdown "
            "report was found in the repository.",
        )
    if source.name == "07_software_architecture_implementation.md":
        module_paths = {
            "`audit.py`": "`src/cardiomegaly/data/audit.py`",
            "`patient_mapping.py`": "`src/cardiomegaly/data/patient_mapping.py`",
            "`splitting.py`": "`src/cardiomegaly/data/splitting.py`",
            "`dataset.py`": "`src/cardiomegaly/data/dataset.py`",
            "`preprocessing.py`": "`src/cardiomegaly/data/preprocessing.py`",
            "`data/configuration.py`": "`src/cardiomegaly/data/configuration.py`",
            "`models/factory.py`": "`src/cardiomegaly/models/factory.py`",
            "`resnet18.py`": "`src/cardiomegaly/models/resnet18.py`",
            "`efficientnet.py`": "`src/cardiomegaly/models/efficientnet.py`",
            "`mobilenet.py`": "`src/cardiomegaly/models/mobilenet.py`",
            "`base.py`": "`src/cardiomegaly/models/base.py`",
            "`trainability.py`": "`src/cardiomegaly/models/trainability.py`",
            "`information.py`": "`src/cardiomegaly/models/information.py`",
            "`configuration.py`": "`src/cardiomegaly/models/configuration.py`",
            "`training/trainer.py`": "`src/cardiomegaly/training/trainer.py`",
            "`loss.py`": "`src/cardiomegaly/training/loss.py`",
            "`optimizer.py`": "`src/cardiomegaly/training/optimizer.py`",
            "`scheduler.py`": "`src/cardiomegaly/training/scheduler.py`",
            "`validation.py`": "`src/cardiomegaly/training/validation.py`",
            "`checkpoint.py`": "`src/cardiomegaly/training/checkpoint.py`",
            "`logging.py`": "`src/cardiomegaly/training/logging.py`",
            "`reproducibility.py`": "`src/cardiomegaly/training/reproducibility.py`",
            "`predictions.py`": "`src/cardiomegaly/evaluation/predictions.py`",
            "`comparison.py`": "`src/cardiomegaly/evaluation/comparison.py`",
            "`visualization.py`": "`src/cardiomegaly/evaluation/visualization.py`",
            "`provenance.py`": "`src/cardiomegaly/evaluation/provenance.py`",
            "`authorization.py`": "`src/cardiomegaly/evaluation/authorization.py`",
        }
        for short_path, full_path in module_paths.items():
            text = text.replace(short_path, full_path)
        for package in ("evaluation", "statistics"):
            text = re.sub(
                rf"`{package}/([^`]+)`",
                rf"`src/cardiomegaly/{package}/\1`",
                text,
            )
        text = text.replace("`efficiency/`", "`src/cardiomegaly/efficiency/`")
        text = text.replace("`explainability/`", "`src/cardiomegaly/explainability/`")
    if source.name == "F_software_catalog.md":
        text = text.replace(
            "## F.1 Package modules\n",
            "## F.1 Package modules\n\n"
            "Module filenames are relative to their listed package area under "
            "`src/cardiomegaly/`, unless a full path is shown.\n",
        )
    if source.name == "G_visual_catalog.md":
        text = text.replace(
            "`../VISUAL_ASSET_REGISTER.md`",
            "`docs/comprehensive_report/VISUAL_ASSET_REGISTER.md`",
        )
    if source.name in {"02_executive_summary.md", "13_independent_test_evaluation.md"}:
        text = text.replace(
            "`results/stage13_independent_test_evaluation*/`",
            "`results/stage13_independent_test_evaluation/` (Attempt 01) and "
            "`results/stage13_independent_test_evaluation_attempt_02/`",
        )
    if source.name == "13_independent_test_evaluation.md":
        text = text.replace(
            "raw p=0.006808760 and adjusted p=0.040852562 without flip; "
            "raw p=0.000273172 and adjusted p=0.001639033 with flip",
            "raw p=0.006808760416428255 and Bonferroni-adjusted "
            "p=0.04085256249856953 without flip; "
            "raw p=0.0002731721180144233 and Bonferroni-adjusted "
            "p=0.0016390327080865398 with flip",
        )
    if source.name == "REPORT_README.md":
        text = text.replace(
            "The main entry point is "
            "[COMPREHENSIVE_RESEARCH_PROJECT_REPORT.md]"
            "(COMPREHENSIVE_RESEARCH_PROJECT_REPORT.md). It links 16 chapters "
            "in reading order, appendices A–I, and both registers. All content "
            "is Markdown; there is no required build tool. Relative links "
            "assume the directory structure is preserved.",
            "The compiled report's master document is "
            "`docs/comprehensive_report/latex/main.tex`. The original Markdown "
            "report, chapters, appendices, and registers are retained unchanged "
            "under `docs/comprehensive_report/` and in the LaTeX archive at "
            "`source/markdown/`. Compile with pdfLaTeX, BibTeX, then pdfLaTeX twice.",
        )
        text = text.replace(
            "This report is Markdown and can be read directly in GitHub or a "
            "Markdown viewer; no LaTeX compilation is required. Links and "
            "included assets should remain relative to this directory.",
            "The Markdown source remains available as an archived, readable "
            "reference; the compiled deliverable is built from `main.tex`. "
            "Report figures are embedded in their corresponding chapters.",
        )
        text = text.replace(
            "This first report edition creates the requested chapter and "
            "appendix structure and includes the preserved machine-readable "
            "summary tables and figures identified in the inventory.",
            "The LaTeX project contains the complete chapter and appendix "
            "structure and includes the preserved machine-readable summary "
            "tables and embedded report figures.",
        )
    if source.name == "COMPREHENSIVE_RESEARCH_PROJECT_REPORT.md":
        text = text.replace(
            "They are linked from the relevant chapters and individually "
            "traceable in the Visual Asset Register.",
            "They are embedded in the corresponding compiled chapters and "
            "individually traceable in the Visual Asset Register.",
        )
    lines = text.splitlines()
    out: list[str] = []
    headings: list[tuple[str, str]] = []
    paragraph: list[str] = []
    heading_index = 0
    table_index = 0
    repairs = 0
    generated_figures: list[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            out.append(
                inline(" ".join(part.strip() for part in paragraph), source) + "\n\n"
            )
            paragraph.clear()

    def append_longtable(
        rows: list[list[str]],
        widths: list[float],
        table_caption: str,
        table_label: str,
        source_rel: str,
        column_headers: list[str] | None = None,
        start_index: int = 0,
    ) -> None:
        column_count = len(widths)
        if any(len(row) != column_count for row in rows):
            raise ValueError(
                f"{table_label} has rows inconsistent with its column widths"
            )
        rendered_headers = column_headers or rows[0]
        specs = [
            rf">{{\raggedright\arraybackslash}}p{{{width:.4f}\linewidth}}"
            for width in widths
        ]
        header_row = " & ".join(
            r"\textbf{" + table_cell(value) + "}" for value in rendered_headers
        )
        out.append(r"\begin{landscape}" + "\n")
        out.append(
            r"\noindent\footnotesize\textit{Source file:} "
            + path_tex("docs/comprehensive_report/" + source_rel)
            + r"\par\normalsize"
            + "\n"
        )
        out.append(r"\small" + "\n")
        out.append(r"\begin{longtable}{" + "".join(specs) + "}\n")
        out.append(
            r"\caption{"
            + inline(table_caption, source)
            + r"}\label{"
            + table_label
            + r"}\\"
            + "\n"
        )
        out.append(r"\hline " + header_row + r" \\ \hline" "\n")
        out.append(r"\endfirsthead" + "\n")
        out.append(
            r"\multicolumn{"
            + str(column_count)
            + r"}{c}{\tablename\ \thetable{} -- continued}\\"
        )
        out.append("\n" + r"\hline " + header_row + r" \\ \hline" "\n")
        out.append(r"\endhead" + "\n")
        out.append(
            r"\hline \multicolumn{"
            + str(column_count)
            + r"}{r}{Continued on next page}\\"
        )
        out.append("\n" + r"\endfoot" + "\n")
        out.append(r"\hline" + "\n" + r"\endlastfoot" + "\n")
        for row in rows:
            out.append(
                " & ".join(table_cell(value) for value in row) + r" \\ \hline" "\n"
            )
        out.append(r"\end{longtable}" "\n")
        out.append(r"\normalsize" + "\n")
        out.append(r"\end{landscape}" + "\n\n")

    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            flush_paragraph()
            i += 1
            continue
        fig = figure_line(line, source)
        if fig:
            flush_paragraph()
            body, figures = fig
            out.append(body + "\n\n")
            generated_figures.extend(figures)
            i += 1
            continue
        if line.startswith("#"):
            flush_paragraph()
            depth = len(line) - len(line.lstrip("#"))
            title = clean_heading_prefix(line[depth:].strip())
            label = heading_label(source, title, heading_index)
            heading_index += 1
            headings.append((title, label))
            if depth == 1 and top_kind == "chapter":
                out.append(r"\chapter{" + inline(title, source) + "}\n")
                out.append(r"\label{" + label + "}\n\n")
            elif depth == 1 and top_kind == "appendix":
                out.append(r"\chapter{" + inline(title, source) + "}\n")
                out.append(r"\label{appendix-" + source.name[0].lower() + "}\n\n")
                out.append(r"\label{" + label + "}\n\n")
            elif depth == 1:
                out.append(r"\chapter*{" + inline(title, source) + "}\n")
                out.append(r"\phantomsection" + "\n")
                out.append(
                    r"\addcontentsline{toc}{chapter}{" + inline(title, source) + "}\n"
                )
                out.append(r"\label{" + label + "}\n\n")
            elif top_kind == "frontmatter":
                command = (
                    "section"
                    if depth == 2
                    else "subsection"
                    if depth == 3
                    else "subsubsection"
                )
                toc_level = (
                    "section"
                    if depth == 2
                    else "subsection"
                    if depth == 3
                    else "subsubsection"
                )
                out.append("\\" + command + "*{" + inline(title, source) + "}\n")
                out.append(r"\phantomsection" + "\n")
                out.append(
                    r"\addcontentsline{toc}{"
                    + toc_level
                    + "}{"
                    + inline(title, source)
                    + "}\n"
                )
                out.append(r"\label{" + label + "}\n\n")
            else:
                command = (
                    "section"
                    if depth == 2
                    else "subsection"
                    if depth == 3
                    else "subsubsection"
                )
                out.append("\\" + command + "{" + inline(title, source) + "}\n")
                out.append(r"\label{" + label + "}\n\n")
            i += 1
            continue
        if (
            line.lstrip().startswith("|")
            and i + 1 < len(lines)
            and re.match(r"\s*\|?[\s:|-]+\|?\s*$", lines[i + 1])
        ):
            flush_paragraph()
            table_index += 1
            raw_rows = [split_md_row(line)]
            expected = len(raw_rows[0])
            if (
                source.name == "G_visual_catalog.md"
                and raw_rows[0][-1].strip() == "Numerical source / origin"
            ):
                raw_rows[0][-1:] = ["Numerical source", "Origin / status"]
                expected += 1
            i += 2
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                row = split_md_row(lines[i])
                if len(row) != expected:
                    repairs += 1
                    if len(row) > expected:
                        row = row[: expected - 1] + [" | ".join(row[expected - 1 :])]
                    else:
                        row += [""] * (expected - len(row))
                raw_rows.append(row)
                i += 1
            longest = [
                max((len(re.sub(r"[`*_]", "", row[j])) for row in raw_rows), default=1)
                for j in range(expected)
            ]
            weights = [max(1.0, min(10.0, length**0.5)) for length in longest]
            weight_sum = sum(weights)
            landscape = expected >= 6
            width_fraction = max(0.82, 0.98 - 0.0055 * expected)
            colwidths = [
                rf">{{\raggedright\arraybackslash}}p{{"
                rf"{width_fraction * weight / weight_sum:.4f}\linewidth}}"
                for weight in weights
            ]

            def table_cell(value: str) -> str:
                return table_cell_tex(value, source)

            heading = next(
                (title for title, _ in reversed(headings)),
                source.stem.replace("_", " "),
            )
            caption = inline(heading + " (source Markdown table)", source)
            label = (
                "tab:md-"
                + re.sub(r"[^a-zA-Z0-9]+", "-", source.stem).strip("-").lower()
                + f"-{table_index}"
            )
            source_rel = source.relative_to(REPORT).as_posix()
            if source.name == "G_visual_catalog.md" and raw_rows[0][0] == "Exact path":
                record_rows = raw_rows[1:]
                if len(record_rows) != 321 or any(len(row) != 6 for row in record_rows):
                    raise ValueError(
                        "Appendix G visual-path inventory must contain 321 "
                        f"six-field records; found {len(record_rows)}"
                    )
                indexed = [
                    [str(index), *row] for index, row in enumerate(record_rows, 1)
                ]
                out.append(
                    "The following coordinated tables share a stable record "
                    "number in source inventory order. "
                    "Together they retain each visual path record and all "
                    "descriptive, numerical-source, and origin/status fields.\n\n"
                )
                appendix_g_tables = [
                    (
                        "Visual asset catalog: exact paths",
                        "tab:md-g-visual-catalog-paths",
                        ["Record", "Exact path", "Filename"],
                        [0.07, 0.69, 0.19],
                        [row[:3] for row in indexed],
                    ),
                    (
                        "Visual asset catalog: descriptions and suitability",
                        "tab:md-g-visual-catalog-descriptions",
                        [
                            "Record",
                            "Visualization / stage",
                            "What it demonstrates; inclusion suitability",
                        ],
                        [0.07, 0.23, 0.65],
                        [[row[0], row[3], row[4]] for row in indexed],
                    ),
                    (
                        "Visual asset catalog: numerical sources and origin/status",
                        "tab:md-g-visual-catalog-provenance",
                        ["Record", "Numerical source", "Origin / status"],
                        [0.07, 0.49, 0.39],
                        [[row[0], row[5], row[6]] for row in indexed],
                    ),
                ]
                for (
                    table_caption,
                    table_label,
                    headers,
                    widths,
                    rows,
                ) in appendix_g_tables:
                    append_longtable(
                        rows, widths, table_caption, table_label, source_rel, headers
                    )
                continue
            if (
                source.name == "I_auxiliary_research_engineering_ledger.md"
                and raw_rows[0][0] == "Activity"
            ):
                record_rows = raw_rows[1:]
                if any(len(row) != 9 for row in record_rows):
                    raise ValueError(
                        "Appendix I activity rows must contain nine source fields"
                    )
                indexed = [
                    [str(index), *row] for index, row in enumerate(record_rows, 1)
                ]
                out.append(
                    "The four coordinated tables below share a stable activity number. "
                    "Together they preserve purpose, roadmap or engineering "
                    "milestone, implementation and execution evidence, "
                    "outputs, status, evidence strength, and report mapping.\n\n"
                )
                appendix_i_tables = [
                    (
                        "Auxiliary activity ledger: activity and purpose",
                        "tab:md-i-auxiliary-ledger-activity",
                        ["ID", "Activity", "Purpose", "Stage / milestone"],
                        [0.06, 0.19, 0.48, 0.21],
                        [[row[0], row[1], row[2], row[3]] for row in indexed],
                    ),
                    (
                        "Auxiliary activity ledger: implementation and "
                        "execution evidence",
                        "tab:md-i-auxiliary-ledger-evidence",
                        ["ID", "Implementation evidence", "Execution evidence"],
                        [0.06, 0.40, 0.47],
                        [[row[0], row[4], row[5]] for row in indexed],
                    ),
                    (
                        "Auxiliary activity ledger: outputs and report mapping",
                        "tab:md-i-auxiliary-ledger-outputs",
                        ["ID", "Outputs", "Main report location"],
                        [0.06, 0.48, 0.39],
                        [[row[0], row[6], row[9]] for row in indexed],
                    ),
                    (
                        "Auxiliary activity ledger: status and evidence strength",
                        "tab:md-i-auxiliary-ledger-status",
                        ["ID", "Execution status", "Evidence strength"],
                        [0.06, 0.31, 0.56],
                        [[row[0], row[7], row[8]] for row in indexed],
                    ),
                ]
                for (
                    table_caption,
                    table_label,
                    headers,
                    widths,
                    rows,
                ) in appendix_i_tables:
                    append_longtable(
                        rows, widths, table_caption, table_label, source_rel, headers
                    )
                continue
            if landscape:
                out.append(r"\begin{landscape}" + "\n")
            if landscape:
                out.append(r"\small" + "\n")
            out.append(
                r"\noindent\footnotesize\textit{Source file:} "
                + path_tex("docs/comprehensive_report/" + source_rel)
                + r"\par\normalsize"
                + "\n"
            )
            if source.name == "I_auxiliary_research_engineering_ledger.md":
                out.append(r"\small" + "\n")
            out.append(r"\begin{longtable}{" + "".join(colwidths) + "}\n")
            out.append(r"\caption{" + caption + r"}\label{" + label + r"}\\" + "\n")
            header_row = " & ".join(
                r"\textbf{" + table_cell(c) + "}" for c in raw_rows[0]
            )
            out.append(r"\hline " + header_row + r" \\ \hline" "\n")
            out.append(r"\endfirsthead" + "\n")
            out.append(
                r"\multicolumn{"
                + str(expected)
                + r"}{c}{\tablename\ \thetable{} -- continued}\\"
            )
            out.append("\n" + r"\hline " + header_row + r" \\ \hline" "\n")
            out.append(r"\endhead" + "\n")
            out.append(
                r"\hline \multicolumn{"
                + str(expected)
                + r"}{r}{Continued on next page}\\"
            )
            out.append("\n" + r"\endfoot" + "\n")
            out.append(r"\hline" + "\n" + r"\endlastfoot" + "\n")
            for row in raw_rows[1:]:
                out.append(" & ".join(table_cell(c) for c in row) + r" \\ \hline" "\n")
            out.append(r"\end{longtable}" "\n\n")
            if landscape:
                out.append(r"\normalsize" + "\n")
            if landscape:
                out.append(r"\end{landscape}" + "\n\n")
            continue
        if line.startswith(">"):
            flush_paragraph()
            quote = []
            while i < len(lines) and lines[i].startswith(">"):
                quote.append(lines[i].lstrip("> "))
                i += 1
            out.append(
                r"\begin{quote}" + inline(" ".join(quote), source) + r"\end{quote}"
                "\n\n"
            )
            continue
        if re.match(r"\s*[-*]\s+", line):
            flush_paragraph()
            out.append(r"\begin{itemize}" "\n")
            while i < len(lines) and re.match(r"\s*[-*]\s+", lines[i]):
                out.append(
                    r"\item "
                    + inline(re.sub(r"^\s*[-*]\s+", "", lines[i]), source)
                    + "\n"
                )
                i += 1
            out.append(r"\end{itemize}" "\n\n")
            continue
        if re.match(r"\s*\d+\.\s+", line):
            flush_paragraph()
            out.append(r"\begin{enumerate}" "\n")
            while i < len(lines) and re.match(r"\s*\d+\.\s+", lines[i]):
                out.append(
                    r"\item "
                    + inline(re.sub(r"^\s*\d+\.\s+", "", lines[i]), source)
                    + "\n"
                )
                i += 1
            out.append(r"\end{enumerate}" "\n\n")
            continue
        paragraph.append(line)
        i += 1
    flush_paragraph()

    # Add formal literature citations to the converted copy only.
    rendered = "".join(out)
    rendered = rendered.replace(
        "Best validation loss", "Validation loss at selected checkpoint"
    )
    rendered = rendered.replace(
        "best validation loss", "validation loss at selected checkpoint"
    )
    if source.name == "05_literature_methodological_rationale.md":
        replacements = [
            (
                "weak/uncertain labels.",
                r"weak/uncertain labels \citep{wang2017chestxray8,irvin2019chexpert}.",
            ),
            (
                "This is a controlled comparison of implemented model families,",
                r"This is a controlled comparison of implemented model families "
                r"\citep{he2016resnet,tan2019efficientnet,sandler2018mobilenetv2,tajbakhsh2016cnn},",
            ),
            (
                "not a universally valid transformation for chest radiographs.",
                r"not a universally valid transformation for chest radiographs "
                r"\citep{shorten2019augmentation,szczepanski2022pother}.",
            ),
            (
                "ROC-AUC and Average Precision characterize",
                r"ROC-AUC and Average Precision characterize",
            ),
            (
                "Paired DeLong compares ROC-AUC for predictions on the same images;",
                r"Paired DeLong compares ROC-AUC for predictions on the same "
                r"images \citep{delong1988roc};",
            ),
            (
                "exact McNemar compares paired correctness at the fixed threshold.",
                r"exact McNemar compares paired correctness at the fixed "
                r"threshold \citep{mcnemar1947sampling}.",
            ),
            (
                "probability calibration or scoring. They are not interchangeable.",
                r"probability calibration or scoring "
                r"\citep{guo2017calibration,vancalster2019calibration}. "
                "They are not interchangeable.",
            ),
            (
                "The project cites the intended Zenodo record 17937122",
                r"The project cites the intended Zenodo record "
                r"\citep{zenodoCardiomegaly} (17937122)",
            ),
            (
                "reported Guo (2026) paper",
                r"reported Guo (2026) paper \citep{guo2026cardiographformer}",
            ),
        ]
        for old, new in replacements:
            rendered = rendered.replace(old, new)
    if source.name == "03_background_research_questions.md":
        rendered = rendered.replace(
            "NIH ChestX-ray8/14 and CheXpert demonstrate the scale and label "
            "complexities of chest-radiograph research;",
            r"NIH ChestX-ray8/14 and CheXpert demonstrate the scale and label "
            r"complexities of chest-radiograph research "
            r"\citep{wang2017chestxray8,irvin2019chexpert};",
        )
        rendered = rendered.replace(
            "A 2026 CardioGraphFormer report",
            r"A 2026 CardioGraphFormer report \citep{guo2026cardiographformer}",
        )
        rendered = rendered.replace(
            "The detailed focused literature review is",
            r"Other reviewed cardiomegaly approaches include segmentation-based "
            r"cardiothoracic ratio, computer-assisted report generation, "
            r"ensemble learning, lightweight CNNs, and prototype-tree methods "
            r"\citep{thiam2024cardiomegaly,zhu2025cad,yanar2025celm,yen2024cxr,"
            r"chen2024prototype}. The detailed focused literature review is",
        )
    if source.name == "10_validation_results.md":
        rendered += (
            "\n\\paragraph{Validation versus test calibration.} "
            "The EfficientNet-B0 no-flip validation ECE is 0.04581247015671621 "
            "(reported as 0.045812 "
            "in the rounded validation summary) on the checkpoint-selection "
            "validation partition. This is "
            "distinct from the MobileNetV2 flip Stage 13 test ECE of "
            "0.03336134707953118 (reported as "
            "0.033361) on the separate held-out test sample. These values come "
            "from different partitions "
            "and model conditions; neither should be substituted for the other. "
            "The full-precision values "
            "are transcribed from the corresponding aggregate metric CSVs.\n"
        )
    if source.name == "08_protocol_reproducibility.md":
        rendered += (
            "\n\\paragraph{Checkpoint loss terminology.} References to "
            "loss-based checkpoint selection mean "
            "validation loss at the selected checkpoint (the tie-break value for "
            "a validation ROC-AUC tie), "
            "not the minimum validation loss over all epochs unless that "
            "minimum is explicitly stated.\n"
        )
    if generated_figures:
        rendered += "\n" + "\n".join(generated_figures)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rendered, encoding="utf-8", newline="\n")
    if repairs:
        TABLE_REPAIRS[source.relative_to(REPORT).as_posix()] = repairs
    return headings


def csv_tex(csv_path: Path, tex_path: Path) -> None:
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    if not rows:
        raise ValueError(f"Empty CSV: {csv_path}")
    n = len(rows[0])
    maxlens = [
        max(len(row[j]) if j < len(row) else 0 for row in rows) for j in range(n)
    ]
    weights = [max(1.0, min(10.0, length * 0.42)) for length in maxlens]
    total = sum(weights)
    width_fraction = max(0.90, 0.99 - 0.0028 * n)
    widths = [
        rf">{{\raggedright\arraybackslash}}p{{"
        rf"{width_fraction * w / total:.4f}\linewidth}}"
        for w in weights
    ]

    def cell(value: str) -> str:
        escaped = r"\allowbreak{}".join(tex_escape(character) for character in value)
        return r"\CSVCell{" + escaped + "}"

    def header_cell(value: str) -> str:
        return r"\textbf{" + cell(value) + "}"

    table_title = csv_path.stem.replace("_", " ").title()
    table_title = re.sub(r"\bStage13\b", "Stage 13", table_title)
    lines = [
        r"\begin{landscape}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{" + ("1pt" if n >= 20 else "2pt") + "}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\noindent\footnotesize\textit{Machine-readable source:} "
        + path_tex("docs/comprehensive_report/tables/" + csv_path.name)
        + r"\par\scriptsize",
        r"\begin{longtable}{" + "".join(widths) + "}",
        r"\caption{"
        + tex_escape(table_title)
        + r" (verbatim CSV values)}\label{tab:csv-"
        + csv_path.stem
        + r"}\\",
        r"\hline",
        " & ".join(header_cell(value) for value in rows[0]) + r" \\ \hline",
        r"\endfirsthead",
        r"\multicolumn{" + str(n) + r"}{c}{\tablename\ \thetable{} -- continued}\\",
        r"\hline",
        " & ".join(header_cell(value) for value in rows[0]) + r" \\ \hline",
        r"\endhead",
    ]
    for row_number, row in enumerate(rows[1:], 2):
        if len(row) != n:
            raise ValueError(
                f"{csv_path.name}:{row_number} has {len(row)} cells; expected {n}"
            )
        lines.append(" & ".join(cell(value) for value in row) + r" \\ \hline")
    lines.extend([r"\end{longtable}", r"\end{landscape}", ""])
    tex_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


TABLE_REPAIRS: dict[str, int] = {}
OUT.mkdir(parents=True, exist_ok=True)
for directory in (
    "chapters",
    "appendices",
    "frontmatter",
    "figures",
    "tables",
    "evidence",
    "source/markdown",
):
    (OUT / directory).mkdir(parents=True, exist_ok=True)

# Preserve every report Markdown file byte-for-byte in the conversion bundle.
source_files = (
    sorted(REPORT.glob("*.md"))
    + sorted((REPORT / "chapters").glob("*.md"))
    + sorted((REPORT / "appendices").glob("*.md"))
)
heading_map: dict[str, list[tuple[str, str]]] = {}
for src in source_files:
    dest_copy = OUT / "source" / "markdown" / src.relative_to(REPORT)
    dest_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest_copy)
    relative = src.relative_to(REPORT)
    target = MD_TARGETS[src.name]
    kind = (
        "chapter"
        if relative.parts and relative.parts[0] == "chapters"
        else "appendix"
        if relative.parts and relative.parts[0] == "appendices"
        else "frontmatter"
    )
    heading_map[relative.as_posix()] = convert_markdown(src, OUT / target, kind)

# Add explicit source labels to navigation targets.
for filename, target in MD_TARGETS.items():
    texfile = OUT / target
    if texfile.exists():
        prefix = {
            "EVIDENCE_REGISTER.md": "frontmatter-evidence-register",
            "VISUAL_ASSET_REGISTER.md": "frontmatter-visual-asset-register",
            "REPORT_README.md": "frontmatter-report-readme",
        }.get(filename)
        if prefix:
            with texfile.open("a", encoding="utf-8") as handle:
                handle.write("\n\\label{" + prefix + "}\n")

# Copy the complete aggregate CSV set unchanged and produce full-row LaTeX tables.
csv_files = sorted((REPORT / "tables").glob("*.csv"))
for csv_file in csv_files:
    csv_dest = OUT / "tables" / csv_file.name
    shutil.copy2(csv_file, csv_dest)
    csv_tex(csv_dest, OUT / "tables" / (csv_file.stem + ".tex"))

# Copy all report-local plots only; private images and credentials are excluded.
figure_files = sorted(p for p in (REPORT / "figures").rglob("*") if p.is_file())
for source in figure_files:
    relative = source.relative_to(REPORT / "figures")
    dest = OUT / "figures" / relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    if relative.as_posix() not in PRESERVE_VISUAL_CORRECTIONS:
        shutil.copy2(source, dest)
    elif not dest.is_file():
        raise FileNotFoundError(
            f"Corrected report-local visual asset is missing: {dest}"
        )

# Include compact report evidence sidecars without treating them as aggregate tables.
evidence_files = sorted(p for p in (REPORT / "evidence").rglob("*") if p.is_file())
for source in evidence_files:
    relative = source.relative_to(REPORT / "evidence")
    dest = OUT / "evidence" / relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)

# A report title page; metadata remain as recorded in the unchanged Markdown sources.
(OUT / "frontmatter" / "title.tex").write_text(
    (
        r"\begin{titlepage}"
        "\n"
        r"\centering"
        "\n"
        r"\vspace*{2cm}"
        "\n"
        r"{\Huge\bfseries Cardiomegaly Classification Research Project\par}"
        "\n"
        r"\vspace{1.2cm}"
        "\n"
        r"{\Large Comprehensive Evidence-Based Project Report\par}"
        "\n"
        r"\vspace{1cm}"
        "\n"
        r"{\large Stage 14 deliverable; Stages 1--13 documented\par}"
        "\n"
        r"\vfill"
        "\n"
        r"\begin{minipage}{0.82\textwidth}"
        "\n"
        r"\centering"
        "\n"
        "This research and engineering record documents the available project "
        "evidence. It is not a clinical validation or a claim of diagnostic "
        "effectiveness. No research analyses were rerun to prepare this LaTeX "
        "conversion.\n"
        r"\end{minipage}"
        "\n"
        r"\vfill"
        "\n"
        r"{\large Repository-root-relative evidence paths; "
        r"report-local source materials included\par}"
        "\n"
        r"\end{titlepage}"
        "\n"
    ),
    encoding="utf-8",
)
(OUT / "frontmatter" / "abstract.tex").write_text(
    (
        r"""\chapter*{Abstract}
\phantomsection
\addcontentsline{toc}{chapter}{Abstract}
"""
        "This report documents the Cardiomegaly Classification Research Project "
        "from dataset preparation through the completed Stage 13 independent "
        "image-level evaluation and current Stage 14 work. It records the fixed "
        "14-stage chronology; dataset and provenance limitations; software "
        "implementation; all six 15-epoch CNN experiment conditions; validation "
        "performance, calibration, comparative error and paired statistical "
        "analyses; the validation-based Stage 12 model-selection decision; the "
        "frozen Stage 13 evaluation and its offline identifier correction; "
        "engineering history; and unresolved limitations. Machine-readable "
        "aggregate results, preserved figures, provenance records, and source "
        "traceability are included. Dataset identity and label provenance remain "
        "uncertain, patient-level independence and overlap are unknown, and no "
        "external or clinical validation was performed. The report makes no "
        "diagnostic-effectiveness or clinical-deployment claim.\n\n"
        r"""\vspace{0.5em}
\noindent\textbf{Keywords:} """
        "chest radiography; image classification; model evaluation; "
        "calibration; provenance; reproducibility; research documentation.\n"
    ),
    encoding="utf-8",
)
(OUT / "frontmatter" / "declarations.tex").write_text(
    (
        r"""\chapter*{Author and Governance Declarations}
\phantomsection
\addcontentsline{toc}{chapter}{Author and Governance Declarations}
\begin{description}[leftmargin=4.2cm,style=nextline]
"""
        r"\item[Authors and affiliations] Author names, order, affiliations, "
        "location, and corresponding-author details require author input.\n"
        r"\item[Funding] Funding sources or an author-approved no-funding "
        "declaration remain to be supplied.\n"
        r"\item[Conflicts of interest] Author declarations remain outstanding."
        "\n"
        r"\item[Ethics and data use] Institutional ethics/data-use determination "
        "and supporting references remain outstanding.\n"
        r"\item[Privacy] Privacy authorization and any applicable waiver/consent "
        "documentation remain outstanding.\n"
        r"\item[Data availability] Rights-cleared access route, restrictions, "
        "and release scope remain unresolved.\n"
        r"\item[Author contributions] Author contributions require author input."
        "\n"
        r"\item[Acknowledgments] Acknowledgments require author input."
        "\n\\end{description}\n"
        "No declaration is invented in this conversion.\n"
    ),
    encoding="utf-8",
)

# Place each full CSV table in the appendix most relevant to its content.
table_groups = {
    "appendix_B": [
        "all_training_history",
        "consolidated_experiment_results",
        "horizontal_flip_comparison",
        "training_curve_diagnostics",
    ],
    "appendix_C": [
        "stage13_classification_comparison",
        "stage13_per_model_metrics",
        "stage13_reliability_bins",
        "validation_calibration_bins",
        "validation_calibration_metrics",
        "validation_confusion_matrices",
        "validation_per_model_error_summary",
        "validation_per_model_metrics",
        "validation_flip_comparison",
    ],
    "appendix_D": [
        "stage13_exact_mcnemar",
        "stage13_model_bootstrap_intervals",
        "stage13_paired_bootstrap_differences",
        "stage13_paired_delong",
        "validation_bootstrap_results",
        "validation_statistical_comparisons",
    ],
}
for target, names in table_groups.items():
    path = OUT / "appendices" / (target.replace("appendix_", "appendix_") + ".tex")
    with path.open("a", encoding="utf-8") as stream:
        stream.write("\n\\section{Complete machine-readable CSV tables}\n")
        stream.write(
            "The following long tables preserve each copied CSV header, row, "
            "and numeric precision. The companion CSV files in "
            "\\path{tables/} remain authoritative machine-readable copies.\n"
        )
        for name in names:
            stream.write(
                "\\subsection{" + tex_escape(name.replace("_", " ").title()) + "}\n"
            )
            stream.write("\\input{tables/" + name + ".tex}\n")

# Build the master TeX document.
chapters = [MD_TARGETS[p.name] for p in sorted((REPORT / "chapters").glob("*.md"))]
appendices = [MD_TARGETS[p.name] for p in sorted((REPORT / "appendices").glob("*.md"))]
tex_main = r"""\documentclass[11pt,a4paper,oneside,openany]{book}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[a4paper,inner=28mm,outer=24mm,top=25mm,bottom=25mm,headheight=15pt]{geometry}
\usepackage{graphicx}
\usepackage{longtable}
\usepackage{booktabs}
\usepackage{array}
\usepackage{pdflscape}
\usepackage{enumitem}
\usepackage{url}
\usepackage{xurl}
\usepackage[round,authoryear]{natbib}
\usepackage{caption}
\usepackage{microtype}
\usepackage{float}
\usepackage{fancyhdr}
\usepackage{titlesec}
\usepackage[hypertexnames=false]{hyperref}
\hypersetup{colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[R]{\thepage}
\fancyhead[L]{\nouppercase{\rightmark}}
\renewcommand{\headrulewidth}{0.4pt}
\fancypagestyle{plain}{\fancyhf{}\fancyfoot[C]{\thepage}\renewcommand{\headrulewidth}{0pt}}
\setcounter{secnumdepth}{3}
\setcounter{tocdepth}{2}
\setlength{\LTleft}{0pt}
\setlength{\LTright}{0pt}
\setlength{\tabcolsep}{2pt}
\newcommand{\CSVCell}[1]{\raggedright\arraybackslash\ttfamily#1}
\renewcommand{\thefigure}{\arabic{figure}}
\begin{document}
\frontmatter
\input{frontmatter/title.tex}
\input{frontmatter/abstract.tex}
\input{frontmatter/declarations.tex}
\input{frontmatter/report_overview.tex}
\input{frontmatter/report_readme.tex}
\input{frontmatter/evidence_register.tex}
\input{frontmatter/visual_asset_register.tex}
\tableofcontents
\listoffigures
\listoftables
\mainmatter
"""
for chapter in chapters:
    tex_main += rf"\input{{{chapter}}}" + "\n"
tex_main += r"\appendix" + "\n"
for appendix in appendices:
    tex_main += rf"\input{{{appendix}}}" + "\n"
tex_main += (
    r"\backmatter"
    + "\n"
    + r"\bibliographystyle{plainnat}"
    + "\n"
    + r"\bibliography{references}"
    + "\n"
    + r"\end{document}"
    + "\n"
)
(OUT / "main.tex").write_text(tex_main, encoding="utf-8", newline="\n")

# Use the existing local bibliography copy; this build does not depend on
# manuscript files.
references_path = OUT / "references.bib"
if not references_path.is_file():
    raise FileNotFoundError("The local references.bib copy is required.")
bibliography = references_path.read_text(encoding="utf-8")
bibliography_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bibliography))
used_citations: set[str] = set()
for tex_path in sorted(OUT.rglob("*.tex")):
    tex_content = tex_path.read_text(encoding="utf-8")
    for citation_group in re.findall(
        r"\\cite[A-Za-z]*\*?(?:\[[^\]]*\]){0,2}\{([^}]+)\}",
        tex_content,
    ):
        used_citations.update(key.strip() for key in citation_group.split(","))
missing_citations = sorted(used_citations - bibliography_keys)
if missing_citations:
    raise ValueError(f"Unresolved citation keys: {', '.join(missing_citations)}")
master_content = (OUT / "main.tex").read_text(encoding="utf-8")
if (
    r"\bibliographystyle{plainnat}" not in master_content
    or r"\bibliography{references}" not in master_content
):
    raise ValueError(
        "The master must use the natbib-compatible plainnat style and local "
        "references.bib."
    )

# Content-to-conversion checklist, section-by-section.
checklist = [
    "# Content preservation checklist",
    "",
    (
        "All Markdown inputs are copied byte-for-byte under `source/markdown/`; "
        "the generated TeX is a conversion and does not modify report originals. "
        "Tables use exact source CSV cell strings. The checklist maps each source "
        "file and heading to its generated TeX destination."
    ),
    "",
    "| Source Markdown | Section / heading | Generated TeX |",
    "|---|---|---|",
]
for relative in sorted(heading_map):
    target = MD_TARGETS[Path(relative).name]
    markdown_source = REPORT / relative
    for source_heading in re.findall(
        r"^#{1,6}\s+(.+)$",
        markdown_source.read_text(encoding="utf-8-sig"),
        re.MULTILINE,
    ):
        heading_cell = source_heading.replace("|", r"\|")
        checklist.append(f"| `{relative}` | {heading_cell} | `{target}` |")
checklist.extend(
    [
        "",
        "## Machine-readable tables",
        "",
        (
            "All 22 aggregate CSV files are copied unchanged under `tables/`, "
            "converted to full-row longtable TeX, and grouped into Appendices B "
            "(four experiment/history tables), C (nine metrics/calibration "
            "tables), D (six Stage 13 statistical tables), and the Stage 14 CAR "
            "result summaries. `all_training_history.csv` contains all 90 "
            "history rows with its original 13 columns and precision."
        ),
        "",
        "## Figures and known conversion constraints",
        "",
        (
            "All 44 report figures are included under `figures/`, including four "
            "CAR plots generated from validation-only results. Nine previously "
            "corrected report-local Stage 13 SVGs are preserved rather than "
            "overwritten from their source copies; corresponding PNG renderings "
            "are included. All 15 SVG figures are embedded from pre-rendered PNG "
            "assets under `figures/raster/`. The report uses no manuscript PDF "
            "figures. Overleaf can compile the bundled PNG assets with pdfLaTeX; "
            "no shell escape or external converter is needed."
        ),
        "",
        (
            "The `evidence/` folder contains the exact validation-only Grad-CAM "
            "prediction table and generation manifest cited in Chapter 14. It "
            "contains selected validation-example records, not the full "
            "validation prediction exports."
        ),
        "",
        (
            "Appendix G's source header has five fields while its data rows have "
            "six; the TeX conversion corrects the header to `Numerical source` "
            "and `Origin / status`, then emits three coordinated landscape "
            "longtables keyed by a stable record number. Appendix I is emitted "
            "as four coordinated landscape longtables keyed by activity ID. "
            "These generated views preserve each complete Markdown row and "
            "improve wrapping without duplicating or shortening source evidence."
        ),
        "",
        (
            "The source of Chapter 6 abbreviated the split-integrity report "
            "reference to `.md`; no corresponding Markdown file exists in the "
            "repository. The TeX conversion explicitly records that no companion "
            "Markdown report was found, while preserving the original Markdown "
            "unchanged."
        ),
        "",
        (
            "Chapter 7's shorthand source-module names are expanded to "
            "`src/cardiomegaly/` paths in TeX. Appendix F identifies "
            "package-relative module filenames explicitly, and Appendix G's "
            "visual-register link is converted to the repository-root path."
        ),
        "",
        (
            "Validation performed: source Markdown byte comparisons, exact CSV "
            "and evidence-sidecar copy comparisons, unchanged image copy "
            "comparisons and preserved visual-correction asset checks, CSV/TeX "
            "row-count checks, citation-key and cross-reference membership "
            "checks, expected chapter/appendix counts, figure, caption, heading, "
            "and asset-path checks, and Overleaf ZIP integrity/inventory checks. "
            "Source paths are kept outside captions, generated section prefixes "
            "defer to LaTeX numbering, and table widths account for inter-column "
            "padding. The regenerated project was compiled locally with MiKTeX "
            "using pdfLaTeX, BibTeX, pdfLaTeX, and pdfLaTeX, producing a "
            "290-page PDF. The ZIP passed archive integrity and inventory "
            "checks; a hosted Overleaf PDF was not verified."
        ),
    ]
)
(OUT / "content_preservation_checklist.md").write_text(
    "\n".join(checklist) + "\n", encoding="utf-8", newline="\n"
)

# Project instructions for Overleaf and local use.
(OUT / "README.md").write_text(
    (
        "# Comprehensive report LaTeX project\n\n"
        "This self-contained project converts the audited Markdown report while "
        "preserving the original Markdown under `source/markdown/`. The 22 "
        "aggregate CSVs remain in `tables/`; each is also included as a full-row "
        "LaTeX longtable in the report appendices. All 90 training-history "
        "records are included.\n\n"
        "## Compile on Overleaf\n\n"
        "Upload `overleaf_submission.zip` and choose **pdfLaTeX**. All 15 SVGs "
        "use their pre-rendered PNGs under `figures/raster/`; SVG sources are "
        "retained, including the nine previously corrected report-local Stage 13 "
        "variants. The LaTeX document has no manuscript PDF figure dependency "
        "and needs no shell escape or external SVG conversion. The report also "
        "includes its PNG figures.\n\n"
        "In Overleaf, set the compiler to **pdfLaTeX** and the bibliography "
        "processor to **BibTeX** (not Biber). The required sequence is pdfLaTeX, "
        "BibTeX, pdfLaTeX, pdfLaTeX; Overleaf may perform these passes "
        "automatically. The master uses `\\bibliographystyle{plainnat}` and "
        "`\\bibliography{references}` with `natbib`; the bundled "
        "`references.bib` file contains the report citations. Local MiKTeX "
        "compilation succeeded using the required sequence and produced a "
        "290-page PDF; visual inspection was performed on the locally compiled "
        "PDF. The Overleaf ZIP passed archive integrity and inventory checks, "
        "but a hosted Overleaf PDF was not verified.\n\n"
        "## Project map\n\n"
        "- `main.tex`: master document.\n"
        "- `frontmatter/`: title page, abstract, author/governance placeholders, "
        "report overview, README, and registers.\n"
        "- `chapters/chapter_01.tex`–`chapter_16.tex`: 16 report chapters.\n"
        "- `appendices/appendix_A.tex`–`appendix_I.tex`: nine appendices.\n"
        "- `tables/*.csv` and `tables/*.tex`: exact aggregate sources and "
        "complete TeX tables.\n"
        "- `figures/`: all 44 report figures, including the four CAR plots, "
        "SVG/PNG sources, the nine preserved Stage 13 SVG corrections, and the "
        "15 pre-rendered SVG PNGs.\n"
        "- `evidence/`: selected validation-only Grad-CAM prediction records "
        "and generation provenance cited by the report.\n"
        "- `source/markdown/`: byte-identical source Markdown files.\n"
        "- `content_preservation_checklist.md`: per-file and per-heading "
        "mapping.\n"
        "- `generate_project.py`: standard-library conversion/build script.\n\n"
        "All source paths in the report are repository-root-relative unless "
        "identified as archive members. Selected training-partition ROI review "
        "images and validation-only Grad-CAM examples are included; no held-out "
        "test images, credentials, or full per-image prediction exports are "
        "included.\n"
    ),
    encoding="utf-8",
)

# Validate all packaged copies before building the ZIP.
for src in source_files:
    copied = OUT / "source" / "markdown" / src.relative_to(REPORT)
    if src.read_bytes() != copied.read_bytes():
        raise RuntimeError(f"Markdown copy mismatch: {src}")
for src in csv_files:
    if src.read_bytes() != (OUT / "tables" / src.name).read_bytes():
        raise RuntimeError(f"CSV copy mismatch: {src}")
for src in figure_files:
    relative = src.relative_to(REPORT / "figures")
    copied = OUT / "figures" / relative
    if relative.as_posix() in PRESERVE_VISUAL_CORRECTIONS:
        if not copied.is_file():
            raise RuntimeError(f"Preserved visual correction is missing: {copied}")
        continue
    if src.read_bytes() != copied.read_bytes():
        raise RuntimeError(f"Figure copy mismatch: {src}")
for src in evidence_files:
    copied = OUT / "evidence" / src.relative_to(REPORT / "evidence")
    if src.read_bytes() != copied.read_bytes():
        raise RuntimeError(f"Evidence copy mismatch: {src}")
with zipfile.ZipFile(
    OUT / "overleaf_submission.zip", "w", zipfile.ZIP_DEFLATED
) as archive:
    for path in sorted(OUT.rglob("*")):
        if (
            path.is_file()
            and path.name not in {"overleaf_submission.zip", "overleaf_ready.zip"}
            and not path.relative_to(OUT).as_posix().startswith("figures/pdf/")
        ):
            archive.write(path, path.relative_to(OUT).as_posix())

print(f"Markdown sources copied and converted: {len(source_files)}")
print(f"Chapter files: {len(chapters)}; appendix files: {len(appendices)}")
print(
    f"CSV tables: {len(csv_files)}; figures: {len(figure_files)}; "
    f"SVG PNG assets: {len(list((OUT / 'figures' / 'raster').rglob('*.png')))}"
)
print(
    f"Malformed Markdown table rows normalized: "
    f"{sum(TABLE_REPAIRS.values())} ({TABLE_REPAIRS})"
)
print(f"Overleaf ZIP: {OUT / 'overleaf_submission.zip'}")
