"""Convert the manuscript Markdown files to editable Word documents."""
import os
import re
import sys

import latex2mathml.converter
from lxml import etree
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XSL_PATH = r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL"
FIG_DIR = os.path.join(ROOT, "results", "figures")

FIG_MAP = {
    1: "fig1_framework.png",
    2: "fig2_mechanism_traj.png",
    3: "fig3_main_results.png",
    4: "fig4_calibration.png",
    5: "fig5_serum.png",
    6: "fig6_intervention.png",
}


def omml_from_latex(latex):
    mathml = latex2mathml.converter.convert(latex)
    tree = etree.fromstring(mathml)
    xsl = etree.parse(XSL_PATH)
    transform = etree.XSLT(xsl)
    omml = transform(tree)
    return omml.getroot()


def add_inline(paragraph, text):
    """Add text with inline $...$ math to a paragraph."""
    parts = re.split(r"(\$[^$]+\$)", text)
    for part in parts:
        if part.startswith("$") and part.endswith("$") and len(part) > 1:
            run = paragraph.add_run()
            run._r.append(omml_from_latex(part[1:-1]))
        elif part:
            paragraph.add_run(part)


def is_table_separator(line):
    return bool(re.fullmatch(r"\|[\s:|-]+\|?", line.strip()))


def convert(md_path, docx_path, insert_figures=False):
    with open(md_path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Block math.
        if stripped.startswith("$$"):
            buffer = stripped[2:]
            if not stripped.endswith("$$") or len(stripped) == 2:
                i += 1
                while i < len(lines) and not lines[i].strip().endswith("$$"):
                    buffer += lines[i].strip()
                    i += 1
                if i < len(lines):
                    buffer += lines[i].strip()[:-2]
            else:
                buffer = stripped[2:-2]
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run()._r.append(omml_from_latex(buffer))
            i += 1
            continue

        # Headings.
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            heading = stripped.lstrip("#").strip()
            h = doc.add_heading(level=min(level, 4))
            add_inline(h, heading)
            i += 1
            continue

        # Tables.
        if stripped.startswith("|") and i + 1 < len(lines) and is_table_separator(
                lines[i + 1]):
            header = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in
                             lines[i].strip().strip("|").split("|")])
                i += 1
            table = doc.add_table(rows=1, cols=len(header))
            table.style = "Light Grid Accent 1"
            for j, cell in enumerate(header):
                add_inline(table.rows[0].cells[j].paragraphs[0], cell)
            for row in rows:
                cells = table.add_row().cells
                for j, value in enumerate(row):
                    if j < len(cells):
                        add_inline(cells[j].paragraphs[0], value)
            doc.add_paragraph()
            continue

        # Figure insertion before figure legends.
        if insert_figures:
            m = re.match(r"\*\*Figure (\d)\.", stripped)
            if m:
                num = int(m.group(1))
                if num in FIG_MAP:
                    pic = os.path.join(FIG_DIR, FIG_MAP[num])
                    if os.path.exists(pic):
                        pp = doc.add_paragraph()
                        pp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        pp.add_run().add_picture(pic, width=Inches(6.2))

        # Blank line.
        if not stripped:
            i += 1
            continue

        # Ordinary paragraph.
        p = doc.add_paragraph()
        add_inline(p, stripped)
        i += 1

    doc.save(docx_path)
    print("saved", docx_path)


def main():
    out_dir = os.path.join(ROOT, "manuscript")
    convert(os.path.join(out_dir, "main.md"),
            os.path.join(out_dir, "manuscript.docx"),
            insert_figures=True)
    convert(os.path.join(out_dir, "supplementary.md"),
            os.path.join(out_dir, "supplementary.docx"),
            insert_figures=False)
    convert(os.path.join(out_dir, "cover_letter.md"),
            os.path.join(out_dir, "cover_letter.docx"),
            insert_figures=False)


if __name__ == "__main__":
    main()
