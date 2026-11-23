"""Extract ordered paragraphs and tables from the user-edited docx files."""
import sys
from docx import Document
from docx.oxml.ns import qn

PATH = sys.argv[1]
doc = Document(PATH)


def para_kind(p):
    style = p.style.name if p.style else ""
    n_omml = len(p._p.findall('.//' + qn('m:oMath')))
    n_draw = len(p._p.findall('.//' + qn('w:drawing')))
    return style, n_omml, n_draw


# Map table and paragraph blocks in body order.
body = doc.element.body
from docx.text.paragraph import Paragraph
from docx.table import Table

idx_t = 0
for child in body.iterchildren():
    if child.tag == qn('w:p'):
        p = Paragraph(child, doc)
        style, omml, draw = para_kind(p)
        text = p.text.strip()
        tag = ""
        if style and style != "Normal":
            tag = f"[{style}]"
        if omml:
            tag += f"[MATH x{omml}]"
        if draw:
            tag += "[IMAGE]"
        if text or tag:
            print(f"{tag} {text}".rstrip())
    elif child.tag == qn('w:tbl'):
        tbl = Table(child, doc)
        print(f"--- TABLE {idx_t} ({len(tbl.rows)}x{len(tbl.columns)}) ---")
        for r in tbl.rows:
            cells = [c.text.strip().replace("\n", " ") for c in r.cells]
            print(" | ".join(cells))
        print("--- end table ---")
        idx_t += 1
