"""Convert the final report Markdown to Word: python docs/make_docx.py"""
from pathlib import Path

import docx
import pypandoc
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches

DOCS = Path(__file__).resolve().parent
OUT = DOCS / "pdf" / "Final_Report.docx"


def add_borders(table):
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        for k, v in (("val", "single"), ("sz", "4"), ("space", "0"), ("color", "999999")):
            el.set(qn(f"w:{k}"), v)
        borders.append(el)
    table._tbl.tblPr.append(borders)
    for cell in table.rows[0].cells:
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True


def main():
    OUT.parent.mkdir(exist_ok=True)
    pypandoc.convert_file(str(DOCS / "03_final_report.md"), "docx", format="markdown-implicit_figures",
                          outputfile=str(OUT), extra_args=[f"--resource-path={DOCS}:{DOCS.parent}"])
    d = docx.Document(str(OUT))
    for t in d.tables:
        add_borders(t)
    for s in d.inline_shapes:
        if s.width > Inches(6.3):
            r = Inches(6.3) / s.width
            s.width, s.height = int(s.width * r), int(s.height * r)
    d.save(str(OUT))
    print("saved", OUT)


if __name__ == "__main__":
    main()
