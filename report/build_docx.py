"""Build report.docx from report.html.

The HTML is the source of truth for the text; this script only re-lays it out as
an IEEE-style two-column Word file (A4, two columns for the body, full-width
sections for the two landscape figures).

    python build_docx.py
"""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
BODY_PT = 9.5
CAPTION_PT = 7.6
TABLE_PT = 7.6
WIDE_FIGURES = ("task4_trends_human7.png", "app_screenshot.png")


# --------------------------------------------------------------------------- #
# A very small DOM
# --------------------------------------------------------------------------- #
class Node:
    def __init__(self, tag, attrs=None):
        self.tag = tag
        self.attrs = attrs or {}
        self.children: list[Node | str] = []

    def text(self) -> str:
        return "".join(c if isinstance(c, str) else c.text() for c in self.children)

    def find_all(self, *tags):
        found = []
        for child in self.children:
            if isinstance(child, Node):
                if child.tag in tags:
                    found.append(child)
                found.extend(child.find_all(*tags))
        return found

    def first(self, *tags):
        for child in self.children:
            if isinstance(child, Node):
                if child.tag in tags:
                    return child
                hit = child.first(*tags)
                if hit is not None:
                    return hit
        return None

    @property
    def classes(self) -> str:
        return self.attrs.get("class", "")


class Tree(HTMLParser):
    VOID = {"img", "br", "meta", "link", "hr", "input"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("root")
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = Node(tag, dict(attrs))
        self.stack[-1].children.append(node)
        if tag not in self.VOID:
            self.stack.append(node)

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                return

    def handle_data(self, data):
        self.stack[-1].children.append(data)


# --------------------------------------------------------------------------- #
# Word helpers
# --------------------------------------------------------------------------- #
def set_columns(section, count: int, gap_cm: float = 0.7) -> None:
    sect_pr = section._sectPr
    cols = sect_pr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sect_pr.append(cols)
    cols.set(qn("w:num"), str(count))
    cols.set(qn("w:space"), str(int(gap_cm * 567)))


def page_setup(section) -> None:
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(1.7)
    section.bottom_margin = Cm(1.6)
    section.left_margin = Cm(1.9)
    section.right_margin = Cm(1.9)


def add_page_numbers(section) -> None:
    paragraph = section.footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    run = OxmlElement("w:r")
    text = OxmlElement("w:t")
    text.text = "1"
    run.append(text)
    field.append(run)
    paragraph._p.append(field)


def add_runs(paragraph, node, size: float, style: dict | None = None) -> None:
    style = style or {}
    for child in node.children:
        if isinstance(child, str):
            text = " ".join(child.split())
            if not text:
                if paragraph.runs and not paragraph.runs[-1].text.endswith(" "):
                    paragraph.runs[-1].text += " "
                continue
            # keep a single separating space across inline elements
            if child[:1].isspace() and paragraph.runs:
                text = " " + text
            if child[-1:].isspace():
                text = text + " "
            if not paragraph.runs:
                text = text.lstrip()
            run = paragraph.add_run(text)
            run.font.size = Pt(size - 0.8 if style.get("mono") else size)
            run.font.name = "Consolas" if style.get("mono") else "Times New Roman"
            run.bold = bool(style.get("bold"))
            run.italic = bool(style.get("italic"))
        else:
            inherited = dict(style)
            if child.tag in ("i", "em"):
                inherited["italic"] = True
            elif child.tag in ("b", "strong"):
                inherited["bold"] = True
            elif child.tag == "code" or "mono" in child.classes:
                inherited["mono"] = True
            add_runs(paragraph, child, size, inherited)


def paragraph(doc, node, size=BODY_PT, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
              space_before=0.0, space_after=0.0, indent=None, keep_next=False):
    par = doc.add_paragraph()
    fmt = par.paragraph_format
    fmt.alignment = align
    fmt.space_before = Pt(space_before)
    fmt.space_after = Pt(space_after)
    fmt.line_spacing = 1.0
    fmt.keep_with_next = keep_next
    if indent is not None:
        fmt.left_indent = Cm(indent)
        fmt.first_line_indent = Cm(-0.3)
    add_runs(par, node, size)
    return par


def heading(doc, text: str, size=9.0, space_before=6.0, italic=False, caps=False):
    par = doc.add_paragraph()
    fmt = par.paragraph_format
    fmt.space_before = Pt(space_before)
    fmt.space_after = Pt(1.5)
    fmt.line_spacing = 1.0
    fmt.keep_with_next = True
    run = par.add_run(text.upper() if caps else text)
    run.font.size = Pt(size)
    run.font.name = "Times New Roman"
    run.bold = not italic
    run.italic = italic
    return par


def caption(doc, node, before=1.5, after=4.0):
    par = doc.add_paragraph()
    fmt = par.paragraph_format
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.line_spacing = 1.0
    fmt.alignment = WD_ALIGN_PARAGRAPH.LEFT
    add_runs(par, node, CAPTION_PT)
    return par


def add_figure(doc, node, width_cm: float):
    image = node.first("img")
    source = HERE / image.attrs["src"]
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.space_before = Pt(4)
    par.paragraph_format.space_after = Pt(0)
    par.paragraph_format.keep_with_next = True
    par.add_run().add_picture(str(source), width=Cm(width_cm))
    fig_caption = node.first("figcaption")
    if fig_caption is not None:
        caption(doc, fig_caption, before=1.0, after=5.0)


def set_table_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge, value in (("top", "6"), ("left", "0"), ("bottom", "6"),
                        ("right", "0"), ("insideH", "0"), ("insideV", "0")):
        element = OxmlElement(f"w:{edge}")
        if value == "0":
            element.set(qn("w:val"), "nil")
        else:
            element.set(qn("w:val"), "single")
            element.set(qn("w:sz"), value)
            element.set(qn("w:color"), "000000")
        borders.append(element)
    tbl_pr.append(borders)


def header_bottom_border(cell) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "4")
    bottom.set(qn("w:color"), "000000")
    borders.append(bottom)
    tc_pr.append(borders)


def add_table(doc, node, width_cm: float) -> None:
    table_caption = node.first("caption")
    if table_caption is not None:
        par = doc.add_paragraph()
        par.paragraph_format.space_before = Pt(5)
        par.paragraph_format.space_after = Pt(1.5)
        par.paragraph_format.line_spacing = 1.0
        par.paragraph_format.keep_with_next = True
        add_runs(par, table_caption, CAPTION_PT)

    rows = node.find_all("tr")
    columns = max(len(row.find_all("th", "td")) for row in rows)
    table = doc.add_table(rows=0, cols=columns)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    set_table_borders(table)

    for row_node in rows:
        cells = table.add_row().cells
        source_cells = row_node.find_all("th", "td")
        for cell, source in zip(cells, source_cells):
            cell.paragraphs[0].text = ""
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_before = Pt(0.5)
            paragraph.paragraph_format.space_after = Pt(0.5)
            paragraph.paragraph_format.line_spacing = 1.0
            right = "n" in source.classes.split()
            paragraph.alignment = (
                WD_ALIGN_PARAGRAPH.RIGHT if right else WD_ALIGN_PARAGRAPH.LEFT
            )
            add_runs(paragraph, source, TABLE_PT)
            if source.tag == "th":
                for run in paragraph.runs:
                    run.bold = True
                header_bottom_border(cell)
    # keep the table inside the column
    for row in table.rows:
        for cell in row.cells:
            cell.width = Cm(width_cm / columns)


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def main() -> None:
    tree = Tree()
    tree.feed((HERE / "report.html").read_text(encoding="utf-8"))
    body = tree.root

    document = Document()
    style = document.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(BODY_PT)

    first = document.sections[0]
    page_setup(first)
    set_columns(first, 1)
    add_page_numbers(first)

    # ---- masthead + abstract (single column) ------------------------------ #
    course = body.first("div")
    for node in body.find_all("div"):
        if "course" in node.classes:
            par = document.add_paragraph()
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.space_after = Pt(2)
            run = par.add_run(node.text().strip())
            run.font.size = Pt(8)
            run.font.name = "Times New Roman"
            run.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
            break

    title = body.first("h1")
    par = document.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.space_before = Pt(2)
    par.paragraph_format.space_after = Pt(3)
    par.paragraph_format.line_spacing = 1.0
    add_runs(par, title, 16)

    for node in body.find_all("p"):
        if "authors" in node.classes:
            par = document.add_paragraph()
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.space_after = Pt(1)
            add_runs(par, node, 10)
        elif "affil" in node.classes:
            par = document.add_paragraph()
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.space_after = Pt(6)
            add_runs(par, node, 8)

    for node in body.find_all("p"):
        if "abstract" in node.classes:
            paragraph(document, node, size=9.0, space_after=5)

    # ---- body in two columns --------------------------------------------- #
    body_section = document.add_section(WD_SECTION.CONTINUOUS)
    set_columns(body_section, 2)
    column_width = (21 - 1.9 * 2 - 0.7) / 2
    wide_width = 21 - 1.9 * 2

    flow = next(node for node in body.find_all("div") if "columns" in node.classes)
    for node in flow.children:
        if isinstance(node, str) or not node.text().strip() and node.tag not in ("figure", "table"):
            continue
        if node.tag == "h2":
            heading(document, node.text().strip(), size=9.0, caps=True, space_before=7)
        elif node.tag == "h3":
            heading(document, node.text().strip(), size=9.0, italic=True, space_before=4)
        elif node.tag == "p":
            paragraph(document, node, space_after=2.5)
        elif node.tag == "ul":
            for item in node.find_all("li"):
                paragraph(document, item, indent=0.35, space_after=1.5)
        elif node.tag == "figure":
            image = node.first("img")
            if any(name in image.attrs["src"] for name in WIDE_FIGURES):
                wide = document.add_section(WD_SECTION.CONTINUOUS)
                set_columns(wide, 1)
                add_figure(document, node, wide_width)
                back = document.add_section(WD_SECTION.CONTINUOUS)
                set_columns(back, 2)
            else:
                add_figure(document, node, column_width)
        elif node.tag == "table":
            add_table(document, node, column_width)

    out = HERE / "report.docx"
    document.save(out)
    print("wrote", out, out.stat().st_size // 1024, "KB")
    print("tables", len(document.tables), "| pictures", len(document.inline_shapes),
          "| paragraphs", len(document.paragraphs), "| sections", len(document.sections))


if __name__ == "__main__":
    main()
