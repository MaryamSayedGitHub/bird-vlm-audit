# Build docs/final/final_report.pdf from docs/final/final_report.md. CPU only.
#
#   .venv\Scripts\python.exe v3\17_build_report.py

import pathlib
import re

import matplotlib
from PIL import Image as PILImage
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import CondPageBreak, Image, KeepTogether, ListFlowable, ListItem, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "final" / "final_report.md"
PDF = SRC.with_suffix(".pdf")
MAX_PAGES = 8

fonts = pathlib.Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for name, file in (("Body", "DejaVuSans"), ("Body-Bold", "DejaVuSans-Bold"), ("Mono", "DejaVuSansMono")):
    pdfmetrics.registerFont(TTFont(name, fonts / f"{file}.ttf"))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body", boldItalic="Body-Bold")

INK, LINE, HEAD = colors.HexColor("#1b2a38"), colors.HexColor("#c5ced6"), colors.HexColor("#e9eef2")
body = ParagraphStyle("body", fontName="Body", fontSize=8.8, leading=12.4, spaceAfter=5, textColor=colors.HexColor("#1d1d1f"))
cell = ParagraphStyle("cell", parent=body, fontSize=7.6, leading=10, spaceAfter=0)
caption = ParagraphStyle("caption", parent=body, fontSize=7.6, leading=10, spaceBefore=2, spaceAfter=7)
code = ParagraphStyle("code", fontName="Mono", fontSize=7.4, leading=10, backColor=HEAD, borderPadding=4, spaceBefore=5, spaceAfter=10)
h1 = ParagraphStyle("h1", fontName="Body-Bold", fontSize=14.5, leading=19, textColor=INK, spaceAfter=4)
h2 = ParagraphStyle("h2", fontName="Body-Bold", fontSize=11.5, leading=15, textColor=INK, spaceBefore=9, spaceAfter=4, keepWithNext=1)
WIDTH = A4[0] - 36 * mm


def inline(s):
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = re.sub(r"`([^`]+)`", r'<font name="Mono" size="-0.6">\1</font>', s)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)


def table(rows):
    data = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows if not re.fullmatch(r"[\s|:-]+", r)]
    n = len(data[0])
    assert all(len(r) == n for r in data), data[0]
    # column width follows the text: longest word as a floor, total length as the weight
    need = [max(max(pdfmetrics.stringWidth(w, "Body-Bold", 7.6) for w in re.sub(r"[`*]", "", r[k]).split() or [""]) for r in data) + 10 for k in range(n)]
    weight = [max(len(r[k]) for r in data) ** 0.8 for k in range(n)]
    spare = max(0, WIDTH - sum(need))
    widths = [need[k] + spare * weight[k] / sum(weight) for k in range(n)]
    widths = [w * WIDTH / sum(widths) for w in widths]
    cells = [[Paragraph(f"<b>{inline(c)}</b>" if i == 0 else inline(c), cell) for c in r] for i, r in enumerate(data)]
    t = Table(cells, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), HEAD), ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                           ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    return [KeepTogether(t) if len(data) <= 6 else t, Spacer(1, 7)]


def figure(text, path):
    path = (SRC.parent / path).resolve()
    w, h = PILImage.open(path).size
    width = WIDTH
    return KeepTogether([Image(str(path), width=width, height=width * h / w), Paragraph(inline(text), caption)])


def story(text):
    out, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        s = lines[i]
        if not s.strip():
            i += 1
        elif s.startswith("```"):
            j = next(k for k in range(i + 1, len(lines)) if lines[k].startswith("```"))
            out.append(Preformatted("\n".join(lines[i + 1:j]), code))
            i = j + 1
        elif s.startswith("#"):
            out.append(CondPageBreak(60 * mm))  # no heading alone at the bottom of a page
            out.append(Paragraph(inline(s.lstrip("# ")), h1 if s.startswith("# ") else h2))
            i += 1
        elif s.startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            out += table(lines[i:j])
            i = j
        elif m := re.match(r"!\[(.*)\]\((.*)\)", s):
            out.append(figure(*m.groups()))
            i += 1
        elif s.startswith("- "):
            j = i
            while j < len(lines) and lines[j].startswith("- "):
                j += 1
            out.append(ListFlowable([ListItem(Paragraph(inline(x[2:]), body), leftIndent=12) for x in lines[i:j]],
                                    bulletType="bullet", bulletFontSize=6, bulletOffsetY=-2, leftIndent=12))
            i = j
        else:
            if re.fullmatch(r"\*\*[^*]+\*\*", s):  # a bold line that introduces a list
                out.append(CondPageBreak(30 * mm))
            out.append(Paragraph(inline(s), body))
            i += 1
    return out


def footer(canvas, doc):
    canvas.setFont("Body", 7)
    canvas.setFillColor(colors.HexColor("#6b7680"))
    canvas.drawString(18 * mm, 9 * mm, "CVCY-VLM4 final report")
    canvas.drawRightString(A4[0] - 18 * mm, 9 * mm, str(doc.page))


doc = SimpleDocTemplate(str(PDF), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm, bottomMargin=16 * mm,
                        title="CVCY-VLM4 final report", author="Maryam Sayed")
doc.build(story(SRC.read_text(encoding="utf-8")), onFirstPage=footer, onLaterPages=footer)
pages = len(PdfReader(PDF).pages)
print(f"{PDF.relative_to(ROOT)}: {pages} pages (limit {MAX_PAGES})")
if pages > MAX_PAGES:
    raise SystemExit("the report is too long")
