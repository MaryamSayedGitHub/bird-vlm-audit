import os, sys, datetime
import pandas as pd
from PIL import Image as PILImage
from xml.sax.saxutils import escape
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Preformatted,
                                Table, TableStyle, PageBreak, Image, KeepTogether)

STEPS_FILE = "report/steps.md"
OUT_FILE = "report/progress_report.pdf"
IMG_DIR = "data/images"
N_PAIRS = int(sys.argv[1]) if len(sys.argv) > 1 else 12

styles = getSampleStyleSheet()
H1 = styles["Title"]
H2 = ParagraphStyle("H2", parent=styles["Heading2"], spaceBefore=14, spaceAfter=6)
BODY = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=10, leading=14)
LI = ParagraphStyle("LI", parent=BODY, leftIndent=14, bulletIndent=4)
CODE = ParagraphStyle("Code", fontName="Courier", fontSize=7.5, leading=9.5,
                      backColor=colors.whitesmoke, borderPadding=4,
                      leftIndent=4, spaceBefore=4, spaceAfter=8)
CAP = ParagraphStyle("Cap", parent=BODY, fontSize=8, leading=10)
CELL = ParagraphStyle("Cell", parent=BODY, fontSize=7, leading=8.5)


def csv_table(path):
    df = pd.read_csv(path)
    f = lambda x: f"{x:.3f}" if isinstance(x, float) else str(x)  # noqa: E731
    rows = [[Paragraph(escape(clean(str(c))), CELL) for c in df.columns]]
    rows += [[Paragraph(escape(clean(f(x))), CELL) for x in r] for r in df.itertuples(index=False)]
    t = Table(rows, colWidths=[17.4 * cm / len(df.columns)] * len(df.columns), repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                           ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t

def clean(s):
    # Built-in PDF fonts only cover Latin-1; replace anything else instead of printing garbage
    return s.encode("latin-1", "replace").decode("latin-1")


def wrap_code(s, width=95):
    out = []
    for ln in s.splitlines():
        while len(ln) > width:
            out.append(ln[:width])
            ln = "    " + ln[width:]
        out.append(ln)
    return "\n".join(out)


def parse(text):
    """Markdown-lite: '# ' title, '## ' heading, '- ' bullet, ``` code blocks, blank line = new paragraph."""
    blocks, para, code, in_code = [], [], [], False

    def flush():
        if para:
            blocks.append(("p", " ".join(para)))
            para.clear()

    for line in text.splitlines():
        if line.strip().startswith("```"):
            if in_code:
                blocks.append(("code", "\n".join(code)))
                code.clear()
                in_code = False
            else:
                flush()
                in_code = True
            continue
        if in_code:
            code.append(line)
        elif line.startswith("@figure ") or line.startswith("@table "):
            flush(); blocks.append((line.split()[0][1:], line.split(" ", 1)[1].strip()))
        elif line.startswith("## "):
            flush(); blocks.append(("h2", line[3:]))
        elif line.startswith("# "):
            flush(); blocks.append(("h1", line[2:]))
        elif line.startswith("- "):
            flush(); blocks.append(("li", line[2:]))
        elif not line.strip():
            flush()
        else:
            para.append(line.strip())
    flush()
    return blocks


def find_img(image_id):
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        p = os.path.join(IMG_DIR, image_id + ext)
        if os.path.exists(p):
            return p
    return None


def fit(path, max_w=8.2 * cm, max_h=6.5 * cm):
    w, h = PILImage.open(path).size
    s = min(max_w / w, max_h / h)
    return Image(path, width=w * s, height=h * s)


def steps_story():
    story = []
    with open(STEPS_FILE, encoding="utf-8") as f:
        for kind, txt in parse(f.read()):
            if kind == "h1":
                story.append(Paragraph(escape(clean(txt)), H1))
            elif kind == "h2":
                story.append(Paragraph(escape(clean(txt)), H2))
            elif kind == "p":
                story.append(Paragraph(escape(clean(txt)), BODY))
                story.append(Spacer(1, 4))
            elif kind == "li":
                story.append(Paragraph(escape(clean(txt)), LI, bulletText="\u2022"))
            elif kind in ("figure", "table"):
                path, _, cap = txt.partition("|")
                path = path.strip()
                if not os.path.exists(path):
                    story.append(Paragraph("[missing: %s]" % escape(path), CAP))
                    continue
                item = fit(path, 17 * cm, 9 * cm) if kind == "figure" else csv_table(path)
                story.append(KeepTogether([item, Paragraph(escape(clean(cap.strip())), CAP), Spacer(1, 8)]))
            elif kind == "code":
                story.append(Preformatted(clean(wrap_code(txt)), CODE))
    return story


def md5_groups_story():
    if not os.path.exists("md5_groups.csv"):
        return []
    d = pd.read_csv("md5_groups.csv")
    rows = [["image_id", "split", "species", "observer", "md5 (first 8)"]]
    for r in d.itertuples():
        rows.append([r.image_id, r.split, r.species, str(r.observer_id), r.md5[:8]])
    t = Table(rows, repeatRows=1)
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 7.5),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                           ("GRID", (0, 0), (-1, -1), 0.25, colors.grey)]))
    return [PageBreak(), Paragraph("Appendix A: exact-duplicate groups (same MD5)", H2),
            Paragraph("Rows with the same md5 prefix are the same file byte for byte.", BODY),
            Spacer(1, 6), t]


def pairs_story():
    if not os.path.exists("near_dups.csv"):
        return []
    meta = pd.read_csv("data/metadata.csv").set_index("image_id")
    d = (pd.read_csv("near_dups.csv")
         .sort_values(["hamming", "val_id"])
         .drop_duplicates("val_id")
         .head(N_PAIRS))
    story = [PageBreak(),
             Paragraph("Appendix B: closest val/train pairs (dHash)", H2),
             Paragraph("Left = val image, right = train image. hamming = number of differing bits out of 64. "
                       "A matching hash does not prove the images are the same: judge each pair by eye.", BODY),
             Spacer(1, 8)]
    for r in d.itertuples():
        a, b = find_img(r.val_id), find_img(r.train_id)
        if not a or not b:
            continue
        cap = Paragraph(
            "val: <b>%s</b> (%s) | train: <b>%s</b> (%s) | hamming=%d | same_obs=%s | same_species=%s"
            % (r.val_id, escape(meta.loc[r.val_id, "species"]),
               r.train_id, escape(meta.loc[r.train_id, "species"]),
               r.hamming, r.same_obs, r.same_species), CAP)
        t = Table([[fit(a), fit(b)]], colWidths=[8.7 * cm, 8.7 * cm])
        t.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("BOX", (0, 0), (-1, -1), 0.25, colors.grey)]))
        story.append(KeepTogether([cap, Spacer(1, 3), t, Spacer(1, 10)]))
    return story


def main():
    os.makedirs("report", exist_ok=True)
    story = steps_story()
    story.append(Spacer(1, 10))
    story.append(Paragraph("Generated: " + datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), CAP))
    story += md5_groups_story()
    story += pairs_story()
    SimpleDocTemplate(OUT_FILE, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                      topMargin=1.8 * cm, bottomMargin=1.8 * cm).build(story)
    print("wrote", OUT_FILE)


main()