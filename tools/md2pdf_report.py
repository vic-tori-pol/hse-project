"""Markdown -> PDF для отчёта курса: Times New Roman 12, текст по ширине, жирные заголовки,
подписи «Рисунок N - ...» и «Таблица N - ...».

Использование:
    python tools/md2pdf_report.py отчёт.md docs/Отчёт.pdf
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak,
                                Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

SRC, OUT = sys.argv[1], sys.argv[2]

F = "/System/Library/Fonts/Supplemental/"
pdfmetrics.registerFont(TTFont("TNR", F + "Times New Roman.ttf"))
pdfmetrics.registerFont(TTFont("TNR-B", F + "Times New Roman Bold.ttf"))
pdfmetrics.registerFont(TTFont("TNR-I", F + "Times New Roman Italic.ttf"))
pdfmetrics.registerFont(TTFont("TNR-BI", F + "Times New Roman Bold Italic.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily  # noqa: E402

registerFontFamily("TNR", normal="TNR", bold="TNR-B", italic="TNR-I", boldItalic="TNR-BI")

GREY = colors.HexColor("#555555")
RULE = colors.HexColor("#999999")
HEAD_BG = colors.HexColor("#EFEFEF")
GRID = colors.HexColor("#BBBBBB")

body = ParagraphStyle("body", fontName="TNR", fontSize=12, leading=14.8, alignment=TA_JUSTIFY,
                      spaceAfter=4)
body_first = ParagraphStyle("body_first", parent=body, alignment=0)
cell = ParagraphStyle("cell", parent=body, fontSize=10.5, leading=12.5, spaceAfter=0,
                      alignment=0)
cell_h = ParagraphStyle("cellh", parent=cell, fontName="TNR-B")
title = ParagraphStyle("title", parent=body, fontName="TNR-B", fontSize=16, leading=20,
                       alignment=TA_CENTER, spaceAfter=10)
subtitle = ParagraphStyle("sub", parent=body, fontSize=12, alignment=TA_CENTER, spaceAfter=6)
h1 = ParagraphStyle("h1", parent=body, fontName="TNR-B", fontSize=14, leading=17,
                     spaceBefore=14, spaceAfter=6, keepWithNext=1, alignment=0)
h2 = ParagraphStyle("h2", parent=body, fontName="TNR-B", fontSize=12, leading=15,
                     spaceBefore=10, spaceAfter=4, keepWithNext=1, alignment=0)
caption = ParagraphStyle("cap", parent=body, fontSize=11, leading=14, alignment=TA_CENTER,
                          spaceBefore=3, spaceAfter=8)
item = ParagraphStyle("item", parent=body, spaceAfter=2)
toc_note = ParagraphStyle("tocnote", parent=body, fontSize=12, spaceAfter=3)

W = A4[0] - 2 * 20 * mm


def inline(s: str) -> str:
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![\w*])\*([^*]+?)\*(?![\w*])", r"<i>\1</i>", s)
    s = re.sub(r"`([^`]+)`", r"<font name='TNR'>\1</font>", s)
    return s


def make_table(rows):
    ncol = len(rows[0])
    lens = [max(len(re.sub(r"[*`]", "", r[c])) if c < len(r) else 0 for r in rows) for c in range(ncol)]
    lens = [min(max(l, 10), 60) for l in lens]
    widths = [W * l / sum(lens) for l in lens]
    size = cell.fontSize
    min_w = [max([pdfmetrics.stringWidth(w, "TNR-B", size) for r in rows if c < len(r)
                  for w in (re.sub(r"[*`]", "", r[c]).split() or [""])] or [0]) + 10 for c in range(ncol)]
    for c in range(ncol):
        if widths[c] < min_w[c]:
            need = min_w[c] - widths[c]
            widths[c] = min_w[c]
            others = [k for k in range(ncol) if k != c and widths[k] > min_w[k]]
            spare = sum(widths[k] - min_w[k] for k in others) or 1
            for k in others:
                widths[k] -= need * (widths[k] - min_w[k]) / spare
    data = [[Paragraph(inline(c), cell_h if i == 0 else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="CENTER")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HEAD_BG),
        ("GRID", (0, 0), (-1, -1), 0.4, GRID),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return [t, Spacer(1, 6)]


def make_list(items, ordered):
    flow = []
    for text, sub in items:
        parts = [Paragraph(inline(text), item)]
        if sub:
            parts.append(make_list([(s, []) for s in sub], False))
        flow.append(ListItem(parts, leftIndent=14))
    kw = dict(bulletFontName="TNR", bulletFontSize=11, leftIndent=16, spaceBefore=0,
              fontName="TNR", fontSize=12, leading=15.5)
    if ordered:
        return ListFlowable(flow, bulletType="1", bulletFormat="%s.", **kw)
    return ListFlowable(flow, bulletType="bullet", start="•", **kw)


def add_image(story, path: str, desc: str, fig_no: int):
    p = Path(path)
    if not p.exists():
        story.append(Paragraph(f"[изображение отсутствует: {path}]", body))
        return
    from PIL import Image as PILImage
    with PILImage.open(p) as im:
        iw, ih = im.size
    max_w, max_h = W, 190 * mm
    scale = min(max_w / iw, max_h / ih)
    w, h = iw * scale, ih * scale
    story.append(KeepTogether([Image(str(p), width=w, height=h),
                                Paragraph(f"Рисунок {fig_no} - {inline(desc)}", caption)]))


def build():
    lines = Path(SRC).read_text(encoding="utf-8").splitlines()
    story: list = []
    i = 0
    fig_no = 0
    tbl_no = 0
    first = True
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s:
            i += 1
            continue
        if s == "---":
            story.append(Spacer(1, 6))
            i += 1
            continue
        if s == "<!-- pagebreak -->":
            story.append(PageBreak())
            i += 1
            continue
        if s.startswith("<!-- table:"):
            tbl_no += 1
            desc = s.replace("<!-- table:", "").replace("-->", "").strip()
            story.append(Paragraph(f"Таблица {tbl_no} - {inline(desc)}", h2))
            i += 1
            continue
        if s.startswith("<!-- fig:"):
            pass
        if s.startswith("!["):
            m = re.match(r"!\[(.*?)\]\((.*?)\)", s)
            if m:
                desc, path = m.group(1), m.group(2)
                fig_no += 1
                add_image(story, path, desc, fig_no)
                i += 1
                continue
        if s.startswith("# "):
            story.append(Paragraph(inline(s[2:]), title if first else h1))
            first = False
            i += 1
            continue
        if s.startswith("## "):
            story.append(Paragraph(inline(s[3:]), h1))
            i += 1
            continue
        if s.startswith("### "):
            story.append(Paragraph(inline(s[4:]), h2))
            i += 1
            continue
        if s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                r = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in r):
                    rows.append(r)
                i += 1
            story += make_table(rows)
            continue
        if re.match(r"^(- |\d+\. )", s):
            ordered = bool(re.match(r"^\d+\. ", s))
            items = []
            while i < len(lines) and lines[i].strip():
                l2 = lines[i]
                if re.match(r"^\s{2,}- ", l2):
                    items[-1][1].append(l2.strip()[2:])
                elif re.match(r"^(- |\d+\. )", l2.strip()):
                    items.append((re.sub(r"^(- |\d+\. )", "", l2.strip()), []))
                else:
                    break
                i += 1
            story += [make_list(items, ordered), Spacer(1, 5)]
            continue
        para = [s]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(
                r"^(#|\||!\[|- |\d+\. |---|<!-- )", lines[i].strip()):
            para.append(lines[i].strip())
            i += 1
        story.append(Paragraph(inline(" ".join(para)), body))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("TNR", 10)
        canvas.setFillColor(GREY)
        canvas.drawRightString(A4[0] - 20 * mm, 12 * mm, str(doc.page))
        canvas.restoreState()

    SimpleDocTemplate(OUT, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                      topMargin=18 * mm, bottomMargin=18 * mm,
                      title="Выявление поддельных фотографий документов",
                      author="НИУ ВШЭ").build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"ok: {OUT}")


if __name__ == "__main__":
    build()
