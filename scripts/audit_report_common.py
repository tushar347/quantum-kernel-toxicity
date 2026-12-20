"""Shared style set, table helpers and diagram primitives for the audit PDFs.

The styles here are the ones ``scripts/generate_overall_progress_pdf.py``
already uses, so a report built with this module sits in the same visual
family as the existing progress report rather than introducing a second look.
Nothing in this module reads the repository; it only renders what the caller
passes in.
"""

from __future__ import annotations

from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch, mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

NAVY = colors.HexColor("#20364F")
TEAL = colors.HexColor("#287C78")
GREY = colors.HexColor("#647180")
LIGHT = colors.HexColor("#EAF0F4")
PALE = colors.HexColor("#F5F7F9")
DARK = colors.HexColor("#26323D")
BORDER = colors.HexColor("#D5DEE6")
AMBER = colors.HexColor("#B06A1E")
ROSE = colors.HexColor("#8E3B46")

styles = getSampleStyleSheet()

styles.add(ParagraphStyle(
    name="ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold",
    fontSize=27, leading=33, textColor=NAVY, alignment=TA_LEFT, spaceAfter=15,
))
styles.add(ParagraphStyle(
    name="SubtitleCustom", parent=styles["Normal"], fontName="Helvetica",
    fontSize=13, leading=19, textColor=TEAL, spaceAfter=15,
))
styles.add(ParagraphStyle(
    name="SectionCustom", parent=styles["Heading1"], fontName="Helvetica-Bold",
    fontSize=16, leading=20, textColor=NAVY, spaceBefore=15, spaceAfter=9,
    keepWithNext=True,
))
styles.add(ParagraphStyle(
    name="SubsectionCustom", parent=styles["Heading2"], fontName="Helvetica-Bold",
    fontSize=11.5, leading=15, textColor=TEAL, spaceBefore=10, spaceAfter=5,
    keepWithNext=True,
))
styles.add(ParagraphStyle(
    name="MinorCustom", parent=styles["Heading3"], fontName="Helvetica-Bold",
    fontSize=9.6, leading=13, textColor=NAVY, spaceBefore=7, spaceAfter=3,
    keepWithNext=True,
))
styles.add(ParagraphStyle(
    name="BodyCustom", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=9.3, leading=14, textColor=DARK, spaceAfter=7,
))
styles.add(ParagraphStyle(
    name="SmallCustom", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=7.4, leading=10, textColor=DARK,
))
styles.add(ParagraphStyle(
    name="TinyCustom", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=6.6, leading=8.6, textColor=DARK,
))
styles.add(ParagraphStyle(
    name="CodeCustom", parent=styles["Code"], fontName="Courier",
    fontSize=6.5, leading=8.2, textColor=DARK, backColor=PALE,
    borderPadding=7, spaceBefore=4, spaceAfter=9, leftIndent=0,
))
styles.add(ParagraphStyle(
    name="CaptionCustom", parent=styles["Normal"], fontName="Helvetica-Oblique",
    fontSize=8, leading=11, textColor=GREY, alignment=TA_CENTER,
    spaceBefore=4, spaceAfter=12,
))
styles.add(ParagraphStyle(
    name="NoteCustom", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=9, leading=13, textColor=NAVY, backColor=LIGHT,
    borderPadding=8, spaceBefore=5, spaceAfter=10,
))
styles.add(ParagraphStyle(
    name="WarnCustom", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=9, leading=13, textColor=ROSE, backColor=colors.HexColor("#FBF1F2"),
    borderPadding=8, spaceBefore=5, spaceAfter=10,
))
styles.add(ParagraphStyle(
    name="BoxCell", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=7.2, leading=9, textColor=DARK, alignment=TA_CENTER,
))
styles.add(ParagraphStyle(
    name="BoxCellHead", parent=styles["BodyText"], fontName="Helvetica-Bold",
    fontSize=7.4, leading=9.4, textColor=colors.white, alignment=TA_CENTER,
))
styles.add(ParagraphStyle(
    name="ArrowCell", parent=styles["BodyText"], fontName="Helvetica-Bold",
    fontSize=9, leading=9, textColor=TEAL, alignment=TA_CENTER,
))


# ---------------------------------------------------------------------------
# text helpers
# ---------------------------------------------------------------------------


def para(text, style="BodyCustom"):
    return Paragraph(escape(str(text)), styles[style])


def rich(text, style="BodyCustom"):
    """Paragraph whose text may already contain reportlab inline markup."""
    return Paragraph(str(text), styles[style])


def heading(text, level=1):
    if level == 1:
        name = "SectionCustom"
    elif level == 2:
        name = "SubsectionCustom"
    else:
        name = "MinorCustom"
    return Paragraph(escape(str(text)), styles[name])


def bullet(text):
    return Paragraph("&bull;&nbsp;&nbsp;" + escape(str(text)), styles["BodyCustom"])


def numbered(index, text):
    return Paragraph(
        f"<b>{escape(str(index))}.</b>&nbsp;&nbsp;" + escape(str(text)),
        styles["BodyCustom"],
    )


def note(title, body):
    return Paragraph(
        "<b>" + escape(title) + "</b><br/>" + escape(body), styles["NoteCustom"]
    )


def warn(title, body):
    return Paragraph(
        "<b>" + escape(title) + "</b><br/>" + escape(body), styles["WarnCustom"]
    )


def caption(text):
    return para(text, "CaptionCustom")


def code_block(text, style="CodeCustom"):
    """Monospace block. Newlines become line breaks; markup is escaped."""
    body = escape(str(text)).replace("\n", "<br/>")
    return Paragraph(body, styles[style])


def table(headers, rows, widths=None, font="SmallCustom", align=None):
    """The house table: navy header row, alternating pale rows, hairline grid."""
    head_style = "TinyCustom" if font == "TinyCustom" else "SmallCustom"
    data = [
        [
            Paragraph("<b>" + escape(str(x)) + "</b>", styles[head_style])
            for x in headers
        ]
    ]
    for row in rows:
        data.append(
            [Paragraph(escape(str(x)), styles[font]) for x in row]
        )

    frame = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    commands = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    if align:
        for column, value in align.items():
            commands.append(("ALIGN", (column, 1), (column, -1), value))
    frame.setStyle(TableStyle(commands))
    return frame


def kv_table(pairs, widths=(1.75 * inch, 4.7 * inch)):
    """Two-column label/value table with no header row."""
    data = [
        [
            Paragraph("<b>" + escape(str(k)) + "</b>", styles["SmallCustom"]),
            Paragraph(escape(str(v)), styles["SmallCustom"]),
        ]
        for k, v in pairs
    ]
    frame = Table(data, colWidths=list(widths), hAlign="LEFT")
    frame.setStyle(TableStyle([
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, PALE]),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return frame


# ---------------------------------------------------------------------------
# diagram primitives
# ---------------------------------------------------------------------------


def _box(text, fill, head=False, width=None):
    style = "BoxCellHead" if head else "BoxCell"
    return Paragraph(escape(str(text)), styles[style])


def flow_vertical(steps, width=6.4 * inch, fills=None, note_column=None):
    """A top-to-bottom flowchart drawn as a one-column table.

    ``steps`` is a list of strings, or of ``(label, detail)`` pairs where the
    label is rendered as the box heading. ``fills`` optionally colours boxes.
    """
    rows = []
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    for index, step in enumerate(steps):
        if isinstance(step, tuple):
            label, detail = step
            cell = Paragraph(
                "<b>" + escape(str(label)) + "</b><br/>" + escape(str(detail)),
                styles["BoxCell"],
            )
        else:
            cell = Paragraph(escape(str(step)), styles["BoxCell"])
        rows.append([cell])
        row_index = len(rows) - 1
        fill = (fills or {}).get(index, LIGHT)
        commands.append(("BACKGROUND", (0, row_index), (0, row_index), fill))
        commands.append(("BOX", (0, row_index), (0, row_index), 0.5, BORDER))
        if index < len(steps) - 1:
            rows.append([Paragraph("&#9660;", styles["ArrowCell"])])
            arrow_row = len(rows) - 1
            commands.append(("TOPPADDING", (0, arrow_row), (0, arrow_row), 0))
            commands.append(("BOTTOMPADDING", (0, arrow_row), (0, arrow_row), 0))

    frame = Table(rows, colWidths=[width], hAlign="LEFT")
    frame.setStyle(TableStyle(commands))
    return frame


def flow_horizontal(stages, width=6.4 * inch, head_fill=NAVY):
    """A left-to-right flowchart: heading box, arrow, heading box, ...

    ``stages`` is a list of ``(heading, detail)`` pairs. Each stage becomes a
    two-row cell (heading over detail) with an arrow column between stages.
    """
    head_row = []
    detail_row = []
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    widths = []
    n = len(stages)
    arrow_w = 0.22 * inch
    box_w = (width - arrow_w * (n - 1)) / n
    for index, (head, detail) in enumerate(stages):
        column = index * 2
        head_row.append(Paragraph(escape(str(head)), styles["BoxCellHead"]))
        detail_row.append(Paragraph(escape(str(detail)), styles["BoxCell"]))
        widths.append(box_w)
        commands.append(("BACKGROUND", (column, 0), (column, 0), head_fill))
        commands.append(("BACKGROUND", (column, 1), (column, 1), LIGHT))
        commands.append(("BOX", (column, 0), (column, 1), 0.5, BORDER))
        if index < n - 1:
            head_row.append(Paragraph("&#9654;", styles["ArrowCell"]))
            detail_row.append(Paragraph("", styles["BoxCell"]))
            widths.append(arrow_w)
            commands.append(("SPAN", (column + 1, 0), (column + 1, 1)))

    frame = Table([head_row, detail_row], colWidths=widths, hAlign="LEFT")
    frame.setStyle(TableStyle(commands))
    return frame


def strip_diagram(cells, width=6.4 * inch, fills=None, labels=None):
    """A single-row strip of cells, used for column-selection pictures."""
    n = len(cells)
    widths = [width / n] * n
    data = [[Paragraph(escape(str(c)), styles["TinyCustom"]) for c in cells]]
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    for index, fill in (fills or {}).items():
        commands.append(("BACKGROUND", (index, 0), (index, 0), fill))
    frame = Table(data, colWidths=widths, hAlign="LEFT")
    frame.setStyle(TableStyle(commands))
    if labels:
        return KeepTogether([frame, Spacer(1, 3), caption(labels)])
    return frame


def bar_chart(values, labels, width=6.2 * inch, height=1.7 * inch,
              bar_color=TEAL, maximum=None, value_format="{:.3f}"):
    """A small horizontal bar chart for explained-variance style figures."""
    top = maximum if maximum is not None else max(values) or 1.0
    drawing = Drawing(width, height)
    label_width = 1.55 * inch
    value_width = 0.62 * inch
    track = width - label_width - value_width
    row_height = height / max(len(values), 1)
    bar_height = min(row_height * 0.55, 16)

    for index, (value, label) in enumerate(zip(values, labels)):
        y = height - (index + 1) * row_height + (row_height - bar_height) / 2
        drawing.add(String(
            label_width - 6, y + bar_height / 2 - 3, str(label),
            fontName="Helvetica", fontSize=7, fillColor=DARK, textAnchor="end",
        ))
        drawing.add(Rect(
            label_width, y, track, bar_height,
            fillColor=colors.HexColor("#EEF2F5"), strokeColor=None,
        ))
        drawing.add(Rect(
            label_width, y, max(track * (float(value) / top), 0.6), bar_height,
            fillColor=bar_color, strokeColor=None,
        ))
        drawing.add(String(
            label_width + track + 6, y + bar_height / 2 - 3,
            value_format.format(float(value)),
            fontName="Helvetica", fontSize=7, fillColor=DARK, textAnchor="start",
        ))
    return drawing


def image_flowable(path, max_w=6.5 * inch, max_h=4.2 * inch):
    reader = ImageReader(str(path))
    iw, ih = reader.getSize()
    scale = min(max_w / iw, max_h / ih)
    return Image(str(path), width=iw * scale, height=ih * scale)


def page_footer(canvas, doc, left_text="Quantum Kernel Toxicity | Model inputs, prediction flow and repository audit"):
    canvas.saveState()
    w, h = A4
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(18 * mm, 15 * mm, w - 18 * mm, 15 * mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(GREY)
    canvas.drawString(18 * mm, 10 * mm, left_text)
    canvas.drawRightString(w - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()
