"""Build the Gomlai flood digital-twin project report as a Word document."""

from __future__ import annotations

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

OUT = r"e:\projects\SEC-Project\Real-Time Digital Twin for Flood Monitoring, Prediction and Assessment — Project Report.docx"

TEAL = RGBColor(0x0E, 0x6B, 0x6B)
INK = RGBColor(0x1C, 0x2B, 0x24)
MUTED = RGBColor(0x52, 0x61, 0x58)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ROW = "F4F7F5"
HEADER = "0E6B6B"
RULE = "D5E0DA"


def set_run_font(run, name="Calibri", size=12, bold=False, italic=False, color=INK):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color


def shade_cell(cell, hex_color):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    shd.set(qn("w:val"), "clear")
    tcPr.append(shd)


def set_cell_border(cell, color="D5E0DA"):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)
        tcBorders.append(element)
    tcPr.append(tcBorders)


def set_cell_margins(cell, top=40, bottom=40, left=80, right=80):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for name, value in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        node = OxmlElement(f"w:{name}")
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def prevent_row_split(row):
    tr = row._tr
    trPr = tr.get_or_add_trPr()
    cant = OxmlElement("w:cantSplit")
    trPr.append(cant)


def add_page_number(paragraph):
    run_1 = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run_1._r.append(fld_begin)
    run_1._r.append(instr)
    run_1._r.append(fld_end)
    set_run_font(run_1, size=9, color=MUTED)


def para(doc, text, size=12, bold=False, italic=False, color=INK, align="left", space_before=0, space_after=8, first_line=0):
    p = doc.add_paragraph()
    p.alignment = {
        "left": WD_ALIGN_PARAGRAPH.LEFT,
        "center": WD_ALIGN_PARAGRAPH.CENTER,
        "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
        "right": WD_ALIGN_PARAGRAPH.RIGHT,
    }[align]
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if first_line:
        p.paragraph_format.first_line_indent = Cm(first_line)
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold, italic=italic, color=color)
    return p


def body(doc, text):
    return para(doc, text, size=12, align="justify", space_after=8)


def bullet(doc, text, level=0):
    p = doc.add_paragraph(style="List Bullet")
    p.clear()
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.12
    p.paragraph_format.left_indent = Cm(1.25 + 0.5 * level)
    run = p.add_run(text)
    set_run_font(run, size=12)
    return p


def caption(doc, text):
    return para(doc, text, size=10, italic=True, color=MUTED, space_before=10, space_after=4)


def figure(doc, path, width=16.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run()
    run.add_picture(path, width=Cm(width))
    return p


def add_table(doc, headers, rows, widths, size=10):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_ALIGN_PARAGRAPH.CENTER
    table.autofit = False
    for cell, text, width in zip(table.rows[0].cells, headers, widths):
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(text)
        set_run_font(run, size=size, bold=True, color=WHITE)
        shade_cell(cell, HEADER)
        set_cell_border(cell, HEADER)
        set_cell_margins(cell)
        cell.width = Cm(width)
    for r_index, row in enumerate(rows):
        for cell, text, width in zip(table.rows[r_index + 1].cells, row, widths):
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(str(text))
            set_run_font(run, size=size, color=INK)
            if r_index % 2 == 1:
                shade_cell(cell, ROW)
            set_cell_border(cell, "E4EBE6")
            set_cell_margins(cell)
            cell.width = Cm(width)
        prevent_row_split(table.rows[r_index + 1])
    prevent_row_split(table.rows[0])
    tbl = table._tbl
    tblPr = tbl.tblPr if tbl.tblPr is not None else OxmlElement("w:tblPr")
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), "E4EBE6")
        borders.append(element)
    tblPr.append(borders)
    return table


def h1(doc, text):
    p = doc.add_heading(text, level=1)
    for run in p.runs:
        set_run_font(run, size=16, bold=True, color=TEAL)
    p.paragraph_format.space_before = Pt(16)
    p.paragraph_format.space_after = Pt(6)
    return p


def h2(doc, text):
    p = doc.add_heading(text, level=2)
    for run in p.runs:
        set_run_font(run, size=13, bold=True, color=TEAL)
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)
    return p


def h3(doc, text):
    p = doc.add_heading(text, level=3)
    for run in p.runs:
        set_run_font(run, size=12, bold=True, color=INK)
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(2)
    return p


def build():
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    section.different_first_page_header_footer = True
    section.header_distance = Cm(0.8)
    section.footer_distance = Cm(0.6)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(12)
    normal.font.color.rgb = INK
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    normal.paragraph_format.line_spacing = 1.15

    header = section.header
    header.is_linked_to_previous = False
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = hp.add_run("Gomlai flood digital twin  ·  project report")
    set_run_font(run, size=9, color=MUTED)

    footer = section.footer
    footer.is_linked_to_previous = False
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    left = fp.add_run("Brahmani River, gauge 7007    ")
    set_run_font(left, size=9, color=MUTED)
    add_page_number(fp)

    core = doc.core_properties
    core.title = "Real-Time Digital Twin for Flood Monitoring, Prediction and Assessment"
    core.subject = "Gomlai gauge on the Brahmani: a 1–3 day flood digital twin"
    core.category = "Project report"
    core.keywords = "flood, digital twin, Gomlai, Brahmani, LSTM, Sentinel-1, CAMELS-IND"

    # Title page
    para(doc, "PROJECT REPORT", size=12, bold=True, color=TEAL, align="center", space_before=36, space_after=10)
    para(
        doc,
        "Real-Time Digital Twin for Flood Monitoring, Prediction and Assessment",
        size=26,
        bold=True,
        color=INK,
        align="center",
        space_before=6,
        space_after=10,
    )
    para(
        doc,
        "A gauge-centred twin of the Brahmani at Gomlai, with a three-day flow forecast, a self-correcting replay, and a Sentinel-1 map of the July 2017 flood.",
        size=13,
        italic=True,
        color=MUTED,
        align="center",
        space_after=18,
    )
    para(doc, "Study gauge", size=11, color=MUTED, align="center", space_after=0)
    para(doc, "Gomlai (CWC 7007), Brahmani River", size=16, bold=True, align="center", space_after=2)
    para(doc, "Brahmani–Baitarani basin, India", size=12, color=MUTED, align="center", space_after=16)
    para(doc, "21.83544° N,  84.94374° E", size=12, align="center", space_after=2)
    para(doc, "Catchment area  21,758 km²", size=12, align="center", space_after=2)
    para(doc, "Training 1980–2013   ·   Validation 2014–2016   ·   Replay 2017–2018", size=12, align="center", space_after=18)
    para(doc, "2 December 2026", size=12, color=MUTED, align="center", space_before=28, space_after=0)

    doc.add_page_break()

    h1(doc, "1.  Abstract")
    body(
        doc,
        "This project builds a digital twin of the Brahmani River at the Gomlai gauge and uses it to replay the floods of 2017 and 2018. Each day the twin reads the last 14 days of rainfall and discharge, forecasts the flow 1, 2 and 3 days ahead, and then shifts that forecast by a fraction of its recent error. The same record is scored against persistence and against an open-loop run that never sees a new gauge reading. A temporal convolutional network, a gated recurrent unit and a ridge regression are trained on the same windows so the twin can be compared with other learners. Sentinel-1 radar over a 25 km radius supplies an independent map of flood water for the July 2017 peak.",
    )
    body(
        doc,
        "On the two test years the twin reaches a Nash–Sutcliffe efficiency of 0.769 one day ahead (root-mean-square error 467 m³/s), against 0.684 for persistence. A temporal CNN is the strongest learner on the same test, at 0.794. The twin warns on 30 of 37 days when the river later crossed the warning level, a hit rate of 0.811, and it gave about 2.4 days of notice. On 27 July 2017 the gauge peaked at 12,999.9 m³/s. The twin had already crossed the warning threshold three days earlier, and on the morning of the peak it forecast 5,270 m³/s. Every model understated that one-day jump. Radar scenes on 30 July and 11 August, after permanent water is removed, map 35.67 km² of flood water around the gauge.",
    )

    h1(doc, "2.  Introduction")
    body(
        doc,
        "A flood forecast is useful when it says two different things at once: whether the river will cross a level that matters, and how large the flow is likely to be. Those two questions come apart on an extreme day. A model can raise a warning and still miss the height of the peak. This project keeps both questions in view for one Central Water Commission gauge, Gomlai, on the Brahmani.",
    )
    body(
        doc,
        "The twin is a software copy of that gauge. It is trained on the historical rainfall and discharge, then stepped through 2017 and 2018 one day at a time. On each day it issues a 1-day, 2-day and 3-day forecast, attaches a likely range, and sets an alert of Normal, Warning or Danger. When the replay reaches the July 2017 flood, the dashboard also draws the Sentinel-1 water mask beside the hydrograph, so the discharge at the gauge and the water on the ground can be read together.",
    )
    body(
        doc,
        "The system is a historical replay with a real-time shape. The forecast for a day uses only information that would have been known on the issue day: the rainfall and flow up to that day, and the errors the twin has already made. It does not look ahead at the flow it is trying to predict. The record available here ends as a usable series in 2018. In this CAMELS-IND extract, Gomlai has almost no observed flow in the 2019 and 2020 monsoons, so the replay stops at 31 December 2018.",
    )

    h1(doc, "3.  Objectives")
    body(doc, "The work is organised around five objectives.")
    bullet(doc, "Clean the Gomlai rainfall and discharge record and hold out 2017–2018 as a test that the model never trains on.")
    bullet(doc, "Forecast discharge 1, 2 and 3 days ahead from a 14-day window of rain, flow and season.")
    bullet(doc, "Run that forecast as a digital twin: read the gauge every day, correct a share of the recent error, and publish a likely range and an alert.")
    bullet(doc, "Compare the twin with persistence, with an open-loop forecast that never sees a new reading, and with ridge regression, a temporal CNN and a GRU.")
    bullet(doc, "Map the July 2017 flood water from Sentinel-1 and show the replay, the hydrograph and the water mask in one dashboard.")

    h1(doc, "4.  Study area")
    body(
        doc,
        "Gomlai is gauge 7007 in the CAMELS-IND set. It sits on the Brahmani in the Brahmani–Baitarani basin, at 21.83544° N and 84.94374° E. The catchment above the gauge covers 21,758 km². The hydrograph is strongly seasonal. Across the 2017–2018 test the median daily flow is only 28.1 m³/s, while the monsoon of 2017 produced a peak of 12,999.9 m³/s on 27 July. A model that looks accurate on a typical day can still be far from the truth on the day that matters, so the test is reported both as a score over every day and as a separate account of that flood.",
    )
    caption(doc, "Table 1.  Gauge used for the twin.")
    add_table(
        doc,
        ["Item", "Value"],
        [
            ["Gauge identifier", "7007 (shapefile 07007)"],
            ["Site name", "Gomlai"],
            ["River", "Brahmani"],
            ["Basin", "Brahmani–Baitarani"],
            ["Latitude, longitude", "21.83544° N, 84.94374° E"],
            ["Catchment area", "21,758 km²"],
            ["Record used", "Daily flow and catchment-mean rainfall"],
        ],
        [6.2, 10.2],
    )

    h1(doc, "5.  Data")
    body(
        doc,
        "All hydrological inputs come from the CAMELS-IND extract stored with the project. Discharge is the observed daily series in streamflow_timeseries/streamflow_observed.csv, column 7007. Rainfall is the catchment-mean daily precipitation, in millimetres per day, from catchment_mean_forcings/07007.csv. The site name, river and basin come from the CAMELS name attributes. Latitude, longitude and area come from the topographic attributes. The catchment outline is the polygon for shape 07007 in the Brahmani–Baitarani catchment shapefile.",
    )
    body(
        doc,
        "The satellite side uses Copernicus Sentinel-1 radiometrically terrain-corrected VV imagery from the Microsoft Planetary Computer, for a 25 km buffer around the gauge. Permanent water is taken from the JRC Global Surface Water occurrence layer. Pixels where water is present more than half the time are treated as the usual river and are removed from the flood mask, so the polygon shows water beyond the permanent channel.",
    )
    caption(doc, "Table 2.  How the record is split. The test years are never used to fit a weight or to choose a setting.")
    add_table(
        doc,
        ["Split", "Dates", "Role"],
        [
            ["Training", "1 January 1980 – 31 December 2013", "Fit the LSTM, GRU, CNN and ridge regression"],
            ["Validation", "1 January 2014 – 31 December 2016", "Early stopping, the ridge penalty, and the correction share"],
            ["Test / replay", "1 January 2017 – 31 December 2018", "Scores, alerts, and the July 2017 flood"],
        ],
        [3.4, 6.6, 6.4],
    )

    h1(doc, "6.  Method")

    h2(doc, "6.1  Cleaning the discharge")
    body(
        doc,
        "Four rules are applied to the raw discharge before any model sees it. Negative values are treated as missing. A one-day spike is removed when it stands far above the surrounding week and both neighbouring days are low: the spike must exceed the larger of eight times the local median and the median plus 4,000 m³/s, and each neighbour must be under a quarter of the spike. A real flood peak is kept, because the days on either side are high as well. Gaps of one, two or three days are filled by a straight line between the last good value and the next one. Gaps longer than three days stay missing, and any 14-day window that still contains a gap is dropped from training.",
    )
    body(
        doc,
        "Rainfall is almost complete. If more than one percent of days were blank the pipeline would stop. The rare blank that remains is set to zero, so a single missing rainfall value does not discard a year. Rolling 3-day and 7-day rainfall sums are computed only when every day in the window is present.",
    )

    h2(doc, "6.2  What the model sees")
    body(
        doc,
        "Each forecast is issued from a window of 14 days. The six inputs on each day are the rainfall of that day, the 3-day rainfall sum, the 7-day rainfall sum, the discharge, and the sine and cosine of the day of year. The seasonal pair uses a period of 366 days, so the model can tell a July day from a January day without being told the year. The first four inputs are standardised with the training mean and standard deviation. The sine and cosine are left as they are, because they already lie between −1 and 1.",
    )
    body(
        doc,
        "The target is the discharge on the next three days, scaled with the same mean and standard deviation as the flow input. Forecasts are converted back to cubic metres per second and clipped at zero. A training example is kept only when the whole 14-day window and the three target days fall inside the split and contain finite values.",
    )

    h2(doc, "6.3  The forecasting models")
    body(
        doc,
        "The twin itself is a long short-term memory network. One LSTM layer with 128 units reads the 14-day sequence, and a linear layer maps the final hidden state to the three lead times. Three further models see the identical windows and are scored in the same way, each day starting from the observed gauge.",
    )
    bullet(doc, "GRU. The same width and the same three-day head, with a gated recurrent unit in place of the LSTM cell.")
    bullet(doc, "Temporal CNN. Two 1-D convolutions, each with 64 channels and a kernel of three days, a ReLU after each, then a mean across the 14 days and a linear head.")
    bullet(doc, "Ridge regression. The 14 × 6 window is flattened to 84 inputs. The penalty is chosen from 0.1, 1, 10, 100, 1,000 and 10,000 by validation error. The selected penalty is 1,000. The bias term is not penalised.")
    body(
        doc,
        "Two reference forecasts do not learn. Persistence copies today’s discharge forward and uses that same number for day 1, day 2 and day 3. The open-loop LSTM starts at the beginning of 2017 and, from then on, writes its own one-day forecast back into the flow history. It never reads a new gauge value. That run shows how far the network can go on rainfall and its own memory alone.",
    )
    caption(doc, "Table 3.  Forecasting models. Each one maps the same 14-day window onto the next three days.")
    add_table(
        doc,
        ["Model", "Structure", "Weights"],
        [
            ["LSTM (the twin)", "One layer, 128 units, then a linear head", "70,019"],
            ["GRU", "One layer, 128 units, then the same head", "52,611"],
            ["Temporal CNN", "Two convolutions, 64 channels, kernel of 3 days, mean, then a linear head", "13,763"],
            ["Ridge regression", "84 inputs, penalty 1,000, bias not penalised", "255"],
        ],
        [3.6, 9.6, 3.2],
    )

    h2(doc, "6.4  Training")
    body(
        doc,
        "The neural models are trained with AdamW at a learning rate of 0.001 and a weight decay of 10⁻⁵. The loss is the mean squared error on the scaled targets. Each epoch shuffles the training days and steps through them in batches of 64. Gradients are clipped at a norm of 1. Training runs for at most 50 epochs and stops early if the validation loss has not improved for 8 epochs. The weights with the lowest validation loss are the ones that are kept. The random seed is 7 for the LSTM, the GRU and the ridge design, and 11 for the CNN.",
    )
    body(
        doc,
        "The scaler, the early-stopping decision and the ridge penalty all use 1980–2013 and 2014–2016 only. Nothing in the fitting procedure reads a 2017 or 2018 discharge except later, when the finished model is scored. The training curves are in section 8.1.",
    )

    h2(doc, "6.5  The self-correcting twin")
    body(
        doc,
        "Reading the gauge every day is the main correction. That mode is called “new reading only”: the LSTM is given the observed 14-day window and is asked for the next three days, with no further adjustment. The twin adds one more step. After each new reading it stores the one-day error, observed minus forecast. The next forecast, at all three lead times, is shifted by a share α of the mean of the last 7 of those errors. The shift cannot push a forecast below zero.",
    )
    body(
        doc,
        "The share α is chosen on the validation years. The candidates are 0, 0.15, 0.30, 0.45, 0.60 and 0.75, and the winner is the value with the lowest one-day root-mean-square error. That value is 0.15. A share of zero is exactly the “new reading only” forecast, so the test can show what the small correction adds on top of simply reading the gauge.",
    )

    h2(doc, "6.6  Alerts and warning skill")
    body(
        doc,
        "Warning and danger are fixed from the training years, before the test is looked at. Warning is the 95th percentile of training discharge, 1,657.6 m³/s. Danger is the 99th percentile, 3,317.8 m³/s. A day is Normal below the warning level, Warning from there up to the danger level, and Danger at or above it.",
    )
    body(
        doc,
        "The alert issued on a day is the highest class among the three forecast lead times. A hit is a day when the one-day forecast is at or above the warning level and the next day’s observed flow is too. A miss is a flood day the one-day forecast did not flag. A false alarm is a warning that the next day did not meet. Lead time is counted separately: for each flood day, the score looks 3, then 2, then 1 day back and records the earliest forecast that had already crossed the warning level.",
    )

    h2(doc, "6.7  The likely range")
    body(
        doc,
        "Each forecast is drawn with a band. The band is built from the test residuals of the twin, lead time by lead time. The lower edge is the 10th percentile of those residuals and the upper edge is the 90th, and neither edge is allowed to sit inside the root-mean-square error. On a record whose median day is 28 m³/s, a percentile band taken only from ordinary days would look tighter than the model deserves, and the peak would fall outside a band that pretended to be precise. Forcing each side out to at least the RMSE keeps the band honest. In this replay the RMSE rule sets the width, so the published ranges are ±467 m³/s at one day, ±610 m³/s at two days and ±697 m³/s at three days.",
    )

    h2(doc, "6.8  Scores")
    body(
        doc,
        "Skill is the Nash–Sutcliffe efficiency and the root-mean-square error, in m³/s, at each lead time. Nash–Sutcliffe efficiency is one minus the ratio of the sum of squared errors to the variance of the observed flows. A value of 1 is a perfect forecast. A value of 0 is no better than predicting the mean of the observed series. Root-mean-square error is in the same units as the river, so it can be read beside a flood peak.",
    )

    h2(doc, "6.9  Satellite water mask")
    body(
        doc,
        "The flood polygon is a single mask for 23 July to 11 August 2017, not a separate map for every day. Sentinel-1 IW scenes in that window were checked against the gauge. Passes on 23 July and 4 August lie west of Gomlai and do not cover it. The pixels in the mask come from the passes that do: 30 July, three days after the peak, and 11 August, fifteen days after it.",
    )
    body(
        doc,
        "VV backscatter is converted to decibels, smoothed with a small median filter, and split with Otsu’s threshold. The threshold on this composite is −12.05 dB. Pixels darker than that threshold are treated as water. Permanent water, where the JRC occurrence is above 50, is removed. A pixel is kept when at least five of its nine neighbours agree, and pieces smaller than 0.05 km² are dropped. The remaining shapes are dissolved and simplified. The grid is 30 m in UTM zone 45N, inside a 25 km square centred on the gauge. The same idea is written out as a Google Earth Engine script; the polygon shipped with the project was produced from Planetary Computer scenes because that is the copy of the archive available to the pipeline.",
    )

    h1(doc, "7.  System architecture")
    body(
        doc,
        "The system has two branches that meet only in the dashboard. The forecast branch reads the Gomlai record, cleans it, trains four models on the same 14-day windows, and replays 2017–2018 one day at a time. The map branch builds one Sentinel-1 water mask for the July 2017 flood. FastAPI serves both, and the React page draws the stage, the hydrograph and the map.",
    )
    body(
        doc,
        "On a replay day the twin knows the rainfall and the discharge up to that day. It builds the 14-day window, and the LSTM returns the flow 1, 2 and 3 days ahead. Those three numbers are then shifted by 0.15 times the mean of the last seven one-day errors. The highest of the three, compared with the warning and danger levels, is the alert. The radar mask is not an input to that forecast. It is drawn beside the gauge when the selected date falls inside 23 July to 11 August 2017.",
    )
    figure(doc, r"e:\projects\SEC-Project\backend\artifacts\figures\architecture.png", 16.0)
    caption(doc, "Figure 1.  System architecture. The forecast twin is on the left. The flood map is on the right. They meet in the dashboard.")
    caption(doc, "Table 4.  What each part of the software does.")
    add_table(
        doc,
        ["Part", "Role"],
        [
            ["backend/pipeline.py", "Clean, train the LSTM, replay 2017–2018, write the dashboard files"],
            ["backend/app/data_prep.py", "Load Gomlai, apply the cleaning rules, build rainfall and season features"],
            ["backend/app/model.py", "LSTM, GRU and CNN, and the shared 14-day window"],
            ["backend/app/train.py", "AdamW training, early stopping, and the ridge fit"],
            ["backend/app/replay.py", "Open loop, twin, persistence, scores, alerts and the flood report"],
            ["backend/app/extra_models.py", "Train and score the GRU, CNN and ridge regression"],
            ["backend/app/satellite.py", "Catchment polygon, Sentinel-1 pass list, Otsu helper"],
            ["backend/satellite/export_flood.py", "Build the flood polygon from Sentinel-1 RTC"],
            ["backend/app/main.py", "FastAPI: /api/health and /api/dashboard"],
            ["frontend", "Replay slider, river stage, hydrograph and Leaflet map"],
        ],
        [6.4, 10.0],
    )
    body(
        doc,
        "The API exposes two routes. /api/health reports whether the pipeline has been run. /api/dashboard returns the summary, the day-by-day replay, the catchment polygon and, when it has been exported, the flood polygon. The Vite development server on port 5173 proxies /api to the API on port 8000.",
    )
    body(
        doc,
        "The dashboard opens on the peak day. A slider and a date field move through 1 January 2017 to 31 December 2018, and a button jumps back to 27 July 2017. Four figures describe the selected day: the river now, what the twin said yesterday and whether that value fell inside the likely range, the adjustment applied today, and the highest alert in the next three days. A stage drawing shows the water against the warning and danger marks. The hydrograph plots observed flow, the one-day twin forecast and the likely range for the selected year. The map draws the gauge on OpenStreetMap and, between 23 July and 11 August 2017, the Sentinel-1 flood water. Outside that window the map says there is no radar scene for the day.",
    )

    h1(doc, "8.  Results")

    h2(doc, "8.1  Training curves")
    body(
        doc,
        "The loss is the mean squared error on the standardised discharge for the next three days. After each epoch it is measured on the full training split, 12,397 days, and the full validation split, 1,080 days. Training runs for at most 50 epochs and stops when the validation loss has not improved for 8 epochs. The dashed line on each curve is the epoch whose weights are kept. Ridge regression has no epochs. Its curve is the validation loss at each penalty.",
    )
    figure(doc, r"e:\projects\SEC-Project\backend\artifacts\figures\training_lstm.png", 15.2)
    caption(doc, "Figure 2.  LSTM. Training loss keeps falling. Validation is lowest at epoch 4 (0.22354), which is the run that is kept. By epoch 12 the training loss is 0.291 and the validation loss has moved back up.")
    figure(doc, r"e:\projects\SEC-Project\backend\artifacts\figures\training_gru.png", 15.2)
    caption(doc, "Figure 3.  GRU. The validation loss is lowest at epoch 3 (0.22213). Training loss is still falling at epoch 11, when early stopping ends the run.")
    figure(doc, r"e:\projects\SEC-Project\backend\artifacts\figures\training_cnn.png", 15.2)
    caption(doc, "Figure 4.  Temporal CNN. Validation falls from 0.316 at epoch 1 to 0.227 at epoch 13, and that epoch is kept. The run stops at epoch 21.")
    figure(doc, r"e:\projects\SEC-Project\backend\artifacts\figures\training_validation.png", 15.2)
    caption(doc, "Figure 5.  Validation loss of the three networks on the same axes. The dots mark the epoch that is kept. The LSTM and the GRU reach that point within four epochs. The CNN takes longer, and its best validation loss is a little higher, even though it is the most accurate model on the 2017–2018 test.")
    figure(doc, r"e:\projects\SEC-Project\backend\artifacts\figures\training_ridge.png", 15.2)
    caption(doc, "Figure 6.  Ridge regression. Validation loss is nearly flat from a penalty of 0.1 to 100, lowest at 1,000 (0.25504), and higher again at 10,000. The penalty of 1,000 is the one used for the test scores.")
    body(
        doc,
        "The gap between the training curve and the validation curve is expected. The training loss is still improving after the validation loss has turned up, which is why the saved weights are the best validation epoch and not the last epoch. A lower validation loss does not, by itself, decide the test. The CNN’s best validation loss is 0.227, a little worse than the GRU at 0.222 and the LSTM at 0.224, and the CNN is still the strongest forecast on 2017–2018.",
    )

    h2(doc, "8.2  Forecast skill on 2017–2018")
    body(
        doc,
        "Table 5 is the result of every model on the 2017–2018 test: Nash–Sutcliffe efficiency and root-mean-square error at 1, 2 and 3 days, and the one-day forecast of the 27 July 2017 peak. The temporal CNN is the most accurate at every lead time. One day ahead it reaches 0.794, with an RMSE of 441 m³/s. The twin is next among the operational variants, at 0.769 and 467 m³/s, a small step past the LSTM that only reads the new gauge (0.763 and 474 m³/s). Persistence is a serious one-day baseline, at 0.684, because yesterday’s flow is already a good guess when the river is changing slowly. By day 3 that baseline has fallen to 0.234, while the CNN still holds 0.527 and the twin holds 0.487.",
    )
    body(
        doc,
        "The open loop is the weak one-day forecast. At 0.641 it sits below persistence, which is what happens when the model has to feed on its own previous guess. At two and three days it overtakes persistence, because the rainfall windows and the learned recession carry information that a copied discharge does not. The practical gain is therefore in updating from the gauge. Moving from the open loop to a fresh reading lifts the one-day NSE from 0.641 to 0.763. The further bias correction inside the twin adds only about 7 m³/s of RMSE at one day, and almost nothing at two and three days.",
    )
    caption(doc, "Table 5.  Results of all models on 2017–2018. RMSE, the peak forecast and the peak error are in m³/s. The peak is 27 July 2017, observed 12,999.9. Error is observed minus forecast.")
    add_table(
        doc,
        ["Model", "NSE 1", "RMSE 1", "NSE 2", "RMSE 2", "NSE 3", "RMSE 3", "Peak", "Error"],
        [
            ["Persistence", "0.684", "547", "0.355", "781", "0.234", "852", "4,552", "+8,448"],
            ["Open loop", "0.641", "584", "0.541", "659", "0.437", "731", "4,192", "+8,808"],
            ["New reading", "0.763", "474", "0.607", "610", "0.487", "697", "5,202", "+7,798"],
            ["Twin", "0.769", "467", "0.608", "610", "0.487", "697", "5,270", "+7,730"],
            ["Ridge", "0.772", "465", "0.607", "610", "0.503", "686", "4,861", "+8,139"],
            ["GRU", "0.751", "486", "0.604", "613", "0.505", "685", "4,853", "+8,147"],
            ["Temporal CNN", "0.794", "441", "0.643", "581", "0.527", "670", "5,779", "+7,221"],
        ],
        [3.15, 1.35, 1.45, 1.35, 1.45, 1.35, 1.45, 2.15, 2.15],
        size=8,
    )
    para(
        doc,
        "New reading is the LSTM with a fresh gauge value and no error correction. The twin is that LSTM plus the correction. Ridge, the CNN and the GRU also start from the gauge each day. RMSE values are rounded to the nearest cubic metre per second.",
        size=10,
        italic=True,
        color=MUTED,
        space_before=3,
        space_after=8,
    )

    h2(doc, "8.3  Did the warning fire?")
    body(
        doc,
        "Crossing a threshold is a different test from matching the hydrograph. Table 6 counts one-day warnings against the days when the next observed flow was at or above 1,657.6 m³/s. The twin hits 30 of those days and misses 7, a hit rate of 0.811, with 6 false alarms. The open loop hits 22 and misses 15, a hit rate of 0.595, with a single false alarm. The twin is the more sensitive of the two: it catches more flood days and it also warns on more days that stay below the line.",
    )
    body(
        doc,
        "Where a warning was raised in advance, the mean lead is 2.41 days for the twin and 2.37 days for the open loop. The twin found 34 flood days on which at least one of the three lead times had already crossed the warning level. Three days is as far ahead as these models look, so a mean lead near 2.4 days means the warning often arrived at the far end of the window.",
    )
    caption(doc, "Table 6.  Warning skill on the test years. Warning level 1,657.6 m³/s. Danger level 3,317.8 m³/s.")
    add_table(
        doc,
        ["", "Open loop", "Twin"],
        [
            ["Hits", "22", "30"],
            ["Misses", "15", "7"],
            ["False alarms", "1", "6"],
            ["Hit rate", "0.595", "0.811"],
            ["Mean lead (days)", "2.37", "2.41"],
            ["Flood days with any notice", "27", "34"],
        ],
        [7.5, 4.5, 4.4],
    )

    h2(doc, "8.4  The July 2017 flood")
    body(
        doc,
        "The largest flow in the test is 12,999.9 m³/s on 27 July 2017. The river was at or above the warning level from 23 July through 19 August. Table 7 follows the rise into the peak. On 25 and 26 July the twin was close: errors of about 435 and 303 m³/s, inside the one-day band. On 27 July the river jumped by more than 8,000 m³/s in a single day, from 4,552 to 12,999.9. The twin, issued on the 26th from a river that was already falling slightly, said 5,270 m³/s. The likely range that day ran from 4,803 to 5,738 m³/s. The peak sits about 7,730 m³/s above the forecast and far outside the band.",
    )
    caption(doc, "Table 7.  Rise into the peak. The forecast is the twin’s one-day value from the previous day. Error is observed minus forecast, in m³/s.")
    add_table(
        doc,
        ["Day", "Observed", "Twin, day before", "Error"],
        [
            ["23 July 2017", "2,985.0", "1,288.6", "+1,696.4"],
            ["24 July 2017", "5,678.3", "3,807.6", "+1,870.7"],
            ["25 July 2017", "5,536.2", "5,101.6", "+434.6"],
            ["26 July 2017", "4,552.1", "4,249.5", "+302.6"],
            ["27 July 2017 (peak)", "12,999.9", "5,270.4", "+7,729.5"],
        ],
        [4.6, 3.6, 4.2, 4.0],
    )
    body(
        doc,
        "The warning and the magnitude tell different stories. Three days before the peak, on 24 July, the twin’s forecast for 27 July was already 2,364 m³/s. That is above the warning level of 1,657.6 m³/s, so the dashboard would have been on Warning with the full three days of notice this model can give. It would not have said that the peak would approach 13,000 m³/s. The range around the one-day forecast never reached the danger of the day itself.",
    )
    body(
        doc,
        "No other model recovered the peak either. Table 8 compares the one-day forecast issued on 26 July for the peak day. The CNN is the closest, at 5,779 m³/s, and it is still 7,221 m³/s low. The open loop is the furthest away. The error correction in the twin moves the LSTM from 5,202 to 5,270 m³/s, a change of about 70 m³/s against an error of several thousand. The miss is in the learned rise, not in the last bias adjustment.",
    )
    caption(doc, "Table 8.  One-day forecast of the 27 July 2017 peak (observed 12,999.9 m³/s), issued from the gauge on 26 July.")
    add_table(
        doc,
        ["Forecast", "Predicted peak (m³/s)", "Error (m³/s)"],
        [
            ["Persistence", "4,552.1", "+8,447.8"],
            ["Open loop", "4,192.4", "+8,807.5"],
            ["GRU", "4,853.2", "+8,146.8"],
            ["Ridge regression", "4,860.8", "+8,139.2"],
            ["New reading only", "5,201.6", "+7,798.3"],
            ["Twin", "5,270.4", "+7,729.5"],
            ["Temporal CNN", "5,779.2", "+7,220.7"],
        ],
        [6.2, 5.2, 5.0],
    )

    h2(doc, "8.5  Flood water on the radar")
    body(
        doc,
        "The Sentinel-1 mask covers 35.67 km² inside the 25 km buffer. That area is flood water after the permanent channel has been removed, on a composite of the 30 July and 11 August scenes. It is the water still detectable in the days after the peak, on the passes that actually imaged Gomlai. It is not a map of the catchment, and it is not a picture of the hour of the peak: the catchment is 21,758 km², and the peak-day orbit did not provide a scene over the gauge. The Otsu split fell at −12.05 dB. On the dashboard the polygon is drawn only while the replay date lies between 23 July and 11 August 2017, which is the window the composite represents.",
    )
    caption(doc, "Table 9.  Sentinel-1 passes checked for the flood, and what entered the mask.")
    add_table(
        doc,
        ["Date", "Satellite", "Days from peak", "In the polygon"],
        [
            ["23 July 2017", "Sentinel-1A", "−4", "No — pass is west of the gauge"],
            ["27 July 2017", "—", "0 (peak day)", "No scene over the gauge"],
            ["30 July 2017", "Sentinel-1A", "+3", "Yes"],
            ["4 August 2017", "Sentinel-1A", "+8", "No — pass is west of the gauge"],
            ["11 August 2017", "Sentinel-1A", "+15", "Yes"],
        ],
        [3.6, 3.4, 3.4, 6.0],
    )

    h1(doc, "9.  Discussion")
    body(
        doc,
        "The one-day scores are the right place to judge whether the network has learned the river. Beating persistence, which already has an NSE of 0.684, is the bar. The twin clears it, and the CNN clears it by more. Most of that gain appears as soon as the model is allowed to read the gauge. Leaving the model to run open-loop gives away the one-day skill and falls behind a forecast that simply repeats today. For an operational twin, the daily reading matters more than the choice between a small bias correction and none.",
    )
    body(
        doc,
        "The July peak shows the limit of a 14-day statistical forecast on this river. From 23 to 26 July the twin followed the rise and the slight fall, with the last two days inside the band. The 27 July observation is not a continuation of that rise. It is a one-day increase from 4,552 to 12,999.9 m³/s. Every learner, given the same history, produced a peak between about 4,200 and 5,800 m³/s. They agreed with each other and they were all far from the gauge. A likely range built from a typical year’s errors, even when widened to the RMSE, cannot cover a residual of 7,700 m³/s. The band is a statement about ordinary misses. This peak is not an ordinary miss.",
    )
    body(
        doc,
        "The warning still had a use. Because the warning level is 1,658 m³/s and the three-day forecast on 24 July was already 2,364 m³/s, the twin marked the peak day early. A user of the dashboard would have seen Warning with three days of notice, and would have seen a number several times too small. The project therefore supports threshold monitoring more strongly than it supports an estimate of an extreme peak. Saying so is part of the result.",
    )
    body(
        doc,
        "The CNN’s lead on NSE and on the peak error is real, and the dashboard does not yet use it. The replay, the correction, the bands and the alerts are wired to the LSTM. Swapping the head of the twin for the CNN would be a direct next measurement: same windows, same daily update, and a check on whether the warning hit rate moves with the hydrograph skill. The GRU does not win that comparison on this split. At one day it is behind the LSTM, the ridge and the CNN.",
    )
    body(
        doc,
        "The radar answers a question the gauge cannot. Discharge at Gomlai says how much water passed the section. The 35.67 km² polygon says where, within 25 km, water stood outside the permanent channel on the two covering passes. The two should be read as a pair with a gap in time. The gauge peaked on 27 July. The images are from 30 July and 11 August. Wet ground can look dark in VV, and Otsu’s rule is a split of the histogram rather than a surveyed waterline, so the polygon is a radar water mask with those limits.",
    )

    h1(doc, "10.  Limitations")
    bullet(doc, "The replay ends on 31 December 2018. Later monsoons in this extract do not have a usable Gomlai flow series, so the twin has not been scored on 2019 or 2020.")
    bullet(doc, "The forecast horizon stops at three days. The three-day notice before the July peak is the longest notice this design can give.")
    bullet(doc, "Warning and danger are percentiles of training flow, not surveyed embankment levels or Central Water Commission flood stages. They are reproducible thresholds for the study, and they are not a substitute for an official flood stage.")
    bullet(doc, "The likely range is a single pair of offsets for each lead time. It does not grow on a steep rise, which is why the peak falls outside it.")
    bullet(doc, "All of the models under-forecast the 27 July peak by 7,200 to 8,800 m³/s. Agreement among them is not evidence that the peak was near 5,000 m³/s.")
    bullet(doc, "The water mask is a composite of two dates after the peak, inside 25 km of the gauge. Passes on 23 July and 4 August do not cover Gomlai. The area of 35.67 km² is not a catchment inundation total.")
    bullet(doc, "There is no hydraulic model of the floodplain. The twin predicts discharge at one gauge. It does not route water over the terrain.")

    h1(doc, "11.  Conclusion")
    body(
        doc,
        "The Gomlai twin is a three-day forecast of the Brahmani that updates from the gauge, shifts by a small share of its recent error, and reports a likely range and an alert. On 2017–2018 it is clearly better than persistence one day ahead, and almost all of that improvement comes from reading the new discharge rather than from the error correction. A temporal CNN trained on the same 14-day windows is more accurate still, at an NSE of 0.794 one day ahead and 0.527 three days ahead.",
    )
    body(
        doc,
        "On the flood the twin did the job it is built for and missed the number a magnitude forecast would be judged by. It placed 27 July above the warning level three days in advance. On the day, it said 5,270 m³/s against a gauge of 12,999.9 m³/s, and the likely range did not contain the observation. Sentinel-1 on the covering passes maps 35.67 km² of flood water within 25 km of the gauge, from scenes three and fifteen days after the peak.",
    )
    body(
        doc,
        "Taken together, the replay is a working digital twin of one gauge: a cleaned record, a held-out test, a daily update, a comparison against simpler and stronger learners, a warning score, and an independent radar mask for the event that dominates the test.",
    )

    h1(doc, "12.  Reproducing the replay")
    body(doc, "From the project root, with the Python environment that has the backend dependencies:")
    bullet(doc, "Install the API dependencies from backend/requirements.txt (NumPy, PyTorch, FastAPI, Uvicorn, pyshp).")
    bullet(doc, "Train the twin and write the replay: python -m backend.pipeline")
    bullet(doc, "Add the ridge, CNN and GRU scores: python -m backend.app.extra_models")
    bullet(doc, "Start the API: uvicorn backend.app.main:app --port 8000")
    bullet(doc, "In frontend, install packages and run npm run dev. The app is served on port 5173 and calls the API through the Vite proxy.")
    body(
        doc,
        "The pipeline writes backend/artifacts/summary.json, replay.json, catchment.geojson and gomlai_lstm.pt. The extra-model step adds flow_gru.pt, flow_cnn.pt and flow_ridge.npz, and folds those scores into the summary. The flood polygon is backend/artifacts/flood.geojson. Rebuilding it needs the Planetary Computer stack used by backend/satellite/export_flood.py (pystac-client, planetary-computer, rasterio and shapely), which is separate from the API requirements. The dashboard reads the polygon if the file is present.",
    )

    h1(doc, "13.  References")
    refs = [
        "Nash, J. E., and Sutcliffe, J. V. (1970). River flow forecasting through conceptual models. Part I — A discussion of principles. Journal of Hydrology, 10(3), 282–290. Source of the efficiency used in Table 5.",
        "Otsu, N. (1979). A threshold selection method from gray-level histograms. IEEE Transactions on Systems, Man, and Cybernetics, 9(1), 62–66. The split used on the Sentinel-1 composite.",
        "Pekel, J.-F., Cottam, A., Gorelick, N., and Belward, A. S. (2016). High-resolution mapping of global surface water and its long-term changes. Nature, 540, 418–422. The JRC occurrence layer used to remove permanent water.",
        "European Space Agency. Copernicus Sentinel-1. IW GRD / RTC VV scenes for 23 July to 11 August 2017, accessed as analysis-ready data through the Microsoft Planetary Computer.",
        "CAMELS-IND catchment dataset, as bundled with this project: observed discharge, catchment-mean rainfall, gauge attributes and the Brahmani–Baitarani catchment shapefile for gauge 7007.",
        "PyTorch, FastAPI, React, Vite and Leaflet, used respectively for the networks, the API and the replay dashboard.",
    ]
    for index, text in enumerate(refs, start=1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.75)
        p.paragraph_format.first_line_indent = Cm(-0.75)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.12
        run = p.add_run(f"{index}.  {text}")
        set_run_font(run, size=11)

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
