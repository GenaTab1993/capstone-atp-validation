"""Builds the one-page PROJ-12 portfolio sheet (PDF)."""
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, Image

ss = getSampleStyleSheet()
title_style = ParagraphStyle("h", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=15, spaceAfter=2)
heading2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=9.5, spaceBefore=5, spaceAfter=2, textColor=colors.HexColor("#1F3A5F"))
body = ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=8, leading=10.2)
small = ParagraphStyle("s", parent=body, fontSize=7, leading=8.6, textColor=colors.HexColor("#444444"))
cell = ParagraphStyle("c", parent=body, fontSize=7.4, leading=9)

def tbl(data, widths, head=True):
    t = Table([[Paragraph(str(c), cell) for c in r] for r in data], colWidths=widths)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#999999")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    if head:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F2")))
    t.setStyle(TableStyle(st))
    return t

doc = SimpleDocTemplate("docs/PROJ-12_Portfolio_Page.pdf", pagesize=A4, leftMargin=14*mm, rightMargin=14*mm,
                        topMargin=11*mm, bottomMargin=10*mm, title="PROJ-12 Capstone System Integration & ATP Validation", author="Genady Tabachnik")
W = A4[0] - 28*mm
el = [
    Paragraph("PROJ-12 | Capstone System Integration &amp; ATP Validation", title_style),
    Paragraph("Laser &rarr; free space &rarr; lens (Zemax) &rarr; PIN photodiode &rarr; LT1818 TIA &rarr; 3.3 V ADC. "
              "Python link model with thermal sweep and a 5000-build Monte Carlo acceptance test. <b>Simulation only; no hardware link was built.</b>", body),
    Paragraph("ATP matrix (design: Cf = 1.5 pF, N = 5000 Monte Carlo builds)", heading2),
    tbl([["Gate", "Requirement", "Result", "Margin / notes"],
         ["ADC output voltage", "2.50 V to 3.30 V", "Nominal 2.995 V, 0 failures", "MC range 2.77 V to 3.21 V"],
         ["Encircled energy on detector", "&ge; 98 %", "100 % nominal, 0 failures", "Ray-traced, matches Zemax RMS spot sizes"],
         ["TIA bandwidth", "&ge; 10 MHz", "LTspice -3 dB: 12.57 MHz; model 12.68 MHz; 0 failures", "No peaking in AC response; MC min 10.98 MHz"],
         ["<b>ATP yield (need &ge; 95 %)</b>", "", "<b>100 % : PASS (simulated)</b>", "Assumes zero mount misalignment (see budget)"]],
        [40*mm, 28*mm, 62*mm, W - 130*mm]),
    Paragraph("Engineering memo", heading2),
    Paragraph("<b>Finding.</b> The design passes the ATP in simulation. My first bandwidth model, BW = 1/(2&pi;&middot;Rf&middot;Cf), gave 10.61 MHz and a 92.3 % yield "
              "(REVIEW REQUIRED). An LTspice AC run of the real circuit gave 12.57 MHz with no peaking, so the formula was about 20 % conservative. "
              "I replaced it with a fit to the SPICE results (error about 1 %, valid near Cf = 1.4 to 1.5 pF); the yield became 100 %.", body),
    Paragraph("<b>Cf = 1.4 pF.</b> Simulated -3 dB is 13.91 MHz. It is not needed to pass; it only raises bandwidth margin from about 27 % to 39 %.", body),
    Paragraph("<b>Mount budget.</b> Yield stays above 95 % while total pointing &sigma; is below about 0.11 deg per axis. "
              "The lens uses 0.045 deg (Zemax tolerance replay), leaving roughly 0.10 deg for laser and detector mounting.", body),
    Paragraph("<b>Method notes.</b> EE comes from my own ray tracer, which reproduces the Zemax RMS spot sizes (230.821 / 170.842 / 409.948 um). "
              "A Gaussian EE model was rejected. Closed-loop AC shows no peaking, but no loop-gain or phase-margin measurement was made.", body),
    Spacer(1, 2),
    Image("docs/Dashboard_Cf1.5.png", width=W, height=W*1760/2700),
    Paragraph("Design dashboard (Cf = 1.5 pF).", small),
    Paragraph("Data provenance", heading2),
    tbl([["Level", "Items"],
         ["MEASURED", "Ambient temperature and pressure (BME280 on Raspberry Pi): 24.43 &deg;C, 1009.92 hPa"],
         ["SIMULATED", "Ray-traced EE (Zemax lens file), laser plateau 219.96 mA and DC offset 20 mV (LTspice), focus and pointing spread (Project 10 Zemax Monte Carlo replay)"],
         ["ASSUMED", "Rf/Cf and laser tolerances, slope efficiency, photodiode responsivity, coupling, mount alignment"]],
        [24*mm, W - 24*mm]),
    Paragraph("Open items: confirm the mount alignment budget; invert the negative TIA output for the ADC; confirm the &minus;20 mV offset source; measure phase margin. "
              "Code, tests and CI: capstone-atp-validation repository.", small),
]
doc.build(el)
