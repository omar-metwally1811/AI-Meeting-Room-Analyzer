"""
report_generator.py — Generate a clean, professional PDF report.

Uses ReportLab for precise layout.
Structure:
  Page 1 — Cover (title, overall score, annotated image thumbnail)
  Page 2 — Executive Summary (strengths, weaknesses, best use case)
  Page 3 — Detailed Scores (star ratings + explanations)
  Page 4 — Image Quality Analysis
  Page 5 — Scene Analysis
  Page 6 — Recommendations
  Page 7 — Appendix (technical metadata)
"""

import io
import os
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image as PILImage

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    BaseDocTemplate, Frame, FrameBreak, HRFlowable, Image as RLImage,
    NextPageTemplate, PageBreak, PageTemplate, Paragraph, Spacer, Table,
    TableStyle, KeepTogether,
)
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.graphics import renderPDF
from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics.charts.spider import SpiderChart

from modules.detector import DetectionResult
from modules.quality_analyzer import QualityMetrics
from modules.scene_analyzer import SceneAnalysis
from modules.scorer import AssessmentReport
from modules.recommender import Recommendation
from config import REPORT, OUTPUT_DIR


# ── Colour palette ─────────────────────────────────────────────────────────────
PRIMARY   = colors.HexColor("#1e50a0")
ACCENT    = colors.HexColor("#008c64")
LIGHT     = colors.HexColor("#e8f0fe")
DARK      = colors.HexColor("#1a1a2e")
TEXT      = colors.HexColor("#222222")
SUBTLE    = colors.HexColor("#666677")
WARN      = colors.HexColor("#cc4400")
GOOD      = colors.HexColor("#007744")
STAR_ON   = colors.HexColor("#f5a623")
STAR_OFF  = colors.HexColor("#cccccc")


def _score_color(score: float) -> colors.HexColor:
    if score >= 70:
        return GOOD
    if score >= 40:
        return colors.HexColor("#aa7700")
    return WARN


def _np_to_rl_image(arr: np.ndarray, width_cm: float = 16, max_h_cm: float = 10) -> RLImage:
    """Convert OpenCV BGR numpy array to ReportLab Image."""
    rgb  = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    pil  = PILImage.fromarray(rgb)
    buf  = io.BytesIO()
    pil.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    ih, iw = arr.shape[:2]
    aspect = ih / iw
    w_pt   = width_cm * cm
    h_pt   = min(aspect * w_pt, max_h_cm * cm)
    return RLImage(buf, width=w_pt, height=h_pt)


class PDFReportGenerator:

    def __init__(self):
        self.styles = getSampleStyleSheet()
        self._setup_styles()

    def _setup_styles(self):
        s = self.styles
        s.add(ParagraphStyle(
            "ReportTitle", parent=s["Title"],
            fontSize=26, textColor=PRIMARY, spaceAfter=6,
            fontName="Helvetica-Bold", alignment=TA_CENTER,
        ))
        s.add(ParagraphStyle(
            "Subtitle", parent=s["Normal"],
            fontSize=13, textColor=SUBTLE, spaceAfter=4, alignment=TA_CENTER,
        ))
        s.add(ParagraphStyle(
            "SectionHeading", parent=s["Heading1"],
            fontSize=14, textColor=PRIMARY, spaceBefore=14, spaceAfter=6,
            fontName="Helvetica-Bold", borderPadding=(0, 0, 2, 0),
        ))
        s.add(ParagraphStyle(
            "SubHeading", parent=s["Heading2"],
            fontSize=11, textColor=ACCENT, spaceBefore=8, spaceAfter=4,
            fontName="Helvetica-Bold",
        ))
        s.add(ParagraphStyle(
            "Body", parent=s["Normal"],
            fontSize=10, textColor=TEXT, leading=14, spaceAfter=4,
        ))
        s.add(ParagraphStyle(
            "SmallNote", parent=s["Normal"],
            fontSize=8, textColor=SUBTLE, leading=10,
        ))
        s.add(ParagraphStyle(
            "BulletBody", parent=s["Normal"],
            fontSize=10, textColor=TEXT, leading=14,
            leftIndent=16, bulletIndent=4, spaceAfter=3,
        ))
        s.add(ParagraphStyle(
            "ScoreLabel", parent=s["Normal"],
            fontSize=10, textColor=TEXT, leading=13,
        ))
        s.add(ParagraphStyle(
            "OverallScore", parent=s["Normal"],
            fontSize=36, textColor=PRIMARY, alignment=TA_CENTER,
            fontName="Helvetica-Bold",
        ))

    # ── Public entry point ─────────────────────────────────────────────────────

    def generate(
        self,
        image_path:       str,
        annotated_image:  np.ndarray,
        heatmap_image:    np.ndarray,
        det:              DetectionResult,
        quality:          QualityMetrics,
        scene:            SceneAnalysis,
        report:           AssessmentReport,
        recommendations:  List[Recommendation],
        radar_path:       Optional[str] = None,
        quality_chart_path: Optional[str] = None,
        output_path:      Optional[str] = None,
    ) -> str:
        timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path   = output_path or str(OUTPUT_DIR / f"meeting_room_report_{timestamp}.pdf")

        doc = BaseDocTemplate(
            out_path,
            pagesize=A4,
            leftMargin=2 * cm, rightMargin=2 * cm,
            topMargin=2 * cm,  bottomMargin=2 * cm,
        )

        frame = Frame(doc.leftMargin, doc.bottomMargin,
                      doc.width, doc.height, id="main")
        doc.addPageTemplates([PageTemplate(id="main", frames=frame,
                                           onPage=self._draw_page_border)])

        story: list = []
        story += self._cover_page(image_path, annotated_image, report)
        story += self._executive_summary(report, scene, det)
        story += self._detailed_scores(report)
        story += self._quality_section(quality, quality_chart_path)
        story += self._scene_section(scene, det, heatmap_image)
        story += self._recommendations_section(recommendations)
        story += self._appendix(det, quality, scene, image_path)

        doc.build(story)
        return out_path

    # ── Page decorator ─────────────────────────────────────────────────────────

    def _draw_page_border(self, canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(PRIMARY)
        canvas.setLineWidth(1.2)
        canvas.rect(1.2 * cm, 1.2 * cm,
                    A4[0] - 2.4 * cm, A4[1] - 2.4 * cm)
        # Footer
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(SUBTLE)
        canvas.drawString(
            2 * cm, 0.9 * cm,
            f"AI Meeting Room Analyzer  •  Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        )
        canvas.drawRightString(
            A4[0] - 2 * cm, 0.9 * cm,
            f"Page {doc.page}",
        )
        canvas.restoreState()

    # ── Section builders ───────────────────────────────────────────────────────

    def _cover_page(self, image_path, annotated, report) -> list:
        s = self.styles
        story = []

        story.append(Spacer(1, 1.2 * cm))
        story.append(Paragraph("AI Meeting Room Analyzer", s["ReportTitle"]))
        story.append(Paragraph("Automated Computer Vision Assessment Report", s["Subtitle"]))
        story.append(HRFlowable(width="100%", thickness=2, color=PRIMARY, spaceAfter=10))
        story.append(Spacer(1, 0.4 * cm))

        # Overall score badge
        grade_color = _score_color(report.overall_score)
        score_text  = f"{report.overall_score:.0f}"
        story.append(Paragraph(score_text, s["OverallScore"]))
        story.append(Paragraph(
            f"Overall Score  •  Grade: <b>{report.overall_grade}</b>  •  "
            f"{'★' * report.overall_stars}{'☆' * (5 - report.overall_stars)}",
            ParagraphStyle("CenterBold", parent=s["Body"], alignment=TA_CENTER,
                           fontSize=12, textColor=ACCENT),
        ))
        story.append(Spacer(1, 0.4 * cm))

        # Annotated image
        try:
            story.append(_np_to_rl_image(annotated, width_cm=14, max_h_cm=9))
        except Exception:
            pass

        story.append(Spacer(1, 0.3 * cm))
        fname = Path(image_path).name if image_path else "Unknown"
        story.append(Paragraph(
            f"Source image: <i>{fname}</i>  •  Best use case: <b>{report.best_use_case}</b>",
            ParagraphStyle("Center", parent=s["SmallNote"], alignment=TA_CENTER),
        ))
        story.append(PageBreak())
        return story

    def _executive_summary(self, report, scene, det) -> list:
        s = self.styles
        story = [Paragraph("Executive Summary", s["SectionHeading"]),
                 HRFlowable(width="100%", thickness=1, color=LIGHT, spaceAfter=6)]

        # Key stats table
        data = [
            ["Metric", "Value"],
            ["Overall Score",   f"{report.overall_score:.0f} / 100  ({report.overall_grade})"],
            ["Best Use Case",   report.best_use_case],
            ["Seating Layout",  scene.seating_arrangement.title()],
            ["Estimated Capacity", str(scene.estimated_capacity)],
            ["People Detected", str(scene.people_count)],
            ["Occupancy",       f"{scene.occupancy_pct:.0f}%"],
            ["Screen Visibility", scene.screen_visibility.title()],
            ["Walking Space",   scene.walking_space.title()],
        ]
        tbl = Table(data, colWidths=[7 * cm, 9.5 * cm])
        tbl.setStyle(TableStyle([
            ("BACKGROUND",  (0, 0), (-1, 0),  PRIMARY),
            ("TEXTCOLOR",   (0, 0), (-1, 0),  colors.white),
            ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
            ("FONTSIZE",    (0, 0), (-1, 0),  10),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
            ("FONTSIZE",    (0, 1), (-1, -1),  9),
            ("GRID",        (0, 0), (-1, -1),  0.4, colors.HexColor("#ccccdd")),
            ("VALIGN",      (0, 0), (-1, -1),  "MIDDLE"),
            ("TOPPADDING",  (0, 0), (-1, -1),  4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(tbl)
        story.append(Spacer(1, 0.4 * cm))

        # Strengths
        story.append(Paragraph("Strengths", s["SubHeading"]))
        if report.strengths:
            for item in report.strengths[:5]:
                story.append(Paragraph(f"✓  {item}", s["BulletBody"]))
        else:
            story.append(Paragraph("No significant strengths identified.", s["Body"]))

        story.append(Spacer(1, 0.2 * cm))

        # Weaknesses
        story.append(Paragraph("Areas for Improvement", s["SubHeading"]))
        if report.weaknesses:
            for item in report.weaknesses[:5]:
                story.append(Paragraph(f"✗  {item}", s["BulletBody"]))
        else:
            story.append(Paragraph("No critical weaknesses identified.", s["Body"]))

        story.append(PageBreak())
        return story

    def _detailed_scores(self, report) -> list:
        s = self.styles
        story = [Paragraph("Detailed Assessment Scores", s["SectionHeading"]),
                 HRFlowable(width="100%", thickness=1, color=LIGHT, spaceAfter=8)]

        for key, dim in report.scores.items():
            stars_str = "★" * dim.stars + "☆" * (5 - dim.stars)
            color     = _score_color(dim.score)

            header_data = [[
                Paragraph(f"<b>{dim.name}</b>", s["SubHeading"]),
                Paragraph(
                    f'<font color="{color.hexval()}">{stars_str}  {dim.score:.0f}/100  ({dim.grade})</font>',
                    ParagraphStyle("Right", parent=s["ScoreLabel"], alignment=TA_RIGHT),
                ),
            ]]
            h_tbl = Table(header_data, colWidths=[10 * cm, 6.5 * cm])
            h_tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), LIGHT),
                ("TOPPADDING", (0, 0), (-1, 0), 4),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 4),
                ("LEFTPADDING", (0, 0), (0, 0), 6),
            ]))
            story.append(KeepTogether([
                h_tbl,
                Paragraph(dim.explanation, s["Body"]),
                Spacer(1, 0.2 * cm),
            ]))

        story.append(PageBreak())
        return story

    def _quality_section(self, quality, chart_path) -> list:
        s = self.styles
        story = [Paragraph("Image Quality Analysis", s["SectionHeading"]),
                 HRFlowable(width="100%", thickness=1, color=LIGHT, spaceAfter=6)]

        metrics = [
            ("Sharpness",      quality.sharpness_score,   "Laplacian variance — higher = sharper"),
            ("Brightness",     quality.brightness_score,   "Mean luminance (0=black, 100=white)"),
            ("Contrast",       quality.contrast_score,     "Std-dev of grayscale intensity"),
            ("Shadow Score",   quality.shadow_score,       "Inverse of dark-pixel fraction"),
            ("Glare Score",    quality.glare_score,        "Inverse of saturated-pixel fraction"),
            ("Symmetry",       quality.symmetry_score,     "SSIM vs horizontal mirror"),
            ("Noise Score",    quality.noise_score,        "Inverse of high-frequency residuals"),
            ("Colour Balance", quality.colour_balance,     "Grey-world deviation (100=neutral)"),
            ("Overall",        quality.overall,            "Weighted composite"),
        ]
        data = [["Metric", "Score", "Interpretation", "Status"]]
        for name, val, desc in metrics:
            status = "Good" if val >= 70 else "Fair" if val >= 40 else "Poor"
            c      = GOOD if val >= 70 else colors.HexColor("#aa7700") if val >= 40 else WARN
            data.append([
                name, f"{val:.0f}",
                Paragraph(desc, s["SmallNote"]),
                Paragraph(f'<font color="{c.hexval()}"><b>{status}</b></font>', s["SmallNote"]),
            ])

        col_w = [4.5 * cm, 1.8 * cm, 8 * cm, 2.2 * cm]
        tbl = Table(data, colWidths=col_w, repeatRows=1)
        tbl.setStyle(TableStyle([
            ("BACKGROUND",  (0, 0), (-1, 0), PRIMARY),
            ("TEXTCOLOR",   (0, 0), (-1, 0), colors.white),
            ("FONTNAME",    (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",    (0, 0), (-1, 0), 9),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
            ("FONTSIZE",    (0, 1), (-1, -1), 8),
            ("GRID",        (0, 0), (-1, -1), 0.4, colors.HexColor("#ccccdd")),
            ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING",  (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(tbl)
        story.append(Spacer(1, 0.4 * cm))

        # Issues and strengths
        if quality.issues:
            story.append(Paragraph("Detected Issues", s["SubHeading"]))
            for issue in quality.issues:
                story.append(Paragraph(f"• {issue}", s["BulletBody"]))

        if chart_path and Path(chart_path).exists():
            story.append(Spacer(1, 0.3 * cm))
            story.append(RLImage(chart_path, width=14 * cm, height=6 * cm))

        story.append(PageBreak())
        return story

    def _scene_section(self, scene, det, heatmap) -> list:
        s = self.styles
        story = [Paragraph("Scene & Layout Analysis", s["SectionHeading"]),
                 HRFlowable(width="100%", thickness=1, color=LIGHT, spaceAfter=6)]

        info = [
            ("Seating Arrangement",   scene.seating_arrangement.title()),
            ("Audience Orientation",  scene.audience_orientation.title()),
            ("Walking / Aisle Space", scene.walking_space.title()),
            ("Speaker Position",      scene.speaker_position.title()),
            ("Screen Visibility",     scene.screen_visibility.title()),
            ("Estimated Capacity",    str(scene.estimated_capacity)),
            ("Detected People",       str(scene.people_count)),
            ("Occupancy %",           f"{scene.occupancy_pct:.0f}%"),
            ("Chairs Detected",       str(scene.chair_count)),
            ("Tables Detected",       str(scene.table_count)),
        ]
        data = [["Attribute", "Value"]] + info
        tbl = Table(data, colWidths=[8 * cm, 8.5 * cm])
        tbl.setStyle(TableStyle([
            ("BACKGROUND",  (0, 0), (-1, 0),  PRIMARY),
            ("TEXTCOLOR",   (0, 0), (-1, 0),  colors.white),
            ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
            ("FONTSIZE",    (0, 0), (-1, -1),  9),
            ("GRID",        (0, 0), (-1, -1),  0.4, colors.HexColor("#ccccdd")),
            ("TOPPADDING",  (0, 0), (-1, -1),  4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(tbl)
        story.append(Spacer(1, 0.3 * cm))

        # Room type scores
        story.append(Paragraph("Room Type Suitability Scores", s["SubHeading"]))
        rt_sorted = sorted(scene.room_type_scores.items(), key=lambda x: x[1], reverse=True)
        rt_data   = [["Room Type", "Suitability Score"]] + [
            [rt, f"{sc:.1f}%"] for rt, sc in rt_sorted
        ]
        rt_tbl = Table(rt_data, colWidths=[10 * cm, 6.5 * cm])
        rt_tbl.setStyle(TableStyle([
            ("BACKGROUND",  (0, 0), (-1, 0),  ACCENT),
            ("TEXTCOLOR",   (0, 0), (-1, 0),  colors.white),
            ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
            ("FONTSIZE",    (0, 0), (-1, -1),  9),
            ("GRID",        (0, 0), (-1, -1),  0.4, colors.HexColor("#ccccdd")),
            ("TOPPADDING",  (0, 0), (-1, -1),  3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(rt_tbl)
        story.append(Spacer(1, 0.3 * cm))

        if scene.notes:
            story.append(Paragraph("Analyst Notes", s["SubHeading"]))
            for note in scene.notes:
                story.append(Paragraph(f"• {note}", s["BulletBody"]))

        story.append(Spacer(1, 0.4 * cm))
        try:
            story.append(Paragraph("Attention Heatmap", s["SubHeading"]))
            story.append(_np_to_rl_image(heatmap, width_cm=14, max_h_cm=8))
        except Exception:
            pass

        story.append(PageBreak())
        return story

    def _recommendations_section(self, recs: List[Recommendation]) -> list:
        s = self.styles
        story = [Paragraph("Recommendations", s["SectionHeading"]),
                 HRFlowable(width="100%", thickness=1, color=LIGHT, spaceAfter=8)]

        if not recs:
            story.append(Paragraph("No critical recommendations at this time.", s["Body"]))
            story.append(PageBreak())
            return story

        priority_colors = {"high": WARN, "medium": colors.HexColor("#aa7700"), "low": GOOD}
        priority_labels = {"high": "HIGH", "medium": "MEDIUM", "low": "LOW"}

        for i, rec in enumerate(recs, 1):
            p_color = priority_colors[rec.priority]
            p_label = priority_labels[rec.priority]

            row = [[
                Paragraph(
                    f'<font color="{p_color.hexval()}"><b>[{p_label}]</b></font>  '
                    f'<b>{rec.category.upper()}</b>',
                    s["ScoreLabel"],
                ),
            ]]
            hdr = Table(row, colWidths=[16.5 * cm])
            hdr.setStyle(TableStyle([
                ("BACKGROUND",    (0, 0), (-1, 0), LIGHT),
                ("TOPPADDING",    (0, 0), (-1, 0), 4),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 4),
                ("LEFTPADDING",   (0, 0), (-1, 0), 8),
            ]))
            story.append(KeepTogether([
                Spacer(1, 0.15 * cm),
                hdr,
                Paragraph(f"{i}. {rec.text}", s["Body"]),
                Paragraph(f"<i>Impact: {rec.impact}</i>", s["SmallNote"]),
                Spacer(1, 0.1 * cm),
            ]))

        story.append(PageBreak())
        return story

    def _appendix(self, det, quality, scene, image_path) -> list:
        s = self.styles
        story = [Paragraph("Appendix — Technical Metadata", s["SectionHeading"]),
                 HRFlowable(width="100%", thickness=1, color=LIGHT, spaceAfter=6)]

        # Detected objects table
        story.append(Paragraph("Detected Objects", s["SubHeading"]))
        if det.objects:
            obj_data = [["Label", "Confidence", "Category", "Bbox (x1,y1,x2,y2)"]]
            for obj in sorted(det.objects, key=lambda o: -o.confidence):
                obj_data.append([
                    obj.label,
                    f"{obj.confidence:.2f}",
                    obj.category,
                    str(obj.bbox),
                ])
            obj_tbl = Table(obj_data, colWidths=[4 * cm, 3 * cm, 4 * cm, 5.5 * cm],
                            repeatRows=1)
            obj_tbl.setStyle(TableStyle([
                ("BACKGROUND",  (0, 0), (-1, 0),  PRIMARY),
                ("TEXTCOLOR",   (0, 0), (-1, 0),  colors.white),
                ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
                ("FONTSIZE",    (0, 0), (-1, -1),  7),
                ("GRID",        (0, 0), (-1, -1),  0.4, colors.HexColor("#ccccdd")),
                ("TOPPADDING",  (0, 0), (-1, -1),  2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]))
            story.append(obj_tbl)
        else:
            story.append(Paragraph("No objects detected.", s["Body"]))

        story.append(Spacer(1, 0.4 * cm))
        story.append(Paragraph("Processing Parameters", s["SubHeading"]))
        params = [
            ("Image file",         str(Path(image_path).name) if image_path else "N/A"),
            ("Report generated",   datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            ("Detection model",    det.metadata.get("model", "YOLOv8")),
            ("Total detections",   str(det.metadata.get("total_detections", len(det.objects)))),
            ("Image dimensions",   f"{det.image_shape[1]}×{det.image_shape[0]} px"),
        ]
        p_data = [["Parameter", "Value"]] + params
        p_tbl  = Table(p_data, colWidths=[7 * cm, 9.5 * cm])
        p_tbl.setStyle(TableStyle([
            ("BACKGROUND",  (0, 0), (-1, 0),  ACCENT),
            ("TEXTCOLOR",   (0, 0), (-1, 0),  colors.white),
            ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
            ("FONTSIZE",    (0, 0), (-1, -1),  9),
            ("GRID",        (0, 0), (-1, -1),  0.4, colors.HexColor("#ccccdd")),
            ("TOPPADDING",  (0, 0), (-1, -1),  3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(p_tbl)
        return story
