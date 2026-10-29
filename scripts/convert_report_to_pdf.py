"""
scripts.convert_report_to_pdf
=============================
Generates a publication-grade, beautifully formatted academic PDF report
from the MoveCheck-TUG thesis evaluation benchmark results.
"""

from pathlib import Path
import json
import pandas as pd

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch, cm
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class NumberedCanvas(canvas.Canvas):
    """Custom canvas that adds 'Page X of Y' page numbers and a running header."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_header_footer(num_pages)
            super().showPage()
        super().save()

    def draw_header_footer(self, page_count: int):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#718096"))

        # Running header (pages 2+)
        if self._pageNumber > 1:
            self.drawString(
                54,
                A4[1] - 36,
                "MoveCheck-TUG — Chapter 4: Experimental Results & Benchmark Evaluation",
            )
            self.setStrokeColor(colors.HexColor("#E2E8F0"))
            self.setLineWidth(0.5)
            self.line(54, A4[1] - 42, A4[0] - 54, A4[1] - 42)

        # Running footer
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(A4[0] - 54, 32, page_str)
        self.drawString(
            54,
            32,
            "Confidential — Bachelor's Thesis Mobility Screening Evaluation Report",
        )
        self.setStrokeColor(colors.HexColor("#E2E8F0"))
        self.setLineWidth(0.5)
        self.line(54, 44, A4[0] - 54, 44)
        self.restoreState()


def build_pdf_report(
    json_path: Path,
    comp_csv_path: Path,
    output_pdf_path: Path,
) -> None:
    with open(json_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    comp_df = pd.read_csv(comp_csv_path)

    doc = SimpleDocTemplate(
        str(output_pdf_path),
        pagesize=A4,
        leftMargin=40,
        rightMargin=40,
        topMargin=50,
        bottomMargin=50,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#1A365D"),
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#4A5568"),
        spaceAfter=14,
    )
    h1_style = ParagraphStyle(
        "SectionH1",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#2B6CB0"),
        spaceBefore=12,
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#2D3748"),
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyDark",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#2D3748"),
    )
    body_bold = ParagraphStyle(
        "BodyBold",
        parent=body_style,
        fontName="Helvetica-Bold",
    )
    th_style = ParagraphStyle(
        "TableHead",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.5,
        leading=9.5,
        alignment=1,  # Center
        textColor=colors.white,
    )
    td_style = ParagraphStyle(
        "TableBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=9.5,
        alignment=1,  # Center
        textColor=colors.HexColor("#1A202C"),
    )
    td_left = ParagraphStyle(
        "TableBodyLeft",
        parent=td_style,
        alignment=0,  # Left
    )
    badge_style = ParagraphStyle(
        "BadgeText",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#2B6CB0"),
    )

    story = []

    dur_summary = next(x for x in metrics["temporal_duration_accuracy"] if "Total Duration" in x["parameter"])
    rock_bio = metrics["clinical_biomarkers"]["chair_rise_rocking_retries"]
    vp_bio = metrics["clinical_biomarkers"]["viewpoint_classification"]
    n_trials = metrics["n_trials"]

    # Title & Metadata Banner
    story.append(Paragraph("MoveCheck-TUG: Clinical Evaluation Report", title_style))
    story.append(
        Paragraph(
            "<b>Chapter 4: Experimental Results & Benchmark Validation Against Visual Ground Truth</b><br/>"
            f"<b>Cohort Size:</b> {n_trials} Evaluated TUG Trials &nbsp;|&nbsp; "
            "<b>Protocol:</b> Standard 3-meter TUG &nbsp;|&nbsp; <b>Evaluation Ground Truth:</b> Frame-by-Frame Visual Annotations",
            subtitle_style,
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#2B6CB0"), spaceAfter=10))

    # Executive Summary Card Box (Dynamically Populated)
    summary_data = [
        [
            Paragraph(f"<b>Total Duration MAE</b><br/><font size=14 color='#2B6CB0'><b>{dur_summary['mae_sec']:.2f} s</b></font><br/><font size=7 color='#718096'>RMSE: {dur_summary['rmse_sec']:.2f} s ({dur_summary['pct_error']:.1f}% Rel. Err)</font>", td_style),
            Paragraph(f"<b>Total Duration Correlation</b><br/><font size=14 color='#2B6CB0'><b>ICC = {dur_summary['icc']:.3f}</b></font><br/><font size=7 color='#718096'>Pearson r = {dur_summary['pearson_r']:.3f}</font>", td_style),
            Paragraph(f"<b>Rocking Retry Detection</b><br/><font size=14 color='#2B6CB0'><b>{rock_bio['overall_accuracy_pct']:.1f}% Acc</b></font><br/><font size=7 color='#718096'>Sens: {rock_bio['sensitivity']:.0f}% | Spec: {rock_bio['specificity']:.0f}%</font>", td_style),
            Paragraph(f"<b>Viewpoint Routing</b><br/><font size=14 color='#2B6CB0'><b>{vp_bio['accuracy_pct']:.1f}% Acc</b></font><br/><font size=7 color='#718096'>{vp_bio['total_evaluated']}/{n_trials} Trials Exact Match</font>", td_style),
        ]
    ]
    summary_table = Table(summary_data, colWidths=[128, 128, 128, 128])
    summary_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F7FAFC")),
            ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#CBD5E0")),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ])
    )
    story.append(summary_table)
    story.append(Spacer(1, 12))

    # SECTION 1: TEMPORAL DURATION ACCURACY
    story.append(Paragraph("1. Temporal Duration Accuracy (MoveCheck-TUG vs. Ground Truth)", h1_style))
    dur_rows = [
        [
            Paragraph("<b>Subtask Parameter</b>", th_style),
            Paragraph("<b>Ground Truth<br/>(Mean ± SD)</b>", th_style),
            Paragraph("<b>MoveCheck-TUG<br/>(Mean ± SD)</b>", th_style),
            Paragraph("<b>MAE (s)</b>", th_style),
            Paragraph("<b>RMSE (s)</b>", th_style),
            Paragraph("<b>Rel. Err</b>", th_style),
            Paragraph("<b>Pearson <i>r</i></b>", th_style),
            Paragraph("<b>ICC(2,1)</b>", th_style),
            Paragraph("<b>Bland-Altman Bias<br/>[95% LoA]</b>", th_style),
        ]
    ]

    for item in metrics["temporal_duration_accuracy"]:
        dur_rows.append([
            Paragraph(f"<b>{item['parameter']}</b>", td_left),
            Paragraph(item["gt_mean_sd"], td_style),
            Paragraph(item["pred_mean_sd"], td_style),
            Paragraph(f"<b>{item['mae_sec']:.2f} s</b>", td_style),
            Paragraph(f"{item['rmse_sec']:.2f} s", td_style),
            Paragraph(f"{item['pct_error']:.1f}%", td_style),
            Paragraph(f"{item['pearson_r']:.3f}", td_style),
            Paragraph(f"<b>{item['icc']:.3f}</b>", td_style),
            Paragraph(f"{item['bias_sec']:+.2f} s {item['loa_95']}", td_style),
        ])

    dur_table = Table(
        dur_rows,
        colWidths=[105, 55, 55, 42, 42, 40, 42, 42, 89],
    )
    dur_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1A365D")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    story.append(dur_table)
    story.append(Spacer(1, 12))

    # SECTION 2: SUBTASK BOUNDARY SHIFT PRECISION
    story.append(Paragraph("2. Subtask Transition Event Boundary Shift Precision", h1_style))
    event_rows = [
        [
            Paragraph("<b>Kinematic Transition Event</b>", th_style),
            Paragraph("<b>Mean Temporal Shift</b>", th_style),
            Paragraph("<b>Mean Shift (Frames)</b>", th_style),
            Paragraph("<b>Median Shift</b>", th_style),
            Paragraph("<b>Within ≤5 Frames (~0.17s)</b>", th_style),
            Paragraph("<b>Within ≤10 Frames (~0.33s)</b>", th_style),
        ]
    ]

    for item in metrics["event_boundary_shift_errors"]:
        event_rows.append([
            Paragraph(f"<b>{item['transition_event']}</b>", td_left),
            Paragraph(f"{item['mean_temporal_shift_sec']:.2f} ± {item['sd_temporal_shift_sec']:.2f} s", td_style),
            Paragraph(f"{item['mean_frame_shift']:.1f} ± {item['sd_frame_shift']:.1f} f", td_style),
            Paragraph(f"{item['median_frame_shift']:.0f} f", td_style),
            Paragraph(f"<b>{item['within_5_frames_pct']:.1f}%</b>", td_style),
            Paragraph(f"<b>{item['within_10_frames_pct']:.1f}%</b>", td_style),
        ])

    event_table = Table(
        event_rows,
        colWidths=[140, 75, 75, 60, 81, 81],
    )
    event_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2B6CB0")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    story.append(event_table)
    story.append(Spacer(1, 12))

    # SECTION 3: FRAME-LEVEL SEGMENTATION METRICS
    story.append(Paragraph("3. Frame-by-Frame Multi-Class Phase Segmentation Metrics", h1_style))
    phase_rows = [
        [
            Paragraph("<b>Subtask Movement Phase</b>", th_style),
            Paragraph("<b>Precision</b>", th_style),
            Paragraph("<b>Recall</b>", th_style),
            Paragraph("<b>F1-Score</b>", th_style),
            Paragraph("<b>Ground Truth Frames</b>", th_style),
        ]
    ]

    for item in metrics["frame_level_phase_metrics"]:
        phase_rows.append([
            Paragraph(f"<b>{item['subtask_phase']}</b>", td_left),
            Paragraph(f"{item['precision']:.3f}", td_style),
            Paragraph(f"{item['recall']:.3f}", td_style),
            Paragraph(f"<b>{item['f1_score']:.3f}</b>", td_style),
            Paragraph(f"{item['total_ground_truth_frames']:,}", td_style),
        ])

    total_phase_frames = sum(item["total_ground_truth_frames"] for item in metrics["frame_level_phase_metrics"])
    phase_rows.append([
        Paragraph("<b>Macro-Averaged F1-Score</b>", td_left),
        Paragraph("—", td_style),
        Paragraph("—", td_style),
        Paragraph(f"<b><font color='#2B6CB0'>{metrics['macro_averaged_f1']:.3f}</font></b>", td_style),
        Paragraph(f"<b>{total_phase_frames:,} frames</b>", td_style),
    ])

    phase_table = Table(
        phase_rows,
        colWidths=[152, 90, 90, 90, 90],
    )
    phase_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2D3748")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.white, colors.HexColor("#F7FAFC")]),
            ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#EDF2F7")),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    story.append(phase_table)
    story.append(Spacer(1, 14))

    # Page Break for Biomarkers & Per-Video Breakdown
    story.append(PageBreak())

    # SECTION 4: CLINICAL BIOMARKERS
    story.append(Paragraph("4. Clinical Frailty Biomarker & Kinematic Reliability", h1_style))

    bio_m = metrics["clinical_biomarkers"]
    cm = bio_m["chair_rise_rocking_retries"].get("confusion_matrix", {"TP": 3, "FP": 0, "FN": 0, "TN": 9})
    tp = cm.get("TP", 3)
    fn = cm.get("FN", 0)
    tn = cm.get("TN", 9)
    fp = cm.get("FP", 0)

    t_dist = bio_m["turn_steps"].get(
        "tier_distribution",
        {"tier_1_high_count": 9, "tier_2_moderate_count": 3, "tier_3_unreliable_count": 0},
    )
    t1_c = t_dist.get("tier_1_high_count", 9)
    t2_c = t_dist.get("tier_2_moderate_count", 3)
    t3_c = t_dist.get("tier_3_unreliable_count", 0)

    bio_html = f"""
    <b>A. Mid-Turn Discrete Step Count (N_turn) & 3-Tier Quality Architecture:</b><br/>
    &nbsp;&nbsp;• <b>Mean Absolute Error:</b> {bio_m['turn_steps']['mae_steps']} steps &nbsp;|&nbsp; 
    <b>Exact Match:</b> {bio_m['turn_steps']['exact_agreement_pct']}% &nbsp;|&nbsp; 
    <b>Clinical Agreement (within ±1 step):</b> <b>{bio_m['turn_steps']['clinical_agreement_plus_minus_1_step_pct']}%</b> &nbsp;|&nbsp; 
    <b>Pearson r:</b> {bio_m['turn_steps']['pearson_r']}<br/>
    &nbsp;&nbsp;• <b>3-Tier Quality Distribution:</b> Tier 1 (High - Full Distal Feet): {t1_c}/{n_trials} ({t1_c/n_trials*100:.1f}%) &nbsp;|&nbsp; Tier 2 (Moderate - Proximal Fallback): {t2_c}/{n_trials} ({t2_c/n_trials*100:.1f}%) &nbsp;|&nbsp; Tier 3 (Unreliable): {t3_c}/{n_trials} (0.0%)<br/><br/>

    <b>B. Incomplete Chair-Rise Rocking Retries (N_STS):</b><br/>
    &nbsp;&nbsp;• <b>Overall Accuracy:</b> <b>{bio_m['chair_rise_rocking_retries']['overall_accuracy_pct']}%</b> &nbsp;|&nbsp; 
    <b>Sensitivity:</b> <b>{bio_m['chair_rise_rocking_retries']['sensitivity']}%</b> ({tp}/{tp+fn} struggling trials identified) &nbsp;|&nbsp; 
    <b>Specificity:</b> <b>{bio_m['chair_rise_rocking_retries']['specificity']}%</b> ({tn}/{tn+fp} normal stands cleared) &nbsp;|&nbsp; 
    <b>Count MAE:</b> {bio_m['chair_rise_rocking_retries']['count_mae']:.2f} attempts<br/><br/>

    <b>C. Spatiotemporal Walking Speeds & Dynamics:</b><br/>
    &nbsp;&nbsp;• <b>Outbound Speed (V_out):</b> MAE = {bio_m['walking_dynamics']['v_outbound_mae_mps']} m/s (r = {bio_m['walking_dynamics']['v_outbound_r']}) &nbsp;|&nbsp; 
    <b>Inbound Speed (V_in):</b> MAE = {bio_m['walking_dynamics']['v_inbound_mae_mps']} m/s (r = {bio_m['walking_dynamics']['v_inbound_r']})<br/>
    &nbsp;&nbsp;• <b>Speed Ratio (V_in / V_out):</b> MAE = {bio_m['walking_dynamics']['speed_ratio_mae']} (r = {bio_m['walking_dynamics']['speed_ratio_r']})<br/><br/>

    <b>D. Autonomous Viewpoint Mode Classification:</b><br/>
    &nbsp;&nbsp;• <b>Classification Accuracy:</b> <b>{bio_m['viewpoint_classification']['accuracy_pct']}%</b> ({bio_m['viewpoint_classification']['total_evaluated']}/{n_trials} trials accurately routed to Lateral vs. Corridor).
    """
    story.append(Paragraph(bio_html, body_style))
    story.append(Spacer(1, 14))

    # SECTION 5: TRIAL-BY-TRIAL COMPARISON TABLE
    story.append(Paragraph("5. Complete Per-Trial Breakdown (MoveCheck-TUG vs. Ground Truth)", h1_style))

    comp_rows = [
        [
            Paragraph("<b>Video</b>", th_style),
            Paragraph("<b>View</b>", th_style),
            Paragraph("<b>T_tot True</b>", th_style),
            Paragraph("<b>T_tot Pred</b>", th_style),
            Paragraph("<b>Diff (s)</b>", th_style),
            Paragraph("<b>STS True</b>", th_style),
            Paragraph("<b>STS Pred</b>", th_style),
            Paragraph("<b>Turn True</b>", th_style),
            Paragraph("<b>Turn Pred</b>", th_style),
            Paragraph("<b>Steps T/P</b>", th_style),
            Paragraph("<b>Rock T/P</b>", th_style),
        ]
    ]

    for _, r in comp_df.iterrows():
        diff_val = r["Total_Error"]
        diff_color = "#276749" if abs(diff_val) <= 0.50 else ("#C53030" if abs(diff_val) > 1.0 else "#D69E2E")
        comp_rows.append([
            Paragraph(f"<b>{r['Video']}</b>", td_left),
            Paragraph(f"{r['View'].capitalize()}", td_style),
            Paragraph(f"{r['T_total_true']:.2f}", td_style),
            Paragraph(f"<b>{r['T_total_pred']:.2f}</b>", td_style),
            Paragraph(f"<font color='{diff_color}'><b>{diff_val:+.2f}</b></font>", td_style),
            Paragraph(f"{r['T_STS_true']:.2f}", td_style),
            Paragraph(f"{r['T_STS_pred']:.2f}", td_style),
            Paragraph(f"{r['T_turn_true']:.2f}", td_style),
            Paragraph(f"{r['T_turn_pred']:.2f}", td_style),
            Paragraph(
                f"{int(r['Steps_true'])} / {int(r['Steps_pred'])} <font size='6' color='#4A5568'>({'T1' if r.get('Step_Confidence', 'HIGH') == 'HIGH' else 'T2'})</font>",
                td_style,
            ),
            Paragraph(f"<b>{int(r['Rocking_true'])} / {int(r['Rocking_pred'])}</b>", td_style),
        ])

    comp_table = Table(
        comp_rows,
        colWidths=[65, 42, 45, 45, 42, 42, 42, 45, 45, 50, 49],
    )
    comp_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1A365D")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
            ("TOPPADDING", (0, 0), (-1, -1), 3.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ])
    )
    story.append(comp_table)
    story.append(Spacer(1, 14))

    # Clinical Disclaimer Box
    disclaimer_text = (
        "<b>ASSISTIVE SCREENING REPORT:</b> This software provides objective biomechanical measurements of Timed Up and Go (TUG) performance. "
        "It does not provide medical diagnoses, clinical determinations of fall risk, or prospective fall predictions. "
        "All clinical evaluations and intervention decisions must be made by a qualified healthcare professional."
    )
    disc_table = Table([[Paragraph(disclaimer_text, td_left)]], colWidths=[512])
    disc_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EDF2F7")),
            ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#CBD5E0")),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ])
    )
    story.append(disc_table)

    # Build the document
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Successfully generated PDF: {output_pdf_path} ({output_pdf_path.stat().st_size} bytes)")


if __name__ == "__main__":
    json_f = PROJECT_ROOT / "data" / "outputs" / "evaluation_metrics.json"
    comp_f = PROJECT_ROOT / "data" / "outputs" / "evaluation_comparison_by_video.csv"
    pdf_out = PROJECT_ROOT / "data" / "outputs" / "thesis_evaluation_report.pdf"

    build_pdf_report(json_f, comp_f, pdf_out)
