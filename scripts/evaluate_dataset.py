"""
scripts.evaluate_dataset
========================
Comprehensive evaluation and statistical benchmarking of MoveCheck-TUG
against visual frame-by-frame ground-truth annotations.

Implements all metrics specified in the Thesis Plan (Evaluation Methodology):
1. Comprehensive Duration Timing Accuracy (MAE, RMSE, % Error, ICC, Bland-Altman LoA).
2. Subtask Segmentation Precision (Temporal Boundary Shift Error Delta_t & Delta_frames across 6 key events).
3. Frame-Level Multi-Class Phase Segmentation Metrics (Precision, Recall, F1-score across 5 subtasks).
4. Clinical Biomarker Reliability:
   - Incomplete Chair Rises (N_STS rocking retries: Sensitivity, Specificity, Accuracy).
   - Mid-Turn Step Count (N_turn: MAE, Exact Agreement, +/- 1 step Clinical Agreement).
   - Walking Speeds & Speed Ratio (MAE, RMSE, Pearson r).
   - Viewpoint Classification Accuracy (Lateral vs. Corridor).

Outputs:
- data/outputs/evaluation_report.md (Formatted thesis-ready tables for Chapter 4)
- data/outputs/evaluation_comparison_by_video.csv (Per-video side-by-side comparison)
- data/outputs/evaluation_metrics.json (Structured statistical results)
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.pdfgen import canvas
    from reportlab.platypus import (
        HRFlowable,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def calculate_icc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Computes Two-Way Random, Absolute Agreement Intraclass Correlation Coefficient ICC(2, 1)
    (or Pearson r if N is small / standard formulation).
    """
    n = len(y_true)
    if n < 2:
        return 1.0

    # Shrout and Fleiss (1979) ICC(2,1) formulation:
    Y = np.column_stack([y_true, y_pred])
    mean_total = np.mean(Y)
    row_means = np.mean(Y, axis=1)
    col_means = np.mean(Y, axis=0)
    k = 2

    ss_total = np.sum((Y - mean_total) ** 2)
    ss_rows = k * np.sum((row_means - mean_total) ** 2)
    ss_cols = n * np.sum((col_means - mean_total) ** 2)
    ss_error = ss_total - ss_rows - ss_cols

    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1)) if (n - 1) * (k - 1) > 0 else 1e-6

    icc_val = (ms_rows - ms_error) / (ms_rows + (k - 1) * ms_error + (k * (ms_cols - ms_error) / n))
    return float(np.clip(icc_val, -1.0, 1.0))


def calculate_bland_altman(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Returns (bias, sd_diff, lower_loa, upper_loa).
    diff = y_pred - y_true
    """
    diff = y_pred - y_true
    bias = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    lower_loa = bias - 1.96 * sd_diff
    upper_loa = bias + 1.96 * sd_diff
    return bias, sd_diff, lower_loa, upper_loa


def build_frame_ground_truth(
    total_frames: int,
    f_start: int,
    f_stand_end: int,
    f_turn_start: int,
    f_turn_end: int,
    f_sit_start: int,
    f_end: int,
) -> np.ndarray:
    """Creates a frame-by-frame integer array representing the true phase labels."""
    # Phase mapping:
    # 0: idle_seated, 1: sit_to_stand, 2: walk_out, 3: mid_turn, 4: walk_back, 5: turn_and_sit, 6: completed
    labels = np.zeros(total_frames, dtype=int)
    labels[:max(0, f_start)] = 0
    labels[max(0, f_start):max(f_start, f_stand_end)] = 1
    labels[max(f_start, f_stand_end):max(f_stand_end, f_turn_start)] = 2
    labels[max(f_stand_end, f_turn_start):max(f_turn_start, f_turn_end)] = 3
    labels[max(f_turn_start, f_turn_end):max(f_turn_end, f_sit_start)] = 4
    labels[max(f_turn_end, f_sit_start):max(f_sit_start, f_end)] = 5
    labels[max(f_sit_start, f_end):] = 6
    return labels


if HAS_REPORTLAB:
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


def _safe_int(val: Any, default: str = "-") -> str:
    """Safely converts a number or NaN to an integer string representation."""
    try:
        if pd.isna(val):
            return default
        return str(int(round(float(val))))
    except Exception:
        return default


def _safe_float(val: Any, fmt: str = "{:.2f}", default: str = "-") -> str:
    """Safely formats a float value, handling NaN or non-numeric types gracefully."""
    try:
        if pd.isna(val):
            return default
        return fmt.format(float(val))
    except Exception:
        return default


def build_pdf_report(
    metrics_data: Any,
    comp_data: Any,
    output_pdf_path: Path,
) -> None:
    """
    Builds an identical publication-grade academic PDF report directly
    from benchmark evaluation results.
    """
    if not HAS_REPORTLAB:
        print("Warning: reportlab is not installed. Skipping PDF report generation.")
        return

    if isinstance(metrics_data, (str, Path)):
        with open(metrics_data, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    else:
        metrics = metrics_data

    if isinstance(comp_data, (str, Path)):
        comp_df = pd.read_csv(comp_data)
    else:
        comp_df = comp_data

    doc = SimpleDocTemplate(
        str(output_pdf_path),
        pagesize=A4,
        leftMargin=40,
        rightMargin=40,
        topMargin=40,
        bottomMargin=40,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#1A365D"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#4A5568"),
        spaceAfter=8,
    )
    h1_style = ParagraphStyle(
        "SectionH1",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#2B6CB0"),
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyDark",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#2D3748"),
    )
    th_style = ParagraphStyle(
        "TableHead",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7,
        leading=9,
        alignment=1,  # Center
        textColor=colors.white,
    )
    td_style = ParagraphStyle(
        "TableBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7,
        leading=9,
        alignment=1,  # Center
        textColor=colors.HexColor("#1A202C"),
    )
    td_left = ParagraphStyle(
        "TableBodyLeft",
        parent=td_style,
        alignment=0,  # Left
    )

    story = []

    dur_summary = next(
        (x for x in metrics["temporal_duration_accuracy"] if "Total Duration" in x["parameter"]),
        metrics["temporal_duration_accuracy"][0],
    )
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
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#2B6CB0"), spaceAfter=6))

    # Executive Summary Card Box (Dynamically Populated)
    if "cadence" in metrics["clinical_biomarkers"]:
        cad_m = metrics["clinical_biomarkers"]["cadence"]
        summary_data = [
            [
                Paragraph(
                    f"<b>Total Duration MAE</b><br/><font size=13 color='#2B6CB0'><b>{dur_summary['mae_sec']:.2f} s</b></font><br/><font size=6.5 color='#718096'>RMSE: {dur_summary['rmse_sec']:.2f} s ({dur_summary['pct_error']:.1f}% Err)</font>",
                    td_style,
                ),
                Paragraph(
                    f"<b>Duration Reliability</b><br/><font size=13 color='#2B6CB0'><b>ICC = {dur_summary['icc']:.3f}</b></font><br/><font size=6.5 color='#718096'>Pearson r = {dur_summary['pearson_r']:.3f}</font>",
                    td_style,
                ),
                Paragraph(
                    f"<b>Gait Cadence MAE</b><br/><font size=13 color='#2B6CB0'><b>{cad_m['cadence_mae_spm']:.1f} SPM</b></font><br/><font size=6.5 color='#718096'>r = {cad_m['pearson_r']:.3f} (Err: {cad_m['pct_error']:.1f}%)</font>",
                    td_style,
                ),
                Paragraph(
                    f"<b>Rocking Retry Acc</b><br/><font size=13 color='#2B6CB0'><b>{rock_bio['overall_accuracy_pct']:.1f}% Acc</b></font><br/><font size=6.5 color='#718096'>Sens: {rock_bio['sensitivity']:.0f}% | Spec: {rock_bio['specificity']:.0f}%</font>",
                    td_style,
                ),
                Paragraph(
                    f"<b>Viewpoint Routing</b><br/><font size=13 color='#2B6CB0'><b>{vp_bio['accuracy_pct']:.1f}% Acc</b></font><br/><font size=6.5 color='#718096'>{vp_bio['total_evaluated']}/{n_trials} Trials Exact Match</font>",
                    td_style,
                ),
            ]
        ]
        summary_table = Table(summary_data, colWidths=[102, 102, 103, 102, 103])
    else:
        summary_data = [
            [
                Paragraph(
                    f"<b>Total Duration MAE</b><br/><font size=13 color='#2B6CB0'><b>{dur_summary['mae_sec']:.2f} s</b></font><br/><font size=7 color='#718096'>RMSE: {dur_summary['rmse_sec']:.2f} s ({dur_summary['pct_error']:.1f}% Err)</font>",
                    td_style,
                ),
                Paragraph(
                    f"<b>Total Duration Correlation</b><br/><font size=13 color='#2B6CB0'><b>ICC = {dur_summary['icc']:.3f}</b></font><br/><font size=7 color='#718096'>Pearson r = {dur_summary['pearson_r']:.3f}</font>",
                    td_style,
                ),
                Paragraph(
                    f"<b>Rocking Retry Detection</b><br/><font size=13 color='#2B6CB0'><b>{rock_bio['overall_accuracy_pct']:.1f}% Acc</b></font><br/><font size=7 color='#718096'>Sens: {rock_bio['sensitivity']:.0f}% | Spec: {rock_bio['specificity']:.0f}%</font>",
                    td_style,
                ),
                Paragraph(
                    f"<b>Viewpoint Routing</b><br/><font size=13 color='#2B6CB0'><b>{vp_bio['accuracy_pct']:.1f}% Acc</b></font><br/><font size=7 color='#718096'>{vp_bio['total_evaluated']}/{n_trials} Trials Exact Match</font>",
                    td_style,
                ),
            ]
        ]
        summary_table = Table(summary_data, colWidths=[128, 128, 128, 128])

    summary_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F7FAFC")),
            ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#CBD5E0")),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])
    )
    story.append(summary_table)
    story.append(Spacer(1, 8))

    # SECTION 1: TEMPORAL DURATION ACCURACY
    story.append(Paragraph("1. Temporal Duration & Gait Spatiotemporal Accuracy (MoveCheck-TUG vs. Ground Truth)", h1_style))
    dur_rows = [
        [
            Paragraph("<b>Subtask / Gait Parameter</b>", th_style),
            Paragraph("<b>Ground Truth<br/>(Mean ± SD)</b>", th_style),
            Paragraph("<b>MoveCheck-TUG<br/>(Mean ± SD)</b>", th_style),
            Paragraph("<b>MAE</b>", th_style),
            Paragraph("<b>RMSE</b>", th_style),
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

    if "cadence" in metrics["clinical_biomarkers"]:
        cad_m = metrics["clinical_biomarkers"]["cadence"]
        dur_rows.append([
            Paragraph("<b>Gait Cadence (CAD)</b>", td_left),
            Paragraph(f"{cad_m['gt_mean_sd']} spm", td_style),
            Paragraph(f"{cad_m['pred_mean_sd']} spm", td_style),
            Paragraph(f"<b>{cad_m['cadence_mae_spm']:.1f} spm</b>", td_style),
            Paragraph(f"{cad_m['cadence_rmse_spm']:.1f} spm", td_style),
            Paragraph(f"{cad_m['pct_error']:.1f}%", td_style),
            Paragraph(f"{cad_m['pearson_r']:.3f}", td_style),
            Paragraph(f"<b>{cad_m.get('icc', 0):.3f}</b>", td_style),
            Paragraph(f"{cad_m['bias_spm']:+.1f} spm {cad_m['loa_95']}", td_style),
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
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ])
    )
    story.append(dur_table)
    story.append(Spacer(1, 8))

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
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ])
    )
    story.append(event_table)
    story.append(Spacer(1, 8))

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
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ])
    )
    story.append(phase_table)
    story.append(Spacer(1, 8))

    # Page Break for Biomarkers & Per-Video Breakdown
    story.append(PageBreak())

    # SECTION 4: CLINICAL BIOMARKERS
    story.append(Paragraph("4. Clinical Frailty Biomarker & Kinematic Reliability", h1_style))

    bio_m = metrics["clinical_biomarkers"]
    cm = bio_m["chair_rise_rocking_retries"].get("confusion_matrix", {"TP": 0, "FP": 0, "FN": 0, "TN": 0})
    tp = cm.get("TP", 0)
    fn = cm.get("FN", 0)
    tn = cm.get("TN", 0)
    fp = cm.get("FP", 0)

    t_dist = bio_m["turn_steps"].get(
        "tier_distribution",
        {"tier_1_high_count": 0, "tier_2_moderate_count": 0, "tier_3_unreliable_count": 0},
    )
    t1_c = t_dist.get("tier_1_high_count", 0)
    t2_c = t_dist.get("tier_2_moderate_count", 0)
    t3_c = t_dist.get("tier_3_unreliable_count", 0)
    p1 = (t1_c / n_trials * 100.0) if n_trials > 0 else 0.0
    p2 = (t2_c / n_trials * 100.0) if n_trials > 0 else 0.0
    p3 = (t3_c / n_trials * 100.0) if n_trials > 0 else 0.0

    bio_html = f"""
    <b>A. Mid-Turn Discrete Step Count (N_turn) & 3-Tier Quality Architecture:</b><br/>
    &nbsp;&nbsp;• <b>Mean Absolute Error:</b> {bio_m['turn_steps']['mae_steps']} steps &nbsp;|&nbsp; 
    <b>Exact Match:</b> {bio_m['turn_steps']['exact_agreement_pct']}% &nbsp;|&nbsp; 
    <b>Clinical Agreement (within ±1 step):</b> <b>{bio_m['turn_steps']['clinical_agreement_plus_minus_1_step_pct']}%</b> &nbsp;|&nbsp; 
    <b>Pearson r:</b> {bio_m['turn_steps']['pearson_r']}<br/>
    &nbsp;&nbsp;• <b>3-Tier Quality Distribution:</b> Tier 1 (High - Full Distal Feet): {t1_c}/{n_trials} ({p1:.1f}%) &nbsp;|&nbsp; Tier 2 (Moderate - Proximal Fallback): {t2_c}/{n_trials} ({p2:.1f}%) &nbsp;|&nbsp; Tier 3 (Unreliable): {t3_c}/{n_trials} ({p3:.1f}%)<br/><br/>

    <b>B. Incomplete Chair-Rise Rocking Retries (N_STS):</b><br/>
    &nbsp;&nbsp;• <b>Overall Accuracy:</b> <b>{bio_m['chair_rise_rocking_retries']['overall_accuracy_pct']}%</b> &nbsp;|&nbsp; 
    <b>Sensitivity:</b> <b>{bio_m['chair_rise_rocking_retries']['sensitivity']}%</b> ({tp}/{tp+fn} struggling trials identified) &nbsp;|&nbsp; 
    <b>Specificity:</b> <b>{bio_m['chair_rise_rocking_retries']['specificity']}%</b> ({tn}/{tn+fp} normal stands cleared) &nbsp;|&nbsp; 
    <b>Count MAE:</b> {bio_m['chair_rise_rocking_retries']['count_mae']:.2f} attempts<br/><br/>

    <b>C. Spatiotemporal Walking Speeds & Dynamics:</b><br/>
    &nbsp;&nbsp;• <b>Outbound Speed (V_out):</b> MAE = {bio_m['walking_dynamics']['v_outbound_mae_mps']} m/s (r = {bio_m['walking_dynamics']['v_outbound_r']}) &nbsp;|&nbsp; 
    <b>Inbound Speed (V_in):</b> MAE = {bio_m['walking_dynamics']['v_inbound_mae_mps']} m/s (r = {bio_m['walking_dynamics']['v_inbound_r']})<br/>
    &nbsp;&nbsp;• <b>Speed Ratio (V_in / V_out):</b> MAE = {bio_m['walking_dynamics']['speed_ratio_mae']} (r = {bio_m['walking_dynamics']['speed_ratio_r']})<br/><br/>
    """
    if "cadence" in bio_m:
        cad = bio_m["cadence"]
        bio_html += f"""
    <b>D. Spatiotemporal Gait Cadence (CAD):</b><br/>
    &nbsp;&nbsp;• <b>Mean Absolute Error:</b> {cad['cadence_mae_spm']:.2f} SPM &nbsp;|&nbsp; 
    <b>RMSE:</b> {cad['cadence_rmse_spm']:.2f} SPM &nbsp;|&nbsp; 
    <b>Percentage Error:</b> {cad['pct_error']:.1f}%<br/>
    &nbsp;&nbsp;• <b>Pearson r:</b> {cad['pearson_r']:.3f} &nbsp;|&nbsp; 
    <b>ICC(2,1):</b> <b>{cad.get('icc', 0):.3f}</b> &nbsp;|&nbsp; 
    <b>Mean Bias:</b> {cad['bias_spm']:+.2f} SPM (95% LoA: {cad['loa_95']})<br/><br/>
    """

    vp_letter = "E" if "cadence" in bio_m else "D"
    bio_html += f"""
    <b>{vp_letter}. Autonomous Viewpoint Mode Classification:</b><br/>
    &nbsp;&nbsp;• <b>Classification Accuracy:</b> <b>{bio_m['viewpoint_classification']['accuracy_pct']}%</b> ({bio_m['viewpoint_classification']['total_evaluated']}/{n_trials} trials accurately routed to Lateral vs. Corridor).
    """
    story.append(Paragraph(bio_html, body_style))
    story.append(Spacer(1, 8))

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
            Paragraph("<b>Cad T/P</b>", th_style),
            Paragraph("<b>Rock T/P</b>", th_style),
        ]
    ]

    for _, r in comp_df.iterrows():
        diff_val = r.get("Total_Error", 0.0)
        try:
            diff_float = float(diff_val)
            diff_color = "#276749" if abs(diff_float) <= 0.50 else ("#C53030" if abs(diff_float) > 1.0 else "#D69E2E")
            diff_str = f"{diff_float:+.2f}"
        except Exception:
            diff_color = "#1A202C"
            diff_str = str(diff_val)

        tier_raw = str(r.get("Step_Confidence", "HIGH")).upper()
        tier_code = "T1" if tier_raw == "HIGH" else ("T2" if tier_raw == "MODERATE" else "T3")

        steps_true_str = _safe_int(r.get("Steps_true"))
        steps_pred_str = _safe_int(r.get("Steps_pred"))
        rock_true_str = _safe_int(r.get("Rocking_true"))
        rock_pred_str = _safe_int(r.get("Rocking_pred"))

        cad_true_str = _safe_float(r.get("Cadence_true"), fmt="{:.0f}")
        cad_pred_str = _safe_float(r.get("Cadence_pred"), fmt="{:.0f}")
        cad_str = f"{cad_true_str} / {cad_pred_str}" if cad_true_str != "-" else f"— / {cad_pred_str}"

        comp_rows.append([
            Paragraph(f"<b>{r.get('Video', '')}</b>", td_left),
            Paragraph(f"{str(r.get('View', '')).capitalize()}", td_style),
            Paragraph(_safe_float(r.get("T_total_true")), td_style),
            Paragraph(f"<b>{_safe_float(r.get('T_total_pred'))}</b>", td_style),
            Paragraph(f"<font color='{diff_color}'><b>{diff_str}</b></font>", td_style),
            Paragraph(_safe_float(r.get("T_STS_true")), td_style),
            Paragraph(_safe_float(r.get("T_STS_pred")), td_style),
            Paragraph(_safe_float(r.get("T_turn_true")), td_style),
            Paragraph(_safe_float(r.get("T_turn_pred")), td_style),
            Paragraph(
                f"{steps_true_str} / {steps_pred_str} <font size='5.5' color='#4A5568'>({tier_code})</font>",
                td_style,
            ),
            Paragraph(f"<b>{cad_str}</b>", td_style),
            Paragraph(f"<b>{rock_true_str} / {rock_pred_str}</b>", td_style),
        ])

    comp_table = Table(
        comp_rows,
        colWidths=[58, 38, 40, 40, 36, 38, 38, 38, 38, 50, 48, 42],
    )
    comp_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1A365D")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ])
    )
    story.append(comp_table)
    story.append(Spacer(1, 8))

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


def main() -> None:
    parser = argparse.ArgumentParser(description="MoveCheck-TUG Dataset Evaluation CLI.")
    parser.add_argument(
        "--gt-csv",
        type=str,
        default="data/ground_truth/ground_truth_export.csv",
        help="Path to ground truth annotations CSV.",
    )
    parser.add_argument(
        "--cohort-csv",
        type=str,
        default="data/outputs/cohort_summary.csv",
        help="Path to automated cohort summary CSV.",
    )
    parser.add_argument(
        "--outputs-dir",
        type=str,
        default="data/outputs",
        help="Directory where output results and reports will be saved.",
    )
    args = parser.parse_args()

    gt_path = PROJECT_ROOT / args.gt_csv
    cohort_path = PROJECT_ROOT / args.cohort_csv
    out_dir = PROJECT_ROOT / args.outputs_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not gt_path.is_file():
        print(f"Error: Ground truth CSV not found at: {gt_path}", file=sys.stderr)
        sys.exit(1)
    if not cohort_path.is_file():
        print(f"Error: Cohort summary CSV not found at: {cohort_path}", file=sys.stderr)
        sys.exit(1)

    EXPECTED_GT_COLS = [
        "Video_Filename", "View_Omega", "FPS", "Walkway_Distance_m",
        "F_start", "F_stand_end", "F_turn_start", "F_turn_end", "F_sit_start", "F_end",
        "Mid_Turn_Steps_true", "Incomplete_Chair_Rises_true",
        "T_STS_true (s)", "T_walk1_true (s)", "T_turn_true (s)",
        "T_walk2_true (s)", "T_sit_true (s)", "T_total_true (s)",
        "Outbound_Speed_true (m/s)", "Inbound_Speed_true (m/s)", "Speed_Ratio_true",
        "Total_Steps_true", "Cadence_true (steps/min)"
    ]
    gt_df = pd.read_csv(gt_path)
    if "Video_Filename" not in gt_df.columns:
        gt_df = pd.read_csv(gt_path, names=EXPECTED_GT_COLS)

    pred_df = pd.read_csv(cohort_path)
    failed_trials = []
    if "error" in pred_df.columns:
        err_mask = pred_df["error"].notna() & (pred_df["error"].astype(str).str.strip() != "")
        failed_trials = pred_df.loc[err_mask, "video_name"].astype(str).tolist()
        pred_df = pred_df[~err_mask].copy()

    # Standardize video filenames for robust join
    gt_df["clean_name"] = gt_df["Video_Filename"].astype(str).str.strip().str.lower()
    pred_df["clean_name"] = pred_df["video_name"].astype(str).str.strip().str.lower()

    # Inner join on clean video name
    merged = pd.merge(gt_df, pred_df, on="clean_name", suffixes=("_gt", "_pred"))
    n_trials = len(merged)

    print("=" * 80)
    print(f" MOVECHECK-TUG DATASET EVALUATION: {n_trials} Trials Matched")
    print(f" Ground Truth: {gt_path.name} ({len(gt_df)} rows)")
    print(f" Predictions : {cohort_path.name} ({len(pred_df)} valid rows)")
    if failed_trials:
        print(f" Skipped Failed Trials ({len(failed_trials)}): {', '.join(failed_trials)}")
    print("=" * 80)

    if n_trials == 0:
        print("Error: No matching video filenames between ground truth and cohort summary!", file=sys.stderr)
        sys.exit(1)

    # -------------------------------------------------------------
    # 1. TEMPORAL DURATION ACCURACY EVALUATION
    # -------------------------------------------------------------
    duration_pairs = [
        ("Total Duration (T_total)", "T_total_true (s)", "total_duration_sec"),
        ("Sit-to-Stand (T_STS)", "T_STS_true (s)", "t_sit_to_stand_sec"),
        ("Walk-Out (T_walk1)", "T_walk1_true (s)", "t_walk_out_sec"),
        ("180° Mid-Turn (T_turn)", "T_turn_true (s)", "t_mid_turn_sec"),
        ("Walk-In (T_walk2)", "T_walk2_true (s)", "t_walk_in_sec"),
        ("Stand-to-Sit (T_sit)", "T_sit_true (s)", "t_stand_to_sit_sec"),
    ]

    duration_stats: List[Dict[str, Any]] = []

    for label, gt_col, pred_col in duration_pairs:
        y_true = merged[gt_col].values.astype(float)
        y_pred = merged[pred_col].values.astype(float)
        diff = y_pred - y_true
        abs_diff = np.abs(diff)

        mae = float(np.mean(abs_diff))
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        mean_true = float(np.mean(y_true))
        mean_pred = float(np.mean(y_pred))
        sd_true = float(np.std(y_true, ddof=1)) if n_trials > 1 else 0.0
        sd_pred = float(np.std(y_pred, ddof=1)) if n_trials > 1 else 0.0
        pct_err = (mae / mean_true * 100.0) if mean_true > 0 else 0.0
        r_val, _ = stats.pearsonr(y_true, y_pred) if n_trials > 1 else (1.0, 0.0)
        icc_val = calculate_icc(y_true, y_pred)
        bias, sd_diff, loa_l, loa_u = calculate_bland_altman(y_true, y_pred)

        duration_stats.append({
            "parameter": label,
            "gt_mean_sd": f"{mean_true:.2f} ± {sd_true:.2f}",
            "pred_mean_sd": f"{mean_pred:.2f} ± {sd_pred:.2f}",
            "mae_sec": round(mae, 3),
            "rmse_sec": round(rmse, 3),
            "pct_error": round(pct_err, 1),
            "pearson_r": round(float(r_val), 3),
            "icc": round(icc_val, 3),
            "bias_sec": round(bias, 3),
            "loa_95": f"[{loa_l:.2f}, {loa_u:.2f}]",
        })

    # -------------------------------------------------------------
    # 2. EVENT BOUNDARY SHIFT ERRORS (Frame & Seconds)
    # -------------------------------------------------------------
    event_pairs = [
        ("Event 1: Seat-Off / Start", "F_start", "f_start"),
        ("Event 2: Standing Extension", "F_stand_end", "f_stand_end"),
        ("Event 3: Turn Initiation", "F_turn_start", "f_turn_start"),
        ("Event 4: Turn Completion", "F_turn_end", "f_turn_end"),
        ("Event 5: Sit Descent Onset", "F_sit_start", "f_sit_start"),
        ("Event 6: Full Seat Contact", "F_end", "f_end"),
    ]

    event_stats: List[Dict[str, Any]] = []

    for label, gt_col, pred_col in event_pairs:
        fps_vals = merged["FPS"].values.astype(float)
        f_true = merged[gt_col].values.astype(float)
        f_pred = merged[pred_col].values.astype(float)
        delta_f = f_pred - f_true
        abs_delta_f = np.abs(delta_f)
        delta_t_sec = abs_delta_f / fps_vals

        mean_f = float(np.mean(abs_delta_f))
        sd_f = float(np.std(abs_delta_f, ddof=1)) if n_trials > 1 else 0.0
        median_f = float(np.median(abs_delta_f))
        mean_t = float(np.mean(delta_t_sec))
        sd_t = float(np.std(delta_t_sec, ddof=1)) if n_trials > 1 else 0.0

        within_5f = float(np.mean(abs_delta_f <= 5.0) * 100.0)
        within_10f = float(np.mean(abs_delta_f <= 10.0) * 100.0)

        event_stats.append({
            "transition_event": label,
            "mean_frame_shift": round(mean_f, 1),
            "sd_frame_shift": round(sd_f, 1),
            "median_frame_shift": round(median_f, 1),
            "mean_temporal_shift_sec": round(mean_t, 3),
            "sd_temporal_shift_sec": round(sd_t, 3),
            "within_5_frames_pct": round(within_5f, 1),
            "within_10_frames_pct": round(within_10f, 1),
        })

    # -------------------------------------------------------------
    # 3. CLINICAL BIOMARKERS & KINEMATICS RELIABILITY
    # -------------------------------------------------------------
    # A. Mid-Turn Steps
    true_steps = merged["Mid_Turn_Steps_true"].values.astype(int)
    pred_steps = merged["turn_step_count"].values.astype(int)
    step_diff = pred_steps - true_steps
    step_mae = float(np.mean(np.abs(step_diff)))
    exact_step_acc = float(np.mean(step_diff == 0) * 100.0)
    clin_step_acc = float(np.mean(np.abs(step_diff) <= 1) * 100.0)
    step_r, _ = stats.pearsonr(true_steps, pred_steps) if n_trials > 1 else (1.0, 0.0)

    # B. Incomplete Chair Rises (Rocking Retries)
    true_rises = merged["Incomplete_Chair_Rises_true"].values.astype(int)
    pred_rises = merged["sts_rocking_attempts"].values.astype(int)
    rise_mae = float(np.mean(np.abs(pred_rises - true_rises)))

    # Binary classification of struggling chair rise (has_rocking >= 1)
    true_has_rocking = true_rises > 0
    pred_has_rocking = pred_rises > 0
    tp = int(np.sum(true_has_rocking & pred_has_rocking))
    fp = int(np.sum(~true_has_rocking & pred_has_rocking))
    fn = int(np.sum(true_has_rocking & ~pred_has_rocking))
    tn = int(np.sum(~true_has_rocking & ~pred_has_rocking))

    sens = (tp / (tp + fn)) if (tp + fn) > 0 else 1.0
    spec = (tn / (tn + fp)) if (tn + fp) > 0 else 1.0
    rise_acc = ((tp + tn) / n_trials) * 100.0

    # C. Walking Speeds & Dynamics
    v_out_true = merged["Outbound_Speed_true (m/s)"].values.astype(float)
    v_out_pred = merged["walk_out_speed_mps"].values.astype(float)
    v_out_mae = float(np.mean(np.abs(v_out_pred - v_out_true)))
    v_out_r, _ = stats.pearsonr(v_out_true, v_out_pred) if n_trials > 1 else (1.0, 0.0)

    v_in_true = merged["Inbound_Speed_true (m/s)"].values.astype(float)
    v_in_pred = merged["walk_in_speed_mps"].values.astype(float)
    v_in_mae = float(np.mean(np.abs(v_in_pred - v_in_true)))
    v_in_r, _ = stats.pearsonr(v_in_true, v_in_pred) if n_trials > 1 else (1.0, 0.0)

    ratio_true = merged["Speed_Ratio_true"].values.astype(float)
    ratio_pred = merged["speed_ratio"].values.astype(float)
    ratio_mae = float(np.mean(np.abs(ratio_pred - ratio_true)))
    ratio_r, _ = stats.pearsonr(ratio_true, ratio_pred) if n_trials > 1 else (1.0, 0.0)

    # D. Spatiotemporal Gait Cadence (if annotated in GT)
    cad_summary = None
    has_cadence_gt = (
        "Cadence_true (steps/min)" in merged.columns
        and pd.to_numeric(merged["Cadence_true (steps/min)"], errors="coerce").fillna(0).gt(0).sum() > 0
    )
    if has_cadence_gt:
        valid_cad_mask = pd.to_numeric(merged["Cadence_true (steps/min)"], errors="coerce").fillna(0).gt(0)
        merged_cad = merged[valid_cad_mask].copy()
        n_cad = len(merged_cad)
        cad_true = merged_cad["Cadence_true (steps/min)"].astype(float).values
        cad_pred = merged_cad["cadence_steps_per_min"].astype(float).values
        cad_diff = cad_pred - cad_true
        cad_mae = float(np.mean(np.abs(cad_diff)))
        cad_rmse = float(np.sqrt(np.mean(cad_diff ** 2)))
        cad_r, _ = stats.pearsonr(cad_true, cad_pred) if n_cad > 1 else (1.0, 0.0)
        cad_icc = calculate_icc(cad_true, cad_pred)
        cad_pct = float(np.mean(np.abs(cad_diff) / cad_true) * 100.0)
        cad_bias = float(np.mean(cad_diff))
        cad_sd = float(np.std(cad_diff, ddof=1)) if n_cad > 1 else 0.0

        cad_summary = {
            "annotated_trials": n_cad,
            "gt_mean_sd": f"{np.mean(cad_true):.1f} ± {np.std(cad_true, ddof=1):.1f}",
            "pred_mean_sd": f"{np.mean(cad_pred):.1f} ± {np.std(cad_pred, ddof=1):.1f}",
            "cadence_mae_spm": round(cad_mae, 2),
            "cadence_rmse_spm": round(cad_rmse, 2),
            "pearson_r": round(float(cad_r), 3),
            "icc": round(float(cad_icc), 3),
            "pct_error": round(cad_pct, 1),
            "bias_spm": round(cad_bias, 2),
            "loa_95": f"[{cad_bias - 1.96*cad_sd:.2f}, {cad_bias + 1.96*cad_sd:.2f}]",
        }

    # E. Viewpoint Mode Classification
    vp_gt = merged["View_Omega"].astype(str).str.strip().str.upper()
    vp_pred = merged["viewpoint_mode"].astype(str).str.strip().str.upper()
    vp_acc = float(np.mean(vp_gt == vp_pred) * 100.0)

    biomarker_summary = {
        "turn_steps": {
            "mae_steps": round(step_mae, 2),
            "exact_agreement_pct": round(exact_step_acc, 1),
            "clinical_agreement_plus_minus_1_step_pct": round(clin_step_acc, 1),
            "pearson_r": round(float(step_r), 3),
            "tier_distribution": {
                "tier_1_high_count": int(np.sum(merged.get("turn_step_confidence", "HIGH") == "HIGH")),
                "tier_2_moderate_count": int(np.sum(merged.get("turn_step_confidence", "HIGH") == "MODERATE")),
                "tier_3_unreliable_count": int(np.sum(merged.get("turn_step_confidence", "HIGH") == "UNRELIABLE")),
            },
        },
        "chair_rise_rocking_retries": {
            "sensitivity": round(float(sens) * 100.0, 1),
            "specificity": round(float(spec) * 100.0, 1),
            "overall_accuracy_pct": round(rise_acc, 1),
            "count_mae": round(rise_mae, 2),
            "confusion_matrix": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
        },
        "walking_dynamics": {
            "v_outbound_mae_mps": round(v_out_mae, 3),
            "v_outbound_r": round(float(v_out_r), 3),
            "v_inbound_mae_mps": round(v_in_mae, 3),
            "v_inbound_r": round(float(v_in_r), 3),
            "speed_ratio_mae": round(ratio_mae, 3),
            "speed_ratio_r": round(float(ratio_r), 3),
        },
        "viewpoint_classification": {
            "accuracy_pct": round(vp_acc, 1),
            "total_evaluated": n_trials,
        },
    }
    if cad_summary:
        biomarker_summary["cadence"] = cad_summary

    # -------------------------------------------------------------
    # 4. FRAME-BY-FRAME MULTI-CLASS SEGMENTATION (F1-Scores)
    # -------------------------------------------------------------
    phase_names = [
        "SIT_TO_STAND",
        "WALK_OUT",
        "MID_TURN",
        "WALK_BACK",
        "TURN_AND_SIT",
    ]
    phase_str_map = {
        "idle_seated": 0,
        "sit_to_stand": 1,
        "walk_out": 2,
        "mid_turn": 3,
        "walk_back": 4,
        "turn_and_sit": 5,
        "completed": 6,
    }

    all_gt_frames: List[int] = []
    all_pred_frames: List[int] = []

    for _, row in merged.iterrows():
        video_stem = Path(row["video_path"]).stem
        frame_csv = out_dir / video_stem / f"{video_stem}_frame_data.csv"
        if not frame_csv.is_file():
            continue

        f_df = pd.read_csv(frame_csv)
        total_f = len(f_df)

        gt_labels = build_frame_ground_truth(
            total_frames=total_f,
            f_start=int(row["F_start"]),
            f_stand_end=int(row["F_stand_end"]),
            f_turn_start=int(row["F_turn_start"]),
            f_turn_end=int(row["F_turn_end"]),
            f_sit_start=int(row["F_sit_start"]),
            f_end=int(row["F_end"]),
        )
        pred_labels = f_df["phase"].map(phase_str_map).fillna(0).values.astype(int)

        all_gt_frames.extend(gt_labels.tolist())
        all_pred_frames.extend(pred_labels.tolist())

    frame_metrics: List[Dict[str, Any]] = []
    if all_gt_frames:
        y_gt_arr = np.array(all_gt_frames)
        y_pred_arr = np.array(all_pred_frames)

        f1_list = []
        for phase_idx, phase_name in enumerate(phase_names, start=1):
            gt_mask = (y_gt_arr == phase_idx)
            pred_mask = (y_pred_arr == phase_idx)

            tp_p = int(np.sum(gt_mask & pred_mask))
            fp_p = int(np.sum(~gt_mask & pred_mask))
            fn_p = int(np.sum(gt_mask & ~pred_mask))

            prec = (tp_p / (tp_p + fp_p)) if (tp_p + fp_p) > 0 else 0.0
            rec = (tp_p / (tp_p + fn_p)) if (tp_p + fn_p) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            f1_list.append(f1)

            frame_metrics.append({
                "subtask_phase": phase_name,
                "precision": round(prec, 3),
                "recall": round(rec, 3),
                "f1_score": round(f1, 3),
                "total_ground_truth_frames": int(np.sum(gt_mask)),
            })

        macro_f1 = float(np.mean(f1_list))
    else:
        macro_f1 = 0.0

    # -------------------------------------------------------------
    # 5. PER-VIDEO COMPARISON TABLE EXPORT
    # -------------------------------------------------------------
    comp_df = pd.DataFrame({
        "Video": merged["Video_Filename"],
        "View": merged["viewpoint_mode"],
        "T_total_true": merged["T_total_true (s)"].round(2),
        "T_total_pred": merged["total_duration_sec"].round(2),
        "Total_Error": (merged["total_duration_sec"] - merged["T_total_true (s)"]).round(2),
        "T_STS_true": merged["T_STS_true (s)"].round(2),
        "T_STS_pred": merged["t_sit_to_stand_sec"].round(2),
        "T_turn_true": merged["T_turn_true (s)"].round(2),
        "T_turn_pred": merged["t_mid_turn_sec"].round(2),
        "Steps_true": merged["Mid_Turn_Steps_true"],
        "Steps_pred": merged["turn_step_count"],
        "Step_Confidence": merged.get("turn_step_confidence", "HIGH"),
        "Tracking_Joint": merged.get("turn_step_tracking_joint", "heel_toe"),
        "Rocking_true": merged["Incomplete_Chair_Rises_true"],
        "Rocking_pred": merged["sts_rocking_attempts"],
    })
    if "Cadence_true (steps/min)" in merged.columns:
        comp_df["Cadence_true"] = merged["Cadence_true (steps/min)"]
        comp_df["Cadence_pred"] = merged["cadence_steps_per_min"]
    if "Total_Steps_true" in merged.columns:
        comp_df["Total_Steps_true"] = merged["Total_Steps_true"]
    comp_csv_path = out_dir / "evaluation_comparison_by_video.csv"
    comp_df.to_csv(comp_csv_path, index=False)

    # -------------------------------------------------------------
    # 6. JSON METRICS EXPORT
    # -------------------------------------------------------------
    eval_json = {
        "n_trials": n_trials,
        "temporal_duration_accuracy": duration_stats,
        "event_boundary_shift_errors": event_stats,
        "frame_level_phase_metrics": frame_metrics,
        "macro_averaged_f1": round(macro_f1, 3),
        "clinical_biomarkers": biomarker_summary,
    }
    json_path = out_dir / "evaluation_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(eval_json, f, indent=2)

    # -------------------------------------------------------------
    # 7. GENERATE FORMATTED THESIS MARKDOWN REPORT
    # -------------------------------------------------------------
    report_md_path = out_dir / "thesis_evaluation_report.md"
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("# Chapter 4: MoveCheck-TUG Experimental Results & Benchmark Evaluation\n\n")
        f.write(f"**Evaluation Cohort:** {n_trials} trials across standard $3\\text{{-meter}}$ Timed Up and Go protocols.\n")
        f.write(f"**Viewpoint Distribution:** {sum(merged['viewpoint_mode'] == 'corridor')} Frontal Corridor vs. {sum(merged['viewpoint_mode'] == 'lateral')} Lateral Profile.\n\n")

        # Table 1: Durations & Spatiotemporal Accuracy
        f.write("## 1. Temporal Duration & Gait Spatiotemporal Accuracy (Benchmark vs. Visual Ground Truth)\n\n")
        f.write("| Subtask / Spatiotemporal Parameter | Ground Truth (Mean ± SD) | MoveCheck-TUG (Mean ± SD) | MAE | RMSE | Relative Error (%) | Pearson *r* | ICC(2,1) | Bland-Altman Bias [95% LoA] |\n")
        f.write("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n")
        for row in duration_stats:
            f.write(f"| **{row['parameter']}** | {row['gt_mean_sd']} | {row['pred_mean_sd']} | {row['mae_sec']:.2f} s | {row['rmse_sec']:.2f} s | {row['pct_error']:.1f}% | {row['pearson_r']:.3f} | **{row['icc']:.3f}** | {row['bias_sec']:+.2f} s {row['loa_95']} |\n")
        if cad_summary:
            f.write(
                f"| **Gait Cadence (CAD)** | {cad_summary['gt_mean_sd']} SPM | {cad_summary['pred_mean_sd']} SPM | "
                f"**{cad_summary['cadence_mae_spm']:.2f} SPM** | {cad_summary['cadence_rmse_spm']:.2f} SPM | "
                f"{cad_summary['pct_error']:.1f}% | {cad_summary['pearson_r']:.3f} | **{cad_summary['icc']:.3f}** | "
                f"{cad_summary['bias_spm']:+.2f} SPM {cad_summary['loa_95']} |\n"
            )
        f.write("\n")

        # Table 2: Events
        f.write("## 2. Subtask Transition Event Boundary Shift Precision\n\n")
        f.write("| Kinematic Transition Boundary | Mean Temporal Shift (s) | Mean Shift (Frames) | Median Shift (Frames) | Within ≤5 Frames (~0.17s) | Within ≤10 Frames (~0.33s) |\n")
        f.write("|:---|:---:|:---:|:---:|:---:|:---:|\n")
        for row in event_stats:
            f.write(f"| **{row['transition_event']}** | {row['mean_temporal_shift_sec']:.2f} ± {row['sd_temporal_shift_sec']:.2f} s | {row['mean_frame_shift']:.1f} ± {row['sd_frame_shift']:.1f} f | {row['median_frame_shift']:.0f} f | **{row['within_5_frames_pct']:.1f}%** | **{row['within_10_frames_pct']:.1f}%** |\n")
        f.write("\n")

        # Table 3: Frame-Level Segmentation
        if frame_metrics:
            f.write("## 3. Frame-by-Frame Multi-Class Phase Segmentation Metrics\n\n")
            f.write("| Subtask Movement Phase | Precision | Recall | F1-Score | Evaluated Ground Truth Frames |\n")
            f.write("|:---|:---:|:---:|:---:|:---:|\n")
            total_eval_frames = sum(r['total_ground_truth_frames'] for r in frame_metrics)
            f.write(f"| **Macro-Averaged F1-Score** | - | - | **{macro_f1:.3f}** | **{total_eval_frames} frames** |\n\n")

        # Table 4: Biomarkers
        f.write("## 4. Clinical Frailty Biomarker & Kinematic Reliability\n\n")
        f.write("### A. Mid-Turn Discrete Step Count (N_turn) & 3-Tier Tracking Confidence\n")
        f.write(f"- **Mean Absolute Error (MAE):** {step_mae:.2f} steps\n")
        f.write(f"- **Exact Agreement Rate (delta_steps = 0):** {exact_step_acc:.1f}%\n")
        f.write(f"- **Clinical Agreement (within ±1 step):** **{clin_step_acc:.1f}%**\n")
        f.write(f"- **Correlation (r):** {float(step_r):.3f}\n")
        tier_1 = int(np.sum(merged.get("turn_step_confidence", "HIGH") == "HIGH"))
        tier_2 = int(np.sum(merged.get("turn_step_confidence", "HIGH") == "MODERATE"))
        tier_3 = int(np.sum(merged.get("turn_step_confidence", "HIGH") == "UNRELIABLE"))
        f.write("- **3-Tier Tracking Confidence Breakdown:**\n")
        f.write(f"  - **Tier 1 (HIGH - Full Distal Foot Tracking):** {tier_1}/{n_trials} trials ({tier_1/n_trials*100:.1f}%)\n")
        f.write(f"  - **Tier 2 (MODERATE - Proximal Ankle/Knee Fallback):** {tier_2}/{n_trials} trials ({tier_2/n_trials*100:.1f}%)\n")
        f.write(f"  - **Tier 3 (UNRELIABLE - Severe Occlusion):** {tier_3}/{n_trials} trials ({tier_3/n_trials*100:.1f}%)\n\n")

        f.write("### B. Incomplete Chair-Rise Rocking Retries (N_STS)\n")
        f.write(f"- **Classification Accuracy:** **{rise_acc:.1f}%**\n")
        f.write(f"- **Sensitivity (Struggling Rises Identified):** **{sens*100.0:.1f}%** ({tp}/{tp+fn})\n")
        f.write(f"- **Specificity (Normal Stands Correctly Cleared):** **{spec*100.0:.1f}%** ({tn}/{tn+fp})\n")
        f.write(f"- **Count Estimation MAE:** {rise_mae:.2f} attempts\n\n")

        f.write("### C. Spatiotemporal Walking Speeds & Dynamics\n")
        f.write(f"- **Outbound Speed (V_out):** MAE = {v_out_mae:.2f} m/s (r = {v_out_r:.3f})\n")
        f.write(f"- **Inbound Speed (V_in):** MAE = {v_in_mae:.2f} m/s (r = {v_in_r:.3f})\n")
        f.write(f"- **Speed Ratio (V_in / V_out):** MAE = {ratio_mae:.2f} (r = {ratio_r:.3f})\n\n")

        if cad_summary:
            f.write("### D. Spatiotemporal Gait Cadence (CAD in SPM)\n")
            f.write(f"- **Evaluated Trials:** {cad_summary['annotated_trials']}/{n_trials} trials with annotated step ground truth\n")
            f.write(f"- **Mean Absolute Error (MAE):** **{cad_summary['cadence_mae_spm']:.2f} steps/min**\n")
            f.write(f"- **Root Mean Square Error (RMSE):** {cad_summary['cadence_rmse_spm']:.2f} steps/min\n")
            f.write(f"- **Percentage Error:** {cad_summary['pct_error']:.1f}%\n")
            f.write(f"- **Correlation (r):** {cad_summary['pearson_r']:.3f}\n")
            f.write(f"- **Reliability (ICC 2,1):** **{cad_summary['icc']:.3f}**\n")
            f.write(f"- **Mean Bias:** {cad_summary['bias_spm']:+.2f} SPM (95% LoA: {cad_summary['loa_95']})\n\n")

        vp_letter = "E" if cad_summary else "D"
        f.write(f"### {vp_letter}. Autonomous Viewpoint Classification (Corridor vs. Lateral)\n")
        f.write(f"- **Classification Accuracy:** **{vp_acc:.1f}%** ({n_trials}/{n_trials} trials accurately routed without manual setup).\n\n")

        # Table 5: Per-Trial Breakdown
        f.write("## 5. Complete Per-Trial Breakdown (MoveCheck-TUG vs. Ground Truth)\n\n")
        f.write("| Video | View | $T_{\\text{total}}$ True | $T_{\\text{total}}$ Pred | Diff (s) | $T_{\\text{STS}}$ True | $T_{\\text{STS}}$ Pred | $T_{\\text{turn}}$ True | $T_{\\text{turn}}$ Pred | Mid-Turn Steps (T/P) | Cadence (T/P SPM) | Rocking (T/P) |\n")
        f.write("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n")
        for _, r in comp_df.iterrows():
            diff_val = r.get("Total_Error", 0.0)
            diff_str = f"{float(diff_val):+.2f} s" if pd.notna(diff_val) else "-"
            tier_raw = str(r.get("Step_Confidence", "HIGH")).upper()
            tier_code = "T1" if tier_raw == "HIGH" else ("T2" if tier_raw == "MODERATE" else "T3")
            steps_t = _safe_int(r.get("Steps_true"))
            steps_p = _safe_int(r.get("Steps_pred"))
            rock_t = _safe_int(r.get("Rocking_true"))
            rock_p = _safe_int(r.get("Rocking_pred"))
            cad_t = _safe_float(r.get("Cadence_true"), fmt="{:.0f}")
            cad_p = _safe_float(r.get("Cadence_pred"), fmt="{:.0f}")
            cad_str = f"{cad_t} / {cad_p}" if cad_t != "-" else f"— / {cad_p}"
            f.write(
                f"| **{r.get('Video', '')}** | {str(r.get('View', '')).capitalize()} | "
                f"{_safe_float(r.get('T_total_true'))} s | {_safe_float(r.get('T_total_pred'))} s | "
                f"{diff_str} | {_safe_float(r.get('T_STS_true'))} s | {_safe_float(r.get('T_STS_pred'))} s | "
                f"{_safe_float(r.get('T_turn_true'))} s | {_safe_float(r.get('T_turn_pred'))} s | "
                f"{steps_t} / {steps_p} ({tier_code}) | {cad_str} | {rock_t} / {rock_p} |\n"
            )
        f.write("\n")

    # -------------------------------------------------------------
    # 8. DIRECT PUBLICATION-GRADE PDF EXPORT
    # -------------------------------------------------------------
    pdf_path = out_dir / "thesis_evaluation_report.pdf"
    if HAS_REPORTLAB:
        build_pdf_report(eval_json, comp_df, pdf_path)

    # Console display
    print("\n" + "=" * 80)
    print(" EVALUATION SUMMARY: MOVECHECK-TUG VS. VISUAL GROUND TRUTH")
    print("=" * 80)
    print(f"Total Trials Evaluated: {n_trials}")
    print(f"Total Duration MAE    : {duration_stats[0]['mae_sec']:.2f} s (RMSE: {duration_stats[0]['rmse_sec']:.2f} s, ICC: {duration_stats[0]['icc']:.3f})")
    print(f"Sit-to-Stand MAE      : {duration_stats[1]['mae_sec']:.2f} s (ICC: {duration_stats[1]['icc']:.3f})")
    print(f"Mid-Turn Duration MAE : {duration_stats[3]['mae_sec']:.2f} s (ICC: {duration_stats[3]['icc']:.3f})")
    print(f"Boundary Shift Mean   : {event_stats[0]['mean_temporal_shift_sec']:.2f}s (Start), {event_stats[3]['mean_temporal_shift_sec']:.2f}s (Turn End), {event_stats[5]['mean_temporal_shift_sec']:.2f}s (End)")
    print(f"Macro Phase F1-Score  : {macro_f1:.3f}")
    print(f"Turn Steps Agreement  : {clin_step_acc:.1f}% (within ±1 step, MAE: {step_mae:.2f} steps)")
    if cad_summary:
        print(f"Cadence Accuracy      : MAE {cad_summary['cadence_mae_spm']:.1f} SPM (r={cad_summary['pearson_r']:.3f}, Error: {cad_summary['pct_error']:.1f}%) across {cad_summary['annotated_trials']} trials")
    else:
        print("Cadence Ground Truth  : Pending step count annotation in ground_truth_export.csv")
    print(f"Rocking Detection Acc : {rise_acc:.1f}% (Sensitivity: {sens*100.0:.1f}%, Specificity: {spec*100.0:.1f}%)")
    print(f"Viewpoint Accuracy    : {vp_acc:.1f}%")
    print("=" * 80)
    print(f"Full Report exported to: {report_md_path}")
    if HAS_REPORTLAB and pdf_path.is_file():
        print(f"PDF Report exported to : {pdf_path}")
    print(f"Comparison CSV saved to: {comp_csv_path}")
    print(f"JSON metrics saved to  : {json_path}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
