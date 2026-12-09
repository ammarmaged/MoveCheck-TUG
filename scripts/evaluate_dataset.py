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
   - Walking Speeds & Speed Ratio (MAE, RMSE, Pearson r).
   - Spatiotemporal Gait Cadence (MAE, RMSE, % Error, Pearson r, ICC).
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
from typing import Any, Dict, List, Optional, Tuple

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

    denom = ms_rows + (k - 1) * ms_error + (k * (ms_cols - ms_error) / n)
    if denom == 0.0:
        return 1.0 if np.allclose(y_true, y_pred) else 0.0
    icc_val = (ms_rows - ms_error) / denom
    return float(np.clip(icc_val, -1.0, 1.0))


def _safe_pearsonr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Computes Pearson r safely, guarding against <2 samples or zero-variance inputs."""
    if len(y_true) < 2:
        return 1.0
    if np.std(y_true) == 0.0 or np.std(y_pred) == 0.0:
        return 1.0 if np.allclose(y_true, y_pred) else 0.0
    r_val, _ = stats.pearsonr(y_true, y_pred)
    return 0.0 if np.isnan(r_val) else float(r_val)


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


def evaluate_cohort_subset(sub_merged: pd.DataFrame, out_dir: Path) -> Dict[str, Any]:
    """Computes full temporal, boundary, phase-F1, and clinical biomarker metrics for a trial subset."""
    n_trials = len(sub_merged)
    if n_trials == 0:
        return {"n_trials": 0}

    # 1. Temporal duration accuracy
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
        y_true = sub_merged[gt_col].values.astype(float)
        y_pred = sub_merged[pred_col].values.astype(float)
        diff = y_pred - y_true
        mae = float(np.mean(np.abs(diff)))
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        mean_true = float(np.mean(y_true))
        mean_pred = float(np.mean(y_pred))
        sd_true = float(np.std(y_true, ddof=1)) if n_trials > 1 else 0.0
        sd_pred = float(np.std(y_pred, ddof=1)) if n_trials > 1 else 0.0
        pct_err = (mae / mean_true * 100.0) if mean_true > 0 else 0.0
        r_val = _safe_pearsonr(y_true, y_pred)
        icc_val = calculate_icc(y_true, y_pred)
        bias, _, loa_l, loa_u = calculate_bland_altman(y_true, y_pred)

        duration_stats.append({
            "parameter": label,
            "gt_mean_sd": f"{mean_true:.2f} ± {sd_true:.2f}",
            "pred_mean_sd": f"{mean_pred:.2f} ± {sd_pred:.2f}",
            "mae_sec": round(mae, 3),
            "rmse_sec": round(rmse, 3),
            "pct_error": round(pct_err, 1),
            "pearson_r": round(r_val, 3),
            "icc": round(icc_val, 3),
            "bias_sec": round(bias, 3),
            "loa_95": f"[{loa_l:.2f}, {loa_u:.2f}]",
        })

    # 2. Event boundary shift errors
    event_pairs = [
        ("Event 1: Seat-Off / Start", "F_start", "f_start"),
        ("Event 2: Standing Extension", "F_stand_end", "f_stand_end"),
        ("Event 3: Turn Initiation", "F_turn_start", "f_turn_start"),
        ("Event 4: Turn Completion", "F_turn_end", "f_turn_end"),
        ("Event 5: Sit Descent Onset", "F_sit_start", "f_sit_start"),
        ("Event 6: Full Seat Contact", "F_end", "f_end"),
    ]
    event_stats: List[Dict[str, Any]] = []
    fps_vals = sub_merged["FPS"].values.astype(float)
    for label, gt_col, pred_col in event_pairs:
        abs_delta_f = np.abs(sub_merged[pred_col].values.astype(float) - sub_merged[gt_col].values.astype(float))
        delta_t_sec = abs_delta_f / fps_vals
        event_stats.append({
            "transition_event": label,
            "mean_frame_shift": round(float(np.mean(abs_delta_f)), 1),
            "sd_frame_shift": round(float(np.std(abs_delta_f, ddof=1)) if n_trials > 1 else 0.0, 1),
            "median_frame_shift": round(float(np.median(abs_delta_f)), 1),
            "mean_temporal_shift_sec": round(float(np.mean(delta_t_sec)), 3),
            "sd_temporal_shift_sec": round(float(np.std(delta_t_sec, ddof=1)) if n_trials > 1 else 0.0, 3),
            "within_5_frames_pct": round(float(np.mean(abs_delta_f <= 5.0) * 100.0), 1),
            "within_10_frames_pct": round(float(np.mean(abs_delta_f <= 10.0) * 100.0), 1),
        })

    # 3. Clinical biomarkers
    true_rises = sub_merged["Incomplete_Chair_Rises_true"].values.astype(int)
    pred_rises = sub_merged["sts_rocking_attempts"].values.astype(int)
    rise_mae = float(np.mean(np.abs(pred_rises - true_rises)))

    true_has_rocking = true_rises > 0
    pred_has_rocking = pred_rises > 0
    tp = int(np.sum(true_has_rocking & pred_has_rocking))
    fp = int(np.sum(~true_has_rocking & pred_has_rocking))
    fn = int(np.sum(true_has_rocking & ~pred_has_rocking))
    tn = int(np.sum(~true_has_rocking & ~pred_has_rocking))
    sens = (tp / (tp + fn)) if (tp + fn) > 0 else 1.0
    spec = (tn / (tn + fp)) if (tn + fp) > 0 else 1.0
    rise_acc = ((tp + tn) / n_trials) * 100.0

    v_out_true = sub_merged["Outbound_Speed_true (m/s)"].values.astype(float)
    v_out_pred = sub_merged["walk_out_speed_mps"].values.astype(float)
    v_out_mae = float(np.mean(np.abs(v_out_pred - v_out_true)))
    v_out_rmse = float(np.sqrt(np.mean((v_out_pred - v_out_true) ** 2)))
    v_out_r = _safe_pearsonr(v_out_true, v_out_pred)

    v_in_true = sub_merged["Inbound_Speed_true (m/s)"].values.astype(float)
    v_in_pred = sub_merged["walk_in_speed_mps"].values.astype(float)
    v_in_mae = float(np.mean(np.abs(v_in_pred - v_in_true)))
    v_in_rmse = float(np.sqrt(np.mean((v_in_pred - v_in_true) ** 2)))
    v_in_r = _safe_pearsonr(v_in_true, v_in_pred)

    ratio_true = sub_merged["Speed_Ratio_true"].values.astype(float)
    ratio_pred = sub_merged["speed_ratio"].values.astype(float)
    ratio_mae = float(np.mean(np.abs(ratio_pred - ratio_true)))
    ratio_r = _safe_pearsonr(ratio_true, ratio_pred)

    cad_summary = None
    if "Cadence_true (steps/min)" in sub_merged.columns:
        valid_cad_mask = pd.to_numeric(sub_merged["Cadence_true (steps/min)"], errors="coerce").fillna(0).gt(0)
        if valid_cad_mask.any():
            merged_cad = sub_merged[valid_cad_mask]
            n_cad = len(merged_cad)
            cad_true = merged_cad["Cadence_true (steps/min)"].astype(float).values
            cad_pred = merged_cad["cadence_steps_per_min"].astype(float).values
            cad_diff = cad_pred - cad_true
            cad_mae = float(np.mean(np.abs(cad_diff)))
            cad_rmse = float(np.sqrt(np.mean(cad_diff ** 2)))
            cad_r = _safe_pearsonr(cad_true, cad_pred)
            cad_icc = calculate_icc(cad_true, cad_pred)
            cad_pct = float(np.mean(np.abs(cad_diff) / cad_true) * 100.0)
            cad_bias = float(np.mean(cad_diff))
            cad_sd = float(np.std(cad_diff, ddof=1)) if n_cad > 1 else 0.0
            cad_summary = {
                "annotated_trials": n_cad,
                "gt_mean_sd": f"{np.mean(cad_true):.1f} ± {np.std(cad_true, ddof=1) if n_cad > 1 else 0.0:.1f}",
                "pred_mean_sd": f"{np.mean(cad_pred):.1f} ± {np.std(cad_pred, ddof=1) if n_cad > 1 else 0.0:.1f}",
                "cadence_mae_spm": round(cad_mae, 2),
                "cadence_rmse_spm": round(cad_rmse, 2),
                "pearson_r": round(cad_r, 3),
                "icc": round(cad_icc, 3),
                "pct_error": round(cad_pct, 1),
                "bias_spm": round(cad_bias, 2),
                "loa_95": f"[{cad_bias - 1.96 * cad_sd:.2f}, {cad_bias + 1.96 * cad_sd:.2f}]",
            }

    vp_gt = sub_merged["View_Omega"].astype(str).str.strip().str.upper()
    vp_pred = sub_merged["viewpoint_mode"].astype(str).str.strip().str.upper()
    vp_exact = int(np.sum(vp_gt == vp_pred))
    vp_acc = float(vp_exact / n_trials * 100.0)

    biomarker_summary: Dict[str, Any] = {
        "chair_rise_rocking_retries": {
            "sensitivity": round(float(sens) * 100.0, 1),
            "specificity": round(float(spec) * 100.0, 1),
            "overall_accuracy_pct": round(rise_acc, 1),
            "count_mae": round(rise_mae, 2),
            "confusion_matrix": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
        },
        "walking_dynamics": {
            "v_outbound_mae_mps": round(v_out_mae, 3),
            "v_outbound_rmse_mps": round(v_out_rmse, 3),
            "v_outbound_r": round(v_out_r, 3),
            "v_inbound_mae_mps": round(v_in_mae, 3),
            "v_inbound_rmse_mps": round(v_in_rmse, 3),
            "v_inbound_r": round(v_in_r, 3),
            "speed_ratio_mae": round(ratio_mae, 3),
            "speed_ratio_r": round(ratio_r, 3),
        },
        "viewpoint_classification": {
            "accuracy_pct": round(vp_acc, 1),
            "exact_matches": vp_exact,
            "total_evaluated": n_trials,
        },
    }
    if cad_summary:
        biomarker_summary["cadence"] = cad_summary

    # 4. Frame-by-frame phase segmentation metrics
    phase_names = ["SIT_TO_STAND", "WALK_OUT", "MID_TURN", "WALK_BACK", "TURN_AND_SIT"]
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

    for _, row in sub_merged.iterrows():
        video_stem = Path(str(row["video_path"])).stem
        frame_csv = out_dir / video_stem / f"{video_stem}_frame_data.csv"
        if not frame_csv.is_file():
            continue
        f_df = pd.read_csv(frame_csv)
        gt_labels = build_frame_ground_truth(
            total_frames=len(f_df),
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
    total_eval_frames = 0
    macro_f1 = 0.0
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
            gt_cnt = int(np.sum(gt_mask))
            total_eval_frames += gt_cnt
            frame_metrics.append({
                "subtask_phase": phase_name,
                "precision": round(prec, 3),
                "recall": round(rec, 3),
                "f1_score": round(f1, 3),
                "total_ground_truth_frames": gt_cnt,
            })
        macro_f1 = float(np.mean(f1_list))

    return {
        "n_trials": n_trials,
        "temporal_duration_accuracy": duration_stats,
        "event_boundary_shift_errors": event_stats,
        "frame_level_phase_metrics": frame_metrics,
        "macro_averaged_f1": round(macro_f1, 3),
        "total_evaluated_frames": total_eval_frames,
        "clinical_biomarkers": biomarker_summary,
    }


def build_view_comparison_rows(
    overall_eval: Dict[str, Any],
    corridor_eval: Optional[Dict[str, Any]],
    lateral_eval: Optional[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Builds concise side-by-side summary rows comparing Overall, Corridor, and Lateral subsets."""
    def fmt_dur(ev: Optional[Dict[str, Any]], idx: int) -> str:
        if not ev or not ev.get("n_trials"):
            return "—"
        d = ev["temporal_duration_accuracy"][idx]
        return f"{d['mae_sec']:.2f} s (ICC {d['icc']:.3f})"

    def fmt_speed(ev: Optional[Dict[str, Any]], key_mae: str, key_r: str) -> str:
        if not ev or not ev.get("n_trials"):
            return "—"
        wd = ev["clinical_biomarkers"]["walking_dynamics"]
        return f"{wd[key_mae]:.2f} m/s (r={wd[key_r]:.3f})"

    def fmt_ratio(ev: Optional[Dict[str, Any]]) -> str:
        if not ev or not ev.get("n_trials"):
            return "—"
        wd = ev["clinical_biomarkers"]["walking_dynamics"]
        return f"{wd['speed_ratio_mae']:.2f} (r={wd['speed_ratio_r']:.3f})"

    def fmt_cad(ev: Optional[Dict[str, Any]]) -> str:
        if not ev or "cadence" not in ev.get("clinical_biomarkers", {}):
            return "—"
        c = ev["clinical_biomarkers"]["cadence"]
        return f"{c['cadence_mae_spm']:.2f} SPM (r={c['pearson_r']:.3f}, ICC {c['icc']:.3f})"

    def fmt_f1(ev: Optional[Dict[str, Any]]) -> str:
        if not ev or not ev.get("frame_level_phase_metrics"):
            return "—"
        return f"{ev['macro_averaged_f1']:.3f} ({ev['total_evaluated_frames']:,} f)"

    def fmt_rock(ev: Optional[Dict[str, Any]]) -> str:
        if not ev or not ev.get("n_trials"):
            return "—"
        r = ev["clinical_biomarkers"]["chair_rise_rocking_retries"]
        return f"{r['overall_accuracy_pct']:.1f}% (Sens {r['sensitivity']:.0f}% / Spec {r['specificity']:.0f}%)"

    def fmt_vp(ev: Optional[Dict[str, Any]]) -> str:
        if not ev or not ev.get("n_trials"):
            return "—"
        v = ev["clinical_biomarkers"]["viewpoint_classification"]
        return f"{v['accuracy_pct']:.1f}% ({v['exact_matches']}/{v['total_evaluated']})"

    def fmt_n(ev: Optional[Dict[str, Any]]) -> str:
        return str(ev["n_trials"]) if ev and ev.get("n_trials") else "0"

    return [
        {"metric": "Valid Evaluated Trials (N)", "overall": fmt_n(overall_eval), "corridor": fmt_n(corridor_eval), "lateral": fmt_n(lateral_eval)},
        {"metric": "Total Duration (T_total) MAE", "overall": fmt_dur(overall_eval, 0), "corridor": fmt_dur(corridor_eval, 0), "lateral": fmt_dur(lateral_eval, 0)},
        {"metric": "Sit-to-Stand (T_STS) MAE", "overall": fmt_dur(overall_eval, 1), "corridor": fmt_dur(corridor_eval, 1), "lateral": fmt_dur(lateral_eval, 1)},
        {"metric": "Walk-Out (T_walk1) MAE", "overall": fmt_dur(overall_eval, 2), "corridor": fmt_dur(corridor_eval, 2), "lateral": fmt_dur(lateral_eval, 2)},
        {"metric": "180° Mid-Turn (T_turn) MAE", "overall": fmt_dur(overall_eval, 3), "corridor": fmt_dur(corridor_eval, 3), "lateral": fmt_dur(lateral_eval, 3)},
        {"metric": "Walk-In (T_walk2) MAE", "overall": fmt_dur(overall_eval, 4), "corridor": fmt_dur(corridor_eval, 4), "lateral": fmt_dur(lateral_eval, 4)},
        {"metric": "Stand-to-Sit (T_sit) MAE", "overall": fmt_dur(overall_eval, 5), "corridor": fmt_dur(corridor_eval, 5), "lateral": fmt_dur(lateral_eval, 5)},
        {"metric": "Outbound Walk Speed (V_out) MAE", "overall": fmt_speed(overall_eval, "v_outbound_mae_mps", "v_outbound_r"), "corridor": fmt_speed(corridor_eval, "v_outbound_mae_mps", "v_outbound_r"), "lateral": fmt_speed(lateral_eval, "v_outbound_mae_mps", "v_outbound_r")},
        {"metric": "Inbound Walk Speed (V_in) MAE", "overall": fmt_speed(overall_eval, "v_inbound_mae_mps", "v_inbound_r"), "corridor": fmt_speed(corridor_eval, "v_inbound_mae_mps", "v_inbound_r"), "lateral": fmt_speed(lateral_eval, "v_inbound_mae_mps", "v_inbound_r")},
        {"metric": "Speed Ratio (V_in / V_out) MAE", "overall": fmt_ratio(overall_eval), "corridor": fmt_ratio(corridor_eval), "lateral": fmt_ratio(lateral_eval)},
        {"metric": "Gait Cadence (CAD) MAE", "overall": fmt_cad(overall_eval), "corridor": fmt_cad(corridor_eval), "lateral": fmt_cad(lateral_eval)},
        {"metric": "Macro Phase F1-Score", "overall": fmt_f1(overall_eval), "corridor": fmt_f1(corridor_eval), "lateral": fmt_f1(lateral_eval)},
        {"metric": "Rocking Retry Detection", "overall": fmt_rock(overall_eval), "corridor": fmt_rock(corridor_eval), "lateral": fmt_rock(lateral_eval)},
        {"metric": "Viewpoint Classification", "overall": fmt_vp(overall_eval), "corridor": fmt_vp(corridor_eval), "lateral": fmt_vp(lateral_eval)},
    ]


def _extract_excluded_trials(pred_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Splits valid trials from invalid/high-dropout/failed trials, returning structured exclusion logs."""
    err_mask = pd.Series(False, index=pred_df.index)
    if "error" in pred_df.columns:
        err_mask = err_mask | (pred_df["error"].notna() & (pred_df["error"].astype(str).str.strip() != ""))
    if "tracking_valid" in pred_df.columns:
        err_mask = err_mask | (pred_df["tracking_valid"].astype(str).str.lower() == "false")
    if "tracking_status" in pred_df.columns:
        err_mask = err_mask | (pred_df["tracking_status"].astype(str).str.upper() == "INVALID")

    excluded_rows: List[Dict[str, Any]] = []
    for _, r in pred_df[err_mask].iterrows():
        note = r.get("tracking_quality_note") if pd.notna(r.get("tracking_quality_note")) else r.get("error", "")
        excluded_rows.append({
            "video_name": str(r.get("video_name", "")),
            "tracking_status": str(r.get("tracking_status", "INVALID")) if pd.notna(r.get("tracking_status")) else "INVALID",
            "viewpoint_mode": str(r.get("viewpoint_mode", "unknown")) if pd.notna(r.get("viewpoint_mode")) else "unknown",
            "total_frames": int(r["total_frames"]) if pd.notna(r.get("total_frames")) else None,
            "invalid_frame_count": int(r["invalid_frame_count"]) if pd.notna(r.get("invalid_frame_count")) else None,
            "invalid_frame_pct": round(float(r["invalid_frame_pct"]), 2) if pd.notna(r.get("invalid_frame_pct")) else None,
            "dropout_frame_count": int(r["dropout_frame_count"]) if pd.notna(r.get("dropout_frame_count")) else None,
            "oob_hip_frame_count": int(r["oob_hip_frame_count"]) if pd.notna(r.get("oob_hip_frame_count")) else None,
            "inverted_trunk_frame_count": int(r["inverted_trunk_frame_count"]) if pd.notna(r.get("inverted_trunk_frame_count")) else None,
            "peak_burst_invalid_frames": int(r["peak_burst_invalid_frames"]) if pd.notna(r.get("peak_burst_invalid_frames")) else None,
            "burst_window_frames": int(r["burst_window_frames"]) if pd.notna(r.get("burst_window_frames")) else None,
            "peak_burst_pct": round(float(r["peak_burst_pct"]), 2) if pd.notna(r.get("peak_burst_pct")) else None,
            "reason": str(note),
        })

    return pred_df[~err_mask].copy(), excluded_rows


def _append_pdf_subset_sections(
    story: List[Any],
    section_prefix: str,
    subset_title: str,
    subset_eval: Dict[str, Any],
    styles_map: Dict[str, ParagraphStyle],
) -> None:
    """Appends complete Duration, Boundary, Phase F1, and Biomarker sections for one subset."""
    h1_style = styles_map["h1"]
    h2_style = styles_map["h2"]
    body_style = styles_map["body"]
    th_style = styles_map["th"]
    td_style = styles_map["td"]
    td_left = styles_map["td_left"]

    n_trials = subset_eval["n_trials"]
    if n_trials == 0:
        return

    story.append(Paragraph(f"{section_prefix} {subset_title} (N = {n_trials})", h1_style))

    # Temporal Duration & Cadence Table
    story.append(Paragraph(f"{section_prefix}A Temporal Duration & Gait Cadence Accuracy", h2_style))
    dur_rows = [[
        Paragraph("<b>Subtask / Gait Parameter</b>", th_style),
        Paragraph("<b>Ground Truth<br/>(Mean ± SD)</b>", th_style),
        Paragraph("<b>MoveCheck-TUG<br/>(Mean ± SD)</b>", th_style),
        Paragraph("<b>MAE</b>", th_style),
        Paragraph("<b>RMSE</b>", th_style),
        Paragraph("<b>Rel. Err</b>", th_style),
        Paragraph("<b>Pearson <i>r</i></b>", th_style),
        Paragraph("<b>ICC(2,1)</b>", th_style),
        Paragraph("<b>Bland-Altman Bias<br/>[95% LoA]</b>", th_style),
    ]]
    for item in subset_eval["temporal_duration_accuracy"]:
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
    bio_m = subset_eval["clinical_biomarkers"]
    if "cadence" in bio_m:
        cad_m = bio_m["cadence"]
        dur_rows.append([
            Paragraph("<b>Gait Cadence (CAD)</b>", td_left),
            Paragraph(f"{cad_m['gt_mean_sd']} spm", td_style),
            Paragraph(f"{cad_m['pred_mean_sd']} spm", td_style),
            Paragraph(f"<b>{cad_m['cadence_mae_spm']:.2f} spm</b>", td_style),
            Paragraph(f"{cad_m['cadence_rmse_spm']:.2f} spm", td_style),
            Paragraph(f"{cad_m['pct_error']:.1f}%", td_style),
            Paragraph(f"{cad_m['pearson_r']:.3f}", td_style),
            Paragraph(f"<b>{cad_m.get('icc', 0):.3f}</b>", td_style),
            Paragraph(f"{cad_m['bias_spm']:+.2f} spm {cad_m['loa_95']}", td_style),
        ])
    dur_table = Table(dur_rows, colWidths=[105, 55, 55, 42, 42, 40, 42, 42, 89])
    dur_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1A365D")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(dur_table)
    story.append(Spacer(1, 6))

    # Event Boundary Shifts Table
    story.append(Paragraph(f"{section_prefix}B Subtask Transition Event Boundary Shift Precision", h2_style))
    event_rows = [[
        Paragraph("<b>Kinematic Transition Event</b>", th_style),
        Paragraph("<b>Mean Temporal Shift</b>", th_style),
        Paragraph("<b>Mean Shift (Frames)</b>", th_style),
        Paragraph("<b>Median Shift</b>", th_style),
        Paragraph("<b>Within ≤5 Frames (~0.17s)</b>", th_style),
        Paragraph("<b>Within ≤10 Frames (~0.33s)</b>", th_style),
    ]]
    for item in subset_eval["event_boundary_shift_errors"]:
        event_rows.append([
            Paragraph(f"<b>{item['transition_event']}</b>", td_left),
            Paragraph(f"{item['mean_temporal_shift_sec']:.2f} ± {item['sd_temporal_shift_sec']:.2f} s", td_style),
            Paragraph(f"{item['mean_frame_shift']:.1f} ± {item['sd_frame_shift']:.1f} f", td_style),
            Paragraph(f"{item['median_frame_shift']:.0f} f", td_style),
            Paragraph(f"<b>{item['within_5_frames_pct']:.1f}%</b>", td_style),
            Paragraph(f"<b>{item['within_10_frames_pct']:.1f}%</b>", td_style),
        ])
    event_table = Table(event_rows, colWidths=[140, 75, 75, 60, 81, 81])
    event_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2B6CB0")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(event_table)
    story.append(Spacer(1, 6))

    # Frame-Level Segmentation Table
    if subset_eval.get("frame_level_phase_metrics"):
        story.append(Paragraph(f"{section_prefix}C Frame-by-Frame Phase Segmentation Metrics", h2_style))
        phase_rows = [[
            Paragraph("<b>Subtask Movement Phase</b>", th_style),
            Paragraph("<b>Precision</b>", th_style),
            Paragraph("<b>Recall</b>", th_style),
            Paragraph("<b>F1-Score</b>", th_style),
            Paragraph("<b>Ground Truth Frames</b>", th_style),
        ]]
        for item in subset_eval["frame_level_phase_metrics"]:
            phase_rows.append([
                Paragraph(f"<b>{item['subtask_phase']}</b>", td_left),
                Paragraph(f"{item['precision']:.3f}", td_style),
                Paragraph(f"{item['recall']:.3f}", td_style),
                Paragraph(f"<b>{item['f1_score']:.3f}</b>", td_style),
                Paragraph(f"{item['total_ground_truth_frames']:,}", td_style),
            ])
        phase_rows.append([
            Paragraph("<b>Macro-Averaged F1-Score</b>", td_left),
            Paragraph("—", td_style),
            Paragraph("—", td_style),
            Paragraph(f"<b><font color='#2B6CB0'>{subset_eval['macro_averaged_f1']:.3f}</font></b>", td_style),
            Paragraph(f"<b>{subset_eval['total_evaluated_frames']:,} frames</b>", td_style),
        ])
        phase_table = Table(phase_rows, colWidths=[152, 90, 90, 90, 90])
        phase_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2D3748")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.white, colors.HexColor("#F7FAFC")]),
            ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#EDF2F7")),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(phase_table)
        story.append(Spacer(1, 6))

    # Clinical Biomarkers Block
    story.append(Paragraph(f"{section_prefix}D Clinical Frailty Biomarkers & Kinematics", h2_style))
    rock = bio_m["chair_rise_rocking_retries"]
    cm = rock["confusion_matrix"]
    wd = bio_m["walking_dynamics"]
    vp_m = bio_m["viewpoint_classification"]
    bio_html = (
        f"• <b>Incomplete Chair-Rise Rocking Retries:</b> Acc = <b>{rock['overall_accuracy_pct']}%</b> | "
        f"Sens = <b>{rock['sensitivity']}%</b> ({cm['TP']}/{cm['TP']+cm['FN']}) | "
        f"Spec = <b>{rock['specificity']}%</b> ({cm['TN']}/{cm['TN']+cm['FP']}) | Count MAE = {rock['count_mae']:.2f}<br/>"
        f"• <b>Walking Speeds:</b> V_out MAE = {wd['v_outbound_mae_mps']} m/s (RMSE {wd['v_outbound_rmse_mps']}, r={wd['v_outbound_r']}) | "
        f"V_in MAE = {wd['v_inbound_mae_mps']} m/s (RMSE {wd['v_inbound_rmse_mps']}, r={wd['v_inbound_r']}) | "
        f"Speed Ratio MAE = {wd['speed_ratio_mae']} (r={wd['speed_ratio_r']})<br/>"
    )
    if "cadence" in bio_m:
        c = bio_m["cadence"]
        bio_html += (
            f"• <b>Gait Cadence ({c['annotated_trials']} trials):</b> MAE = <b>{c['cadence_mae_spm']:.2f} SPM</b> | "
            f"RMSE = {c['cadence_rmse_spm']:.2f} SPM ({c['pct_error']:.1f}%) | r = {c['pearson_r']:.3f} | "
            f"ICC(2,1) = <b>{c['icc']:.3f}</b> | Bias = {c['bias_spm']:+.2f} SPM {c['loa_95']}<br/>"
        )
    bio_html += (
        f"• <b>Autonomous Viewpoint Classification:</b> <b>{vp_m['accuracy_pct']}%</b> "
        f"({vp_m['exact_matches']}/{vp_m['total_evaluated']} exact matches)"
    )
    story.append(Paragraph(bio_html, body_style))
    story.append(Spacer(1, 8))


def build_pdf_report(
    metrics_data: Any,
    comp_data: Any,
    output_pdf_path: Path,
) -> None:
    """
    Builds a publication-grade academic PDF report covering overall results,
    Frontal Corridor alone, 90-degree Lateral alone, excluded invalid-tracking
    trials, and trial-by-trial comparisons.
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
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#1A365D"),
        spaceBefore=5,
        spaceAfter=3,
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
        alignment=1,
        textColor=colors.white,
    )
    td_style = ParagraphStyle(
        "TableBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7,
        leading=9,
        alignment=1,
        textColor=colors.HexColor("#1A202C"),
    )
    td_left = ParagraphStyle("TableBodyLeft", parent=td_style, alignment=0)
    styles_map = {
        "h1": h1_style,
        "h2": h2_style,
        "body": body_style,
        "th": th_style,
        "td": td_style,
        "td_left": td_left,
    }

    story: List[Any] = []
    dur_summary = metrics["temporal_duration_accuracy"][0]
    rock_bio = metrics["clinical_biomarkers"]["chair_rise_rocking_retries"]
    vp_bio = metrics["clinical_biomarkers"]["viewpoint_classification"]
    n_trials = metrics["n_trials"]
    excluded = metrics.get("excluded_invalid_trials", [])
    total_rec = metrics.get("total_dataset_recordings", n_trials + len(excluded))
    vp_break = metrics.get("viewpoint_breakdown", {})
    corr_eval = vp_break.get("corridor")
    lat_eval = vp_break.get("lateral")

    story.append(Paragraph("MoveCheck-TUG: Clinical Evaluation Report", title_style))
    story.append(
        Paragraph(
            "<b>Chapter 4: Experimental Results & Benchmark Validation Against Visual Ground Truth</b><br/>"
            f"<b>Dataset Recordings:</b> {total_rec} Total &nbsp;|&nbsp; "
            f"<b>Valid & Evaluated:</b> {n_trials} Trials "
            f"({corr_eval.get('n_trials', 0) if corr_eval else 0} Corridor, {lat_eval.get('n_trials', 0) if lat_eval else 0} Lateral) &nbsp;|&nbsp; "
            f"<b>Excluded (Invalid Tracking):</b> {len(excluded)}",
            subtitle_style,
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#2B6CB0"), spaceAfter=6))

    # Executive Summary Cards
    if "cadence" in metrics["clinical_biomarkers"]:
        cad_m = metrics["clinical_biomarkers"]["cadence"]
        summary_data = [[
            Paragraph(f"<b>Total Duration MAE</b><br/><font size=13 color='#2B6CB0'><b>{dur_summary['mae_sec']:.2f} s</b></font><br/><font size=6.5 color='#718096'>RMSE: {dur_summary['rmse_sec']:.2f} s ({dur_summary['pct_error']:.1f}% Err)</font>", td_style),
            Paragraph(f"<b>Duration Reliability</b><br/><font size=13 color='#2B6CB0'><b>ICC = {dur_summary['icc']:.3f}</b></font><br/><font size=6.5 color='#718096'>Pearson r = {dur_summary['pearson_r']:.3f}</font>", td_style),
            Paragraph(f"<b>Gait Cadence MAE</b><br/><font size=13 color='#2B6CB0'><b>{cad_m['cadence_mae_spm']:.1f} SPM</b></font><br/><font size=6.5 color='#718096'>r = {cad_m['pearson_r']:.3f} (ICC {cad_m['icc']:.3f})</font>", td_style),
            Paragraph(f"<b>Rocking Retry Acc</b><br/><font size=13 color='#2B6CB0'><b>{rock_bio['overall_accuracy_pct']:.1f}% Acc</b></font><br/><font size=6.5 color='#718096'>Sens: {rock_bio['sensitivity']:.0f}% | Spec: {rock_bio['specificity']:.0f}%</font>", td_style),
            Paragraph(f"<b>Viewpoint Routing</b><br/><font size=13 color='#2B6CB0'><b>{vp_bio['accuracy_pct']:.1f}% Acc</b></font><br/><font size=6.5 color='#718096'>{vp_bio['exact_matches']}/{n_trials} Trials Exact Match</font>", td_style),
        ]]
        summary_table = Table(summary_data, colWidths=[102, 102, 103, 102, 103])
    else:
        summary_data = [[
            Paragraph(f"<b>Total Duration MAE</b><br/><font size=13 color='#2B6CB0'><b>{dur_summary['mae_sec']:.2f} s</b></font><br/><font size=7 color='#718096'>RMSE: {dur_summary['rmse_sec']:.2f} s ({dur_summary['pct_error']:.1f}% Err)</font>", td_style),
            Paragraph(f"<b>Duration Correlation</b><br/><font size=13 color='#2B6CB0'><b>ICC = {dur_summary['icc']:.3f}</b></font><br/><font size=7 color='#718096'>Pearson r = {dur_summary['pearson_r']:.3f}</font>", td_style),
            Paragraph(f"<b>Rocking Retry Acc</b><br/><font size=13 color='#2B6CB0'><b>{rock_bio['overall_accuracy_pct']:.1f}% Acc</b></font><br/><font size=7 color='#718096'>Sens: {rock_bio['sensitivity']:.0f}% | Spec: {rock_bio['specificity']:.0f}%</font>", td_style),
            Paragraph(f"<b>Viewpoint Routing</b><br/><font size=13 color='#2B6CB0'><b>{vp_bio['accuracy_pct']:.1f}% Acc</b></font><br/><font size=7 color='#718096'>{vp_bio['exact_matches']}/{n_trials} Trials Exact Match</font>", td_style),
        ]]
        summary_table = Table(summary_data, colWidths=[128, 128, 128, 128])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F7FAFC")),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#CBD5E0")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 8))

    # Section 1: Cross-Viewpoint Summary Table
    story.append(Paragraph("1. Cross-Viewpoint Performance Overview (Overall vs. Corridor vs. Lateral)", h1_style))
    comp_view_rows = build_view_comparison_rows(metrics, corr_eval, lat_eval)
    cv_table_rows = [[
        Paragraph("<b>Evaluation Metric</b>", th_style),
        Paragraph("<b>Overall Cohort</b>", th_style),
        Paragraph("<b>Frontal Corridor Alone</b>", th_style),
        Paragraph("<b>90° Lateral Alone</b>", th_style),
    ]]
    for cr in comp_view_rows:
        cv_table_rows.append([
            Paragraph(f"<b>{cr['metric']}</b>", td_left),
            Paragraph(cr["overall"], td_style),
            Paragraph(cr["corridor"], td_style),
            Paragraph(cr["lateral"], td_style),
        ])
    cv_table = Table(cv_table_rows, colWidths=[148, 121, 122, 121])
    cv_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1A365D")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(cv_table)
    story.append(Spacer(1, 8))

    # Section 2: Overall Cohort Full Breakdown
    _append_pdf_subset_sections(story, "2.", "Overall Valid Cohort Results", metrics, styles_map)

    # Section 3: Frontal Corridor View Alone
    if corr_eval and corr_eval.get("n_trials", 0) > 0:
        story.append(PageBreak())
        _append_pdf_subset_sections(story, "3.", "Frontal Corridor View Alone", corr_eval, styles_map)

    # Section 4: 90-Degree Lateral Profile View Alone
    if lat_eval and lat_eval.get("n_trials", 0) > 0:
        story.append(PageBreak())
        _append_pdf_subset_sections(story, "4.", "90° Lateral Profile View Alone", lat_eval, styles_map)

    # Section 5: Excluded / Invalid-Tracking Trials
    story.append(PageBreak())
    if excluded:
        story.append(Paragraph("5. Excluded / Invalid-Tracking Recordings (Labeled Only — Omitted from Metrics)", h1_style))
        exc_rows = [[
            Paragraph("<b>Video</b>", th_style),
            Paragraph("<b>Status</b>", th_style),
            Paragraph("<b>View</b>", th_style),
            Paragraph("<b>Invalid Frames</b>", th_style),
            Paragraph("<b>Dropouts</b>", th_style),
            Paragraph("<b>OOB Hips</b>", th_style),
            Paragraph("<b>Inverted Trunk</b>", th_style),
            Paragraph("<b>Peak 1s Burst</b>", th_style),
        ]]
        for ex in excluded:
            inv_str = f"{ex['invalid_frame_count']}/{ex['total_frames']} ({ex['invalid_frame_pct']}%)" if ex.get("total_frames") else "N/A"
            burst_str = f"{ex['peak_burst_invalid_frames']}/{ex['burst_window_frames']} ({ex['peak_burst_pct']}%)" if ex.get("burst_window_frames") else "N/A"
            exc_rows.append([
                Paragraph(f"<b>{ex['video_name']}</b>", td_left),
                Paragraph(f"<font color='#C53030'><b>{ex['tracking_status']}</b></font>", td_style),
                Paragraph(ex["viewpoint_mode"].capitalize(), td_style),
                Paragraph(inv_str, td_style),
                Paragraph(str(ex.get("dropout_frame_count", "N/A")), td_style),
                Paragraph(str(ex.get("oob_hip_frame_count", "N/A")), td_style),
                Paragraph(str(ex.get("inverted_trunk_frame_count", "N/A")), td_style),
                Paragraph(burst_str, td_style),
            ])
        exc_table = Table(exc_rows, colWidths=[72, 54, 52, 86, 50, 52, 66, 80])
        exc_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#9B2C2C")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#FEB2B2")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#FFF5F5")]),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(exc_table)
        story.append(Spacer(1, 8))
        per_trial_num = "6."
    else:
        per_trial_num = "5."

    # Per-Trial Comparison Table
    story.append(Paragraph(f"{per_trial_num} Complete Per-Trial Breakdown (Valid Evaluated Trials)", h1_style))
    comp_rows = [[
        Paragraph("<b>Video</b>", th_style),
        Paragraph("<b>View</b>", th_style),
        Paragraph("<b>Invalid%</b>", th_style),
        Paragraph("<b>T_tot T</b>", th_style),
        Paragraph("<b>T_tot P</b>", th_style),
        Paragraph("<b>Diff (s)</b>", th_style),
        Paragraph("<b>STS T/P</b>", th_style),
        Paragraph("<b>Turn T/P</b>", th_style),
        Paragraph("<b>Cad T/P</b>", th_style),
        Paragraph("<b>Rock T/P</b>", th_style),
    ]]
    for _, r in comp_df.iterrows():
        diff_val = r.get("Total_Error", 0.0)
        try:
            diff_float = float(diff_val)
            diff_color = "#276749" if abs(diff_float) <= 0.50 else ("#C53030" if abs(diff_float) > 1.0 else "#D69E2E")
            diff_str = f"{diff_float:+.2f}"
        except Exception:
            diff_color = "#1A202C"
            diff_str = str(diff_val)
        cad_t = _safe_float(r.get("Cadence_true"), fmt="{:.0f}")
        cad_p = _safe_float(r.get("Cadence_pred"), fmt="{:.0f}")
        comp_rows.append([
            Paragraph(f"<b>{r.get('Video', '')}</b>", td_left),
            Paragraph(str(r.get("View", "")).capitalize(), td_style),
            Paragraph(_safe_float(r.get("Invalid_Pct"), fmt="{:.2f}%"), td_style),
            Paragraph(_safe_float(r.get("T_total_true")), td_style),
            Paragraph(f"<b>{_safe_float(r.get('T_total_pred'))}</b>", td_style),
            Paragraph(f"<font color='{diff_color}'><b>{diff_str}</b></font>", td_style),
            Paragraph(f"{_safe_float(r.get('T_STS_true'))}/{_safe_float(r.get('T_STS_pred'))}", td_style),
            Paragraph(f"{_safe_float(r.get('T_turn_true'))}/{_safe_float(r.get('T_turn_pred'))}", td_style),
            Paragraph(f"<b>{cad_t}/{cad_p}</b>", td_style),
            Paragraph(f"<b>{_safe_int(r.get('Rocking_true'))}/{_safe_int(r.get('Rocking_pred'))}</b>", td_style),
        ])
    comp_table = Table(comp_rows, colWidths=[66, 44, 42, 42, 42, 38, 62, 62, 62, 52])
    comp_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1A365D")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(comp_table)
    story.append(Spacer(1, 8))

    disclaimer_text = (
        "<b>ASSISTIVE SCREENING REPORT:</b> This software provides objective biomechanical measurements of Timed Up and Go (TUG) performance. "
        "It does not provide medical diagnoses, clinical determinations of fall risk, or prospective fall predictions. "
        "All clinical evaluations and intervention decisions must be made by a qualified healthcare professional."
    )
    disc_table = Table([[Paragraph(disclaimer_text, td_left)]], colWidths=[512])
    disc_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EDF2F7")),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#CBD5E0")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(disc_table)

    doc.build(story, canvasmaker=NumberedCanvas)


def _write_subset_markdown(f: Any, heading: str, subset_eval: Dict[str, Any]) -> None:
    """Writes complete Markdown evaluation tables and biomarker summaries for one cohort slice."""
    n_trials = subset_eval["n_trials"]
    if n_trials == 0:
        return
    f.write(f"## {heading} (N = {n_trials})\n\n")

    f.write("### Temporal Duration & Gait Spatiotemporal Accuracy\n\n")
    f.write("| Subtask / Spatiotemporal Parameter | Ground Truth (Mean ± SD) | MoveCheck-TUG (Mean ± SD) | MAE | RMSE | Relative Error (%) | Pearson *r* | ICC(2,1) | Bland-Altman Bias [95% LoA] |\n")
    f.write("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n")
    for row in subset_eval["temporal_duration_accuracy"]:
        f.write(
            f"| **{row['parameter']}** | {row['gt_mean_sd']} | {row['pred_mean_sd']} | "
            f"{row['mae_sec']:.2f} s | {row['rmse_sec']:.2f} s | {row['pct_error']:.1f}% | "
            f"{row['pearson_r']:.3f} | **{row['icc']:.3f}** | {row['bias_sec']:+.2f} s {row['loa_95']} |\n"
        )
    bio = subset_eval["clinical_biomarkers"]
    if "cadence" in bio:
        c = bio["cadence"]
        f.write(
            f"| **Gait Cadence (CAD)** | {c['gt_mean_sd']} SPM | {c['pred_mean_sd']} SPM | "
            f"**{c['cadence_mae_spm']:.2f} SPM** | {c['cadence_rmse_spm']:.2f} SPM | "
            f"{c['pct_error']:.1f}% | {c['pearson_r']:.3f} | **{c['icc']:.3f}** | "
            f"{c['bias_spm']:+.2f} SPM {c['loa_95']} |\n"
        )
    f.write("\n")

    f.write("### Subtask Transition Event Boundary Shift Precision\n\n")
    f.write("| Kinematic Transition Boundary | Mean Temporal Shift (s) | Mean Shift (Frames) | Median Shift (Frames) | Within ≤5 Frames (~0.17s) | Within ≤10 Frames (~0.33s) |\n")
    f.write("|:---|:---:|:---:|:---:|:---:|:---:|\n")
    for row in subset_eval["event_boundary_shift_errors"]:
        f.write(
            f"| **{row['transition_event']}** | {row['mean_temporal_shift_sec']:.2f} ± {row['sd_temporal_shift_sec']:.2f} s | "
            f"{row['mean_frame_shift']:.1f} ± {row['sd_frame_shift']:.1f} f | {row['median_frame_shift']:.0f} f | "
            f"**{row['within_5_frames_pct']:.1f}%** | **{row['within_10_frames_pct']:.1f}%** |\n"
        )
    f.write("\n")

    if subset_eval.get("frame_level_phase_metrics"):
        f.write("### Frame-by-Frame Multi-Class Phase Segmentation Metrics\n\n")
        f.write("| Subtask Movement Phase | Precision | Recall | F1-Score | Evaluated Ground Truth Frames |\n")
        f.write("|:---|:---:|:---:|:---:|:---:|\n")
        for row in subset_eval["frame_level_phase_metrics"]:
            f.write(
                f"| **{row['subtask_phase']}** | {row['precision']:.3f} | {row['recall']:.3f} | "
                f"**{row['f1_score']:.3f}** | {row['total_ground_truth_frames']:,} |\n"
            )
        f.write(
            f"| **Macro-Averaged F1-Score** | - | - | **{subset_eval['macro_averaged_f1']:.3f}** | "
            f"**{subset_eval['total_evaluated_frames']:,} frames** |\n\n"
        )

    rock = bio["chair_rise_rocking_retries"]
    cm = rock["confusion_matrix"]
    wd = bio["walking_dynamics"]
    vp_m = bio["viewpoint_classification"]
    f.write("### Clinical Frailty Biomarkers & Kinematic Reliability\n")
    f.write(
        f"- **Incomplete Chair-Rise Rocking Retries (N_STS):** Accuracy = **{rock['overall_accuracy_pct']:.1f}%**, "
        f"Sensitivity = **{rock['sensitivity']:.1f}%** ({cm['TP']}/{cm['TP']+cm['FN']}), "
        f"Specificity = **{rock['specificity']:.1f}%** ({cm['TN']}/{cm['TN']+cm['FP']}), Count MAE = {rock['count_mae']:.2f}\n"
    )
    f.write(
        f"- **Walking Speeds & Asymmetry:** Outbound (`V_out`) MAE = {wd['v_outbound_mae_mps']:.2f} m/s "
        f"(RMSE = {wd['v_outbound_rmse_mps']:.2f} m/s, *r* = {wd['v_outbound_r']:.3f}); "
        f"Inbound (`V_in`) MAE = {wd['v_inbound_mae_mps']:.2f} m/s "
        f"(RMSE = {wd['v_inbound_rmse_mps']:.2f} m/s, *r* = {wd['v_inbound_r']:.3f}); "
        f"Speed Ratio MAE = {wd['speed_ratio_mae']:.2f} (*r* = {wd['speed_ratio_r']:.3f})\n"
    )
    if "cadence" in bio:
        c = bio["cadence"]
        f.write(
            f"- **Gait Cadence (`CAD`, {c['annotated_trials']}/{n_trials} trials):** "
            f"MAE = **{c['cadence_mae_spm']:.2f} SPM**, RMSE = {c['cadence_rmse_spm']:.2f} SPM ({c['pct_error']:.1f}%), "
            f"*r* = {c['pearson_r']:.3f}, ICC(2,1) = **{c['icc']:.3f}**, Bias = {c['bias_spm']:+.2f} SPM (95% LoA: {c['loa_95']})\n"
        )
    f.write(
        f"- **Autonomous Viewpoint Classification:** **{vp_m['accuracy_pct']:.1f}%** "
        f"({vp_m['exact_matches']}/{vp_m['total_evaluated']} trials accurately routed)\n\n"
    )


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
        "Incomplete_Chair_Rises_true",
        "T_STS_true (s)", "T_walk1_true (s)", "T_turn_true (s)",
        "T_walk2_true (s)", "T_sit_true (s)", "T_total_true (s)",
        "Outbound_Speed_true (m/s)", "Inbound_Speed_true (m/s)", "Speed_Ratio_true",
        "Total_Steps_true", "Cadence_true (steps/min)"
    ]
    gt_df = pd.read_csv(gt_path)
    if "Video_Filename" not in gt_df.columns:
        gt_df = pd.read_csv(gt_path, names=EXPECTED_GT_COLS)

    pred_df_all = pd.read_csv(cohort_path)
    total_dataset_recordings = len(pred_df_all)
    pred_df, excluded_trials = _extract_excluded_trials(pred_df_all)

    # Standardize video filenames for robust join
    gt_df["clean_name"] = gt_df["Video_Filename"].astype(str).str.strip().str.lower()
    pred_df["clean_name"] = pred_df["video_name"].astype(str).str.strip().str.lower()

    # Inner join valid predictions with ground truth
    merged = pd.merge(gt_df, pred_df, on="clean_name", suffixes=("_gt", "_pred"))
    n_trials = len(merged)

    print("=" * 80)
    print(f" MOVECHECK-TUG DATASET EVALUATION: {n_trials} Valid Trials Matched")
    print(f" Ground Truth: {gt_path.name} ({len(gt_df)} rows)")
    print(f" Predictions : {cohort_path.name} ({len(pred_df)} valid / {total_dataset_recordings} total rows)")
    if excluded_trials:
        exc_names = ", ".join(ex["video_name"] for ex in excluded_trials)
        print(f" Excluded (Invalid Tracking, Labeled Only) ({len(excluded_trials)}): {exc_names}")
    print("=" * 80)

    if n_trials == 0:
        print("Error: No matching valid video filenames between ground truth and cohort summary!", file=sys.stderr)
        sys.exit(1)

    # -------------------------------------------------------------
    # 1. OVERALL & VIEWPOINT-SPECIFIC STATISTICAL EVALUATIONS
    # -------------------------------------------------------------
    overall_eval = evaluate_cohort_subset(merged, out_dir)
    gt_view_col = merged["View_Omega"].astype(str).str.strip().str.upper()
    corridor_eval = evaluate_cohort_subset(merged[gt_view_col == "CORRIDOR"].copy(), out_dir)
    lateral_eval = evaluate_cohort_subset(merged[gt_view_col == "LATERAL"].copy(), out_dir)

    # -------------------------------------------------------------
    # 2. PER-VIDEO COMPARISON TABLE EXPORT
    # -------------------------------------------------------------
    comp_df = pd.DataFrame({
        "Video": merged["Video_Filename"],
        "View": merged["viewpoint_mode"],
        "Tracking_Status": merged["tracking_status"] if "tracking_status" in merged.columns else "VALID",
        "Invalid_Pct": merged["invalid_frame_pct"] if "invalid_frame_pct" in merged.columns else 0.0,
        "T_total_true": merged["T_total_true (s)"].round(2),
        "T_total_pred": merged["total_duration_sec"].round(2),
        "Total_Error": (merged["total_duration_sec"] - merged["T_total_true (s)"]).round(2),
        "T_STS_true": merged["T_STS_true (s)"].round(2),
        "T_STS_pred": merged["t_sit_to_stand_sec"].round(2),
        "T_turn_true": merged["T_turn_true (s)"].round(2),
        "T_turn_pred": merged["t_mid_turn_sec"].round(2),
        "V_out_true": merged["Outbound_Speed_true (m/s)"].round(2),
        "V_out_pred": merged["walk_out_speed_mps"].round(2),
        "V_in_true": merged["Inbound_Speed_true (m/s)"].round(2),
        "V_in_pred": merged["walk_in_speed_mps"].round(2),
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
    # 3. JSON METRICS EXPORT
    # -------------------------------------------------------------
    eval_json = {
        "total_dataset_recordings": total_dataset_recordings,
        **overall_eval,
        "excluded_invalid_trials": excluded_trials,
        "viewpoint_breakdown": {
            "corridor": corridor_eval,
            "lateral": lateral_eval,
        },
    }
    json_path = out_dir / "evaluation_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(eval_json, f, indent=2)

    # -------------------------------------------------------------
    # 4. GENERATE FORMATTED THESIS MARKDOWN REPORT
    # -------------------------------------------------------------
    report_md_path = out_dir / "thesis_evaluation_report.md"
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("# Chapter 4: MoveCheck-TUG Experimental Results & Benchmark Evaluation\n\n")
        f.write(
            f"**Total Dataset Recordings:** {total_dataset_recordings} trials "
            f"| **Valid & Evaluated Cohort:** {n_trials} trials "
            f"({corridor_eval['n_trials']} Frontal Corridor, {lateral_eval['n_trials']} Lateral Profile) "
            f"| **Excluded (Invalid Pose Tracking):** {len(excluded_trials)} trial(s)\n\n"
        )

        # Cross-Viewpoint Comparison Summary
        f.write("## 1. Cross-Viewpoint Performance Comparison (Overall vs. Corridor vs. Lateral)\n\n")
        f.write("| Evaluation Metric | Overall Cohort | Frontal Corridor Alone | 90° Lateral Alone |\n")
        f.write("|:---|:---:|:---:|:---:|\n")
        for cr in build_view_comparison_rows(overall_eval, corridor_eval, lateral_eval):
            f.write(f"| **{cr['metric']}** | {cr['overall']} | {cr['corridor']} | {cr['lateral']} |\n")
        f.write("\n")

        # Overall, Corridor Alone, Lateral Alone Detailed Sections
        _write_subset_markdown(f, "2. Overall Valid Cohort Results", overall_eval)
        if corridor_eval["n_trials"] > 0:
            _write_subset_markdown(f, "3. Frontal Corridor View Alone", corridor_eval)
        if lateral_eval["n_trials"] > 0:
            _write_subset_markdown(f, "4. 90° Lateral Profile View Alone", lateral_eval)

        # Excluded / Invalid-Tracking Trials Section
        if excluded_trials:
            f.write("## 5. Excluded / Invalid-Tracking Recordings (Labeled Only — Omitted from Accuracy Metrics)\n\n")
            f.write(
                "Recordings failing the Pose Tracking Validity Gate (`> 5.0%` invalid frames or `>= 50.0%` invalid "
                "frames within a 1-second window) are intentionally excluded from accuracy averages so tracking collapses "
                "do not distort valid biomechanical benchmarks.\n\n"
            )
            f.write("| Video | Status | View | Invalid Frames | Dropouts | Off-Screen Hips | Inverted Trunk (>95°) | Peak 1s Burst | Diagnostic Summary |\n")
            f.write("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|\n")
            for ex in excluded_trials:
                inv_str = f"{ex['invalid_frame_count']}/{ex['total_frames']} ({ex['invalid_frame_pct']:.2f}%)" if ex.get("total_frames") else "N/A"
                burst_str = f"{ex['peak_burst_invalid_frames']}/{ex['burst_window_frames']} ({ex['peak_burst_pct']:.1f}%)" if ex.get("burst_window_frames") else "N/A"
                f.write(
                    f"| **{ex['video_name']}** | **{ex['tracking_status']}** | {ex['viewpoint_mode'].capitalize()} | "
                    f"{inv_str} | {ex.get('dropout_frame_count', 'N/A')} | {ex.get('oob_hip_frame_count', 'N/A')} | "
                    f"{ex.get('inverted_trunk_frame_count', 'N/A')} | {burst_str} | {ex['reason']} |\n"
                )
            f.write("\n")
            per_trial_heading = "## 6. Complete Per-Trial Breakdown (Valid Evaluated Trials)"
        else:
            per_trial_heading = "## 5. Complete Per-Trial Breakdown (Valid Evaluated Trials)"

        # Per-Trial Comparison Table
        f.write(f"{per_trial_heading}\n\n")
        f.write("| Video | View | Status (Invalid%) | $T_{\\text{total}}$ T/P | Diff (s) | $T_{\\text{STS}}$ T/P | $T_{\\text{turn}}$ T/P | $V_{\\text{out}}$ T/P | $V_{\\text{in}}$ T/P | Cadence (T/P SPM) | Rocking (T/P) |\n")
        f.write("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n")
        for _, r in comp_df.iterrows():
            diff_val = r.get("Total_Error", 0.0)
            diff_str = f"{float(diff_val):+.2f} s" if pd.notna(diff_val) else "-"
            cad_t = _safe_float(r.get("Cadence_true"), fmt="{:.0f}")
            cad_p = _safe_float(r.get("Cadence_pred"), fmt="{:.0f}")
            cad_str = f"{cad_t} / {cad_p}" if cad_t != "-" else f"— / {cad_p}"
            inv_pct_str = _safe_float(r.get("Invalid_Pct"), fmt="{:.2f}%")
            status_str = f"{r.get('Tracking_Status', 'VALID')} ({inv_pct_str})"
            f.write(
                f"| **{r.get('Video', '')}** | {str(r.get('View', '')).capitalize()} | {status_str} | "
                f"{_safe_float(r.get('T_total_true'))} / {_safe_float(r.get('T_total_pred'))} s | {diff_str} | "
                f"{_safe_float(r.get('T_STS_true'))} / {_safe_float(r.get('T_STS_pred'))} s | "
                f"{_safe_float(r.get('T_turn_true'))} / {_safe_float(r.get('T_turn_pred'))} s | "
                f"{_safe_float(r.get('V_out_true'))} / {_safe_float(r.get('V_out_pred'))} | "
                f"{_safe_float(r.get('V_in_true'))} / {_safe_float(r.get('V_in_pred'))} | "
                f"{cad_str} | {_safe_int(r.get('Rocking_true'))} / {_safe_int(r.get('Rocking_pred'))} |\n"
            )
        f.write("\n")

    # -------------------------------------------------------------
    # 5. DIRECT PUBLICATION-GRADE PDF EXPORT
    # -------------------------------------------------------------
    pdf_path = out_dir / "thesis_evaluation_report.pdf"
    if HAS_REPORTLAB:
        build_pdf_report(eval_json, comp_df, pdf_path)

    # Console summary
    dur_stats = overall_eval["temporal_duration_accuracy"]
    ev_stats = overall_eval["event_boundary_shift_errors"]
    bio = overall_eval["clinical_biomarkers"]
    rock = bio["chair_rise_rocking_retries"]
    vp_m = bio["viewpoint_classification"]
    cad_m = bio.get("cadence")

    print("\n" + "=" * 80)
    print(" EVALUATION SUMMARY: MOVECHECK-TUG VS. VISUAL GROUND TRUTH")
    print("=" * 80)
    print(f"Total Valid Evaluated : {n_trials} ({corridor_eval['n_trials']} Corridor, {lateral_eval['n_trials']} Lateral)")
    if excluded_trials:
        print(f"Excluded (Invalid)    : {len(excluded_trials)} -> {', '.join(ex['video_name'] for ex in excluded_trials)}")
    print(f"Overall T_total MAE   : {dur_stats[0]['mae_sec']:.2f} s (ICC: {dur_stats[0]['icc']:.3f}) | Macro F1: {overall_eval['macro_averaged_f1']:.3f}")
    if corridor_eval["n_trials"]:
        cd = corridor_eval["temporal_duration_accuracy"][0]
        cc = corridor_eval["clinical_biomarkers"].get("cadence")
        cc_str = f", Cadence MAE: {cc['cadence_mae_spm']:.2f} SPM" if cc else ""
        print(f"Corridor Alone (N={corridor_eval['n_trials']:2d}) : T_total MAE {cd['mae_sec']:.2f} s (ICC {cd['icc']:.3f}), Macro F1 {corridor_eval['macro_averaged_f1']:.3f}{cc_str}")
    if lateral_eval["n_trials"]:
        ld = lateral_eval["temporal_duration_accuracy"][0]
        lc = lateral_eval["clinical_biomarkers"].get("cadence")
        lc_str = f", Cadence MAE: {lc['cadence_mae_spm']:.2f} SPM" if lc else ""
        print(f"Lateral Alone  (N={lateral_eval['n_trials']:2d}) : T_total MAE {ld['mae_sec']:.2f} s (ICC {ld['icc']:.3f}), Macro F1 {lateral_eval['macro_averaged_f1']:.3f}{lc_str}")
    if cad_m:
        print(f"Overall Cadence       : MAE {cad_m['cadence_mae_spm']:.2f} SPM (r={cad_m['pearson_r']:.3f}, ICC={cad_m['icc']:.3f})")
    print(f"Boundary Shift Mean   : {ev_stats[0]['mean_temporal_shift_sec']:.2f}s (Start), {ev_stats[3]['mean_temporal_shift_sec']:.2f}s (Turn End), {ev_stats[5]['mean_temporal_shift_sec']:.2f}s (End)")
    print(f"Rocking Detection Acc : {rock['overall_accuracy_pct']:.1f}% | Viewpoint Acc: {vp_m['accuracy_pct']:.1f}%")
    print("=" * 80)
    print(f"Full Report exported to: {report_md_path}")
    if HAS_REPORTLAB and pdf_path.is_file():
        print(f"PDF Report exported to : {pdf_path}")
    print(f"Comparison CSV saved to: {comp_csv_path}")
    print(f"JSON metrics saved to  : {json_path}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
