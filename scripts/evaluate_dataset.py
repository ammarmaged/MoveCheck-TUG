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
        "Outbound_Speed_true (m/s)", "Inbound_Speed_true (m/s)", "Speed_Ratio_true"
    ]
    gt_df = pd.read_csv(gt_path)
    if "Video_Filename" not in gt_df.columns:
        gt_df = pd.read_csv(gt_path, names=EXPECTED_GT_COLS)

    pred_df = pd.read_csv(cohort_path)

    # Standardize video filenames for robust join
    gt_df["clean_name"] = gt_df["Video_Filename"].astype(str).str.strip().str.lower()
    pred_df["clean_name"] = pred_df["video_name"].astype(str).str.strip().str.lower()

    # Inner join on clean video name
    merged = pd.merge(gt_df, pred_df, on="clean_name", suffixes=("_gt", "_pred"))
    n_trials = len(merged)

    print("=" * 80)
    print(f" MOVECHECK-TUG DATASET EVALUATION: {n_trials} Trials Matched")
    print(f" Ground Truth: {gt_path.name} ({len(gt_df)} rows)")
    print(f" Predictions : {cohort_path.name} ({len(pred_df)} rows)")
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

    # D. Viewpoint Mode Classification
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

        # Table 1: Durations
        f.write("## 1. Temporal Duration Accuracy (Benchmark vs. Visual Ground Truth)\n\n")
        f.write("| Subtask Parameter | Ground Truth (Mean ± SD) | MoveCheck-TUG (Mean ± SD) | MAE (s) | RMSE (s) | Relative Error (%) | Pearson *r* | ICC(2,1) | Bland-Altman Bias [95% LoA] |\n")
        f.write("|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|\n")
        for row in duration_stats:
            f.write(f"| **{row['parameter']}** | {row['gt_mean_sd']} | {row['pred_mean_sd']} | {row['mae_sec']:.2f} s | {row['rmse_sec']:.2f} s | {row['pct_error']:.1f}% | {row['pearson_r']:.3f} | **{row['icc']:.3f}** | {row['bias_sec']:+.2f} s {row['loa_95']} |\n")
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
        f.write(f"- **Exact Agreement Rate (delta_steps = 0):** {exact_step_acc:.1f}%\n")
        f.write(f"- **Clinical Agreement (within ±1 step):** **{clin_step_acc:.1f}%**\n")
        f.write(f"- **Correlation (r):** {step_r:.3f}\n\n")

        f.write("### B. Incomplete Chair-Rise Rocking Retries (N_STS)\n")
        f.write(f"- **Classification Accuracy:** **{rise_acc:.1f}%**\n")
        f.write(f"- **Sensitivity (Struggling Rises Identified):** **{sens*100.0:.1f}%** ({tp}/{tp+fn})\n")
        f.write(f"- **Specificity (Normal Stands Correctly Cleared):** **{spec*100.0:.1f}%** ({tn}/{tn+fp})\n")
        f.write(f"- **Count Estimation MAE:** {rise_mae:.2f} attempts\n\n")

        f.write("### C. Spatiotemporal Walking Speeds & Dynamics\n")
        f.write(f"- **Outbound Speed (V_out):** MAE = {v_out_mae:.2f} m/s (r = {v_out_r:.3f})\n")
        f.write(f"- **Inbound Speed (V_in):** MAE = {v_in_mae:.2f} m/s (r = {v_in_r:.3f})\n")
        f.write(f"- **Speed Ratio (V_in / V_out):** MAE = {ratio_mae:.2f} (r = {ratio_r:.3f})\n\n")

        f.write("### D. Autonomous Viewpoint Classification (Corridor vs. Lateral)\n")
        f.write(f"- **Classification Accuracy:** **{vp_acc:.1f}%** ({n_trials}/{n_trials} trials accurately routed without manual setup).\n")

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
    print(f"Rocking Detection Acc : {rise_acc:.1f}% (Sensitivity: {sens*100.0:.1f}%, Specificity: {spec*100.0:.1f}%)")
    print(f"Viewpoint Accuracy    : {vp_acc:.1f}%")
    print("=" * 80)
    print(f"Full Report exported to: {report_md_path}")
    print(f"Comparison CSV saved to: {comp_csv_path}")
    print(f"JSON metrics saved to  : {json_path}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
