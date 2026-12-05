"""
movecheck.visualization.report_writer
=====================================
Generates Tier 2 Objective Clinical Mobility Summary Cards (HTML/Markdown)
and Tier 3 Structured Tabular Feature Exports (CSV/JSON) for downstream ML research.
"""

from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, Union
import numpy as np
import pandas as pd

from movecheck.pose.pose_tracker import LandmarkIndex
from movecheck.signal_processing.filters import butterworth_lowpass_filter
from movecheck.signal_processing.normalizer import (
    compute_torso_length,
    compute_trunk_angle,
)
from movecheck.visualization.overlay import determine_phase_for_frame

CLINICAL_DISCLAIMER = (
    "ASSISTIVE SCREENING REPORT: This software provides objective biomechanical measurements "
    "of TUG performance. It does not provide medical diagnoses, clinical determinations of fall risk, "
    "or prospective fall predictions. All clinical evaluations and intervention decisions must be "
    "made by a qualified healthcare professional."
)


def export_trial_csv(metrics_data: Dict[str, Any], output_path: Union[str, Path]) -> Path:
    """
    Exports structured Tier 3 feature vector as a flat CSV row.

    Args:
        metrics_data: Dictionary containing duration, kinematic, and trial parameters.
        output_path: Path to target CSV file.

    Returns:
        Path to written CSV file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame([metrics_data])
    df.to_csv(output_path, index=False)
    return output_path


def export_trial_json(metrics_data: Dict[str, Any], output_path: Union[str, Path]) -> Path:
    """
    Exports structured Tier 3 feature dictionary as JSON.

    Args:
        metrics_data: Dictionary of trial parameters and extracted metrics.
        output_path: Path to target JSON file.

    Returns:
        Path to written JSON file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=2)
    return output_path


def _fmt_num(value: Any, fmt: str = ".2f", suffix: str = "") -> str:
    """Formats numeric metric values safely, falling back to N/A when missing."""
    if value is None:
        return "N/A"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if np.isnan(num):
        return "N/A"
    return f"{num:{fmt}}{suffix}"


def _tracking_status_line(metrics_data: Dict[str, Any]) -> str:
    """Formats a concise single-line tracking validity summary."""
    status = str(metrics_data.get("tracking_status") or ("VALID" if metrics_data.get("tracking_valid", True) else "INVALID")).upper()
    inv_cnt = metrics_data.get("invalid_frame_count")
    tot_cnt = metrics_data.get("total_frames")
    inv_pct = metrics_data.get("invalid_frame_pct")
    burst_pct = metrics_data.get("peak_burst_pct")
    if inv_cnt is not None and tot_cnt:
        return (
            f"{status} ({int(inv_cnt)}/{int(tot_cnt)} invalid = "
            f"{_fmt_num(inv_pct, '.1f', '%')}, peak 1s burst = {_fmt_num(burst_pct, '.1f', '%')})"
        )
    return status


def generate_clinical_summary_text(metrics_data: Dict[str, Any]) -> str:
    """Formats an Objective Clinical Mobility Summary Card in plaintext / Markdown."""
    is_valid = bool(metrics_data.get("tracking_valid", True))
    omega = metrics_data.get("viewpoint_omega")
    omega_str = f"{float(omega):.2f}" if omega is not None else "N/A"
    lines = [
        "=" * 70,
        " MOVECHECK-TUG : CLINICAL MOBILITY SUMMARY CARD",
        "=" * 70,
        f"Trial Recording  : {metrics_data.get('video_name', 'Unknown')}",
        f"Processed Date   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Camera Viewpoint : {str(metrics_data.get('viewpoint_mode', 'unknown')).upper()} (Omega = {omega_str})",
        f"Tracking Quality : {_tracking_status_line(metrics_data)}",
        "-" * 70,
    ]
    if not is_valid:
        lines.extend([
            "SYSTEM VALIDITY NOTICE:",
            f"  • Status  : SYSTEM NOT VALID FOR THIS VIDEO",
            f"  • Details : {metrics_data.get('tracking_quality_note') or metrics_data.get('error', 'Low tracking quality.')}",
            "  • Metrics : Subtask durations, walking speeds, and cadence are withheld.",
        ])
    else:
        lines.extend([
            "TEMPORAL SUBTASK PROFILE (Total Elapsed Time):",
            f"  • Total TUG Duration   : {metrics_data.get('total_duration_sec', 0.0):5.2f} s",
            f"  • Sit-to-Stand (Phase 1): {metrics_data.get('t_sit_to_stand_sec', 0.0):5.2f} s ({metrics_data.get('pct_sit_to_stand', 0.0):4.1f}%)",
            f"  • Walk-Out     (Phase 2): {metrics_data.get('t_walk_out_sec', 0.0):5.2f} s ({metrics_data.get('pct_walk_out', 0.0):4.1f}%)",
            f"  • 180° Turn    (Phase 3): {metrics_data.get('t_mid_turn_sec', 0.0):5.2f} s ({metrics_data.get('pct_mid_turn', 0.0):4.1f}%)",
            f"  • Walk-In      (Phase 4): {metrics_data.get('t_walk_in_sec', 0.0):5.2f} s ({metrics_data.get('pct_walk_in', 0.0):4.1f}%)",
            f"  • Stand-to-Sit (Phase 5): {metrics_data.get('t_stand_to_sit_sec', 0.0):5.2f} s ({metrics_data.get('pct_stand_to_sit', 0.0):4.1f}%)",
            "-" * 70,
            "SPATIOTEMPORAL & KINEMATIC BIOMARKERS:",
            f"  • Outbound Walk Speed   : {metrics_data.get('walk_out_speed_mps', 0.0):5.2f} m/s",
            f"  • Inbound Walk Speed    : {metrics_data.get('walk_in_speed_mps', 0.0):5.2f} m/s",
            f"  • Speed Ratio (In/Out)  : {metrics_data.get('speed_ratio', 0.0):5.2f}",
            f"  • Cadence               : {metrics_data.get('cadence_steps_per_min', 0.0):5.1f} steps/min",
            f"  • Incomplete STS Rises  : {metrics_data.get('sts_rocking_attempts', 0)} rocking cycle(s)",
        ])
    lines.extend([
        "=" * 70,
        CLINICAL_DISCLAIMER,
        "=" * 70,
    ])
    return "\n".join(lines)


def export_clinical_summary_html(metrics_data: Dict[str, Any], output_path: Union[str, Path]) -> Path:
    """
    Renders an HTML Clinical Mobility Summary Card with styled metrics and non-diagnostic notice.

    Args:
        metrics_data: Flat dictionary of trial metrics.
        output_path: Path to target HTML file.

    Returns:
        Path to written HTML file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    is_valid = bool(metrics_data.get("tracking_valid", True))
    tracking_summary = _tracking_status_line(metrics_data)
    omega = metrics_data.get("viewpoint_omega")
    omega_str = _fmt_num(omega, ".2f")
    badge_bg = "#dcfce7" if is_valid else "#fee2e2"
    badge_fg = "#166534" if is_valid else "#991b1b"

    if is_valid:
        body_section = f"""
  <div class="grid">
    <div>
      <div class="section-title">Temporal Subtasks Breakdown</div>
      <table>
        <tr><th>Subtask Phase</th><th style="text-align:right">Time (s)</th><th style="text-align:right">Ratio</th></tr>
        <tr><td>1. Sit-to-Stand</td><td class="val">{_fmt_num(metrics_data.get('t_sit_to_stand_sec'), '.2f', ' s')}</td><td class="val">{_fmt_num(metrics_data.get('pct_sit_to_stand'), '.1f', '%')}</td></tr>
        <tr><td>2. Walk-Out</td><td class="val">{_fmt_num(metrics_data.get('t_walk_out_sec'), '.2f', ' s')}</td><td class="val">{_fmt_num(metrics_data.get('pct_walk_out'), '.1f', '%')}</td></tr>
        <tr><td>3. 180° Turn</td><td class="val">{_fmt_num(metrics_data.get('t_mid_turn_sec'), '.2f', ' s')}</td><td class="val">{_fmt_num(metrics_data.get('pct_mid_turn'), '.1f', '%')}</td></tr>
        <tr><td>4. Walk-In</td><td class="val">{_fmt_num(metrics_data.get('t_walk_in_sec'), '.2f', ' s')}</td><td class="val">{_fmt_num(metrics_data.get('pct_walk_in'), '.1f', '%')}</td></tr>
        <tr><td>5. Stand-to-Sit</td><td class="val">{_fmt_num(metrics_data.get('t_stand_to_sit_sec'), '.2f', ' s')}</td><td class="val">{_fmt_num(metrics_data.get('pct_stand_to_sit'), '.1f', '%')}</td></tr>
        <tr class="total-row"><td>Total Duration</td><td class="val">{_fmt_num(metrics_data.get('total_duration_sec'), '.2f', ' s')}</td><td class="val">100.0%</td></tr>
      </table>
    </div>
    <div>
      <div class="section-title">Biomechanical Kinematics</div>
      <table>
        <tr><th>Kinematic Biomarker</th><th style="text-align:right">Measurement</th></tr>
        <tr><td>Outbound Walking Speed</td><td class="val">{_fmt_num(metrics_data.get('walk_out_speed_mps'), '.2f', ' m/s')}</td></tr>
        <tr><td>Inbound Walking Speed</td><td class="val">{_fmt_num(metrics_data.get('walk_in_speed_mps'), '.2f', ' m/s')}</td></tr>
        <tr><td>Speed Ratio (In / Out)</td><td class="val">{_fmt_num(metrics_data.get('speed_ratio'), '.2f')}</td></tr>
        <tr><td>Cadence</td><td class="val">{_fmt_num(metrics_data.get('cadence_steps_per_min'), '.1f', ' steps/min')}</td></tr>
        <tr><td>Incomplete Chair Rises</td><td class="val">{metrics_data.get('sts_rocking_attempts', 0)}</td></tr>
      </table>
    </div>
  </div>
"""
    else:
        detail_msg = metrics_data.get("tracking_quality_note") or metrics_data.get("error") or "Pose tracking failed validity thresholds."
        body_section = f"""
  <div style="padding: 18px 20px; background: #fef2f2; border: 1px solid #fecaca; border-left: 5px solid #dc2626; border-radius: 8px; margin-bottom: 20px; color: #7f1d1d;">
    <div style="font-size: 16px; font-weight: 700; margin-bottom: 8px;">SYSTEM NOT VALID FOR THIS VIDEO</div>
    <div style="font-size: 14px; line-height: 1.5; margin-bottom: 10px;">{detail_msg}</div>
    <div style="font-size: 13px; color: #991b1b;">
      Clinical subtask durations, walking speeds, and cadence are intentionally withheld so unreliable pose tracking is not reported as valid clinical output.
    </div>
  </div>
"""

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>MoveCheck-TUG Clinical Report</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background-color: #f8fafc;
    color: #1e293b;
    margin: 0;
    padding: 24px;
  }}
  .card {{
    max-width: 780px;
    margin: 0 auto;
    background: #ffffff;
    border-radius: 12px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.06);
    padding: 28px;
    border: 1px solid #e2e8f0;
  }}
  h1 {{ font-size: 22px; color: #0f172a; margin-top: 0; margin-bottom: 6px; }}
  .subtitle {{ font-size: 14px; color: #64748b; margin-bottom: 20px; line-height: 1.8; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 20px; }}
  .section-title {{
    font-size: 15px; font-weight: 600; color: #334155;
    border-bottom: 2px solid #e2e8f0; padding-bottom: 6px; margin-bottom: 12px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  th, td {{ padding: 8px 10px; text-align: left; }}
  th {{ color: #64748b; font-weight: 500; border-bottom: 1px solid #cbd5e1; }}
  td {{ border-bottom: 1px solid #f1f5f9; }}
  .val {{ font-weight: 600; color: #0f172a; text-align: right; }}
  .total-row {{ background-color: #f1f5f9; font-weight: 700; }}
  .badge {{
    display: inline-block; padding: 4px 10px; border-radius: 20px;
    font-size: 12px; font-weight: 600; background: #e0f2fe; color: #0284c7;
  }}
  .status-badge {{
    display: inline-block; padding: 4px 10px; border-radius: 20px;
    font-size: 12px; font-weight: 600; background: {badge_bg}; color: {badge_fg};
  }}
  .disclaimer-box {{
    margin-top: 24px;
    padding: 14px 16px;
    background: #fffbeb;
    border: 1px solid #fef3c7;
    border-left: 4px solid #f59e0b;
    border-radius: 6px;
    font-size: 12px;
    line-height: 1.5;
    color: #92400e;
  }}
</style>
</head>
<body>
<div class="card">
  <h1>MoveCheck-TUG Assistive Screening Report</h1>
  <div class="subtitle">
    Trial: <strong>{metrics_data.get('video_name', 'N/A')}</strong> | View: <span class="badge">{str(metrics_data.get('viewpoint_mode', 'unknown')).upper()} (Ω={omega_str})</span> | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}<br>
    Tracking: <span class="status-badge">{tracking_summary}</span>
  </div>
{body_section}
  <div class="disclaimer-box">
    <strong>DISCLAIMER:</strong> {CLINICAL_DISCLAIMER}
  </div>
</div>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    return output_path


def export_frame_data_csv(
    landmarks_seq: np.ndarray,
    timestamps: np.ndarray,
    segmentation: Any,
    profile: Any,
    fps: float,
    output_path: Union[str, Path],
) -> Path:
    """
    Exports comprehensive frame-by-frame kinematic diagnostic telemetry to a CSV file.

    Columns include:
      - frame_idx, timestamp_sec, phase
      - mid_hip_y_raw, mid_hip_y_filt, vel_y
      - mid_hip_x_raw, mid_hip_x_filt, vel_x
      - torso_length_raw, torso_length_filt, dh_dt
      - shoulder_delta_x_raw, shoulder_delta_x_filt, shoulder_width_filt
      - trunk_angle_raw_deg, trunk_angle_filt_deg
      - left_foot_speed, right_foot_speed
      - left_heel_x, left_heel_y, right_heel_x, right_heel_y
      - baseline_hip_y, baseline_torso_length, viewpoint_mode
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_frames = len(landmarks_seq)
    fps = max(float(fps), 1.0)

    # 1. Determine active phase for each frame
    frame_phases = [
        determine_phase_for_frame(f, segmentation).value for f in range(n_frames)
    ]

    # 2. Extract raw coordinates
    mid_hip_y_raw = (
        landmarks_seq[:, LandmarkIndex.LEFT_HIP, 1]
        + landmarks_seq[:, LandmarkIndex.RIGHT_HIP, 1]
    ) / 2.0
    mid_hip_x_raw = (
        landmarks_seq[:, LandmarkIndex.LEFT_HIP, 0]
        + landmarks_seq[:, LandmarkIndex.RIGHT_HIP, 0]
    ) / 2.0

    shoulder_delta_x_raw = (
        landmarks_seq[:, LandmarkIndex.LEFT_SHOULDER, 0]
        - landmarks_seq[:, LandmarkIndex.RIGHT_SHOULDER, 0]
    )

    torso_lengths_raw = np.array([compute_torso_length(lm) for lm in landmarks_seq])
    trunk_angles_raw = np.array([compute_trunk_angle(lm) for lm in landmarks_seq])

    # 3. Filtered trajectories
    hip_y_filt = butterworth_lowpass_filter(mid_hip_y_raw, cutoff_hz=1.2, fs=fps)
    hip_x_filt = butterworth_lowpass_filter(mid_hip_x_raw, cutoff_hz=1.2, fs=fps)
    torso_lengths_filt = butterworth_lowpass_filter(torso_lengths_raw, cutoff_hz=1.0, fs=fps)
    trunk_angles_filt = butterworth_lowpass_filter(trunk_angles_raw, cutoff_hz=1.2, fs=fps)
    shoulder_delta_x_filt = butterworth_lowpass_filter(shoulder_delta_x_raw, cutoff_hz=1.0, fs=fps)
    shoulder_width_filt = np.abs(shoulder_delta_x_filt)

    # 4. Velocities
    vel_y = np.gradient(hip_y_filt, timestamps)
    vel_x = np.gradient(hip_x_filt, timestamps)
    dh_dt = np.gradient(torso_lengths_filt, timestamps)

    # 5. Foot tracking and foot speeds
    left_heel = landmarks_seq[:, LandmarkIndex.LEFT_HEEL, :2]
    right_heel = landmarks_seq[:, LandmarkIndex.RIGHT_HEEL, :2]
    left_toe = landmarks_seq[:, LandmarkIndex.LEFT_FOOT_INDEX, :2]
    right_toe = landmarks_seq[:, LandmarkIndex.RIGHT_FOOT_INDEX, :2]

    left_foot_speed = np.linalg.norm(np.gradient(left_heel, axis=0), axis=1) + np.linalg.norm(
        np.gradient(left_toe, axis=0), axis=1
    )
    right_foot_speed = np.linalg.norm(np.gradient(right_heel, axis=0), axis=1) + np.linalg.norm(
        np.gradient(right_toe, axis=0), axis=1
    )

    # 6. Build DataFrame
    df = pd.DataFrame(
        {
            "frame_idx": np.arange(n_frames),
            "timestamp_sec": np.round(timestamps, 3),
            "phase": frame_phases,
            "mid_hip_y_raw": np.round(mid_hip_y_raw, 4),
            "mid_hip_y_filt": np.round(hip_y_filt, 4),
            "vel_y": np.round(vel_y, 4),
            "mid_hip_x_raw": np.round(mid_hip_x_raw, 4),
            "mid_hip_x_filt": np.round(hip_x_filt, 4),
            "vel_x": np.round(vel_x, 4),
            "torso_length_raw": np.round(torso_lengths_raw, 4),
            "torso_length_filt": np.round(torso_lengths_filt, 4),
            "dh_dt": np.round(dh_dt, 4),
            "shoulder_delta_x_raw": np.round(shoulder_delta_x_raw, 4),
            "shoulder_delta_x_filt": np.round(shoulder_delta_x_filt, 4),
            "shoulder_width_filt": np.round(shoulder_width_filt, 4),
            "trunk_angle_raw_deg": np.round(trunk_angles_raw, 2),
            "trunk_angle_filt_deg": np.round(trunk_angles_filt, 2),
            "left_foot_speed": np.round(left_foot_speed, 4),
            "right_foot_speed": np.round(right_foot_speed, 4),
            "left_heel_x": np.round(left_heel[:, 0], 4),
            "left_heel_y": np.round(left_heel[:, 1], 4),
            "right_heel_x": np.round(right_heel[:, 0], 4),
            "right_heel_y": np.round(right_heel[:, 1], 4),
            "baseline_hip_y": np.round(profile.baseline_hip_y, 4),
            "baseline_torso_length": np.round(profile.baseline_torso_length, 4),
            "viewpoint_mode": profile.viewpoint.mode.value,
        }
    )

    df.to_csv(output_path, index=False)
    return output_path
