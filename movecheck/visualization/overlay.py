"""
movecheck.visualization.overlay
===============================
Skeletal wireframe drawing, phase-specific color coding, and real-time clinical HUD timer overlay.
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union
import cv2
import numpy as np

from movecheck.capture.video_reader import VideoReader
from movecheck.pose.pose_tracker import LandmarkIndex
from movecheck.segmentation.base_segmenter import (
    SegmentationResult,
    TUGPhase,
)

# MediaPipe BlazePose skeleton connections
SKELETON_CONNECTIONS: List[Tuple[int, int]] = [
    # Torso
    (LandmarkIndex.LEFT_SHOULDER, LandmarkIndex.RIGHT_SHOULDER),
    (LandmarkIndex.LEFT_SHOULDER, LandmarkIndex.LEFT_HIP),
    (LandmarkIndex.RIGHT_SHOULDER, LandmarkIndex.RIGHT_HIP),
    (LandmarkIndex.LEFT_HIP, LandmarkIndex.RIGHT_HIP),
    # Arms
    (LandmarkIndex.LEFT_SHOULDER, LandmarkIndex.LEFT_ELBOW),
    (LandmarkIndex.LEFT_ELBOW, LandmarkIndex.LEFT_WRIST),
    (LandmarkIndex.RIGHT_SHOULDER, LandmarkIndex.RIGHT_ELBOW),
    (LandmarkIndex.RIGHT_ELBOW, LandmarkIndex.RIGHT_WRIST),
    # Legs
    (LandmarkIndex.LEFT_HIP, LandmarkIndex.LEFT_KNEE),
    (LandmarkIndex.LEFT_KNEE, LandmarkIndex.LEFT_ANKLE),
    (LandmarkIndex.LEFT_ANKLE, LandmarkIndex.LEFT_HEEL),
    (LandmarkIndex.LEFT_HEEL, LandmarkIndex.LEFT_FOOT_INDEX),
    (LandmarkIndex.RIGHT_HIP, LandmarkIndex.RIGHT_KNEE),
    (LandmarkIndex.RIGHT_KNEE, LandmarkIndex.RIGHT_ANKLE),
    (LandmarkIndex.RIGHT_ANKLE, LandmarkIndex.RIGHT_HEEL),
    (LandmarkIndex.RIGHT_HEEL, LandmarkIndex.RIGHT_FOOT_INDEX),
]

# Color map for each clinical subtask (BGR format)
PHASE_COLORS: Dict[TUGPhase, Tuple[int, int, int]] = {
    TUGPhase.IDLE_SEATED: (128, 128, 128),     # Gray
    TUGPhase.SIT_TO_STAND: (0, 215, 255),      # Gold / Yellow
    TUGPhase.WALK_OUT: (255, 144, 30),         # Dodger Blue
    TUGPhase.MID_TURN: (0, 140, 255),          # Orange
    TUGPhase.WALK_BACK: (205, 90, 106),        # Slate Blue
    TUGPhase.TURN_AND_SIT: (180, 105, 255),    # Hot Pink
    TUGPhase.COMPLETED: (50, 205, 50),         # Lime Green
}


def draw_skeleton(
    frame: np.ndarray,
    landmarks: np.ndarray,
    bone_color: Tuple[int, int, int] = (240, 240, 240),
    joint_color: Tuple[int, int, int] = (0, 255, 255),
) -> None:
    """Draws keypoints and connecting bones on the video frame."""
    h, w, _ = frame.shape

    # Draw bones
    for start_idx, end_idx in SKELETON_CONNECTIONS:
        pt1 = landmarks[start_idx]
        pt2 = landmarks[end_idx]
        if np.isnan(pt1[:2]).any() or np.isnan(pt2[:2]).any():
            continue

        x1, y1 = int(pt1[0] * w), int(pt1[1] * h)
        x2, y2 = int(pt2[0] * w), int(pt2[1] * h)
        cv2.line(frame, (x1, y1), (x2, y2), bone_color, 2, cv2.LINE_AA)

    # Draw joint markers
    for idx in range(len(landmarks)):
        pt = landmarks[idx]
        if np.isnan(pt[:2]).any():
            continue
        cx, cy = int(pt[0] * w), int(pt[1] * h)
        cv2.circle(frame, (cx, cy), 4, joint_color, -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 5, (0, 0, 0), 1, cv2.LINE_AA)


def draw_hud(
    frame: np.ndarray,
    frame_idx: int,
    t_sec: float,
    current_phase: TUGPhase,
    clinical_time: float,
    total_clinical_duration: float,
    viewpoint_name: str,
    omega: float,
    sts_attempts_current: int = 0,
    sts_attempts_total: int = 0,
) -> None:
    """Draws a clean, non-overlapping responsive HUD banner with real-time phase badge, stopwatch, and attempt counter."""
    h, w, _ = frame.shape

    # Determine whether attempts badge is active
    show_attempts = (sts_attempts_total > 0) or (current_phase == TUGPhase.SIT_TO_STAND)
    banner_h = 120 if show_attempts else 95

    # Semi-transparent top HUD bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    phase_color = PHASE_COLORS.get(current_phase, (255, 255, 255))
    phase_label = current_phase.value.replace("_", " ").upper()

    # Dynamic scaling for small / portrait videos
    scale = 0.55 if w <= 720 else 0.65
    font = cv2.FONT_HERSHEY_DUPLEX

    # -------------------------------------------------------------
    # ROW 1 (y: 12 to 46): Phase Badge (Left) & Clinical Stopwatch (Right)
    # -------------------------------------------------------------
    # 1. Phase Badge (Left)
    p_text_w = cv2.getTextSize(phase_label, font, scale, 1)[0][0]
    p_badge_w = p_text_w + 20
    cv2.rectangle(frame, (15, 12), (15 + p_badge_w, 46), phase_color, -1)
    cv2.putText(
        frame,
        phase_label,
        (25, 36),
        font,
        scale,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )

    # 2. Clinical Stopwatch (Right)
    timer_text = f"TUG: {clinical_time:5.2f} s"
    if current_phase == TUGPhase.COMPLETED:
        timer_text = f"TUG: {total_clinical_duration:5.2f} s (FINAL)"

    t_scale = 0.70 if w <= 720 else 0.85
    t_size = cv2.getTextSize(timer_text, font, t_scale, 2)[0]
    timer_x = max(15 + p_badge_w + 10, w - t_size[0] - 15)
    timer_color = (0, 240, 255) if current_phase != TUGPhase.IDLE_SEATED else (180, 180, 180)
    cv2.putText(
        frame,
        timer_text,
        (timer_x, 37),
        font,
        t_scale,
        timer_color,
        2,
        cv2.LINE_AA,
    )

    # -------------------------------------------------------------
    # ROW 2 (y: 52 to 82): STS Incomplete Rise Badge & Video Clock
    # -------------------------------------------------------------
    if show_attempts:
        badge_text = f"STS ATTEMPTS: {sts_attempts_current}"
        badge_color = (0, 165, 255) if sts_attempts_current > 0 else (90, 90, 90)
        att_scale = 0.50 if w <= 720 else 0.58
        att_w = cv2.getTextSize(badge_text, font, att_scale, 1)[0][0]
        att_badge_w = att_w + 20
        cv2.rectangle(frame, (15, 52), (15 + att_badge_w, 82), badge_color, -1)
        cv2.putText(
            frame,
            badge_text,
            (25, 73),
            font,
            att_scale,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

        # Video Clock (Right of Row 2)
        clock_text = f"Clock: {t_sec:5.2f} s"
        c_size = cv2.getTextSize(clock_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0]
        clock_x = max(15 + att_badge_w + 10, w - c_size[0] - 15)
        cv2.putText(
            frame,
            clock_text,
            (clock_x, 73),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )

        # -------------------------------------------------------------
        # ROW 3 (y: 88 to 112): Metadata (Viewpoint & Frame Index)
        # -------------------------------------------------------------
        meta_text = f"View: {viewpoint_name.upper()} ({omega:.1f})  |  Frame: {frame_idx}"
        cv2.putText(
            frame,
            meta_text,
            (15, 107),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )
    else:
        # Standard 2-row layout when no attempts occurred
        clock_text = f"Clock: {t_sec:5.2f} s"
        c_size = cv2.getTextSize(clock_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0]
        clock_x = w - c_size[0] - 15
        cv2.putText(
            frame,
            clock_text,
            (clock_x, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )

        meta_text = f"View: {viewpoint_name.upper()} ({omega:.1f})  |  Frame: {frame_idx}"
        cv2.putText(
            frame,
            meta_text,
            (15, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )


def draw_invalid_hud(
    frame: np.ndarray,
    frame_idx: int,
    t_sec: float,
    viewpoint_name: str,
    omega: float,
) -> None:
    """Draws a clear red invalidity HUD banner when tracking quality fails."""
    h, w, _ = frame.shape
    banner_h = 95
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (20, 20, 35), -1)
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)

    font = cv2.FONT_HERSHEY_DUPLEX
    scale = 0.52 if w <= 720 else 0.62
    badge_label = "SYSTEM NOT VALID"
    b_text_w = cv2.getTextSize(badge_label, font, scale, 1)[0][0]
    badge_w = b_text_w + 20
    cv2.rectangle(frame, (15, 12), (15 + badge_w, 46), (40, 40, 220), -1)
    cv2.putText(frame, badge_label, (25, 36), font, scale, (255, 255, 255), 1, cv2.LINE_AA)

    status_text = "TRACKING: INVALID"
    s_scale = 0.62 if w <= 720 else 0.78
    s_size = cv2.getTextSize(status_text, font, s_scale, 2)[0]
    status_x = max(15 + badge_w + 10, w - s_size[0] - 15)
    cv2.putText(frame, status_text, (status_x, 37), font, s_scale, (80, 80, 255), 2, cv2.LINE_AA)

    clock_text = f"Clock: {t_sec:5.2f} s"
    c_size = cv2.getTextSize(clock_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0]
    cv2.putText(
        frame, clock_text, (w - c_size[0] - 15, 75),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1, cv2.LINE_AA,
    )

    meta_text = f"View: {viewpoint_name.upper()} ({omega:.1f})  |  Frame: {frame_idx}"
    cv2.putText(
        frame, meta_text, (15, 75),
        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 200, 200), 1, cv2.LINE_AA,
    )


def determine_phase_for_frame(frame_idx: int, seg_result: SegmentationResult) -> TUGPhase:
    """Identifies which TUG subtask interval contains the given frame index."""
    if frame_idx < seg_result.start_frame:
        return TUGPhase.IDLE_SEATED
    if frame_idx > seg_result.end_frame:
        return TUGPhase.COMPLETED

    for phase in [
        TUGPhase.SIT_TO_STAND,
        TUGPhase.WALK_OUT,
        TUGPhase.MID_TURN,
        TUGPhase.WALK_BACK,
        TUGPhase.TURN_AND_SIT,
    ]:
        interval = seg_result.phases.get(phase)
        if interval and interval.start_frame <= frame_idx <= interval.end_frame:
            return phase

    return TUGPhase.COMPLETED


def annotate_frame(
    frame: np.ndarray,
    frame_idx: int,
    t_sec: float,
    landmarks: np.ndarray,
    seg_result: Optional[SegmentationResult],
    viewpoint_name: str,
    omega: float,
    sts_attempts_override: Optional[int] = None,
    rocking_timestamps_override: Optional[Sequence[float]] = None,
    tracking_valid: bool = True,
) -> np.ndarray:
    """Applies both skeleton wireframe and HUD timer (or invalidity banner) to a single frame."""
    out = frame.copy()
    if not tracking_valid or seg_result is None:
        draw_skeleton(out, landmarks, bone_color=(80, 120, 255), joint_color=(0, 60, 255))
        draw_invalid_hud(
            frame=out,
            frame_idx=frame_idx,
            t_sec=t_sec,
            viewpoint_name=viewpoint_name,
            omega=omega,
        )
        return out

    current_phase = determine_phase_for_frame(frame_idx, seg_result)

    # Calculate active clinical stopwatch time
    if current_phase == TUGPhase.IDLE_SEATED:
        clinical_time = 0.0
    elif current_phase == TUGPhase.COMPLETED:
        clinical_time = seg_result.total_duration
    else:
        clinical_time = max(0.0, t_sec - seg_result.t_start)

    effective_total = (
        sts_attempts_override
        if sts_attempts_override is not None
        else seg_result.sts_attempts
    )
    effective_timestamps = (
        rocking_timestamps_override
        if rocking_timestamps_override is not None
        else seg_result.rocking_timestamps
    )

    # Incomplete chair-rise count up to current video timestamp
    current_attempts = 0
    if effective_timestamps:
        current_attempts = sum(1 for t in effective_timestamps if t <= (t_sec + 0.05))
    elif effective_total > 0 and current_phase != TUGPhase.IDLE_SEATED:
        current_attempts = effective_total

    draw_skeleton(out, landmarks)
    draw_hud(
        frame=out,
        frame_idx=frame_idx,
        t_sec=t_sec,
        current_phase=current_phase,
        clinical_time=clinical_time,
        total_clinical_duration=seg_result.total_duration,
        viewpoint_name=viewpoint_name,
        omega=omega,
        sts_attempts_current=current_attempts,
        sts_attempts_total=effective_total,
    )
    return out


def render_annotated_video(
    video_path: Union[str, Path],
    output_path: Union[str, Path],
    landmarks_seq: np.ndarray,
    timestamps: np.ndarray,
    seg_result: Optional[SegmentationResult],
    viewpoint_name: str,
    omega: float,
    sts_attempts_override: Optional[int] = None,
    rocking_timestamps_override: Optional[Sequence[float]] = None,
    tracking_valid: bool = True,
) -> Path:
    """
    Renders an annotated MP4 video file with skeleton overlay and clinical timer HUD.

    Args:
        video_path: Input video path.
        output_path: Destination path for exported .mp4.
        landmarks_seq: Array of shape (N, 33, 4).
        timestamps: Array of shape (N,).
        seg_result: Completed SegmentationResult, or None when tracking is invalid.
        viewpoint_name: Viewpoint mode name (e.g. "Lateral" or "Corridor").
        omega: Perspective ratio value.
        sts_attempts_override: Optional rocking count override (e.g. from KinematicMetrics).
        rocking_timestamps_override: Optional rocking event timestamps aligned with count.
        tracking_valid: Whether tracking passed the quality validity gate.

    Returns:
        Path to generated video file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    reader = VideoReader(video_path)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        reader.fps,
        (reader.width, reader.height),
    )

    try:
        for frame_idx, t_sec, frame in reader.read_frames():
            if frame_idx < len(landmarks_seq):
                lm = landmarks_seq[frame_idx]
            else:
                lm = np.full((33, 4), np.nan)

            annotated = annotate_frame(
                frame=frame,
                frame_idx=frame_idx,
                t_sec=t_sec,
                landmarks=lm,
                seg_result=seg_result,
                viewpoint_name=viewpoint_name,
                omega=omega,
                sts_attempts_override=sts_attempts_override,
                rocking_timestamps_override=rocking_timestamps_override,
                tracking_valid=tracking_valid,
            )
            writer.write(annotated)
    finally:
        writer.release()
        reader.close()

    return output_path
