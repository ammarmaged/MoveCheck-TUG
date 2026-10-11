"""
movecheck.visualization.overlay
===============================
Skeletal wireframe drawing, phase-specific color coding, and real-time clinical HUD timer overlay.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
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
) -> None:
    """Draws the semi-transparent top HUD banner with real-time phase badge and stopwatch."""
    h, w, _ = frame.shape

    # Semi-transparent top HUD bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 95), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    phase_color = PHASE_COLORS.get(current_phase, (255, 255, 255))
    phase_label = current_phase.value.replace("_", " ").upper()

    # 1. Phase Badge (Top Left)
    cv2.rectangle(frame, (15, 15), (280, 50), phase_color, -1)
    cv2.putText(
        frame,
        phase_label,
        (25, 40),
        cv2.FONT_HERSHEY_DUPLEX,
        0.65,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )

    # 2. Viewpoint & Frame Index
    cv2.putText(
        frame,
        f"View: {viewpoint_name.upper()} (Omega={omega:.2f})  |  Frame: {frame_idx}",
        (15, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )

    # 3. Clinical Stopwatch (Top Right)
    timer_text = f"TUG: {clinical_time:5.2f} s"
    if current_phase == TUGPhase.COMPLETED:
        timer_text = f"TUG: {total_clinical_duration:5.2f} s (FINAL)"

    text_size = cv2.getTextSize(timer_text, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)[0]
    timer_x = w - text_size[0] - 20
    cv2.putText(
        frame,
        timer_text,
        (timer_x, 42),
        cv2.FONT_HERSHEY_DUPLEX,
        0.9,
        (0, 255, 255) if current_phase != TUGPhase.IDLE_SEATED else (180, 180, 180),
        2,
        cv2.LINE_AA,
    )

    # Video stream timeline
    cv2.putText(
        frame,
        f"Video Clock: {t_sec:5.2f} s",
        (timer_x, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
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
    seg_result: SegmentationResult,
    viewpoint_name: str,
    omega: float,
) -> np.ndarray:
    """Applies both skeleton wireframe and HUD timer to a single frame."""
    out = frame.copy()
    current_phase = determine_phase_for_frame(frame_idx, seg_result)

    # Calculate active clinical stopwatch time
    if current_phase == TUGPhase.IDLE_SEATED:
        clinical_time = 0.0
    elif current_phase == TUGPhase.COMPLETED:
        clinical_time = seg_result.total_duration
    else:
        clinical_time = max(0.0, t_sec - seg_result.t_start)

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
    )
    return out


def render_annotated_video(
    video_path: Union[str, Path],
    output_path: Union[str, Path],
    landmarks_seq: np.ndarray,
    timestamps: np.ndarray,
    seg_result: SegmentationResult,
    viewpoint_name: str,
    omega: float,
) -> Path:
    """
    Renders an annotated MP4 video file with skeleton overlay and clinical timer HUD.

    Args:
        video_path: Input video path.
        output_path: Destination path for exported .mp4.
        landmarks_seq: Array of shape (N, 33, 4).
        timestamps: Array of shape (N,).
        seg_result: Completed SegmentationResult.
        viewpoint_name: Viewpoint mode name (e.g. "Lateral" or "Corridor").
        omega: Perspective ratio value.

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
            )
            writer.write(annotated)
    finally:
        writer.release()
        reader.close()

    return output_path
