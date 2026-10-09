"""
scripts.visualize_tug_playback
==============================
Interactive video player with skeletal HUD overlay and clinical TUG phase tracking.
"""

import sys
from pathlib import Path

# Add project root directory to Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import cv2
import numpy as np

from movecheck.capture.video_reader import VideoReader
from movecheck.calibration.resting_buffer import RestingBuffer
from movecheck.calibration.viewpoint_classifier import ViewpointMode
from movecheck.pose.pose_tracker import PoseTracker, LandmarkIndex
from movecheck.segmentation.base_segmenter import TUGPhase
from movecheck.segmentation.corridor_segmenter import CorridorSegmenter
from movecheck.segmentation.lateral_segmenter import LateralSegmenter

# BlazePose skeleton bone connections
SKELETON_CONNECTIONS = [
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

PHASE_COLORS = {
    TUGPhase.IDLE_SEATED: (128, 128, 128),     # Gray
    TUGPhase.SIT_TO_STAND: (0, 215, 255),      # Gold / Yellow
    TUGPhase.WALK_OUT: (255, 144, 30),         # Dodger Blue
    TUGPhase.MID_TURN: (0, 140, 255),          # Orange
    TUGPhase.WALK_BACK: (205, 90, 106),        # Slate Blue
    TUGPhase.TURN_AND_SIT: (180, 105, 255),    # Hot Pink
    TUGPhase.COMPLETED: (50, 205, 50),         # Lime Green
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize TUG segmentation with interactive playback.")
    parser.add_argument("--video", type=str, required=True, help="Path to input video (.mp4).")
    parser.add_argument("--buffer-size", type=int, default=30, help="Resting calibration frames.")
    parser.add_argument("--save", action="store_true", help="Save annotated video to data/outputs/.")
    return parser.parse_args()


def draw_skeleton(frame: np.ndarray, landmarks: np.ndarray) -> None:
    """Draws keypoints and connecting bones on the frame."""
    h, w, _ = frame.shape

    # Draw bones
    for start_idx, end_idx in SKELETON_CONNECTIONS:
        pt1 = landmarks[start_idx]
        pt2 = landmarks[end_idx]
        if np.isnan(pt1[:2]).any() or np.isnan(pt2[:2]).any():
            continue

        x1, y1 = int(pt1[0] * w), int(pt1[1] * h)
        x2, y2 = int(pt2[0] * w), int(pt2[1] * h)
        cv2.line(frame, (x1, y1), (x2, y2), (240, 240, 240), 2, cv2.LINE_AA)

    # Draw joint markers
    for idx in range(len(landmarks)):
        pt = landmarks[idx]
        if np.isnan(pt[:2]).any():
            continue
        cx, cy = int(pt[0] * w), int(pt[1] * h)
        cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1, cv2.LINE_AA)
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
    """Draws clinical metrics, current phase banner, and stopwatch on the frame."""
    h, w, _ = frame.shape

    # Semi-transparent top HUD bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 95), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Phase badge color
    phase_color = PHASE_COLORS.get(current_phase, (255, 255, 255))
    phase_label = current_phase.value.replace("_", " ").upper()

    # 1. Phase Badge (Top Left)
    cv2.rectangle(frame, (15, 15), (270, 50), phase_color, -1)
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
        f"View: {viewpoint_name} (Omega={omega:.2f})  |  Frame: {frame_idx}",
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


def determine_phase_for_frame(frame_idx: int, seg_result) -> TUGPhase:
    """Finds which phase interval contains the given frame index."""
    if frame_idx < seg_result.start_frame:
        return TUGPhase.IDLE_SEATED
    if frame_idx > seg_result.end_frame:
        return TUGPhase.COMPLETED

    # Check phase intervals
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


def main() -> None:
    args = parse_args()
    video_path = Path(args.video)

    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    # Pass 1: Ingestion, Pose Extraction, and Clinical Segmentation
    print("=" * 65)
    print(f" PASS 1: Segmenting '{video_path.name}'...")
    print("=" * 65)

    reader = VideoReader(str(video_path))
    tracker = PoseTracker(model_path="models/pose_landmarker_full.task")
    buffer = RestingBuffer(buffer_size=args.buffer_size)

    all_landmarks = []
    timestamps = []
    calibration_profile = None

    with reader, tracker:
        for frame_idx, t_sec, frame in reader.read_frames():
            landmarks = tracker.extract_landmarks(frame)
            all_landmarks.append(landmarks)
            timestamps.append(t_sec)

            if not buffer.is_full:
                buffer.add_frame(landmarks)
                if buffer.is_full and calibration_profile is None:
                    calibration_profile = buffer.compute_profile()

    all_landmarks = np.array(all_landmarks)
    timestamps = np.array(timestamps)

    vp = calibration_profile.viewpoint
    if vp.mode == ViewpointMode.LATERAL:
        segmenter = LateralSegmenter(calibration_profile, fps=reader.fps)
    else:
        segmenter = CorridorSegmenter(calibration_profile, fps=reader.fps)

    seg_result = segmenter.segment(all_landmarks, timestamps)

    print(f"  • Classified Mode    : {vp.mode.value.upper()} (Omega = {vp.omega:.2f})")
    print(f"  • Start Time (t_start): {seg_result.t_start:.2f} s (Frame {seg_result.start_frame})")
    print(f"  • End Time (t_end)    : {seg_result.t_end:.2f} s (Frame {seg_result.end_frame})")
    print(f"  • Total TUG Duration  : {seg_result.total_duration:.2f} s\n")

    # Pass 2: Interactive Playback & HUD Visualization
    print("=" * 65)
    print(" PASS 2: Launching Interactive Visual Player")
    print(" Controls: [SPACE] = Pause/Resume | [D] = Step 1 Frame | [Q] = Exit")
    print("=" * 65)

    writer = None
    if args.save:
        out_dir = Path("data/outputs")
        out_dir.mkdir(parents=True, exist_ok=True)
        save_path = out_dir / f"{video_path.stem}_annotated.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(save_path), fourcc, reader.fps, (reader.width, reader.height))
        print(f"Saving rendered video to: {save_path.resolve()}")

    window_name = f"MoveCheck-TUG Visual Inspector: {video_path.name}"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    frame_delay = max(1, int(1000.0 / reader.fps))
    paused = False

    with VideoReader(str(video_path)) as play_reader:
        for frame_idx, t_sec, frame in play_reader.read_frames():
            landmarks = all_landmarks[frame_idx]

            # 1. Overlay Skeleton
            if not np.isnan(landmarks).all():
                draw_skeleton(frame, landmarks)

            # 2. Compute Current Phase & Clinical Stopwatch
            current_phase = determine_phase_for_frame(frame_idx, seg_result)

            if frame_idx < seg_result.start_frame:
                clinical_time = 0.0
            elif frame_idx > seg_result.end_frame:
                clinical_time = seg_result.total_duration
            else:
                clinical_time = max(0.0, t_sec - seg_result.t_start)

            # 3. Draw HUD Overlay
            draw_hud(
                frame=frame,
                frame_idx=frame_idx,
                t_sec=t_sec,
                current_phase=current_phase,
                clinical_time=clinical_time,
                total_clinical_duration=seg_result.total_duration,
                viewpoint_name=vp.mode.value.upper(),
                omega=vp.omega,
            )

            if writer is not None:
                writer.write(frame)

            # Display window
            cv2.imshow(window_name, frame)

            # Interactive loop handling
            while True:
                key = cv2.waitKey(0 if paused else frame_delay) & 0xFF

                if key == ord("q") or key == 27:  # Q or ESC
                    paused = False
                    break
                elif key == 32:  # SPACEBAR
                    paused = not paused
                    if not paused:
                        break
                elif key == ord("d"):  # D steps forward one frame
                    paused = True
                    break
                else:
                    if not paused:
                        break

            if key == ord("q") or key == 27:
                print("\nPlayback interrupted by user.")
                break

    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print("\nVisual playback complete.")


if __name__ == "__main__":
    main()