"""
scripts.test_video_calibration
==============================
Diagnostic verification script to test Phases 1-4 on real TUG videos.
"""
import sys
from pathlib import Path

# Add project root directory to Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np

from movecheck.capture.video_reader import VideoReader
from movecheck.calibration.resting_buffer import RestingBuffer
from movecheck.pose.pose_tracker import PoseTracker, LandmarkIndex
from movecheck.signal_processing.filters import butterworth_lowpass_filter
from movecheck.signal_processing.normalizer import compute_trunk_angle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test MoveCheck-TUG calibration on a video.")
    parser.add_argument("--video", type=str, required=True, help="Path to input .mp4 video file.")
    parser.add_argument("--buffer-size", type=int, default=30, help="Calibration frame count (default: 30).")
    parser.add_argument("--output-dir", type=str, default="data/outputs", help="Directory to save diagnostic plots.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    video_path = Path(args.video)

    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print(f" PROCESSING VIDEO: {video_path.name}")
    print("=" * 65)

    reader = VideoReader(str(video_path))
    print(f"Video Stream Info:")
    print(f"  • Resolution   : {reader.width} x {reader.height}")
    print(f"  • Frame Rate   : {reader.fps:.2f} FPS")
    print(f"  • Total Frames : {reader.frame_count}")
    print(f"  • Duration     : {reader.duration:.2f} seconds\n")

    tracker = PoseTracker(model_path="models/pose_landmarker_full.task")
    buffer = RestingBuffer(buffer_size=args.buffer_size, k_hip=3.0, k_trunk=3.0)

    all_landmarks = []
    timestamps = []
    frames_processed = 0
    valid_detections = 0
    calibration_profile = None

    print(f"Extracting landmarks and buffering initial {args.buffer_size} resting frames...")

    with reader, tracker:
        for frame_idx, t_sec, frame in reader.read_frames():
            landmarks = tracker.extract_landmarks(frame)
            all_landmarks.append(landmarks)
            timestamps.append(t_sec)
            frames_processed += 1

            if not np.isnan(landmarks).all():
                valid_detections += 1

            # Feed calibration buffer
            if not buffer.is_full:
                buffer.add_frame(landmarks)
                if buffer.is_full and calibration_profile is None:
                    calibration_profile = buffer.compute_profile()

    detection_rate = (valid_detections / frames_processed) * 100.0 if frames_processed > 0 else 0.0
    print(f"  • Pose Detection Success Rate: {detection_rate:.1f}% ({valid_detections}/{frames_processed} frames)\n")

    if calibration_profile is None:
        raise RuntimeError("Failed to build calibration profile: not enough valid resting frames detected.")

    vp = calibration_profile.viewpoint
    print("-" * 65)
    print(" CALIBRATION & VIEWPOINT CLASSIFICATION RESULTS")
    print("-" * 65)
    print(f"  • Classified Mode     : {vp.mode.value.upper()} MODE")
    print(f"  • Perspective Metric Ω: {vp.omega:.4f}  (Threshold: 1.00)")
    print(f"  • Shoulder Span Ratio : {vp.r_shoulder:.4f}")
    print(f"  • Thigh Span Ratio    : {vp.r_thigh:.4f}")
    print(f"  • Seated Torso Length : {calibration_profile.baseline_torso_length:.4f} (normalized units)\n")

    print(f"Resting Baseline & Dynamic Noise Thresholds:")
    print(f"  • Baseline Seated Hip Y : {calibration_profile.baseline_hip_y:.4f}  (MAD: {calibration_profile.hip_y_mad:.4f})")
    print(f"  • Hip Rise Start Trigger: < {calibration_profile.hip_start_threshold:.4f} (Y decreases upward)")
    print(f"  • Baseline Trunk Angle  : {calibration_profile.baseline_trunk_angle:.2f}° (MAD: {calibration_profile.trunk_angle_mad:.2f}°)")
    print(f"  • Trunk Lean Trigger    : > {calibration_profile.trunk_start_threshold:.2f}°")
    print("-" * 65)

    # Convert to array of shape (N, 33, 4)
    all_landmarks = np.array(all_landmarks)
    timestamps = np.array(timestamps)

    # Extract continuous trajectories for hip altitude and trunk angle
    mid_hip_y = (
        all_landmarks[:, LandmarkIndex.LEFT_HIP, 1] + all_landmarks[:, LandmarkIndex.RIGHT_HIP, 1]
    ) / 2.0
    trunk_angles = np.array([compute_trunk_angle(f) for f in all_landmarks])

    # Filter with zero-lag Butterworth filter
    filtered_hip_y = butterworth_lowpass_filter(mid_hip_y, cutoff_hz=1.2, fs=reader.fps)
    filtered_trunk_angles = butterworth_lowpass_filter(trunk_angles, cutoff_hz=1.2, fs=reader.fps)

    # Generate diagnostic plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    # Plot 1: Hip Height
    ax1.plot(timestamps, mid_hip_y, label="Raw Mid-Hip Y", color="lightgray", linewidth=1.0)
    ax1.plot(timestamps, filtered_hip_y, label="Filtered Mid-Hip Y", color="tab:blue", linewidth=2.0)
    ax1.axhline(calibration_profile.baseline_hip_y, color="green", linestyle="--", label="Seated Baseline")
    ax1.axhline(calibration_profile.hip_start_threshold, color="red", linestyle=":", label="Start Trigger Threshold")
    ax1.invert_yaxis()  # Invert Y so up in image space corresponds to higher altitude
    ax1.set_ylabel("Normalized Hip Y (Inverted)")
    ax1.set_title(f"TUG Kinematic Trajectories - Viewpoint: {vp.mode.value.upper()} (Ω = {vp.omega:.2f})")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right")

    # Plot 2: Trunk Angle
    ax2.plot(timestamps, trunk_angles, label="Raw Trunk Angle", color="lightgray", linewidth=1.0)
    ax2.plot(timestamps, filtered_trunk_angles, label="Filtered Trunk Angle", color="tab:orange", linewidth=2.0)
    ax2.axhline(calibration_profile.baseline_trunk_angle, color="green", linestyle="--", label="Resting Tilt")
    ax2.axhline(calibration_profile.trunk_start_threshold, color="red", linestyle=":", label="Start Trigger Threshold")
    ax2.set_ylabel("Trunk Angle (Degrees)")
    ax2.set_xlabel("Time (seconds)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right")

    plot_file = out_dir / f"{video_path.stem}_calibration_check.png"
    plt.tight_layout()
    plt.savefig(plot_file, dpi=150)
    plt.close()

    print(f"\n[Saved Diagnostic Plot]: {plot_file.resolve()}\n")


if __name__ == "__main__":
    main()