"""
scripts.diagnose_lateral
========================
Inspects raw and filtered trajectories for 026_color.mp4 to identify the exact true start.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from movecheck.capture.video_reader import VideoReader
from movecheck.pose.pose_tracker import PoseTracker, LandmarkIndex
from movecheck.signal_processing.filters import butterworth_lowpass_filter
from movecheck.signal_processing.normalizer import compute_trunk_angle, compute_torso_length

video_path = "data/raw_videos/026_color.mp4"
reader = VideoReader(video_path)
tracker = PoseTracker(model_path="models/pose_landmarker_full.task")

all_lms, timestamps = [], []
with reader, tracker:
    for idx, t, frame in reader.read_frames():
        all_lms.append(tracker.extract_landmarks(frame))
        timestamps.append(t)

all_lms = np.array(all_lms)
timestamps = np.array(timestamps)

# Pelvis Y, Pelvis X, and Trunk
hip_y = (all_lms[:, LandmarkIndex.LEFT_HIP, 1] + all_lms[:, LandmarkIndex.RIGHT_HIP, 1]) / 2.0
hip_x = (all_lms[:, LandmarkIndex.LEFT_HIP, 0] + all_lms[:, LandmarkIndex.RIGHT_HIP, 0]) / 2.0
trunk = np.array([compute_trunk_angle(lm) for lm in all_lms])

filt_y = butterworth_lowpass_filter(hip_y, cutoff_hz=1.2, fs=reader.fps)
filt_x = butterworth_lowpass_filter(hip_x, cutoff_hz=1.2, fs=reader.fps)
filt_trunk = butterworth_lowpass_filter(trunk, cutoff_hz=1.2, fs=reader.fps)

# Baseline from first 30 frames
base_y = np.median(filt_y[:30])
base_x = np.median(filt_x[:30])
base_trunk = np.median(filt_trunk[:30])
torso_len = compute_torso_length(np.median(all_lms[:30], axis=0))

print("=" * 60)
print(f"DIAGNOSTIC REPORT FOR: {video_path}")
print("=" * 60)
print(f"Torso Length Reference : {torso_len:.4f}")
print(f"Baseline Hip Y (Seated): {base_y:.4f} | Min Hip Y (Standing): {np.min(filt_y):.4f}")
print(f"Total Vertical Rise    : {base_y - np.min(filt_y):.4f} ({(base_y - np.min(filt_y))/torso_len * 100:.1f}% of torso)")
print(f"Baseline Hip X         : {base_x:.4f} | Max X Displacement   : {np.max(np.abs(filt_x - base_x)):.4f}")
print(f"Baseline Trunk Angle   : {base_trunk:.2f}° | Max Trunk Lean       : {np.max(filt_trunk):.2f}°")
print("=" * 60)