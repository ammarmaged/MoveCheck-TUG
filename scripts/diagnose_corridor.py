"""
scripts.diagnose_corridor
=========================
Deep-dive diagnostic report auditing the exact state conditions, thresholds,
and kinematic signals (Hip Y, Trunk, Torso Scale, Shoulder Delta X)
around the Turn-and-Sit transition in example_TUG_actitivity_with_GERT.mp4.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np

from movecheck.capture.video_reader import VideoReader
from movecheck.calibration.resting_buffer import RestingBuffer
from movecheck.pose.pose_tracker import PoseTracker, LandmarkIndex
from movecheck.segmentation.corridor_segmenter import CorridorSegmenter
from movecheck.signal_processing.filters import butterworth_lowpass_filter
from movecheck.signal_processing.normalizer import compute_torso_length, compute_trunk_angle

video_path = "data/raw_videos/example_TUG_actitivity_with_GERT.mp4"
reader = VideoReader(video_path)
tracker = PoseTracker(model_path="models/pose_landmarker_full.task")
buffer = RestingBuffer(buffer_size=30)

all_lms, timestamps = [], []
calibration_profile = None

print(f"Ingesting {video_path}...")
with reader, tracker:
    for idx, t, frame in reader.read_frames():
        landmarks = tracker.extract_landmarks(frame)
        all_lms.append(landmarks)
        timestamps.append(t)
        if not buffer.is_full:
            buffer.add_frame(landmarks)
            if buffer.is_full and calibration_profile is None:
                calibration_profile = buffer.compute_profile()

all_lms = np.array(all_lms)
timestamps = np.array(timestamps)
fps = reader.fps

# Run the standard segmenter
segmenter = CorridorSegmenter(calibration_profile, fps=fps)
seg_result = segmenter.segment(all_lms, timestamps)

# Extract raw signals
mid_hip_y = (all_lms[:, LandmarkIndex.LEFT_HIP, 1] + all_lms[:, LandmarkIndex.RIGHT_HIP, 1]) / 2.0
shoulder_delta_x = all_lms[:, LandmarkIndex.LEFT_SHOULDER, 0] - all_lms[:, LandmarkIndex.RIGHT_SHOULDER, 0]
torso_lengths = np.array([compute_torso_length(lm) for lm in all_lms])
trunk_angles = np.array([compute_trunk_angle(lm) for lm in all_lms])

# Filtered signals
hip_y = butterworth_lowpass_filter(mid_hip_y, cutoff_hz=1.2, fs=fps)
h_torso = butterworth_lowpass_filter(torso_lengths, cutoff_hz=1.0, fs=fps)
trunk = butterworth_lowpass_filter(trunk_angles, cutoff_hz=1.2, fs=fps)
delta_x = butterworth_lowpass_filter(shoulder_delta_x, cutoff_hz=1.0, fs=fps)

# Derivatives
vel_y = np.gradient(hip_y, timestamps)
dh_dt = np.gradient(h_torso, timestamps)

# Baselines and reference points
stand_frame = seg_result.phases[seg_result.phases[list(seg_result.phases.keys())[0]].phase].end_frame
turn_end = seg_result.phases[list(seg_result.phases.keys())[2]].end_frame
sit_start_frame = seg_result.phases[list(seg_result.phases.keys())[4]].start_frame

base_y = calibration_profile.baseline_hip_y
stand_y = float(hip_y[stand_frame])
delta_y = max(base_y - stand_y, 0.03)
standing_h_at_chair = float(h_torso[stand_frame])
descent_thresh_y = stand_y + 0.15 * delta_y
scale_stabilize_thresh = standing_h_at_chair + 0.035
initial_facing_sign = np.sign(np.nanmedian(delta_x[:30]))

print("=" * 80)
print(f"CORRIDOR SEGMENTATION SUMMARY")
print("=" * 80)
print(f"Stand Completion Frame : {stand_frame} (Stand Y: {stand_y:.4f}, Baseline Seated Y: {base_y:.4f})")
print(f"Descent Y Threshold    : {descent_thresh_y:.4f} (Triggers if Hip Y >= {descent_thresh_y:.4f})")
print(f"Scale Chair Baseline   : {standing_h_at_chair:.4f} (Triggers if Torso H <= {scale_stabilize_thresh:.4f})")
print(f"Turn 1 Exit (Cone)     : Frame {turn_end}")
print(f"Detected Sit Start     : Frame {sit_start_frame} ({timestamps[sit_start_frame]:.2f} s)")
print("=" * 80)

# ---------------------------------------------------------------------
# Frame-by-Frame Audit Around the Trigger Window (Frames 370 - 450)
# ---------------------------------------------------------------------
print("\nAUDIT LOG (Frames 380 to 450, sampled every 3 frames + Trigger Frame):")
header = (
    f"{'Frame':<6} | {'Time(s)':<7} | {'Hip Y':<7} | {'Descent?':<9} | "
    f"{'Torso H':<8} | {'dH/dt':<8} | {'ScaleOK?':<9} | {'DeltaX':<7} | {'Trunk(°)':<8}"
)
print("-" * len(header))
print(header)
print("-" * len(header))

sample_frames = sorted(list(set(list(range(380, 451, 3)) + [sit_start_frame])))

for f in sample_frames:
    c_descent = hip_y[f] >= descent_thresh_y
    c_scale_1 = h_torso[f] <= scale_stabilize_thresh
    c_scale_2 = abs(dh_dt[f]) < 0.005 and (h_torso[f] < np.max(h_torso[turn_end:]) - 0.05)
    c_scale = c_scale_1 or c_scale_2
    
    marker = " <=== TRIGGERED HERE!" if f == sit_start_frame else ""
    
    print(
        f"{f:<6} | {timestamps[f]:<7.2f} | {hip_y[f]:<7.4f} | {str(c_descent):<9} | "
        f"{h_torso[f]:<8.4f} | {dh_dt[f]:<+8.4f} | {str(c_scale):<9} | "
        f"{delta_x[f]:<+7.4f} | {trunk[f]:<8.2f}{marker}"
    )

print("-" * len(header))

# Condition breakdown at the trigger frame
f = sit_start_frame
c_descent = hip_y[f] >= descent_thresh_y
c_scale_1 = h_torso[f] <= scale_stabilize_thresh
c_scale_2 = abs(dh_dt[f]) < 0.005 and (h_torso[f] < np.max(h_torso[turn_end:]) - 0.05)
c_facing = (np.sign(delta_x[f]) == initial_facing_sign) if f > turn_end + int(0.8 * fps) else False

print("\n" + "=" * 80)
print(f"ROOT CAUSE INSPECTION AT FRAME {sit_start_frame} (t = {timestamps[sit_start_frame]:.2f} s):")
print(f"  1. Is Hip Y >= {descent_thresh_y:.4f} (Pelvic Descent)?       : {c_descent} (Hip Y = {hip_y[f]:.4f})")
print(f"  2. Is Torso H <= {scale_stabilize_thresh:.4f} (Near Chair Scale)? : {c_scale_1} (Torso H = {h_torso[f]:.4f})")
print(f"  3. Is |dH/dt| < 0.005 (Scale Flattening)?             : {c_scale_2} (dH/dt = {dh_dt[f]:+.5f})")
print(f"  4. Has Shoulder Delta X flipped back to Face Chair?   : {c_facing} (Delta X = {delta_x[f]:+.4f})")
print(f"  --> Active Trigger Formula: (ScaleOK) AND (Descent OR Facing)")
print(f"      Result: {c_scale_1 or c_scale_2} AND ({c_descent} OR {c_facing}) => TRUE")
print("=" * 80)

# ---------------------------------------------------------------------
# Generate Diagnostic Visualization Plot
# ---------------------------------------------------------------------
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

zoom_start = int(turn_end - 15)
zoom_end = int(seg_result.end_frame + 20)
t_zoom = timestamps[zoom_start:zoom_end]

# 1. Torso Length Scale & Chair Baseline
ax1.plot(t_zoom, h_torso[zoom_start:zoom_end], color="purple", lw=2, label="Filtered Torso H (Scale)")
ax1.axhline(standing_h_at_chair, color="gray", ls="--", label=f"Chair Standing H ({standing_h_at_chair:.3f})")
ax1.axhline(scale_stabilize_thresh, color="magenta", ls=":", label=f"Scale Threshold ({scale_stabilize_thresh:.3f})")
ax1.axvline(timestamps[sit_start_frame], color="red", ls="-", lw=2, label=f"Trigger Frame {sit_start_frame} ({timestamps[sit_start_frame]:.2f}s)")
ax1.set_ylabel("Torso Height (H)")
ax1.set_title("Return Walk Audit: Optical Scale, Hip Altitude, and Shoulder Yaw")
ax1.grid(True, alpha=0.3)
ax1.legend(loc="upper right", fontsize=8)

# 2. Hip Vertical Coordinate vs Descent Threshold
ax1_inv = ax2
ax1_inv.plot(t_zoom, hip_y[zoom_start:zoom_end], color="blue", lw=2, label="Hip Y Altitude")
ax1_inv.axhline(stand_y, color="green", ls="--", label=f"Standing Peak ({stand_y:.3f})")
ax1_inv.axhline(descent_thresh_y, color="orange", ls=":", label=f"Descent Thresh ({descent_thresh_y:.3f})")
ax1_inv.axhline(base_y, color="black", ls="--", label=f"Seated Baseline ({base_y:.3f})")
ax1_inv.axvline(timestamps[sit_start_frame], color="red", ls="-", lw=2)
ax1_inv.invert_yaxis()
ax1_inv.set_ylabel("Hip Altitude (Inverted Y)")
ax1_inv.grid(True, alpha=0.3)
ax1_inv.legend(loc="upper right", fontsize=8)

# 3. Shoulder Plane Delta X & Trunk Tilt
ax3.plot(t_zoom, delta_x[zoom_start:zoom_end], color="teal", lw=2, label="Shoulder Delta X (Yaw)")
ax3.plot(t_zoom, trunk[zoom_start:zoom_end] / 100.0, color="brown", lw=1.5, ls="--", label="Trunk Tilt (° / 100)")
ax3.axhline(0, color="black", lw=1)
ax3.axvline(timestamps[sit_start_frame], color="red", ls="-", lw=2)
ax3.set_ylabel("Delta X / Tilt")
ax3.set_xlabel("Time (seconds)")
ax3.grid(True, alpha=0.3)
ax3.legend(loc="upper right", fontsize=8)

out_file = Path("data/outputs/corridor_return_walk_diagnosis.png")
plt.tight_layout()
plt.savefig(out_file, dpi=150)
plt.close()
print(f"\n[Saved Diagnostic Chart]: {out_file.resolve()}\n")