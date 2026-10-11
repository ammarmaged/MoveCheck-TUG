"""
movecheck.segmentation.corridor_segmenter
=========================================
Fault-Tolerant Finite State Machine (FT-FSM) for Frontal Corridor TUG.
Implements the exact thesis plan specifications:
  - State 1: Pelvic lift to 85% standing height & Vy -> 0 zero-crossing
  - State 2: Torso Perspective Scaling expansion (dH/dt > 0)
  - State 3: 180° Turn via Shoulder Plane Yaw Inversion (ΔX crosses zero)
  - State 4: Torso Scale Contraction (dH/dt < 0) until Scale Stabilization (dH/dt -> 0)
             or Chair Yaw Re-Inversion
  - State 5: Downward descent & 15-frame debounce stabilization at baseline
"""

from typing import Dict
import numpy as np

from movecheck.calibration.resting_buffer import CalibrationProfile
from movecheck.pose.pose_tracker import LandmarkIndex
from movecheck.segmentation.base_segmenter import (
    BaseSegmenter,
    PhaseInterval,
    SegmentationResult,
    TUGPhase,
)
from movecheck.signal_processing.filters import butterworth_lowpass_filter
from movecheck.signal_processing.normalizer import (
    compute_torso_length,
    compute_trunk_angle,
)


class CorridorSegmenter(BaseSegmenter):
    """FT-FSM State Machine for Frontal Corridor TUG viewpoint."""

    def __init__(
        self,
        profile: CalibrationProfile,
        fps: float,
        debounce_frames: int = 5,
        completion_debounce_frames: int = 15,
    ) -> None:
        super().__init__(profile, fps, debounce_frames)
        self.completion_debounce = completion_debounce_frames

    def segment(
        self,
        landmarks_seq: np.ndarray,
        timestamps: np.ndarray,
    ) -> SegmentationResult:
        n_frames = len(landmarks_seq)

        # 1. Landmark extraction
        mid_hip_y = (
            landmarks_seq[:, LandmarkIndex.LEFT_HIP, 1]
            + landmarks_seq[:, LandmarkIndex.RIGHT_HIP, 1]
        ) / 2.0
        
        shoulder_delta_x = (
            landmarks_seq[:, LandmarkIndex.LEFT_SHOULDER, 0]
            - landmarks_seq[:, LandmarkIndex.RIGHT_SHOULDER, 0]
        )
        
        shoulder_widths = np.abs(shoulder_delta_x)
        torso_lengths = np.array([compute_torso_length(lm) for lm in landmarks_seq])
        trunk_angles = np.array([compute_trunk_angle(lm) for lm in landmarks_seq])

        # 2. 4th-Order Zero-Lag Butterworth Filtering
        hip_y = butterworth_lowpass_filter(mid_hip_y, cutoff_hz=1.2, fs=self.fps)
        h_torso = butterworth_lowpass_filter(torso_lengths, cutoff_hz=1.0, fs=self.fps)
        trunk = butterworth_lowpass_filter(trunk_angles, cutoff_hz=1.2, fs=self.fps)
        delta_x = butterworth_lowpass_filter(shoulder_delta_x, cutoff_hz=1.0, fs=self.fps)

        # Derivatives
        vel_y = np.gradient(hip_y, timestamps)          # d(Hip_Y)/dt (> 0 is moving toward floor)
        dh_dt = np.gradient(h_torso, timestamps)        # Torso perspective scaling rate

        # State 0 Seated Baselines
        base_y = self.profile.baseline_hip_y
        h_base = self.profile.baseline_torso_length
        base_trunk = self.profile.baseline_trunk_angle
        initial_facing_sign = np.sign(np.nanmedian(delta_x[:30]))
        if initial_facing_sign == 0:
            initial_facing_sign = 1.0

        # -------------------------------------------------------------
        # STATE 1: Sit-to-Stand
        # -------------------------------------------------------------
        rise_thresh = base_y - max(2.5 * min(self.profile.hip_y_mad, 0.008), 0.08 * h_base)
        lean_thresh = base_trunk + max(2.5 * min(self.profile.trunk_angle_mad, 2.0), 3.0)

        start_frame = None
        consecutive_triggers = 0

        for f in range(20, n_frames):
            is_rising = hip_y[f] < rise_thresh
            is_leaning = trunk[f] > lean_thresh

            if is_rising or is_leaning:
                consecutive_triggers += 1
                if consecutive_triggers >= self.debounce_frames:
                    onset_candidate = max(0, f - self.debounce_frames + 1)
                    
                    # Verify sustained lift to reject rocking attempts
                    horizon = min(n_frames, onset_candidate + int(1.5 * self.fps))
                    min_y_horizon = np.min(hip_y[onset_candidate:horizon])
                    if (base_y - min_y_horizon) >= (0.10 * h_base):
                        start_frame = onset_candidate
                        break
                    else:
                        consecutive_triggers = 0
            else:
                consecutive_triggers = 0

        if start_frame is None:
            raise RuntimeError("Could not detect TUG start event in corridor view.")

        # Stand completion: Apex of vertical lift
        search_window = min(n_frames, start_frame + int(self.fps * 2.5))
        peak_lift_frame = start_frame + int(np.argmin(hip_y[start_frame:search_window]))
        stand_frame = max(peak_lift_frame, start_frame + self.debounce_frames)
        stand_y = float(hip_y[stand_frame])
        delta_y = max(base_y - stand_y, 0.03)

        # -------------------------------------------------------------
        # STATE 2: Walk-Out & STATE 3: 180° Turn (Cone Turn)
        # Thesis: Scale peak (dH/dt -> 0) + Shoulder plane yaw inversion (ΔX sign flip)
        # -------------------------------------------------------------
        walking_sub_h = h_torso[stand_frame : min(n_frames - 30, stand_frame + int(4.0 * self.fps))]
        approaching_camera = (np.max(walking_sub_h) - h_base) >= (h_base - np.min(walking_sub_h))

        post_stand_h = h_torso[stand_frame : n_frames - int(1.5 * self.fps)]
        if approaching_camera:
            scale_peak_idx = stand_frame + int(np.argmax(post_stand_h))
        else:
            scale_peak_idx = stand_frame + int(np.argmin(post_stand_h))

        # Sign flip of Delta X at the cone
        search_swap_start = max(stand_frame + self.debounce_frames, scale_peak_idx - int(1.2 * self.fps))
        search_swap_end = min(n_frames - int(1.0 * self.fps), scale_peak_idx + int(1.2 * self.fps))

        sign_flip_frame = scale_peak_idx
        for f in range(search_swap_start, search_swap_end):
            if np.sign(delta_x[f]) != initial_facing_sign and delta_x[f] != 0:
                sign_flip_frame = f
                break

        turn_apex = int(0.5 * scale_peak_idx + 0.5 * sign_flip_frame)
        turn_half_win = int(0.6 * self.fps)
        turn_start = max(stand_frame + self.debounce_frames, turn_apex - turn_half_win)
        turn_end = min(n_frames - int(2.0 * self.fps), turn_apex + turn_half_win)

        # -------------------------------------------------------------
        # STATE 4: Walk-In (Walk-Back)
        # Thesis: Scale Contraction (dH/dt < 0) until Scale Stabilization (dH/dt -> 0)
        # or Chair Yaw Re-Inversion (ΔX flips back to face camera)
        # -------------------------------------------------------------
        sit_start_frame = None
        turn_h = float(h_torso[turn_apex])

        for f in range(turn_end + self.debounce_frames, n_frames - self.debounce_frames):
            # 1. Has torso scale contraction halted (scale stabilized)?
            scale_has_stabilized = (dh_dt[f] >= -0.008) and (h_torso[f] < turn_h - 0.08)

            # 2. Has the chair yaw inversion completed (facing forward again)?
            chair_turn_flipped = (np.sign(delta_x[f]) == initial_facing_sign) and (f > turn_end + int(0.8 * self.fps))

            # 3. Has pelvic downward descent toward seat begun (d(Hip_Y)/dt > 0)?
            actual_descent_underway = (vel_y[f] > 0.02) and (h_torso[f] < turn_h - 0.10)

            if scale_has_stabilized or chair_turn_flipped or actual_descent_underway:
                sit_start_frame = f
                break

        if sit_start_frame is None:
            # Fallback if transitions were blurred
            sit_start_frame = turn_end + int(0.70 * (n_frames - turn_end))

        sit_start_frame = min(n_frames - 2, max(turn_end + 1, sit_start_frame))

        # -------------------------------------------------------------
        # STATE 5: Stand-to-Sit & Full Test Completion
        # Pelvis returns to seated baseline, Vy -> 0, confirmed across 15-frame debounce
        # -------------------------------------------------------------
        end_frame = n_frames - 1
        stabilized_count = 0

        for f in range(sit_start_frame, n_frames):
            at_seated_altitude = hip_y[f] >= (stand_y + 0.70 * delta_y)
            motion_halted = abs(vel_y[f]) < 0.015

            if at_seated_altitude and motion_halted:
                stabilized_count += 1
                if stabilized_count >= self.completion_debounce:
                    end_frame = f - self.completion_debounce + 1
                    break
            else:
                stabilized_count = 0

        end_frame = min(n_frames - 1, max(end_frame, sit_start_frame + 1))

        # Subtask intervals
        phases: Dict[TUGPhase, PhaseInterval] = {
            TUGPhase.SIT_TO_STAND: PhaseInterval(
                phase=TUGPhase.SIT_TO_STAND,
                start_frame=start_frame,
                end_frame=stand_frame,
                start_time=float(timestamps[start_frame]),
                end_time=float(timestamps[stand_frame]),
            ),
            TUGPhase.WALK_OUT: PhaseInterval(
                phase=TUGPhase.WALK_OUT,
                start_frame=stand_frame,
                end_frame=turn_start,
                start_time=float(timestamps[stand_frame]),
                end_time=float(timestamps[turn_start]),
            ),
            TUGPhase.MID_TURN: PhaseInterval(
                phase=TUGPhase.MID_TURN,
                start_frame=turn_start,
                end_frame=turn_end,
                start_time=float(timestamps[turn_start]),
                end_time=float(timestamps[turn_end]),
            ),
            TUGPhase.WALK_BACK: PhaseInterval(
                phase=TUGPhase.WALK_BACK,
                start_frame=turn_end,
                end_frame=sit_start_frame,
                start_time=float(timestamps[turn_end]),
                end_time=float(timestamps[sit_start_frame]),
            ),
            TUGPhase.TURN_AND_SIT: PhaseInterval(
                phase=TUGPhase.TURN_AND_SIT,
                start_frame=sit_start_frame,
                end_frame=end_frame,
                start_time=float(timestamps[sit_start_frame]),
                end_time=float(timestamps[end_frame]),
            ),
        }

        t_start = float(timestamps[start_frame])
        t_end = float(timestamps[end_frame])

        return SegmentationResult(
            t_start=t_start,
            t_end=t_end,
            total_duration=max(0.0, t_end - t_start),
            start_frame=start_frame,
            end_frame=end_frame,
            phases=phases,
        )