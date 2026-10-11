"""
movecheck.segmentation.lateral_segmenter
========================================
Fault-Tolerant Finite State Machine (FT-FSM) for Lateral View TUG.
Implements States 0-5 with rocking retry handling, true pelvic descent tracking,
and 15-frame stabilization debounce.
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
from movecheck.signal_processing.normalizer import compute_trunk_angle


class LateralSegmenter(BaseSegmenter):
    """FT-FSM State Machine for Lateral TUG assessment."""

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

        # 1. Kinematic trajectory extraction
        mid_hip_y = (
            landmarks_seq[:, LandmarkIndex.LEFT_HIP, 1]
            + landmarks_seq[:, LandmarkIndex.RIGHT_HIP, 1]
        ) / 2.0
        mid_hip_x = (
            landmarks_seq[:, LandmarkIndex.LEFT_HIP, 0]
            + landmarks_seq[:, LandmarkIndex.RIGHT_HIP, 0]
        ) / 2.0
        trunk_angles = np.array([compute_trunk_angle(lm) for lm in landmarks_seq])

        # 2. Zero-lag low-pass filtering (1.2 Hz cutoff)
        hip_y = butterworth_lowpass_filter(mid_hip_y, cutoff_hz=1.2, fs=self.fps)
        hip_x = butterworth_lowpass_filter(mid_hip_x, cutoff_hz=1.2, fs=self.fps)
        trunk = butterworth_lowpass_filter(trunk_angles, cutoff_hz=1.2, fs=self.fps)

        # Baselines from State 0 resting window
        l_torso = self.profile.baseline_torso_length
        base_y = self.profile.baseline_hip_y
        base_x = float(np.nanmedian(hip_x[:30]))
        base_trunk = self.profile.baseline_trunk_angle

        # -------------------------------------------------------------
        # STATE 1: Sit-to-Stand (with Rocking Attempt Handling)
        # -------------------------------------------------------------
        rise_thresh = base_y - max(2.5 * min(self.profile.hip_y_mad, 0.008), 0.08 * l_torso)
        lean_thresh = base_trunk + max(2.5 * min(self.profile.trunk_angle_mad, 2.0), 4.0)

        start_frame = None
        consecutive_triggers = 0

        for f in range(20, n_frames):
            is_rising = hip_y[f] < rise_thresh
            is_leaning = trunk[f] > lean_thresh

            if is_rising or is_leaning:
                consecutive_triggers += 1
                if consecutive_triggers >= self.debounce_frames:
                    onset_candidate = max(0, f - self.debounce_frames + 1)
                    
                    # Confirm sustained rise (rejecting aborted rocking attempt)
                    check_horizon = min(n_frames, onset_candidate + int(1.5 * self.fps))
                    min_y_in_horizon = np.min(hip_y[onset_candidate:check_horizon])
                    
                    if (base_y - min_y_in_horizon) >= (0.15 * l_torso):
                        start_frame = onset_candidate
                        break
                    else:
                        consecutive_triggers = 0
            else:
                consecutive_triggers = 0

        if start_frame is None:
            raise RuntimeError("Could not detect TUG start event: patient remained seated.")

        # Stand completion: Apex of vertical lift (lowest Y in image space)
        search_window = min(n_frames, start_frame + int(self.fps * 2.5))
        stand_frame = start_frame + int(np.argmin(hip_y[start_frame:search_window]))
        stand_frame = max(stand_frame, start_frame + self.debounce_frames)
        stand_y = float(hip_y[stand_frame])

        # Total vertical rise amplitude
        delta_y = max(base_y - stand_y, 0.04)

        # -------------------------------------------------------------
        # STATE 2: Walk-Out & STATE 3: 180° Turn Apex
        # -------------------------------------------------------------
        check_f = min(n_frames - 1, stand_frame + int(self.fps * 0.5))
        walk_dir = np.sign(hip_x[check_f] - hip_x[stand_frame])
        if walk_dir == 0:
            walk_dir = 1.0

        post_stand_x = hip_x[stand_frame:]
        turn_apex = stand_frame + (int(np.argmax(post_stand_x)) if walk_dir > 0 else int(np.argmin(post_stand_x)))

        turn_half_win = int(0.5 * self.fps)
        turn_start = max(stand_frame + 1, turn_apex - turn_half_win)
        turn_end = min(n_frames - 1, turn_apex + turn_half_win)

        # Total horizontal excursion between chair and turnaround cone
        cone_x = float(hip_x[turn_apex])
        total_travel_distance = abs(cone_x - base_x)

        # -------------------------------------------------------------
        # STATE 4: Walk-Back -> STATE 5: Stand-to-Sit Transition
        # -------------------------------------------------------------
        # Subject is considered near the chair when they have covered >= 75% of return walk
        sit_start_frame = None

        for f in range(turn_end, n_frames):
            dist_to_base = abs(hip_x[f] - base_x)
            in_chair_zone = dist_to_base <= max(0.25 * total_travel_distance, 0.40 * l_torso)
            
            # Pelvis begins descending toward seat (Y moves downward toward base_y)
            descent_started = hip_y[f] >= (stand_y + 0.25 * delta_y)

            if in_chair_zone and descent_started:
                sit_start_frame = f
                break

        # Fallback if transition was blurred
        if sit_start_frame is None:
            sit_start_frame = max(turn_end + 1, n_frames - int(2.0 * self.fps))

        sit_start_frame = min(n_frames - 2, max(turn_end + 1, sit_start_frame))

        # -------------------------------------------------------------
        # STATE 5: Stand-to-Sit Completion (15-Frame Debounce)
        # -------------------------------------------------------------
        end_frame = n_frames - 1
        stabilized_count = 0

        # Calculate vertical velocity
        vel_y = np.gradient(hip_y, timestamps)

        for f in range(sit_start_frame, n_frames):
            # Pelvis near seated level (reached at least 70% of full descent)
            near_seated_height = hip_y[f] >= (stand_y + 0.70 * delta_y)
            # Downward velocity has flattened out
            motion_halted = abs(vel_y[f]) < 0.015

            if near_seated_height and motion_halted:
                stabilized_count += 1
                if stabilized_count >= self.completion_debounce:
                    # Mark t_end at the exact moment motion ceased
                    end_frame = f - self.completion_debounce + 1
                    break
            else:
                stabilized_count = 0

        # Ensure logical chronological order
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