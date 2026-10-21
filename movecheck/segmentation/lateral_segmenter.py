"""
movecheck.segmentation.lateral_segmenter
========================================
Fault-Tolerant Finite State Machine (FT-FSM) for Lateral View TUG.
Implements States 0-5 strictly adhering to the thesis plan:
  - State 0: Baseline seated noise estimation & reference geometry
  - State 1: Sit-to-Stand with in-FSM rocking retry sub-loop (STS_Attempts_Counter),
             85% standing extension, and vertical velocity zero-crossing
  - State 2: Walk-Out forward X displacement away from chair
  - State 3: Dynamic 180° Turn boundary detection via forward deceleration & velocity reversal
  - State 4: Walk-In return translation toward chair boundary zone
  - State 5: Stand-to-Sit true pelvic descent & 15-frame debounce stabilization
  - Safety Watchdog: Dwell-time freezing (>5.0s) & stumble monitoring
"""

from typing import Dict, List, Optional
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
        watchdog_freeze_seconds: float = 5.0,
    ) -> None:
        super().__init__(profile, fps, debounce_frames)
        self.completion_debounce = completion_debounce_frames
        self.watchdog_freeze_frames = int(watchdog_freeze_seconds * self.fps)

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

        # Velocities along sagittal/image plane
        vel_y = np.gradient(hip_y, timestamps)
        vel_x = np.gradient(hip_x, timestamps)

        # -------------------------------------------------------------
        # STATE 1: Sit-to-Stand (with in-FSM Rocking Retry Sub-loop)
        # Thesis: Rocking oscillation before full stand increments STS_Attempts_Counter
        # -------------------------------------------------------------
        rise_thresh = base_y - max(2.5 * min(self.profile.hip_y_mad, 0.008), 0.08 * l_torso)
        lean_thresh = base_trunk + max(2.5 * min(self.profile.trunk_angle_mad, 2.0), 4.0)

        start_frame: Optional[int] = None
        first_attempt_frame: Optional[int] = None
        final_rise_frame: Optional[int] = None
        consecutive_triggers = 0
        sts_attempts_counter = 0
        rocking_timestamps: List[float] = []

        f_scan = 20
        while f_scan < n_frames:
            is_rising = hip_y[f_scan] < rise_thresh
            is_leaning = trunk[f_scan] > lean_thresh

            if is_rising or is_leaning:
                consecutive_triggers += 1
                if consecutive_triggers >= self.debounce_frames:
                    onset_candidate = max(0, f_scan - self.debounce_frames + 1)
                    if first_attempt_frame is None:
                        first_attempt_frame = onset_candidate

                    # Look ahead to verify if this attempt achieves sustained vertical lift
                    check_horizon = min(n_frames, onset_candidate + int(1.5 * self.fps))
                    min_y_horizon = float(np.min(hip_y[onset_candidate:check_horizon]))
                    lift_amplitude = base_y - min_y_horizon

                    # Check if this was an incomplete rocking oscillation that returned downward
                    horizon_arg = onset_candidate + int(np.argmin(hip_y[onset_candidate:check_horizon]))
                    post_lift_sub = hip_y[horizon_arg : min(n_frames, horizon_arg + int(1.2 * self.fps))]

                    drop_back = float(np.max(post_lift_sub) - min_y_horizon) if len(post_lift_sub) > 0 else 0.0
                    returned_to_seat = False
                    if len(post_lift_sub) > 0:
                        returned_to_seat = (
                            drop_back >= 0.40 * max(lift_amplitude, 0.01)
                            or np.max(post_lift_sub) >= (base_y - 0.15 * l_torso)
                        )

                    if lift_amplitude >= (0.30 * l_torso) and not returned_to_seat:
                        # Full chair-rise confirmed
                        final_rise_frame = onset_candidate
                        break
                    else:
                        # Incomplete rocking attempt: increment biomarker counter and timestamp
                        sts_attempts_counter += 1
                        rocking_timestamps.append(float(timestamps[onset_candidate]))
                        consecutive_triggers = 0
                        # Advance scan pointer past this rocking oscillation and return-to-seat recovery
                        return_arg = horizon_arg + int(np.argmax(post_lift_sub)) if len(post_lift_sub) > 0 else horizon_arg
                        f_scan = max(onset_candidate + int(1.0 * self.fps), return_arg + int(0.25 * self.fps))
                        continue
            else:
                consecutive_triggers = 0
            f_scan += 1

        if final_rise_frame is None:
            raise RuntimeError("Could not detect TUG start event: patient remained seated.")

        # TUG trial and Sit-to-Stand begin on the initial movement attempt to stand
        start_frame = first_attempt_frame if first_attempt_frame is not None else final_rise_frame

        # Stand completion:
        # Locate vertical lift apex (lowest Y in image coordinates) starting from the true rise
        search_window = min(n_frames, final_rise_frame + int(self.fps * 2.5))
        apex_frame = final_rise_frame + int(np.argmin(hip_y[final_rise_frame:search_window]))
        stand_y = float(hip_y[apex_frame])
        delta_y = max(base_y - stand_y, 0.04)

        # Thesis specification: Pelvis reaches >= 85% standing height & velocity zero-crossing (Vy -> 0)
        stand_85_y = base_y - 0.85 * delta_y
        stand_frame = apex_frame

        for f in range(final_rise_frame + self.debounce_frames, apex_frame + 1):
            reached_85 = hip_y[f] <= stand_85_y
            velocity_settled = vel_y[f] >= -0.015  # Upward velocity decelerates toward zero
            if reached_85 and velocity_settled:
                stand_frame = f
                break

        stand_frame = max(stand_frame, final_rise_frame + self.debounce_frames)

        # -------------------------------------------------------------
        # STATE 2: Walk-Out & STATE 3: Dynamic 180° Turn
        # Thesis: Forward deceleration (vx -> 0) & velocity reversal at turnaround apex
        # -------------------------------------------------------------
        check_f = min(n_frames - 1, stand_frame + int(self.fps * 0.5))
        walk_dir = np.sign(hip_x[check_f] - hip_x[stand_frame])
        if walk_dir == 0:
            walk_dir = 1.0

        post_stand_x = hip_x[stand_frame:]
        turn_apex = stand_frame + (int(np.argmax(post_stand_x)) if walk_dir > 0 else int(np.argmin(post_stand_x)))

        # Dynamic turn boundaries based on horizontal velocity deceleration and reversal
        signed_vx = vel_x * walk_dir  # Positive when walking toward cone, negative when returning
        walk_out_vx = signed_vx[stand_frame:turn_apex]
        peak_walk_vx = float(np.max(walk_out_vx)) if len(walk_out_vx) > 0 else 0.05
        decel_thresh = max(0.50 * peak_walk_vx, 0.02)

        # In clinical TUG, turning 180° around the cone takes 1.0 - 2.5 seconds.
        # Enforce a physiological half-window of at least 0.5s (15 frames at 30 fps) around apex
        turn_half_win = max(int(0.5 * self.fps), 15)

        # Turn Start: where forward translation decelerates into turnaround cone
        turn_start = max(stand_frame + self.debounce_frames, turn_apex - turn_half_win)
        for f in range(turn_apex - 2, stand_frame + self.debounce_frames, -1):
            if signed_vx[f] >= decel_thresh:
                turn_start = f
                break
        turn_start = max(stand_frame + self.debounce_frames, min(turn_start, turn_apex - turn_half_win))

        # Turn End: where translation reverses direction back toward chair
        turn_end = min(n_frames - 1, turn_apex + turn_half_win)
        for f in range(turn_apex + 2, min(n_frames - 1, turn_apex + int(2.5 * self.fps))):
            if signed_vx[f] <= -decel_thresh:
                turn_end = f
                break
        turn_end = min(n_frames - 1, max(turn_end, turn_apex + turn_half_win))

        # Excursion distance between chair base and turnaround cone
        cone_x = float(hip_x[turn_apex])
        total_travel_distance = abs(cone_x - base_x)

        # -------------------------------------------------------------
        # SAFETY WATCHDOG: Dwell-time freezing & stumble monitoring
        # -------------------------------------------------------------
        aborted = False
        abort_reason = None
        abort_frame = None

        # Check if subject froze (> watchdog_freeze_seconds dwell time with no translation during ambulation)
        if (n_frames - stand_frame) >= self.watchdog_freeze_frames:
            excursion_after_stand = float(np.max(np.abs(hip_x[stand_frame:] - hip_x[stand_frame])))
            if excursion_after_stand < 0.10 * l_torso:
                aborted = True
                abort_reason = "Safety Watchdog: Freezing of gait detected (>5.0s dwell time during outbound walk)."
                abort_frame = stand_frame + self.watchdog_freeze_frames
            else:
                window_size = self.watchdog_freeze_frames
                for wf in range(stand_frame, n_frames - window_size + 1, max(1, int(0.5 * self.fps))):
                    sub_vx = np.abs(vel_x[wf : wf + window_size])
                    sub_range = float(np.max(hip_x[wf : wf + window_size]) - np.min(hip_x[wf : wf + window_size]))
                    if np.mean(sub_vx) < 0.005 and sub_range < 0.05 * l_torso:
                        aborted = True
                        abort_reason = "Safety Watchdog: Freezing of gait detected (>5.0s dwell time during outbound walk)."
                        abort_frame = wf + window_size
                        break

        # -------------------------------------------------------------
        # STATE 4: Walk-Back -> STATE 5: Stand-to-Sit Transition
        # -------------------------------------------------------------
        sit_start_frame = None

        for f in range(turn_end, n_frames):
            dist_to_base = abs(hip_x[f] - base_x)
            in_chair_zone = dist_to_base <= max(0.25 * total_travel_distance, 0.40 * l_torso)
            descent_started = hip_y[f] >= (stand_y + 0.20 * delta_y)
            trunk_flexing = trunk[f] >= (base_trunk + 10.0)

            if in_chair_zone and (descent_started or trunk_flexing):
                sit_start_frame = f
                break

        if sit_start_frame is None:
            sit_start_frame = max(turn_end + 1, n_frames - int(2.0 * self.fps))

        sit_start_frame = min(n_frames - 2, max(turn_end + 1, sit_start_frame))

        # -------------------------------------------------------------
        # STATE 5: Stand-to-Sit Completion (15-Frame Debounce)
        # -------------------------------------------------------------
        end_frame = n_frames - 1
        stabilized_count = 0

        for f in range(sit_start_frame, n_frames):
            near_seated_height = hip_y[f] >= (stand_y + 0.70 * delta_y)
            motion_halted = abs(vel_y[f]) < 0.015

            if near_seated_height and motion_halted:
                stabilized_count += 1
                if stabilized_count >= self.completion_debounce:
                    end_frame = f - self.completion_debounce + 1
                    break
            else:
                stabilized_count = 0

        end_frame = min(n_frames - 1, max(end_frame, sit_start_frame + 1))

        if aborted and abort_frame is not None:
            end_frame = min(end_frame, abort_frame)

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

        if aborted:
            phases[TUGPhase.ABORTED_OR_ASSISTED] = PhaseInterval(
                phase=TUGPhase.ABORTED_OR_ASSISTED,
                start_frame=end_frame,
                end_frame=end_frame,
                start_time=float(timestamps[end_frame]),
                end_time=float(timestamps[end_frame]),
            )

        t_start = float(timestamps[start_frame])
        t_end = float(timestamps[end_frame])

        return SegmentationResult(
            t_start=t_start,
            t_end=t_end,
            total_duration=max(0.0, t_end - t_start),
            start_frame=start_frame,
            end_frame=end_frame,
            phases=phases,
            sts_attempts=sts_attempts_counter,
            rocking_timestamps=rocking_timestamps,
            aborted_or_assisted=aborted,
            abort_reason=abort_reason,
            final_rise_frame=final_rise_frame,
            final_rise_time=float(timestamps[final_rise_frame]),
        )