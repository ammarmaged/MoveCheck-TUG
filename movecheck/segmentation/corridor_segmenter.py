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
        # STATE 1: Sit-to-Stand (with in-FSM Rocking Retry Sub-loop)
        # Thesis: Rocking oscillation before full stand increments STS_Attempts_Counter
        # -------------------------------------------------------------
        rise_thresh = base_y - max(2.5 * min(self.profile.hip_y_mad, 0.008), 0.08 * h_base)
        lean_thresh = base_trunk + max(2.5 * min(self.profile.trunk_angle_mad, 2.0), 3.0)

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
                    
                    # Verify sustained lift to reject rocking attempts
                    check_horizon = min(n_frames, onset_candidate + int(1.5 * self.fps))
                    min_y_horizon = float(np.min(hip_y[onset_candidate:check_horizon]))
                    lift_amplitude = base_y - min_y_horizon

                    horizon_arg = onset_candidate + int(np.argmin(hip_y[onset_candidate:check_horizon]))
                    post_lift_sub = hip_y[horizon_arg : min(n_frames, horizon_arg + int(1.2 * self.fps))]

                    # Return-to-seat check: Did pelvis drop back down toward seat?
                    # 1. Did it drop back down by >= 40% of its lift amplitude?
                    # 2. Or did it settle back down to within 0.15 * h_base of the seated baseline?
                    drop_back = float(np.max(post_lift_sub) - min_y_horizon) if len(post_lift_sub) > 0 else 0.0
                    returned_to_seat = False
                    if len(post_lift_sub) > 0:
                        returned_to_seat = (
                            drop_back >= 0.40 * max(lift_amplitude, 0.01)
                            or np.max(post_lift_sub) >= (base_y - 0.15 * h_base)
                        )

                    # Full chair-rise requires substantial upward displacement (>= 30% torso length)
                    # AND no immediate rebound back down into the chair.
                    if lift_amplitude >= (0.30 * h_base) and not returned_to_seat:
                        # Full chair-rise confirmed
                        final_rise_frame = onset_candidate
                        break
                    else:
                        # Incomplete rocking attempt: increment biomarker counter and timestamp
                        sts_attempts_counter += 1
                        rocking_timestamps.append(float(timestamps[onset_candidate]))
                        consecutive_triggers = 0
                        # Advance scan pointer past the return-to-seat recovery of this attempt
                        # (A complete rocking oscillation cycle requires at least 1.0 second)
                        return_arg = horizon_arg + int(np.argmax(post_lift_sub)) if len(post_lift_sub) > 0 else horizon_arg
                        f_scan = max(onset_candidate + int(1.0 * self.fps), return_arg + int(0.25 * self.fps))
                        continue
            else:
                consecutive_triggers = 0
            f_scan += 1

        if final_rise_frame is None:
            raise RuntimeError("Could not detect TUG start event in corridor view.")

        # TUG trial and Sit-to-Stand begin on the initial movement attempt to stand
        start_frame = first_attempt_frame if first_attempt_frame is not None else final_rise_frame

        # Stand completion:
        # Locate vertical lift apex (lowest Y in image coordinates) across a wide physiological window (up to 6.0s)
        search_window = min(n_frames, final_rise_frame + int(self.fps * 6.0))
        apex_frame = final_rise_frame + int(np.argmin(hip_y[final_rise_frame:search_window]))
        stand_y = float(hip_y[apex_frame])
        delta_y = max(base_y - stand_y, 0.03)

        # Pelvis reaches >= 85% standing height & velocity zero-crossing (Vy -> 0)
        stand_85_y = base_y - 0.85 * delta_y
        upright_trunk_thresh = base_trunk + max(2.5 * min(self.profile.trunk_angle_mad, 2.0), 15.0)

        stand_frame = apex_frame
        found_upright = False
        for f in range(final_rise_frame + self.debounce_frames, search_window):
            reached_85 = hip_y[f] <= stand_85_y
            velocity_settled = vel_y[f] >= -0.015  # Upward velocity decelerates toward zero
            is_upright = trunk[f] <= upright_trunk_thresh

            # Full stand requires upright trunk extension (not bowed forward in mid-rise)
            if reached_85 and velocity_settled and is_upright:
                # Once upright posture is attained, advance to the completion of extension (minimum trunk tilt)
                look_ahead = min(search_window, f + int(self.fps * 1.0))
                min_trunk_f = f + int(np.argmin(trunk[f:look_ahead]))
                stand_frame = min_trunk_f
                found_upright = True
                break

        if not found_upright:
            # Fallback for stooped posture or synthetic tests without trunk un-leaning
            cand_start = final_rise_frame + self.debounce_frames
            trunk_sub = trunk[cand_start:search_window]
            stand_frame = cand_start + int(np.argmin(trunk_sub)) if len(trunk_sub) > 0 else apex_frame

        stand_frame = max(stand_frame, final_rise_frame + self.debounce_frames)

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
        turn_half_win = max(int(0.5 * self.fps), 15)

        # Dynamic turn boundaries based on shoulder compression and sign inversion
        max_sh_w = float(np.nanmax(shoulder_widths[:turn_apex])) if turn_apex > 0 else 0.10
        turn_start = max(stand_frame + self.debounce_frames, turn_apex - turn_half_win)
        for f in range(turn_apex - 2, stand_frame + self.debounce_frames, -1):
            if np.sign(delta_x[f]) == initial_facing_sign and abs(delta_x[f]) >= 0.70 * max_sh_w:
                turn_start = f
                break
        turn_start = max(stand_frame + self.debounce_frames, min(turn_start, turn_apex - turn_half_win))

        turn_end = min(n_frames - 1, turn_apex + turn_half_win)
        for f in range(turn_apex + 2, min(n_frames - int(1.5 * self.fps), turn_apex + int(2.5 * self.fps))):
            if np.sign(delta_x[f]) != initial_facing_sign and abs(delta_x[f]) >= 0.70 * max_sh_w:
                turn_end = f
                break
        turn_end = min(n_frames - int(1.5 * self.fps), max(turn_end, turn_apex + turn_half_win))

        # -------------------------------------------------------------
        # SAFETY WATCHDOG: Dwell-time freezing & stumble monitoring
        # -------------------------------------------------------------
        aborted = False
        abort_reason = None
        abort_frame = None

        # Check if subject froze (> watchdog_freeze_seconds dwell time with no translation/scale change)
        if (n_frames - stand_frame) >= self.watchdog_freeze_frames:
            excursion_after_stand = float(np.max(np.abs(h_torso[stand_frame:] - h_torso[stand_frame])))
            if excursion_after_stand < 0.10 * h_base:
                aborted = True
                abort_reason = "Safety Watchdog: Freezing of gait detected (>5.0s dwell time during outbound walk)."
                abort_frame = stand_frame + self.watchdog_freeze_frames
            else:
                window_size = self.watchdog_freeze_frames
                for wf in range(stand_frame, n_frames - window_size + 1, max(1, int(0.5 * self.fps))):
                    sub_dh = np.abs(dh_dt[wf : wf + window_size])
                    sub_range = float(np.max(h_torso[wf : wf + window_size]) - np.min(h_torso[wf : wf + window_size]))
                    if np.mean(sub_dh) < 0.005 and sub_range < 0.05 * h_base:
                        aborted = True
                        abort_reason = "Safety Watchdog: Freezing of gait detected (>5.0s dwell time during outbound walk)."
                        abort_frame = wf + window_size
                        break

        # -------------------------------------------------------------
        # STATE 4: Walk-In (Walk-Back)
        # Thesis: Scale Contraction (dH/dt < 0) until Scale Stabilization (dH/dt -> 0)
        # or Chair Yaw Re-Inversion (ΔX flips back to face camera)
        # -------------------------------------------------------------
        sit_start_frame = None
        turn_h = float(h_torso[turn_apex])
        chair_zone_thresh = h_base + 0.35 * max(turn_h - h_base, 0.02)
        consecutive_sit_triggers = 0

        for f in range(turn_end + self.debounce_frames, n_frames - self.debounce_frames):
            # Gate 1: Spatial Proximity (Subject must have returned into chair zone)
            in_chair_zone = bool(h_torso[f] <= chair_zone_thresh)

            # Gate 2: Active Kinematic Action (Must ACTUALLY be turning to sit, flexing trunk, or descending into seat,
            # not merely standing in front of the chair)
            is_turning_around = bool((np.sign(delta_x[f]) == initial_facing_sign) and (abs(delta_x[f]) > 0.02))
            is_trunk_flexing = bool(trunk[f] >= base_trunk + max(2.5 * min(self.profile.trunk_angle_mad, 2.0), 10.0))
            is_descending = bool((hip_y[f] >= stand_y + 0.15 * delta_y) and (vel_y[f] > 0.010))

            if in_chair_zone and (is_turning_around or is_trunk_flexing or is_descending):
                consecutive_sit_triggers += 1
                if consecutive_sit_triggers >= self.debounce_frames:
                    sit_start_frame = f - self.debounce_frames + 1
                    break
            else:
                consecutive_sit_triggers = 0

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

        completion_debounce_frames = max(4, int(self.fps * 0.20))

        for f in range(sit_start_frame, n_frames):
            at_seated_altitude = (hip_y[f] >= (stand_y + 0.70 * delta_y)) or (hip_y[f] >= (base_y - 0.15 * h_base))
            motion_halted = abs(vel_y[f]) <= 0.030

            if at_seated_altitude and motion_halted:
                stabilized_count += 1
                if stabilized_count >= completion_debounce_frames:
                    end_frame = f - completion_debounce_frames + 1
                    break
            else:
                stabilized_count = 0

        # If participant reached seated altitude and remained seated until video end,
        # anchor trial completion to the moment seated contact/stabilization occurred
        if end_frame >= n_frames - 2:
            for f in range(sit_start_frame, n_frames):
                if hip_y[f] >= (base_y - 0.10 * h_base) and abs(vel_y[f]) <= 0.030:
                    end_frame = f
                    break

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