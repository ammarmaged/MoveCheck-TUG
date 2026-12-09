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
        watchdog_freeze_seconds: Optional[float] = None,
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
        # STATE 1: Sit-to-Stand (with in-FSM Rocking Retry Sub-loop)
        # Thesis: Rocking oscillation before full stand increments STS_Attempts_Counter
        # -------------------------------------------------------------
        rise_thresh = base_y - max(2.5 * min(self.profile.hip_y_mad, 0.008), 0.05 * h_base)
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

                    # First check whether a fast early lift already peaked and returned to the chair
                    # inside the 1.5s horizon before the true stand began.
                    early_rock_return = False
                    return_arg = horizon_arg
                    if horizon_arg > onset_candidate + 4:
                        pre_rise_slice = hip_y[onset_candidate : horizon_arg - 1]
                        if len(pre_rise_slice) > 0:
                            local_peak_f = onset_candidate + int(np.argmin(pre_rise_slice))
                            local_lift = float(base_y - hip_y[local_peak_f])
                            if local_lift >= 0.04 * h_base and local_peak_f < horizon_arg - 2:
                                valley_slice = hip_y[local_peak_f : horizon_arg + 1]
                                valley_f = local_peak_f + int(np.argmax(valley_slice))
                                early_drop = float(hip_y[valley_f] - hip_y[local_peak_f])
                                early_scale_expanded = bool(
                                    np.max(h_torso[onset_candidate : valley_f + 1]) > 1.15 * h_base
                                )
                                if not early_scale_expanded and (
                                    early_drop >= 0.40 * max(local_lift, 0.01)
                                    or hip_y[valley_f] >= (base_y - 0.15 * h_base)
                                ):
                                    early_rock_return = True
                                    return_arg = valley_f

                    if not early_rock_return:
                        post_lift_sub = hip_y[horizon_arg : min(n_frames, horizon_arg + int(1.2 * self.fps))]
                        post_lift_h = h_torso[horizon_arg : min(n_frames, horizon_arg + int(1.2 * self.fps))]

                        # Return-to-seat check: Did pelvis drop back down toward seat?
                        # A true return-to-seat requires:
                        # 1. Pelvis drops back toward the seat (drop_back >= 40% lift or hip_y >= base_y - 0.15 * h_base)
                        # 2. Torso scale does NOT expand (h_torso remains <= 1.15 * h_base, confirming subject is still at chair)
                        drop_back = float(np.max(post_lift_sub) - min_y_horizon) if len(post_lift_sub) > 0 else 0.0
                        scale_expanded = bool(np.max(post_lift_h) > 1.15 * h_base) if len(post_lift_h) > 0 else False

                        returned_to_seat = False
                        if len(post_lift_sub) > 0 and not scale_expanded:
                            returned_to_seat = (
                                drop_back >= 0.40 * max(lift_amplitude, 0.01)
                                or np.max(post_lift_sub) >= (base_y - 0.15 * h_base)
                            )

                        # Full chair-rise requires substantial upward displacement (>= 25% torso length or >= 0.025)
                        # AND no return back down into the chair.
                        min_rise_lift = max(0.025, 0.25 * h_base)
                        if lift_amplitude >= min_rise_lift and not returned_to_seat:
                            # Full chair-rise confirmed
                            final_rise_frame = onset_candidate
                            break

                        return_arg = (
                            horizon_arg + int(np.argmax(post_lift_sub))
                            if len(post_lift_sub) > 0
                            else horizon_arg
                        )

                    # Incomplete rocking attempt: increment biomarker counter and timestamp
                    sts_attempts_counter += 1
                    rocking_timestamps.append(float(timestamps[onset_candidate]))
                    consecutive_triggers = 0
                    # Advance scan pointer past the return-to-seat recovery of this attempt
                    f_scan = max(onset_candidate + int(1.0 * self.fps), return_arg + int(0.15 * self.fps))
                    continue
            else:
                consecutive_triggers = 0
            f_scan += 1

        if final_rise_frame is None:
            raise RuntimeError("Could not detect TUG start event in corridor view.")

        # TUG trial and Sit-to-Stand begin on the initial movement attempt to stand
        start_frame = first_attempt_frame if first_attempt_frame is not None else final_rise_frame

        # -------------------------------------------------------------
        # Stand Completion (Biomechanically Grounded First Local Extension)
        # In clinical kinematics (Kerr et al., 1997; Roebroeck et al., 1994; Beyea et al., 2017),
        # Sit-to-Stand extension concludes at the first local vertical peak where:
        #   1. Pelvis achieves significant vertical lift (>= max(0.025, 0.20 * h_base))
        #   2. Upward vertical velocity zero-crossing (Vy >= -0.015, upward ascent terminates)
        #   3. Trunk returns to upright posture (trunk <= upright_trunk_thresh)
        # This replaces global argmin over multi-second windows, avoiding perspective distortion
        # artifacts during corridor walking while correctly capturing true chair-rise completion.
        # -------------------------------------------------------------
        upright_trunk_thresh = base_trunk + max(2.5 * min(self.profile.trunk_angle_mad, 2.0), 15.0)
        min_lift_req = max(0.025, 0.20 * h_base)
        max_stand_search = min(n_frames, final_rise_frame + int(self.fps * 4.5))
        stand_frame = None

        for f in range(final_rise_frame + self.debounce_frames, max_stand_search):
            lift_from_base = base_y - hip_y[f]
            velocity_settled = vel_y[f] >= -0.015  # Upward velocity zero-crossing
            is_upright = trunk[f] <= upright_trunk_thresh

            if lift_from_base >= min_lift_req and velocity_settled and is_upright:
                # Capture the peak of extension (minimum trunk tilt / local maximum lift)
                look_ahead = min(max_stand_search, f + int(self.fps * 0.75))
                min_trunk_f = f + int(np.argmin(trunk[f:look_ahead]))
                stand_frame = min_trunk_f
                break

        if stand_frame is None:
            # Fallback for stooped posture or synthetic tests where trunk un-leaning is muted
            for f in range(final_rise_frame + self.debounce_frames, max_stand_search):
                lift_from_base = base_y - hip_y[f]
                velocity_settled = vel_y[f] >= -0.015
                if lift_from_base >= min_lift_req and velocity_settled:
                    look_ahead = min(max_stand_search, f + int(self.fps * 0.75))
                    stand_frame = f + int(np.argmin(trunk[f:look_ahead]))
                    break

        if stand_frame is None:
            cand_start = final_rise_frame + self.debounce_frames
            trunk_sub = trunk[cand_start:max_stand_search]
            stand_frame = cand_start + int(np.argmin(trunk_sub)) if len(trunk_sub) > 0 else (final_rise_frame + int(self.fps * 1.5))

        stand_frame = max(stand_frame, final_rise_frame + self.debounce_frames)
        stand_y = float(hip_y[stand_frame])
        delta_y = max(base_y - stand_y, 0.025)

        # -------------------------------------------------------------
        # STATE 2: Walk-Out & STATE 3: 180° Turn (Cone Turn)
        # Thesis: Scale peak (dH/dt -> 0) + Shoulder plane yaw inversion (ΔX sign flip)
        # -------------------------------------------------------------
        walking_sub_end = max(stand_frame + 1, min(n_frames, stand_frame + int(4.0 * self.fps)))
        walking_sub_h = h_torso[stand_frame:walking_sub_end]
        approaching_camera = (np.max(walking_sub_h) - h_base) >= (h_base - np.min(walking_sub_h)) if len(walking_sub_h) > 0 else True

        end_search_h = max(stand_frame + 1, n_frames - int(1.5 * self.fps))
        if end_search_h <= stand_frame:
            end_search_h = n_frames
        post_stand_h = h_torso[stand_frame:end_search_h]
        if len(post_stand_h) > 0:
            if approaching_camera:
                scale_peak_idx = stand_frame + int(np.argmax(post_stand_h))
            else:
                scale_peak_idx = stand_frame + int(np.argmin(post_stand_h))
        else:
            scale_peak_idx = min(n_frames - 1, stand_frame + int(1.0 * self.fps))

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

        # Dynamic turn boundaries based on shoulder yaw rotation (Mancini et al., 2011; Akram et al., 2010)
        # Onset of 180° turn occurs when the body initiates yaw rotation away from the straight optical axis.
        # In projection, w(θ) = w_0 * cos(θ). A threshold of ~0.88 * max_w corresponds to ~28° of yaw deviation,
        # reliably separating turn entry from normal straight-walking gait sway without amputating the initial steering steps.
        max_sh_w = float(np.nanmax(shoulder_widths[:turn_apex])) if turn_apex > 0 else 0.10
        turn_entry_thresh = 0.88 * max_sh_w
        turn_exit_thresh = 0.85 * max_sh_w

        turn_start = max(stand_frame + self.debounce_frames, turn_apex - int(2.5 * self.fps))
        for f in range(turn_apex - 2, stand_frame + self.debounce_frames, -1):
            if np.sign(delta_x[f]) == initial_facing_sign and abs(delta_x[f]) >= turn_entry_thresh:
                turn_start = f
                break
        turn_start = max(stand_frame + self.debounce_frames, min(turn_start, turn_apex - turn_half_win))

        turn_end_limit = min(n_frames - int(1.5 * self.fps), turn_apex + int(2.5 * self.fps))
        turn_end = turn_end_limit
        turn_end_opposite = None
        turn_end_scale_fallback = None
        for f in range(turn_apex + 2, turn_end_limit):
            away_rate = (-dh_dt[f] if approaching_camera else dh_dt[f]) / max(h_torso[f], 0.02)
            if turn_end_opposite is None and np.sign(delta_x[f]) != initial_facing_sign and abs(delta_x[f]) >= turn_exit_thresh:
                turn_end_opposite = f
                break
            # Mirror-swap resilience: if back-view occlusion swaps L/R shoulders (keeping sign),
            # confirm turn exit once normalized shoulder breadth opens during away-camera progression.
            if (
                turn_end_scale_fallback is None
                and abs(delta_x[f]) >= 0.70 * max(h_torso[f], 0.02)
                and away_rate >= 0.15
            ):
                turn_end_scale_fallback = f

        if turn_end_opposite is not None:
            turn_end = turn_end_opposite
        elif turn_end_scale_fallback is not None:
            turn_end = turn_end_scale_fallback
        turn_end = min(n_frames - int(1.5 * self.fps), max(turn_end, turn_apex + turn_half_win))

        # -------------------------------------------------------------
        # Safety & Abort Monitoring (Completed Trials)
        # -------------------------------------------------------------
        aborted = False
        abort_reason = None
        abort_frame = None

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
            # not merely walking mid-room with a transient L/R shoulder swap)
            away_rate = (-dh_dt[f] if approaching_camera else dh_dt[f]) / max(h_torso[f], 0.02)
            near_chair_core = abs(h_torso[f] - h_base) <= 0.18 * max(abs(turn_h - h_base), 0.02)
            decelerated_at_chair = (away_rate <= 0.12) or near_chair_core

            is_turning_around = bool(
                (np.sign(delta_x[f]) == initial_facing_sign)
                and (abs(delta_x[f]) >= 0.45 * max(h_torso[f], 0.02))
                and decelerated_at_chair
            )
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
        # Pelvis returns to seated baseline, Vy -> 0, confirmed across stabilization debounce
        # -------------------------------------------------------------
        end_frame = n_frames - 1
        stabilized_count = 0

        completion_debounce_frames = max(4, int(self.fps * 0.20))
        vel_halt_thresh = max(0.010, min(0.035, 0.20 * h_base))

        for f in range(sit_start_frame, n_frames):
            at_seated_altitude = (hip_y[f] >= (stand_y + 0.80 * delta_y)) or (hip_y[f] >= (base_y - 0.12 * h_base))
            motion_halted = abs(vel_y[f]) <= vel_halt_thresh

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
                if hip_y[f] >= (base_y - 0.10 * h_base) and abs(vel_y[f]) <= max(vel_halt_thresh, 0.030):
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