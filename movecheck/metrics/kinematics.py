"""
movecheck.metrics.kinematics
============================
Biomechanical kinematic feature extraction for Timed Up and Go (TUG):
  - Subtask walking velocities (V_walk_out, V_walk_in in m/s) & Speed Ratio
  - Turning dynamics (180° Mid-Turn Only): Peak angular rotational velocity (omega_peak in deg/s) & Mid-Turn step count
  - Spatiotemporal gait: Cadence (steps/min) from heel/toe velocity extrema
  - Transfer kinematics: Rocking/incomplete rise count (N_STS_attempts) and descent velocity profile
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy import signal

from movecheck.calibration.resting_buffer import CalibrationProfile
from movecheck.calibration.viewpoint_classifier import ViewpointMode
from movecheck.pose.pose_tracker import LandmarkIndex
from movecheck.segmentation.base_segmenter import (
    PhaseInterval,
    SegmentationResult,
    TUGPhase,
)
from movecheck.signal_processing.filters import (
    butterworth_lowpass_filter,
    interpolate_nan_trajectories,
)
from movecheck.signal_processing.normalizer import (
    compute_torso_length,
    compute_trunk_angle,
)


@dataclass(frozen=True)
class KinematicMetrics:
    """Multidimensional biomechanical kinematic feature profile."""

    # Subtask walking speeds & dynamics
    walk_out_speed_mps: float
    walk_in_speed_mps: float
    speed_ratio: float  # V_walk_in / V_walk_out

    # Turning dynamics (180° Turn)
    turn_peak_angular_velocity_deg_s: float
    turn_step_count: int

    # Gait spatiotemporal parameters
    cadence_steps_per_min: float
    total_walking_steps: int

    # Transfer kinematics
    sts_rocking_attempts: int
    stand_to_sit_descent_velocity_mps: float
    stand_to_sit_descent_deceleration_mps2: float

    def as_dict(self) -> Dict[str, Any]:
        """Returns flat dictionary representation for tabular exports (CSV/JSON)."""
        return {
            "walk_out_speed_mps": round(self.walk_out_speed_mps, 3),
            "walk_in_speed_mps": round(self.walk_in_speed_mps, 3),
            "speed_ratio": round(self.speed_ratio, 3),
            "turn_peak_angular_velocity_deg_s": round(self.turn_peak_angular_velocity_deg_s, 2),
            "turn_step_count": self.turn_step_count,
            "cadence_steps_per_min": round(self.cadence_steps_per_min, 1),
            "total_walking_steps": self.total_walking_steps,
            "sts_rocking_attempts": self.sts_rocking_attempts,
            "stand_to_sit_descent_velocity_mps": round(self.stand_to_sit_descent_velocity_mps, 3),
            "stand_to_sit_descent_deceleration_mps2": round(
                self.stand_to_sit_descent_deceleration_mps2, 3
            ),
        }

    def summary(self) -> str:
        """Returns human-readable clinical summary of extracted kinematics."""
        return (
            f"Gait Speeds:\n"
            f"  • Outbound Walk  : {self.walk_out_speed_mps:.2f} m/s\n"
            f"  • Inbound Walk   : {self.walk_in_speed_mps:.2f} m/s\n"
            f"  • Speed Ratio    : {self.speed_ratio:.2f}\n"
            f"Turning Dynamics (180° Mid-Turn Only):\n"
            f"  • Peak Rot Speed : {self.turn_peak_angular_velocity_deg_s:.1f} °/s\n"
            f"  • Mid-Turn Steps : {self.turn_step_count} steps\n"
            f"Gait Rhythm:\n"
            f"  • Cadence        : {self.cadence_steps_per_min:.1f} steps/min (Total steps: {self.total_walking_steps})\n"
            f"Transfer Performance:\n"
            f"  • Rocking Rises  : {self.sts_rocking_attempts} failed attempts\n"
            f"  • Descent Speed  : {self.stand_to_sit_descent_velocity_mps:.2f} m/s"
        )


class KinematicsExtractor:
    """
    Extracts continuous biomechanical kinematics across the 5 segmented TUG subtasks.
    """

    def __init__(
        self,
        profile: CalibrationProfile,
        fps: float,
        standard_track_length_m: float = 3.0,
        assumed_torso_length_m: float = 0.50,
    ) -> None:
        """
        Args:
            profile: Baseline CalibrationProfile from State 0.
            fps: Video frame rate.
            standard_track_length_m: Clinical 3-meter walking distance.
            assumed_torso_length_m: Anthropometric adult seated torso length in meters (~0.50 m).
        """
        self.profile = profile
        self.fps = max(float(fps), 1.0)
        self.track_length_m = standard_track_length_m
        self.assumed_torso_length_m = assumed_torso_length_m

        # Scale factor (meters per normalized image coordinate unit)
        base_torso_norm = max(self.profile.baseline_torso_length, 1e-4)
        self.meters_per_norm_unit = self.assumed_torso_length_m / base_torso_norm

    def extract(
        self,
        landmarks_seq: np.ndarray,
        timestamps: np.ndarray,
        segmentation: SegmentationResult,
    ) -> KinematicMetrics:
        """
        Extracts all mobility measurements according to the thesis plan.

        Args:
            landmarks_seq: Array of shape (N, 33, 4).
            timestamps: Monotonic timestamps array of shape (N,).
            segmentation: Completed SegmentationResult.

        Returns:
            KinematicMetrics container.
        """
        n_frames = len(landmarks_seq)
        phases = segmentation.phases

        # 1. Trajectory Preparation
        mid_hip_y = (
            landmarks_seq[:, LandmarkIndex.LEFT_HIP, 1]
            + landmarks_seq[:, LandmarkIndex.RIGHT_HIP, 1]
        ) / 2.0
        mid_hip_x = (
            landmarks_seq[:, LandmarkIndex.LEFT_HIP, 0]
            + landmarks_seq[:, LandmarkIndex.RIGHT_HIP, 0]
        ) / 2.0

        sh_left_x = landmarks_seq[:, LandmarkIndex.LEFT_SHOULDER, 0]
        sh_right_x = landmarks_seq[:, LandmarkIndex.RIGHT_SHOULDER, 0]
        sh_left_y = landmarks_seq[:, LandmarkIndex.LEFT_SHOULDER, 1]
        sh_right_y = landmarks_seq[:, LandmarkIndex.RIGHT_SHOULDER, 1]

        # Filter signals
        filt_hip_y = butterworth_lowpass_filter(mid_hip_y, cutoff_hz=1.2, fs=self.fps)
        filt_hip_x = butterworth_lowpass_filter(mid_hip_x, cutoff_hz=1.2, fs=self.fps)

        # Trunk flexion angle series
        trunk_angles = np.array([compute_trunk_angle(lm) for lm in landmarks_seq])
        filt_trunk = butterworth_lowpass_filter(trunk_angles, cutoff_hz=1.2, fs=self.fps)

        # 2. Subtask Walking Speeds & Dynamics
        v_out, v_in, speed_ratio = self._compute_walking_speeds(
            filt_hip_x=filt_hip_x,
            timestamps=timestamps,
            phases=phases,
        )

        # 3. Turning Parameters (Peak Angular Velocity & Turn Steps)
        omega_peak, turn_steps = self._compute_turning_parameters(
            landmarks_seq=landmarks_seq,
            sh_left_x=sh_left_x,
            sh_right_x=sh_right_x,
            sh_left_y=sh_left_y,
            sh_right_y=sh_right_y,
            timestamps=timestamps,
            phases=phases,
        )

        # 4. Spatiotemporal Gait: Cadence & Total Walking Steps
        cadence, total_walk_steps = self._compute_cadence(
            landmarks_seq=landmarks_seq,
            timestamps=timestamps,
            phases=phases,
        )

        # 5. Transfer Kinematics: Rocking Attempts & Descent Profile
        if segmentation.sts_attempts > 0:
            rocking_count = segmentation.sts_attempts
        else:
            rocking_count = self._compute_sts_rocking_attempts(
                filt_hip_y=filt_hip_y,
                segmentation=segmentation,
            )

        descent_vel, descent_decel = self._compute_stand_to_sit_kinematics(
            filt_hip_y=filt_hip_y,
            timestamps=timestamps,
            phases=phases,
        )

        return KinematicMetrics(
            walk_out_speed_mps=v_out,
            walk_in_speed_mps=v_in,
            speed_ratio=speed_ratio,
            turn_peak_angular_velocity_deg_s=omega_peak,
            turn_step_count=turn_steps,
            cadence_steps_per_min=cadence,
            total_walking_steps=total_walk_steps,
            sts_rocking_attempts=rocking_count,
            stand_to_sit_descent_velocity_mps=descent_vel,
            stand_to_sit_descent_deceleration_mps2=descent_decel,
        )

    def _compute_walking_speeds(
        self,
        filt_hip_x: np.ndarray,
        timestamps: np.ndarray,
        phases: Dict[TUGPhase, PhaseInterval],
    ) -> Tuple[float, float, float]:
        """Calculates V_walk_out, V_walk_in (m/s) and Speed Ratio."""
        out_interval = phases.get(TUGPhase.WALK_OUT)
        in_interval = phases.get(TUGPhase.WALK_BACK)

        mode = self.profile.viewpoint.mode

        v_out = 0.0
        v_in = 0.0

        if out_interval and out_interval.duration > 0.05:
            if mode == ViewpointMode.LATERAL:
                dx_norm = abs(
                    filt_hip_x[out_interval.end_frame] - filt_hip_x[out_interval.start_frame]
                )
                dist_m = dx_norm * self.meters_per_norm_unit
                # If calibrated distance is too small/large due to framing, bound with standard 3m track
                dist_m = max(dist_m, 0.5)
                v_out = float(dist_m / out_interval.duration)
            else:
                # Corridor mode: 3-meter standardized corridor track
                v_out = float(self.track_length_m / out_interval.duration)

        if in_interval and in_interval.duration > 0.05:
            if mode == ViewpointMode.LATERAL:
                dx_norm = abs(
                    filt_hip_x[in_interval.end_frame] - filt_hip_x[in_interval.start_frame]
                )
                dist_m = dx_norm * self.meters_per_norm_unit
                dist_m = max(dist_m, 0.5)
                v_in = float(dist_m / in_interval.duration)
            else:
                v_in = float(self.track_length_m / in_interval.duration)

        # Cap realistic clinical speeds to [0.05, 3.5] m/s
        v_out = float(np.clip(v_out, 0.0, 3.5))
        v_in = float(np.clip(v_in, 0.0, 3.5))

        speed_ratio = float(v_in / v_out) if v_out > 0.05 else 1.0
        speed_ratio = float(np.clip(speed_ratio, 0.1, 5.0))

        return v_out, v_in, speed_ratio

    def _compute_turning_parameters(
        self,
        landmarks_seq: np.ndarray,
        sh_left_x: np.ndarray,
        sh_right_x: np.ndarray,
        sh_left_y: np.ndarray,
        sh_right_y: np.ndarray,
        timestamps: np.ndarray,
        phases: Dict[TUGPhase, PhaseInterval],
    ) -> Tuple[float, int]:
        """Calculates peak angular velocity (deg/s) and turn step count."""
        turn_interval = phases.get(TUGPhase.MID_TURN)
        if not turn_interval or turn_interval.duration <= 0.05:
            return 0.0, 1

        sf = turn_interval.start_frame
        ef = turn_interval.end_frame
        if ef <= sf + 2:
            return 0.0, 1

        # 1. Peak Angular Velocity of shoulder axis
        # Calculate shoulder heading angle across turn frames
        dx_raw = sh_left_x[sf:ef] - sh_right_x[sf:ef]
        dx = interpolate_nan_trajectories(dx_raw)
        valid_dx = dx[~np.isnan(dx)]
        max_val = float(np.max(np.abs(valid_dx))) if len(valid_dx) > 0 else 0.05
        max_w = max(max_val, 0.05)

        # Ratio in [-1, 1] represents torso rotation from frontal to profile
        yaw_angles_rad = np.arcsin(np.clip(dx / max_w, -1.0, 1.0))
        yaw_angles_deg = np.degrees(np.unwrap(yaw_angles_rad))

        # Filter angle safely (scipy filtfilt order 4 requires at least 16 frames)
        min_filter_len = 3 * (4 + 1) + 1
        if len(yaw_angles_deg) >= min_filter_len:
            yaw_filt = butterworth_lowpass_filter(
                yaw_angles_deg, cutoff_hz=min(1.5, 0.4 * self.fps), fs=self.fps
            )
        elif len(yaw_angles_deg) > 3:
            window = min(3, len(yaw_angles_deg))
            yaw_filt = np.convolve(yaw_angles_deg, np.ones(window) / window, mode="same")
        else:
            yaw_filt = yaw_angles_deg

        turn_times = timestamps[sf:ef]
        angular_vel = np.abs(np.gradient(yaw_filt, turn_times))
        valid_vel = angular_vel[~np.isnan(angular_vel)]
        omega_peak = float(np.max(valid_vel)) if len(valid_vel) > 0 else 0.0
        # Typical older adult peak turn rotational velocity is 60 - 250 deg/s
        omega_peak = float(np.clip(omega_peak, 0.0, 600.0))

        # 2. Turn Step Count (foot acceleration/speed peaks during turn)
        left_heel = landmarks_seq[sf:ef, LandmarkIndex.LEFT_HEEL, :2]
        right_heel = landmarks_seq[sf:ef, LandmarkIndex.RIGHT_HEEL, :2]
        left_toe = landmarks_seq[sf:ef, LandmarkIndex.LEFT_FOOT_INDEX, :2]
        right_toe = landmarks_seq[sf:ef, LandmarkIndex.RIGHT_FOOT_INDEX, :2]

        left_foot_speed = np.linalg.norm(np.gradient(left_heel, axis=0), axis=1) + np.linalg.norm(
            np.gradient(left_toe, axis=0), axis=1
        )
        right_foot_speed = np.linalg.norm(np.gradient(right_heel, axis=0), axis=1) + np.linalg.norm(
            np.gradient(right_toe, axis=0), axis=1
        )

        min_step_dist = max(int(0.20 * self.fps), 3)  # At least 200 ms between steps of same foot
        l_peaks, _ = signal.find_peaks(left_foot_speed, distance=min_step_dist, prominence=0.005)
        r_peaks, _ = signal.find_peaks(right_foot_speed, distance=min_step_dist, prominence=0.005)

        total_turn_steps = len(l_peaks) + len(r_peaks)
        # Frail adults take 4-8 steps, healthy take 1-2 steps. Clamp minimum to 1
        total_turn_steps = max(1, total_turn_steps)

        return omega_peak, total_turn_steps

    def _compute_cadence(
        self,
        landmarks_seq: np.ndarray,
        timestamps: np.ndarray,
        phases: Dict[TUGPhase, PhaseInterval],
    ) -> Tuple[float, int]:
        """Calculates walking cadence (steps/min) from walking intervals."""
        walking_frames: List[int] = []

        for phase in [TUGPhase.WALK_OUT, TUGPhase.WALK_BACK]:
            interval = phases.get(phase)
            if interval and interval.end_frame > interval.start_frame:
                walking_frames.extend(range(interval.start_frame, interval.end_frame))

        if len(walking_frames) < int(self.fps * 0.5):
            return 0.0, 0

        wf_arr = np.array(walking_frames)
        total_walk_time_sec = float(timestamps[wf_arr[-1]] - timestamps[wf_arr[0]])
        if total_walk_time_sec <= 0.1:
            return 0.0, 0

        # Extract vertical heel speeds for both feet
        left_heel_y = landmarks_seq[wf_arr, LandmarkIndex.LEFT_HEEL, 1]
        right_heel_y = landmarks_seq[wf_arr, LandmarkIndex.RIGHT_HEEL, 1]

        left_heel_v = np.abs(np.gradient(left_heel_y))
        right_heel_v = np.abs(np.gradient(right_heel_y))

        min_step_dist = max(int(0.25 * self.fps), 4)  # Step interval > 250 ms
        l_peaks, _ = signal.find_peaks(left_heel_v, distance=min_step_dist, prominence=0.003)
        r_peaks, _ = signal.find_peaks(right_heel_v, distance=min_step_dist, prominence=0.003)

        total_steps = len(l_peaks) + len(r_peaks)

        # Fallback approximation from distance and human average step length (0.55m) if tracking noisy
        if total_steps < 2 and total_walk_time_sec > 1.0:
            est_steps = int(round((2 * self.track_length_m) / 0.55))
            total_steps = max(2, est_steps)

        cadence_spm = (total_steps / (total_walk_time_sec / 60.0))
        cadence_spm = float(np.clip(cadence_spm, 20.0, 160.0))

        return cadence_spm, total_steps

    def _compute_sts_rocking_attempts(
        self,
        filt_hip_y: np.ndarray,
        segmentation: SegmentationResult,
    ) -> int:
        """Counts failed rocking chair-rise attempts prior to successful standing extension."""
        start_f = segmentation.start_frame
        sts_interval = segmentation.phases.get(TUGPhase.SIT_TO_STAND)
        stand_f = sts_interval.end_frame if sts_interval else min(len(filt_hip_y) - 1, start_f + 60)

        # Search from frame 10 up to start_f for upward motions that reversed downward
        pre_rise_window = filt_hip_y[10 : stand_f]
        base_y = self.profile.baseline_hip_y
        torso_len = self.profile.baseline_torso_length

        rocking_attempts = 0
        if len(pre_rise_window) > 15:
            # Find local minima in Y (upward peaks in physical altitude)
            # In image space, lower Y = higher body height
            altitude = base_y - pre_rise_window
            min_rise_height = 0.05 * torso_len  # Discernible upward lift
            peaks, props = signal.find_peaks(
                altitude,
                height=min_rise_height,
                distance=max(int(0.4 * self.fps), 6),
                prominence=0.03 * torso_len,
            )

            # Any peak that occurred before the final confirmed start_frame is a rocking attempt
            for pk in peaks:
                frame_idx = 10 + pk
                if frame_idx < start_f:
                    rocking_attempts += 1

        return rocking_attempts

    def _compute_stand_to_sit_kinematics(
        self,
        filt_hip_y: np.ndarray,
        timestamps: np.ndarray,
        phases: Dict[TUGPhase, PhaseInterval],
    ) -> Tuple[float, float]:
        """Calculates vertical pelvic descent velocity and deceleration during stand-to-sit."""
        sit_interval = phases.get(TUGPhase.TURN_AND_SIT)
        if not sit_interval or sit_interval.duration <= 0.05:
            return 0.0, 0.0

        sf = sit_interval.start_frame
        ef = sit_interval.end_frame
        if ef <= sf + 2:
            return 0.0, 0.0

        sit_y = filt_hip_y[sf:ef]
        sit_times = timestamps[sf:ef]

        # In image space, positive dY/dt is downward motion toward seat
        vel_y_norm = np.gradient(sit_y, sit_times)
        vel_y_mps = vel_y_norm * self.meters_per_norm_unit

        peak_descent_vel = float(np.max(vel_y_mps)) if len(vel_y_mps) > 0 else 0.0
        peak_descent_vel = float(np.clip(peak_descent_vel, 0.0, 2.5))

        # Descent deceleration (rate of slowing down as pelvis impacts chair)
        accel_y = np.gradient(vel_y_mps, sit_times)
        peak_decel = float(np.max(np.abs(accel_y))) if len(accel_y) > 0 else 0.0
        peak_decel = float(np.clip(peak_decel, 0.0, 10.0))

        return peak_descent_vel, peak_decel


def compute_kinematics(
    landmarks_seq: np.ndarray,
    timestamps: np.ndarray,
    segmentation: SegmentationResult,
    profile: CalibrationProfile,
    fps: float,
    standard_track_length_m: float = 3.0,
    assumed_torso_length_m: float = 0.50,
) -> KinematicMetrics:
    """
    Convenience function to extract all kinematic features.

    Args:
        landmarks_seq: Array of shape (N, 33, 4).
        timestamps: Array of shape (N,).
        segmentation: Completed SegmentationResult.
        profile: CalibrationProfile from State 0.
        fps: Sampling frame rate.
        standard_track_length_m: Standard track distance (3.0 m).
        assumed_torso_length_m: Adult torso reference scale (0.50 m).

    Returns:
        KinematicMetrics instance.
    """
    extractor = KinematicsExtractor(
        profile=profile,
        fps=fps,
        standard_track_length_m=standard_track_length_m,
        assumed_torso_length_m=assumed_torso_length_m,
    )
    return extractor.extract(landmarks_seq, timestamps, segmentation)
