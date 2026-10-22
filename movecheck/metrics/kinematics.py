"""
movecheck.metrics.kinematics
============================
Biomechanical kinematic feature extraction for Timed Up and Go (TUG):
  - Subtask walking velocities (V_walk_out, V_walk_in in m/s) & Speed Ratio
  - Turning dynamics (180° Mid-Turn Only): Mid-Turn step count
  - Transfer kinematics: Rocking/incomplete rise count (N_STS_attempts)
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
from movecheck.signal_processing.filters import butterworth_lowpass_filter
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
    turn_step_count: int

    # Spatiotemporal gait cadence
    cadence_steps_per_min: float = 0.0

    # Transfer kinematics
    sts_rocking_attempts: int = 0

    def as_dict(self) -> Dict[str, Any]:
        """Returns flat dictionary representation for tabular exports (CSV/JSON)."""
        return {
            "walk_out_speed_mps": round(self.walk_out_speed_mps, 3),
            "walk_in_speed_mps": round(self.walk_in_speed_mps, 3),
            "speed_ratio": round(self.speed_ratio, 3),
            "cadence_steps_per_min": round(self.cadence_steps_per_min, 1),
            "turn_step_count": self.turn_step_count,
            "sts_rocking_attempts": self.sts_rocking_attempts,
        }

    def summary(self) -> str:
        """Returns human-readable clinical summary of extracted kinematics."""
        return (
            f"Gait Speeds & Cadence:\n"
            f"  • Outbound Walk  : {self.walk_out_speed_mps:.2f} m/s\n"
            f"  • Inbound Walk   : {self.walk_in_speed_mps:.2f} m/s\n"
            f"  • Speed Ratio    : {self.speed_ratio:.2f}\n"
            f"  • Cadence        : {self.cadence_steps_per_min:.1f} steps/min\n"
            f"Turning Dynamics (180° Mid-Turn Only):\n"
            f"  • Mid-Turn Steps : {self.turn_step_count} steps\n"
            f"Transfer Performance:\n"
            f"  • Rocking Rises  : {self.sts_rocking_attempts} failed attempts"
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

        # 3. Turning Parameters (Mid-Turn Step Count)
        turn_steps = self._compute_turn_step_count(
            landmarks_seq=landmarks_seq,
            phases=phases,
        )

        # 4. Spatiotemporal Gait Cadence (Steps per Minute)
        cadence_spm = self._compute_cadence(
            landmarks_seq=landmarks_seq,
            phases=phases,
            turn_steps=turn_steps,
        )

        # 5. Transfer Kinematics: Rocking Attempts
        if segmentation.sts_attempts > 0:
            rocking_count = segmentation.sts_attempts
        else:
            rocking_count = self._compute_sts_rocking_attempts(
                filt_hip_y=filt_hip_y,
                segmentation=segmentation,
            )

        return KinematicMetrics(
            walk_out_speed_mps=v_out,
            walk_in_speed_mps=v_in,
            speed_ratio=speed_ratio,
            cadence_steps_per_min=cadence_spm,
            turn_step_count=turn_steps,
            sts_rocking_attempts=rocking_count,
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

    def _count_steps_in_window(
        self,
        landmarks_seq: np.ndarray,
        sf: int,
        ef: int,
        min_step_dist_sec: float = 0.35,
        prominence: float = 0.010,
    ) -> int:
        """Counts foot step peaks in frame range [sf, ef] using smoothed foot speed signals."""
        if ef <= sf + 4:
            return 0

        left_heel = landmarks_seq[sf:ef, LandmarkIndex.LEFT_HEEL, :2]
        right_heel = landmarks_seq[sf:ef, LandmarkIndex.RIGHT_HEEL, :2]
        left_toe = landmarks_seq[sf:ef, LandmarkIndex.LEFT_FOOT_INDEX, :2]
        right_toe = landmarks_seq[sf:ef, LandmarkIndex.RIGHT_FOOT_INDEX, :2]

        l_speed = np.linalg.norm(np.gradient(left_heel, axis=0), axis=1) + np.linalg.norm(
            np.gradient(left_toe, axis=0), axis=1
        )
        r_speed = np.linalg.norm(np.gradient(right_heel, axis=0), axis=1) + np.linalg.norm(
            np.gradient(right_toe, axis=0), axis=1
        )

        # Smooth high-frequency MediaPipe landmark tracking flutter using a 5-frame moving average
        kernel = np.ones(5) / 5.0
        left_foot_speed = np.convolve(l_speed, kernel, mode="same")
        right_foot_speed = np.convolve(r_speed, kernel, mode="same")

        min_step_dist = max(int(min_step_dist_sec * self.fps), 4)  # Biological stride refractory period (>= 350 ms)
        l_peaks, _ = signal.find_peaks(left_foot_speed, distance=min_step_dist, prominence=prominence)
        r_peaks, _ = signal.find_peaks(right_foot_speed, distance=min_step_dist, prominence=prominence)

        return len(l_peaks) + len(r_peaks)

    def _compute_turn_step_count(
        self,
        landmarks_seq: np.ndarray,
        phases: Dict[TUGPhase, PhaseInterval],
    ) -> int:
        """Calculates the step count taken during the 180° mid-turn."""
        turn_interval = phases.get(TUGPhase.MID_TURN)
        if not turn_interval or turn_interval.duration <= 0.05:
            return 1

        total_turn_steps = self._count_steps_in_window(
            landmarks_seq=landmarks_seq,
            sf=turn_interval.start_frame,
            ef=turn_interval.end_frame,
            prominence=0.007,
        )
        # Frail adults take 4-8 steps, healthy take 1-2 steps. Clamp minimum to 1
        return max(1, total_turn_steps)

    def _compute_cadence(
        self,
        landmarks_seq: np.ndarray,
        phases: Dict[TUGPhase, PhaseInterval],
        turn_steps: int,
    ) -> float:
        """
        Calculates cadence in steps per minute (SPM) over active ambulation.
        Cadence = (Total Ambulation Steps / Total Ambulation Duration in Minutes).
        """
        out_interval = phases.get(TUGPhase.WALK_OUT)
        turn_interval = phases.get(TUGPhase.MID_TURN)
        in_interval = phases.get(TUGPhase.WALK_BACK)

        walk_out_steps = 0
        if out_interval and out_interval.duration > 0.05:
            walk_out_steps = self._count_steps_in_window(
                landmarks_seq, out_interval.start_frame, out_interval.end_frame
            )

        walk_in_steps = 0
        if in_interval and in_interval.duration > 0.05:
            walk_in_steps = self._count_steps_in_window(
                landmarks_seq, in_interval.start_frame, in_interval.end_frame
            )

        total_steps = walk_out_steps + turn_steps + walk_in_steps

        # Total ambulation duration (Walk-Out + Mid-Turn + Walk-In)
        ambulation_sec = 0.0
        for interval in (out_interval, turn_interval, in_interval):
            if interval and interval.duration > 0:
                ambulation_sec += interval.duration

        if ambulation_sec > 0.1 and total_steps > 0:
            cadence = (total_steps / ambulation_sec) * 60.0
            return float(round(cadence, 1))

        return 0.0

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
