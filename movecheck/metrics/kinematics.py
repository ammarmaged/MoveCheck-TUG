"""
movecheck.metrics.kinematics
============================
Biomechanical kinematic feature extraction for Timed Up and Go (TUG):
  - Subtask walking velocities (V_walk_out, V_walk_in in m/s) & Speed Ratio
  - Turning dynamics (180° Mid-Turn Only): Mid-Turn step count
  - Transfer kinematics: Rocking/incomplete rise count (N_STS_attempts)
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Tuple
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


class StepConfidenceTier(str, Enum):
    """3-Tier clinical tracking confidence classification for step detection."""
    TIER_1_HIGH = "HIGH"          # Distal foot landmarks fully visible within camera frame
    TIER_2_MODERATE = "MODERATE"  # Distal feet clipped/occluded; tracked via proximal kinematic fallback
    TIER_3_UNRELIABLE = "UNRELIABLE"  # Severe lower-limb occlusion (even knees out-of-frame / untracked)


class TrackingOcclusionError(RuntimeError):
    """Raised when lower limbs are severely occluded or outside camera field of view."""
    pass


def _safe_nanmean(arr: np.ndarray, default: float = 0.0) -> float:
    """Computes nanmean without throwing RuntimeWarning on all-NaN slices."""
    if len(arr) == 0 or np.all(np.isnan(arr)):
        return default
    val = float(np.nanmean(arr))
    return default if np.isnan(val) else val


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
    total_ambulation_steps: int = 0

    # Transfer kinematics
    sts_rocking_attempts: int = 0
    sts_rocking_timestamps: Tuple[float, ...] = ()

    # 3-Tier Clinical Tracking Quality Assurance
    turn_step_confidence: str = StepConfidenceTier.TIER_1_HIGH.value
    turn_step_tracking_joint: str = "heel_toe"
    turn_step_quality_note: str = "Optimal distal foot tracking within frame."

    def as_dict(self) -> Dict[str, Any]:
        """Returns flat dictionary representation for tabular exports (CSV/JSON)."""
        return {
            "walk_out_speed_mps": round(self.walk_out_speed_mps, 3),
            "walk_in_speed_mps": round(self.walk_in_speed_mps, 3),
            "speed_ratio": round(self.speed_ratio, 3),
            "cadence_steps_per_min": round(self.cadence_steps_per_min, 1),
            "total_ambulation_steps": self.total_ambulation_steps,
            "turn_step_count": self.turn_step_count,
            "sts_rocking_attempts": self.sts_rocking_attempts,
            "turn_step_confidence": self.turn_step_confidence,
            "turn_step_tracking_joint": self.turn_step_tracking_joint,
            "turn_step_quality_note": self.turn_step_quality_note,
        }

    def summary(self) -> str:
        """Returns human-readable clinical summary of extracted kinematics."""
        return (
            f"Gait Speeds & Cadence:\n"
            f"  • Outbound Walk  : {self.walk_out_speed_mps:.2f} m/s\n"
            f"  • Inbound Walk   : {self.walk_in_speed_mps:.2f} m/s\n"
            f"  • Speed Ratio    : {self.speed_ratio:.2f}\n"
            f"  • Cadence        : {self.cadence_steps_per_min:.1f} steps/min ({self.total_ambulation_steps} steps)\n"
            f"Turning Dynamics (180° Mid-Turn Only):\n"
            f"  • Mid-Turn Steps : {self.turn_step_count} steps [{self.turn_step_confidence} Confidence via {self.turn_step_tracking_joint}]\n"
            f"  • Tracking Note  : {self.turn_step_quality_note}\n"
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
        raise_on_unreliable_step_tracking: bool = False,
    ) -> None:
        """
        Args:
            profile: Baseline CalibrationProfile from State 0.
            fps: Video frame rate.
            standard_track_length_m: Clinical 3-meter walking distance.
            assumed_torso_length_m: Anthropometric adult seated torso length in meters (~0.50 m).
            raise_on_unreliable_step_tracking: Whether to raise TrackingOcclusionError if Tier 3
                occlusion occurs (default False, logs warning & flags quality note).
        """
        self.profile = profile
        self.fps = max(float(fps), 1.0)
        self.track_length_m = standard_track_length_m
        self.assumed_torso_length_m = assumed_torso_length_m
        self.raise_on_unreliable_step_tracking = raise_on_unreliable_step_tracking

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
        phases = segmentation.phases

        # Sanitize landmark coordinates against missing frame detections (NaNs)
        if np.isnan(landmarks_seq).any():
            landmarks_seq = self._interpolate_nans(landmarks_seq)

        # 1. Trajectory Preparation
        mid_hip_y = (
            landmarks_seq[:, LandmarkIndex.LEFT_HIP, 1]
            + landmarks_seq[:, LandmarkIndex.RIGHT_HIP, 1]
        ) / 2.0
        mid_hip_x = (
            landmarks_seq[:, LandmarkIndex.LEFT_HIP, 0]
            + landmarks_seq[:, LandmarkIndex.RIGHT_HIP, 0]
        ) / 2.0

        # Filter signals (require at least 16 frames for 4th-order Butterworth filtfilt)
        if len(mid_hip_y) > 15:
            filt_hip_y = butterworth_lowpass_filter(mid_hip_y, cutoff_hz=1.2, fs=self.fps)
            filt_hip_x = butterworth_lowpass_filter(mid_hip_x, cutoff_hz=1.2, fs=self.fps)
        else:
            filt_hip_y = mid_hip_y
            filt_hip_x = mid_hip_x

        # 2. Subtask Walking Speeds & Dynamics
        v_out, v_in, speed_ratio = self._compute_walking_speeds(
            filt_hip_x=filt_hip_x,
            timestamps=timestamps,
            phases=phases,
        )

        # 3. Turning Parameters (Mid-Turn Step Count & 3-Tier Confidence)
        turn_steps, turn_conf, turn_joint, turn_note = self._compute_turn_step_count(
            landmarks_seq=landmarks_seq,
            phases=phases,
        )

        # 4. Spatiotemporal Gait Cadence (Steps per Minute)
        cadence_spm, total_steps = self._compute_cadence(
            landmarks_seq=landmarks_seq,
            phases=phases,
            turn_steps=turn_steps,
        )

        # 5. Transfer Kinematics: Rocking Attempts
        if segmentation.sts_attempts > 0:
            rocking_count = segmentation.sts_attempts
            rocking_timestamps = tuple(segmentation.rocking_timestamps)
        else:
            rocking_count, rocking_timestamps = self._compute_sts_rocking_attempts(
                filt_hip_y=filt_hip_y,
                timestamps=timestamps,
                segmentation=segmentation,
            )

        return KinematicMetrics(
            walk_out_speed_mps=v_out,
            walk_in_speed_mps=v_in,
            speed_ratio=speed_ratio,
            turn_step_count=turn_steps,
            cadence_steps_per_min=cadence_spm,
            total_ambulation_steps=total_steps,
            sts_rocking_attempts=rocking_count,
            sts_rocking_timestamps=rocking_timestamps,
            turn_step_confidence=turn_conf,
            turn_step_tracking_joint=turn_joint,
            turn_step_quality_note=turn_note,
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
                end_f = min(out_interval.end_frame, len(filt_hip_x) - 1)
                start_f = min(out_interval.start_frame, len(filt_hip_x) - 1)
                dx_norm = abs(filt_hip_x[end_f] - filt_hip_x[start_f])
                dist_m = dx_norm * self.meters_per_norm_unit
                # If calibrated distance is too small/large due to framing, bound with standard 3m track
                dist_m = max(dist_m, 0.5)
                v_out = float(dist_m / out_interval.duration)
            else:
                # Corridor mode: 3-meter standardized corridor track
                v_out = float(self.track_length_m / out_interval.duration)

        if in_interval and in_interval.duration > 0.05:
            if mode == ViewpointMode.LATERAL:
                end_f = min(in_interval.end_frame, len(filt_hip_x) - 1)
                start_f = min(in_interval.start_frame, len(filt_hip_x) - 1)
                dx_norm = abs(filt_hip_x[end_f] - filt_hip_x[start_f])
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

    def _interpolate_nans(self, landmarks_seq: np.ndarray) -> np.ndarray:
        """Linearly interpolates any missing/NaN landmarks along the temporal axis."""
        out = landmarks_seq.copy()
        n_frames, n_lms, n_dim = out.shape
        for l_idx in range(n_lms):
            for d in range(n_dim):
                vals = out[:, l_idx, d]
                nans = np.isnan(vals)
                if np.all(nans):
                    out[:, l_idx, d] = 0.0
                elif np.any(nans):
                    x = np.arange(n_frames)
                    out[:, l_idx, d] = np.interp(x, x[~nans], vals[~nans])
        return out

    def _smoothed_torso_scale(self, win: np.ndarray) -> np.ndarray:
        """Computes per-frame smoothed torso length to normalize perspective scale changes."""
        n_f = len(win)
        mid_sh = (
            win[:, LandmarkIndex.LEFT_SHOULDER, :2]
            + win[:, LandmarkIndex.RIGHT_SHOULDER, :2]
        ) / 2.0
        mid_hp = (
            win[:, LandmarkIndex.LEFT_HIP, :2]
            + win[:, LandmarkIndex.RIGHT_HIP, :2]
        ) / 2.0
        torso_t = np.linalg.norm(mid_sh - mid_hp, axis=1)
        valid = ~np.isnan(torso_t)
        if not np.any(valid):
            return np.full(n_f, 0.12, dtype=float)
        if not np.all(valid):
            idx = np.arange(n_f)
            torso_t = np.interp(idx, idx[valid], torso_t[valid])

        k_len = min(11, n_f)
        if k_len % 2 == 0:
            k_len = max(1, k_len - 1)
        if k_len > 1:
            pad = k_len // 2
            padded = np.pad(torso_t, (pad, pad), mode="edge")
            torso_smooth = np.convolve(padded, np.ones(k_len) / k_len, mode="valid")
        else:
            torso_smooth = torso_t
        return np.maximum(0.04, torso_smooth)

    def _count_steps_in_window(
        self,
        landmarks_seq: np.ndarray,
        sf: int,
        ef: int,
        min_step_dist_sec: float = 0.35,
        prominence_factor: float = 0.012,
        refractory_sec: float = 0.25,
        is_turn: bool = False,
        per_frame_torso_norm: bool = False,
    ) -> Tuple[int, str, str, str]:
        """
        Counts foot step peaks in frame range [sf, ef] using smoothed foot/limb speed signals
        and evaluates tracking confidence using the 3-Tier Quality Architecture.

        Tier 1 (HIGH): Distal foot landmarks fully visible (Y < 0.92, vis >= 0.50).
        Tier 2 (MODERATE): Distal feet clipped/occluded; tracked via proximal kinematic fallback (ankle/knee).
        Tier 3 (UNRELIABLE): Severe lower-limb occlusion (knees/hips clipped or vis < 0.30).

        Returns:
            Tuple of (step_count, confidence_tier, tracking_joint_desc, quality_diagnostic_note).
        """
        sf = max(0, sf)
        ef = min(len(landmarks_seq), ef)
        if ef <= sf + 4:
            return 0, StepConfidenceTier.TIER_3_UNRELIABLE.value, "untracked", "Window too short for gait analysis (< 5 frames)."

        win = landmarks_seq[sf:ef]
        n_f = len(win)

        # 1. Anthropometric scale normalization (per-frame for corridor depth, or median for turns)
        if per_frame_torso_norm:
            torso_scale = self._smoothed_torso_scale(win)
        else:
            mid_sh = (
                win[:, LandmarkIndex.LEFT_SHOULDER, :2]
                + win[:, LandmarkIndex.RIGHT_SHOULDER, :2]
            ) / 2.0
            mid_hp = (
                win[:, LandmarkIndex.LEFT_HIP, :2]
                + win[:, LandmarkIndex.RIGHT_HIP, :2]
            ) / 2.0
            torso_len = float(np.nanmedian(np.linalg.norm(mid_sh - mid_hp, axis=1)))
            torso_len = max(0.12, torso_len)

        def get_limb_pos(side: str = "left") -> Tuple[np.ndarray, str, int]:
            heel_idx = (
                LandmarkIndex.LEFT_HEEL if side == "left" else LandmarkIndex.RIGHT_HEEL
            )
            ankle_idx = (
                LandmarkIndex.LEFT_ANKLE if side == "left" else LandmarkIndex.RIGHT_ANKLE
            )
            knee_idx = (
                LandmarkIndex.LEFT_KNEE if side == "left" else LandmarkIndex.RIGHT_KNEE
            )
            toe_idx = (
                LandmarkIndex.LEFT_FOOT_INDEX
                if side == "left"
                else LandmarkIndex.RIGHT_FOOT_INDEX
            )

            heel_vis = _safe_nanmean(win[:, heel_idx, 3], default=0.0)
            heel_y = _safe_nanmean(win[:, heel_idx, 1], default=1.0)
            ankle_vis = _safe_nanmean(win[:, ankle_idx, 3], default=0.0)
            ankle_y = _safe_nanmean(win[:, ankle_idx, 1], default=1.0)
            knee_vis = _safe_nanmean(win[:, knee_idx, 3], default=0.0)
            knee_y = _safe_nanmean(win[:, knee_idx, 1], default=1.0)

            # Tier 1: Optimal Distal Foot Tracking
            if heel_vis >= 0.50 and heel_y < 0.92:
                toe_vis = _safe_nanmean(win[:, toe_idx, 3], default=0.0)
                toe_y = _safe_nanmean(win[:, toe_idx, 1], default=1.0)
                if toe_vis >= 0.50 and toe_y < 0.92:
                    return (win[:, heel_idx, :2] + win[:, toe_idx, :2]) / 2.0, "heel_toe", 1
                return win[:, heel_idx, :2], "heel", 1

            # Tier 2: Proximal Kinematic Fallback
            elif ankle_vis >= 0.50 and ankle_y < 0.94:
                return win[:, ankle_idx, :2], "ankle", 2
            elif knee_vis >= 0.40 and knee_y < 0.96:
                return win[:, knee_idx, :2], "knee", 2

            # Tier 3: Severe Occlusion / Out of Frame
            else:
                return win[:, knee_idx, :2], "untracked", 3

        l_pos, l_joint, l_tier = get_limb_pos("left")
        r_pos, r_joint, r_tier = get_limb_pos("right")

        tier_num = max(l_tier, r_tier)
        if tier_num == 1:
            confidence = StepConfidenceTier.TIER_1_HIGH.value
            tracking_joint = "heel_toe"
            quality_note = "Tier 1: Optimal distal foot tracking within camera frame."
        elif tier_num == 2:
            confidence = StepConfidenceTier.TIER_2_MODERATE.value
            tracking_joint = f"L:{l_joint}, R:{r_joint}"
            quality_note = (
                f"Tier 2: Distal feet cropped/occluded; tracked via proximal kinematic fallback ({tracking_joint})."
            )
        else:
            confidence = StepConfidenceTier.TIER_3_UNRELIABLE.value
            tracking_joint = "untracked"
            quality_note = (
                "Tier 3: CRITICAL WARNING — Lower limbs severely occluded or outside camera field of view."
            )
            if self.raise_on_unreliable_step_tracking:
                raise TrackingOcclusionError(
                    "Severe tracking occlusion: Lower limbs outside camera frame during step evaluation."
                )

        l_spd = np.linalg.norm(np.gradient(l_pos, axis=0), axis=1)
        r_spd = np.linalg.norm(np.gradient(r_pos, axis=0), axis=1)

        # 5-frame moving average filter to remove high-frequency tracking flutter
        kernel = np.ones(5) / 5.0
        l_spd_f = np.convolve(l_spd, kernel, mode="same")
        r_spd_f = np.convolve(r_spd, kernel, mode="same")

        # Scale-normalized prominence threshold
        if per_frame_torso_norm:
            l_spd_f = l_spd_f / torso_scale
            r_spd_f = r_spd_f / torso_scale
            prominence = prominence_factor
        else:
            prominence = prominence_factor * torso_len

        # Ipsilateral peak spacing (>= min_step_dist_sec)
        min_dist_frames = max(int(min_step_dist_sec * self.fps), 4)

        l_peaks, l_props = signal.find_peaks(
            l_spd_f, distance=min_dist_frames, prominence=prominence
        )
        r_peaks, r_props = signal.find_peaks(
            r_spd_f, distance=min_dist_frames, prominence=prominence
        )

        all_peaks: List[Tuple[int, float, str]] = []
        for p, pr in zip(l_peaks, l_props["prominences"]):
            all_peaks.append((p, pr, "L"))
        for p, pr in zip(r_peaks, r_props["prominences"]):
            all_peaks.append((p, pr, "R"))

        # Interlimb physiological refractory fusion (human foot strike cadence limit >= 250 ms)
        all_peaks.sort(key=lambda x: x[0])
        ref_frames = max(int(refractory_sec * self.fps), 4)
        filtered: List[Tuple[int, float, str]] = []
        for peak in all_peaks:
            if not filtered:
                filtered.append(peak)
            else:
                prev = filtered[-1]
                if (peak[0] - prev[0]) < ref_frames:
                    if peak[1] > prev[1]:
                        filtered[-1] = peak
                else:
                    filtered.append(peak)

        count = len(filtered)
        dur_s = n_f / self.fps
        if is_turn:
            # Biomechanical constraint: A 180° turn requires at least 2 steps (a pivot step
            # and a realignment step) unless extremely short (< 0.8s)
            if dur_s >= 0.8 and count < 2:
                count = 2
            elif count == 0:
                count = 1

        return count, confidence, tracking_joint, quality_note

    def _compute_turn_step_count(
        self,
        landmarks_seq: np.ndarray,
        phases: Dict[TUGPhase, PhaseInterval],
    ) -> Tuple[int, str, str, str]:
        """Calculates the step count and 3-Tier confidence taken during the 180° mid-turn."""
        turn_interval = phases.get(TUGPhase.MID_TURN)
        if not turn_interval or turn_interval.duration <= 0.05:
            return 1, StepConfidenceTier.TIER_3_UNRELIABLE.value, "untracked", "Turn interval too brief (< 0.05s)."

        total_turn_steps, conf, joint, note = self._count_steps_in_window(
            landmarks_seq=landmarks_seq,
            sf=turn_interval.start_frame,
            ef=turn_interval.end_frame,
            prominence_factor=0.012,
            refractory_sec=0.25,
            is_turn=True,
        )
        return max(1, total_turn_steps), conf, joint, note

    def _compute_cadence(
        self,
        landmarks_seq: np.ndarray,
        phases: Dict[TUGPhase, PhaseInterval],
        turn_steps: int,
    ) -> Tuple[float, int]:
        """
        Calculates cadence in steps per minute (SPM) over active ambulation and total steps.
        Cadence = (Total Ambulation Steps / Total Ambulation Duration in Minutes).
        Returns:
            Tuple of (cadence_spm, total_ambulation_steps).
        """
        out_interval = phases.get(TUGPhase.WALK_OUT)
        turn_interval = phases.get(TUGPhase.MID_TURN)
        in_interval = phases.get(TUGPhase.WALK_BACK)

        walk_out_steps = 0
        if out_interval and out_interval.duration > 0.05:
            steps, _, _, _ = self._count_steps_in_window(
                landmarks_seq,
                out_interval.start_frame,
                out_interval.end_frame,
                min_step_dist_sec=0.65,
                prominence_factor=0.012,
                refractory_sec=0.25,
                is_turn=False,
                per_frame_torso_norm=True,
            )
            walk_out_steps = steps

        walk_in_steps = 0
        if in_interval and in_interval.duration > 0.05:
            steps, _, _, _ = self._count_steps_in_window(
                landmarks_seq,
                in_interval.start_frame,
                in_interval.end_frame,
                min_step_dist_sec=0.65,
                prominence_factor=0.012,
                refractory_sec=0.25,
                is_turn=False,
                per_frame_torso_norm=True,
            )
            walk_in_steps = steps

        total_steps = walk_out_steps + turn_steps + walk_in_steps

        # Total ambulation duration (Walk-Out + Mid-Turn + Walk-In)
        ambulation_sec = 0.0
        for interval in (out_interval, turn_interval, in_interval):
            if interval and interval.duration > 0:
                ambulation_sec += interval.duration

        if ambulation_sec > 0.1 and total_steps > 0:
            cadence = (total_steps / ambulation_sec) * 60.0
            return float(round(cadence, 1)), total_steps

        return 0.0, (total_steps if ambulation_sec > 0.05 else 0)

    def _compute_sts_rocking_attempts(
        self,
        filt_hip_y: np.ndarray,
        timestamps: np.ndarray,
        segmentation: SegmentationResult,
    ) -> Tuple[int, Tuple[float, ...]]:
        """Counts failed rocking chair-rise attempts and timestamps prior to standing extension."""
        start_f = segmentation.start_frame
        sts_interval = segmentation.phases.get(TUGPhase.SIT_TO_STAND)
        stand_f = sts_interval.end_frame if sts_interval else min(len(filt_hip_y) - 1, start_f + 60)

        # Search from frame 10 up to start_f for upward motions that reversed downward
        pre_rise_window = filt_hip_y[10 : stand_f]
        base_y = self.profile.baseline_hip_y
        torso_len = self.profile.baseline_torso_length

        rocking_timestamps: List[float] = []
        if len(pre_rise_window) > 15:
            # Find local minima in Y (upward peaks in physical altitude)
            # In image space, lower Y = higher body height
            altitude = base_y - pre_rise_window
            min_rise_height = 0.05 * torso_len  # Discernible upward lift
            peaks, _ = signal.find_peaks(
                altitude,
                height=min_rise_height,
                distance=max(int(0.4 * self.fps), 6),
                prominence=0.03 * torso_len,
            )

            # Any peak that occurred before the final confirmed start_frame is a rocking attempt
            for pk in peaks:
                frame_idx = 10 + int(pk)
                if frame_idx < start_f and frame_idx < len(timestamps):
                    rocking_timestamps.append(float(timestamps[frame_idx]))

        return len(rocking_timestamps), tuple(rocking_timestamps)


def compute_kinematics(
    landmarks_seq: np.ndarray,
    timestamps: np.ndarray,
    segmentation: SegmentationResult,
    profile: CalibrationProfile,
    fps: float,
    standard_track_length_m: float = 3.0,
    assumed_torso_length_m: float = 0.50,
    raise_on_unreliable_step_tracking: bool = False,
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
        raise_on_unreliable_step_tracking: Whether to raise TrackingOcclusionError if Tier 3
            occlusion occurs (default False).

    Returns:
        KinematicMetrics instance.
    """
    extractor = KinematicsExtractor(
        profile=profile,
        fps=fps,
        standard_track_length_m=standard_track_length_m,
        assumed_torso_length_m=assumed_torso_length_m,
        raise_on_unreliable_step_tracking=raise_on_unreliable_step_tracking,
    )
    return extractor.extract(landmarks_seq, timestamps, segmentation)
