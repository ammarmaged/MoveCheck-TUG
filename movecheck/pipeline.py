"""
movecheck.pipeline
==================
End-to-end processing pipeline orchestrating video decoding, pose extraction,
resting calibration, viewpoint classification, kinematic segmentation,
and clinical metrics extraction.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
import yaml

from movecheck.calibration.resting_buffer import CalibrationProfile, RestingBuffer
from movecheck.calibration.viewpoint_classifier import ViewpointClassifier, ViewpointMode
from movecheck.capture.video_reader import VideoReader
from movecheck.metrics.duration import DurationMetrics, compute_duration_metrics
from movecheck.metrics.kinematics import KinematicMetrics, compute_kinematics
from movecheck.pose.pose_tracker import LandmarkIndex, PoseTracker
from movecheck.segmentation.base_segmenter import BaseSegmenter, SegmentationResult, TUGPhase
from movecheck.segmentation.corridor_segmenter import CorridorSegmenter
from movecheck.segmentation.lateral_segmenter import LateralSegmenter
from movecheck.signal_processing.normalizer import compute_trunk_angle
from movecheck.visualization.overlay import render_annotated_video
from movecheck.visualization.report_writer import (
    export_clinical_summary_html,
    export_frame_data_csv,
    export_trial_csv,
    export_trial_json,
    generate_clinical_summary_text,
)


class TrackingQualityError(RuntimeError):
    """Raised when pose tracking quality falls below clinical validity thresholds."""


@dataclass(frozen=True)
class TrackingQualityReport:
    """Summary of frame-level pose tracking quality checks for a video trial."""

    valid: bool
    total_frames: int
    invalid_frames: int
    invalid_rate: float
    dropout_frames: int
    oob_hip_frames: int
    inverted_trunk_frames: int
    peak_burst_invalid_frames: int
    burst_window_frames: int
    peak_burst_fraction: float
    reason: str

    def as_dict(self) -> Dict[str, Any]:
        """Serializes tracking validity diagnostics for CSV/JSON/HTML exports."""
        return {
            "tracking_valid": self.valid,
            "tracking_status": "VALID" if self.valid else "INVALID",
            "invalid_frame_count": self.invalid_frames,
            "invalid_frame_pct": round(self.invalid_rate * 100.0, 2),
            "dropout_frame_count": self.dropout_frames,
            "oob_hip_frame_count": self.oob_hip_frames,
            "inverted_trunk_frame_count": self.inverted_trunk_frames,
            "peak_burst_invalid_frames": self.peak_burst_invalid_frames,
            "burst_window_frames": self.burst_window_frames,
            "peak_burst_pct": round(self.peak_burst_fraction * 100.0, 2),
            "tracking_quality_note": self.reason,
        }


@dataclass(frozen=True)
class TUGTrialResult:
    """Complete output artifact container for a processed TUG video trial."""

    video_path: Path
    fps: float
    total_frames: int
    video_duration_sec: float
    calibration_profile: Optional[CalibrationProfile]
    segmentation: Optional[SegmentationResult]
    durations: Optional[DurationMetrics]
    kinematics: Optional[KinematicMetrics]
    landmarks_seq: np.ndarray
    timestamps: np.ndarray
    tracking_quality: Optional[TrackingQualityReport] = None

    @property
    def tracking_valid(self) -> bool:
        """Returns True unless pose tracking failed the validity gate."""
        return True if self.tracking_quality is None else self.tracking_quality.valid

    def as_dict(self) -> Dict[str, Any]:
        """Combines all trial parameters and metrics into a unified dictionary."""
        quality_dict = (
            self.tracking_quality.as_dict()
            if self.tracking_quality is not None
            else {
                "tracking_valid": True,
                "tracking_status": "VALID",
                "invalid_frame_count": 0,
                "invalid_frame_pct": 0.0,
                "dropout_frame_count": 0,
                "oob_hip_frame_count": 0,
                "inverted_trunk_frame_count": 0,
                "peak_burst_invalid_frames": 0,
                "burst_window_frames": 0,
                "peak_burst_pct": 0.0,
                "tracking_quality_note": "",
            }
        )

        vp = self.calibration_profile.viewpoint if self.calibration_profile else None
        data: Dict[str, Any] = {
            "video_name": self.video_path.name,
            "video_path": str(self.video_path),
            "fps": round(self.fps, 2),
            "total_frames": self.total_frames,
            "video_duration_sec": round(self.video_duration_sec, 2),
            **quality_dict,
            "viewpoint_mode": vp.mode.value if vp else "unknown",
            "viewpoint_omega": round(vp.omega, 3) if vp else None,
            "r_shoulder": round(vp.r_shoulder, 3) if vp else None,
            "r_thigh": round(vp.r_thigh, 3) if vp else None,
            "baseline_torso_length": (
                round(self.calibration_profile.baseline_torso_length, 4)
                if self.calibration_profile
                else None
            ),
            "baseline_hip_y": (
                round(self.calibration_profile.baseline_hip_y, 4)
                if self.calibration_profile
                else None
            ),
            "baseline_trunk_angle_deg": (
                round(self.calibration_profile.baseline_trunk_angle, 2)
                if self.calibration_profile
                else None
            ),
        }

        if not self.tracking_valid or self.segmentation is None or self.durations is None or self.kinematics is None:
            reason = quality_dict["tracking_quality_note"] or "System not valid for this video."
            data.update({
                "aborted_or_assisted": True,
                "abort_reason": reason,
                "error": reason,
                "total_duration_sec": None,
                "t_sit_to_stand_sec": None,
                "t_walk_out_sec": None,
                "t_mid_turn_sec": None,
                "t_walk_in_sec": None,
                "t_stand_to_sit_sec": None,
                "pct_sit_to_stand": None,
                "pct_walk_out": None,
                "pct_mid_turn": None,
                "pct_walk_in": None,
                "pct_stand_to_sit": None,
                "t_start_sec": None,
                "t_end_sec": None,
                "start_frame": None,
                "end_frame": None,
                "walk_out_speed_mps": None,
                "walk_in_speed_mps": None,
                "speed_ratio": None,
                "cadence_steps_per_min": None,
                "total_ambulation_steps": None,
                "sts_rocking_attempts": None,
                "f_start": None,
                "f_stand_end": None,
                "f_turn_start": None,
                "f_turn_end": None,
                "f_sit_start": None,
                "f_end": None,
            })
            return data

        data.update({
            "aborted_or_assisted": self.segmentation.aborted_or_assisted,
            "abort_reason": self.segmentation.abort_reason or "",
        })
        # Merge duration and kinematics
        data.update(self.durations.as_dict())
        data.update(self.kinematics.as_dict())

        # Subtask transition frame boundaries for granular event validation
        phases = self.segmentation.phases
        sts_p = phases.get(TUGPhase.SIT_TO_STAND)
        turn_p = phases.get(TUGPhase.MID_TURN)
        sit_p = phases.get(TUGPhase.TURN_AND_SIT)

        data.update({
            "f_start": self.durations.start_frame,
            "f_stand_end": sts_p.end_frame if sts_p else None,
            "f_turn_start": turn_p.start_frame if turn_p else None,
            "f_turn_end": turn_p.end_frame if turn_p else None,
            "f_sit_start": sit_p.start_frame if sit_p else None,
            "f_end": self.durations.end_frame,
        })
        return data

    def summary(self) -> str:
        """Returns the formatted clinical mobility summary card."""
        return generate_clinical_summary_text(self.as_dict())


class TUGPipeline:
    """High-level pipeline coordinator for automated TUG assessment."""

    def __init__(
        self,
        config_path: Optional[Union[str, Path]] = "configs/default_config.yaml",
        model_path: Optional[Union[str, Path]] = "models/pose_landmarker_full.task",
    ) -> None:
        self.config_path = Path(config_path) if config_path else None
        self.model_path = Path(model_path) if model_path else Path("models/pose_landmarker_full.task")

        # Default parameters
        self.resting_window_frames = 30
        self.omega_threshold = 1.0
        self.oblique_omega_min: float = 0.5
        self.oblique_omega_max: float = 2.0
        self.lateral_x_span_threshold: float = 0.50
        self.filter_cutoff_hz = 1.2
        self.start_k_mad = 3.0
        self.start_debounce_frames = 6
        self.end_debounce_frames = 15
        self.standard_track_length_m = 3.0

        # Pose tracking & pre-processing parameters
        self.pose_running_mode: str = "auto"
        self.min_detection_confidence: float = 0.50
        self.min_tracking_confidence: float = 0.50
        self.fallback_dropout_threshold: float = 0.03
        self.enhance_pose_contrast: Union[str, bool] = "auto"
        self.auto_fallback_vis_threshold: float = 0.50
        self.clahe_clip_limit = 2.5
        self.clahe_tile_grid_size = (8, 8)
        self.sharpen_weight = 0.35
        self.blur_kernel_size = (5, 5)
        self.blur_sigma = 1.0
        self.max_invalid_frame_rate: float = 0.05
        self.max_burst_invalid_fraction: float = 0.50
        self.max_valid_trunk_angle_deg: float = 95.0

        if self.config_path and self.config_path.is_file():
            self._load_config(self.config_path)

    def _load_config(self, config_file: Path) -> None:
        """Parses parameter overrides from YAML configuration."""
        with open(config_file, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        calib = cfg.get("calibration") or {}
        self.resting_window_frames = calib.get("resting_window_frames", self.resting_window_frames)
        self.omega_threshold = calib.get("omega_threshold", self.omega_threshold)
        self.oblique_omega_min = float(calib.get("oblique_omega_min", self.oblique_omega_min))
        self.oblique_omega_max = float(calib.get("oblique_omega_max", self.oblique_omega_max))
        self.lateral_x_span_threshold = float(
            calib.get("lateral_x_span_threshold", self.lateral_x_span_threshold)
        )

        filt = cfg.get("filter") or {}
        self.filter_cutoff_hz = filt.get("lowpass_cutoff_hz", self.filter_cutoff_hz)

        seg = cfg.get("segmentation") or {}
        self.start_k_mad = seg.get("start_k_mad", self.start_k_mad)
        self.start_debounce_frames = seg.get("start_debounce_frames", self.start_debounce_frames)
        self.end_debounce_frames = seg.get("end_debounce_frames", self.end_debounce_frames)

        pose_cfg = cfg.get("pose") or {}
        mode_raw = str(pose_cfg.get("running_mode", self.pose_running_mode)).strip().lower()
        if mode_raw not in ("auto", "image", "video"):
            raise ValueError(
                f"Invalid pose.running_mode '{mode_raw}'. Expected 'auto', 'image', or 'video'."
            )
        self.pose_running_mode = mode_raw
        self.min_detection_confidence = float(
            pose_cfg.get("min_detection_confidence", self.min_detection_confidence)
        )
        self.min_tracking_confidence = float(
            pose_cfg.get("min_tracking_confidence", self.min_tracking_confidence)
        )
        self.fallback_dropout_threshold = float(
            pose_cfg.get("fallback_dropout_threshold", self.fallback_dropout_threshold)
        )
        self.enhance_pose_contrast = pose_cfg.get("enhance_contrast", self.enhance_pose_contrast)
        self.auto_fallback_vis_threshold = float(
            pose_cfg.get("auto_fallback_vis_threshold", self.auto_fallback_vis_threshold)
        )
        self.clahe_clip_limit = float(pose_cfg.get("clahe_clip_limit", self.clahe_clip_limit))
        tile_grid = pose_cfg.get("clahe_tile_grid_size", self.clahe_tile_grid_size)
        self.clahe_tile_grid_size = (int(tile_grid[0]), int(tile_grid[1]))
        self.sharpen_weight = float(pose_cfg.get("sharpen_weight", self.sharpen_weight))
        blur_ksize = pose_cfg.get("blur_kernel_size", self.blur_kernel_size)
        self.blur_kernel_size = (int(blur_ksize[0]), int(blur_ksize[1]))
        self.blur_sigma = float(pose_cfg.get("blur_sigma", self.blur_sigma))
        self.max_invalid_frame_rate = float(
            pose_cfg.get("max_invalid_frame_rate", self.max_invalid_frame_rate)
        )
        self.max_burst_invalid_fraction = float(
            pose_cfg.get("max_burst_invalid_fraction", self.max_burst_invalid_fraction)
        )
        self.max_valid_trunk_angle_deg = float(
            pose_cfg.get("max_valid_trunk_angle_deg", self.max_valid_trunk_angle_deg)
        )

    def _build_tracker(self, running_mode: str, video_fps: float) -> PoseTracker:
        """Instantiates a PoseTracker configured with current pipeline settings."""
        return PoseTracker(
            model_path=self.model_path,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
            running_mode=running_mode,
            video_fps=video_fps,
            enhance_contrast=self.enhance_pose_contrast,
            auto_fallback_vis_threshold=self.auto_fallback_vis_threshold,
            clahe_clip_limit=self.clahe_clip_limit,
            clahe_tile_grid_size=self.clahe_tile_grid_size,
            sharpen_weight=self.sharpen_weight,
            blur_kernel_size=self.blur_kernel_size,
            blur_sigma=self.blur_sigma,
        )

    def _extract_pose_sequence(
        self,
        reader: VideoReader,
        running_mode: str,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[CalibrationProfile], int]:
        """Runs full-video pose extraction and State 0 calibration for the specified mode."""
        tracker = self._build_tracker(running_mode=running_mode, video_fps=reader.fps)
        classifier = ViewpointClassifier(omega_threshold=self.omega_threshold)
        buffer = RestingBuffer(
            buffer_size=self.resting_window_frames,
            k_hip=self.start_k_mad,
            k_trunk=self.start_k_mad,
            classifier=classifier,
        )

        all_landmarks = []
        timestamps = []
        calibration_profile: Optional[CalibrationProfile] = None
        nan_count = 0

        with tracker:
            for _, t_sec, frame in reader.read_frames():
                ts_ms = int(round(t_sec * 1000.0))
                landmarks = tracker.extract_landmarks(frame, timestamp_ms=ts_ms)
                if np.isnan(landmarks).all():
                    nan_count += 1
                all_landmarks.append(landmarks)
                timestamps.append(t_sec)

                if not buffer.is_full:
                    buffer.add_frame(landmarks)
                    if buffer.is_full and calibration_profile is None:
                        calibration_profile = buffer.compute_profile()

        return np.array(all_landmarks), np.array(timestamps), calibration_profile, nan_count

    def _assess_pose_sequence(
        self, landmarks_seq: np.ndarray, fps: float
    ) -> TrackingQualityReport:
        """Evaluates frame-level pose dropouts, off-screen hips, and torso inversions."""
        total_frames = len(landmarks_seq)
        if total_frames == 0:
            return TrackingQualityReport(
                valid=False,
                total_frames=0,
                invalid_frames=0,
                invalid_rate=1.0,
                dropout_frames=0,
                oob_hip_frames=0,
                inverted_trunk_frames=0,
                peak_burst_invalid_frames=0,
                burst_window_frames=0,
                peak_burst_fraction=1.0,
                reason="System not valid for this video due to low tracking quality: video contains 0 pose frames.",
            )

        dropout_count = 0
        oob_hip_count = 0
        inverted_trunk_count = 0
        invalid_mask = np.zeros(total_frames, dtype=bool)

        for idx, lm in enumerate(landmarks_seq):
            trunk_angle = compute_trunk_angle(lm)
            if np.isnan(lm).all() or np.isnan(trunk_angle):
                dropout_count += 1
                invalid_mask[idx] = True
                continue

            mid_hip_y = float(
                (lm[LandmarkIndex.LEFT_HIP, 1] + lm[LandmarkIndex.RIGHT_HIP, 1]) * 0.5
            )
            if mid_hip_y < 0.0 or mid_hip_y > 1.02:
                oob_hip_count += 1
                invalid_mask[idx] = True
            elif abs(trunk_angle) > self.max_valid_trunk_angle_deg:
                inverted_trunk_count += 1
                invalid_mask[idx] = True

        invalid_count = int(invalid_mask.sum())
        invalid_rate = invalid_count / total_frames

        effective_fps = fps if fps > 0.0 else 30.0
        window_size = max(1, min(total_frames, int(round(effective_fps))))
        max_window_invalid = int(
            np.convolve(
                invalid_mask.astype(np.int32),
                np.ones(window_size, dtype=np.int32),
                mode="valid",
            ).max()
        )
        max_burst_fraction = max_window_invalid / window_size

        is_valid = (
            invalid_rate <= self.max_invalid_frame_rate
            and max_burst_fraction < self.max_burst_invalid_fraction
        )
        summary_details = (
            f"{invalid_count}/{total_frames} invalid frames ({invalid_rate * 100:.1f}%, "
            f"limit {self.max_invalid_frame_rate * 100:.1f}%; "
            f"dropouts={dropout_count}, off_screen_hips={oob_hip_count}, "
            f"inverted_trunk={inverted_trunk_count}), "
            f"peak 1s burst={max_window_invalid}/{window_size} "
            f"({max_burst_fraction * 100:.1f}%, limit {self.max_burst_invalid_fraction * 100:.1f}%)."
        )
        if is_valid:
            reason = f"VALID: {summary_details}"
        else:
            reason = f"System not valid for this video due to low tracking quality: {summary_details}"

        return TrackingQualityReport(
            valid=is_valid,
            total_frames=total_frames,
            invalid_frames=invalid_count,
            invalid_rate=invalid_rate,
            dropout_frames=dropout_count,
            oob_hip_frames=oob_hip_count,
            inverted_trunk_frames=inverted_trunk_count,
            peak_burst_invalid_frames=max_window_invalid,
            burst_window_frames=window_size,
            peak_burst_fraction=max_burst_fraction,
            reason=reason,
        )

    def _validate_pose_sequence(
        self, landmarks_seq: np.ndarray, fps: float
    ) -> TrackingQualityReport:
        """Rejects trials with severe pose dropouts, off-screen hips, or inverted torsos."""
        report = self._assess_pose_sequence(landmarks_seq, fps=fps)
        if not report.valid:
            raise TrackingQualityError(report.reason)
        return report

    def process_video(
        self,
        video_path: Union[str, Path],
        save_overlay: bool = False,
        save_csv: bool = False,
        save_frame_data: bool = False,
        save_json: bool = False,
        save_report: bool = False,
        output_dir: Optional[Union[str, Path]] = "data/outputs",
        verbose: bool = True,
        raise_on_invalid_tracking: bool = False,
    ) -> TUGTrialResult:
        """
        Executes end-to-end TUG processing on an input video file.

        Args:
            video_path: Path to target .mp4 video file.
            save_overlay: If True, writes annotated video with skeleton and HUD timer.
            save_csv: If True, exports flat metrics CSV.
            save_frame_data: If True, exports per-frame kinematic telemetry CSV.
            save_json: If True, exports structured metrics JSON.
            save_report: If True, exports HTML Clinical Mobility Summary Card.
            output_dir: Directory for saved artifacts.
            verbose: If True, logs step progress to stdout.

        Returns:
            TUGTrialResult instance.
        """
        video_file = Path(video_path)
        if not video_file.is_file():
            raise FileNotFoundError(f"Video file not found: {video_file}")

        if verbose:
            print("=" * 65)
            print(f" MOVECHECK-TUG PIPELINE: Processing '{video_file.name}'")
            print("=" * 65)

        # 1. Video Ingestion & Pose Extraction
        reader = VideoReader(video_file)
        if verbose:
            print(f" [1/5] Extracting MediaPipe landmarks ({reader.fps:.1f} FPS, {reader.total_frames} frames)...")

        try:
            initial_mode = "video" if self.pose_running_mode == "video" else "image"
            landmarks_arr, timestamps_arr, calibration_profile, nan_count = (
                self._extract_pose_sequence(reader, running_mode=initial_mode)
            )
            total_frames = len(landmarks_arr)
            dropout_rate = (nan_count / total_frames) if total_frames > 0 else 1.0

            # Auto-escalate from IMAGE to temporal VIDEO tracking on severe wide-cloth/occlusion dropouts
            if (
                self.pose_running_mode == "auto"
                and total_frames >= self.resting_window_frames
                and (
                    calibration_profile is None
                    or dropout_rate > self.fallback_dropout_threshold
                )
            ):
                if verbose:
                    print(
                        f"       [Adaptive Fallback] {nan_count}/{total_frames} pose dropouts "
                        f"({dropout_rate * 100:.1f}%) in IMAGE mode -> escalating to RunningMode.VIDEO..."
                    )
                v_lms, v_ts, v_profile, v_nans = self._extract_pose_sequence(
                    reader, running_mode="video"
                )
                if v_profile is not None and (
                    calibration_profile is None or v_nans < nan_count
                ):
                    landmarks_arr, timestamps_arr, calibration_profile = (
                        v_lms,
                        v_ts,
                        v_profile,
                    )
                    if verbose:
                        print(
                            f"       [Adaptive Fallback] Rescued with RunningMode.VIDEO "
                            f"({v_nans}/{total_frames} dropouts)."
                        )
        finally:
            reader.close()

        if calibration_profile is None:
            raise RuntimeError(
                f"Video too short or unreadable: Contains {len(landmarks_arr)} frames, "
                f"need at least {self.resting_window_frames} valid resting frames for State 0 calibration."
            )

        tracking_quality = self._assess_pose_sequence(landmarks_arr, fps=reader.fps)
        if not tracking_quality.valid:
            if raise_on_invalid_tracking:
                raise TrackingQualityError(tracking_quality.reason)

            result = TUGTrialResult(
                video_path=video_file,
                fps=reader.fps,
                total_frames=reader.total_frames,
                video_duration_sec=reader.duration_sec,
                calibration_profile=calibration_profile,
                segmentation=None,
                durations=None,
                kinematics=None,
                landmarks_seq=landmarks_arr,
                timestamps=timestamps_arr,
                tracking_quality=tracking_quality,
            )
            if verbose:
                print(f" [2/5] Tracking Validity Gate: INVALID — {tracking_quality.reason}")
            self._write_outputs(
                result=result,
                output_dir=output_dir,
                save_overlay=save_overlay,
                save_csv=save_csv,
                save_frame_data=False,
                save_json=save_json,
                save_report=save_report,
                verbose=verbose,
            )
            if verbose:
                print("\n" + result.summary() + "\n")
            return result

        initial_vp = calibration_profile.viewpoint
        resolved_vp = ViewpointClassifier(omega_threshold=self.omega_threshold).disambiguate_with_trajectory(
            initial_result=initial_vp,
            landmark_sequence=landmarks_arr,
            oblique_min_omega=self.oblique_omega_min,
            oblique_max_omega=self.oblique_omega_max,
            lateral_x_span_threshold=self.lateral_x_span_threshold,
        )
        if resolved_vp.mode != initial_vp.mode:
            calibration_profile = replace(calibration_profile, viewpoint=resolved_vp)
            if verbose:
                print(
                    f" [2/5] Viewpoint Disambiguated (Oblique Omega = {resolved_vp.omega:.2f}): "
                    f"{initial_vp.mode.value.upper()} -> {resolved_vp.mode.value.upper()}"
                )
        elif verbose:
            print(f" [2/5] Viewpoint Classified: {resolved_vp.mode.value.upper()} (Omega = {resolved_vp.omega:.2f})")

        vp = calibration_profile.viewpoint
        if verbose:
            print(f"       Tracking Validity Gate: {tracking_quality.reason}")

        # 2. State-Machine Segmentation
        if verbose:
            print(f" [3/5] Executing {vp.mode.value.title()} FT-FSM State Machine...")

        segmenter: BaseSegmenter
        if vp.mode == ViewpointMode.LATERAL:
            segmenter = LateralSegmenter(
                profile=calibration_profile,
                fps=reader.fps,
                debounce_frames=self.start_debounce_frames,
                completion_debounce_frames=self.end_debounce_frames,
            )
        else:
            segmenter = CorridorSegmenter(
                profile=calibration_profile,
                fps=reader.fps,
                debounce_frames=self.start_debounce_frames,
                completion_debounce_frames=self.end_debounce_frames,
            )

        seg_result = segmenter.segment(landmarks_arr, timestamps_arr)

        # 3. Clinical Metrics Extraction
        if verbose:
            print(" [4/5] Computing Duration & Biomechanical Kinematic Metrics...")

        durations = compute_duration_metrics(seg_result)
        kinematics = compute_kinematics(
            landmarks_seq=landmarks_arr,
            timestamps=timestamps_arr,
            segmentation=seg_result,
            profile=calibration_profile,
            fps=reader.fps,
            standard_track_length_m=self.standard_track_length_m,
        )

        result = TUGTrialResult(
            video_path=video_file,
            fps=reader.fps,
            total_frames=reader.total_frames,
            video_duration_sec=reader.duration_sec,
            calibration_profile=calibration_profile,
            segmentation=seg_result,
            durations=durations,
            kinematics=kinematics,
            landmarks_seq=landmarks_arr,
            timestamps=timestamps_arr,
            tracking_quality=tracking_quality,
        )

        # 4. Optional Exports (each video has its own folder)
        self._write_outputs(
            result=result,
            output_dir=output_dir,
            save_overlay=save_overlay,
            save_csv=save_csv,
            save_frame_data=save_frame_data,
            save_json=save_json,
            save_report=save_report,
            verbose=verbose,
        )

        if verbose:
            print("\n" + result.summary() + "\n")

        return result

    def _write_outputs(
        self,
        result: TUGTrialResult,
        output_dir: Optional[Union[str, Path]],
        save_overlay: bool,
        save_csv: bool,
        save_frame_data: bool,
        save_json: bool,
        save_report: bool,
        verbose: bool,
    ) -> None:
        """Persists requested CSV/JSON/HTML/overlay artifacts into the video's output folder."""
        if not output_dir or not (save_overlay or save_csv or save_frame_data or save_json or save_report):
            return

        stem = result.video_path.stem
        trial_out_dir = Path(output_dir) / stem
        trial_out_dir.mkdir(parents=True, exist_ok=True)
        metrics_dict = result.as_dict()

        if save_overlay:
            if verbose:
                print(" [5/5] Rendering Annotated Video Overlay...")
            vp = result.calibration_profile.viewpoint if result.calibration_profile else None
            overlay_path = trial_out_dir / f"{stem}_annotated.mp4"
            render_annotated_video(
                video_path=result.video_path,
                output_path=overlay_path,
                landmarks_seq=result.landmarks_seq,
                timestamps=result.timestamps,
                seg_result=result.segmentation,
                viewpoint_name=vp.mode.value if vp else "unknown",
                omega=vp.omega if vp else 0.0,
                sts_attempts_override=result.kinematics.sts_rocking_attempts if result.kinematics else None,
                rocking_timestamps_override=result.kinematics.sts_rocking_timestamps if result.kinematics else None,
                tracking_valid=result.tracking_valid,
            )
            if verbose:
                print(f"       -> Saved overlay video: {overlay_path}")

        if save_csv:
            csv_path = trial_out_dir / f"{stem}_metrics.csv"
            export_trial_csv(metrics_dict, csv_path)
            if verbose:
                print(f"       -> Saved CSV metrics  : {csv_path}")

        if (save_csv or save_frame_data) and result.segmentation is not None and result.calibration_profile is not None:
            frame_csv_path = trial_out_dir / f"{stem}_frame_data.csv"
            export_frame_data_csv(
                landmarks_seq=result.landmarks_seq,
                timestamps=result.timestamps,
                segmentation=result.segmentation,
                profile=result.calibration_profile,
                fps=result.fps,
                output_path=frame_csv_path,
            )
            if verbose:
                print(f"       -> Saved Frame CSV    : {frame_csv_path}")

        if save_json:
            json_path = trial_out_dir / f"{stem}_metrics.json"
            export_trial_json(metrics_dict, json_path)
            if verbose:
                print(f"       -> Saved JSON metrics : {json_path}")

        if save_report:
            html_path = trial_out_dir / f"{stem}_report.html"
            export_clinical_summary_html(metrics_dict, html_path)
            if verbose:
                print(f"       -> Saved HTML report  : {html_path}")
