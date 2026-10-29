"""
movecheck.pipeline
==================
End-to-end processing pipeline orchestrating video decoding, pose extraction,
resting calibration, viewpoint classification, kinematic segmentation,
and clinical metrics extraction.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union
import numpy as np
import yaml

from movecheck.calibration.resting_buffer import CalibrationProfile, RestingBuffer
from movecheck.calibration.viewpoint_classifier import ViewpointClassifier, ViewpointMode
from movecheck.capture.video_reader import VideoReader
from movecheck.metrics.duration import DurationMetrics, compute_duration_metrics
from movecheck.metrics.kinematics import KinematicMetrics, compute_kinematics
from movecheck.pose.pose_tracker import PoseTracker
from movecheck.segmentation.base_segmenter import SegmentationResult, TUGPhase
from movecheck.segmentation.corridor_segmenter import CorridorSegmenter
from movecheck.segmentation.lateral_segmenter import LateralSegmenter
from movecheck.visualization.overlay import render_annotated_video
from movecheck.visualization.report_writer import (
    CLINICAL_DISCLAIMER,
    export_clinical_summary_html,
    export_frame_data_csv,
    export_trial_csv,
    export_trial_json,
    generate_clinical_summary_text,
)


@dataclass(frozen=True)
class TUGTrialResult:
    """Complete output artifact container for a processed TUG video trial."""

    video_path: Path
    fps: float
    total_frames: int
    video_duration_sec: float
    calibration_profile: CalibrationProfile
    segmentation: SegmentationResult
    durations: DurationMetrics
    kinematics: KinematicMetrics
    landmarks_seq: np.ndarray
    timestamps: np.ndarray

    def as_dict(self) -> Dict[str, Any]:
        """Combines all trial parameters and metrics into a unified dictionary."""
        vp = self.calibration_profile.viewpoint
        data: Dict[str, Any] = {
            "video_name": self.video_path.name,
            "video_path": str(self.video_path),
            "fps": round(self.fps, 2),
            "total_frames": self.total_frames,
            "video_duration_sec": round(self.video_duration_sec, 2),
            "viewpoint_mode": vp.mode.value,
            "viewpoint_omega": round(vp.omega, 3),
            "r_shoulder": round(vp.r_shoulder, 3),
            "r_thigh": round(vp.r_thigh, 3),
            "baseline_torso_length": round(self.calibration_profile.baseline_torso_length, 4),
            "baseline_hip_y": round(self.calibration_profile.baseline_hip_y, 4),
            "baseline_trunk_angle_deg": round(self.calibration_profile.baseline_trunk_angle, 2),
            "aborted_or_assisted": self.segmentation.aborted_or_assisted,
            "abort_reason": self.segmentation.abort_reason or "",
        }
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
        self.filter_cutoff_hz = 1.2
        self.start_k_mad = 3.0
        self.start_debounce_frames = 6
        self.end_debounce_frames = 15
        self.standard_track_length_m = 3.0

        if self.config_path and self.config_path.is_file():
            self._load_config(self.config_path)

    def _load_config(self, config_file: Path) -> None:
        """Parses parameter overrides from YAML configuration."""
        with open(config_file, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        calib = cfg.get("calibration", {})
        self.resting_window_frames = calib.get("resting_window_frames", self.resting_window_frames)
        self.omega_threshold = calib.get("omega_threshold", self.omega_threshold)

        filt = cfg.get("filter", {})
        self.filter_cutoff_hz = filt.get("lowpass_cutoff_hz", self.filter_cutoff_hz)

        seg = cfg.get("segmentation", {})
        self.start_k_mad = seg.get("start_k_mad", self.start_k_mad)
        self.start_debounce_frames = seg.get("start_debounce_frames", self.start_debounce_frames)
        self.end_debounce_frames = seg.get("end_debounce_frames", self.end_debounce_frames)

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
    ) -> TUGTrialResult:
        """
        Executes end-to-end TUG processing on an input video file.

        Args:
            video_path: Path to target .mp4 video file.
            save_overlay: If True, writes annotated video with skeleton and HUD timer.
            save_csv: If True, exports flat metrics CSV.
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
        tracker = PoseTracker(model_path=self.model_path)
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

        if verbose:
            print(f" [1/5] Extracting MediaPipe landmarks ({reader.fps:.1f} FPS, {reader.total_frames} frames)...")

        with reader, tracker:
            for frame_idx, t_sec, frame in reader.read_frames():
                landmarks = tracker.extract_landmarks(frame)
                all_landmarks.append(landmarks)
                timestamps.append(t_sec)

                if not buffer.is_full:
                    buffer.add_frame(landmarks)
                    if buffer.is_full and calibration_profile is None:
                        calibration_profile = buffer.compute_profile()

        landmarks_arr = np.array(all_landmarks)
        timestamps_arr = np.array(timestamps)

        if calibration_profile is None:
            raise RuntimeError(
                f"Video too short: Contains {len(all_landmarks)} frames, "
                f"need at least {self.resting_window_frames} for State 0 calibration."
            )

        vp = calibration_profile.viewpoint
        if verbose:
            print(f" [2/5] Viewpoint Classified: {vp.mode.value.upper()} (Omega = {vp.omega:.2f})")

        # 2. State-Machine Segmentation
        if verbose:
            print(f" [3/5] Executing {vp.mode.value.title()} FT-FSM State Machine...")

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
        )

        # 4. Optional Exports (each video has its own folder)
        if output_dir and (save_overlay or save_csv or save_frame_data or save_json or save_report):
            stem = video_file.stem
            trial_out_dir = Path(output_dir) / stem
            trial_out_dir.mkdir(parents=True, exist_ok=True)
            metrics_dict = result.as_dict()

            if save_overlay:
                if verbose:
                    print(" [5/5] Rendering Annotated Video Overlay...")
                overlay_path = trial_out_dir / f"{stem}_annotated.mp4"
                render_annotated_video(
                    video_path=video_file,
                    output_path=overlay_path,
                    landmarks_seq=landmarks_arr,
                    timestamps=timestamps_arr,
                    seg_result=seg_result,
                    viewpoint_name=vp.mode.value,
                    omega=vp.omega,
                )
                if verbose:
                    print(f"       -> Saved overlay video: {overlay_path}")

            if save_csv:
                csv_path = trial_out_dir / f"{stem}_metrics.csv"
                export_trial_csv(metrics_dict, csv_path)
                if verbose:
                    print(f"       -> Saved CSV metrics  : {csv_path}")

            if save_csv or save_frame_data:
                frame_csv_path = trial_out_dir / f"{stem}_frame_data.csv"
                export_frame_data_csv(
                    landmarks_seq=landmarks_arr,
                    timestamps=timestamps_arr,
                    segmentation=seg_result,
                    profile=calibration_profile,
                    fps=reader.fps,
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

        if verbose:
            print("\n" + result.summary() + "\n")

        return result
