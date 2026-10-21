"""
tests.test_pipeline
===================
Unit tests for TUGPipeline configuration, trial result packaging, and report generation.
"""

from pathlib import Path
import numpy as np
import pytest

from movecheck.calibration.resting_buffer import CalibrationProfile
from movecheck.calibration.viewpoint_classifier import (
    ViewpointClassificationResult,
    ViewpointMode,
)
from movecheck.metrics.duration import DurationMetrics
from movecheck.metrics.kinematics import KinematicMetrics
from movecheck.pipeline import TUGPipeline, TUGTrialResult
from movecheck.segmentation.base_segmenter import (
    PhaseInterval,
    SegmentationResult,
    TUGPhase,
)
from movecheck.visualization.report_writer import (
    CLINICAL_DISCLAIMER,
    export_clinical_summary_html,
    export_frame_data_csv,
    export_trial_csv,
    export_trial_json,
)


@pytest.fixture
def sample_trial_result(tmp_path):
    video_path = tmp_path / "mock_trial.mp4"
    video_path.touch()

    phases = {
        TUGPhase.SIT_TO_STAND: PhaseInterval(TUGPhase.SIT_TO_STAND, 30, 60, 1.0, 2.0),
        TUGPhase.WALK_OUT: PhaseInterval(TUGPhase.WALK_OUT, 60, 120, 2.0, 4.0),
        TUGPhase.MID_TURN: PhaseInterval(TUGPhase.MID_TURN, 120, 160, 4.0, 5.3),
        TUGPhase.WALK_BACK: PhaseInterval(TUGPhase.WALK_BACK, 160, 220, 5.3, 7.3),
        TUGPhase.TURN_AND_SIT: PhaseInterval(TUGPhase.TURN_AND_SIT, 220, 260, 7.3, 8.6),
    }

    seg_res = SegmentationResult(
        t_start=1.0,
        t_end=8.6,
        total_duration=7.6,
        start_frame=30,
        end_frame=260,
        phases=phases,
    )

    profile = CalibrationProfile(
        baseline_torso_length=0.28,
        baseline_hip_y=0.58,
        hip_y_mad=0.008,
        baseline_trunk_angle=4.5,
        trunk_angle_mad=0.6,
        hip_start_threshold=0.55,
        trunk_start_threshold=9.0,
        viewpoint=ViewpointClassificationResult(
            mode=ViewpointMode.LATERAL,
            omega=0.45,
            r_shoulder=0.12,
            r_thigh=0.27,
        ),
    )

    durations = DurationMetrics(
        total_duration_sec=7.6,
        t_sit_to_stand_sec=1.0,
        t_walk_out_sec=2.0,
        t_mid_turn_sec=1.3,
        t_walk_in_sec=2.0,
        t_stand_to_sit_sec=1.3,
        pct_sit_to_stand=13.2,
        pct_walk_out=26.3,
        pct_mid_turn=17.1,
        pct_walk_in=26.3,
        pct_stand_to_sit=17.1,
        t_start_sec=1.0,
        t_end_sec=8.6,
        start_frame=30,
        end_frame=260,
    )

    kinematics = KinematicMetrics(
        walk_out_speed_mps=1.5,
        walk_in_speed_mps=1.45,
        speed_ratio=0.97,
        cadence_steps_per_min=105.0,
        turn_step_count=3,
        sts_rocking_attempts=0,
    )

    return TUGTrialResult(
        video_path=video_path,
        fps=30.0,
        total_frames=300,
        video_duration_sec=10.0,
        calibration_profile=profile,
        segmentation=seg_res,
        durations=durations,
        kinematics=kinematics,
        landmarks_seq=np.zeros((300, 33, 4)),
        timestamps=np.linspace(0, 10, 300),
    )


def test_pipeline_config_loading():
    pipeline = TUGPipeline(config_path="configs/default_config.yaml")
    assert pipeline.resting_window_frames == 30
    assert pipeline.omega_threshold == 1.0
    assert pipeline.start_debounce_frames == 6


def test_trial_result_exports(sample_trial_result, tmp_path):
    data = sample_trial_result.as_dict()
    assert "video_name" in data
    assert "total_duration_sec" in data
    assert "walk_out_speed_mps" in data
    assert "sts_rocking_attempts" in data

    # CSV export
    csv_file = tmp_path / "test_out.csv"
    export_trial_csv(data, csv_file)
    assert csv_file.is_file()

    # JSON export
    json_file = tmp_path / "test_out.json"
    export_trial_json(data, json_file)
    assert json_file.is_file()

    # HTML Report export
    html_file = tmp_path / "test_out.html"
    export_clinical_summary_html(data, html_file)
    assert html_file.is_file()

    # Frame data telemetry export
    frame_csv_file = tmp_path / "test_frames.csv"
    export_frame_data_csv(
        landmarks_seq=sample_trial_result.landmarks_seq,
        timestamps=sample_trial_result.timestamps,
        segmentation=sample_trial_result.segmentation,
        profile=sample_trial_result.calibration_profile,
        fps=sample_trial_result.fps,
        output_path=frame_csv_file,
    )
    assert frame_csv_file.is_file()

    # Verify disclaimer is present
    summary_text = sample_trial_result.summary()
    assert CLINICAL_DISCLAIMER in summary_text


def test_pipeline_trial_folder_creation(tmp_path, sample_trial_result):
    video_stem = sample_trial_result.video_path.stem
    output_dir = tmp_path / "outputs"
    video_folder = output_dir / video_stem
    video_folder.mkdir(parents=True, exist_ok=True)

    data = sample_trial_result.as_dict()
    export_trial_csv(data, video_folder / f"{video_stem}_metrics.csv")
    export_trial_json(data, video_folder / f"{video_stem}_metrics.json")
    export_clinical_summary_html(data, video_folder / f"{video_stem}_report.html")

    assert video_folder.is_dir()
    assert (video_folder / f"{video_stem}_metrics.csv").is_file()
    assert (video_folder / f"{video_stem}_metrics.json").is_file()
    assert (video_folder / f"{video_stem}_report.html").is_file()
