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
from movecheck.pipeline import TrackingQualityError, TUGPipeline, TUGTrialResult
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
    assert pipeline.oblique_omega_min == 0.5
    assert pipeline.oblique_omega_max == 2.0
    assert pipeline.lateral_x_span_threshold == 0.50
    assert pipeline.start_debounce_frames == 6
    assert pipeline.pose_running_mode == "auto"
    assert pipeline.min_detection_confidence == 0.50
    assert pipeline.min_tracking_confidence == 0.50
    assert pipeline.fallback_dropout_threshold == 0.03
    assert pipeline.max_invalid_frame_rate == 0.05
    assert pipeline.max_burst_invalid_fraction == 0.50
    assert pipeline.max_valid_trunk_angle_deg == 95.0
    assert pipeline.enhance_pose_contrast == "auto"
    assert pipeline.auto_fallback_vis_threshold == 0.50
    assert pipeline.clahe_clip_limit == 2.5
    assert pipeline.clahe_tile_grid_size == (8, 8)
    assert pipeline.sharpen_weight == 0.35
    assert pipeline.blur_kernel_size == (5, 5)
    assert pipeline.blur_sigma == 1.0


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


def test_pipeline_auto_escalates_only_on_high_dropouts(tmp_path, sample_trial_result, monkeypatch):
    """Verify IMAGE mode is used once on clean videos and escalates to VIDEO only when dropouts > threshold."""
    import movecheck.pipeline as pipeline_mod

    dummy_video = tmp_path / "dummy.mp4"
    dummy_video.touch()

    class DummyReader:
        fps = 30.0
        total_frames = 100
        duration_sec = 100.0 / 30.0

        def __init__(self, _path):
            pass

        def close(self):
            pass

    class DummySegmenter:
        def __init__(self, **_kwargs):
            pass

        def segment(self, _lms, _ts):
            return sample_trial_result.segmentation

    monkeypatch.setattr(pipeline_mod, "VideoReader", DummyReader)
    monkeypatch.setattr(pipeline_mod, "CorridorSegmenter", DummySegmenter)
    monkeypatch.setattr(pipeline_mod, "LateralSegmenter", DummySegmenter)
    monkeypatch.setattr(pipeline_mod, "compute_duration_metrics", lambda _seg: sample_trial_result.durations)
    monkeypatch.setattr(pipeline_mod, "compute_kinematics", lambda **_kw: sample_trial_result.kinematics)

    pipeline = TUGPipeline(config_path="configs/default_config.yaml")
    lms_clean = np.zeros((100, 33, 4), dtype=np.float32)
    lms_video = np.ones((100, 33, 4), dtype=np.float32)
    ts = np.linspace(0.0, 100.0 / 30.0, 100)
    profile = sample_trial_result.calibration_profile

    # Case 1: Clean video (0% dropouts) -> runs IMAGE pass only, never escalates
    modes_called = []

    def mock_extract_clean(_reader, running_mode):
        modes_called.append(running_mode)
        return lms_clean, ts, profile, 0

    monkeypatch.setattr(pipeline, "_extract_pose_sequence", mock_extract_clean)
    res_clean = pipeline.process_video(dummy_video, verbose=False)
    assert modes_called == ["image"]
    assert np.allclose(res_clean.landmarks_seq, lms_clean)

    # Case 2: Loose clothing video (16% dropouts > 5%) -> escalates to VIDEO pass and adopts lower NaNs
    modes_called.clear()

    def mock_extract_dropouts(_reader, running_mode):
        modes_called.append(running_mode)
        if running_mode == "image":
            return lms_clean, ts, profile, 16  # 16% NaNs
        return lms_video, ts, profile, 1  # 1% NaNs after VIDEO tracking

    monkeypatch.setattr(pipeline, "_extract_pose_sequence", mock_extract_dropouts)
    res_rescued = pipeline.process_video(dummy_video, verbose=False)
    assert modes_called == ["image", "video"]
    assert np.allclose(res_rescued.landmarks_seq, lms_video)


def _make_upright_landmarks(n_frames: int = 300) -> np.ndarray:
    """Builds upright synthetic MediaPipe pose frames inside valid frame bounds."""
    lms = np.zeros((n_frames, 33, 4), dtype=np.float32)
    lms[:, [11, 12], 0] = 0.50
    lms[:, [11, 12], 1] = 0.35
    lms[:, [23, 24], 0] = 0.50
    lms[:, [23, 24], 1] = 0.60
    lms[:, :, 3] = 0.99
    return lms


def test_tracking_validity_gate_accepts_minor_noise():
    pipeline = TUGPipeline(config_path="configs/default_config.yaml")
    lms = _make_upright_landmarks(300)
    # 6 scattered NaNs (2.0% total, max 1 per 30-frame window) -> should pass
    for idx in (10, 60, 110, 160, 210, 260):
        lms[idx] = np.nan

    pipeline._validate_pose_sequence(lms, fps=30.0)


def test_tracking_validity_gate_rejects_high_invalid_rate():
    pipeline = TUGPipeline(config_path="configs/default_config.yaml")
    lms = _make_upright_landmarks(300)

    # Spread >5% corrupted frames across NaNs, off-screen hips, and upside-down trunk inversions
    for idx in range(0, 180, 15):  # 12 frames = 4.0% NaNs
        lms[idx] = np.nan
    for idx in range(5, 80, 15):  # 5 frames = inverted torso (shoulders below hips -> 180 deg)
        lms[idx, [11, 12], 1] = 0.75
        lms[idx, [23, 24], 1] = 0.45
    lms[250, [23, 24], 1] = 1.44  # 1 frame off-screen hip (> 1.02)

    with pytest.raises(TrackingQualityError, match="System not valid") as exc_info:
        pipeline._validate_pose_sequence(lms, fps=30.0)

    msg = str(exc_info.value)
    assert "dropouts=12" in msg
    assert "off_screen_hips=1" in msg
    assert "inverted_trunk=5" in msg


def test_tracking_validity_gate_rejects_dense_burst():
    pipeline = TUGPipeline(config_path="configs/default_config.yaml")
    lms = _make_upright_landmarks(600)

    # Only 16/600 = 2.7% total invalid frames (< 5%), but 16/30 = 53.3% (>= 50%) within one 1s window
    lms[200:216] = np.nan

    with pytest.raises(TrackingQualityError, match="peak 1s burst=16/30"):
        pipeline._validate_pose_sequence(lms, fps=30.0)


def test_process_video_writes_tracking_result_for_valid_and_invalid_videos(
    tmp_path, sample_trial_result, monkeypatch
):
    """Both valid and invalid videos save tracking status to CSV, JSON, and HTML outputs."""
    import json
    import pandas as pd
    import movecheck.pipeline as pipeline_mod

    class DummyReader:
        fps = 30.0
        total_frames = 300
        duration_sec = 10.0

        def __init__(self, _path):
            pass

        def close(self):
            pass

    class DummySegmenter:
        def __init__(self, **_kwargs):
            pass

        def segment(self, _lms, _ts):
            return sample_trial_result.segmentation

    monkeypatch.setattr(pipeline_mod, "VideoReader", DummyReader)
    monkeypatch.setattr(pipeline_mod, "CorridorSegmenter", DummySegmenter)
    monkeypatch.setattr(pipeline_mod, "LateralSegmenter", DummySegmenter)
    monkeypatch.setattr(pipeline_mod, "compute_duration_metrics", lambda _seg: sample_trial_result.durations)
    monkeypatch.setattr(pipeline_mod, "compute_kinematics", lambda **_kw: sample_trial_result.kinematics)

    pipeline = TUGPipeline(config_path="configs/default_config.yaml")
    ts = np.linspace(0.0, 10.0, 300)
    profile = sample_trial_result.calibration_profile
    out_dir = tmp_path / "outputs"

    # 1) Valid trial saves VALID status alongside clinical metrics
    valid_vid = tmp_path / "valid_trial.mp4"
    valid_vid.touch()
    lms_ok = _make_upright_landmarks(300)
    monkeypatch.setattr(pipeline, "_extract_pose_sequence", lambda _r, running_mode: (lms_ok, ts, profile, 0))
    res_ok = pipeline.process_video(
        valid_vid, save_csv=True, save_json=True, save_report=True, output_dir=out_dir, verbose=False
    )
    assert res_ok.tracking_valid is True
    assert "Tracking Quality : VALID" in res_ok.summary()
    ok_json = json.loads((out_dir / "valid_trial" / "valid_trial_metrics.json").read_text(encoding="utf-8"))
    assert ok_json["tracking_valid"] is True
    assert ok_json["tracking_status"] == "VALID"
    assert "Tracking:" in (out_dir / "valid_trial" / "valid_trial_report.html").read_text(encoding="utf-8")

    # 2) Invalid trial saves INVALID status and withholds clinical metrics
    bad_vid = tmp_path / "bad_trial.mp4"
    bad_vid.touch()
    lms_bad = _make_upright_landmarks(300)
    lms_bad[100:122] = np.nan
    monkeypatch.setattr(pipeline, "_extract_pose_sequence", lambda _r, running_mode: (lms_bad, ts, profile, 22))
    res_bad = pipeline.process_video(
        bad_vid, save_csv=True, save_json=True, save_report=True, output_dir=out_dir, verbose=False
    )
    assert res_bad.tracking_valid is False
    assert "SYSTEM NOT VALID FOR THIS VIDEO" in res_bad.summary()

    bad_json = json.loads((out_dir / "bad_trial" / "bad_trial_metrics.json").read_text(encoding="utf-8"))
    assert bad_json["tracking_valid"] is False
    assert bad_json["tracking_status"] == "INVALID"
    assert bad_json["total_duration_sec"] is None
    assert "System not valid" in bad_json["error"]

    bad_csv = pd.read_csv(out_dir / "bad_trial" / "bad_trial_metrics.csv")
    assert bad_csv.loc[0, "tracking_status"] == "INVALID"
    assert pd.isna(bad_csv.loc[0, "total_duration_sec"])

    bad_html = (out_dir / "bad_trial" / "bad_trial_report.html").read_text(encoding="utf-8")
    assert "SYSTEM NOT VALID FOR THIS VIDEO" in bad_html


def test_invalid_video_renders_overlay_with_invalid_hud(
    tmp_path, sample_trial_result, monkeypatch
):
    """Invalid videos still invoke render_annotated_video with tracking_valid=False when save_overlay=True."""
    import movecheck.pipeline as pipeline_mod
    from movecheck.visualization.overlay import annotate_frame

    class DummyReader:
        fps = 30.0
        total_frames = 300
        duration_sec = 10.0

        def __init__(self, _path):
            pass

        def close(self):
            pass

    called = {}

    def mock_render(**kwargs):
        called.update(kwargs)
        Path(kwargs["output_path"]).parent.mkdir(parents=True, exist_ok=True)
        Path(kwargs["output_path"]).touch()
        return Path(kwargs["output_path"])

    monkeypatch.setattr(pipeline_mod, "VideoReader", DummyReader)
    monkeypatch.setattr(pipeline_mod, "render_annotated_video", mock_render)

    pipeline = TUGPipeline(config_path="configs/default_config.yaml")
    ts = np.linspace(0.0, 10.0, 300)
    lms_bad = _make_upright_landmarks(300)
    lms_bad[100:122] = np.nan
    bad_vid = tmp_path / "invalid_overlay.mp4"
    bad_vid.touch()

    monkeypatch.setattr(
        pipeline,
        "_extract_pose_sequence",
        lambda _r, running_mode: (lms_bad, ts, sample_trial_result.calibration_profile, 22),
    )

    out_dir = tmp_path / "outputs"
    res = pipeline.process_video(bad_vid, save_overlay=True, output_dir=out_dir, verbose=False)
    assert res.tracking_valid is False
    assert called["tracking_valid"] is False
    assert called["seg_result"] is None
    assert (out_dir / "invalid_overlay" / "invalid_overlay_annotated.mp4").is_file()

    # Smoke-check annotate_frame directly on a blank BGR frame with invalid HUD
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    rendered = annotate_frame(
        frame=blank,
        frame_idx=10,
        t_sec=0.33,
        landmarks=lms_bad[0],
        seg_result=None,
        viewpoint_name="corridor",
        omega=12.0,
        tracking_valid=False,
    )
    assert rendered.shape == blank.shape
    assert rendered.sum() > 0
