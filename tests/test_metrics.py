"""
tests.test_metrics
==================
Unit tests for duration and kinematic mobility metric extraction.
"""

import numpy as np
import pytest

from movecheck.calibration.resting_buffer import CalibrationProfile
from movecheck.calibration.viewpoint_classifier import (
    ViewpointClassificationResult,
    ViewpointMode,
)
from movecheck.metrics.duration import (
    DurationMetrics,
    compute_duration_metrics,
)
from movecheck.metrics.kinematics import (
    KinematicMetrics,
    KinematicsExtractor,
    compute_kinematics,
)
from movecheck.pose.pose_tracker import LandmarkIndex
from movecheck.segmentation.base_segmenter import (
    PhaseInterval,
    SegmentationResult,
    TUGPhase,
)


@pytest.fixture
def mock_segmentation_result():
    phases = {
        TUGPhase.SIT_TO_STAND: PhaseInterval(
            phase=TUGPhase.SIT_TO_STAND,
            start_frame=30,
            end_frame=60,
            start_time=1.0,
            end_time=2.0,
        ),
        TUGPhase.WALK_OUT: PhaseInterval(
            phase=TUGPhase.WALK_OUT,
            start_frame=60,
            end_frame=120,
            start_time=2.0,
            end_time=4.0,
        ),
        TUGPhase.MID_TURN: PhaseInterval(
            phase=TUGPhase.MID_TURN,
            start_frame=120,
            end_frame=165,
            start_time=4.0,
            end_time=5.5,
        ),
        TUGPhase.WALK_BACK: PhaseInterval(
            phase=TUGPhase.WALK_BACK,
            start_frame=165,
            end_frame=225,
            start_time=5.5,
            end_time=7.5,
        ),
        TUGPhase.TURN_AND_SIT: PhaseInterval(
            phase=TUGPhase.TURN_AND_SIT,
            start_frame=225,
            end_frame=270,
            start_time=7.5,
            end_time=9.0,
        ),
    }
    return SegmentationResult(
        t_start=1.0,
        t_end=9.0,
        total_duration=8.0,
        start_frame=30,
        end_frame=270,
        phases=phases,
    )


@pytest.fixture
def mock_profile():
    return CalibrationProfile(
        baseline_torso_length=0.25,
        baseline_hip_y=0.60,
        hip_y_mad=0.01,
        baseline_trunk_angle=5.0,
        trunk_angle_mad=0.5,
        hip_start_threshold=0.55,
        trunk_start_threshold=10.0,
        viewpoint=ViewpointClassificationResult(
            mode=ViewpointMode.CORRIDOR,
            omega=5.0,
            r_shoulder=0.25,
            r_thigh=0.05,
        ),
    )


def test_duration_metrics_computation(mock_segmentation_result):
    metrics = compute_duration_metrics(mock_segmentation_result)

    assert isinstance(metrics, DurationMetrics)
    assert metrics.total_duration_sec == pytest.approx(8.0, abs=1e-3)
    assert metrics.t_sit_to_stand_sec == pytest.approx(1.0, abs=1e-3)
    assert metrics.t_walk_out_sec == pytest.approx(2.0, abs=1e-3)
    assert metrics.t_mid_turn_sec == pytest.approx(1.5, abs=1e-3)
    assert metrics.t_walk_in_sec == pytest.approx(2.0, abs=1e-3)
    assert metrics.t_stand_to_sit_sec == pytest.approx(1.5, abs=1e-3)

    # Verify percentage breakdown sums to 100%
    total_pct = (
        metrics.pct_sit_to_stand
        + metrics.pct_walk_out
        + metrics.pct_mid_turn
        + metrics.pct_walk_in
        + metrics.pct_stand_to_sit
    )
    assert total_pct == pytest.approx(100.0, abs=0.5)

    # Test dictionary export
    metric_dict = metrics.as_dict()
    assert "total_duration_sec" in metric_dict
    assert "pct_walk_out" in metric_dict
    assert len(metrics.summary()) > 20


def test_kinematics_extraction_flow(mock_profile, mock_segmentation_result):
    n_frames = 300
    fps = 30.0
    timestamps = np.arange(n_frames) / fps
    landmarks = np.zeros((n_frames, 33, 4), dtype=np.float32)

    # Populate baseline seated landmarks
    landmarks[:, LandmarkIndex.LEFT_SHOULDER] = [0.40, 0.35, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_SHOULDER] = [0.60, 0.35, 0.0, 1.0]
    landmarks[:, LandmarkIndex.LEFT_HIP] = [0.45, 0.60, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_HIP] = [0.55, 0.60, 0.0, 1.0]
    landmarks[:, LandmarkIndex.LEFT_HEEL] = [0.45, 0.90, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_HEEL] = [0.55, 0.90, 0.0, 1.0]

    # Forward trunk lean during sit-to-stand (frames 30 to 50)
    for f in range(30, 50):
        landmarks[f, LandmarkIndex.LEFT_SHOULDER, 0] += 0.15
        landmarks[f, LandmarkIndex.RIGHT_SHOULDER, 0] += 0.15

    # Simulate steps during walking (heel oscillations)
    for f in range(60, 120):
        landmarks[f, LandmarkIndex.LEFT_HEEL, 1] += 0.05 * np.sin(f * 0.5)
        landmarks[f, LandmarkIndex.RIGHT_HEEL, 1] += 0.05 * np.cos(f * 0.5)

    kinematics = compute_kinematics(
        landmarks_seq=landmarks,
        timestamps=timestamps,
        segmentation=mock_segmentation_result,
        profile=mock_profile,
        fps=fps,
        standard_track_length_m=3.0,
    )

    assert isinstance(kinematics, KinematicMetrics)
    assert kinematics.walk_out_speed_mps > 0.0
    assert kinematics.walk_in_speed_mps > 0.0
    assert kinematics.speed_ratio > 0.0
    assert kinematics.turn_step_count >= 1
    assert kinematics.cadence_steps_per_min >= 0.0

    # Verify dictionary export
    k_dict = kinematics.as_dict()
    assert "walk_out_speed_mps" in k_dict
    assert "turn_step_count" in k_dict
    assert "cadence_steps_per_min" in k_dict
    for removed_key in (
        "turn_peak_angular_velocity_deg_s",
        "stand_to_sit_descent_velocity_mps",
    ):
        assert removed_key not in k_dict
    assert len(kinematics.summary()) > 30


def test_kinematics_rocking_attempts_detection(mock_profile, mock_segmentation_result):
    n_frames = 300
    fps = 30.0
    timestamps = np.arange(n_frames) / fps
    landmarks = np.zeros((n_frames, 33, 4), dtype=np.float32)

    landmarks[:, LandmarkIndex.LEFT_SHOULDER] = [0.40, 0.35, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_SHOULDER] = [0.60, 0.35, 0.0, 1.0]
    landmarks[:, LandmarkIndex.LEFT_HIP] = [0.45, 0.60, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_HIP] = [0.55, 0.60, 0.0, 1.0]

    # Inject a rocking oscillation before frame 30 (rises then drops back)
    # Frame 15 to 25: hip rises (Y decreases from 0.60 to 0.52 and returns)
    for f in range(15, 25):
        rise_amount = 0.08 * np.sin((f - 15) / 10.0 * np.pi)
        landmarks[f, LandmarkIndex.LEFT_HIP, 1] -= rise_amount
        landmarks[f, LandmarkIndex.RIGHT_HIP, 1] -= rise_amount

    kinematics = compute_kinematics(
        landmarks_seq=landmarks,
        timestamps=timestamps,
        segmentation=mock_segmentation_result,
        profile=mock_profile,
        fps=fps,
    )

    # Should detect at least 1 incomplete rocking attempt with aligned timestamp
    assert kinematics.sts_rocking_attempts >= 1
    assert len(kinematics.sts_rocking_timestamps) == kinematics.sts_rocking_attempts


def test_overlay_hud_displays_kinematics_rocking_override(mock_segmentation_result):
    """Verify annotate_frame uses kinematics rocking overrides when FSM count is 0."""
    from movecheck.visualization.overlay import annotate_frame

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    landmarks = np.full((33, 4), np.nan, dtype=np.float32)

    annotated = annotate_frame(
        frame=frame,
        frame_idx=45,
        t_sec=1.5,
        landmarks=landmarks,
        seg_result=mock_segmentation_result,  # sts_attempts=0, rocking_timestamps=[]
        viewpoint_name="corridor",
        omega=15.0,
        sts_attempts_override=1,
        rocking_timestamps_override=(0.65,),
    )
    assert annotated.shape == frame.shape
    assert annotated.dtype == np.uint8
    # Orange badge pixel check at Row 2 badge region (x=25, y=67 -> BGR (0, 165, 255))
    badge_pixel = annotated[67, 25]
    assert badge_pixel[2] > 200 and badge_pixel[1] > 100 and badge_pixel[0] < 30


def test_cadence_computation(mock_profile, mock_segmentation_result):
    n_frames = 300
    fps = 30.0
    timestamps = np.arange(n_frames) / fps
    landmarks = np.zeros((n_frames, 33, 4), dtype=np.float32)

    landmarks[:, LandmarkIndex.LEFT_SHOULDER] = [0.40, 0.35, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_SHOULDER] = [0.60, 0.35, 0.0, 1.0]
    landmarks[:, LandmarkIndex.LEFT_HIP] = [0.45, 0.60, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_HIP] = [0.55, 0.60, 0.0, 1.0]

    # Inject periodic foot swings (e.g., ~0.8 Hz per foot, ~1.6 steps/sec) during ambulation (frames 60 to 240)
    for f in range(60, 240):
        # Alternate feet
        landmarks[f, LandmarkIndex.LEFT_HEEL, 0] = 0.45 + 0.05 * np.sin(2.0 * np.pi * 0.8 * (f / fps))
        landmarks[f, LandmarkIndex.LEFT_FOOT_INDEX, 0] = 0.45 + 0.05 * np.sin(2.0 * np.pi * 0.8 * (f / fps))
        landmarks[f, LandmarkIndex.RIGHT_HEEL, 0] = 0.55 + 0.05 * np.cos(2.0 * np.pi * 0.8 * (f / fps))
        landmarks[f, LandmarkIndex.RIGHT_FOOT_INDEX, 0] = 0.55 + 0.05 * np.cos(2.0 * np.pi * 0.8 * (f / fps))

    kinematics = compute_kinematics(
        landmarks_seq=landmarks,
        timestamps=timestamps,
        segmentation=mock_segmentation_result,
        profile=mock_profile,
        fps=fps,
    )

    assert kinematics.cadence_steps_per_min > 0.0
    # For a simulated ~1.5 Hz swing, cadence should be in a plausible clinical range (e.g. 30 to 180 spm)
    assert 20.0 <= kinematics.cadence_steps_per_min <= 200.0


def test_3tier_step_confidence_system(mock_profile, mock_segmentation_result):
    from movecheck.metrics.kinematics import StepConfidenceTier, TrackingOcclusionError

    n_frames = 300
    fps = 30.0
    timestamps = np.arange(n_frames) / fps

    # Case A: Tier 1 (High Confidence - Feet clearly visible and in frame)
    landmarks_tier1 = np.zeros((n_frames, 33, 4), dtype=np.float32)
    landmarks_tier1[:, LandmarkIndex.LEFT_SHOULDER] = [0.40, 0.35, 0.0, 1.0]
    landmarks_tier1[:, LandmarkIndex.RIGHT_SHOULDER] = [0.60, 0.35, 0.0, 1.0]
    landmarks_tier1[:, LandmarkIndex.LEFT_HIP] = [0.45, 0.60, 0.0, 1.0]
    landmarks_tier1[:, LandmarkIndex.RIGHT_HIP] = [0.55, 0.60, 0.0, 1.0]
    landmarks_tier1[:, LandmarkIndex.LEFT_HEEL] = [0.45, 0.85, 0.0, 1.0]
    landmarks_tier1[:, LandmarkIndex.RIGHT_HEEL] = [0.55, 0.85, 0.0, 1.0]

    kin_t1 = compute_kinematics(
        landmarks_seq=landmarks_tier1,
        timestamps=timestamps,
        segmentation=mock_segmentation_result,
        profile=mock_profile,
        fps=fps,
    )
    assert kin_t1.turn_step_confidence == StepConfidenceTier.TIER_1_HIGH.value
    assert kin_t1.turn_step_tracking_joint == "heel_toe"

    # Case B: Tier 2 (Moderate Confidence - Feet clipped Y=0.96, Ankle safe Y=0.90)
    landmarks_tier2 = landmarks_tier1.copy()
    landmarks_tier2[:, LandmarkIndex.LEFT_HEEL] = [0.45, 0.96, 0.0, 0.40]  # clipped
    landmarks_tier2[:, LandmarkIndex.RIGHT_HEEL] = [0.55, 0.96, 0.0, 0.40]  # clipped
    landmarks_tier2[:, LandmarkIndex.LEFT_ANKLE] = [0.45, 0.88, 0.0, 0.90]  # safe
    landmarks_tier2[:, LandmarkIndex.RIGHT_ANKLE] = [0.55, 0.88, 0.0, 0.90]  # safe

    kin_t2 = compute_kinematics(
        landmarks_seq=landmarks_tier2,
        timestamps=timestamps,
        segmentation=mock_segmentation_result,
        profile=mock_profile,
        fps=fps,
    )
    assert kin_t2.turn_step_confidence == StepConfidenceTier.TIER_2_MODERATE.value
    assert "ankle" in kin_t2.turn_step_tracking_joint

    # Case C: Tier 3 (Unreliable - Lower body fully occluded / out of frame)
    landmarks_tier3 = landmarks_tier1.copy()
    # Knees, ankles, heels all clipped or low visibility
    for idx in (
        LandmarkIndex.LEFT_HEEL,
        LandmarkIndex.RIGHT_HEEL,
        LandmarkIndex.LEFT_ANKLE,
        LandmarkIndex.RIGHT_ANKLE,
        LandmarkIndex.LEFT_KNEE,
        LandmarkIndex.RIGHT_KNEE,
    ):
        landmarks_tier3[:, idx] = [0.50, 0.99, 0.0, 0.10]

    # In resilient mode, flags Tier 3 without raising
    kin_t3 = compute_kinematics(
        landmarks_seq=landmarks_tier3,
        timestamps=timestamps,
        segmentation=mock_segmentation_result,
        profile=mock_profile,
        fps=fps,
        raise_on_unreliable_step_tracking=False,
    )
    assert kin_t3.turn_step_confidence == StepConfidenceTier.TIER_3_UNRELIABLE.value

    # In strict mode, raises TrackingOcclusionError
    with pytest.raises(TrackingOcclusionError):
        compute_kinematics(
            landmarks_seq=landmarks_tier3,
            timestamps=timestamps,
            segmentation=mock_segmentation_result,
            profile=mock_profile,
            fps=fps,
            raise_on_unreliable_step_tracking=True,
        )


def test_corridor_cadence_per_frame_torso_norm_and_stride_spacing(mock_profile):
    """Verify far-field small steps are detected and same-leg jitter double-peaks are rejected."""
    fps = 30.0
    n_frames = 360
    timestamps = np.arange(n_frames) / fps
    landmarks = np.zeros((n_frames, 33, 4), dtype=np.float32)

    # Simulate Corridor perspective shrink: torso shrinks from 0.24 (near) to 0.07 (far)
    phases = {
        TUGPhase.SIT_TO_STAND: PhaseInterval(TUGPhase.SIT_TO_STAND, 10, 30, 10 / fps, 30 / fps),
        TUGPhase.WALK_OUT: PhaseInterval(TUGPhase.WALK_OUT, 30, 180, 30 / fps, 180 / fps),
        TUGPhase.MID_TURN: PhaseInterval(TUGPhase.MID_TURN, 180, 210, 180 / fps, 210 / fps),
        TUGPhase.WALK_BACK: PhaseInterval(TUGPhase.WALK_BACK, 210, 330, 210 / fps, 330 / fps),
        TUGPhase.TURN_AND_SIT: PhaseInterval(TUGPhase.TURN_AND_SIT, 330, 350, 330 / fps, 350 / fps),
    }
    seg = SegmentationResult(
        t_start=10 / fps,
        t_end=350 / fps,
        total_duration=340 / fps,
        start_frame=10,
        end_frame=350,
        phases=phases,
    )

    for f in range(n_frames):
        # Shrink smoothly from 0.24 down to 0.07 over frames 30..180, then back up 210..330
        if f < 30:
            torso = 0.24
        elif f < 180:
            torso = 0.24 - 0.17 * ((f - 30) / 150.0)
        elif f < 210:
            torso = 0.07
        elif f < 330:
            torso = 0.07 + 0.17 * ((f - 210) / 120.0)
        else:
            torso = 0.24

        landmarks[f, LandmarkIndex.LEFT_SHOULDER] = [0.45, 0.50 - torso, 0.0, 1.0]
        landmarks[f, LandmarkIndex.RIGHT_SHOULDER] = [0.55, 0.50 - torso, 0.0, 1.0]
        landmarks[f, LandmarkIndex.LEFT_HIP] = [0.47, 0.50, 0.0, 1.0]
        landmarks[f, LandmarkIndex.RIGHT_HIP] = [0.53, 0.50, 0.0, 1.0]

        # True steps scaled linearly with torso(f): ~0.9 Hz stride per leg (~108 SPM alternating)
        step_amp = 0.10 * torso
        l_swing = step_amp * np.sin(2.0 * np.pi * 0.9 * (f / fps))
        r_swing = step_amp * np.sin(2.0 * np.pi * 0.9 * (f / fps) + np.pi)
        landmarks[f, LandmarkIndex.LEFT_HEEL] = [0.47, 0.50 + torso + l_swing, 0.0, 1.0]
        landmarks[f, LandmarkIndex.LEFT_FOOT_INDEX] = [0.47, 0.50 + torso + l_swing, 0.0, 1.0]
        landmarks[f, LandmarkIndex.RIGHT_HEEL] = [0.53, 0.50 + torso + r_swing, 0.0, 1.0]
        landmarks[f, LandmarkIndex.RIGHT_FOOT_INDEX] = [0.53, 0.50 + torso + r_swing, 0.0, 1.0]

    kin = compute_kinematics(
        landmarks_seq=landmarks,
        timestamps=timestamps,
        segmentation=seg,
        profile=mock_profile,
        fps=fps,
    )
    # 5.0 s walk-out + 1.0 s turn + 4.0 s walk-back = 10.0 s ambulation; expect alternating steps > 10
    assert kin.total_ambulation_steps >= 12
    assert 70.0 <= kin.cadence_steps_per_min <= 140.0

    # Verify same-leg double-peak jitter (<0.5s apart) is suppressed when per_frame_torso_norm=True
    ext = KinematicsExtractor(profile=mock_profile, fps=fps)
    jitter_lms = np.zeros((150, 33, 4), dtype=np.float32)
    jitter_lms[:, LandmarkIndex.LEFT_SHOULDER] = [0.45, 0.40, 0.0, 1.0]
    jitter_lms[:, LandmarkIndex.RIGHT_SHOULDER] = [0.55, 0.40, 0.0, 1.0]
    jitter_lms[:, LandmarkIndex.LEFT_HIP] = [0.47, 0.50, 0.0, 1.0]
    jitter_lms[:, LandmarkIndex.RIGHT_HIP] = [0.53, 0.50, 0.0, 1.0]
    jitter_lms[:, LandmarkIndex.LEFT_HEEL] = [0.47, 0.65, 0.0, 1.0]
    jitter_lms[:, LandmarkIndex.LEFT_FOOT_INDEX] = [0.47, 0.65, 0.0, 1.0]
    jitter_lms[:, LandmarkIndex.RIGHT_HEEL] = [0.53, 0.65, 0.0, 1.0]
    jitter_lms[:, LandmarkIndex.RIGHT_FOOT_INDEX] = [0.53, 0.65, 0.0, 1.0]
    # Inject 2 left-foot pulses 12 frames (0.40 s) apart — only 1 should count under 0.65 s spacing
    for center in (40, 52):
        for df_i in range(-3, 4):
            jitter_lms[center + df_i, LandmarkIndex.LEFT_HEEL, 1] -= 0.03 * np.cos(df_i / 3.0 * np.pi / 2)
            jitter_lms[center + df_i, LandmarkIndex.LEFT_FOOT_INDEX, 1] -= 0.03 * np.cos(df_i / 3.0 * np.pi / 2)
    cnt, _, _, _ = ext._count_steps_in_window(
        jitter_lms, 0, 150, min_step_dist_sec=0.65, prominence_factor=0.012, per_frame_torso_norm=True
    )
    assert cnt == 1
