"""
tests.test_segmentation
=======================
Isolated tests for TUG state machine segmenters, transition timing, and debouncing.
"""

import numpy as np
import pytest

from movecheck.calibration.resting_buffer import CalibrationProfile
from movecheck.calibration.viewpoint_classifier import (
    ViewpointClassificationResult,
    ViewpointMode,
)
from movecheck.pose.pose_tracker import LandmarkIndex
from movecheck.segmentation.base_segmenter import TUGPhase
from movecheck.segmentation.corridor_segmenter import CorridorSegmenter
from movecheck.segmentation.lateral_segmenter import LateralSegmenter


@pytest.fixture
def mock_lateral_profile():
    return CalibrationProfile(
        baseline_torso_length=0.30,
        baseline_hip_y=0.60,
        hip_y_mad=0.01,
        baseline_trunk_angle=5.0,
        trunk_angle_mad=1.0,
        hip_start_threshold=0.55,
        trunk_start_threshold=10.0,
        viewpoint=ViewpointClassificationResult(
            mode=ViewpointMode.LATERAL,
            omega=0.5,
            r_shoulder=0.15,
            r_thigh=0.30,
        ),
    )


@pytest.fixture
def mock_corridor_profile():
    return CalibrationProfile(
        baseline_torso_length=0.10,
        baseline_hip_y=0.55,
        hip_y_mad=0.005,
        baseline_trunk_angle=4.0,
        trunk_angle_mad=0.5,
        hip_start_threshold=0.52,
        trunk_start_threshold=6.0,
        viewpoint=ViewpointClassificationResult(
            mode=ViewpointMode.CORRIDOR,
            omega=10.0,
            r_shoulder=0.20,
            r_thigh=0.02,
        ),
    )


def test_lateral_segmenter_debounces_single_frame_glitch(mock_lateral_profile):
    """Verify that a 2-frame glitch while seated is rejected by debounce."""
    fps = 30.0
    n_frames = 120
    timestamps = np.arange(n_frames) / fps
    landmarks = np.zeros((n_frames, 33, 4), dtype=np.float32)

    # Torso initialization (upright seated)
    landmarks[:, LandmarkIndex.LEFT_SHOULDER] = [0.45, 0.30, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_SHOULDER] = [0.55, 0.30, 0.0, 1.0]
    landmarks[:, LandmarkIndex.LEFT_HIP] = [0.47, 0.60, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_HIP] = [0.53, 0.60, 0.0, 1.0]

    # Inject 2-frame glitch at frame 15 (less than debounce window of 5)
    landmarks[15:17, LandmarkIndex.LEFT_HIP, 1] = 0.50
    landmarks[15:17, LandmarkIndex.RIGHT_HIP, 1] = 0.50

    # True movement starts at frame 30: trunk leans forward
    for f in range(30, 50):
        landmarks[f, LandmarkIndex.LEFT_SHOULDER, 0] += 0.20
        landmarks[f, LandmarkIndex.RIGHT_SHOULDER, 0] += 0.20

    # Stand up and walk
    for f in range(50, n_frames):
        landmarks[f, LandmarkIndex.LEFT_HIP, 1] = 0.40
        landmarks[f, LandmarkIndex.RIGHT_HIP, 1] = 0.40
        landmarks[f, :, 0] += (f - 50) * 0.01

    segmenter = LateralSegmenter(mock_lateral_profile, fps=fps, debounce_frames=5)
    result = segmenter.segment(landmarks, timestamps)

    # 1. Glitch at frame 15 must be rejected
    assert result.start_frame > 20, "Failed to debounce glitch at frame 15"

    # 2. True movement onset at frame 30 must be localized within filter transition window (±4 frames)
    assert abs(result.start_frame - 30) <= 4, f"Expected start near frame 30, got {result.start_frame}"
    assert result.total_duration > 0.0
    assert TUGPhase.SIT_TO_STAND in result.phases
    assert TUGPhase.WALK_OUT in result.phases


def test_corridor_segmenter_basic_flow(mock_corridor_profile):
    """Verify corridor state machine identifies movement onset and phases."""
    fps = 30.0
    n_frames = 120
    timestamps = np.arange(n_frames) / fps
    landmarks = np.zeros((n_frames, 33, 4), dtype=np.float32)

    # Upright seated
    landmarks[:, LandmarkIndex.LEFT_SHOULDER] = [0.40, 0.45, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_SHOULDER] = [0.60, 0.45, 0.0, 1.0]
    landmarks[:, LandmarkIndex.LEFT_HIP] = [0.48, 0.55, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_HIP] = [0.52, 0.55, 0.0, 1.0]

    # Stand up starting at frame 30
    for f in range(30, 50):
        landmarks[f, LandmarkIndex.LEFT_SHOULDER, 0] += 0.15
        landmarks[f, LandmarkIndex.RIGHT_SHOULDER, 0] += 0.15

    for f in range(50, n_frames):
        landmarks[f, LandmarkIndex.LEFT_HIP, 1] = 0.35
        landmarks[f, LandmarkIndex.RIGHT_HIP, 1] = 0.35

    segmenter = CorridorSegmenter(mock_corridor_profile, fps=fps, debounce_frames=5)
    result = segmenter.segment(landmarks, timestamps)

    # Movement onset at frame 30 localized within filter step envelope (6-7 frames)
    assert abs(result.start_frame - 30) <= 7
    assert result.total_duration > 0.0
    assert TUGPhase.SIT_TO_STAND in result.phases


def test_no_movement_raises_runtime_error(mock_lateral_profile):
    """Verify that a completely static recording raises a descriptive RuntimeError."""
    fps = 30.0
    n_frames = 60
    timestamps = np.arange(n_frames) / fps
    landmarks = np.zeros((n_frames, 33, 4), dtype=np.float32)

    landmarks[:, LandmarkIndex.LEFT_SHOULDER] = [0.45, 0.30, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_SHOULDER] = [0.55, 0.30, 0.0, 1.0]
    landmarks[:, LandmarkIndex.LEFT_HIP] = [0.47, 0.60, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_HIP] = [0.53, 0.60, 0.0, 1.0]

    segmenter = LateralSegmenter(mock_lateral_profile, fps=fps, debounce_frames=5)
    with pytest.raises(RuntimeError, match="Could not detect TUG start event"):
        segmenter.segment(landmarks, timestamps)


def test_lateral_segmenter_sts_rocking_attempts_counter(mock_lateral_profile):
    """Verify that aborted chair-rise attempts increment sts_attempts in FSM."""
    fps = 30.0
    n_frames = 180
    timestamps = np.arange(n_frames) / fps
    landmarks = np.zeros((n_frames, 33, 4), dtype=np.float32)

    landmarks[:, LandmarkIndex.LEFT_SHOULDER] = [0.45, 0.30, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_SHOULDER] = [0.55, 0.30, 0.0, 1.0]
    landmarks[:, LandmarkIndex.LEFT_HIP] = [0.47, 0.60, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_HIP] = [0.53, 0.60, 0.0, 1.0]

    # Incomplete rocking attempt #1 (frames 25 to 45: slight lift, then return to seat)
    for f in range(25, 45):
        lift = 0.04 * np.sin((f - 25) / 20.0 * np.pi)
        landmarks[f, LandmarkIndex.LEFT_HIP, 1] = 0.60 - lift
        landmarks[f, LandmarkIndex.RIGHT_HIP, 1] = 0.60 - lift

    # True full rise starts at frame 70
    for f in range(70, 90):
        landmarks[f, LandmarkIndex.LEFT_SHOULDER, 0] += 0.15
        landmarks[f, LandmarkIndex.RIGHT_SHOULDER, 0] += 0.15
    for f in range(90, n_frames):
        landmarks[f, LandmarkIndex.LEFT_HIP, 1] = 0.38
        landmarks[f, LandmarkIndex.RIGHT_HIP, 1] = 0.38
        landmarks[f, :, 0] += (f - 90) * 0.008

    segmenter = LateralSegmenter(mock_lateral_profile, fps=fps, debounce_frames=5)
    result = segmenter.segment(landmarks, timestamps)

    assert result.sts_attempts >= 1, "Failed to increment sts_attempts counter in FSM"
    assert len(result.rocking_timestamps) >= 1, "Failed to record rocking timestamps"
    assert result.start_frame <= 35, "Start frame should begin when patient first attempts to stand"
    assert result.final_rise_frame >= 65, "Final rise frame should be at true rise"


def test_lateral_segmenter_dwell_does_not_abort(mock_lateral_profile):
    """Verify that motor hesitation / standing dwell does NOT abort the trial (clinical continuity)."""
    fps = 30.0
    n_frames = 300
    timestamps = np.arange(n_frames) / fps
    landmarks = np.zeros((n_frames, 33, 4), dtype=np.float32)

    landmarks[:, LandmarkIndex.LEFT_SHOULDER] = [0.45, 0.30, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_SHOULDER] = [0.55, 0.30, 0.0, 1.0]
    landmarks[:, LandmarkIndex.LEFT_HIP] = [0.47, 0.60, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_HIP] = [0.53, 0.60, 0.0, 1.0]

    # Stand up at frame 30
    for f in range(30, 50):
        landmarks[f, LandmarkIndex.LEFT_SHOULDER, 0] += 0.20
        landmarks[f, LandmarkIndex.RIGHT_SHOULDER, 0] += 0.20
    for f in range(50, n_frames):
        landmarks[f, LandmarkIndex.LEFT_HIP, 1] = 0.40
        landmarks[f, LandmarkIndex.RIGHT_HIP, 1] = 0.40
        # Subject dwells upright with 0 translation for remaining frames

    segmenter = LateralSegmenter(
        mock_lateral_profile,
        fps=fps,
        debounce_frames=5,
    )
    result = segmenter.segment(landmarks, timestamps)

    assert result.aborted_or_assisted is False
    assert result.abort_reason is None
    assert TUGPhase.ABORTED_OR_ASSISTED not in result.phases
    assert TUGPhase.WALK_OUT in result.phases


def test_corridor_segmenter_sts_rocking_attempts_counter(mock_corridor_profile):
    """Verify that aborted chair-rise attempts increment sts_attempts in Corridor FSM."""
    fps = 30.0
    n_frames = 180
    timestamps = np.arange(n_frames) / fps
    landmarks = np.zeros((n_frames, 33, 4), dtype=np.float32)

    landmarks[:, LandmarkIndex.LEFT_SHOULDER] = [0.40, 0.45, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_SHOULDER] = [0.60, 0.45, 0.0, 1.0]
    landmarks[:, LandmarkIndex.LEFT_HIP] = [0.48, 0.55, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_HIP] = [0.52, 0.55, 0.0, 1.0]

    # Incomplete rocking attempt (frames 25 to 45: slight lift, then return to seat)
    for f in range(25, 45):
        lift = 0.02 * np.sin((f - 25) / 20.0 * np.pi)
        landmarks[f, LandmarkIndex.LEFT_HIP, 1] = 0.55 - lift
        landmarks[f, LandmarkIndex.RIGHT_HIP, 1] = 0.55 - lift

    # True full rise starts at frame 70
    for f in range(70, 90):
        landmarks[f, LandmarkIndex.LEFT_SHOULDER, 0] += 0.15
        landmarks[f, LandmarkIndex.RIGHT_SHOULDER, 0] += 0.15
    for f in range(90, n_frames):
        landmarks[f, LandmarkIndex.LEFT_HIP, 1] = 0.35
        landmarks[f, LandmarkIndex.RIGHT_HIP, 1] = 0.35

    segmenter = CorridorSegmenter(mock_corridor_profile, fps=fps, debounce_frames=5)
    result = segmenter.segment(landmarks, timestamps)

    assert result.sts_attempts >= 1, "Failed to increment sts_attempts counter in Corridor FSM"
    assert len(result.rocking_timestamps) >= 1, "Failed to record rocking timestamps in Corridor FSM"
    assert result.start_frame <= 35, "Start frame should begin when patient first attempts to stand"
    assert result.final_rise_frame >= 60, "Final rise frame should be at true rise"


def test_corridor_segmenter_dwell_does_not_abort(mock_corridor_profile):
    """Verify that motor hesitation / standing dwell does NOT abort the trial (clinical continuity)."""
    fps = 30.0
    n_frames = 300
    timestamps = np.arange(n_frames) / fps
    landmarks = np.zeros((n_frames, 33, 4), dtype=np.float32)

    landmarks[:, LandmarkIndex.LEFT_SHOULDER] = [0.40, 0.45, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_SHOULDER] = [0.60, 0.45, 0.0, 1.0]
    landmarks[:, LandmarkIndex.LEFT_HIP] = [0.48, 0.55, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_HIP] = [0.52, 0.55, 0.0, 1.0]

    # Stand up at frame 30
    for f in range(30, 50):
        landmarks[f, LandmarkIndex.LEFT_SHOULDER, 0] += 0.15
        landmarks[f, LandmarkIndex.RIGHT_SHOULDER, 0] += 0.15
    for f in range(50, n_frames):
        landmarks[f, LandmarkIndex.LEFT_HIP, 1] = 0.35
        landmarks[f, LandmarkIndex.RIGHT_HIP, 1] = 0.35
        # Subject dwells upright with 0 scale expansion for remaining frames

    segmenter = CorridorSegmenter(
        mock_corridor_profile,
        fps=fps,
        debounce_frames=5,
    )
    result = segmenter.segment(landmarks, timestamps)

    assert result.aborted_or_assisted is False
    assert result.abort_reason is None
    assert TUGPhase.ABORTED_OR_ASSISTED not in result.phases
    assert TUGPhase.WALK_OUT in result.phases


def test_corridor_segmenter_detects_fast_subtle_rock_inside_horizon(mock_corridor_profile):
    """Verify subtle rocking lift (~6-7% torso) followed quickly by full rise is counted."""
    fps = 30.0
    n_frames = 180
    timestamps = np.arange(n_frames) / fps
    landmarks = np.zeros((n_frames, 33, 4), dtype=np.float32)

    # Corridor torso_length = 0.10, base hip_y = 0.55; mad override to low seated jitter
    profile = CalibrationProfile(
        baseline_torso_length=0.10,
        baseline_hip_y=0.55,
        hip_y_mad=0.001,
        baseline_trunk_angle=4.0,
        trunk_angle_mad=0.5,
        hip_start_threshold=0.52,
        trunk_start_threshold=6.0,
        viewpoint=mock_corridor_profile.viewpoint,
    )

    landmarks[:, LandmarkIndex.LEFT_SHOULDER] = [0.40, 0.45, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_SHOULDER] = [0.60, 0.45, 0.0, 1.0]
    landmarks[:, LandmarkIndex.LEFT_HIP] = [0.48, 0.55, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_HIP] = [0.52, 0.55, 0.0, 1.0]

    # Subtle failed rock (frames 22..46: 0.0075 lift < 0.08*torso, returns to seat)
    for f in range(22, 47):
        lift = 0.0075 * np.sin((f - 22) / 25.0 * np.pi)
        landmarks[f, LandmarkIndex.LEFT_HIP, 1] = 0.55 - lift
        landmarks[f, LandmarkIndex.RIGHT_HIP, 1] = 0.55 - lift

    # True stand follows quickly at frame 60 (inside 1.5s horizon of frame 22)
    for f in range(60, 80):
        landmarks[f, LandmarkIndex.LEFT_SHOULDER, 0] += 0.15
        landmarks[f, LandmarkIndex.RIGHT_SHOULDER, 0] += 0.15
    for f in range(80, n_frames):
        landmarks[f, LandmarkIndex.LEFT_HIP, 1] = 0.35
        landmarks[f, LandmarkIndex.RIGHT_HIP, 1] = 0.35

    segmenter = CorridorSegmenter(profile, fps=fps, debounce_frames=5)
    result = segmenter.segment(landmarks, timestamps)

    assert result.sts_attempts >= 1
    assert len(result.rocking_timestamps) >= 1
    assert result.start_frame <= 35
    assert result.final_rise_frame >= 50


def test_corridor_segmenter_state5_ignores_mid_descent_slowdown(mock_corridor_profile):
    """Verify slow descent around ~73% height does not trigger early trial completion."""
    fps = 30.0
    n_frames = 300
    timestamps = np.arange(n_frames) / fps
    landmarks = np.zeros((n_frames, 33, 4), dtype=np.float32)

    profile = CalibrationProfile(
        baseline_torso_length=0.07,
        baseline_hip_y=0.60,
        hip_y_mad=0.002,
        baseline_trunk_angle=4.0,
        trunk_angle_mad=0.5,
        hip_start_threshold=0.58,
        trunk_start_threshold=8.0,
        viewpoint=mock_corridor_profile.viewpoint,
    )

    # Seated baseline (hip_y=0.60, torso=0.07)
    landmarks[:, LandmarkIndex.LEFT_SHOULDER] = [0.45, 0.53, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_SHOULDER] = [0.55, 0.53, 0.0, 1.0]
    landmarks[:, LandmarkIndex.LEFT_HIP] = [0.47, 0.60, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_HIP] = [0.53, 0.60, 0.0, 1.0]

    # Stand at frame 30 (hip_y=0.55)
    for f in range(30, 50):
        landmarks[f, LandmarkIndex.LEFT_SHOULDER, 0] += 0.12
        landmarks[f, LandmarkIndex.RIGHT_SHOULDER, 0] += 0.12
    for f in range(50, 210):
        landmarks[f, LandmarkIndex.LEFT_HIP, 1] = 0.55
        landmarks[f, LandmarkIndex.RIGHT_HIP, 1] = 0.55

    # Walk out (50..120), turn & flip shoulders (120..150), walk back (150..210)
    for f in range(60, 120):
        scale = 0.07 + 0.06 * ((f - 60) / 60.0)
        landmarks[f, LandmarkIndex.LEFT_SHOULDER, 1] = 0.55 - scale
        landmarks[f, LandmarkIndex.RIGHT_SHOULDER, 1] = 0.55 - scale
    for f in range(120, 160):
        landmarks[f, LandmarkIndex.LEFT_SHOULDER] = [0.55, 0.42, 0.0, 1.0]
        landmarks[f, LandmarkIndex.RIGHT_SHOULDER] = [0.45, 0.42, 0.0, 1.0]
    for f in range(160, 210):
        scale = 0.13 - 0.06 * ((f - 160) / 50.0)
        landmarks[f, LandmarkIndex.LEFT_SHOULDER] = [0.55, 0.55 - scale, 0.0, 1.0]
        landmarks[f, LandmarkIndex.RIGHT_SHOULDER] = [0.45, 0.55 - scale, 0.0, 1.0]

    # Stand-to-Sit descent: slow pause around ~73% descent (0.5865) in frames 210..239
    for f in range(210, 240):
        hy = 0.5865 + 0.001 * ((f - 210) / 30.0)
        landmarks[f, LandmarkIndex.LEFT_HIP, 1] = hy
        landmarks[f, LandmarkIndex.RIGHT_HIP, 1] = hy
        landmarks[f, LandmarkIndex.LEFT_SHOULDER] = [0.45, hy - 0.07, 0.0, 1.0]
        landmarks[f, LandmarkIndex.RIGHT_SHOULDER] = [0.55, hy - 0.07, 0.0, 1.0]

    # Full seat contact reaches 0.60 at frame 250+
    for f in range(240, n_frames):
        t = min(1.0, (f - 240) / 10.0)
        hy = 0.5875 + t * (0.60 - 0.5875)
        landmarks[f, LandmarkIndex.LEFT_HIP, 1] = hy
        landmarks[f, LandmarkIndex.RIGHT_HIP, 1] = hy

    segmenter = CorridorSegmenter(profile, fps=fps, debounce_frames=5)
    result = segmenter.segment(landmarks, timestamps)

    assert result.end_frame >= 242, f"Triggered prematurely at frame {result.end_frame} before seated contact"


def test_corridor_segmenter_handles_backview_shoulder_swap(mock_corridor_profile):
    """Verify back-view L/R shoulder swap during walk-back does not trigger early Turn-and-Sit."""
    fps = 30.0
    n_frames = 360
    timestamps = np.arange(n_frames) / fps
    landmarks = np.zeros((n_frames, 33, 4), dtype=np.float32)

    profile = CalibrationProfile(
        baseline_torso_length=0.055,
        baseline_hip_y=0.57,
        hip_y_mad=0.002,
        baseline_trunk_angle=5.0,
        trunk_angle_mad=0.5,
        hip_start_threshold=0.55,
        trunk_start_threshold=9.0,
        viewpoint=mock_corridor_profile.viewpoint,
    )

    # Seated baseline (0..29)
    landmarks[:, LandmarkIndex.LEFT_SHOULDER] = [0.54, 0.515, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_SHOULDER] = [0.46, 0.515, 0.0, 1.0]
    landmarks[:, LandmarkIndex.LEFT_HIP] = [0.52, 0.57, 0.0, 1.0]
    landmarks[:, LandmarkIndex.RIGHT_HIP] = [0.48, 0.57, 0.0, 1.0]

    # Stand up (30..50)
    for f in range(30, 50):
        landmarks[f, LandmarkIndex.LEFT_SHOULDER, 0] += 0.12
        landmarks[f, LandmarkIndex.RIGHT_SHOULDER, 0] += 0.12
    for f in range(50, 290):
        landmarks[f, LandmarkIndex.LEFT_HIP, 1] = 0.54
        landmarks[f, LandmarkIndex.RIGHT_HIP, 1] = 0.54

    # Walk-Out approaching camera (50..160): torso grows 0.055 -> 0.19
    for f in range(50, 160):
        scale = 0.055 + 0.135 * ((f - 50) / 110.0)
        w = 0.8 * scale
        landmarks[f, LandmarkIndex.LEFT_SHOULDER] = [0.5 + w / 2, 0.54 - scale, 0.0, 1.0]
        landmarks[f, LandmarkIndex.RIGHT_SHOULDER] = [0.5 - w / 2, 0.54 - scale, 0.0, 1.0]

    # Mid-Turn (160..190) at apex scale ~0.19
    for f in range(160, 190):
        angle = ((f - 160) / 30.0) * np.pi
        w = 0.15 * np.cos(angle)
        landmarks[f, LandmarkIndex.LEFT_SHOULDER] = [0.5 + w / 2, 0.35, 0.0, 1.0]
        landmarks[f, LandmarkIndex.RIGHT_SHOULDER] = [0.5 - w / 2, 0.35, 0.0, 1.0]

    # Walk-Back (190..280) with L/R shoulder SWAP (+delta_x same as initial!) while torso shrinks 0.19 -> 0.06
    for f in range(190, 280):
        scale = 0.19 - 0.13 * ((f - 190) / 90.0)
        w = 0.8 * scale  # positive delta_x (+w) simulates mirror-swapped back view
        landmarks[f, LandmarkIndex.LEFT_SHOULDER] = [0.5 + w / 2, 0.54 - scale, 0.0, 1.0]
        landmarks[f, LandmarkIndex.RIGHT_SHOULDER] = [0.5 - w / 2, 0.54 - scale, 0.0, 1.0]

    # Turn & Sit at chair (280..320) -> stabilized seated (320..360)
    for f in range(280, 320):
        t = (f - 280) / 40.0
        hy = 0.54 + t * (0.57 - 0.54)
        landmarks[f, LandmarkIndex.LEFT_HIP, 1] = hy
        landmarks[f, LandmarkIndex.RIGHT_HIP, 1] = hy
        landmarks[f, LandmarkIndex.LEFT_SHOULDER] = [0.54, hy - 0.055, 0.0, 1.0]
        landmarks[f, LandmarkIndex.RIGHT_SHOULDER] = [0.46, hy - 0.055, 0.0, 1.0]
    for f in range(320, n_frames):
        landmarks[f, LandmarkIndex.LEFT_HIP, 1] = 0.57
        landmarks[f, LandmarkIndex.RIGHT_HIP, 1] = 0.57
        landmarks[f, LandmarkIndex.LEFT_SHOULDER] = [0.54, 0.515, 0.0, 1.0]
        landmarks[f, LandmarkIndex.RIGHT_SHOULDER] = [0.46, 0.515, 0.0, 1.0]

    segmenter = CorridorSegmenter(profile, fps=fps, debounce_frames=6)
    result = segmenter.segment(landmarks, timestamps)

    walk_in = result.phases[TUGPhase.WALK_BACK]
    sit_down = result.phases[TUGPhase.TURN_AND_SIT]
    assert walk_in.duration >= 2.0, f"Walk-Back prematurely crushed to {walk_in.duration:.2f}s"
    assert sit_down.start_frame >= 265, f"Turn-and-Sit triggered too early mid-walk at frame {sit_down.start_frame}"