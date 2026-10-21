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


def test_lateral_segmenter_safety_watchdog_freeze(mock_lateral_profile):
    """Verify that severe freezing (>5s with zero translation) triggers ABORTED_OR_ASSISTED."""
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
        # Subject freezes completely upright with 0 translation for the rest of 250 frames (>8s)

    segmenter = LateralSegmenter(
        mock_lateral_profile,
        fps=fps,
        debounce_frames=5,
        watchdog_freeze_seconds=3.0,
    )
    result = segmenter.segment(landmarks, timestamps)

    assert result.aborted_or_assisted is True
    assert "Freezing of gait" in str(result.abort_reason)
    assert TUGPhase.ABORTED_OR_ASSISTED in result.phases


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


def test_corridor_segmenter_safety_watchdog_freeze(mock_corridor_profile):
    """Verify that severe freezing (>5s with zero translation/scale change) triggers ABORTED_OR_ASSISTED."""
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
        # Subject freezes completely upright with 0 scale expansion for remaining frames

    segmenter = CorridorSegmenter(
        mock_corridor_profile,
        fps=fps,
        debounce_frames=5,
        watchdog_freeze_seconds=3.0,
    )
    result = segmenter.segment(landmarks, timestamps)

    assert result.aborted_or_assisted is True
    assert "Freezing of gait" in str(result.abort_reason)
    assert TUGPhase.ABORTED_OR_ASSISTED in result.phases