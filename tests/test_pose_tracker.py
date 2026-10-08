"""
tests.test_pose_tracker
=======================
Isolated verification of modern MediaPipe Tasks PoseLandmarker.
"""

from pathlib import Path
import numpy as np
import pytest

from movecheck.pose.pose_tracker import PoseTracker, LandmarkIndex

MODEL_PATH = Path("models/pose_landmarker_full.task")


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Requires downloaded .task model asset")
def test_tracker_initialization():
    """Verify default initialization parameters."""
    with PoseTracker(model_path=MODEL_PATH) as tracker:
        assert tracker.min_detection_confidence == 0.5
        assert tracker.min_tracking_confidence == 0.5


def test_missing_model_raises_error():
    """Verify that a nonexistent model path fails immediately."""
    with pytest.raises(FileNotFoundError):
        PoseTracker(model_path="models/non_existent_file.task")


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Requires downloaded .task model asset")
def test_blank_frame_returns_nan_array():
    """Verify that an empty frame returns (33, 4) NaNs without crashing."""
    blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    with PoseTracker(model_path=MODEL_PATH) as tracker:
        landmarks = tracker.extract_landmarks(blank_frame)

    assert isinstance(landmarks, np.ndarray)
    assert landmarks.shape == (33, 4)
    assert landmarks.dtype == np.float32
    assert np.isnan(landmarks).all()


def test_landmark_indices_integrity():
    """Verify anatomical landmark constants match BlazePose topology."""
    assert LandmarkIndex.LEFT_SHOULDER == 11
    assert LandmarkIndex.RIGHT_SHOULDER == 12
    assert LandmarkIndex.LEFT_HIP == 23
    assert LandmarkIndex.RIGHT_HIP == 24
    assert LandmarkIndex.LEFT_KNEE == 25
    assert LandmarkIndex.RIGHT_KNEE == 26
    assert LandmarkIndex.LEFT_ANKLE == 27
    assert LandmarkIndex.RIGHT_ANKLE == 28
    assert LandmarkIndex.LEFT_HEEL == 29
    assert LandmarkIndex.RIGHT_HEEL == 30
    assert LandmarkIndex.LEFT_FOOT_INDEX == 31
    assert LandmarkIndex.RIGHT_FOOT_INDEX == 32


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Requires downloaded .task model asset")
def test_invalid_input_rejection():
    """Verify defensive handling of invalid input dimensions."""
    with PoseTracker(model_path=MODEL_PATH) as tracker:
        with pytest.raises(TypeError):
            tracker.extract_landmarks("not_an_image")

        with pytest.raises(ValueError):
            tracker.extract_landmarks(np.zeros((480, 640), dtype=np.uint8))