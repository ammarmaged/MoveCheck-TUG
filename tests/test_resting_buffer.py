"""
tests.test_resting_buffer
=========================
Isolated unit tests for State 0 resting window and statistical baseline calibration.
"""

import numpy as np
import pytest

from movecheck.calibration.resting_buffer import RestingBuffer
from movecheck.pose.pose_tracker import LandmarkIndex


def test_resting_buffer_accumulation_and_outlier_resilience():
    """Verify that buffer calculates median/MAD and resists single-frame outlier noise."""
    buffer = RestingBuffer(buffer_size=30, k_hip=3.0, k_trunk=3.0)

    # Base frame: Seated upright, mid-hip at y = 0.60
    base_frame = np.zeros((33, 4), dtype=np.float32)
    base_frame[LandmarkIndex.LEFT_SHOULDER] = [0.45, 0.30, 0.0, 1.0]
    base_frame[LandmarkIndex.RIGHT_SHOULDER] = [0.55, 0.30, 0.0, 1.0]
    base_frame[LandmarkIndex.LEFT_HIP] = [0.47, 0.60, 0.0, 1.0]
    base_frame[LandmarkIndex.RIGHT_HIP] = [0.53, 0.60, 0.0, 1.0]
    base_frame[LandmarkIndex.LEFT_KNEE] = [0.47, 0.80, 0.0, 1.0]
    base_frame[LandmarkIndex.RIGHT_KNEE] = [0.53, 0.80, 0.0, 1.0]

    # Feed 29 baseline frames with mild Gaussian noise
    np.random.seed(42)
    for _ in range(29):
        noisy_frame = base_frame.copy()
        noisy_frame[:, :2] += np.random.normal(0, 0.001, size=(33, 2)).astype(np.float32)
        buffer.add_frame(noisy_frame)

    # Inject 1 outlier spike in the 30th frame (simulating momentary keypoint glitch)
    outlier_frame = base_frame.copy()
    outlier_frame[LandmarkIndex.LEFT_HIP, 1] = 0.90
    outlier_frame[LandmarkIndex.RIGHT_HIP, 1] = 0.90
    is_full = buffer.add_frame(outlier_frame)

    assert is_full is True
    assert buffer.is_full is True

    profile = buffer.compute_profile()

    # Median ensures the single outlier does not distort the baseline
    assert profile.baseline_hip_y == pytest.approx(0.60, abs=0.01)
    assert profile.baseline_torso_length == pytest.approx(0.30, abs=0.01)
    assert profile.baseline_trunk_angle == pytest.approx(0.0, abs=1.0)

    # Threshold must be higher than baseline (i.e. smaller Y value in image space)
    assert profile.hip_start_threshold < profile.baseline_hip_y
    assert profile.trunk_start_threshold > profile.baseline_trunk_angle


def test_compute_profile_raises_if_incomplete():
    """Verify that calling compute_profile before buffer fills raises RuntimeError."""
    buffer = RestingBuffer(buffer_size=10)
    frame = np.zeros((33, 4), dtype=np.float32)
    buffer.add_frame(frame)

    with pytest.raises(RuntimeError):
        buffer.compute_profile()