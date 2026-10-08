"""
tests.test_normalizer
=====================
Isolated unit tests for anthropometric normalization and trunk angle calculations.
"""

import numpy as np
import pytest

from movecheck.pose.pose_tracker import LandmarkIndex
from movecheck.signal_processing.normalizer import (
    calculate_midpoint,
    compute_torso_length,
    compute_trunk_angle,
    normalize_displacement,
)


@pytest.fixture
def synthetic_neutral_landmarks():
    """Generates an upright seated posture skeleton with known geometry."""
    landmarks = np.zeros((33, 4), dtype=np.float32)

    # Shoulders at y = 0.3, symmetrical horizontally around x = 0.5
    landmarks[LandmarkIndex.LEFT_SHOULDER] = [0.45, 0.3, 0.0, 1.0]
    landmarks[LandmarkIndex.RIGHT_SHOULDER] = [0.55, 0.3, 0.0, 1.0]

    # Hips at y = 0.6, symmetrical horizontally around x = 0.5
    landmarks[LandmarkIndex.LEFT_HIP] = [0.47, 0.6, 0.0, 1.0]
    landmarks[LandmarkIndex.RIGHT_HIP] = [0.53, 0.6, 0.0, 1.0]

    return landmarks


def test_calculate_midpoint():
    """Verify midpoint of two 2D points."""
    p1 = np.array([0.2, 0.4, 0.0])
    p2 = np.array([0.4, 0.8, 0.0])
    mid = calculate_midpoint(p1, p2)
    np.testing.assert_allclose(mid, [0.3, 0.6])


def test_compute_torso_length(synthetic_neutral_landmarks):
    """Verify torso length calculation between mid-shoulder (0.5, 0.3) and mid-hip (0.5, 0.6)."""
    torso_len = compute_torso_length(synthetic_neutral_landmarks)
    assert torso_len == pytest.approx(0.3, abs=1e-5)


def test_compute_trunk_angle_upright(synthetic_neutral_landmarks):
    """Verify an upright vertical spine yields an angle near 0 degrees."""
    angle = compute_trunk_angle(synthetic_neutral_landmarks)
    assert angle == pytest.approx(0.0, abs=1e-3)


def test_compute_trunk_angle_forward_lean(synthetic_neutral_landmarks):
    """Verify leaning forward 45 degrees computes approximately 45 degrees."""
    # Shift shoulders forward along X by 0.3 while maintaining y = 0.3 (dx = 0.3, dy = -0.3)
    synthetic_neutral_landmarks[LandmarkIndex.LEFT_SHOULDER, 0] += 0.3
    synthetic_neutral_landmarks[LandmarkIndex.RIGHT_SHOULDER, 0] += 0.3

    angle = compute_trunk_angle(synthetic_neutral_landmarks)
    assert angle == pytest.approx(45.0, abs=1e-2)


def test_missing_landmarks_return_nan():
    """Verify missing joints return NaN without raising unhandled exceptions."""
    broken_landmarks = np.full((33, 4), np.nan)
    assert np.isnan(compute_torso_length(broken_landmarks))
    assert np.isnan(compute_trunk_angle(broken_landmarks))


def test_normalize_displacement():
    """Verify displacement scaling against reference torso scale."""
    disp = np.array([0.15, 0.30])
    scale = 0.30
    normalized = normalize_displacement(disp, scale)
    np.testing.assert_allclose(normalized, [0.5, 1.0])


def test_invalid_scale_raises_error():
    """Verify that zero or negative scale raises ValueError."""
    with pytest.raises(ValueError):
        normalize_displacement(0.5, reference_scale=0.0)

    with pytest.raises(ValueError):
        normalize_displacement(0.5, reference_scale=-1.2)