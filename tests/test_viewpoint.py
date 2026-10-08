"""
tests.test_viewpoint
====================
Isolated unit tests for perspective ratio Omega and viewpoint mode routing.
"""

import numpy as np
import pytest

from movecheck.calibration.viewpoint_classifier import (
    ViewpointClassifier,
    ViewpointMode,
)
from movecheck.pose.pose_tracker import LandmarkIndex


def build_synthetic_skeleton(shoulder_span: float, thigh_span: float, torso_len: float = 0.3):
    """Constructs a synthetic skeleton with controlled horizontal spans."""
    landmarks = np.zeros((33, 4), dtype=np.float32)

    # Shoulders centered at x = 0.5, y = 0.3
    landmarks[LandmarkIndex.LEFT_SHOULDER] = [0.5 - shoulder_span / 2, 0.3, 0.0, 1.0]
    landmarks[LandmarkIndex.RIGHT_SHOULDER] = [0.5 + shoulder_span / 2, 0.3, 0.0, 1.0]

    # Hips at x = 0.5, y = 0.3 + torso_len
    landmarks[LandmarkIndex.LEFT_HIP] = [0.48, 0.3 + torso_len, 0.0, 1.0]
    landmarks[LandmarkIndex.RIGHT_HIP] = [0.52, 0.3 + torso_len, 0.0, 1.0]

    # Knees placed along X to simulate horizontal thigh projection
    mid_hip_x = 0.5
    landmarks[LandmarkIndex.LEFT_KNEE] = [mid_hip_x + thigh_span - 0.02, 0.8, 0.0, 1.0]
    landmarks[LandmarkIndex.RIGHT_KNEE] = [mid_hip_x + thigh_span + 0.02, 0.8, 0.0, 1.0]

    return landmarks


def test_lateral_viewpoint_classification():
    """Verify Omega < 1.0 routes deterministically to Lateral Side Mode."""
    # Lateral view: narrow shoulder span (0.09), wide thigh span (0.15)
    frame = build_synthetic_skeleton(shoulder_span=0.09, thigh_span=0.15, torso_len=0.3)

    classifier = ViewpointClassifier(omega_threshold=1.0)
    result = classifier.classify_frame(frame)

    assert result.mode == ViewpointMode.LATERAL
    assert result.omega < 1.0
    assert result.omega == pytest.approx(0.09 / 0.15, abs=1e-3)


def test_corridor_viewpoint_classification():
    """Verify Omega >= 1.0 routes deterministically to Frontal Corridor Mode."""
    # Corridor view: wide shoulder span (0.30), narrow thigh span (0.02)
    frame = build_synthetic_skeleton(shoulder_span=0.30, thigh_span=0.02, torso_len=0.3)

    classifier = ViewpointClassifier(omega_threshold=1.0)
    result = classifier.classify_frame(frame)

    assert result.mode == ViewpointMode.CORRIDOR
    assert result.omega > 1.0
    assert result.omega == pytest.approx(0.30 / 0.02, abs=1e-2)


def test_boundary_threshold():
    """Verify exact threshold boundary (Omega = 1.0) routes to Corridor."""
    frame = build_synthetic_skeleton(shoulder_span=0.15, thigh_span=0.15, torso_len=0.3)

    classifier = ViewpointClassifier(omega_threshold=1.0)
    result = classifier.classify_frame(frame)

    assert result.mode == ViewpointMode.CORRIDOR
    assert result.omega == pytest.approx(1.0, abs=1e-3)