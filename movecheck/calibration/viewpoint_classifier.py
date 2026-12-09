"""
movecheck.calibration.viewpoint_classifier
==========================================
Dimensionless Perspective Ratio Metric (Omega) calculation and automatic
camera viewpoint classification (Lateral Side vs. Frontal Corridor).
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional
import numpy as np

from movecheck.pose.pose_tracker import LandmarkIndex
from movecheck.signal_processing.normalizer import (
    calculate_midpoint,
    compute_torso_length,
)


class ViewpointMode(str, Enum):
    """Camera viewpoint mode determined by the geometric perspective ratio."""
    LATERAL = "lateral"
    CORRIDOR = "corridor"


@dataclass(frozen=True)
class ViewpointClassificationResult:
    """Results of perspective ratio classification."""
    mode: ViewpointMode
    omega: float
    r_shoulder: float
    r_thigh: float


class ViewpointClassifier:
    """Classifies camera setup using the dimensionless perspective ratio Omega = R_S / R_K."""

    def __init__(self, omega_threshold: float = 1.0, eps: float = 1e-6) -> None:
        """
        Args:
            omega_threshold: Geometric bisector threshold (default 1.0).
                Omega < 1.0 -> Lateral Side Mode.
                Omega >= 1.0 -> Frontal Corridor Mode.
            eps: Epsilon to prevent division by zero.
        """
        self.omega_threshold = omega_threshold
        self.eps = eps

    def classify_frame(self, landmarks: np.ndarray) -> ViewpointClassificationResult:
        """
        Computes Omega from a single frame landmark array (33, >=2).

        Args:
            landmarks: Array of shape (33, >=2).

        Returns:
            ViewpointClassificationResult.
        """
        torso_len = compute_torso_length(landmarks)
        if np.isnan(torso_len) or torso_len <= self.eps:
            raise ValueError("Cannot classify viewpoint: invalid or missing torso length.")

        left_sh = landmarks[LandmarkIndex.LEFT_SHOULDER, 0]
        right_sh = landmarks[LandmarkIndex.RIGHT_SHOULDER, 0]
        shoulder_span = abs(left_sh - right_sh)
        r_shoulder = shoulder_span / torso_len

        # Horizontal thigh projection (hip-to-knee horizontal displacement)
        left_hip = landmarks[LandmarkIndex.LEFT_HIP, 0]
        right_hip = landmarks[LandmarkIndex.RIGHT_HIP, 0]
        left_knee = landmarks[LandmarkIndex.LEFT_KNEE, 0]
        right_knee = landmarks[LandmarkIndex.RIGHT_KNEE, 0]

        mid_hip_x = (left_hip + right_hip) / 2.0
        mid_knee_x = (left_knee + right_knee) / 2.0
        thigh_span = abs(mid_knee_x - mid_hip_x)
        r_thigh = thigh_span / torso_len

        # Perspective Ratio Metric
        omega = r_shoulder / max(r_thigh, self.eps)

        mode = (
            ViewpointMode.CORRIDOR
            if omega >= self.omega_threshold
            else ViewpointMode.LATERAL
        )

        return ViewpointClassificationResult(
            mode=mode,
            omega=float(omega),
            r_shoulder=float(r_shoulder),
            r_thigh=float(r_thigh),
        )

    def classify_sequence(self, landmark_sequence: np.ndarray) -> ViewpointClassificationResult:
        """
        Averages landmarks across calibration frames (N, 33, >=2) using temporal
        median filtering before computing Omega.
        """
        if landmark_sequence.ndim != 3 or landmark_sequence.shape[1] < 33:
            raise ValueError(f"Expected array of shape (N, 33, >=2), got {landmark_sequence.shape}")

        median_landmarks = np.nanmedian(landmark_sequence, axis=0)
        return self.classify_frame(median_landmarks)

    def disambiguate_with_trajectory(
        self,
        initial_result: ViewpointClassificationResult,
        landmark_sequence: np.ndarray,
        oblique_min_omega: float = 0.5,
        oblique_max_omega: float = 2.0,
        lateral_x_span_threshold: float = 0.50,
    ) -> ViewpointClassificationResult:
        """
        Resolves oblique camera angles (Omega in [oblique_min_omega, oblique_max_omega])
        using full-trial horizontal hip excursion across the normalized image frame.
        """
        if not (oblique_min_omega <= initial_result.omega <= oblique_max_omega):
            return initial_result
        if landmark_sequence.ndim != 3 or len(landmark_sequence) == 0:
            return initial_result

        mid_hip_x = (
            landmark_sequence[:, LandmarkIndex.LEFT_HIP, 0]
            + landmark_sequence[:, LandmarkIndex.RIGHT_HIP, 0]
        ) * 0.5
        valid = np.isfinite(mid_hip_x) & (mid_hip_x >= 0.0) & (mid_hip_x <= 1.0)
        valid_x = mid_hip_x[valid]
        if len(valid_x) < 2:
            return initial_result

        hip_x_span = float(np.percentile(valid_x, 99) - np.percentile(valid_x, 1))
        resolved_mode = (
            ViewpointMode.LATERAL
            if hip_x_span >= lateral_x_span_threshold
            else ViewpointMode.CORRIDOR
        )
        if resolved_mode == initial_result.mode:
            return initial_result

        return ViewpointClassificationResult(
            mode=resolved_mode,
            omega=initial_result.omega,
            r_shoulder=initial_result.r_shoulder,
            r_thigh=initial_result.r_thigh,
        )