"""
movecheck.signal_processing.normalizer
======================================
Anthropometric scale normalization and trunk inclination angle calculations
for monocular 2D keypoint trajectories.
"""

from typing import Union
import numpy as np

from movecheck.pose.pose_tracker import LandmarkIndex


def calculate_midpoint(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Computes the 2D spatial midpoint between two anatomical landmarks."""
    return (p1[:2] + p2[:2]) / 2.0


def compute_torso_length(landmarks: np.ndarray) -> float:
    """
    Calculates the 2D Euclidean torso length between mid-shoulder and mid-hip.

    Args:
        landmarks: Single frame array of shape (33, 3) or (33, 4).

    Returns:
        float: Torso length in normalized coordinate units.

    Raises:
        ValueError: If landmark array dimensions are invalid or keypoints contain NaNs.
    """
    if not isinstance(landmarks, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray, got {type(landmarks)}")

    if landmarks.ndim != 2 or landmarks.shape[0] < 25:
        raise ValueError(f"Expected landmark array of shape (33, >=2), got {landmarks.shape}")

    left_shoulder = landmarks[LandmarkIndex.LEFT_SHOULDER, :2]
    right_shoulder = landmarks[LandmarkIndex.RIGHT_SHOULDER, :2]
    left_hip = landmarks[LandmarkIndex.LEFT_HIP, :2]
    right_hip = landmarks[LandmarkIndex.RIGHT_HIP, :2]

    if np.isnan([left_shoulder, right_shoulder, left_hip, right_hip]).any():
        return np.nan

    mid_shoulder = calculate_midpoint(left_shoulder, right_shoulder)
    mid_hip = calculate_midpoint(left_hip, right_hip)

    torso_len = float(np.linalg.norm(mid_shoulder - mid_hip))
    return torso_len


def compute_trunk_angle(landmarks: np.ndarray) -> float:
    """
    Calculates the trunk inclination angle (in degrees) relative to vertical.

    In image space:
      - (0, 0) is top-left, with +Y pointing downward.
      - A perfectly upright seated torso has an angle near 0.0 degrees.
      - Leaning forward to stand tilts the vector, increasing this angle.

    Args:
        landmarks: Single frame array of shape (33, >=2).

    Returns:
        float: Trunk angle in degrees [0, 180]. Returns np.nan if landmarks are missing.
    """
    if landmarks.ndim != 2 or landmarks.shape[0] < 25:
        raise ValueError(f"Expected landmark array of shape (33, >=2), got {landmarks.shape}")

    left_shoulder = landmarks[LandmarkIndex.LEFT_SHOULDER, :2]
    right_shoulder = landmarks[LandmarkIndex.RIGHT_SHOULDER, :2]
    left_hip = landmarks[LandmarkIndex.LEFT_HIP, :2]
    right_hip = landmarks[LandmarkIndex.RIGHT_HIP, :2]

    if np.isnan([left_shoulder, right_shoulder, left_hip, right_hip]).any():
        return np.nan

    mid_shoulder = calculate_midpoint(left_shoulder, right_shoulder)
    mid_hip = calculate_midpoint(left_hip, right_hip)

    # Vector pointing from hip up toward shoulder
    dx = mid_shoulder[0] - mid_hip[0]
    dy = mid_shoulder[1] - mid_hip[1]  # Negative in image coordinates when upright

    # Trunk angle relative to the upward vertical vector (dx=0, dy=-1)
    trunk_vector = np.array([dx, dy])
    upward_vertical = np.array([0.0, -1.0])

    norm_product = np.linalg.norm(trunk_vector) * np.linalg.norm(upward_vertical)
    if norm_product == 0.0:
        return 0.0

    cosine_angle = np.dot(trunk_vector, upward_vertical) / norm_product
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)

    angle_deg = float(np.degrees(np.arccos(cosine_angle)))
    return angle_deg


def normalize_displacement(
    displacement: Union[float, np.ndarray],
    reference_scale: float,
) -> Union[float, np.ndarray]:
    """
    Scales a pixel/coordinate displacement relative to the baseline torso length.

    Args:
        displacement: Scalar or array of displacements.
        reference_scale: Baseline torso length (L_torso) established during calibration.

    Returns:
        Normalized dimensionless displacement.
    """
    if reference_scale <= 0.0 or np.isnan(reference_scale):
        raise ValueError(f"reference_scale must be positive and non-NaN, got {reference_scale}")

    return displacement / reference_scale