"""
movecheck.calibration.resting_buffer
====================================
State 0 resting window accumulator and adaptive statistical noise profiling
(Median + k * MAD) for personalized TUG start/end event detection.
"""

from dataclasses import dataclass
from typing import List, Optional
import numpy as np

from movecheck.calibration.viewpoint_classifier import (
    ViewpointClassifier,
    ViewpointClassificationResult,
)
from movecheck.pose.pose_tracker import LandmarkIndex
from movecheck.signal_processing.normalizer import (
    compute_torso_length,
    compute_trunk_angle,
)


@dataclass(frozen=True)
class CalibrationProfile:
    """Patient-specific baseline parameters extracted during State 0."""
    baseline_torso_length: float
    baseline_hip_y: float
    hip_y_mad: float
    baseline_trunk_angle: float
    trunk_angle_mad: float
    hip_start_threshold: float
    trunk_start_threshold: float
    viewpoint: ViewpointClassificationResult


class RestingBuffer:
    """Accumulates the initial seated resting frames to build a calibration profile."""

    def __init__(
        self,
        buffer_size: int = 30,
        k_hip: float = 3.0,
        k_trunk: float = 3.0,
        classifier: Optional[ViewpointClassifier] = None,
    ) -> None:
        """
        Args:
            buffer_size: Number of resting frames required (typically 30-60 frames).
            k_hip: MAD multiplier for upward vertical hip movement threshold.
            k_trunk: MAD multiplier for forward trunk lean threshold.
            classifier: ViewpointClassifier instance.
        """
        self.buffer_size = buffer_size
        self.k_hip = k_hip
        self.k_trunk = k_trunk
        self.classifier = classifier or ViewpointClassifier()
        self._frames: List[np.ndarray] = []

    def add_frame(self, landmarks: np.ndarray) -> bool:
        """
        Adds a landmark frame. Returns True if the buffer has reached capacity.
        """
        if not np.isnan(landmarks).all():
            self._frames.append(landmarks.copy())
        return len(self._frames) >= self.buffer_size

    @property
    def is_full(self) -> bool:
        return len(self._frames) >= self.buffer_size

    def compute_profile(self) -> CalibrationProfile:
        """
        Computes baseline statistics (Median and MAD) across accumulated resting frames.

        Raises:
            RuntimeError: If called before buffer contains at least buffer_size frames.
        """
        if len(self._frames) < self.buffer_size:
            raise RuntimeError(
                f"Buffer incomplete: contains {len(self._frames)}/{self.buffer_size} frames."
            )

        frames_arr = np.array(self._frames[: self.buffer_size])  # Shape: (N, 33, 4)

        # 1. Torso Length Baseline
        torso_lengths = np.array([compute_torso_length(f) for f in frames_arr], dtype=np.float64)
        baseline_torso = float(np.nanmedian(torso_lengths))

        # 2. Mid-Hip Vertical (Y) Coordinates (in image space, 0 is top, 1 is bottom)
        left_hip_y = frames_arr[:, LandmarkIndex.LEFT_HIP, 1]
        right_hip_y = frames_arr[:, LandmarkIndex.RIGHT_HIP, 1]
        mid_hip_y = (left_hip_y + right_hip_y) / 2.0

        baseline_hip_y = float(np.nanmedian(mid_hip_y))
        hip_y_mad = float(np.nanmedian(np.abs(mid_hip_y - baseline_hip_y)))

        # 3. Trunk Angle Baseline (converted to NumPy array for element-wise subtraction)
        trunk_angles = np.array([compute_trunk_angle(f) for f in frames_arr], dtype=np.float64)
        baseline_trunk = float(np.nanmedian(trunk_angles))
        trunk_mad = float(np.nanmedian(np.abs(trunk_angles - baseline_trunk)))

        # Set minimum noise floor so low noise doesn't cause hair-trigger thresholds
        effective_hip_mad = max(hip_y_mad, 0.002)
        effective_trunk_mad = max(trunk_mad, 0.5)

        # Thresholds:
        # Rising means moving UP in image space -> hip Y decreases
        hip_start_threshold = baseline_hip_y - (self.k_hip * effective_hip_mad)
        # Trunk leaning forward means angle increases relative to vertical
        trunk_start_threshold = baseline_trunk + (self.k_trunk * effective_trunk_mad)

        # 4. Viewpoint Classification
        viewpoint = self.classifier.classify_sequence(frames_arr)

        return CalibrationProfile(
            baseline_torso_length=baseline_torso,
            baseline_hip_y=baseline_hip_y,
            hip_y_mad=hip_y_mad,
            baseline_trunk_angle=baseline_trunk,
            trunk_angle_mad=trunk_mad,
            hip_start_threshold=hip_start_threshold,
            trunk_start_threshold=trunk_start_threshold,
            viewpoint=viewpoint,
        )

    def reset(self) -> None:
        self._frames.clear()