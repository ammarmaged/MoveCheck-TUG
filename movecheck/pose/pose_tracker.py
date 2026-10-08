"""
movecheck.pose.pose_tracker
===========================
Modern MediaPipe Tasks PoseLandmarker implementation for extracting 33 anatomical landmarks.
"""

from enum import IntEnum
from pathlib import Path
from typing import Optional, Union
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np


class LandmarkIndex(IntEnum):
    """MediaPipe BlazePose 33-landmark anatomical indices."""
    NOSE = 0
    LEFT_EYE_INNER = 1
    LEFT_EYE = 2
    LEFT_EYE_OUTER = 3
    RIGHT_EYE_INNER = 4
    RIGHT_EYE = 5
    RIGHT_EYE_OUTER = 6
    LEFT_EAR = 7
    RIGHT_EAR = 8
    MOUTH_LEFT = 9
    MOUTH_RIGHT = 10
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_PINKY = 17
    RIGHT_PINKY = 18
    LEFT_INDEX = 19
    RIGHT_INDEX = 20
    LEFT_THUMB = 21
    RIGHT_THUMB = 22
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    LEFT_HEEL = 29
    RIGHT_HEEL = 30
    LEFT_FOOT_INDEX = 31
    RIGHT_FOOT_INDEX = 32


class PoseTracker:
    """Extracts 33 full-body anatomical landmarks using MediaPipe Tasks PoseLandmarker."""

    def __init__(
        self,
        model_path: Union[str, Path] = "models/pose_landmarker_full.task",
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model bundle not found at '{model_path}'. "
                "Download it to models/pose_landmarker_full.task before running."
            )

        self.model_path = str(model_path)
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence

        # Configure MediaPipe Tasks
        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            min_pose_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
            output_segmentation_masks=False,
        )
        self._detector = vision.PoseLandmarker.create_from_options(options)

    def extract_landmarks(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Extracts 33 anatomical landmarks from a single BGR frame.

        Returns:
            np.ndarray of shape (33, 4) containing [x, y, z, visibility].
            If no person is detected, returns all NaNs.
        """
        if not isinstance(frame_bgr, np.ndarray):
            raise TypeError(f"Expected numpy.ndarray, got {type(frame_bgr)}")

        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError(f"Expected 3-channel image (H, W, 3), got shape {frame_bgr.shape}")

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        result = self._detector.detect(mp_image)

        if not result.pose_landmarks:
            return np.full((33, 4), np.nan, dtype=np.float32)

        # First detected person
        primary_pose = result.pose_landmarks[0]
        landmarks = np.empty((33, 4), dtype=np.float32)
        for idx, lm in enumerate(primary_pose):
            landmarks[idx] = [lm.x, lm.y, lm.z, lm.visibility]

        return landmarks

    def close(self) -> None:
        if hasattr(self, "_detector") and self._detector is not None:
            self._detector.close()

    def __enter__(self) -> "PoseTracker":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()