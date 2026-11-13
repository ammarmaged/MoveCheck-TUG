"""
movecheck.pose.pose_tracker
===========================
Modern MediaPipe Tasks PoseLandmarker implementation for extracting 33 anatomical landmarks.
"""

from enum import IntEnum
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union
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


def preprocess_frame_for_pose(
    frame_bgr: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid_size: Sequence[int] = (8, 8),
    sharpen_weight: float = 0.35,
    blur_ksize: Sequence[int] = (5, 5),
    blur_sigma: float = 1.0,
    clahe: Optional[cv2.CLAHE] = None,
    return_rgb: bool = False,
) -> np.ndarray:
    """
    Enhances subtle fabric folds and foot-hemline edge gradients in CIE LAB space.

    Applies local contrast enhancement (CLAHE) and overflow-safe unsharp masking
    strictly to the L (Luminance) channel, leaving chromaticity (A, B) intact so
    skin-tone priors used by BlazePose are preserved.

    Args:
        frame_bgr: Raw input frame in BGR uint8 format with shape (H, W, 3).
        clip_limit: CLAHE contrast clip threshold (default 2.5).
        tile_grid_size: CLAHE grid dimensions (default (8, 8)).
        sharpen_weight: Unsharp mask residual multiplier (default 0.35).
        blur_ksize: Gaussian smoothing kernel size (default (5, 5)).
        blur_sigma: Gaussian smoothing standard deviation (default 1.0).
        clahe: Optional pre-allocated cv2.CLAHE instance to reuse across frames.
        return_rgb: If True, returns RGB output directly for MediaPipe ingestion.

    Returns:
        Enhanced uint8 frame of shape (H, W, 3) in BGR (or RGB if return_rgb=True).
    """
    if not isinstance(frame_bgr, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray, got {type(frame_bgr)}")

    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError(
            f"Expected 3-channel image (H, W, 3), got shape {frame_bgr.shape}"
        )

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    # Local contrast enhancement on Luminance channel only
    if clahe is None:
        grid = (int(tile_grid_size[0]), int(tile_grid_size[1]))
        clahe_op = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=grid)
    else:
        clahe_op = clahe
    l_enhanced = clahe_op.apply(l_channel)

    # Overflow-safe unsharp mask: L_enhanced + w * (L_enhanced - L_blurred)
    if sharpen_weight > 0.0:
        ksize = (int(blur_ksize[0]), int(blur_ksize[1]))
        l_blurred = cv2.GaussianBlur(
            l_enhanced, ksize, sigmaX=float(blur_sigma), sigmaY=float(blur_sigma)
        )
        l_sharp = cv2.addWeighted(
            l_enhanced, 1.0 + float(sharpen_weight), l_blurred, -float(sharpen_weight), 0
        )
    else:
        l_sharp = l_enhanced

    lab_sharp = cv2.merge((l_sharp, a_channel, b_channel))
    cvt_code = cv2.COLOR_LAB2RGB if return_rgb else cv2.COLOR_LAB2BGR
    return cv2.cvtColor(lab_sharp, cvt_code)


_LOWER_LIMB_CORE_INDICES = (
    LandmarkIndex.LEFT_HIP,
    LandmarkIndex.RIGHT_HIP,
    LandmarkIndex.LEFT_KNEE,
    LandmarkIndex.RIGHT_KNEE,
)
_LOWER_LIMB_EVAL_INDICES = (
    LandmarkIndex.LEFT_HIP,
    LandmarkIndex.RIGHT_HIP,
    LandmarkIndex.LEFT_KNEE,
    LandmarkIndex.RIGHT_KNEE,
    LandmarkIndex.LEFT_ANKLE,
    LandmarkIndex.RIGHT_ANKLE,
)


def _normalize_enhance_mode(mode: Union[str, bool]) -> str:
    """Normalizes contrast pre-processing mode to 'auto', 'always', or 'off'."""
    if isinstance(mode, bool):
        return "always" if mode else "off"
    normalized = str(mode).strip().lower()
    if normalized in ("auto", "always", "off"):
        return normalized
    if normalized in ("true", "1", "yes"):
        return "always"
    if normalized in ("false", "0", "no"):
        return "off"
    raise ValueError(
        f"Invalid enhance_contrast mode '{mode}'. Expected 'auto', 'always', 'off', or bool."
    )


def _normalize_running_mode(
    mode: Union[str, vision.RunningMode]
) -> vision.RunningMode:
    """Normalizes running mode to MediaPipe RunningMode.IMAGE or RunningMode.VIDEO."""
    if isinstance(mode, vision.RunningMode):
        if mode in (vision.RunningMode.IMAGE, vision.RunningMode.VIDEO):
            return mode
        raise ValueError(
            f"Unsupported RunningMode '{mode}'. PoseTracker supports IMAGE or VIDEO only."
        )
    normalized = str(mode).strip().lower()
    if normalized == "image":
        return vision.RunningMode.IMAGE
    if normalized == "video":
        return vision.RunningMode.VIDEO
    raise ValueError(
        f"Invalid running_mode '{mode}'. Expected 'image' or 'video'."
    )


class PoseTracker:
    """Extracts 33 full-body anatomical landmarks using MediaPipe Tasks PoseLandmarker."""

    def __init__(
        self,
        model_path: Union[str, Path] = "models/pose_landmarker_full.task",
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        running_mode: Union[str, vision.RunningMode] = "image",
        video_fps: float = 30.0,
        enhance_contrast: Union[str, bool] = "auto",
        auto_fallback_vis_threshold: float = 0.50,
        clahe_clip_limit: float = 2.5,
        clahe_tile_grid_size: Sequence[int] = (8, 8),
        sharpen_weight: float = 0.35,
        blur_kernel_size: Sequence[int] = (5, 5),
        blur_sigma: float = 1.0,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model bundle not found at '{model_path}'. "
                "Download it to models/pose_landmarker_full.task before running."
            )

        if float(video_fps) <= 0.0:
            raise ValueError(f"video_fps must be positive, got {video_fps}")

        self.model_path = str(model_path)
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)
        self.running_mode: vision.RunningMode = _normalize_running_mode(running_mode)
        self.video_fps: float = float(video_fps)
        self.enhance_contrast: str = _normalize_enhance_mode(enhance_contrast)
        self.auto_fallback_vis_threshold = float(auto_fallback_vis_threshold)
        self.clahe_clip_limit = float(clahe_clip_limit)
        self.clahe_tile_grid_size: Tuple[int, int] = (
            int(clahe_tile_grid_size[0]),
            int(clahe_tile_grid_size[1]),
        )
        self.sharpen_weight = float(sharpen_weight)
        self.blur_kernel_size: Tuple[int, int] = (
            int(blur_kernel_size[0]),
            int(blur_kernel_size[1]),
        )
        self.blur_sigma = float(blur_sigma)
        self._clahe: Optional[cv2.CLAHE] = (
            cv2.createCLAHE(
                clipLimit=self.clahe_clip_limit,
                tileGridSize=self.clahe_tile_grid_size,
            )
            if self.enhance_contrast != "off"
            else None
        )

        self._last_timestamp_ms: Optional[int] = None
        self._frame_counter: int = 0
        self._detector: Optional[vision.PoseLandmarker] = self._create_landmarker(
            self.running_mode
        )
        self._fallback_detector: Optional[vision.PoseLandmarker] = None

    def _create_landmarker(self, mode: vision.RunningMode) -> vision.PoseLandmarker:
        """Instantiates a MediaPipe PoseLandmarker configured for the requested mode."""
        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mode,
            min_pose_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
            output_segmentation_masks=False,
        )
        return vision.PoseLandmarker.create_from_options(options)

    def _get_fallback_detector(self) -> vision.PoseLandmarker:
        """Lazily initializes an IMAGE-mode detector for contrast-enhanced fallback inference."""
        if self._fallback_detector is None:
            self._fallback_detector = self._create_landmarker(vision.RunningMode.IMAGE)
        return self._fallback_detector

    def _next_timestamp_ms(self, timestamp_ms: Optional[int]) -> int:
        """Guarantees strictly monotonically increasing integer timestamps for VIDEO mode."""
        if timestamp_ms is None:
            ts_ms = int(round(self._frame_counter * (1000.0 / self.video_fps)))
        else:
            ts_ms = max(0, int(timestamp_ms))

        if self._last_timestamp_ms is not None and ts_ms <= self._last_timestamp_ms:
            ts_ms = self._last_timestamp_ms + 1

        self._last_timestamp_ms = ts_ms
        self._frame_counter += 1
        return ts_ms

    @staticmethod
    def _result_to_array(result) -> np.ndarray:
        """Converts MediaPipe PoseLandmarkerResult into a (33, 4) float32 tensor."""
        if not result.pose_landmarks:
            return np.full((33, 4), np.nan, dtype=np.float32)

        primary_pose = result.pose_landmarks[0]
        landmarks = np.empty((33, 4), dtype=np.float32)
        for idx, lm in enumerate(primary_pose):
            landmarks[idx] = [lm.x, lm.y, lm.z, lm.visibility]
        return landmarks

    def _detect_rgb(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Runs stateless IMAGE inference on an RGB frame and returns (33, 4) landmarks."""
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        detector = (
            self._detector
            if self.running_mode == vision.RunningMode.IMAGE
            else self._get_fallback_detector()
        )
        return self._result_to_array(detector.detect(mp_image))

    def _detect_video_rgb(
        self, frame_rgb: np.ndarray, timestamp_ms: Optional[int] = None
    ) -> np.ndarray:
        """Runs stateful VIDEO ROI tracking inference with strictly monotonic timestamps."""
        ts_ms = self._next_timestamp_ms(timestamp_ms)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        return self._result_to_array(self._detector.detect_for_video(mp_image, ts_ms))

    def _needs_contrast_rescue(self, landmarks: np.ndarray) -> bool:
        """Checks whether raw pose detection failed completely or lost core lower-limb visibility."""
        if np.isnan(landmarks).all():
            return True
        core_vis = float(np.mean(landmarks[_LOWER_LIMB_CORE_INDICES, 3]))
        return core_vis < self.auto_fallback_vis_threshold

    def _enhance_to_rgb(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Applies configured CIE LAB + CLAHE + Unsharp Mask pre-processing."""
        return preprocess_frame_for_pose(
            frame_bgr,
            clip_limit=self.clahe_clip_limit,
            tile_grid_size=self.clahe_tile_grid_size,
            sharpen_weight=self.sharpen_weight,
            blur_ksize=self.blur_kernel_size,
            blur_sigma=self.blur_sigma,
            clahe=self._clahe,
            return_rgb=True,
        )

    def _detect_roi_band_rgb(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Crops out empty ceiling/floor margins to detect small/distant subjects on NaN frames."""
        h, w = frame_bgr.shape[:2]
        if h < 64 or w < 64:
            return np.full((33, 4), np.nan, dtype=np.float32)

        y0, y1 = int(0.28 * h), int(0.88 * h)
        x0, x1 = (0, w) if h > w else (int(0.12 * w), int(0.88 * w))
        crop_rgb = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        lm = self._detect_rgb(crop_rgb)
        if np.isnan(lm).all():
            return lm

        cw = float(x1 - x0)
        ch = float(y1 - y0)
        mapped = lm.copy()
        mapped[:, 0] = (x0 + lm[:, 0] * cw) / float(w)
        mapped[:, 1] = (y0 + lm[:, 1] * ch) / float(h)
        mapped[:, 2] = lm[:, 2] * (cw / float(w))
        return mapped

    def extract_landmarks(
        self, frame_bgr: np.ndarray, timestamp_ms: Optional[int] = None
    ) -> np.ndarray:
        """
        Extracts 33 anatomical landmarks from a single BGR frame.

        Args:
            frame_bgr: Input BGR uint8 image with shape (H, W, 3).
            timestamp_ms: Optional frame timestamp in milliseconds for VIDEO mode. If
                omitted in VIDEO mode, monotonic timestamps are synthesized from video_fps.

        Returns:
            np.ndarray of shape (33, 4) containing [x, y, z, visibility].
            If no person is detected, returns all NaNs.
        """
        if not isinstance(frame_bgr, np.ndarray):
            raise TypeError(f"Expected numpy.ndarray, got {type(frame_bgr)}")

        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError(f"Expected 3-channel image (H, W, 3), got shape {frame_bgr.shape}")

        detect_primary = (
            (lambda rgb: self._detect_video_rgb(rgb, timestamp_ms))
            if self.running_mode == vision.RunningMode.VIDEO
            else self._detect_rgb
        )

        if self.enhance_contrast == "always":
            return detect_primary(self._enhance_to_rgb(frame_bgr))

        raw_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        raw_lm = detect_primary(raw_rgb)

        if self.enhance_contrast == "off" or not self._needs_contrast_rescue(raw_lm):
            return raw_lm

        # Confidence-triggered CIE LAB + CLAHE + Unsharp rescue in stateless IMAGE mode
        enh_lm = self._detect_rgb(self._enhance_to_rgb(frame_bgr))

        if np.isnan(raw_lm).all() and np.isnan(enh_lm).all():
            # Final rescue for small/distant subjects (e.g. far chair in tall portrait corridor videos)
            return self._detect_roi_band_rgb(frame_bgr)
        if np.isnan(raw_lm).all():
            return enh_lm
        if np.isnan(enh_lm).all():
            return raw_lm

        raw_eval_vis = float(np.mean(raw_lm[_LOWER_LIMB_EVAL_INDICES, 3]))
        enh_eval_vis = float(np.mean(enh_lm[_LOWER_LIMB_EVAL_INDICES, 3]))
        return enh_lm if enh_eval_vis > raw_eval_vis else raw_lm

    def reset(self) -> None:
        """Resets temporal tracking state and timestamp history for a fresh video stream."""
        self._last_timestamp_ms = None
        self._frame_counter = 0
        if self.running_mode == vision.RunningMode.VIDEO:
            if self._detector is not None:
                self._detector.close()
            self._detector = self._create_landmarker(vision.RunningMode.VIDEO)

    def close(self) -> None:
        if hasattr(self, "_detector") and self._detector is not None:
            self._detector.close()
            self._detector = None
        if hasattr(self, "_fallback_detector") and self._fallback_detector is not None:
            self._fallback_detector.close()
            self._fallback_detector = None

    def __enter__(self) -> "PoseTracker":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()