"""
movecheck.capture.video_reader
==============================
Video ingestion module for decoding frames, extracting container metadata,
and streaming frames with monotonic timestamps.
"""

from pathlib import Path
from typing import Generator, Tuple, Union
import cv2
import numpy as np


class VideoReader:
    """Reads video files frame-by-frame with precise timestamp indexing."""

    def __init__(self, video_path: Union[str, Path]) -> None:
        self.video_path = Path(video_path)
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")

        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: {self.video_path}")

        # Enable automatic container orientation (e.g. smartphone portrait rotation metadata)
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)

        self.width: int = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height: int = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Guard against zero/unreadable FPS metadata
        nominal_fps = cap.get(cv2.CAP_PROP_FPS)
        self.fps: float = float(nominal_fps) if nominal_fps and nominal_fps > 0 else 30.0

        self.total_frames: int = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration_sec: float = (
            float(self.total_frames / self.fps) if self.fps > 0 else 0.0
        )

        cap.release()
        self._active_cap: Union[cv2.VideoCapture, None] = None

    def frames(self) -> Generator[Tuple[int, float, np.ndarray], None, None]:
        """
        Yields:
            Tuple of (frame_index, timestamp_seconds, frame_bgr)
        """
        self._active_cap = cv2.VideoCapture(str(self.video_path))
        self._active_cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        frame_idx = 0

        try:
            while self._active_cap.isOpened():
                ret, frame = self._active_cap.read()
                if not ret or frame is None:
                    break

                # Prefer native container position; fall back to calculated frame timing
                pos_msec = self._active_cap.get(cv2.CAP_PROP_POS_MSEC)
                timestamp_sec = (
                    (pos_msec / 1000.0) if pos_msec > 0 else (frame_idx / self.fps)
                )

                yield frame_idx, float(timestamp_sec), frame
                frame_idx += 1
        finally:
            if self._active_cap is not None:
                self._active_cap.release()
                self._active_cap = None

    def read_frames(self) -> Generator[Tuple[int, float, np.ndarray], None, None]:
        """Alias for frames() to ensure backward compatibility."""
        return self.frames()

    def __iter__(self) -> Generator[Tuple[int, float, np.ndarray], None, None]:
        """Allows direct iteration: for idx, t, frame in reader:"""
        return self.frames()

    @property
    def frame_count(self) -> int:
        """Alias for total_frames."""
        return self.total_frames

    @property
    def duration(self) -> float:
        """Alias for duration_sec."""
        return self.duration_sec

    def close(self) -> None:
        """Release underlying OpenCV VideoCapture resources if open."""
        if self._active_cap is not None:
            self._active_cap.release()
            self._active_cap = None

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()