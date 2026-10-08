"""Video ingestion module for decoding frames and timestamps."""

from pathlib import Path
from typing import Generator, Tuple
import cv2
import numpy as np


class VideoReader:
    """Reads video files frame-by-frame with precise timestamp indexing."""

    def __init__(self, video_path: str | Path) -> None:
        self.video_path = Path(video_path)
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")

        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: {self.video_path}")

        self.width: int = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height: int = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Guard against zero/unreadable FPS metadata
        nominal_fps = cap.get(cv2.CAP_PROP_FPS)
        self.fps: float = float(nominal_fps) if nominal_fps and nominal_fps > 0 else 30.0
        
        self.total_frames: int = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration_sec: float = self.total_frames / self.fps if self.fps > 0 else 0.0
        
        cap.release()

    def frames(self) -> Generator[Tuple[int, float, np.ndarray], None, None]:
        """
        Yields:
            Tuple of (frame_index, timestamp_seconds, frame_bgr)
        """
        cap = cv2.VideoCapture(str(self.video_path))
        frame_idx = 0

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                # Prefer native millisecond position; fall back to index / FPS
                pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                timestamp_sec = (pos_msec / 1000.0) if pos_msec > 0 else (frame_idx / self.fps)

                yield frame_idx, timestamp_sec, frame
                frame_idx += 1
        finally:
            cap.release()