"""Tests for movecheck.capture.video_reader."""

import cv2
import numpy as np
import pytest
from movecheck.capture.video_reader import VideoReader


@pytest.fixture
def dummy_video(tmp_path):
    """Generates a temporary 2-second 30 FPS test video."""
    video_file = tmp_path / "test_clip.mp4"
    width, height, fps = 640, 480, 30.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(video_file), fourcc, fps, (width, height))

    # Write 60 synthetic frames
    for i in range(60):
        frame = np.full((height, width, 3), fill_value=i * 4, dtype=np.uint8)
        out.write(frame)
    out.release()

    return video_file


def test_video_reader_metadata(dummy_video):
    reader = VideoReader(dummy_video)
    assert reader.width == 640
    assert reader.height == 480
    assert reader.fps == pytest.approx(30.0, rel=1e-2)
    assert reader.total_frames == 60
    assert reader.duration_sec == pytest.approx(2.0, rel=1e-2)


def test_video_reader_frame_iteration(dummy_video):
    reader = VideoReader(dummy_video)
    frames_read = 0
    previous_timestamp = -1.0

    for idx, timestamp, frame in reader.frames():
        assert idx == frames_read
        assert timestamp > previous_timestamp
        assert frame.shape == (480, 640, 3)
        assert frame.dtype == np.uint8
        
        previous_timestamp = timestamp
        frames_read += 1

    assert frames_read == 60


def test_missing_video_raises_error():
    with pytest.raises(FileNotFoundError):
        VideoReader("non_existent_path.mp4")