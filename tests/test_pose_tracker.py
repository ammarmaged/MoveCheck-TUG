"""
tests.test_pose_tracker
=======================
Isolated verification of modern MediaPipe Tasks PoseLandmarker.
"""

from pathlib import Path
import cv2
import numpy as np
import pytest

from movecheck.pose.pose_tracker import (
    LandmarkIndex,
    PoseTracker,
    preprocess_frame_for_pose,
)

MODEL_PATH = Path("models/pose_landmarker_full.task")


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Requires downloaded .task model asset")
def test_tracker_initialization():
    """Verify default initialization parameters."""
    with PoseTracker(model_path=MODEL_PATH) as tracker:
        assert tracker.min_detection_confidence == 0.5
        assert tracker.min_tracking_confidence == 0.5


def test_missing_model_raises_error():
    """Verify that a nonexistent model path fails immediately."""
    with pytest.raises(FileNotFoundError):
        PoseTracker(model_path="models/non_existent_file.task")


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Requires downloaded .task model asset")
def test_blank_frame_returns_nan_array():
    """Verify that an empty frame returns (33, 4) NaNs without crashing."""
    blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    with PoseTracker(model_path=MODEL_PATH) as tracker:
        landmarks = tracker.extract_landmarks(blank_frame)

    assert isinstance(landmarks, np.ndarray)
    assert landmarks.shape == (33, 4)
    assert landmarks.dtype == np.float32
    assert np.isnan(landmarks).all()


def test_landmark_indices_integrity():
    """Verify anatomical landmark constants match BlazePose topology."""
    assert LandmarkIndex.LEFT_SHOULDER == 11
    assert LandmarkIndex.RIGHT_SHOULDER == 12
    assert LandmarkIndex.LEFT_HIP == 23
    assert LandmarkIndex.RIGHT_HIP == 24
    assert LandmarkIndex.LEFT_KNEE == 25
    assert LandmarkIndex.RIGHT_KNEE == 26
    assert LandmarkIndex.LEFT_ANKLE == 27
    assert LandmarkIndex.RIGHT_ANKLE == 28
    assert LandmarkIndex.LEFT_HEEL == 29
    assert LandmarkIndex.RIGHT_HEEL == 30
    assert LandmarkIndex.LEFT_FOOT_INDEX == 31
    assert LandmarkIndex.RIGHT_FOOT_INDEX == 32


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Requires downloaded .task model asset")
def test_invalid_input_rejection():
    """Verify defensive handling of invalid input dimensions."""
    with PoseTracker(model_path=MODEL_PATH) as tracker:
        with pytest.raises(TypeError):
            tracker.extract_landmarks("not_an_image")

        with pytest.raises(ValueError):
            tracker.extract_landmarks(np.zeros((480, 640), dtype=np.uint8))


def test_preprocess_frame_preserves_shape_and_dtype():
    """Verify output dimensions, dtype, and BGR/RGB channel swapping."""
    frame_bgr = np.full((120, 160, 3), fill_value=40, dtype=np.uint8)
    frame_bgr[:, 80:, 2] = 90  # Red channel boost on right half

    enhanced_bgr = preprocess_frame_for_pose(frame_bgr, return_rgb=False)
    enhanced_rgb = preprocess_frame_for_pose(frame_bgr, return_rgb=True)

    assert enhanced_bgr.shape == (120, 160, 3)
    assert enhanced_bgr.dtype == np.uint8
    assert enhanced_rgb.shape == (120, 160, 3)
    assert enhanced_rgb.dtype == np.uint8
    # R channel in RGB (index 0) should match R channel in BGR (index 2)
    assert np.allclose(enhanced_rgb[:, :, 0], enhanced_bgr[:, :, 2], atol=1)


def test_preprocess_enhances_low_contrast_dark_fabric_folds():
    """Verify CLAHE + unsharp masking amplifies subtle folds on dark garments."""
    # Use standard video resolution with continuous shadowed fabric folds
    frame = np.full((480, 640, 3), 20, dtype=np.uint8)
    x = np.linspace(0, 4 * np.pi, 300)
    fold_profile = (22 + 6 * np.sin(x)).astype(np.uint8)
    frame[80:420, 170:470] = fold_profile[None, :, None]

    raw_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    enhanced = preprocess_frame_for_pose(frame)
    enh_gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)

    # Dark robe ROI contrast (std dev & dynamic range) should expand substantially
    raw_roi = raw_gray[100:400, 190:450]
    enh_roi = enh_gray[100:400, 190:450]
    assert float(np.std(enh_roi)) > float(np.std(raw_roi)) * 2.0
    assert int(enh_roi.max()) - int(enh_roi.min()) > int(raw_roi.max()) - int(raw_roi.min())


def test_preprocess_unsharp_mask_no_uint8_wraparound():
    """Verify saturation-safe arithmetic prevents uint8 overflow/underflow speckles."""
    # Step edge between near-black (5) and bright (245) triggers underflow with naive uint8 math
    frame = np.full((120, 120, 3), 5, dtype=np.uint8)
    frame[:, 60:] = 245

    enhanced = preprocess_frame_for_pose(frame)
    enh_gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)

    # Dark side near the boundary (col 57-59) must stay dark (no wrap-around spikes >= 200)
    dark_edge_strip = enh_gray[:, 56:60]
    assert int(dark_edge_strip.max()) < 60

    # Bright side near the boundary (col 60-63) must remain bright (no overflow wrap to 0)
    bright_edge_strip = enh_gray[:, 60:64]
    assert int(bright_edge_strip.min()) > 180


def test_preprocess_invalid_inputs():
    """Verify preprocessing validates ndarray type and channel rank."""
    with pytest.raises(TypeError):
        preprocess_frame_for_pose([[0, 0, 0]])  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        preprocess_frame_for_pose(np.zeros((100, 100), dtype=np.uint8))


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Requires downloaded .task model asset")
def test_tracker_contrast_enhancement_modes():
    """Verify PoseTracker honors 'auto', 'always', and 'off' modes and rejects invalid ones."""
    blank_frame = np.zeros((240, 320, 3), dtype=np.uint8)

    with PoseTracker(model_path=MODEL_PATH, enhance_contrast="auto") as tracker_auto:
        assert tracker_auto.enhance_contrast == "auto"
        assert tracker_auto._clahe is not None
        lm_auto = tracker_auto.extract_landmarks(blank_frame)

    with PoseTracker(model_path=MODEL_PATH, enhance_contrast=True) as tracker_on:
        assert tracker_on.enhance_contrast == "always"
        assert tracker_on._clahe is not None
        lm_on = tracker_on.extract_landmarks(blank_frame)

    with PoseTracker(model_path=MODEL_PATH, enhance_contrast=False) as tracker_off:
        assert tracker_off.enhance_contrast == "off"
        assert tracker_off._clahe is None
        lm_off = tracker_off.extract_landmarks(blank_frame)

    with pytest.raises(ValueError):
        PoseTracker(model_path=MODEL_PATH, enhance_contrast="invalid_mode")

    assert lm_auto.shape == (33, 4) and np.isnan(lm_auto).all()
    assert lm_on.shape == (33, 4) and np.isnan(lm_on).all()
    assert lm_off.shape == (33, 4) and np.isnan(lm_off).all()


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Requires downloaded .task model asset")
def test_auto_mode_triggers_contrast_rescue_only_on_failure_or_low_vis():
    """Verify auto fallback invokes enhanced inference on NaN / low-visibility frames."""
    blank_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    good_lm = np.full((33, 4), 0.85, dtype=np.float32)
    low_lm = np.full((33, 4), 0.25, dtype=np.float32)
    rescued_lm = np.full((33, 4), 0.72, dtype=np.float32)
    nan_lm = np.full((33, 4), np.nan, dtype=np.float32)

    with PoseTracker(model_path=MODEL_PATH, enhance_contrast="auto") as tracker:
        # 1. Good raw frame -> only 1 inference pass, keeps raw_lm
        calls = []

        def mock_detect_good(rgb):
            calls.append(rgb.shape)
            return good_lm

        tracker._detect_rgb = mock_detect_good  # type: ignore[method-assign]
        out_good = tracker.extract_landmarks(blank_frame)
        assert len(calls) == 1
        assert np.allclose(out_good, good_lm)

        # 2. Failed raw frame (NaN) -> 2nd pass runs preprocessed frame and rescues
        seq_fail = iter([nan_lm, rescued_lm])
        tracker._detect_rgb = lambda _rgb: next(seq_fail)  # type: ignore[method-assign]
        out_rescued = tracker.extract_landmarks(blank_frame)
        assert np.allclose(out_rescued, rescued_lm)

        # 3. Low-visibility raw frame -> 2nd pass runs preprocessed frame and picks higher vis
        seq_low = iter([low_lm, rescued_lm])
        tracker._detect_rgb = lambda _rgb: next(seq_low)  # type: ignore[method-assign]
        out_upgraded = tracker.extract_landmarks(blank_frame)
        assert np.allclose(out_upgraded, rescued_lm)


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Requires downloaded .task model asset")
def test_video_mode_monotonic_timestamps_and_reset():
    """Verify RunningMode.VIDEO handles blank frames, clamps timestamps, and resets cleanly."""
    from mediapipe.tasks.python import vision

    blank_frame = np.zeros((240, 320, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        PoseTracker(model_path=MODEL_PATH, running_mode="live_stream")
    with pytest.raises(ValueError):
        PoseTracker(model_path=MODEL_PATH, running_mode="video", video_fps=0.0)

    with PoseTracker(
        model_path=MODEL_PATH,
        running_mode="video",
        video_fps=30.0,
        enhance_contrast="off",
    ) as tracker:
        assert tracker.running_mode == vision.RunningMode.VIDEO
        # Duplicate / out-of-order timestamps should clamp to strictly increasing ms
        assert tracker._next_timestamp_ms(None) == 0
        assert tracker._next_timestamp_ms(0) == 1
        assert tracker._next_timestamp_ms(1) == 2
        assert tracker._next_timestamp_ms(50) == 50

        lm = tracker.extract_landmarks(blank_frame)
        assert lm.shape == (33, 4)
        assert np.isnan(lm).all()

        tracker.reset()
        assert tracker._last_timestamp_ms is None
        assert tracker._frame_counter == 0
        assert tracker._next_timestamp_ms(None) == 0


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Requires downloaded .task model asset")
def test_video_mode_auto_fallback_rescues_dropped_frame():
    """Verify VIDEO mode delegates dropped/low-vis frames to lazy IMAGE CLAHE fallback."""
    blank_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    nan_lm = np.full((33, 4), np.nan, dtype=np.float32)
    rescued_lm = np.full((33, 4), 0.78, dtype=np.float32)

    with PoseTracker(
        model_path=MODEL_PATH,
        running_mode="video",
        enhance_contrast="auto",
    ) as tracker:
        tracker._detect_video_rgb = lambda _rgb, _ts=None: nan_lm  # type: ignore[method-assign]
        tracker._detect_rgb = lambda _rgb: rescued_lm  # type: ignore[method-assign]
        out = tracker.extract_landmarks(blank_frame, timestamp_ms=33)
        assert np.allclose(out, rescued_lm)


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Requires downloaded .task model asset")
def test_roi_band_fallback_maps_coordinates_back_to_full_frame():
    """Verify ROI band fallback activates when full-frame passes return NaN and maps coordinates cleanly."""
    portrait_frame = np.zeros((1000, 500, 3), dtype=np.uint8)
    nan_lm = np.full((33, 4), np.nan, dtype=np.float32)
    crop_lm = np.full((33, 4), 0.5, dtype=np.float32)
    crop_lm[:, 3] = 0.9

    with PoseTracker(model_path=MODEL_PATH, running_mode="image", enhance_contrast="auto") as tracker:
        # 1st call (raw full) -> NaN, 2nd call (enhanced full) -> NaN, 3rd call (ROI band y=280..880) -> crop_lm
        calls = iter([nan_lm, nan_lm, crop_lm])
        tracker._detect_rgb = lambda _rgb: next(calls)  # type: ignore[method-assign]
        out = tracker.extract_landmarks(portrait_frame)

    # Full-frame y for crop center 0.5 over y in [280, 880) of H=1000 -> (280 + 0.5 * 600) / 1000 = 0.58
    assert np.allclose(out[:, 0], 0.5, atol=1e-4)
    assert np.allclose(out[:, 1], 0.58, atol=1e-4)
    assert np.allclose(out[:, 3], 0.9, atol=1e-4)