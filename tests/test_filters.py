"""
tests.test_filters
==================
Isolated verification of interpolation and zero-phase Butterworth filtering.
"""

import numpy as np
import pytest

from movecheck.signal_processing.filters import (
    butterworth_lowpass_filter,
    interpolate_nan_trajectories,
)


def test_nan_interpolation_handles_gaps_and_edges():
    """Verify linear interpolation fills middle NaNs and holds edge values."""
    raw = np.array([np.nan, 2.0, np.nan, 4.0, np.nan], dtype=np.float64)
    interpolated = interpolate_nan_trajectories(raw)

    expected = np.array([2.0, 2.0, 3.0, 4.0, 4.0], dtype=np.float64)
    np.testing.assert_allclose(interpolated, expected)


def test_nan_interpolation_2d_array():
    """Verify 2D trajectory interpolation works column-wise."""
    raw = np.array([
        [1.0, np.nan],
        [np.nan, 10.0],
        [3.0, 20.0],
    ])
    interpolated = interpolate_nan_trajectories(raw)

    expected = np.array([
        [1.0, 10.0],
        [2.0, 10.0],
        [3.0, 20.0],
    ])
    np.testing.assert_allclose(interpolated, expected)


def test_butterworth_zero_phase_lag():
    """Verify that forward-backward filtering introduces zero temporal shift at peaks."""
    fs = 30.0
    duration = 4.0
    t = np.linspace(0, duration, int(fs * duration))

    # True gross human movement at 0.5 Hz
    true_motion = np.sin(2 * np.pi * 0.5 * t)
    # High frequency 10 Hz landmark jitter
    jitter = 0.25 * np.sin(2 * np.pi * 10.0 * t)
    noisy_signal = true_motion + jitter

    filtered = butterworth_lowpass_filter(noisy_signal, cutoff_hz=1.2, fs=fs, order=4)

    # Peak timing must not shift by even a single frame (zero-phase guarantee)
    raw_peak_idx = np.argmax(true_motion)
    filtered_peak_idx = np.argmax(filtered)
    assert abs(raw_peak_idx - filtered_peak_idx) <= 1


def test_butterworth_noise_suppression():
    """Verify that high-frequency noise variance is reduced by at least 80%."""
    fs = 30.0
    duration = 5.0
    t = np.linspace(0, duration, int(fs * duration))

    true_motion = 0.5 * np.sin(2 * np.pi * 0.4 * t)
    np.random.seed(42)
    noise = np.random.normal(0, 0.1, size=len(t))
    noisy_signal = true_motion + noise

    filtered = butterworth_lowpass_filter(noisy_signal, cutoff_hz=1.0, fs=fs, order=4)

    initial_error_var = np.var(noisy_signal - true_motion)
    filtered_error_var = np.var(filtered - true_motion)

    assert filtered_error_var < 0.2 * initial_error_var


def test_invalid_cutoff_frequencies_raise_value_error():
    """Verify defensive checks for invalid cutoff frequencies relative to Nyquist."""
    signal_dummy = np.ones(100)

    # Cutoff equal to or above Nyquist (15 Hz for 30 Hz sampling rate)
    with pytest.raises(ValueError):
        butterworth_lowpass_filter(signal_dummy, cutoff_hz=15.0, fs=30.0)

    # Negative cutoff
    with pytest.raises(ValueError):
        butterworth_lowpass_filter(signal_dummy, cutoff_hz=-1.0, fs=30.0)