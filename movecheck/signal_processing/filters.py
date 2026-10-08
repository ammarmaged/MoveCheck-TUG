"""
movecheck.signal_processing.filters
====================================
Zero-lag Butterworth digital filtering and missing-keypoint interpolation
for kinematic coordinate time series.
"""

from typing import Union
import numpy as np
from scipy import signal


def interpolate_nan_trajectories(data: np.ndarray) -> np.ndarray:
    """
    Fills NaN gaps in coordinate trajectories using 1D piecewise linear interpolation.
    
    Leading and trailing NaNs are forward/backward filled with the nearest valid value.

    Args:
        data: 1D array of shape (N,) or 2D array of shape (N, D).

    Returns:
        np.ndarray of identical shape and dtype with NaNs interpolated.
        If all values are NaN, returns the input array unchanged.
    """
    if not isinstance(data, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray, got {type(data)}")

    if data.size == 0:
        return data.copy()

    output = np.copy(data).astype(np.float64)

    if output.ndim == 1:
        return _interpolate_1d(output)
    elif output.ndim == 2:
        for col in range(output.shape[1]):
            output[:, col] = _interpolate_1d(output[:, col])
        return output
    else:
        raise ValueError(f"Expected 1D or 2D array, got {output.ndim}D array.")


def _interpolate_1d(series: np.ndarray) -> np.ndarray:
    """Helper to linearly interpolate a single 1D trajectory."""
    nans = np.isnan(series)
    if not np.any(nans):
        return series

    valid_indices = np.where(~nans)[0]
    if len(valid_indices) == 0:
        return series  # All elements are NaN

    # Linearly interpolate interior points; replicate edges for leading/trailing NaNs
    all_indices = np.arange(len(series))
    series[nans] = np.interp(
        all_indices[nans],
        valid_indices,
        series[valid_indices],
        left=series[valid_indices[0]],
        right=series[valid_indices[-1]],
    )
    return series


def butterworth_lowpass_filter(
    data: np.ndarray,
    cutoff_hz: float = 1.2,
    fs: float = 30.0,
    order: int = 4,
) -> np.ndarray:
    """
    Applies a zero-lag forward-backward Butterworth low-pass filter to landmark trajectories.

    Args:
        data: 1D array of shape (N,) or 2D array of shape (N, D).
        cutoff_hz: Filter cutoff frequency in Hertz (typically 0.8 - 1.5 Hz for TUG kinematics).
        fs: Sampling rate (video frame rate) in Hertz.
        order: Filter order (default: 4th-order).

    Returns:
        np.ndarray: Zero-phase low-pass filtered coordinate array.

    Raises:
        ValueError: If cutoff_hz is invalid relative to Nyquist frequency, or if
            the signal length is too short for the filter order.
    """
    if not isinstance(data, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray, got {type(data)}")

    if fs <= 0.0:
        raise ValueError(f"Sampling frequency fs must be positive, got {fs}")

    nyquist = 0.5 * fs
    if cutoff_hz <= 0.0 or cutoff_hz >= nyquist:
        raise ValueError(
            f"Cutoff frequency ({cutoff_hz} Hz) must be strictly between 0 and Nyquist ({nyquist} Hz)."
        )

    # Clean missing keypoints prior to digital filtering
    clean_data = interpolate_nan_trajectories(data)

    # Minimum signal length required by scipy.signal.filtfilt
    min_len = 3 * (max(order, 1) + 1)
    if len(clean_data) <= min_len:
        raise ValueError(
            f"Signal length ({len(clean_data)}) is too short for filter order {order}. "
            f"Minimum length required is {min_len + 1} frames."
        )

    # Compute normalized digital cutoff frequency
    w_n = cutoff_hz / nyquist
    b, a = signal.butter(order, w_n, btype="low", analog=False)

    # Forward-backward zero-phase filtering
    filtered = signal.filtfilt(b, a, clean_data, axis=0)
    return filtered.astype(data.dtype)