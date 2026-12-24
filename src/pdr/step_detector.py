"""[Member B] Offline step detection module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
from scipy import signal

from .attitude import quaternion_to_matrix


@dataclass
class StepEvents:
    """Detected steps; accelerations are gravity-free and in m/s^2."""

    step_indices: np.ndarray  # (K,) int64, sample index of each step peak
    acc_peak: np.ndarray      # (K,) float64
    acc_valley: np.ndarray    # (K,) float64
    step_freq: np.ndarray     # (K,) float64, Hz


def lowpass(data: np.ndarray, fs: float, cutoff_hz: float, order: int) -> np.ndarray:
    """Zero-phase Butterworth low-pass filter."""
    b, a = signal.butter(order, cutoff_hz, btype="low", fs=fs)
    return signal.filtfilt(b, a, data)


def _enforce_min_interval(peaks: np.ndarray, values: np.ndarray, min_gap: float) -> np.ndarray:
    """Keep the stronger of two peaks closer than `min_gap` samples."""
    kept: list[int] = []
    for peak in peaks:
        if kept and peak - kept[-1] < min_gap:
            if values[peak] > values[kept[-1]]:
                kept[-1] = int(peak)
        else:
            kept.append(int(peak))
    return np.asarray(kept, dtype=np.int64)


def _zero_crossing_peaks(wave: np.ndarray, threshold: float) -> np.ndarray:
    """Maximum of every positive lobe that exceeds `threshold`."""
    positive = np.pad((wave > 0.0).astype(np.int8), 1)
    edges = np.diff(positive)
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    peaks = [lo + int(np.argmax(wave[lo:hi])) for lo, hi in zip(starts, stops)]
    return np.asarray([p for p in peaks if wave[p] > threshold], dtype=np.int64)


def _build_events(wave: np.ndarray, peaks: np.ndarray, fs: float, gravity: float) -> StepEvents:
    """Pair each peak with the valley that follows it and derive the step frequency."""
    if len(peaks) == 0:
        empty = np.empty(0)
        return StepEvents(np.empty(0, dtype=np.int64), empty, empty, empty)
    default_gap = int(np.median(np.diff(peaks))) if len(peaks) > 1 else int(0.55 * fs)
    ends = np.append(peaks[1:], min(peaks[-1] + default_gap, len(wave)))
    # A long pause must not contribute its own noise, hence the 1 s search limit.
    ends = np.minimum(ends, peaks + int(fs))
    valleys = np.array([wave[lo : max(hi, lo + 1)].min() for lo, hi in zip(peaks, ends)])
    gaps = np.diff(peaks, prepend=peaks[0] - default_gap) / fs
    return StepEvents(peaks, wave[peaks] * gravity, valleys * gravity, 1.0 / gaps)


def detect_steps(
    acc: np.ndarray,
    quats: np.ndarray,
    fs: float,
    pdr_cfg: Dict[str, Any],
    gravity: float = 9.80665,
) -> StepEvents:
    """Detect steps with the configured method.

    `zero_crossing` uses the acceleration magnitude; `vertical_peak` uses acceleration
    projected on the vertical axis. Both work on the low-passed signal in units of g.
    """
    method = pdr_cfg["step_detect_method"]
    if method == "zero_crossing":
        raw = np.linalg.norm(acc, axis=1)
    elif method == "vertical_peak":
        raw = np.einsum("ij,ij->i", quaternion_to_matrix(quats)[:, 2, :], acc)
    else:
        raise ValueError(f"Unknown step_detect_method: {method}")

    wave = lowpass(raw / gravity, fs, pdr_cfg["lowpass_cutoff_hz"], pdr_cfg["lowpass_order"])
    wave -= wave.mean()
    threshold, min_gap = pdr_cfg["acc_threshold"], pdr_cfg["min_step_interval_s"] * fs
    if method == "zero_crossing":
        peaks = _enforce_min_interval(_zero_crossing_peaks(wave, threshold), wave, min_gap)
    else:
        peaks, _ = signal.find_peaks(wave, height=threshold, distance=max(1, round(min_gap)))
    return _build_events(wave, peaks.astype(np.int64), fs, gravity)
