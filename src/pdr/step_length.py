"""[Member B] Step length estimation module."""

from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np

from .step_detector import StepEvents


def weinberg_length(acc_peak: np.ndarray, acc_valley: np.ndarray, gain: float) -> np.ndarray:
    """Weinberg model `K * (a_max - a_min)^(1/4)` with accelerations in m/s^2."""
    return gain * np.maximum(acc_peak - acc_valley, 0.0) ** 0.25


def linear_length(
    acc_peak: np.ndarray, step_freq: np.ndarray, params: Sequence[float]
) -> np.ndarray:
    """Linear model `c1 * (a_max - g) + c2 * f + c3`; `acc_peak` is already gravity-free."""
    c1, c2, c3 = params
    return c1 * acc_peak + c2 * step_freq + c3


def estimate_step_lengths(events: StepEvents, pdr_cfg: Dict[str, Any]) -> np.ndarray:
    """Estimate step lengths with the configured model and clamp them to human limits."""
    method = pdr_cfg["step_length_method"]
    if method == "weinberg":
        lengths = weinberg_length(events.acc_peak, events.acc_valley, pdr_cfg["weinberg_gain"])
    elif method == "linear_freq_acc":
        lengths = linear_length(events.acc_peak, events.step_freq, pdr_cfg["linear_step_params"])
    else:
        raise ValueError(f"Unknown step_length_method: {method}")
    return np.clip(lengths, pdr_cfg["min_step_length_m"], pdr_cfg["max_step_length_m"])
