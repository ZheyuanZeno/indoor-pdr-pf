"""[Member B] Offline PDR pipeline producing `StepSequence` from `SensorTrace`."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from src.common.schemas import SensorTrace, StepSequence, wrap_angle

from .attitude import estimate_attitude, heading_from_quaternion, step_heading_increments
from .step_detector import detect_steps
from .step_length import estimate_step_lengths


def integrate_path(
    start_xy: np.ndarray, step_lengths: np.ndarray, headings: np.ndarray
) -> np.ndarray:
    """Dead-reckon `(K+1, 2)` positions from step lengths and absolute headings."""
    moves = step_lengths[:, None] * np.column_stack([np.cos(headings), np.sin(headings)])
    return np.vstack([start_xy, start_xy + np.cumsum(moves, axis=0)])


def run_pdr(trace: SensorTrace, config: Dict[str, Any]) -> StepSequence:
    """Run open-loop PDR. Of the ground truth only the initial pose in `meta` is read."""
    pdr_cfg = config["pdr"]
    gravity = config.get("data", {}).get("gravity", 9.80665)
    start_xy = np.asarray(trace.meta["initial_pos"], dtype=np.float64)
    start_heading = float(trace.meta["initial_heading_rad"])

    quats = estimate_attitude(trace, pdr_cfg)
    events = detect_steps(trace.acc, quats, trace.fs, pdr_cfg, gravity)
    lengths = estimate_step_lengths(events, pdr_cfg)
    heading = heading_from_quaternion(quats, pdr_cfg["heading_sign"])
    increments = step_heading_increments(heading, events.step_indices)
    abs_headings = wrap_angle(start_heading + np.cumsum(increments))

    return StepSequence(
        step_timestamps_ms=trace.abs_timestamps_ms[events.step_indices],
        step_lengths=lengths,
        delta_headings=increments,
        abs_headings=abs_headings,
        raw_pdr_xy=integrate_path(start_xy, lengths, abs_headings),
        initial_pos=start_xy,
        initial_heading=start_heading,
        meta={
            "trace_id": trace.meta.get("trace_id", ""),
            "start_timestamp_ms": int(trace.abs_timestamps_ms[0]),
            "attitude_method": pdr_cfg["attitude_method"],
            "step_detect_method": pdr_cfg["step_detect_method"],
            "step_length_method": pdr_cfg["step_length_method"],
            "n_steps": len(lengths),
            "total_distance_m": float(lengths.sum()),
        },
    )
