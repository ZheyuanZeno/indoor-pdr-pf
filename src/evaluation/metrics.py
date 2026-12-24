"""[Member A] Trajectory accuracy and constraint-violation evaluation metrics."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from src.map_data.map_model import BaseMapModel


def waypoint_errors(
    timestamps_ms: np.ndarray,
    est_xy: np.ndarray,
    waypoints: np.ndarray,
    skip_first: bool = True,
) -> np.ndarray:
    """Euclidean error at each waypoint, matched to the nearest estimate in time.

    The first waypoint initializes every method, so it is skipped by default to avoid
    counting a guaranteed near-zero error.
    """
    truth = waypoints[1:] if skip_first else waypoints
    gaps = np.abs(np.asarray(timestamps_ms, dtype=np.float64)[None, :] - truth[:, :1])
    return np.hypot(*(np.asarray(est_xy)[np.argmin(gaps, axis=1)] - truth[:, 1:3]).T)


def count_wall_crossings(est_xy: np.ndarray, map_model: BaseMapModel) -> int:
    """Number of trajectory segments that cross a wall."""
    return int(np.count_nonzero(map_model.check_wall_crossing(est_xy[:-1], est_xy[1:])))


def evaluate_trajectory(
    timestamps_ms: np.ndarray,
    est_xy: np.ndarray,
    waypoints: np.ndarray,
    map_model: Optional[BaseMapModel] = None,
) -> Dict[str, float]:
    """Compute the shared accuracy summary for one estimated trajectory."""
    errors = waypoint_errors(timestamps_ms, est_xy, waypoints)
    summary = {
        "mean": float(np.mean(errors)),
        "median": float(np.median(errors)),
        "p95": float(np.percentile(errors, 95)),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "final": float(errors[-1]),
    }
    if map_model is not None:
        summary["wall_crossings"] = count_wall_crossings(est_xy, map_model)
    return summary
