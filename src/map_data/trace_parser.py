"""[Member A] Microsoft Indoor Location Competition 2.0 raw trace parser.

Parses tab-delimited logs, cleans the asynchronous IMU streams and interpolates them
onto one uniform time axis, returning a `SensorTrace`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from src.common.schemas import SensorTrace

PathLike = Union[str, Path]

# Sensor type -> largest physically plausible absolute reading (SI units / uT).
_VECTOR_LIMITS: Dict[str, float] = {
    "TYPE_ACCELEROMETER": 160.0,
    "TYPE_GYROSCOPE": 40.0,
    "TYPE_MAGNETIC_FIELD": 5000.0,
}
_ROTATION = "TYPE_ROTATION_VECTOR"
_WAYPOINT = "TYPE_WAYPOINT"


def _rotation_to_quaternion(values: List[float]) -> List[float]:
    """Convert Android rotation-vector values to `[w, x, y, z]`.

    The fourth column is either the quaternion scalar or, in the public dataset, the
    sensor accuracy flag. It is only used as `w` when it completes a unit quaternion.
    """
    x, y, z = values[:3]
    vec_sq = x * x + y * y + z * z
    if len(values) >= 4 and abs(vec_sq + values[3] ** 2 - 1.0) < 0.02:
        return [values[3], x, y, z]
    return [float(np.sqrt(max(0.0, 1.0 - vec_sq))), x, y, z]


def _read_streams(path: Path) -> Dict[str, np.ndarray]:
    """Read the needed record types as arrays `[timestamp_ms, values...]`."""
    rows: Dict[str, List[List[float]]] = {
        name: [] for name in (*_VECTOR_LIMITS, _ROTATION, _WAYPOINT)
    }
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            parts = line.strip().split("\t")
            if len(parts) < 4 or parts[1] not in rows:
                continue
            kind = parts[1]
            try:
                stamp = float(int(parts[0]))
                if kind == _WAYPOINT:
                    values = [float(parts[2]), float(parts[3])]
                elif kind == _ROTATION:
                    values = _rotation_to_quaternion([float(v) for v in parts[2:6]])
                else:
                    values = [float(parts[2]), float(parts[3]), float(parts[4])]
            except (ValueError, IndexError):
                continue  # truncated or corrupted log line
            rows[kind].append([stamp, *values])

    widths = {_WAYPOINT: 3, _ROTATION: 5}
    return {
        kind: np.asarray(data, dtype=np.float64).reshape(-1, widths.get(kind, 4))
        for kind, data in rows.items()
    }


def _clean(stream: np.ndarray, limit: float = np.inf) -> np.ndarray:
    """Drop non-finite/implausible samples, sort by time and remove duplicate stamps."""
    valid = np.isfinite(stream).all(axis=1) & (np.abs(stream[:, 1:]) <= limit).all(axis=1)
    stream = stream[valid]
    _, unique_idx = np.unique(stream[:, 0], return_index=True)
    return stream[unique_idx]


def _interpolate(stream: np.ndarray, grid_ms: np.ndarray) -> np.ndarray:
    """Linearly interpolate every column of `stream` at `grid_ms`."""
    return np.column_stack(
        [np.interp(grid_ms, stream[:, 0], column) for column in stream[:, 1:].T]
    )


def _interpolate_quaternion(stream: np.ndarray, grid_ms: np.ndarray) -> np.ndarray:
    """Interpolate quaternions after sign alignment, then renormalize."""
    quats = stream[:, 1:].copy()
    flips = np.where(np.sum(quats[1:] * quats[:-1], axis=1) < 0.0, -1.0, 1.0)
    quats[1:] *= np.cumprod(flips)[:, None]
    out = _interpolate(np.column_stack([stream[:, 0], quats]), grid_ms)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def _initial_heading(waypoints: np.ndarray) -> float:
    """Heading from the first waypoint to the second one."""
    dx, dy = waypoints[1, 1:3] - waypoints[0, 1:3]
    return float(np.arctan2(dy, dx))


def _ids_from_path(path: Path) -> Tuple[str, str]:
    """Infer `(site_id, floor_id)` from `<site>/<floor>/path_data_files/<trace>.txt`."""
    floor_dir = path.parent.parent if path.parent.name == "path_data_files" else path.parent
    return floor_dir.parent.name or "unknown", floor_dir.name or "unknown"


def parse_trace(
    path: PathLike,
    fs: float = 50.0,
    site_id: Optional[str] = None,
    floor_id: Optional[str] = None,
) -> SensorTrace:
    """Parse one raw trace into a uniformly sampled `SensorTrace`."""
    path = Path(path)
    streams = _read_streams(path)
    acc, gyro, mag = (_clean(streams[k], lim) for k, lim in _VECTOR_LIMITS.items())
    rot = _clean(streams[_ROTATION])
    waypoints = _clean(streams[_WAYPOINT])
    if len(acc) < 2 or len(gyro) < 2:
        raise ValueError(f"{path.name}: accelerometer or gyroscope data is missing")
    if len(waypoints) < 2:
        raise ValueError(f"{path.name}: at least two waypoints are required")

    start_ms = max(acc[0, 0], gyro[0, 0])
    end_ms = min(acc[-1, 0], gyro[-1, 0])
    if end_ms <= start_ms:
        raise ValueError(f"{path.name}: accelerometer and gyroscope do not overlap in time")
    n_samples = int(np.floor((end_ms - start_ms) * fs / 1000.0)) + 1
    timestamps = np.arange(n_samples) / fs
    grid_ms = start_ms + timestamps * 1000.0

    inferred_site, inferred_floor = _ids_from_path(path)
    return SensorTrace(
        timestamps=timestamps,
        abs_timestamps_ms=np.round(grid_ms).astype(np.int64),
        fs=fs,
        acc=_interpolate(acc, grid_ms),
        gyro=_interpolate(gyro, grid_ms),
        mag=_interpolate(mag, grid_ms) if len(mag) >= 2 else None,
        rot_vec=_interpolate_quaternion(rot, grid_ms) if len(rot) >= 2 else None,
        waypoints=waypoints,
        meta={
            "site_id": site_id or inferred_site,
            "floor_id": floor_id or inferred_floor,
            "trace_id": path.stem,
            "initial_pos": waypoints[0, 1:3].tolist(),
            "initial_heading_rad": _initial_heading(waypoints),
        },
    )
