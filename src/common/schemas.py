"""Frozen shared data structures and coordinate utilities.

FROZEN CONTRACT — DO NOT MODIFY field names, shapes, or units without
agreement from all three team members (Member A, Member B, Member C).

Coordinate & Unit Conventions:
- Map frame: Right-handed 2D Cartesian in meters, origin (0, 0) at bottom-left,
  +X right (East), +Y up (North), matching Microsoft Indoor Location 2.0 TYPE_WAYPOINT.
- Heading psi: Radians in [-pi, pi), psi = 0 along +X, counter-clockwise positive.
  Motion equation: x_k = x_{k-1} + L_k * cos(psi_k), y_k = y_{k-1} + L_k * sin(psi_k).
- Timestamps: Relative seconds (`timestamps`, float64, starting at 0.0) and original
  Unix milliseconds (`abs_timestamps_ms`, int64) for alignment with TYPE_WAYPOINT.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Union
import json

import numpy as np


PathLike = Union[str, Path]


def wrap_angle(angle: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Wrap angle(s) in radians into [-pi, pi)."""
    wrapped = (np.asarray(angle, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi
    if np.ndim(angle) == 0:
        return float(wrapped)
    return wrapped


def _encode_meta(meta: Dict[str, Any]) -> np.ndarray:
    """Serialize metadata dictionary to a 0-D unicode numpy array for .npz storage."""

    def _default(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    return np.array(json.dumps(meta, default=_default))


def _decode_meta(raw: np.ndarray) -> Dict[str, Any]:
    """Deserialize metadata dictionary from a .npz entry."""
    return json.loads(str(raw.item()))


@dataclass
class SensorTrace:
    """[Interface A -> B] Preprocessed and time-synchronized IMU trace.

    Attributes:
        timestamps: (T,) float64, relative time in seconds starting at 0.0.
        abs_timestamps_ms: (T,) int64, Unix timestamps in milliseconds.
        fs: Unified sampling frequency in Hz (default 50.0).
        acc: (T, 3) float64, accelerometer measurements in m/s^2.
        gyro: (T, 3) float64, gyroscope measurements in rad/s.
        mag: Optional (T, 3) float64, magnetometer measurements in uT.
        rot_vec: Optional (T, 4) float64, unit quaternions [w, x, y, z].
        waypoints: (M, 3) float64, ground-truth waypoints [timestamp_ms, x_m, y_m].
            NOTE: Only waypoints[0] (and initial heading) may be used for initialization;
            intermediate waypoints are strictly reserved for final evaluation.
        meta: Dictionary containing at minimum:
            - site_id (str)
            - floor_id (str)
            - trace_id (str)
            - initial_pos (list[float], [x0, y0] in meters)
            - initial_heading_rad (float, radians)
    """

    timestamps: np.ndarray
    abs_timestamps_ms: np.ndarray
    fs: float
    acc: np.ndarray
    gyro: np.ndarray
    mag: Optional[np.ndarray]
    rot_vec: Optional[np.ndarray]
    waypoints: np.ndarray
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.timestamps = np.asarray(self.timestamps, dtype=np.float64)
        self.abs_timestamps_ms = np.asarray(self.abs_timestamps_ms, dtype=np.int64)
        self.fs = float(self.fs)
        self.acc = np.asarray(self.acc, dtype=np.float64)
        self.gyro = np.asarray(self.gyro, dtype=np.float64)
        self.mag = None if self.mag is None else np.asarray(self.mag, dtype=np.float64)
        self.rot_vec = (
            None if self.rot_vec is None else np.asarray(self.rot_vec, dtype=np.float64)
        )
        self.waypoints = np.asarray(self.waypoints, dtype=np.float64)

        n_samples = self.timestamps.shape[0]
        if self.abs_timestamps_ms.shape != (n_samples,):
            raise ValueError("abs_timestamps_ms must match timestamps shape (T,)")
        if self.acc.shape != (n_samples, 3):
            raise ValueError(f"acc must have shape ({n_samples}, 3), got {self.acc.shape}")
        if self.gyro.shape != (n_samples, 3):
            raise ValueError(f"gyro must have shape ({n_samples}, 3), got {self.gyro.shape}")
        if self.mag is not None and self.mag.shape != (n_samples, 3):
            raise ValueError(f"mag must have shape ({n_samples}, 3), got {self.mag.shape}")
        if self.rot_vec is not None and self.rot_vec.shape != (n_samples, 4):
            raise ValueError(
                f"rot_vec must have shape ({n_samples}, 4), got {self.rot_vec.shape}"
            )
        if self.waypoints.ndim != 2 or self.waypoints.shape[1] != 3:
            raise ValueError(
                f"waypoints must have shape (M, 3), got {self.waypoints.shape}"
            )

    def save_npz(self, path: PathLike) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "timestamps": self.timestamps,
            "abs_timestamps_ms": self.abs_timestamps_ms,
            "fs": np.array(self.fs, dtype=np.float64),
            "acc": self.acc,
            "gyro": self.gyro,
            "has_mag": np.array(self.mag is not None, dtype=np.bool_),
            "has_rot_vec": np.array(self.rot_vec is not None, dtype=np.bool_),
            "waypoints": self.waypoints,
            "meta_json": _encode_meta(self.meta),
        }
        if self.mag is not None:
            payload["mag"] = self.mag
        if self.rot_vec is not None:
            payload["rot_vec"] = self.rot_vec
        np.savez_compressed(out_path, **payload)

    @classmethod
    def load_npz(cls, path: PathLike) -> "SensorTrace":
        with np.load(Path(path), allow_pickle=False) as data:
            has_mag = bool(data["has_mag"].item())
            has_rot = bool(data["has_rot_vec"].item())
            return cls(
                timestamps=data["timestamps"],
                abs_timestamps_ms=data["abs_timestamps_ms"],
                fs=float(data["fs"].item()),
                acc=data["acc"],
                gyro=data["gyro"],
                mag=data["mag"] if has_mag else None,
                rot_vec=data["rot_vec"] if has_rot else None,
                waypoints=data["waypoints"],
                meta=_decode_meta(data["meta_json"]),
            )


@dataclass
class StepSequence:
    """[Interface B -> C] Step-level odometry sequence from the offline PDR frontend.

    Attributes:
        step_timestamps_ms: (K,) int64, Unix timestamps (ms) of each detected step.
        step_lengths: (K,) float64, estimated step lengths L_k in meters (> 0).
        delta_headings: (K,) float64, relative heading changes d_psi_k in [-pi, pi) rad.
        abs_headings: (K,) float64, open-loop absolute headings psi_k in [-pi, pi) rad.
        raw_pdr_xy: (K+1, 2) float64, pure open-loop PDR trajectory (including start) in m.
        initial_pos: (2,) float64, starting position [x0, y0] in meters.
        initial_heading: float, starting heading in radians.
        meta: Dictionary recording PDR configuration/summary statistics.
    """

    step_timestamps_ms: np.ndarray
    step_lengths: np.ndarray
    delta_headings: np.ndarray
    abs_headings: np.ndarray
    raw_pdr_xy: np.ndarray
    initial_pos: np.ndarray
    initial_heading: float
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.step_timestamps_ms = np.asarray(self.step_timestamps_ms, dtype=np.int64)
        self.step_lengths = np.asarray(self.step_lengths, dtype=np.float64)
        self.delta_headings = np.asarray(self.delta_headings, dtype=np.float64)
        self.abs_headings = np.asarray(self.abs_headings, dtype=np.float64)
        self.raw_pdr_xy = np.asarray(self.raw_pdr_xy, dtype=np.float64)
        self.initial_pos = np.asarray(self.initial_pos, dtype=np.float64)
        self.initial_heading = float(self.initial_heading)

        n_steps = self.step_timestamps_ms.shape[0]
        if self.step_lengths.shape != (n_steps,):
            raise ValueError(f"step_lengths must have shape ({n_steps},)")
        if self.delta_headings.shape != (n_steps,):
            raise ValueError(f"delta_headings must have shape ({n_steps},)")
        if self.abs_headings.shape != (n_steps,):
            raise ValueError(f"abs_headings must have shape ({n_steps},)")
        if self.raw_pdr_xy.shape != (n_steps + 1, 2):
            raise ValueError(
                f"raw_pdr_xy must have shape ({n_steps + 1}, 2), got {self.raw_pdr_xy.shape}"
            )
        if self.initial_pos.shape != (2,):
            raise ValueError(f"initial_pos must have shape (2,), got {self.initial_pos.shape}")

    def save_npz(self, path: PathLike) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            step_timestamps_ms=self.step_timestamps_ms,
            step_lengths=self.step_lengths,
            delta_headings=self.delta_headings,
            abs_headings=self.abs_headings,
            raw_pdr_xy=self.raw_pdr_xy,
            initial_pos=self.initial_pos,
            initial_heading=np.array(self.initial_heading, dtype=np.float64),
            meta_json=_encode_meta(self.meta),
        )

    @classmethod
    def load_npz(cls, path: PathLike) -> "StepSequence":
        with np.load(Path(path), allow_pickle=False) as data:
            return cls(
                step_timestamps_ms=data["step_timestamps_ms"],
                step_lengths=data["step_lengths"],
                delta_headings=data["delta_headings"],
                abs_headings=data["abs_headings"],
                raw_pdr_xy=data["raw_pdr_xy"],
                initial_pos=data["initial_pos"],
                initial_heading=float(data["initial_heading"].item()),
                meta=_decode_meta(data["meta_json"]),
            )


@dataclass
class FilterResult:
    """[Interface C -> A] Particle filter estimation output for evaluation & plotting.

    Attributes:
        timestamps_ms: (K+1,) int64, Unix timestamps (ms) matching est_xy (including start).
        est_xy: (K+1, 2) float64, estimated trajectory in meters.
        est_heading: (K+1,) float64, estimated heading in radians.
        pos_std: (K+1, 2) float64, weighted particle cloud std [std_x, std_y] in meters.
        neff_history: (K,) float64, effective sample size N_eff at each step.
        wall_reject_rate: (K,) float64, fraction of particles rejected by hard constraints.
        survival_flag: True if filter completed without unrecoverable particle extinction.
        meta: Dictionary recording PF mode, runtime_sec, n_particles, seed, etc.
    """

    timestamps_ms: np.ndarray
    est_xy: np.ndarray
    est_heading: np.ndarray
    pos_std: np.ndarray
    neff_history: np.ndarray
    wall_reject_rate: np.ndarray
    survival_flag: bool
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.timestamps_ms = np.asarray(self.timestamps_ms, dtype=np.int64)
        self.est_xy = np.asarray(self.est_xy, dtype=np.float64)
        self.est_heading = np.asarray(self.est_heading, dtype=np.float64)
        self.pos_std = np.asarray(self.pos_std, dtype=np.float64)
        self.neff_history = np.asarray(self.neff_history, dtype=np.float64)
        self.wall_reject_rate = np.asarray(self.wall_reject_rate, dtype=np.float64)
        self.survival_flag = bool(self.survival_flag)

        n_points = self.timestamps_ms.shape[0]
        if n_points < 1:
            raise ValueError("timestamps_ms must contain at least the initial point")
        n_steps = n_points - 1
        if self.est_xy.shape != (n_points, 2):
            raise ValueError(f"est_xy must have shape ({n_points}, 2)")
        if self.est_heading.shape != (n_points,):
            raise ValueError(f"est_heading must have shape ({n_points},)")
        if self.pos_std.shape != (n_points, 2):
            raise ValueError(f"pos_std must have shape ({n_points}, 2)")
        if self.neff_history.shape != (n_steps,):
            raise ValueError(f"neff_history must have shape ({n_steps},)")
        if self.wall_reject_rate.shape != (n_steps,):
            raise ValueError(f"wall_reject_rate must have shape ({n_steps},)")

    def save_npz(self, path: PathLike) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            timestamps_ms=self.timestamps_ms,
            est_xy=self.est_xy,
            est_heading=self.est_heading,
            pos_std=self.pos_std,
            neff_history=self.neff_history,
            wall_reject_rate=self.wall_reject_rate,
            survival_flag=np.array(self.survival_flag, dtype=np.bool_),
            meta_json=_encode_meta(self.meta),
        )

    @classmethod
    def load_npz(cls, path: PathLike) -> "FilterResult":
        with np.load(Path(path), allow_pickle=False) as data:
            return cls(
                timestamps_ms=data["timestamps_ms"],
                est_xy=data["est_xy"],
                est_heading=data["est_heading"],
                pos_std=data["pos_std"],
                neff_history=data["neff_history"],
                wall_reject_rate=data["wall_reject_rate"],
                survival_flag=bool(data["survival_flag"].item()),
                meta=_decode_meta(data["meta_json"]),
            )
