"""[Member B] Attitude and heading estimation module.

Body frame (Android): X right, Y forward (top of the phone), Z up out of the screen.
Navigation frame: Z up, heading counter-clockwise positive. Quaternions `[w, x, y, z]`
rotate body vectors into the navigation frame.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from src.common.schemas import SensorTrace, wrap_angle

# At rest an accelerometer measures the upward reaction force: +g along navigation Z.
UP_NAV = np.array([0.0, 0.0, 1.0])


def smooth_signal(data: np.ndarray, window: int = 5, method: str = "mean") -> np.ndarray:
    """Optional sliding-window denoising: `mean`, `median` or `trimmed_mean`."""
    if window <= 1:
        return np.asarray(data, dtype=np.float64)
    data = np.asarray(data, dtype=np.float64)
    pad = [(window // 2, window - 1 - window // 2)] + [(0, 0)] * (data.ndim - 1)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(data, pad, mode="edge"), window, 0)
    if method == "mean":
        return windows.mean(axis=-1)
    if method == "median":
        return np.median(windows, axis=-1)
    if method == "trimmed_mean":
        if window < 3:
            raise ValueError("trimmed_mean needs a window of at least 3 samples")
        return np.sort(windows, axis=-1)[..., 1:-1].mean(axis=-1)
    raise ValueError(f"Unknown smoothing method: {method}")


def quaternion_to_matrix(quat: np.ndarray) -> np.ndarray:
    """Convert `(..., 4)` unit quaternions to `(..., 3, 3)` body-to-navigation matrices."""
    w, x, y, z = np.moveaxis(np.asarray(quat, dtype=np.float64), -1, 0)
    rows = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    return np.moveaxis(np.array(rows), (0, 1), (-2, -1))


def initial_quaternion(acc_mean: np.ndarray) -> np.ndarray:
    """Level the phone from the mean specific force, with zero initial yaw."""
    ax, ay, az = acc_mean
    half_roll = 0.5 * np.arctan2(ay, az)
    half_pitch = 0.5 * np.arctan2(-ax, np.hypot(ay, az))
    cr, sr, cp, sp = np.cos(half_roll), np.sin(half_roll), np.cos(half_pitch), np.sin(half_pitch)
    return np.array([cr * cp, sr * cp, cr * sp, -sr * sp])


def _quaternion_rate(quat: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Quaternion kinematics `0.5 * q * [0, omega]`."""
    w, x, y, z = quat
    p, q, r = omega
    return 0.5 * np.array(
        [-x * p - y * q - z * r, w * p + y * r - z * q, w * q - x * r + z * p, w * r + x * q - y * p]
    )


def rk4_step(quat: np.ndarray, omega_0: np.ndarray, omega_1: np.ndarray, dt: float) -> np.ndarray:
    """Fourth-order Runge-Kutta update with linearly varying angular rate."""
    omega_mid = 0.5 * (omega_0 + omega_1)
    k1 = _quaternion_rate(quat, omega_0)
    k2 = _quaternion_rate(quat + 0.5 * dt * k1, omega_mid)
    k3 = _quaternion_rate(quat + 0.5 * dt * k2, omega_mid)
    k4 = _quaternion_rate(quat + dt * k3, omega_1)
    updated = quat + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return updated / np.linalg.norm(updated)


def complementary_filter(
    acc: np.ndarray, gyro: np.ndarray, fs: float, kp: float = 1.0, ki: float = 0.005
) -> np.ndarray:
    """6-axis PI complementary filter returning `(T, 4)` attitude quaternions.

    The cross product of measured and predicted up directions is the tilt error, which
    corrects the gyroscope rate through proportional and integral feedback.
    """
    dt = 1.0 / fs
    acc_unit = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-9)
    quats = np.empty((len(acc), 4))
    quats[0] = initial_quaternion(acc[: max(1, int(2.0 * fs))].mean(axis=0))
    integral = np.zeros(3)
    for k in range(1, len(acc)):
        up_body = quaternion_to_matrix(quats[k - 1])[2]  # C_n^b @ UP_NAV
        error = np.cross(acc_unit[k - 1], up_body)
        integral += error * dt
        correction = kp * error + ki * integral
        quats[k] = rk4_step(quats[k - 1], gyro[k - 1] + correction, gyro[k] + correction, dt)
    return quats


def estimate_attitude(trace: SensorTrace, pdr_cfg: Dict[str, Any]) -> np.ndarray:
    """Return `(T, 4)` attitude quaternions using the configured method."""
    method = pdr_cfg["attitude_method"]
    if method == "complementary_rk4":
        return complementary_filter(
            trace.acc, trace.gyro, trace.fs, pdr_cfg["ahrs_kp"], pdr_cfg["ahrs_ki"]
        )
    if method == "rotation_vector":
        if trace.rot_vec is None:
            raise ValueError("rotation_vector mode requires SensorTrace.rot_vec")
        return trace.rot_vec
    raise ValueError(f"Unknown attitude_method: {method}")


def heading_from_quaternion(quats: np.ndarray, heading_sign: float = 1.0) -> np.ndarray:
    """Unwrapped heading (rad) of the phone's forward axis projected on the floor."""
    forward = quaternion_to_matrix(quats)[..., 1]
    return heading_sign * np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))


def step_heading_increments(heading: np.ndarray, step_indices: np.ndarray) -> np.ndarray:
    """Heading change between consecutive steps, wrapped to `[-pi, pi)`.

    The first step defines the reference direction, so its increment is zero.
    """
    at_steps = heading[step_indices]
    return wrap_angle(np.diff(at_steps, prepend=at_steps[:1]))
