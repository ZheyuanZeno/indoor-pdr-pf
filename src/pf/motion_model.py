"""[Member C] Vectorized 3D particle motion model `[x, y, heading]`."""

from __future__ import annotations

import numpy as np

from src.common.schemas import wrap_angle


def propagate(
    particles: np.ndarray,
    step_length: float,
    delta_heading: float,
    step_noise_std: float,
    heading_noise_std: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Move `(N, 3)` particles by one noisy step and return a new array."""
    n = len(particles)
    heading = wrap_angle(
        particles[:, 2] + delta_heading + rng.normal(0.0, heading_noise_std, n)
    )
    length = step_length + rng.normal(0.0, step_noise_std, n)
    return np.column_stack(
        [
            particles[:, 0] + length * np.cos(heading),
            particles[:, 1] + length * np.sin(heading),
            heading,
        ]
    )
