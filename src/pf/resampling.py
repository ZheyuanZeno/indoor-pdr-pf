"""[Member C] Vectorized particle resampling and effective sample size utilities."""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np

from src.common.schemas import wrap_angle
from src.map_data.map_model import BaseMapModel


def compute_neff(weights: np.ndarray) -> float:
    """Effective sample size `1 / sum(w^2)` of normalized weights."""
    return float(1.0 / np.sum(np.square(weights)))


def _select(weights: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Map positions in `[0, 1)` to particle indices through the cumulative weights."""
    cumulative = np.cumsum(weights)
    cumulative /= cumulative[-1]
    return np.searchsorted(cumulative, positions, side="right")


def systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One random offset shared by N evenly spaced positions."""
    n = len(weights)
    return _select(weights, (np.arange(n) + rng.random()) / n)


def stratified_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One independent random position inside each of N equal strata."""
    n = len(weights)
    return _select(weights, (np.arange(n) + rng.random(n)) / n)


def multinomial_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """N independent draws from the weight distribution."""
    return _select(weights, rng.random(len(weights)))


RESAMPLERS: Dict[str, Callable[[np.ndarray, np.random.Generator], np.ndarray]] = {
    "systematic": systematic_resample,
    "stratified": stratified_resample,
    "multinomial": multinomial_resample,
}


def roughen(
    particles: np.ndarray,
    pos_std: float,
    heading_std: float,
    rng: np.random.Generator,
    map_model: BaseMapModel | None = None,
) -> np.ndarray:
    """Jitter particles, keeping the old position wherever the jitter is illegal."""
    jittered = particles + rng.normal(0.0, [pos_std, pos_std, heading_std], particles.shape)
    jittered[:, 2] = wrap_angle(jittered[:, 2])
    if map_model is not None:
        legal = map_model.is_walkable(jittered[:, :2])
        legal &= ~map_model.check_wall_crossing(particles[:, :2], jittered[:, :2])
        jittered[~legal, :2] = particles[~legal, :2]
    return jittered
