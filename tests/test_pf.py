"""[Member C] Independent unit tests for motion_model, resampling, particle_filter."""

import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.common.schemas import StepSequence, wrap_angle
from src.map_data.map_model import BaseMapModel
from src.pf.motion_model import propagate
from src.pf.particle_filter import run_particle_filter
from src.pf.resampling import RESAMPLERS, compute_neff

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


class MockCorridorMap(BaseMapModel):
    """U-shaped, 4 m wide corridor in a 28 m x 24 m floor.

    Center line: (2, 22) -> (2, 2) -> (26, 2) -> (26, 22).
    """

    CENTER = np.array([[2.0, 22.0], [2.0, 2.0], [26.0, 2.0], [26.0, 22.0]])

    def __init__(self) -> None:
        self.width, self.height, self.resolution = 28.0, 24.0, 0.1
        self.walls = np.array(
            [
                [4, 24, 4, 4], [4, 4, 24, 4], [24, 4, 24, 24],
                [0, 0, 28, 0], [28, 0, 28, 24], [28, 24, 24, 24], [4, 24, 0, 24], [0, 24, 0, 0],
            ],
            dtype=np.float64,
        )
        gx, gy = np.meshgrid(np.arange(280) * 0.1 + 0.05, np.arange(240) * 0.1 + 0.05)
        cells = np.column_stack([gx.ravel(), gy.ravel()])
        self.walkable_mask = self.is_walkable(cells).reshape(gx.shape)
        self.distance_grid = self._clearance(cells).reshape(gx.shape)
        self.soft_likelihood_grid = self.query_soft_likelihood(cells).reshape(gx.shape)

    def _clearance(self, xy: np.ndarray) -> np.ndarray:
        a, d = self.walls[:, :2], self.walls[:, 2:] - self.walls[:, :2]
        rel = np.asarray(xy)[:, None] - a
        t = np.clip(np.sum(rel * d, axis=2) / np.sum(d * d, axis=1), 0.0, 1.0)
        return np.linalg.norm(rel - t[..., None] * d, axis=2).min(axis=1)

    def is_inside_bounds(self, xy: np.ndarray) -> np.ndarray:
        return np.all((xy >= 0.0) & (xy < [self.width, self.height]), axis=1)

    def is_walkable(self, xy: np.ndarray) -> np.ndarray:
        blocked = (xy[:, 0] >= 4.0) & (xy[:, 0] <= 24.0) & (xy[:, 1] >= 4.0)
        return self.is_inside_bounds(xy) & ~blocked

    def check_wall_crossing(self, prev_xy: np.ndarray, curr_xy: np.ndarray) -> np.ndarray:
        p, q = np.asarray(prev_xy)[:, None], np.asarray(curr_xy)[:, None]
        a, b = self.walls[None, :, :2], self.walls[None, :, 2:]

        def side(o: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
            return (u - o)[..., 0] * (v - o)[..., 1] - (u - o)[..., 1] * (v - o)[..., 0] > 0

        hit = (side(p, q, a) != side(p, q, b)) & (side(a, b, p) != side(a, b, q))
        return hit.any(axis=1)

    def query_soft_likelihood(self, xy: np.ndarray) -> np.ndarray:
        soft = 0.05 + 0.95 * np.clip(self._clearance(xy) / 2.0, 0.0, 1.0)
        return np.where(self.is_walkable(xy), soft, 0.05)

    def sample_valid_positions(self, n: int, rng: np.random.Generator) -> np.ndarray:
        xy = rng.random((20 * n, 2)) * [self.width, self.height]
        return xy[self.is_walkable(xy)][:n]

    def save_cache(self, cache_dir) -> None:
        raise NotImplementedError

    @classmethod
    def load_cache(cls, cache_dir) -> "MockCorridorMap":
        raise NotImplementedError


class SealedMap(MockCorridorMap):
    """Every move is a wall crossing, so all particles die at every step."""

    def check_wall_crossing(self, prev_xy: np.ndarray, curr_xy: np.ndarray) -> np.ndarray:
        return np.ones(len(curr_xy), dtype=bool)


@pytest.fixture
def config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def corridor() -> MockCorridorMap:
    return MockCorridorMap()


@pytest.fixture(scope="module")
def walk() -> tuple[StepSequence, np.ndarray]:
    """80 steps along the center line, measured with 6% scale error and heading drift."""
    legs = np.linalg.norm(np.diff(MockCorridorMap.CENTER, axis=0), axis=1)
    marks = np.linspace(0.0, legs.sum(), 81)
    knots = np.concatenate([[0.0], np.cumsum(legs)])
    truth = np.column_stack([np.interp(marks, knots, c) for c in MockCorridorMap.CENTER.T])
    moves = np.diff(truth, axis=0)
    true_heading = np.arctan2(moves[:, 1], moves[:, 0])

    rng = np.random.default_rng(1)
    lengths = np.linalg.norm(moves, axis=1) * 1.06 + rng.normal(0.0, 0.03, 80)
    deltas = wrap_angle(
        np.diff(true_heading, prepend=true_heading[0]) + 0.012 + rng.normal(0.0, 0.01, 80)
    )
    headings = wrap_angle(true_heading[0] + np.cumsum(deltas))
    path = np.cumsum(lengths[:, None] * np.column_stack([np.cos(headings), np.sin(headings)]), 0)
    steps = StepSequence(
        step_timestamps_ms=np.arange(1, 81) * 550,
        step_lengths=lengths,
        delta_headings=deltas,
        abs_headings=headings,
        raw_pdr_xy=np.vstack([truth[0], truth[0] + path]),
        initial_pos=truth[0],
        initial_heading=true_heading[0],
        meta={"start_timestamp_ms": 0},
    )
    return steps, truth


@pytest.mark.parametrize("name", list(RESAMPLERS))
def test_resampling_matches_weights(name: str) -> None:
    weights = np.array([0.1, 0.0, 0.2, 0.6, 0.1])
    rng = np.random.default_rng(0)
    counts = sum(np.bincount(RESAMPLERS[name](weights, rng), minlength=5) for _ in range(4000))
    assert np.allclose(counts / counts.sum(), weights, atol=0.015)
    assert compute_neff(np.full(8, 0.125)) == pytest.approx(8.0)


def test_noise_free_propagation() -> None:
    start = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 3.0]])
    moved = propagate(start, 2.0, np.pi / 2, 0.0, 0.0, np.random.default_rng(0))
    assert np.allclose(moved[0], [0.0, 2.0, np.pi / 2])
    assert -np.pi <= moved[1, 2] < np.pi


def test_constraints_reduce_drift(corridor: MockCorridorMap, walk, config: dict) -> None:
    steps, truth = walk

    def mean_error(xy: np.ndarray) -> float:
        return float(np.linalg.norm(xy - truth, axis=1).mean())

    raw = steps.raw_pdr_xy
    raw_error = mean_error(raw)
    assert corridor.check_wall_crossing(raw[:-1], raw[1:]).any()

    errors, clearance = {}, {}
    for use_soft in (False, True):
        runs = [run_particle_filter(steps, corridor, config, s, True, use_soft) for s in range(5)]
        for run in runs:
            assert corridor.is_walkable(run.est_xy).all()
            assert not corridor.check_wall_crossing(run.est_xy[:-1], run.est_xy[1:]).any()
        errors[use_soft] = np.mean([mean_error(run.est_xy) for run in runs])
        clearance[use_soft] = np.mean([corridor._clearance(run.est_xy).mean() for run in runs])
    assert errors[False] < 0.6 * raw_error and errors[True] < 0.6 * raw_error
    assert errors[True] < 1.1 * errors[False]
    assert clearance[True] > clearance[False]


def test_reproducible_and_fast(corridor: MockCorridorMap, walk, config: dict) -> None:
    steps, _ = walk
    begin = time.perf_counter()
    first = run_particle_filter(steps, corridor, config, seed=7)
    assert time.perf_counter() - begin < 1.0
    second = run_particle_filter(steps, corridor, config, seed=7)
    assert np.array_equal(first.est_xy, second.est_xy)
    assert first.meta["n_particles"] == 1000 and first.meta["mode"] == "pf_hard_soft"


def test_total_extinction_recovery(walk, config: dict) -> None:
    steps, _ = walk
    config["pf"]["num_particles"] = 200
    sealed = SealedMap()
    result = run_particle_filter(steps, sealed, config)
    assert np.isfinite(result.est_xy).all() and sealed.is_walkable(result.est_xy).all()
    assert result.wall_reject_rate.min() == 1.0
    assert not result.survival_flag and result.meta["n_reseeds"] == 80


def test_retry_recovers_without_reseeding(corridor: MockCorridorMap, config: dict) -> None:
    """One over-long step towards a wall kills everything; larger noise must save it."""
    config["pf"].update(step_noise_std_m=0.1, init_pos_std_m=0.05, init_heading_std_rad=0.02)
    steps = StepSequence(
        step_timestamps_ms=np.array([500]),
        step_lengths=np.array([1.0]),
        delta_headings=np.array([0.0]),
        abs_headings=np.array([0.0]),
        raw_pdr_xy=np.array([[3.4, 12.0], [4.4, 12.0]]),
        initial_pos=np.array([3.4, 12.0]),
        initial_heading=0.0,
    )
    result = run_particle_filter(steps, corridor, config, seed=0)
    assert result.meta["n_extinctions"] == 1
    assert result.survival_flag and corridor.is_walkable(result.est_xy).all()
