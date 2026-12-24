"""[Member B] Independent unit tests for attitude, step_detector, step_length, pdr_pipeline."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.common.schemas import SensorTrace, StepSequence
from src.pdr.attitude import smooth_signal
from src.pdr.pdr_pipeline import run_pdr

FS, FREQ, GRAVITY = 50.0, 1.8, 9.81
CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


@pytest.fixture
def config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def l_trace() -> SensorTrace:
    """20 steps straight, a 90 degree left turn on the spot, then 15 steps."""
    walk_1 = np.arange(round(20 / FREQ * FS)) / FS
    turn = np.zeros(int(2.0 * FS))
    walk_2 = np.arange(round(15 / FREQ * FS)) / FS
    bounce = np.concatenate(
        [2.5 * np.sin(2 * np.pi * FREQ * walk_1), turn, 2.5 * np.sin(2 * np.pi * FREQ * walk_2)]
    )
    n = len(bounce)
    rate = np.zeros(n)
    rate[len(walk_1) : len(walk_1) + len(turn)] = (np.pi / 2) / 2.0
    yaw = np.cumsum(rate) / FS

    rng = np.random.default_rng(0)
    acc = rng.normal(0.0, 0.05, (n, 3))
    acc[:, 2] += GRAVITY + bounce
    gyro = rng.normal(0.0, 0.002, (n, 3))
    gyro[:, 2] += rate
    t = np.arange(n) / FS
    stamps = 1_700_000_000_000 + np.round(t * 1000).astype(np.int64)
    zeros = np.zeros(n)
    return SensorTrace(
        timestamps=t,
        abs_timestamps_ms=stamps,
        fs=FS,
        acc=acc,
        gyro=gyro,
        mag=None,
        rot_vec=np.column_stack([np.cos(yaw / 2), zeros, zeros, np.sin(yaw / 2)]),
        # Deliberately absurd later waypoint: PDR must never look at it.
        waypoints=np.array([[stamps[0], 1.0, 2.0], [stamps[-1], np.nan, np.nan]]),
        meta={"trace_id": "synthetic", "initial_pos": [1.0, 2.0], "initial_heading_rad": 0.0},
    )


@pytest.mark.parametrize("attitude", ["complementary_rk4", "rotation_vector"])
@pytest.mark.parametrize("detector", ["zero_crossing", "vertical_peak"])
@pytest.mark.parametrize("model", ["weinberg", "linear_freq_acc"])
def test_l_shaped_walk(
    l_trace: SensorTrace, config: dict, attitude: str, detector: str, model: str
) -> None:
    config["pdr"].update(
        attitude_method=attitude, step_detect_method=detector, step_length_method=model
    )
    steps = run_pdr(l_trace, config)
    n_steps = len(steps.step_lengths)
    assert abs(n_steps - 35) <= 1
    assert np.all((steps.step_lengths >= 0.25) & (steps.step_lengths <= 1.35))
    assert np.all((steps.delta_headings >= -np.pi) & (steps.delta_headings < np.pi))
    assert abs(np.degrees(steps.delta_headings.sum()) - 90.0) < 5.0

    # L shape: first leg along +X, second leg along +Y.
    corner = steps.raw_pdr_xy[20]
    first, second = corner - steps.raw_pdr_xy[0], steps.raw_pdr_xy[-1] - corner
    assert abs(np.degrees(np.arctan2(first[1], first[0]))) < 5.0
    assert abs(np.degrees(np.arctan2(second[1], second[0])) - 90.0) < 10.0


def test_tilted_phone_heading(l_trace: SensorTrace, config: dict) -> None:
    """A constant 25 degree pitch must not change the recovered turn."""
    c, s = np.cos(np.radians(25.0)), np.sin(np.radians(25.0))
    nav_to_body = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    l_trace.acc = l_trace.acc @ nav_to_body.T
    l_trace.gyro = l_trace.gyro @ nav_to_body.T
    steps = run_pdr(l_trace, config)
    assert abs(np.degrees(steps.delta_headings.sum()) - 90.0) < 5.0


def test_heading_sign_and_roundtrip(l_trace: SensorTrace, config: dict, tmp_path: Path) -> None:
    config["pdr"]["heading_sign"] = -1.0
    steps = run_pdr(l_trace, config)
    assert steps.delta_headings.sum() == pytest.approx(-np.pi / 2, abs=0.09)
    steps.save_npz(tmp_path / "steps.npz")
    loaded = StepSequence.load_npz(tmp_path / "steps.npz")
    assert np.array_equal(loaded.raw_pdr_xy, steps.raw_pdr_xy)
    assert np.array_equal(loaded.step_timestamps_ms, steps.step_timestamps_ms)
    assert loaded.meta == steps.meta


def test_smoothing_removes_spike() -> None:
    data = np.ones((20, 3))
    data[10] = 100.0
    for method in ("median", "trimmed_mean"):
        assert np.allclose(smooth_signal(data, 5, method), 1.0)
    assert smooth_signal(data, 5, "mean").shape == data.shape
