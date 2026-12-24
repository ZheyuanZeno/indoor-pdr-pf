"""Smoke tests verifying the frozen data contracts in `src/common/schemas.py`."""

from pathlib import Path
import numpy as np
import pytest

from src.common.schemas import FilterResult, SensorTrace, StepSequence, wrap_angle
from src.map_data.map_model import BaseMapModel


def test_wrap_angle() -> None:
    assert np.isclose(wrap_angle(0.0), 0.0)
    assert np.isclose(wrap_angle(3.0 * np.pi / 2.0), -np.pi / 2.0)
    arr = wrap_angle(np.array([-3.0 * np.pi / 2.0, 2.5 * np.pi]))
    assert np.allclose(arr, np.array([np.pi / 2.0, np.pi / 2.0]))


def test_sensor_trace_roundtrip(tmp_path: Path) -> None:
    t = np.linspace(0.0, 1.0, 50)
    abs_ms = (1_700_000_000_000 + t * 1000).astype(np.int64)
    trace = SensorTrace(
        timestamps=t,
        abs_timestamps_ms=abs_ms,
        fs=50.0,
        acc=np.zeros((50, 3)),
        gyro=np.ones((50, 3)) * 0.01,
        mag=None,
        rot_vec=np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (50, 1)),
        waypoints=np.array([[abs_ms[0], 1.0, 2.0], [abs_ms[-1], 3.0, 4.0]]),
        meta={"site_id": "site1", "floor_id": "F1", "trace_id": "demo", "initial_pos": [1.0, 2.0], "initial_heading_rad": 0.785},
    )
    out = tmp_path / "trace.npz"
    trace.save_npz(out)
    loaded = SensorTrace.load_npz(out)

    assert loaded.fs == pytest.approx(50.0)
    assert loaded.mag is None
    assert loaded.rot_vec is not None
    assert np.allclose(loaded.acc, trace.acc)
    assert np.allclose(loaded.waypoints, trace.waypoints)
    assert loaded.meta["site_id"] == "site1"


def test_step_sequence_and_filter_result_roundtrip(tmp_path: Path) -> None:
    seq = StepSequence(
        step_timestamps_ms=np.array([1000, 1500, 2000], dtype=np.int64),
        step_lengths=np.array([0.7, 0.72, 0.68]),
        delta_headings=np.array([0.0, 0.05, -0.02]),
        abs_headings=np.array([0.0, 0.05, 0.03]),
        raw_pdr_xy=np.array([[0.0, 0.0], [0.7, 0.0], [1.4, 0.03], [2.08, 0.05]]),
        initial_pos=np.array([0.0, 0.0]),
        initial_heading=0.0,
        meta={"method": "weinberg"},
    )
    seq_path = tmp_path / "steps.npz"
    seq.save_npz(seq_path)
    seq_loaded = StepSequence.load_npz(seq_path)
    assert np.allclose(seq_loaded.step_lengths, seq.step_lengths)
    assert seq_loaded.meta["method"] == "weinberg"

    res = FilterResult(
        timestamps_ms=np.array([500, 1000, 1500, 2000], dtype=np.int64),
        est_xy=seq.raw_pdr_xy.copy(),
        est_heading=np.array([0.0, 0.0, 0.05, 0.03]),
        pos_std=np.full((4, 2), 0.2),
        neff_history=np.array([800.0, 650.0, 520.0]),
        wall_reject_rate=np.array([0.0, 0.02, 0.01]),
        survival_flag=True,
        meta={"mode": "pf_hard_soft"},
    )
    res_path = tmp_path / "result.npz"
    res.save_npz(res_path)
    res_loaded = FilterResult.load_npz(res_path)
    assert res_loaded.survival_flag is True
    assert np.allclose(res_loaded.est_xy, res.est_xy)
    assert res_loaded.meta["mode"] == "pf_hard_soft"


def test_base_map_model_is_abstract() -> None:
    with pytest.raises(TypeError):
        BaseMapModel()  # type: ignore[abstract]
