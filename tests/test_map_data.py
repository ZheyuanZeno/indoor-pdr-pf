"""[Member A] Independent unit tests for trace_parser, map_builder, map_model, evaluation."""

import json
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.common.schemas import FilterResult, SensorTrace
from src.evaluation.metrics import evaluate_trajectory, waypoint_errors
from src.evaluation.visualizer import plot_error_cdf, plot_map_alignment, plot_trajectories
from src.map_data.map_builder import build_from_image, build_map
from src.map_data.map_model import MapModel
from src.map_data.trace_parser import parse_trace

MAP_CFG = {
    "resolution_m": 0.1,
    "min_wall_dist_m": 0.3,
    "max_wall_dist_m": 0.8,
    "min_likelihood": 0.05,
}
T0 = 1_574_659_531_000


@pytest.fixture
def trace_file(tmp_path: Path) -> Path:
    """Fake log with comments, corruption and unsynchronized sensors."""
    lines = ["#\tstartTime:1574659531000", f"{T0}\tTYPE_WAYPOINT\t1.0\t2.0"]
    for t in range(0, 2001, 20):
        lines.append(f"{T0 + t}\tTYPE_ACCELEROMETER\t{t / 1000}\t0.0\t9.8\t3")
    for t in range(7, 2001, 23):
        lines.append(f"{T0 + t}\tTYPE_GYROSCOPE\t0.0\t0.0\t0.1\t3")
        lines.append(f"{T0 + t}\tTYPE_MAGNETIC_FIELD\t20.0\t-5.0\t-40.0\t3")
    for t in range(3, 2001, 19):
        lines.append(f"{T0 + t}\tTYPE_ROTATION_VECTOR\t0.0\t0.0\t0.6\t3")
    lines += [
        f"{T0 + 500}\tTYPE_ACCELEROMETER\tnan\t0.0\t9.8\t3",
        f"{T0 + 501}\tTYPE_ACCELEROMETER\t99999\t0.0\t9.8\t3",
        f"{T0 + 502}\tTYPE_ACCELEROMETER\tbroken",
        f"{T0 + 2000}\tTYPE_WAYPOINT\t1.0\t5.0",
        "#\tendTime:1574659533000",
    ]
    path = tmp_path / "siteX" / "F9" / "path_data_files" / "abc.txt"
    path.parent.mkdir(parents=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


@pytest.fixture
def floor_dir(tmp_path: Path) -> Path:
    """20 m x 20 m floor whose free space is an L: x < 4 (vertical) and y < 4 (horizontal)."""
    folder = tmp_path / "site" / "F1"
    folder.mkdir(parents=True)

    def ring(x0: float, y0: float, x1: float, y1: float) -> list:
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        return [[120.0 + x * 1e-5, 30.0 + y * 1e-5] for x, y in corners]

    features = [
        {"type": "Feature", "properties": {}, "geometry": {"type": kind, "coordinates": coords}}
        for kind, coords in (
            ("MultiPolygon", [[ring(0, 0, 20, 20)]]),
            ("Polygon", [ring(4, 4, 20, 20)]),
        )
    ]
    (folder / "geojson_map.json").write_text(
        json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8"
    )
    (folder / "floor_info.json").write_text(
        json.dumps({"map_info": {"width": 20.0, "height": 20.0}}), encoding="utf-8"
    )
    return folder


def test_parse_trace(trace_file: Path, tmp_path: Path) -> None:
    trace = parse_trace(trace_file, fs=50.0)
    assert trace.timestamps[0] == 0.0
    assert np.allclose(np.diff(trace.timestamps), 0.02)
    assert trace.abs_timestamps_ms[0] == T0 + 7  # first instant covered by acc and gyro
    # Interpolated onto the shared axis, with the corrupted rows removed.
    assert np.allclose(trace.acc[:, 0], (trace.abs_timestamps_ms - T0) / 1000.0, atol=1e-3)
    # The accuracy column (3) must not be mistaken for the quaternion scalar.
    assert np.allclose(trace.rot_vec, [0.8, 0.0, 0.0, 0.6])
    assert np.allclose(np.linalg.norm(trace.rot_vec, axis=1), 1.0)
    assert trace.meta["site_id"] == "siteX" and trace.meta["floor_id"] == "F9"
    assert trace.meta["initial_pos"] == [1.0, 2.0]
    assert trace.meta["initial_heading_rad"] == pytest.approx(np.pi / 2)

    trace.save_npz(tmp_path / "t.npz")
    loaded = SensorTrace.load_npz(tmp_path / "t.npz")
    assert np.array_equal(loaded.acc, trace.acc)
    assert np.array_equal(loaded.rot_vec, trace.rot_vec)
    assert loaded.meta == trace.meta


def test_map_constraints(floor_dir: Path, tmp_path: Path) -> None:
    model = build_map(floor_dir, MAP_CFG, tmp_path / "cache")
    center, near_wall, blocked = [2.0, 10.0], [3.65, 10.0], [10.0, 10.0]
    assert model.is_walkable(np.array([center, near_wall, blocked, [-1.0, 2.0]])).tolist() == [
        True, True, False, False,
    ]
    soft = model.query_soft_likelihood(np.array([center, near_wall]))
    assert soft[0] == pytest.approx(1.0) and soft[1] < 0.3
    assert model.soft_likelihood_grid.min() >= 0.05 - 1e-6

    start = np.array([[2.0, 10.0], [2.0, 10.0], [2.0, 6.0]])
    end = np.array([[6.0, 10.0], [2.0, 12.0], [6.0, 2.0]])
    # Through the wall; along the corridor; cutting the inner corner exactly at (4, 4).
    assert model.check_wall_crossing(start, end).tolist() == [True, False, True]

    samples = model.sample_valid_positions(500, np.random.default_rng(0))
    assert samples.shape == (500, 2) and model.is_walkable(samples).all()

    cached = build_map(floor_dir, MAP_CFG, tmp_path / "cache")
    assert np.array_equal(cached.walkable_mask, model.walkable_mask)
    assert np.array_equal(cached.walls, model.walls)


def test_wall_crossing_speed(floor_dir: Path) -> None:
    model = build_map(floor_dir, MAP_CFG)
    rng = np.random.default_rng(0)
    start = model.sample_valid_positions(2000, rng)
    end = start + rng.normal(0.0, 0.6, start.shape)
    timings = []
    for _ in range(20):
        begin = time.perf_counter()
        model.check_wall_crossing(start, end)
        timings.append(time.perf_counter() - begin)
    assert min(timings) < 2e-3


def test_image_fallback(floor_dir: Path) -> None:
    image = Image.new("RGB", (220, 220), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle([5, 5, 214, 214], outline="black", width=3)
    draw.rectangle([60, 5, 214, 160], fill="#c4ebf5", outline="black")
    image.save(floor_dir / "floor_image.png")
    (floor_dir / "geojson_map.json").unlink()
    model = build_map(floor_dir, MAP_CFG)
    assert isinstance(model, MapModel)
    # Image rows run downwards, so the blocked block must end up at the top right.
    assert model.is_walkable(np.array([[2.0, 10.0], [10.0, 2.0], [10.0, 10.0]])).tolist() == [
        True, True, False,
    ]
    assert model.check_wall_crossing(np.array([[2.0, 10.0]]), np.array([[8.0, 10.0]]))[0]
    assert not model.check_wall_crossing(np.array([[2.0, 10.0]]), np.array([[2.0, 12.0]]))[0]
    assert np.array_equal(build_from_image(floor_dir, MAP_CFG).walls, model.walls)


def test_metrics_and_figures(floor_dir: Path, tmp_path: Path) -> None:
    model = build_map(floor_dir, MAP_CFG)
    times = np.array([0, 1000, 2000, 3000])
    result = FilterResult(
        timestamps_ms=times,
        est_xy=np.array([[2.0, 10.0], [2.0, 8.0], [6.0, 8.0], [6.0, 2.0]]),
        est_heading=np.zeros(4),
        pos_std=np.zeros((4, 2)),
        neff_history=np.ones(3),
        wall_reject_rate=np.zeros(3),
        survival_flag=True,
    )
    waypoints = np.array([[0, 2.0, 10.0], [1100, 2.0, 11.0], [2900, 6.0, 1.0]])
    assert waypoint_errors(times, result.est_xy, waypoints).tolist() == [3.0, 1.0]
    scores = evaluate_trajectory(times, result.est_xy, waypoints, model)
    assert scores["mean"] == pytest.approx(2.0) and scores["median"] == pytest.approx(2.0)
    assert scores["rmse"] == pytest.approx(np.sqrt(5.0))
    assert scores["p95"] == pytest.approx(2.9) and scores["final"] == pytest.approx(1.0)
    assert scores["wall_crossings"] == 2  # into the blocked area and out again

    figures = [
        plot_map_alignment(model, waypoints, tmp_path / "map.png"),
        plot_trajectories(model, {"PF-Hard": result.est_xy}, waypoints, tmp_path / "traj.png"),
        plot_error_cdf({"PF-Hard": np.array([3.0, 1.0])}, tmp_path / "cdf.png"),
    ]
    assert all(path.stat().st_size > 1000 for path in figures)
