"""Unit tests of the direction, visibility and centerline soft constraints."""

from pathlib import Path

import numpy as np
import pytest
import yaml
from shapely.geometry import box

from src.map_data.map_builder import _finalize, _rasterize_area, boundary_segments
from src.map_data.map_model import MapModel
from src.map_data.soft_constraints import SOFT_NAMES, SoftConstraints
from src.pf.particle_filter import run_particle_filter
from src.common.schemas import StepSequence

CONFIG = yaml.safe_load(
    (Path(__file__).resolve().parents[1] / "configs" / "default.yaml").read_text(encoding="utf-8")
)


def make_map(area, width: float, height: float) -> MapModel:
    grid = (int(round(height * 10)), int(round(width * 10)))
    return _finalize(
        width, height, boundary_segments(area), _rasterize_area(area, grid, 0.1), CONFIG["map"]
    )


@pytest.fixture(scope="module")
def cross() -> SoftConstraints:
    """Two 4 m wide corridors crossing at (30, 30) in a 60 m x 60 m floor."""
    area = box(1, 28, 59, 32).union(box(28, 1, 32, 59))
    return SoftConstraints(make_map(area, 60.0, 60.0), {})


def at(soft: SoftConstraints, name: str, x: float, y: float, degrees: float) -> float:
    return float(soft.term(name, np.array([[x, y]]), np.array([np.radians(degrees)]))[0])


@pytest.mark.parametrize("name", ["direction_raw", "visibility_raw"])
def test_heading_terms_prefer_the_corridor_axis(cross: SoftConstraints, name: str) -> None:
    for x, y, axis in ((12.0, 30.0, 0.0), (30.0, 12.0, 90.0)):
        along, back = at(cross, name, x, y, axis), at(cross, name, x, y, axis + 180)
        diagonal, across = at(cross, name, x, y, axis + 45), at(cross, name, x, y, axis + 90)
        assert along == pytest.approx(0.0, abs=0.02) and back == pytest.approx(0.0, abs=0.02)
        assert along > diagonal > across
        # Normalizing shifts all headings of one place equally.
        shift = at(cross, name.removesuffix("_raw"), x, y, axis) - along
        assert at(cross, name.removesuffix("_raw"), x, y, axis + 90) - across == pytest.approx(shift)
        assert shift > 0.0


@pytest.mark.parametrize("name", ["direction", "visibility"])
@pytest.mark.parametrize("strength", [0.3, 3.0])
def test_heading_terms_are_densities(cross: SoftConstraints, name: str, strength: float) -> None:
    """Averaged over all headings the likelihood is one, wherever the particle is."""
    heading = np.radians(np.arange(360.0))
    for x, y in ((12.0, 30.0), (30.0, 30.0), (30.0, 34.0)):
        values = cross.term(name, np.tile([[x, y]], (360, 1)), heading, strength)
        assert np.exp(values).mean() == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize("name", ["direction_raw", "visibility_raw"])
def test_junction_allows_every_corridor(cross: SoftConstraints, name: str) -> None:
    scores = [at(cross, name, 30.0, 30.0, d) for d in (0, 90, 180, 270)]
    assert min(scores) > -0.05


def test_direction_is_silent_in_open_space() -> None:
    hall = SoftConstraints(make_map(box(1, 1, 59, 59), 60.0, 60.0), {})
    assert all(abs(at(hall, "direction", 30.0, 30.0, d)) < 0.02 for d in range(0, 360, 15))


def test_centerline_is_highest_in_the_middle(cross: SoftConstraints) -> None:
    middle, side, wall = (at(cross, "centerline", 12.0, y, 0.0) for y in (30.0, 31.0, 31.9))
    assert middle > side > wall >= -1.0
    assert middle == pytest.approx(0.0, abs=0.05)


def test_terms_are_finite_and_combine(cross: SoftConstraints) -> None:
    rng = np.random.default_rng(0)
    xy, heading = rng.uniform(-1.0, 61.0, (500, 2)), rng.uniform(-9.0, 9.0, 500)
    terms = {name: cross.term(name, xy, heading) for name in SOFT_NAMES}
    assert all(np.isfinite(t).all() for t in terms.values())
    both = SoftConstraints(cross.map, {"direction": 2.0, "centerline": 0.5, "distance": 0.0})
    expected = cross.term("direction", xy, heading, 2.0) + 0.5 * terms["centerline"]
    assert np.allclose(both.log_likelihood(xy, heading), expected)
    with pytest.raises(ValueError):
        SoftConstraints(cross.map, {"typo": 1.0})


def test_cache_round_trip(cross: SoftConstraints, tmp_path: Path) -> None:
    SoftConstraints(cross.map, {}, tmp_path)
    loaded = SoftConstraints(cross.map, {}, tmp_path)
    assert np.array_equal(loaded.rays, cross.rays) and np.array_equal(loaded.offset, cross.offset)


def _straight_walk(n: int = 40) -> StepSequence:
    """Straight corridor walk whose measured start heading is 12 degrees off."""
    bias = np.radians(12.0)
    lengths, deltas = np.full(n, 0.6), np.zeros(n)
    xy = np.array([3.0, 30.0]) + 0.6 * np.arange(n + 1)[:, None] * [np.cos(bias), np.sin(bias)]
    return StepSequence(
        np.arange(1, n + 1) * 550, lengths, deltas, np.full(n, bias), xy, xy[0], bias
    )


def test_filter_uses_the_given_constraints(cross: SoftConstraints) -> None:
    steps = _straight_walk()

    def heading_error(strengths) -> float:
        soft = SoftConstraints(cross.map, strengths)
        runs = [
            run_particle_filter(steps, cross.map, CONFIG, seed, True, True, soft)
            for seed in range(4)
        ]
        return float(np.mean([np.abs(r.est_heading[5:]).mean() for r in runs]))

    assert heading_error({"direction": 1.0}) < heading_error({})


def test_distance_term_matches_the_original_soft_constraint(cross: SoftConstraints) -> None:
    steps = _straight_walk(20)
    original = run_particle_filter(steps, cross.map, CONFIG, 3, True, True)
    wrapped = run_particle_filter(
        steps, cross.map, CONFIG, 3, True, True, SoftConstraints(cross.map, {"distance": 1.0})
    )
    assert np.allclose(original.est_xy, wrapped.est_xy)
