"""[All Members] End-to-end integration tests wiring Member A, Member B, and Member C."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.evaluation.metrics import evaluate_trajectory
from src.map_data.map_builder import build_map
from src.map_data.trace_parser import parse_trace
from src.pdr.pdr_pipeline import run_pdr
from src.pf.particle_filter import run_particle_filter

ROOT = Path(__file__).resolve().parents[1]
TRACES = sorted((ROOT / "data" / "raw").glob("*/*/path_data_files/*.txt"))


@pytest.mark.skipif(not TRACES, reason="Microsoft sample data is not downloaded")
def test_real_trace_end_to_end() -> None:
    config = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    trace = parse_trace(TRACES[0])
    model = build_map(TRACES[0].parent.parent, config["map"])
    assert model.is_walkable(trace.waypoints[:, 1:3]).all()  # map and truth are aligned

    steps = run_pdr(trace, config)
    assert len(steps.step_lengths) > 10
    result = run_particle_filter(steps, model, config)
    assert model.is_walkable(result.est_xy).all()
    scores = evaluate_trajectory(result.timestamps_ms, result.est_xy, trace.waypoints, model)
    assert scores["wall_crossings"] == 0
    assert np.isfinite(scores["mean"]) and scores["mean"] < 10.0
