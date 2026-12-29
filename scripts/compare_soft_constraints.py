"""Compare soft map constraints; see docs/soft_constraints/protocol.md.

    python scripts/prepare_full_data.py
    python scripts/compare_soft_constraints.py tune --methods grid.json --name tune_single
    python scripts/compare_soft_constraints.py test --methods final.json --name test

A methods file maps a label to `null` (hard constraints only) or to the strengths of the
soft constraints, e.g. {"PF-Hard": null, "Direction": {"direction": 1.0}}.
Results go to `outputs/soft_constraints/<name>.csv` (one row per trace, method and seed)
and `<name>_waypoints.npz` (every waypoint error).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.schemas import StepSequence  # noqa: E402
from src.evaluation.metrics import count_wall_crossings, waypoint_errors  # noqa: E402
from src.map_data.map_builder import build_map  # noqa: E402
from src.map_data.map_model import MapModel  # noqa: E402
from src.map_data.soft_constraints import SoftConstraints  # noqa: E402
from src.pf.particle_filter import run_particle_filter  # noqa: E402

FLOORS = {
    "tune": ("site1/F1", "site1/F3", "site2/B1", "site2/F3", "site2/F5", "site2/F7"),
    "test": (
        "site1/B1", "site1/F2", "site1/F4", "site2/F1",
        "site2/F2", "site2/F4", "site2/F6", "site2/F8",
    ),
}
NUM_SEEDS = {"tune": 3, "test": 10}
MIN_WAYPOINTS, MIN_STEPS, MAX_OFF_MAP_M = 3, 20, 0.5
STEPS_DIR = ROOT / "data" / "processed" / "steps"
OUT_DIR = ROOT / "outputs" / "soft_constraints"
CONFIG = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
CACHE_DIR = ROOT / CONFIG["map"]["cache_dir"]
Methods = Dict[str, Optional[Dict[str, float]]]


def exclusion_reason(steps: StepSequence) -> str:
    """Why a trace is left out, or an empty string. Never looks at filter results."""
    if len(steps.meta["waypoints"]) < MIN_WAYPOINTS:
        return "fewer than 3 waypoints"
    if len(steps.step_lengths) < MIN_STEPS:
        return "fewer than 20 steps"
    if max(steps.meta["off_map_m"]) > MAX_OFF_MAP_M:
        return "waypoint outside walkable space"
    return ""


def select_traces(stage: str) -> Tuple[List[Tuple[str, str]], Dict[str, int]]:
    selected, excluded = [], {}
    for floor in FLOORS[stage]:
        for path in sorted((STEPS_DIR / floor.replace("/", "_")).glob("*.npz")):
            reason = exclusion_reason(StepSequence.load_npz(path))
            if reason:
                excluded[reason] = excluded.get(reason, 0) + 1
            else:
                selected.append((floor, path.stem))
    return selected, excluded


@lru_cache(maxsize=1)
def load_floor(floor: str) -> Tuple[MapModel, SoftConstraints]:
    map_model = build_map(ROOT / "data" / "full" / floor, CONFIG["map"], CACHE_DIR)
    return map_model, SoftConstraints(map_model, {}, CACHE_DIR)


def run_trace(
    job: Tuple[str, str], methods: Methods, num_seeds: int, config: Dict[str, Any] = CONFIG
) -> List[Tuple[Dict[str, Any], np.ndarray]]:
    floor, trace_id = job
    map_model, soft = load_floor(floor)
    steps = StepSequence.load_npz(STEPS_DIR / floor.replace("/", "_") / f"{trace_id}.npz")
    waypoints = np.asarray(steps.meta["waypoints"])
    times = np.concatenate([[steps.meta["start_timestamp_ms"]], steps.step_timestamps_ms])
    out = []

    def record(method: str, seed: int, xy: np.ndarray, reseeds: int, resamples: int, sec: float):
        err = waypoint_errors(times, xy, waypoints)
        row = {
            "floor": floor, "trace": trace_id, "method": method, "seed": seed,
            "steps": len(steps.step_lengths), "mean": err.mean(), "median": np.median(err),
            "max": err.max(), "final": err[-1], "hit2m": np.mean(err <= 2.0),
            "crossings": count_wall_crossings(xy, map_model), "reseeds": reseeds,
            "resamples": resamples, "seconds": sec,
        }
        out.append((row, err))

    record("Pure PDR", 0, steps.raw_pdr_xy, 0, 0, 0.0)
    for method, strengths in methods.items():
        soft.strengths = dict(strengths or {})
        for seed in range(num_seeds):
            r = run_particle_filter(
                steps, map_model, config, config["experiment"]["seed"] + seed,
                True, strengths is not None, soft,
            )
            meta = r.meta
            record(method, seed, r.est_xy, meta["n_reseeds"], meta["n_resamples"], meta["runtime_sec"])
    return out


def run_chunk(args: Tuple[List[Tuple[str, str]], Methods, int, Dict[str, Any]]):
    jobs, methods, num_seeds, settings = args
    config = {**CONFIG, "pf": {**CONFIG["pf"], **settings}}
    return [item for job in jobs for item in run_trace(job, methods, num_seeds, config)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=FLOORS)
    parser.add_argument("--methods", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--pf", nargs="*", default=[], help="filter settings, e.g. num_particles=3000")
    args = parser.parse_args()
    settings = {key: yaml.safe_load(value) for key, value in (item.split("=") for item in args.pf)}
    methods: Methods = json.loads(args.methods.read_text(encoding="utf-8"))

    traces, excluded = select_traces(args.stage)
    print(f"{len(traces)} traces, excluded: {excluded}", flush=True)
    chunks = []
    for floor in FLOORS[args.stage]:
        jobs = [t for t in traces if t[0] == floor]
        chunks += [
            (jobs[i : i + 8], methods, NUM_SEEDS[args.stage], settings)
            for i in range(0, len(jobs), 8)
        ]

    started, results = time.time(), []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, part in enumerate(pool.map(run_chunk, chunks), 1):
            results += part
            if i % 10 == 0 or i == len(chunks):
                print(f"{i}/{len(chunks)} chunks, {time.time() - started:.0f} s", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / f"{args.name}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0][0]))
        writer.writeheader()
        writer.writerows(row for row, _ in results)
    np.savez_compressed(
        OUT_DIR / f"{args.name}_waypoints.npz",
        errors=np.concatenate([err for _, err in results]),
        counts=np.array([len(err) for _, err in results]),
    )
    summary: Dict[str, List[float]] = {}
    for row, _ in results:
        summary.setdefault(row["method"], []).append(row["mean"])
    # Every trace has the same number of seeds, so this is the mean over traces.
    for method, values in summary.items():
        print(f"{method:32s} {np.mean(values):.4f}")


if __name__ == "__main__":
    main()
