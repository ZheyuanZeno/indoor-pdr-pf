"""Run the PDR front end once on every trace of `data/full` and cache the result.

    python scripts/prepare_full_data.py

Each trace becomes one small `StepSequence` file under `data/processed/steps/`, with its
waypoints and a check of the ground truth against the map in `meta`. The particle-filter
comparison reads only these files.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.map_data.map_builder import build_map  # noqa: E402
from src.map_data.soft_constraints import SoftConstraints  # noqa: E402
from src.map_data.trace_parser import parse_trace  # noqa: E402
from src.pdr.pdr_pipeline import run_pdr  # noqa: E402

STEPS_DIR = ROOT / "data" / "processed" / "steps"
CONFIG = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
CACHE_DIR = ROOT / CONFIG["map"]["cache_dir"]


def off_map_distance(map_model, xy: np.ndarray) -> np.ndarray:
    """Distance in meters from each point to the nearest walkable cell."""
    gap = ndimage.distance_transform_edt(~map_model.walkable_mask, sampling=map_model.resolution)
    rows, cols = gap.shape
    col = np.clip((xy[:, 0] / map_model.resolution).astype(int), 0, cols - 1)
    row = np.clip((xy[:, 1] / map_model.resolution).astype(int), 0, rows - 1)
    return gap[row, col]


def prepare_floor(floor_dir: Path) -> str:
    floor = f"{floor_dir.parent.name}_{floor_dir.name}"
    map_model = build_map(floor_dir, CONFIG["map"], CACHE_DIR)
    SoftConstraints(map_model, {}, CACHE_DIR)  # fill the cache
    done, failed = 0, []
    for path in sorted((floor_dir / "path_data_files").glob("*.txt")):
        target = STEPS_DIR / floor / f"{path.stem}.npz"
        if target.exists():
            done += 1
            continue
        try:
            trace = parse_trace(path, CONFIG["data"]["sampling_rate_hz"])
            steps = run_pdr(trace, CONFIG)
        except (ValueError, IndexError) as error:
            failed.append(f"{path.stem}: {error}")
            continue
        steps.meta["waypoints"] = trace.waypoints.tolist()
        steps.meta["off_map_m"] = off_map_distance(map_model, trace.waypoints[:, 1:3]).tolist()
        steps.save_npz(target)
        done += 1
    return "\n".join([f"{floor}: {done} prepared, {len(failed)} unusable", *failed])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--floors", nargs="*", help="e.g. site2/F8 (default: all)")
    args = parser.parse_args()
    raw = ROOT / "data" / "full"
    floors = [raw / f for f in args.floors] if args.floors else sorted(raw.glob("*/*"))
    with ProcessPoolExecutor(args.workers) as pool:
        for message in pool.map(prepare_floor, floors):
            print(message, flush=True)


if __name__ == "__main__":
    main()
