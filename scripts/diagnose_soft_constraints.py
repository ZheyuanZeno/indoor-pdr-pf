"""Do the soft constraints tell the true pose from a wrong one? Tuning floors only.

    python scripts/diagnose_soft_constraints.py

At every step the log-likelihood (strength 1) of the true pose, interpolated between the
waypoints, is compared with that of the PF-Hard estimate. A useful constraint scores the
truth higher, above all where the estimate is far off. The waypoint errors of PF-Hard in
straight corridors are also split into a part along and a part across the corridor: the
soft constraints can only correct the second one. Last, the step lengths are rescaled to the
true walked distance of each trace, to see how much a perfect step length would be worth.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_soft_constraints as csc  # noqa: E402

NAMES = ("distance", "direction", "visibility", "centerline")
WRONG_M = 3.0  # a trace counts as wrong above this mean error
STRAIGHT = 0.5  # elongation of a place that counts as a straight corridor


def oracle_step_length(floor: str) -> np.ndarray:
    """PF-Hard mean error per trace before and after correcting the total distance."""
    map_model, _ = csc.load_floor(floor)
    rows = []
    for trace_id in [t for f, t in csc.select_traces("tune")[0] if f == floor]:
        path = csc.STEPS_DIR / floor.replace("/", "_") / f"{trace_id}.npz"
        steps = csc.StepSequence.load_npz(path)
        way = np.asarray(steps.meta["waypoints"])
        inside = (steps.step_timestamps_ms > way[0, 0]) & (steps.step_timestamps_ms <= way[-1, 0])
        truth = np.hypot(*np.diff(way[:, 1:], axis=0).T).sum()
        scale = truth / max(steps.step_lengths[inside].sum(), 1e-6)
        fixed = replace(steps, step_lengths=steps.step_lengths * scale)
        row = []
        for sequence in (steps, fixed):
            runs = [
                csc.run_particle_filter(sequence, map_model, csc.CONFIG, 42 + s, True, False)
                for s in range(3)
            ]
            row.append(np.mean([csc.waypoint_errors(r.timestamps_ms, r.est_xy, way).mean() for r in runs]))
        rows.append(row)
    return np.array(rows)


def diagnose_floor(floor: str) -> dict:
    map_model, soft = csc.load_floor(floor)
    jobs = [t for f, t in csc.select_traces("tune")[0] if f == floor]
    diffs, errors, clearance, angles, split = [], [], [], [], []
    for trace_id in jobs:
        path = csc.STEPS_DIR / floor.replace("/", "_") / f"{trace_id}.npz"
        steps = csc.StepSequence.load_npz(path)
        way = np.asarray(steps.meta["waypoints"])
        clearance.append(map_model.distance_grid[map_model._cells(way[:, 1:])[:2]])
        result = csc.run_particle_filter(steps, map_model, csc.CONFIG, 42, True, False)
        nearest = np.argmin(np.abs(result.timestamps_ms[None] - way[1:, :1]), axis=1)
        error, cell = result.est_xy[nearest] - way[1:, 1:], soft._indices(way[1:, 1:], soft._stride)
        axis = np.column_stack([np.cos(soft.axis[cell]), np.sin(soft.axis[cell])])
        along = np.sum(error * axis, axis=1)
        across = error[:, 1] * axis[:, 0] - error[:, 0] * axis[:, 1]
        split.append(np.abs(np.column_stack([along, across]))[soft.elongation[cell] > STRAIGHT])
        times = steps.step_timestamps_ms
        leg = np.clip(np.searchsorted(way[:, 0], times) - 1, 0, len(way) - 2)
        move = way[leg + 1, 1:] - way[leg, 1:]
        ratio = (times - way[leg, 0]) / np.maximum(way[leg + 1, 0] - way[leg, 0], 1.0)
        truth = way[leg, 1:] + ratio[:, None] * move
        heading = np.arctan2(move[:, 1], move[:, 0])
        estimate, est_heading = result.est_xy[1:], result.est_heading[1:]
        # Between waypoints the walk is only known to be roughly straight.
        ok = (ratio >= 0) & (ratio <= 1) & (np.hypot(*move.T) > 1.0) & map_model.is_walkable(truth)
        if not ok.any():
            continue
        diffs.append(
            [np.mean(soft.term(n, truth[ok], heading[ok]) - soft.term(n, estimate[ok], est_heading[ok]))
             for n in NAMES]
        )
        errors.append(np.hypot(*(truth - estimate)[ok].T).mean())
        cell = soft._indices(truth[ok], soft._stride)
        straight = soft.elongation[cell] > STRAIGHT
        angles.append(np.degrees(np.arcsin(np.abs(np.sin(heading[ok] - soft.axis[cell]))))[straight])
    return {
        "diffs": np.array(diffs), "errors": np.array(errors),
        "clearance": np.concatenate(clearance), "angles": np.concatenate(angles),
        "split": np.concatenate(split),
    }


def main() -> None:
    with ProcessPoolExecutor(6) as pool:
        oracle = pool.map(oracle_step_length, csc.FLOORS["tune"])
        parts = list(pool.map(diagnose_floor, csc.FLOORS["tune"]))
        oracle = np.vstack(list(oracle)).mean(axis=0)
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    wrong = data["errors"] > WRONG_M
    report = {
        "traces": len(wrong), "traces_wrong": int(wrong.sum()),
        "waypoints_within_0.8m_of_wall": float(np.mean(data["clearance"] < 0.8)),
        "angle_to_corridor_axis_deg_p50_p75_p90": np.percentile(data["angles"], [50, 75, 90]).round(1).tolist(),
    }
    split = data["split"]
    report["straight_corridor_errors"] = {
        "waypoints": len(split),
        "median_along_m": round(float(np.median(split[:, 0])), 2),
        "median_across_m": round(float(np.median(split[:, 1])), 2),
        "share_of_squared_error_along": round(float((split[:, 0] ** 2).sum() / (split**2).sum()), 3),
    }
    report["pf_hard_mean_error_m"] = {
        "as_is": round(float(oracle[0]), 2), "with_true_total_distance": round(float(oracle[1]), 2)
    }
    for i, name in enumerate(NAMES):
        d = data["diffs"][:, i]
        report[name] = {
            "mean_gain_of_truth": round(float(d.mean()), 4),
            "truth_scores_higher": round(float(np.mean(d > 0)), 3),
            "truth_scores_higher_when_wrong": round(float(np.mean(d[wrong] > 0)), 3),
        }
    csc.OUT_DIR.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2)
    (csc.OUT_DIR / "diagnosis.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
