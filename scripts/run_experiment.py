"""End-to-end ablation runner: Pure PDR vs PF-Hard vs PF-Hard+Soft.

Every trace under `data/raw/<site>/<floor>/path_data_files/`:
    python scripts/run_experiment.py
One trace:
    python scripts/run_experiment.py --trace <trace.txt> --floor-dir <floor_dir>
"""

from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import evaluate_trajectory, waypoint_errors  # noqa: E402
from src.evaluation.visualizer import (  # noqa: E402
    plot_error_cdf,
    plot_map_alignment,
    plot_trajectories,
)
from src.map_data.map_builder import build_map  # noqa: E402
from src.map_data.map_model import MapModel  # noqa: E402
from src.map_data.trace_parser import parse_trace  # noqa: E402
from src.pdr.pdr_pipeline import run_pdr  # noqa: E402
from src.pf.particle_filter import run_particle_filter  # noqa: E402

PF_MODES = {"PF-Hard": False, "PF-Hard+Soft": True}  # name -> use_soft_constraints
METHODS = ("Pure PDR", *PF_MODES)
METRICS = ("mean", "median", "p95", "rmse", "final", "wall_crossings")


def load_config(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_traces(raw_dir: Path) -> List[Tuple[Path, Path]]:
    """List `(trace_file, floor_dir)` pairs of the raw dataset layout."""
    traces = sorted(raw_dir.glob("*/*/path_data_files/*.txt"))
    return [(trace, trace.parent.parent) for trace in traces]


def load_map(floor_dir: Path, cfg: Dict[str, Any]) -> MapModel:
    return build_map(floor_dir, cfg["map"], ROOT / cfg["map"]["cache_dir"])


def run_trace(
    trace_path: Path, floor_dir: Path, cfg: Dict[str, Any], seeds: List[int], out_dir: Path
) -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """Run all methods on one trace; returns table rows and pooled waypoint errors."""
    map_model = load_map(floor_dir, cfg)
    trace = parse_trace(trace_path, cfg["data"]["sampling_rate_hz"])
    trace_id = trace.meta["trace_id"]
    trace.save_npz(ROOT / "data" / "processed" / f"trace_{trace_id}.npz")
    steps = run_pdr(trace, cfg)
    times = np.concatenate([[steps.meta["start_timestamp_ms"]], steps.step_timestamps_ms])

    runs = {"Pure PDR": [(times, steps.raw_pdr_xy, True)]}
    for name, use_soft in PF_MODES.items():
        results = [run_particle_filter(steps, map_model, cfg, s, True, use_soft) for s in seeds]
        results[0].save_npz(out_dir / "results" / f"{trace_id}_{results[0].meta['mode']}.npz")
        runs[name] = [(r.timestamps_ms, r.est_xy, r.survival_flag) for r in results]

    rows, errors = [], {}
    floor = f"{trace.meta['site_id']}/{trace.meta['floor_id']}"
    for name, outputs in runs.items():
        scores = [evaluate_trajectory(t, xy, trace.waypoints, map_model) for t, xy, _ in outputs]
        rows.append(
            {
                "floor": floor,
                "trace": trace_id,
                "method": name,
                **{m: float(np.mean([s[m] for s in scores])) for m in METRICS},
                "survival": float(np.mean([alive for *_, alive in outputs])),
            }
        )
        errors[name] = np.concatenate(
            [waypoint_errors(t, xy, trace.waypoints) for t, xy, _ in outputs]
        )

    figures = out_dir / "figures"
    plot_map_alignment(
        map_model, trace.waypoints, figures / f"{trace_id}_map.png", f"{floor}  {trace_id}"
    )
    plot_trajectories(
        map_model,
        {name: outputs[0][1] for name, outputs in runs.items()},
        trace.waypoints,
        figures / f"{trace_id}_trajectories.png",
        f"{floor}  {trace_id}  (seed {seeds[0]})",
    )
    return rows, errors


def summarize(rows: List[Dict[str, Any]], errors: Dict[str, np.ndarray]) -> str:
    """Markdown summary with errors pooled over all waypoints and seeds."""
    lines = [
        "| Method | Mean (m) | Median (m) | P95 (m) | RMSE (m) | Wall crossings / trace |",
        "|---|---|---|---|---|---|",
    ]
    for name in METHODS:
        err = errors[name]
        crossings = np.mean([r["wall_crossings"] for r in rows if r["method"] == name])
        lines.append(
            f"| {name} | {err.mean():.2f} | {np.median(err):.2f} | {np.percentile(err, 95):.2f}"
            f" | {np.sqrt(np.mean(err**2)):.2f} | {crossings:.2f} |"
        )
    lines += ["", "Mean error per trace (m):", "", "| Floor | Trace | " + " | ".join(METHODS) + " |"]
    lines.append("|" + "---|" * (2 + len(METHODS)))
    for trace_id in dict.fromkeys(r["trace"] for r in rows):
        group = {r["method"]: r for r in rows if r["trace"] == trace_id}
        cells = " | ".join(f"{group[name]['mean']:.2f}" for name in METHODS)
        lines.append(f"| {group['Pure PDR']['floor']} | {trace_id} | {cells} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run offline Map-Aided PDR Particle Filter ablation experiments."
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--trace", type=Path, help="Microsoft 2.0 trace .txt (default: all)")
    parser.add_argument("--floor-dir", type=Path, help="Folder with floor_info.json etc.")
    parser.add_argument("--workers", type=int, default=4, help="Traces processed in parallel")
    parser.add_argument("--num-seeds", type=int, default=10, help="Repeated PF runs to average")
    args = parser.parse_args()
    if (args.trace is None) != (args.floor_dir is None):
        parser.error("--trace and --floor-dir must be given together")
    if args.num_seeds < 1:
        parser.error("--num-seeds must be at least 1")

    cfg = load_config(args.config)
    jobs = [(args.trace, args.floor_dir)] if args.trace else find_traces(ROOT / "data" / "raw")
    if not jobs:
        parser.error("no traces found under data/raw")
    out_dir = ROOT / cfg["experiment"]["output_dir"]
    seeds = [cfg["experiment"]["seed"] + i for i in range(args.num_seeds)]

    for floor_dir in dict.fromkeys(floor for _, floor in jobs):
        load_map(floor_dir, cfg)  # fill the cache once, before the workers read it
    rows: List[Dict[str, Any]] = []
    pooled: Dict[str, List[np.ndarray]] = {name: [] for name in METHODS}
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(jobs)))) as pool:
        outputs = pool.map(
            run_trace, *zip(*jobs), repeat(cfg), repeat(seeds), repeat(out_dir)
        )
        for (trace_path, _), (trace_rows, errors) in zip(jobs, outputs):
            rows += trace_rows
            for name in METHODS:
                pooled[name].append(errors[name])
            print(f"done {trace_path.stem}", flush=True)

    all_errors = {name: np.concatenate(values) for name, values in pooled.items()}
    plot_error_cdf(
        all_errors, out_dir / "figures" / "error_cdf.png", f"Error CDF over {len(jobs)} trace(s)"
    )
    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows, all_errors)
    (out_dir / "summary.md").write_text(summary, encoding="utf-8")
    print(f"\n{summary}\nOutputs written to {out_dir}")


if __name__ == "__main__":
    main()
