"""Statistics, tables and figures of the soft-constraint comparison.

    python scripts/analyze_soft_constraints.py

Reads the CSV and NPZ files in `outputs/soft_constraints/`.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.visualizer import GRID, INK, MUTED, _save, _style  # noqa: E402

OUT_DIR = ROOT / "outputs" / "soft_constraints"
BASELINE = "PF-Hard"
N_BOOT = 10000
BLUE = "#257de0"
# Constraints shown in the tuning figure: the variant of each that went into the test.
PANELS = {
    "distance": "Distance", "direction_raw": "Direction",
    "visibility": "Visibility", "centerline": "Centerline",
}

Table = Dict[str, Dict[str, np.ndarray]]


def load(name: str) -> Tuple[Table, np.ndarray, Dict[str, np.ndarray]]:
    """Per-trace metrics averaged over seeds, floor of each trace, pooled waypoint errors."""
    with open(OUT_DIR / f"{name}.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    data = np.load(OUT_DIR / f"{name}_waypoints.npz")
    chunks = np.split(data["errors"], np.cumsum(data["counts"])[:-1])
    metrics = ("mean", "median", "max", "final", "hit2m", "crossings", "reseeds", "resamples")
    values: Dict[str, Dict[str, List[List[float]]]] = {}
    pooled: Dict[str, List[np.ndarray]] = {}
    floors: Dict[str, str] = {}
    for row, errors in zip(rows, chunks):
        floors[row["trace"]] = row["floor"]
        values.setdefault(row["method"], {}).setdefault(row["trace"], []).append(
            [float(row[m]) for m in metrics]
        )
        pooled.setdefault(row["method"], []).append(errors)
    traces = list(floors)
    table = {
        method: dict(
            zip(metrics, np.array([np.mean(by_trace[t], axis=0) for t in traces]).T, strict=True)
        )
        for method, by_trace in values.items()
    }
    return table, np.array([floors[t] for t in traces]), {
        method: np.concatenate(parts) for method, parts in pooled.items()
    }


def bootstrap_ci(diff: np.ndarray, floors: np.ndarray, whole_floors: bool) -> Tuple[float, float]:
    """95% interval of the mean difference, resampling traces within floors or whole floors."""
    rng = np.random.default_rng(0)
    groups = [diff[floors == f] for f in dict.fromkeys(floors)]
    if whole_floors:
        sums, sizes = np.array([g.sum() for g in groups]), np.array([len(g) for g in groups])
        pick = rng.integers(0, len(groups), (N_BOOT, len(groups)))
        means = sums[pick].sum(1) / sizes[pick].sum(1)
    else:
        total = sum(rng.choice(g, (N_BOOT, len(g))).sum(1) for g in groups)
        means = total / len(diff)
    return tuple(np.percentile(means, [2.5, 97.5]))


def holm(p_values: List[float]) -> np.ndarray:
    order = np.argsort(p_values)
    n = len(p_values)
    adjusted = np.maximum.accumulate([(n - i) * p_values[j] for i, j in enumerate(order)])
    out = np.empty(n)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def compare(table: Table, floors: np.ndarray) -> Dict[str, Dict[str, float]]:
    base = table[BASELINE]["mean"]
    names = [m for m in table if m not in (BASELINE, "Pure PDR")]
    out = {}
    for name in names:
        diff = table[name]["mean"] - base
        by_floor = [diff[floors == f].mean() for f in dict.fromkeys(floors)]
        out[name] = {
            "diff": diff.mean(),
            "percent": 100.0 * diff.mean() / base.mean(),
            "ci": bootstrap_ci(diff, floors, False),
            "floor_ci": bootstrap_ci(diff, floors, True),
            "p": stats.wilcoxon(diff).pvalue,
            "better": np.mean(diff < 0.0),
            "floors_better": int(np.sum(np.array(by_floor) < 0.0)),
        }
    for name, p in zip(names, holm([out[n]["p"] for n in names])):
        out[name]["p_holm"] = p
    return out


def format_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def summarize(table: Table, floors: np.ndarray, pooled: Dict[str, np.ndarray]) -> str:
    result, n_floors = compare(table, floors), len(set(floors))
    lines = [
        f"{len(floors)} test traces on {n_floors} floors.",
        "",
        "| Method | Mean (m) | Median (m) | P95 (m) | Within 2 m | Wall crossings / trace | Reseeds / trace |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, t in table.items():
        err = pooled[name]
        lines.append(
            f"| {name} | {t['mean'].mean():.3f} | {np.median(err):.2f} | {np.percentile(err, 95):.2f}"
            f" | {100 * np.mean(err <= 2.0):.1f}% | {t['crossings'].mean():.2f} | {t['reseeds'].mean():.2f} |"
        )
    lines += [
        "",
        "Mean is averaged over traces; median, P95 and hit rate are pooled over waypoints.",
        "",
        f"Paired comparison with {BASELINE} (negative = better):",
        "",
        "| Method | Difference (m) | 95% CI, traces | 95% CI, whole floors | Relative | Better traces | Better floors | Holm p |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in result.items():
        lines.append(
            f"| {name} | {r['diff']:+.3f} | [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]"
            f" | [{r['floor_ci'][0]:+.3f}, {r['floor_ci'][1]:+.3f}] | {r['percent']:+.1f}%"
            f" | {100 * r['better']:.0f}% | {r['floors_better']}/{n_floors} | {format_p(r['p_holm'])} |"
        )
    lines += ["", "Mean error per floor (m):", "", "| Floor | Traces | " + " | ".join(table) + " |"]
    lines.append("|" + "---|" * (2 + len(table)))
    for floor in dict.fromkeys(floors):
        cells = " | ".join(f"{t['mean'][floors == floor].mean():.2f}" for t in table.values())
        lines.append(f"| {floor} | {np.sum(floors == floor)} | {cells} |")
    return "\n".join(lines) + "\n"


def plot_differences(table: Table, floors: np.ndarray, path: Path) -> None:
    """Dot and interval per method: change of the mean error against PF-Hard."""
    result = compare(table, floors)
    names = list(result)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(names) + 1.6))
    ax.axvline(0.0, color=MUTED, linewidth=1.0)
    for y, name in enumerate(names):
        r = result[name]
        ax.plot(r["ci"], [y, y], color=BLUE, linewidth=2, solid_capstyle="round")
        ax.plot(r["diff"], y, "o", color=BLUE, markersize=9, markeredgecolor="white")
        ax.annotate(
            f"{r['diff']:+.2f} m", (r["ci"][1], y), textcoords="offset points",
            xytext=(8, 0), va="center", fontsize=9, color=INK,
        )
    ax.set_yticks(range(len(names)), names)
    _style(ax, f"Change in mean error against {BASELINE}", "Difference (m), 95% CI; left is better", "")
    ax.tick_params(axis="y", colors=INK, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.margins(x=0.18)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    _save(fig, path)


def plot_tuning(path: Path) -> None:
    """Mean tuning error against the strength of each constraint, one panel each."""
    table: Table = {}
    for name in ("tune_single", "tune_normalized", "tune_extended"):
        table.update(load(name)[0])
    base = table[BASELINE]["mean"].mean()
    curves: Dict[str, List[Tuple[float, float]]] = {}
    for label, t in table.items():
        name, _, strength = label.partition(" ")
        if name in PANELS:
            curves.setdefault(PANELS[name], []).append((float(strength), t["mean"].mean()))
    fig, axes = plt.subplots(1, len(curves), figsize=(3.0 * len(curves), 3.0), sharey=True)
    for ax, (name, points) in zip(axes, sorted(curves.items(), key=lambda c: list(PANELS.values()).index(c[0]))):
        points = np.array(sorted(points))
        ax.axhline(base, color=MUTED, linewidth=1.2, linestyle="--", label=BASELINE)
        ax.plot(points[:, 0], points[:, 1], "o-", color=BLUE, linewidth=2, markersize=6, label="with soft constraint")
        ax.set_xscale("log")
        _style(ax, name, "Strength", "Mean error on tuning floors (m)" if ax is axes[0] else "")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    _save(fig, path)


def main() -> None:
    plot_tuning(OUT_DIR / "tuning.png")
    if (OUT_DIR / "test.csv").exists():
        table, floors, pooled = load("test")
        summary = summarize(table, floors, pooled)
        (OUT_DIR / "summary.md").write_text(summary, encoding="utf-8")
        print(summary)
        plot_differences(table, floors, OUT_DIR / "differences.png")


if __name__ == "__main__":
    main()
