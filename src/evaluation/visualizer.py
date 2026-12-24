"""[Member A] Floorplan, soft-likelihood heatmap, trajectory and error-CDF figures."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

from src.map_data.map_model import BaseMapModel

PathLike = Union[str, Path]

INK, MUTED, GRID, WALL, BLOCKED = "#191919", "#666666", "#e7e7e7", "#8a8a8a", "#efefef"
# Fixed color per method, so a method looks the same in every figure.
METHOD_COLORS = {"Pure PDR": "#257de0", "PF-Hard": "#f47230", "PF-Hard+Soft": "#00b894"}
METHOD_STYLES = {"Pure PDR": "--", "PF-Hard": "-", "PF-Hard+Soft": "-"}
_BLUES = LinearSegmentedColormap.from_list("likelihood", ["#ffffff", "#84b9f3", "#257de0"])


def _style(ax: Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#c2c2c2")


def _save(fig: plt.Figure, path: PathLike) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _view(points: np.ndarray, margin: float = 8.0) -> Tuple[np.ndarray, np.ndarray]:
    """Square view window around `points`."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    center, half = (lo + hi) / 2.0, max(hi - lo) / 2.0 + margin
    return center - half, center + half


def _draw_map(ax: Axes, map_model: BaseMapModel) -> None:
    extent = (0.0, map_model.width, 0.0, map_model.height)
    ax.imshow(
        map_model.walkable_mask, origin="lower", extent=extent, interpolation="nearest",
        cmap=ListedColormap([BLOCKED, "#ffffff"]), vmin=0, vmax=1,
    )
    ax.add_collection(
        LineCollection(map_model.walls.reshape(-1, 2, 2), colors=WALL, linewidths=0.8)
    )


def _draw_waypoints(ax: Axes, waypoints: np.ndarray) -> None:
    ax.plot(
        waypoints[:, 1], waypoints[:, 2], "o", color=INK, markersize=7,
        markeredgecolor="white", markeredgewidth=1.2, label="Ground-truth waypoints", zorder=6,
    )
    # Surveyors often revisit a spot: merge the order numbers that share a position.
    labels: Dict[Tuple[float, float], list] = {}
    for order, (x, y) in enumerate(waypoints[:, 1:3]):
        labels.setdefault((round(x, 1), round(y, 1)), []).append(str(order))
    for position, orders in labels.items():
        ax.annotate(
            ",".join(orders), position, textcoords="offset points", xytext=(7, 6),
            fontsize=8, color=INK, zorder=7,
            bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.75},
        )


def plot_map_alignment(
    map_model: BaseMapModel, waypoints: np.ndarray, path: PathLike, title: str = ""
) -> Path:
    """Walls, soft-likelihood heatmap and waypoints, to check coordinate alignment."""
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    field = np.ma.masked_where(~map_model.walkable_mask, map_model.soft_likelihood_grid)
    ax.set_facecolor(BLOCKED)
    image = ax.imshow(
        field, origin="lower", extent=(0.0, map_model.width, 0.0, map_model.height),
        cmap=_BLUES, vmin=0.0, vmax=1.0, interpolation="nearest",
    )
    ax.add_collection(
        LineCollection(map_model.walls.reshape(-1, 2, 2), colors=WALL, linewidths=0.8)
    )
    _draw_waypoints(ax, waypoints)
    lo, hi = _view(waypoints[:, 1:3])
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), aspect="equal")
    _style(ax, title or "Soft likelihood field and waypoints", "x (m)", "y (m)")
    bar = fig.colorbar(image, ax=ax, shrink=0.8)
    bar.set_label("Soft likelihood", color=MUTED)
    bar.ax.tick_params(colors=MUTED, labelsize=8)
    ax.legend(loc="best", fontsize=8, labelcolor=MUTED)
    return _save(fig, path)


def plot_trajectories(
    map_model: BaseMapModel,
    trajectories: Dict[str, np.ndarray],
    waypoints: np.ndarray,
    path: PathLike,
    title: str = "",
) -> Path:
    """Overlay the `(K+1, 2)` trajectories of several methods on the floor plan."""
    fig, ax = plt.subplots(figsize=(7.5, 7.0))
    _draw_map(ax, map_model)
    for name, xy in trajectories.items():
        ax.plot(
            xy[:, 0], xy[:, 1], METHOD_STYLES.get(name, "-"), linewidth=2.0,
            color=METHOD_COLORS.get(name, MUTED), label=name, zorder=4,
        )
    _draw_waypoints(ax, waypoints)
    lo, hi = _view(np.vstack([waypoints[:, 1:3], *trajectories.values()]), margin=4.0)
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), aspect="equal")
    _style(ax, title or "Trajectory comparison", "x (m)", "y (m)")
    ax.legend(loc="best", fontsize=8, labelcolor=MUTED)
    return _save(fig, path)


def plot_error_cdf(
    errors: Dict[str, np.ndarray], path: PathLike, title: Optional[str] = None
) -> Path:
    """Empirical CDF of the waypoint errors of each method."""
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    for name, values in errors.items():
        x = np.concatenate([[0.0], np.sort(values)])
        y = np.arange(len(x)) / (len(x) - 1)
        ax.step(
            x, y, METHOD_STYLES.get(name, "-"), where="post", linewidth=2.0,
            color=METHOD_COLORS.get(name, MUTED), label=name,
        )
    ax.set_ylim(0.0, 1.02)
    ax.set_xlim(left=0.0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax, title or "Error CDF", "Position error at waypoints (m)", "Fraction of waypoints")
    ax.legend(loc="lower right", fontsize=9, labelcolor=MUTED)
    return _save(fig, path)
