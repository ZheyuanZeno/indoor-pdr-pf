"""Frozen abstract map interface shared between Member A (implementation) and Member C (PF).

FROZEN CONTRACT — Member A implements `MapModel(BaseMapModel)` in this file;
Member C programs exclusively against `BaseMapModel` (and may subclass it for mock tests).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Tuple, Union

import numpy as np
import shapely

PathLike = Union[str, Path]


class BaseMapModel(ABC):
    """Vectorized indoor map interface providing hard and soft spatial constraints.

    All spatial query methods accept batched `(N, 2)` float arrays `[x, y]` in meters
    and return 1-D `(N,)` arrays so the particle filter stays fully vectorized.

    Required Attributes (set by concrete implementations):
        width: Physical floor width in meters.
        height: Physical floor height in meters.
        resolution: Grid resolution in meters per cell (e.g., 0.1).
        walls: (W, 4) float64 array of hard wall segments [x1, y1, x2, y2] in meters.
        walkable_mask: (H_grid, W_grid) bool array where True indicates walkable cells.
        distance_grid: (H_grid, W_grid) float32 array of Euclidean wall distances in meters.
        soft_likelihood_grid: (H_grid, W_grid) float32 array in [eps, 1.0].
    """

    width: float
    height: float
    resolution: float
    walls: np.ndarray
    walkable_mask: np.ndarray
    distance_grid: np.ndarray
    soft_likelihood_grid: np.ndarray

    @abstractmethod
    def is_inside_bounds(self, xy: np.ndarray) -> np.ndarray:
        """Check whether points lie inside [0, width) x [0, height).

        Args:
            xy: (N, 2) float array of [x, y] coordinates in meters.
        Returns:
            (N,) bool array.
        """

    @abstractmethod
    def is_walkable(self, xy: np.ndarray) -> np.ndarray:
        """Hard point constraint: check whether points lie in walkable space.

        Args:
            xy: (N, 2) float array of [x, y] coordinates in meters.
        Returns:
            (N,) bool array (False for out-of-bounds or non-walkable cells).
        """

    @abstractmethod
    def check_wall_crossing(
        self, prev_xy: np.ndarray, curr_xy: np.ndarray
    ) -> np.ndarray:
        """Hard segment constraint: check whether transitions cross any wall.

        Args:
            prev_xy: (N, 2) float array of previous particle positions in meters.
            curr_xy: (N, 2) float array of candidate new positions in meters.
        Returns:
            (N,) bool array where True indicates an illegal wall crossing.
        """

    @abstractmethod
    def query_soft_likelihood(self, xy: np.ndarray) -> np.ndarray:
        """Soft constraint: query human motion likelihood from wall-distance field.

        Args:
            xy: (N, 2) float array of [x, y] coordinates in meters.
        Returns:
            (N,) float64 array of likelihoods in [0.0, 1.0].
        """

    @abstractmethod
    def sample_valid_positions(
        self, n: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Uniformly sample `n` valid positions inside walkable space.

        Args:
            n: Number of positions to sample.
            rng: NumPy random generator for reproducibility.
        Returns:
            (n, 2) float64 array of valid [x, y] coordinates in meters.
        """

    @abstractmethod
    def save_cache(self, cache_dir: PathLike) -> None:
        """Persist precomputed map arrays and metadata to `cache_dir`."""

    @classmethod
    @abstractmethod
    def load_cache(cls, cache_dir: PathLike) -> "BaseMapModel":
        """Load precomputed map arrays and metadata from `cache_dir`."""


class MapModel(BaseMapModel):
    """Concrete map backed by a walkable raster plus exact wall segments.

    Point queries are raster lookups. Segment queries use an STR-tree over the wall
    segments, so only nearby walls take part in the exact intersection test.
    """

    _CACHE_FILE = "map_model.npz"

    def __init__(
        self,
        width: float,
        height: float,
        resolution: float,
        walls: np.ndarray,
        walkable_mask: np.ndarray,
        distance_grid: np.ndarray,
        soft_likelihood_grid: np.ndarray,
        min_likelihood: float = 0.05,
    ) -> None:
        self.width = float(width)
        self.height = float(height)
        self.resolution = float(resolution)
        self.walls = np.asarray(walls, dtype=np.float64).reshape(-1, 4)
        self.walkable_mask = np.asarray(walkable_mask, dtype=bool)
        self.distance_grid = np.asarray(distance_grid, dtype=np.float32)
        self.soft_likelihood_grid = np.asarray(soft_likelihood_grid, dtype=np.float32)
        self.min_likelihood = float(min_likelihood)
        self._walkable_cells = np.flatnonzero(self.walkable_mask)
        self._wall_tree = shapely.STRtree(shapely.linestrings(self.walls.reshape(-1, 2, 2)))

    def _cells(self, xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(row, col, inside)`; indices of outside points are clipped."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        inside = self.is_inside_bounds(xy)
        rows, cols = self.walkable_mask.shape
        safe = np.where(inside[:, None], xy, 0.0)
        col = np.minimum((safe[:, 0] / self.resolution).astype(np.int64), cols - 1)
        row = np.minimum((safe[:, 1] / self.resolution).astype(np.int64), rows - 1)
        return row, col, inside

    def is_inside_bounds(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        x, y = xy[:, 0], xy[:, 1]
        return (x >= 0.0) & (x < self.width) & (y >= 0.0) & (y < self.height)

    def is_walkable(self, xy: np.ndarray) -> np.ndarray:
        row, col, inside = self._cells(xy)
        return inside & self.walkable_mask[row, col]

    def check_wall_crossing(self, prev_xy: np.ndarray, curr_xy: np.ndarray) -> np.ndarray:
        prev_xy = np.asarray(prev_xy, dtype=np.float64).reshape(-1, 2)
        curr_xy = np.asarray(curr_xy, dtype=np.float64).reshape(-1, 2)
        crossing = np.zeros(len(prev_xy), dtype=bool)

        # A segment shorter than the clearance of its start point cannot reach a wall.
        row, col, inside = self._cells(prev_xy)
        reach = np.hypot(*(curr_xy - prev_xy).T) + 2.0 * self.resolution
        candidates = np.flatnonzero(~inside | (self.distance_grid[row, col] <= reach))
        if len(candidates):
            segments = shapely.linestrings(
                np.stack([prev_xy[candidates], curr_xy[candidates]], axis=1)
            )
            hits, _ = self._wall_tree.query(segments, predicate="intersects")
            crossing[candidates[hits]] = True
        return crossing

    def query_soft_likelihood(self, xy: np.ndarray) -> np.ndarray:
        row, col, inside = self._cells(xy)
        values = self.soft_likelihood_grid[row, col].astype(np.float64)
        return np.where(inside, values, self.min_likelihood)

    def sample_valid_positions(self, n: int, rng: np.random.Generator) -> np.ndarray:
        if len(self._walkable_cells) == 0:
            raise ValueError("The map contains no walkable cell")
        cells = rng.choice(self._walkable_cells, size=n)
        row, col = np.divmod(cells, self.walkable_mask.shape[1])
        xy = (np.column_stack([col, row]) + rng.random((n, 2))) * self.resolution
        limit = np.nextafter([self.width, self.height], 0.0)
        return np.minimum(xy, limit)

    def save_cache(self, cache_dir: PathLike) -> None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_dir / self._CACHE_FILE,
            width=self.width,
            height=self.height,
            resolution=self.resolution,
            min_likelihood=self.min_likelihood,
            walls=self.walls,
            walkable_mask=self.walkable_mask,
            distance_grid=self.distance_grid,
            soft_likelihood_grid=self.soft_likelihood_grid,
        )

    @classmethod
    def load_cache(cls, cache_dir: PathLike) -> "MapModel":
        with np.load(Path(cache_dir) / cls._CACHE_FILE, allow_pickle=False) as data:
            scalars = ("width", "height", "resolution", "min_likelihood")
            return cls(**{k: float(data[k]) if k in scalars else data[k] for k in data.files})
