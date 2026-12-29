"""Soft map constraints beyond wall distance, all derived from the walkable raster.

Each constraint returns a log-likelihood of a particle pose and has one strength
parameter. Strength 0 switches the constraint off, so every method has exactly one value
to tune and can be compared fairly.

The heading terms are probability densities over the heading at a given place, relative to
a uniform one. Without that normalization (the `_raw` variants) a particle is only ever
punished inside corridors, which pulls the cloud towards junctions and open areas.

distance    log of the piecewise-linear wall-distance likelihood (HuMoLiRe, the original
            soft constraint of this project).
direction   walking along the local corridor axis is more likely than across it. The axis
            and its strength come from how elongated the free space is around the particle,
            so junctions and open areas get no preference.
visibility  headings with a long free path ahead are more likely: a simplified form of the
            map-based angular PDF of Kaiser, Khider and Robertson (2011).
centerline  positions near the corridor center line (medial axis) are more likely, in the
            spirit of weighting by the distance to a routing graph (Harder et al., 2022).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
from scipy import ndimage, special

from .map_model import BaseMapModel

PathLike = Union[str, Path]

SOFT_NAMES = (
    "distance", "direction", "visibility", "centerline", "direction_raw", "visibility_raw"
)
N_ANGLES = 36  # one ray every 10 degrees
RAY_CELL_M = 0.4  # grid spacing of the ray field
MAX_RAY_M = 10.0  # free paths are cut here: farther walls do not matter
RAY_OFFSET_M = 1.0  # keeps the visibility likelihood finite right in front of a wall


def free_path_field(walkable: np.ndarray, resolution: float, stride: int) -> np.ndarray:
    """Free distance in meters from every `stride`-th cell along `N_ANGLES` headings."""
    rows, cols = walkable.shape
    row0, col0 = np.meshgrid(
        np.arange(stride // 2, rows, stride), np.arange(stride // 2, cols, stride), indexing="ij"
    )
    origin = np.flatnonzero(walkable[row0, col0])
    start_row, start_col = row0.ravel()[origin], col0.ravel()[origin]
    n_steps = int(round(MAX_RAY_M / resolution))
    field = np.zeros((row0.size, N_ANGLES), dtype=np.float32)
    for a, angle in enumerate(np.arange(N_ANGLES) * 2.0 * np.pi / N_ANGLES):
        alive = np.arange(len(origin))
        free = np.full(len(origin), n_steps, dtype=np.int32)
        for k in range(1, n_steps + 1):
            row = np.rint(start_row[alive] + k * np.sin(angle)).astype(np.int64)
            col = np.rint(start_col[alive] + k * np.cos(angle)).astype(np.int64)
            open_cell = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
            open_cell[open_cell] = walkable[row[open_cell], col[open_cell]]
            free[alive[~open_cell]] = k - 1
            alive = alive[open_cell]
            if len(alive) == 0:
                break
        field[origin, a] = free * resolution
    return field.reshape(*row0.shape, N_ANGLES)


def corridor_axis(rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Axis angle in [0, pi) and elongation in [0, 1] of the free space at each cell."""
    half = N_ANGLES // 2
    window = half // 6  # 30 degrees
    through = rays[..., :half] + rays[..., half:]  # free length along each undirected axis
    best = through.argmax(axis=-1)

    def at_offset(shift: int) -> np.ndarray:
        return np.take_along_axis(through, ((best + shift) % half)[..., None], -1)[..., 0]

    # Average over nearly equal neighbors, so the axis is not tied to the 10 degree raster.
    longest = at_offset(0)
    shifts = range(-window, window + 1)
    near = np.stack([at_offset(s) >= 0.95 * longest for s in shifts], axis=-1)
    shift = (near * np.arange(-window, window + 1)).sum(-1) / near.sum(-1)
    axis = (best + shift) * np.pi / half
    # The widest way out sideways: long at a junction, so no direction is preferred there.
    width = np.max([at_offset(half // 2 + s) for s in shifts], axis=0)
    elongation = np.where(longest > 0.0, 1.0 - width / np.maximum(longest, 1e-6), 0.0)
    return (axis % np.pi).astype(np.float32), np.clip(elongation, 0.0, 1.0).astype(np.float32)


def center_offset(distance: np.ndarray, resolution: float) -> np.ndarray:
    """Relative offset from the center line: 0 on the medial axis, 1 at the wall."""
    smooth = ndimage.gaussian_filter(distance, 0.2 / resolution)
    slope = np.hypot(*np.gradient(smooth, resolution))
    ridge = (slope < 0.6) & (distance > 0.4)  # the distance field has slope 1 off the axis
    if not ridge.any():
        return np.zeros_like(distance, dtype=np.float32)
    to_ridge = ndimage.distance_transform_edt(~ridge, sampling=resolution)
    return (to_ridge / np.maximum(to_ridge + distance, 1e-6)).astype(np.float32)


class SoftConstraints:
    """Weighted sum of soft-constraint log-likelihoods on top of a map."""

    def __init__(
        self,
        map_model: BaseMapModel,
        strengths: Dict[str, float],
        cache_dir: Optional[PathLike] = None,
    ) -> None:
        unknown = set(strengths) - set(SOFT_NAMES)
        if unknown:
            raise ValueError(f"Unknown soft constraints: {sorted(unknown)}")
        self.map = map_model
        self.strengths = {name: float(s) for name, s in strengths.items() if s}
        self._stride = max(1, int(round(RAY_CELL_M / map_model.resolution)))
        fields = self._load_fields(cache_dir)
        self.rays, self.offset = fields["rays"], fields["offset"]
        self.axis, self.elongation = corridor_axis(self.rays)
        log_ray = np.log(self.rays + RAY_OFFSET_M)
        self._log_visibility = log_ray - log_ray.max(axis=-1, keepdims=True)
        self._visibility_norm: Dict[float, np.ndarray] = {}

    def _load_fields(self, cache_dir: Optional[PathLike]) -> Dict[str, np.ndarray]:
        path = None
        if cache_dir is not None:
            digest = hashlib.md5(np.packbits(self.map.walkable_mask).tobytes())
            digest.update(repr((N_ANGLES, RAY_CELL_M, MAX_RAY_M, self.map.resolution)).encode())
            path = Path(cache_dir) / f"soft_{digest.hexdigest()[:12]}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as data:
                    return {name: data[name] for name in data.files}
        fields = {
            "rays": free_path_field(self.map.walkable_mask, self.map.resolution, self._stride),
            "offset": center_offset(self.map.distance_grid, self.map.resolution),
        }
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **fields)
        return fields

    def _indices(self, xy: np.ndarray, stride: int) -> tuple[np.ndarray, np.ndarray]:
        rows, cols = self.map.walkable_mask.shape
        cell = self.map.resolution
        col = np.clip((xy[:, 0] / cell).astype(np.int64), 0, cols - 1) // stride
        row = np.clip((xy[:, 1] / cell).astype(np.int64), 0, rows - 1) // stride
        if stride > 1:
            row = np.minimum(row, self.rays.shape[0] - 1)
            col = np.minimum(col, self.rays.shape[1] - 1)
        return row, col

    def term(
        self, name: str, xy: np.ndarray, heading: np.ndarray, strength: float = 1.0
    ) -> np.ndarray:
        """Log-likelihood of one constraint at the given strength."""
        if name == "distance":
            return strength * np.log(self.map.query_soft_likelihood(xy))
        if name == "centerline":
            return -strength * self.offset[self._indices(xy, 1)].astype(np.float64) ** 2
        cell = self._indices(xy, self._stride)
        if name.startswith("direction"):
            sharpness = strength * self.elongation[cell].astype(np.float64)
            value = -sharpness * np.sin(heading - self.axis[cell]) ** 2
            # The mean of exp(-c sin^2) over all headings is exp(-c/2) I0(c/2).
            norm = np.log(special.i0e(sharpness / 2.0))
        else:
            value = strength * self._interpolate_visibility(cell, heading)
            norm = self._visibility_log_norm(strength)[cell]
        return value if name.endswith("_raw") else value - norm

    def _interpolate_visibility(self, cell: tuple, heading: np.ndarray) -> np.ndarray:
        position = (np.asarray(heading) % (2.0 * np.pi)) * N_ANGLES / (2.0 * np.pi)
        low = np.floor(position).astype(np.int64)
        ratio = position - low
        table = self._log_visibility
        left, right = table[(*cell, low % N_ANGLES)], table[(*cell, (low + 1) % N_ANGLES)]
        return (1.0 - ratio) * left + ratio * right

    def _visibility_log_norm(self, strength: float) -> np.ndarray:
        if strength not in self._visibility_norm:
            table, following = self._log_visibility, np.roll(self._log_visibility, -1, axis=-1)
            mean = np.zeros(table.shape[:2])
            for ratio in (0.0, 0.25, 0.5, 0.75):  # the same interpolation as for particles
                mean += np.exp(strength * ((1.0 - ratio) * table + ratio * following)).mean(-1) / 4.0
            self._visibility_norm[strength] = np.log(mean)
        return self._visibility_norm[strength]

    def log_likelihood(self, xy: np.ndarray, heading: np.ndarray) -> np.ndarray:
        total = np.zeros(len(xy))
        for name, strength in self.strengths.items():
            total += self.term(name, xy, heading, strength)
        return total
