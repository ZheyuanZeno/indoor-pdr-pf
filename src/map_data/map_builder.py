"""[Member A] Floorplan parser and hard/soft map constraint builder.

Walkable space is the floor outline minus every shop/facility polygon. Its boundary gives
the hard wall segments, and its distance transform gives the soft likelihood field.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import shapely
from PIL import Image
from scipy import ndimage
from shapely.affinity import affine_transform
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

from .map_model import MapModel

PathLike = Union[str, Path]


def load_floor_size(floor_dir: PathLike) -> Tuple[float, float]:
    """Read physical `(width, height)` in meters from `floor_info.json`."""
    with open(Path(floor_dir) / "floor_info.json", "r", encoding="utf-8") as handle:
        info = json.load(handle)["map_info"]
    return float(info["width"]), float(info["height"])


def load_walkable_area(geojson_path: PathLike, width: float, height: float) -> BaseGeometry:
    """Build the walkable polygon in the metric map frame from `geojson_map.json`.

    The first feature is the floor outline, whose bounding box spans the whole
    `width x height` map; the remaining polygons are shops and facilities.
    """
    with open(geojson_path, "r", encoding="utf-8") as handle:
        geometries = [shape(f["geometry"]) for f in json.load(handle)["features"]]
    min_x, min_y, max_x, max_y = geometries[0].bounds
    scale_x, scale_y = width / (max_x - min_x), height / (max_y - min_y)
    matrix = [scale_x, 0.0, 0.0, scale_y, -min_x * scale_x, -min_y * scale_y]
    metric = [shapely.make_valid(affine_transform(g, matrix)) for g in geometries]
    obstacles = shapely.union_all([g for g in metric[1:] if g.area > 0.0])
    # A 2 cm tolerance merges the dense vertices of curved outlines.
    return metric[0].difference(obstacles).simplify(0.02)


def boundary_segments(area: BaseGeometry) -> np.ndarray:
    """Split the boundary of a polygonal area into `(W, 4)` segments."""
    segments = []
    for line in shapely.get_parts(area.boundary):
        for part in shapely.get_parts(line):
            coords = shapely.get_coordinates(part)
            segments.append(np.hstack([coords[:-1], coords[1:]]))
    return np.vstack(segments) if segments else np.empty((0, 4))


def distance_to_likelihood(
    distance: np.ndarray, min_dist: float, max_dist: float, eps: float
) -> np.ndarray:
    """Piecewise-linear sigmoid: `eps` below `min_dist`, 1 above `max_dist`."""
    ramp = np.clip((distance - min_dist) / max(max_dist - min_dist, 1e-9), 0.0, 1.0)
    return (eps + (1.0 - eps) * ramp).astype(np.float32)


def _rasterize_area(
    area: BaseGeometry, shape_hw: Tuple[int, int], resolution: float
) -> np.ndarray:
    """Mark the cells whose center lies inside `area`."""
    rows, cols = shape_hw
    shapely.prepare(area)
    grid_x, grid_y = np.meshgrid(
        (np.arange(cols) + 0.5) * resolution, (np.arange(rows) + 0.5) * resolution
    )
    return shapely.contains_xy(area, grid_x, grid_y)


def _rasterize_walls(
    walls: np.ndarray, shape_hw: Tuple[int, int], resolution: float
) -> np.ndarray:
    """Mark the cells touched by wall segments using dense sampling."""
    mask = np.zeros(shape_hw, dtype=bool)
    if len(walls) == 0:
        return mask
    lengths = np.hypot(walls[:, 2] - walls[:, 0], walls[:, 3] - walls[:, 1])
    counts = np.ceil(lengths / (0.25 * resolution)).astype(np.int64) + 1
    owner = np.repeat(np.arange(len(walls)), counts)
    order = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    ratio = (order / np.maximum(counts[owner] - 1, 1))[:, None]
    points = walls[owner, :2] * (1.0 - ratio) + walls[owner, 2:] * ratio
    col = np.clip((points[:, 0] / resolution).astype(np.int64), 0, shape_hw[1] - 1)
    row = np.clip((points[:, 1] / resolution).astype(np.int64), 0, shape_hw[0] - 1)
    mask[row, col] = True
    return mask


def _finalize(
    width: float,
    height: float,
    walls: np.ndarray,
    walkable: np.ndarray,
    map_cfg: Dict[str, Any],
) -> MapModel:
    """Derive distance and likelihood fields and assemble the `MapModel`."""
    resolution, eps = map_cfg["resolution_m"], map_cfg["min_likelihood"]
    # The outside of the raster also counts as wall.
    padded = np.pad(walkable, 1)
    distance = ndimage.distance_transform_edt(padded, sampling=resolution)[1:-1, 1:-1]
    likelihood = distance_to_likelihood(
        distance, map_cfg["min_wall_dist_m"], map_cfg["max_wall_dist_m"], eps
    )
    return MapModel(width, height, resolution, walls, walkable, distance, likelihood, eps)


def _grid_shape(width: float, height: float, resolution: float) -> Tuple[int, int]:
    return int(np.ceil(height / resolution)), int(np.ceil(width / resolution))


def build_from_geojson(floor_dir: PathLike, map_cfg: Dict[str, Any]) -> MapModel:
    """Build a `MapModel` from the vector floor plan."""
    width, height = load_floor_size(floor_dir)
    area = load_walkable_area(Path(floor_dir) / "geojson_map.json", width, height)
    walls = boundary_segments(area)
    resolution = map_cfg["resolution_m"]
    grid_shape = _grid_shape(width, height, resolution)
    walkable = _rasterize_area(area, grid_shape, resolution)
    walkable &= ~_rasterize_walls(walls, grid_shape, resolution)
    return _finalize(width, height, walls, walkable, map_cfg)


def _mask_edges(mask: np.ndarray, resolution: float) -> np.ndarray:
    """Turn walkable/blocked cell transitions into merged axis-aligned segments."""
    padded = np.pad(mask, 1).astype(np.int8)
    segments = []
    for axis in (0, 1):
        change = np.abs(np.diff(padded, axis=axis))
        lines = change if axis == 0 else change.T  # rows of `lines` run along the edge
        steps = np.diff(np.pad(lines, ((0, 0), (1, 1))).astype(np.int8), axis=1)
        line, start = np.nonzero(steps == 1)
        _, stop = np.nonzero(steps == -1)
        fixed = line.astype(np.float64)
        lo, hi = start - 1.0, stop - 1.0
        columns = (lo, fixed, hi, fixed) if axis == 0 else (fixed, lo, fixed, hi)
        segments.append(np.column_stack(columns) * resolution)
    return np.vstack(segments)


def build_from_image(floor_dir: PathLike, map_cfg: Dict[str, Any]) -> MapModel:
    """Fallback: binarize `floor_image.png` when no usable GeoJSON is available.

    Corridors are the near-white regions that are not connected to the image border.
    """
    width, height = load_floor_size(floor_dir)
    image = Image.open(Path(floor_dir) / "floor_image.png").convert("RGBA")
    canvas = Image.new("RGBA", image.size, "white")
    canvas.alpha_composite(image)
    white = (np.asarray(canvas.convert("RGB")) > 240).all(axis=2)
    labels, _ = ndimage.label(np.pad(white, 1, constant_values=True))
    corridor = (white & (labels[1:-1, 1:-1] != labels[0, 0]))[::-1]  # flip to +Y up

    resolution = map_cfg["resolution_m"]
    rows, cols = _grid_shape(width, height, resolution)
    src_row = ((np.arange(rows) + 0.5) * resolution / height * corridor.shape[0]).astype(int)
    src_col = ((np.arange(cols) + 0.5) * resolution / width * corridor.shape[1]).astype(int)
    walkable = corridor[
        np.minimum(src_row, corridor.shape[0] - 1)[:, None],
        np.minimum(src_col, corridor.shape[1] - 1)[None, :],
    ]
    return _finalize(width, height, _mask_edges(walkable, resolution), walkable, map_cfg)


def build_map(
    floor_dir: PathLike, map_cfg: Dict[str, Any], cache_root: Optional[PathLike] = None
) -> MapModel:
    """Load a cached map or build it (GeoJSON first, floor image as fallback)."""
    floor_dir = Path(floor_dir)
    cache_dir = None
    if cache_root is not None:
        settings = {k: v for k, v in map_cfg.items() if k != "cache_dir"}
        digest = hashlib.md5(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]
        cache_dir = Path(cache_root) / f"{floor_dir.parent.name}_{floor_dir.name}_{digest}"
        if (cache_dir / MapModel._CACHE_FILE).exists():
            return MapModel.load_cache(cache_dir)

    if (floor_dir / "geojson_map.json").exists():
        model = build_from_geojson(floor_dir, map_cfg)
    else:
        model = build_from_image(floor_dir, map_cfg)
    if cache_dir is not None:
        model.save_cache(cache_dir)
    return model
