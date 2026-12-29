"""[Member C] Vectorized map-aided 3D particle filter with hard & soft map constraints."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.common.schemas import FilterResult, StepSequence, wrap_angle
from src.map_data.map_model import BaseMapModel
from src.map_data.soft_constraints import SoftConstraints

from .motion_model import propagate
from .resampling import RESAMPLERS, compute_neff, roughen


class MapParticleFilter:
    """Particle filter correcting PDR drift with map constraints.

    Hard constraints zero the weight of particles that leave walkable space or cross a
    wall; soft constraints weight the others by the wall-distance likelihood, or by the
    `soft_constraints` object when one is given.
    """

    def __init__(
        self,
        map_model: BaseMapModel,
        config: Dict[str, Any],
        seed: int = 42,
        use_hard_constraints: Optional[bool] = None,
        use_soft_constraints: Optional[bool] = None,
        soft_constraints: Optional[SoftConstraints] = None,
    ) -> None:
        self.map = map_model
        self.cfg = config["pf"]
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.n = int(self.cfg["num_particles"])
        self.use_hard = bool(
            self.cfg["use_hard_constraints"]
            if use_hard_constraints is None
            else use_hard_constraints
        )
        self.use_soft = bool(
            self.cfg["use_soft_constraints"]
            if use_soft_constraints is None
            else use_soft_constraints
        )
        self.soft = soft_constraints
        self._resample = RESAMPLERS[self.cfg["resampling_method"]]

    # ------------------------------------------------------------------ constraints
    def _is_legal(self, prev_xy: np.ndarray, curr_xy: np.ndarray) -> np.ndarray:
        """Hard-constraint test of particle transitions."""
        if not self.use_hard:
            return np.ones(len(curr_xy), dtype=bool)
        legal = self.map.is_inside_bounds(curr_xy) & self.map.is_walkable(curr_xy)
        return legal & ~self.map.check_wall_crossing(prev_xy, curr_xy)

    def _weigh(
        self, weights: np.ndarray, prev_xy: np.ndarray, current: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """Return unnormalized updated weights and the fraction of rejected particles."""
        curr_xy = current[:, :2]
        legal = self._is_legal(prev_xy, curr_xy)
        updated = np.where(legal, weights, 0.0)
        if self.use_soft and self.soft is not None:
            updated = updated * np.exp(self.soft.log_likelihood(curr_xy, current[:, 2]))
        elif self.use_soft:
            likelihood = self.map.query_soft_likelihood(curr_xy)
            updated = updated * likelihood ** self.cfg["soft_likelihood_beta"]
        return updated, float(1.0 - legal.mean())

    # --------------------------------------------------------------- particle clouds
    def _scatter(
        self, center: np.ndarray, heading: float, pos_std: float, heading_std: float
    ) -> Optional[np.ndarray]:
        """Draw N legal particles around a pose, or `None` when no legal spot is found.

        Candidates must be walkable and, if the center is too, reachable in a straight
        line from it. The spread is widened when too few candidates are accepted.
        """
        center = np.asarray(center, dtype=np.float64)
        check_reach = bool(self.map.is_walkable(center[None])[0])
        accepted: list[np.ndarray] = []
        count = 0
        for attempt in range(12):
            std = pos_std * 1.5 ** (attempt // 2)
            xy = center + self.rng.normal(0.0, std, (2 * self.n, 2))
            if self.use_hard:
                legal = self.map.is_walkable(xy)
                if check_reach:
                    legal &= ~self.map.check_wall_crossing(np.broadcast_to(center, xy.shape), xy)
                xy = xy[legal]
            accepted.append(xy)
            count += len(xy)
            if count >= self.n:
                break
        if count == 0:
            return None
        xy = np.vstack(accepted)
        xy = xy[: self.n] if count >= self.n else xy[self.rng.integers(0, count, self.n)]
        return np.column_stack(
            [xy, wrap_angle(heading + self.rng.normal(0.0, heading_std, self.n))]
        )

    def _recover(
        self,
        previous: np.ndarray,
        weights: np.ndarray,
        step: Tuple[float, float],
        last_xy: np.ndarray,
        last_heading: float,
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Handle total extinction; returns particles, weights and a reseeded flag."""
        cfg, scale = self.cfg, 1.0
        for _ in range(int(cfg["extinction_max_retries"])):
            scale *= cfg["extinction_noise_scale"]
            candidate = propagate(
                previous,
                *step,
                cfg["step_noise_std_m"] * scale,
                min(cfg["heading_noise_std_rad"] * scale, np.pi),
                self.rng,
            )
            updated, _ = self._weigh(weights, previous[:, :2], candidate)
            if updated.sum() > 0.0:
                return candidate, updated / updated.sum(), False

        cloud = self._scatter(
            last_xy, last_heading + step[1], max(cfg["init_pos_std_m"], step[0]), 0.5
        )
        if cloud is None:  # nothing legal nearby: restart anywhere in walkable space
            xy = self.map.sample_valid_positions(self.n, self.rng)
            cloud = np.column_stack([xy, self.rng.uniform(-np.pi, np.pi, self.n)])
        return cloud, np.full(self.n, 1.0 / self.n), True

    # ---------------------------------------------------------------- state estimate
    def _estimate(
        self, particles: np.ndarray, weights: np.ndarray, last_xy: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        """Weighted mean pose, projected on a legal particle when the mean is illegal."""
        xy = particles[:, :2]
        mean = weights @ xy
        std = np.sqrt(np.maximum(weights @ (xy - mean) ** 2, 0.0))
        heading = float(
            np.arctan2(weights @ np.sin(particles[:, 2]), weights @ np.cos(particles[:, 2]))
        )
        origin = mean if last_xy is None else last_xy
        if self.use_hard and not self._is_legal(origin[None], mean[None])[0]:
            alive = xy[weights > 0.0]
            alive = alive[np.argsort(np.sum((alive - mean) ** 2, axis=1))]
            # Prefer a particle that the previous estimate can reach without a crossing.
            reachable = self._is_legal(np.broadcast_to(origin, alive.shape), alive)
            mean = alive[np.argmax(reachable)] if reachable.any() else alive[0]
        return mean, heading, std

    # ------------------------------------------------------------------------- main
    def run(self, steps: StepSequence) -> FilterResult:
        """Filter a whole step sequence. The random stream restarts at every call."""
        started = time.perf_counter()
        self.rng = np.random.default_rng(self.seed)
        cfg, n_steps = self.cfg, len(steps.step_lengths)

        particles = self._scatter(
            steps.initial_pos,
            steps.initial_heading,
            cfg["init_pos_std_m"],
            cfg["init_heading_std_rad"],
        )
        if particles is None:
            if not self.map.is_walkable(steps.initial_pos[None])[0]:
                raise ValueError("No walkable space around the initial position")
            # Boxed-in start: begin with every particle on the known position.
            pose = np.append(steps.initial_pos, steps.initial_heading)
            particles = np.tile(pose, (self.n, 1))
        weights = np.full(self.n, 1.0 / self.n)

        est_xy = np.empty((n_steps + 1, 2))
        est_heading = np.empty(n_steps + 1)
        pos_std = np.empty((n_steps + 1, 2))
        neff, reject_rate = np.empty(n_steps), np.empty(n_steps)
        est_xy[0], est_heading[0], pos_std[0] = self._estimate(particles, weights, None)
        extinctions, reseeds, resamples = 0, 0, 0

        for k in range(n_steps):
            step = (float(steps.step_lengths[k]), float(steps.delta_headings[k]))
            previous = particles
            particles = propagate(
                previous, *step, cfg["step_noise_std_m"], cfg["heading_noise_std_rad"], self.rng
            )
            updated, reject_rate[k] = self._weigh(weights, previous[:, :2], particles)
            total = updated.sum()
            if total > 0.0:
                weights = updated / total
            else:
                extinctions += 1
                particles, weights, reseeded = self._recover(
                    previous, weights, step, est_xy[k], est_heading[k]
                )
                reseeds += int(reseeded)

            est_xy[k + 1], est_heading[k + 1], pos_std[k + 1] = self._estimate(
                particles, weights, est_xy[k]
            )
            neff[k] = compute_neff(weights)
            if neff[k] < cfg["neff_ratio_threshold"] * self.n:
                resamples += 1
                particles = roughen(
                    particles[self._resample(weights, self.rng)],
                    cfg["roughening_pos_std_m"],
                    cfg["roughening_heading_std_rad"],
                    self.rng,
                    self.map if self.use_hard else None,
                )
                weights = np.full(self.n, 1.0 / self.n)

        names = {(True, True): "pf_hard_soft", (True, False): "pf_hard", (False, True): "pf_soft"}
        first_ms = steps.step_timestamps_ms[0] if n_steps else 0
        start_ms = int(steps.meta.get("start_timestamp_ms", first_ms))
        return FilterResult(
            timestamps_ms=np.concatenate([[start_ms], steps.step_timestamps_ms]),
            est_xy=est_xy,
            est_heading=est_heading,
            pos_std=pos_std,
            neff_history=neff,
            wall_reject_rate=reject_rate,
            # Reseeding means the cloud was lost and could not be recovered by retries.
            survival_flag=reseeds == 0,
            meta={
                "mode": names.get((self.use_hard, self.use_soft), "pf_free"),
                "runtime_sec": time.perf_counter() - started,
                "n_particles": self.n,
                "seed": self.seed,
                "n_extinctions": extinctions,
                "n_reseeds": reseeds,
                "n_resamples": resamples,
            },
        )


def run_particle_filter(
    steps: StepSequence,
    map_model: BaseMapModel,
    config: Dict[str, Any],
    seed: int = 42,
    use_hard_constraints: Optional[bool] = None,
    use_soft_constraints: Optional[bool] = None,
    soft_constraints: Optional[SoftConstraints] = None,
) -> FilterResult:
    """Convenience wrapper building a `MapParticleFilter` and running it once."""
    return MapParticleFilter(
        map_model, config, seed, use_hard_constraints, use_soft_constraints, soft_constraints
    ).run(steps)
