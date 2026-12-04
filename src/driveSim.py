from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Optional, Protocol, Sequence

from FMT import FMTStar, Vector


@dataclass(frozen=True)
class EgoSpec:
    """Ego vehicle footprint and kinematic limits."""

    radius: float = 1.0
    v_min: float = 0.0
    v_max: float = 30.0
    max_lat_speed: Optional[float] = None


def _segment_velocity(a: Vector, b: Vector) -> tuple[float, float, float]:
    """Return (vx, vy, dt) for a space-time segment."""
    dt = b[2] - a[2]
    return (b[0] - a[0]) / dt, (b[1] - a[1]) / dt, dt


def make_jerk_cost(
    w_lat: float = 0.25,
    w_accel: float = 0.15,
    w_jerk: float = 0.05,
) -> Callable[[dict[Vector, Optional[Vector]], Vector, Vector], float]:
    """Build a temporary parent-aware smoothness cost (lateral, accel, jerk).

    NOTE (temporary / patchwork): Because states are 3D (x, y, t) without velocity,
    this approximates acceleration and jerk from ancestor segments in `parent`.
    It is a greedy local smoothness heuristic rather than Bellman-optimal.
    """

    def transition_cost(
        parent: dict[Vector, Optional[Vector]], y: Vector, x: Vector
    ) -> float:
        vx2, vy2, dt2 = _segment_velocity(y, x)
        cost = dt2 + w_lat * abs(x[1] - y[1])

        p1 = parent.get(y)
        if p1 is None:
            return cost

        vx1, vy1, dt1 = _segment_velocity(p1, y)
        dt_accel = 0.5 * (dt1 + dt2)
        ax2 = (vx2 - vx1) / dt_accel
        ay2 = (vy2 - vy1) / dt_accel
        cost += w_accel * math.hypot(ax2, ay2)

        p0 = parent.get(p1)
        if p0 is None:
            return cost

        vx0, vy0, dt0 = _segment_velocity(p0, p1)
        dt_accel_prev = 0.5 * (dt0 + dt1)
        ax1 = (vx1 - vx0) / dt_accel_prev
        ay1 = (vy1 - vy0) / dt_accel_prev
        dt_jerk = 0.5 * (dt_accel_prev + dt_accel)
        jx = (ax2 - ax1) / dt_jerk
        jy = (ay2 - ay1) / dt_jerk
        return cost + w_jerk * math.hypot(jx, jy)

    return transition_cost


class Obstacle(Protocol):
    """Interface for static or dynamic obstacles in (x, y, t)."""

    def position_at(self, t: float) -> tuple[float, float]:
        ...

    def collides_at(self, x: float, y: float, t: float, ego_radius: float) -> bool:
        ...


@dataclass(frozen=True)
class StaticObstacle:
    """Circular stationary obstacle."""

    x: float
    y: float
    radius: float

    def position_at(self, t: float) -> tuple[float, float]:
        return (self.x, self.y)

    def collides_at(self, x: float, y: float, t: float, ego_radius: float) -> bool:
        return math.hypot(x - self.x, y - self.y) <= self.radius + ego_radius


@dataclass(frozen=True)
class ConstantVelocityObstacle:
    """Circular obstacle moving with constant velocity (vx, vy)."""

    x0: float
    y0: float
    vx: float
    vy: float
    radius: float

    def position_at(self, t: float) -> tuple[float, float]:
        return (self.x0 + self.vx * t, self.y0 + self.vy * t)

    def collides_at(self, x: float, y: float, t: float, ego_radius: float) -> bool:
        ox, oy = self.position_at(t)
        return math.hypot(x - ox, y - oy) <= self.radius + ego_radius


@dataclass(frozen=True)
class CallableObstacle:
    """Circular obstacle whose (x, y) center is given by trajectory(t)."""

    trajectory: Callable[[float], tuple[float, float]]
    radius: float

    def position_at(self, t: float) -> tuple[float, float]:
        return self.trajectory(t)

    def collides_at(self, x: float, y: float, t: float, ego_radius: float) -> bool:
        ox, oy = self.trajectory(t)
        return math.hypot(x - ox, y - oy) <= self.radius + ego_radius


@dataclass(frozen=True)
class RoadBounds:
    """Workspace bounds in (x, y, t) with an optional drivable-area predicate."""

    x_bounds: tuple[float, float]
    y_bounds: tuple[float, float]
    t_max: float
    drivable_fn: Optional[Callable[[float, float], bool]] = None

    def is_drivable(self, x: float, y: float) -> bool:
        if not (self.x_bounds[0] <= x <= self.x_bounds[1]):
            return False
        if not (self.y_bounds[0] <= y <= self.y_bounds[1]):
            return False
        if self.drivable_fn is not None and not self.drivable_fn(x, y):
            return False
        return True


class DrivingScenario:
    """Customizable 2D + time driving scenario that configures FMTStar."""

    def __init__(
        self,
        ego: EgoSpec,
        road: RoadBounds,
        obstacles: Sequence[Obstacle],
        goal_fn: Callable[[Vector], bool] | Sequence[Callable[[Vector], bool]],
        goal_sampler: Optional[Callable[[random.Random, int], list[Vector]]] = None,
        cost_fn: Optional[Callable[[Vector, Vector], float]] = None,
        # NOTE (temporary): parent-aware cost hook for (x, y, t) jerk/accel heuristics
        # until states carry explicit velocity/acceleration dimensions.
        transition_cost_fn: Optional[
            Callable[[dict[Vector, Optional[Vector]], Vector, Vector], float]
        ] = None,
        collision_steps: int = 20,
        seed: int = 42,
    ) -> None:
        self.ego = ego
        self.road = road
        self.obstacles = list(obstacles)
        self.goal_fn = goal_fn
        self.goal_sampler = goal_sampler
        self.custom_cost_fn = cost_fn
        self.custom_transition_cost_fn = transition_cost_fn
        self.collision_steps = collision_steps
        self.rng = random.Random(seed)

    def is_state_free(self, s: Vector) -> bool:
        x, y, t = s
        if not (0.0 <= t <= self.road.t_max):
            return False
        if not self.road.is_drivable(x, y):
            return False
        return not any(
            obs.collides_at(x, y, t, self.ego.radius) for obs in self.obstacles
        )

    def is_dynamically_feasible(self, a: Vector, b: Vector) -> bool:
        dt = b[2] - a[2]
        if dt <= 0.0:
            return False
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        speed = math.hypot(dx, dy) / dt
        if not (self.ego.v_min <= speed <= self.ego.v_max):
            return False
        if self.ego.max_lat_speed is not None and abs(dy) / dt > self.ego.max_lat_speed:
            return False
        return True

    def sample_free(self, n: int) -> list[Vector]:
        samples: list[Vector] = []
        if self.goal_sampler is not None:
            for s in self.goal_sampler(self.rng, max(1, n // 20)):
                if len(samples) < n and self.is_state_free(s):
                    samples.append(s)

        while len(samples) < n:
            s = (
                self.rng.uniform(*self.road.x_bounds),
                self.rng.uniform(*self.road.y_bounds),
                self.rng.uniform(0.0, self.road.t_max),
            )
            if self.is_state_free(s):
                samples.append(s)
        return samples

    def cost(self, a: Vector, b: Vector) -> float:
        if not self.is_dynamically_feasible(a, b):
            return math.inf
        if self.custom_cost_fn is not None:
            return self.custom_cost_fn(a, b)
        return b[2] - a[2]

    def is_collision_free(self, a: Vector, b: Vector) -> bool:
        for k in range(self.collision_steps + 1):
            alpha = k / self.collision_steps
            s = (
                a[0] + alpha * (b[0] - a[0]),
                a[1] + alpha * (b[1] - a[1]),
                a[2] + alpha * (b[2] - a[2]),
            )
            if not self.is_state_free(s):
                return False
        return True

    def in_goal(self, s: Vector) -> bool:
        if callable(self.goal_fn):
            return self.goal_fn(s)
        return self.goal_fn[-1](s)

    def edge_angles(self, a: Vector, b: Vector) -> tuple[float, ...]:
        """Return signed rotation angles swept around each obstacle along edge a -> b."""
        angles: list[float] = []
        for obs in self.obstacles:
            ox_a, oy_a = obs.position_at(a[2])
            ox_b, oy_b = obs.position_at(b[2])
            dx1, dy1 = a[0] - ox_a, a[1] - oy_a
            dx2, dy2 = b[0] - ox_b, b[1] - oy_b
            cross = dx1 * dy2 - dy1 * dx2
            dot = dx1 * dx2 + dy1 * dy2
            angles.append(math.atan2(cross, dot))
        return tuple(angles)

    def _wrapped_transition_cost(
        self, parent: dict[Vector, Optional[Vector]], y: Vector, x: Vector
    ) -> float:
        # NOTE (temporary): enforces kinematic feasibility alongside `transition_cost_fn`.
        if not self.is_dynamically_feasible(y, x):
            return math.inf
        assert self.custom_transition_cost_fn is not None
        return self.custom_transition_cost_fn(parent, y, x)

    def build_planner(self) -> FMTStar:
        return FMTStar(
            sample_free=self.sample_free,
            is_collision_free=self.is_collision_free,
            in_goal=self.goal_fn,
            cost=self.cost,
            edge_angles=self.edge_angles,
        )


@dataclass
class ScenarioSpec:
    """Self-describing scenario bundle for suites and visualizers."""

    name: str
    scenario: DrivingScenario
    x_init: Vector
    n_samples: int
    connection_radius: float
    draw_road: Optional[Callable[[object], None]] = None
    n_braids: int = 1
    max_winding: int = 1
    cost_bound: Optional[float] = None

