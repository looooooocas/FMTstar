from __future__ import annotations

import math
import random

from FMT import Vector
from driveSim import (
    ConstantVelocityObstacle,
    DrivingScenario,
    EgoSpec,
    RoadBounds,
    ScenarioSpec,
    make_jerk_cost,
)


def create_highway_lane_change_scenario(
    seed: int = 42,
    n_samples: int = 600,
    connection_radius: float = 3.0,
    t_max: float = 8.0,
    lane_width: float = 3.5,
    x_goal: float = 100.0,
    x_max: float = 120.0,
    v_min: float = 10.0,
    v_max: float = 28.0,
    max_lat_speed: float = 3.5,
    adj_speed: float = 26.0,
) -> ScenarioSpec:
    """Two-lane highway scenario: ego starts in lane 0 and changes into lane 1."""
    lane0_y = 0.5 * lane_width
    lane1_y = 1.5 * lane_width

    ego = EgoSpec(
        radius=1.1, v_min=v_min, v_max=v_max, max_lat_speed=max_lat_speed
    )
    road = RoadBounds(
        x_bounds=(0.0, x_max),
        y_bounds=(ego.radius, 2.0 * lane_width - ego.radius),
        t_max=t_max,
    )
    obstacles = [
        # Slower lead car in lane 0
        ConstantVelocityObstacle(x0=24.0, y0=lane0_y, vx=12.0, vy=0.0, radius=1.2),
        # Traffic car ahead in target lane 1
        ConstantVelocityObstacle(x0=45.0, y0=lane1_y, vx=16.0, vy=0.0, radius=1.2),
        # Adjacent car in target lane 1 starting next to ego
        ConstantVelocityObstacle(
            x0=0.0, y0=lane1_y, vx=adj_speed, vy=0.0, radius=1.2
        ),
    ]

    def goal_fn(s: Vector) -> bool:
        x, y, _ = s
        return x >= x_goal and lane_width <= y <= 2.0 * lane_width

    def goal_sampler(rng: random.Random, count: int) -> list[Vector]:
        return [
            (
                rng.uniform(x_goal, road.x_bounds[1]),
                rng.uniform(lane_width + ego.radius, 2.0 * lane_width - ego.radius),
                rng.uniform(3.5, t_max),
            )
            for _ in range(count)
        ]

    def draw_road(ax: object) -> None:
        from matplotlib.patches import Rectangle

        ax.axhline(lane_width, color="#9ca3af", linestyle="--", linewidth=1.2)
        ax.add_patch(
            Rectangle(
                (x_goal, lane_width),
                x_max - x_goal,
                lane_width,
                color="#10b981",
                alpha=0.15,
                label="Goal Lane",
            )
        )

    scenario = DrivingScenario(
        ego=ego,
        road=road,
        obstacles=obstacles,
        goal_fn=goal_fn,
        goal_sampler=goal_sampler,
        transition_cost_fn=make_jerk_cost(),
        seed=seed,
    )
    return ScenarioSpec(
        name="Highway Lane Change",
        scenario=scenario,
        x_init=(0.0, lane0_y, 0.0),
        n_samples=n_samples,
        connection_radius=connection_radius,
        draw_road=draw_road,
    )


def main(n_braids: int = 1) -> None:
    spec = create_highway_lane_change_scenario()
    planner = spec.scenario.build_planner()
    result = planner.plan(
        x_init=spec.x_init,
        n=spec.n_samples,
        connection_radius=spec.connection_radius,
        n_braids=n_braids,
    )
    paths: list[list[Vector]] = (
        ([result] if result is not None else []) if n_braids == 1 else result  # type: ignore[assignment]
    )

    if not paths:
        print("No collision-free lane-change trajectory found.")
        return

    for b_idx, path in enumerate(paths, start=1):
        label = spec.name if len(paths) == 1 else f"{spec.name} [Braid {b_idx}]"
        print(f"{label} ({len(path)} waypoints, arrival t={path[-1][2]:.2f}s):")
        for i, (x, y, t) in enumerate(path):
            if i == 0:
                print(f"  x={x:6.2f}, y={y:5.2f}, t={t:5.2f}s")
            else:
                px, py, pt = path[i - 1]
                dt = t - pt
                spd = math.hypot(x - px, y - py) / dt
                lat = abs(y - py) / dt
                print(
                    f"  x={x:6.2f}, y={y:5.2f}, t={t:5.2f}s  "
                    f"(v={spd:5.2f} m/s, v_lat={lat:4.2f} m/s)"
                )


if __name__ == "__main__":
    main()
