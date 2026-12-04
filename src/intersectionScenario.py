from __future__ import annotations

import math
import random
from typing import Optional, Sequence

from FMT import Vector
from driveSim import (
    ConstantVelocityObstacle,
    DrivingScenario,
    EgoSpec,
    RoadBounds,
    ScenarioSpec,
    make_jerk_cost,
)


def create_intersection_scenario(
    seed: int = 42,
    n_samples: int = 1000,
    connection_radius: float = 4.0,
    t_max: float = 14.0,
    road_half_width: float = 5.0,
    extent: float = 30.0,
    y_goal: float = 22.0,
    v_min: float = 0.0,
    v_max: float = 14.0,
    platoon_size: int = 4,
    platoon_spacing: float = 5.5,
    oncoming_x0s: Optional[Sequence[float]] = None,
    cross_traffic_y0s: Optional[Sequence[float]] = None,
) -> ScenarioSpec:
    """4-way intersection: ego enters eastbound and makes a left turn northbound."""
    ego = EgoSpec(radius=1.1, v_min=v_min, v_max=v_max, max_lat_speed=None)

    def is_drivable(x: float, y: float) -> bool:
        in_ew_road = -(road_half_width - ego.radius) <= y <= (road_half_width - ego.radius)
        in_ns_road = -(road_half_width - ego.radius) <= x <= (road_half_width - ego.radius)
        return in_ew_road or in_ns_road

    road = RoadBounds(
        x_bounds=(-extent, extent),
        y_bounds=(-extent, extent),
        t_max=t_max,
        drivable_fn=is_drivable,
    )

    westbound_x0s = (
        list(oncoming_x0s)
        if oncoming_x0s is not None
        else [10.0 + i * platoon_spacing for i in range(platoon_size)]
    )
    southbound_y0s = (
        list(cross_traffic_y0s)
        if cross_traffic_y0s is not None
        else [12.0 + i * platoon_spacing for i in range(platoon_size)]
    )
    obstacles = [
        # Oncoming westbound vehicles in upper E-W lane
        *(
            ConstantVelocityObstacle(
                x0=x0, y0=2.5, vx=-10.0, vy=0.0, radius=1.2
            )
            for x0 in westbound_x0s
        ),
        # Cross-traffic southbound vehicles in left N-S lane
        *(
            ConstantVelocityObstacle(
                x0=-2.5, y0=y0, vx=0.0, vy=-9.0, radius=1.2
            )
            for y0 in southbound_y0s
        ),
    ]

    def goal_fn(s: Vector) -> bool:
        return 0.0 <= s[0] <= road_half_width and s[1] >= y_goal

    def goal_sampler(rng: random.Random, count: int) -> list[Vector]:
        return [
            (
                rng.uniform(ego.radius, road_half_width - ego.radius),
                rng.uniform(y_goal, extent - ego.radius),
                rng.uniform(3.5, t_max),
            )
            for _ in range(count)
        ]

    def draw_road(ax: object) -> None:
        from matplotlib.patches import Rectangle

        block_w = extent - road_half_width
        for x0, y0 in [
            (-extent, -extent),
            (road_half_width, -extent),
            (-extent, road_half_width),
            (road_half_width, road_half_width),
        ]:
            ax.add_patch(
                Rectangle((x0, y0), block_w, block_w, color="#e5e7eb", zorder=1)
            )
        ax.plot([-extent, -road_half_width], [0.0, 0.0], color="#9ca3af", linestyle="--", linewidth=1.0)
        ax.plot([road_half_width, extent], [0.0, 0.0], color="#9ca3af", linestyle="--", linewidth=1.0)
        ax.plot([0.0, 0.0], [-extent, -road_half_width], color="#9ca3af", linestyle="--", linewidth=1.0)
        ax.plot([0.0, 0.0], [road_half_width, extent], color="#9ca3af", linestyle="--", linewidth=1.0)
        ax.add_patch(
            Rectangle(
                (0.0, y_goal),
                road_half_width,
                extent - y_goal,
                color="#10b981",
                alpha=0.18,
                label="Goal Zone",
            )
        )

    scenario = DrivingScenario(
        ego=ego,
        road=road,
        obstacles=obstacles,
        goal_fn=goal_fn,
        goal_sampler=goal_sampler,
        transition_cost_fn=make_jerk_cost(w_lat=0.05, w_accel=0.15, w_jerk=0.05),
        seed=seed,
    )
    return ScenarioSpec(
        name="Intersection Left Turn",
        scenario=scenario,
        x_init=(-25.0, -2.5, 0.0),
        n_samples=n_samples,
        connection_radius=connection_radius,
        draw_road=draw_road,
    )


def main(n_braids: int = 1) -> None:
    spec = create_intersection_scenario()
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
        print("No collision-free intersection trajectory found.")
        return

    for b_idx, path in enumerate(paths, start=1):
        label = spec.name if len(paths) == 1 else f"{spec.name} [Braid {b_idx}]"
        print(f"{label} ({len(path)} waypoints, arrival t={path[-1][2]:.2f}s):")
        for i, (x, y, t) in enumerate(path):
            if i == 0:
                print(f"  x={x:6.2f}, y={y:6.2f}, t={t:5.2f}s")
            else:
                px, py, pt = path[i - 1]
                dt = t - pt
                spd = math.hypot(x - px, y - py) / dt
                print(f"  x={x:6.2f}, y={y:6.2f}, t={t:5.2f}s  (v={spd:5.2f} m/s)")


if __name__ == "__main__":
    main()
