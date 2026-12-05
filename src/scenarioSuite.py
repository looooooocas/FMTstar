from __future__ import annotations

import argparse
import math
import random
from typing import Optional

from FMT import Vector
from driveSim import (
    CallableObstacle,
    ConstantVelocityObstacle,
    DrivingScenario,
    EgoSpec,
    RoadBounds,
    ScenarioSpec,
)
from scenarioVisualizer import PlanTrace, visualize_scenario


def create_lane_change_intersection_scenario(
    seed: int = 42,
    n_samples: int = 600,
    connection_radius: float = 4.5,
    t_max: float = 12.0,
    n_braids: int = 3,
) -> ScenarioSpec:
    """3-lane approach into a left turn at an intersection with two waypoints."""
    lane_width = 3.5
    ew_x_max = 60.0
    int_x_min, int_x_max = 36.0, 48.0
    ns_y_max = 32.0
    y_min = -3.0 * lane_width  # -10.5 (3 eastbound lanes below y=0)
    y_max_ew = 2.0 * lane_width  # +7.0 (oncoming westbound lanes above y=0)

    ego = EgoSpec(radius=1.0, v_min=2.0, v_max=16.0, max_lat_speed=None)

    def is_drivable(x: float, y: float) -> bool:
        in_ew = (
            0.0 <= x <= ew_x_max
            and (y_min + ego.radius) <= y <= (y_max_ew - ego.radius)
        )
        in_ns = (
            (int_x_min + ego.radius) <= x <= (int_x_max - ego.radius)
            and (y_min + ego.radius) <= y <= (ns_y_max - ego.radius)
        )
        return in_ew or in_ns

    road = RoadBounds(
        x_bounds=(0.0, ew_x_max),
        y_bounds=(y_min, ns_y_max),
        t_max=t_max,
        drivable_fn=is_drivable,
    )

    # Lane centers: right=-8.75, middle=-5.25, left=-1.75; oncoming=+2.5
    obstacles = [
        # Slow car in front of ego in starting right lane
        ConstantVelocityObstacle(x0=16.0, y0=-8.75, vx=5.0, vy=0.0, radius=1.1),
        # Closer faster car in middle lane coming from behind to force braiding
        ConstantVelocityObstacle(x0=-3.0, y0=-5.25, vx=14.0, vy=0.0, radius=1.1),
        # Faster car in far-left lane coming from further behind
        ConstantVelocityObstacle(x0=-16.0, y0=-1.75, vx=16.0, vy=0.0, radius=1.1),
        # Oncoming westbound traffic creating gaps at the intersection
        ConstantVelocityObstacle(x0=54.0, y0=2.5, vx=-8.0, vy=0.0, radius=1.1),
        ConstantVelocityObstacle(x0=68.0, y0=2.5, vx=-8.0, vy=0.0, radius=1.1),
    ]

    # Waypoint 1: far-left eastbound lane entering the intersection (sets up 80-90 deg turn)
    def in_left_turn_staging(s: Vector) -> bool:
        x, y, _ = s
        return 32.0 <= x <= 40.0 and -lane_width <= y <= 0.0

    # Waypoint 2: northbound turn lane across from the staging zone
    def in_turn_exit(s: Vector) -> bool:
        x, y, _ = s
        return 42.0 <= x <= int_x_max and y >= 22.0

    def goal_sampler(rng: random.Random, count: int) -> list[Vector]:
        pts: list[Vector] = []
        half = max(1, count // 2)
        for _ in range(half):
            pts.append(
                (
                    rng.uniform(32.0, 40.0),
                    rng.uniform(-lane_width + ego.radius, -ego.radius),
                    rng.uniform(1.5, 7.5),
                )
            )
        for _ in range(count - half):
            pts.append(
                (
                    rng.uniform(42.0 + ego.radius, int_x_max - ego.radius),
                    rng.uniform(22.0, ns_y_max - ego.radius),
                    rng.uniform(4.0, t_max),
                )
            )
        return pts

    def draw_road(ax: object) -> None:
        from matplotlib.patches import Rectangle

        # Non-drivable corner blocks
        ax.add_patch(
            Rectangle((0.0, y_max_ew), int_x_min, ns_y_max - y_max_ew, color="#e5e7eb", zorder=1)
        )
        ax.add_patch(
            Rectangle(
                (int_x_max, y_max_ew),
                ew_x_max - int_x_max,
                ns_y_max - y_max_ew,
                color="#e5e7eb",
                zorder=1,
            )
        )
        # Lane dividers on 3-lane E-W approach
        for ly in (-2.0 * lane_width, -lane_width):
            ax.plot([0.0, int_x_min], [ly, ly], color="#9ca3af", linestyle="--", linewidth=1.0)
        ax.plot([0.0, ew_x_max], [0.0, 0.0], color="#f59e0b", linestyle="-", linewidth=1.2)
        ax.plot([42.0, 42.0], [y_max_ew, ns_y_max], color="#f59e0b", linestyle="-", linewidth=1.2)
        # Waypoint 1 (left-lane staging) & Waypoint 2 (turn exit)
        ax.add_patch(
            Rectangle(
                (32.0, -lane_width),
                8.0,
                lane_width,
                color="#3b82f6",
                alpha=0.18,
                label="WP1: Left Lane",
            )
        )
        ax.add_patch(
            Rectangle(
                (42.0, 22.0),
                int_x_max - 42.0,
                ns_y_max - 22.0,
                color="#10b981",
                alpha=0.18,
                label="WP2: Turn Exit",
            )
        )

    scenario = DrivingScenario(
        ego=ego,
        road=road,
        obstacles=obstacles,
        goal_fn=[in_left_turn_staging, in_turn_exit],
        goal_sampler=goal_sampler,
        seed=seed,
    )
    return ScenarioSpec(
        name="Scenario 1: 3-Lane Change + Left Turn",
        scenario=scenario,
        x_init=(2.0, -8.75, 0.0),
        n_samples=n_samples,
        connection_radius=connection_radius,
        draw_road=draw_road,
        n_braids=n_braids,
    )


def create_highway_exit_turn_scenario(
    seed: int = 42,
    n_samples: int = 650,
    connection_radius: float = 5.0,
    t_max: float = 16.0,
    n_braids: int = 3,
) -> ScenarioSpec:
    """Vertical 3-lane highway curving left away from a straight exit ramp to a bridge intersection."""
    lane_width = 3.5
    hwy_y_min, hwy_y_max = -18.0, 62.0
    ramp_x_min, ramp_x_max = 1.75, 6.75
    ramp_y_min = 20.0
    int_y_min, int_y_max = 48.0, 58.0
    x_min, x_max = -36.0, 26.0

    def curve_x(y: float) -> float:
        return 0.0 if y <= 18.0 else -0.02 * (y - 18.0) ** 2

    def curve_pos(y: float, offset: float) -> tuple[float, float]:
        return (curve_x(y) + offset, y)

    ego = EgoSpec(radius=1.0, v_min=2.0, v_max=10.0, max_lat_speed=None)

    def is_drivable(x: float, y: float) -> bool:
        in_hwy = (
            hwy_y_min <= y <= hwy_y_max
            and (curve_x(y) - 1.5 * lane_width + ego.radius)
            <= x
            <= (curve_x(y) + 1.5 * lane_width - ego.radius)
        )
        # Exit ramp continues straight north while highway curves left away from it
        in_ramp = (
            ramp_y_min <= y <= int_y_max
            and (ramp_x_min + ego.radius) <= x <= (ramp_x_max - ego.radius)
        )
        # Perpendicular bridge road at the top of the exit ramp
        in_bridge = (
            x_min <= x <= x_max
            and (int_y_min + ego.radius) <= y <= (int_y_max - ego.radius)
        )
        return in_hwy or in_ramp or in_bridge

    road = RoadBounds(
        x_bounds=(x_min, x_max),
        y_bounds=(hwy_y_min, hwy_y_max),
        t_max=t_max,
        drivable_fn=is_drivable,
    )

    obstacles = [
        # Slow car ahead in ego's 2nd-left (middle) lane (left lane is wide open)
        CallableObstacle(
            trajectory=lambda t: curve_pos(min(hwy_y_max, -2.0 + 2.5 * t), 0.0),
            radius=1.1,
        ),
        # Slower overtaking car coming up from behind in the right lane
        CallableObstacle(
            trajectory=lambda t: curve_pos(min(hwy_y_max, -22.0 + 11.0 * t), lane_width),
            radius=1.1,
        ),
        # Cross-traffic coming from the left (west -> east) timed to reach the ramp at t ~ 8s, 11s, 14s
        ConstantVelocityObstacle(x0=-44.0, y0=50.5, vx=6.0, vy=0.0, radius=1.1),
        ConstantVelocityObstacle(x0=-62.0, y0=50.5, vx=6.0, vy=0.0, radius=1.1),
        ConstantVelocityObstacle(x0=-80.0, y0=50.5, vx=6.0, vy=0.0, radius=1.1),
    ]

    # Waypoint 1: straight exit ramp further down, just before the bridge intersection
    def in_exit_ramp(s: Vector) -> bool:
        x, y, _ = s
        return ramp_x_min <= x <= ramp_x_max and 40.0 <= y <= int_y_min

    # Waypoint 2: eastbound turn lane after making the right-hand turn onto the bridge
    def in_right_turn_exit(s: Vector) -> bool:
        x, y, _ = s
        return x >= 16.0 and int_y_min <= y <= 53.0

    def goal_sampler(rng: random.Random, count: int) -> list[Vector]:
        pts: list[Vector] = []
        half = max(1, count // 2)
        for _ in range(half):
            pts.append(
                (
                    rng.uniform(ramp_x_min + ego.radius, ramp_x_max - ego.radius),
                    rng.uniform(40.0, int_y_min),
                    rng.uniform(3.0, 9.5),
                )
            )
        for _ in range(count - half):
            pts.append(
                (
                    rng.uniform(16.0, x_max - ego.radius),
                    rng.uniform(int_y_min + ego.radius, 53.0 - ego.radius),
                    rng.uniform(5.0, t_max),
                )
            )
        return pts

    def draw_road(ax: object) -> None:
        from matplotlib.patches import Rectangle

        ys = [hwy_y_min + i * (hwy_y_max - hwy_y_min) / 50.0 for i in range(51)]
        for offset, style, color in (
            (-1.5 * lane_width, "-", "#6b7280"),
            (-0.5 * lane_width, "--", "#9ca3af"),
            (0.5 * lane_width, "--", "#9ca3af"),
            (1.5 * lane_width, "-", "#6b7280"),
        ):
            ax.plot([curve_x(y) + offset for y in ys], ys, style, color=color, linewidth=1.1, zorder=1)

        # Straight exit ramp continuing north
        ax.plot([ramp_x_min, ramp_x_min], [26.0, int_y_min], "-", color="#6b7280", linewidth=1.1, zorder=1)
        ax.plot([ramp_x_max, ramp_x_max], [ramp_y_min, int_y_min], "-", color="#6b7280", linewidth=1.1, zorder=1)

        # Bridge road passing over the highway
        ax.add_patch(
            Rectangle(
                (x_min, int_y_min),
                x_max - x_min,
                int_y_max - int_y_min,
                facecolor="#f9fafb",
                edgecolor="#6b7280",
                linewidth=1.2,
                zorder=2,
            )
        )
        ax.plot([x_min, x_max], [53.0, 53.0], "-", color="#f59e0b", linewidth=1.2, zorder=2)

        ax.add_patch(
            Rectangle(
                (ramp_x_min, 40.0),
                ramp_x_max - ramp_x_min,
                int_y_min - 40.0,
                color="#3b82f6",
                alpha=0.18,
                label="WP1: Exit Ramp",
                zorder=2,
            )
        )
        ax.add_patch(
            Rectangle(
                (16.0, int_y_min),
                x_max - 16.0,
                53.0 - int_y_min,
                color="#10b981",
                alpha=0.18,
                label="WP2: Right Turn",
                zorder=3,
            )
        )

    scenario = DrivingScenario(
        ego=ego,
        road=road,
        obstacles=obstacles,
        goal_fn=[in_exit_ramp, in_right_turn_exit],
        goal_sampler=goal_sampler,
        seed=seed,
    )
    return ScenarioSpec(
        name="Scenario 2: Highway Curve + Exit Turn",
        scenario=scenario,
        x_init=(curve_x(-14.0), -14.0, 0.0),
        n_samples=n_samples,
        connection_radius=connection_radius,
        draw_road=draw_road,
        n_braids=n_braids,
    )


def create_multi_lane_highway_scenario(
    seed: int = 42,
    n_samples: int = 700,
    connection_radius: float = 3.5,
    t_max: float = 10.0,
    n_braids: int = 3,
) -> ScenarioSpec:
    """4-lane highway: start in top lane (lane 3) with centerline waypoints to far-right lane."""
    lane_width = 3.5
    n_lanes = 4
    x_max = 140.0
    lane_centers = [(i + 0.5) * lane_width for i in range(n_lanes)]  # [1.75, 5.25, 8.75, 12.25]
    line_tol = 0.4

    ego = EgoSpec(radius=1.0, v_min=8.0, v_max=28.0, max_lat_speed=4.5)
    road = RoadBounds(
        x_bounds=(0.0, x_max),
        y_bounds=(ego.radius, n_lanes * lane_width - ego.radius),
        t_max=t_max,
    )

    obstacles = [
        # Lane 3 (start lane: slow lead car ahead)
        ConstantVelocityObstacle(x0=20.0, y0=lane_centers[3], vx=12.0, vy=0.0, radius=1.1),
        ConstantVelocityObstacle(x0=85.0, y0=lane_centers[3], vx=16.0, vy=0.0, radius=1.1),
        # Lane 2
        ConstantVelocityObstacle(x0=5.0, y0=lane_centers[2], vx=18.0, vy=0.0, radius=1.1),
        ConstantVelocityObstacle(x0=45.0, y0=lane_centers[2], vx=15.0, vy=0.0, radius=1.1),
        ConstantVelocityObstacle(x0=95.0, y0=lane_centers[2], vx=17.0, vy=0.0, radius=1.1),
        # Lane 1
        ConstantVelocityObstacle(x0=-5.0, y0=lane_centers[1], vx=21.0, vy=0.0, radius=1.1),
        ConstantVelocityObstacle(x0=35.0, y0=lane_centers[1], vx=14.0, vy=0.0, radius=1.1),
        ConstantVelocityObstacle(x0=80.0, y0=lane_centers[1], vx=16.0, vy=0.0, radius=1.1),
        # Lane 0 (far right)
        ConstantVelocityObstacle(x0=10.0, y0=lane_centers[0], vx=13.0, vy=0.0, radius=1.1),
        ConstantVelocityObstacle(x0=55.0, y0=lane_centers[0], vx=15.0, vy=0.0, radius=1.1),
        ConstantVelocityObstacle(x0=100.0, y0=lane_centers[0], vx=14.0, vy=0.0, radius=1.1),
    ]

    # Sequential staggered centerline waypoints: lane 2 (x>=25) -> lane 1 (x>=60) -> lane 0 (x>=95)
    target_lanes = (
        (lane_centers[2], 25.0),
        (lane_centers[1], 60.0),
        (lane_centers[0], 95.0),
    )
    goal_fns = [
        (lambda yc, xmin: (lambda s: s[0] >= xmin and abs(s[1] - yc) <= line_tol))(y_c, x_min)
        for y_c, x_min in target_lanes
    ]

    def goal_sampler(rng: random.Random, count: int) -> list[Vector]:
        # Sample directly along each staggered lane centerline
        per_lane = max(40, count // len(target_lanes))
        pts: list[Vector] = []
        for y_c, x_min in target_lanes:
            for _ in range(per_lane):
                pts.append(
                    (
                        rng.uniform(x_min, x_max - ego.radius),
                        y_c,
                        rng.uniform(0.5, t_max),
                    )
                )
        return pts

    def draw_road(ax: object) -> None:
        for i in range(1, n_lanes):
            ax.axhline(i * lane_width, color="#9ca3af", linestyle="--", linewidth=1.0)
        for idx, ((y_c, x_min), color) in enumerate(
            zip(target_lanes, ("#3b82f6", "#8b5cf6", "#10b981")), start=1
        ):
            ax.plot(
                [x_min, x_max],
                [y_c, y_c],
                color=color,
                linestyle="-.",
                linewidth=1.5,
                alpha=0.7,
                label=f"WP{idx}: Lane {3 - idx} (x>={int(x_min)})",
            )

    scenario = DrivingScenario(
        ego=ego,
        road=road,
        obstacles=obstacles,
        goal_fn=goal_fns,
        goal_sampler=goal_sampler,
        seed=seed,
    )
    return ScenarioSpec(
        name="Scenario 3: 4-Lane Multi-Lane Change",
        scenario=scenario,
        x_init=(2.0, lane_centers[3], 0.0),
        n_samples=n_samples,
        connection_radius=connection_radius,
        draw_road=draw_road,
        n_braids=n_braids,
    )


def build_suite() -> list[ScenarioSpec]:
    """Build the scenario suite."""
    return [
        create_lane_change_intersection_scenario(),
        create_highway_exit_turn_scenario(),
        create_multi_lane_highway_scenario(),
    ]


def run_suite(
    visualize: bool = True, index: Optional[int] = None, n_braids: int = 3
) -> None:
    """Run all scenarios (or a single index) and print a summary table."""
    suite = build_suite()
    if index is not None:
        suite = [suite[index]]

    print(
        f"{'Scenario':<42} | {'Status':<6} | {'Braids':>6} | {'Wpts':>4} | "
        f"{'Arrival':>7} | {'Visited':>14} | {'Solve':>8}"
    )
    print("-" * 105)

    for spec in suite:
        trace = PlanTrace.run(spec, n_braids=n_braids)
        status = "FOUND" if trace.paths else "FAILED"
        braids_str = f"{len(trace.paths)}/{n_braids}"
        wpts = len(trace.path) if trace.path else 0
        arrival = f"{trace.path[-1][2]:.2f}s" if trace.path else "—"
        pct = (100.0 * trace.final_visited / trace.total_nodes) if trace.total_nodes else 0.0
        visited = f"{trace.final_visited}/{trace.total_nodes} ({pct:4.1f}%)"
        print(
            f"{spec.name:<42} | {status:<6} | {braids_str:>6} | {wpts:>4} | "
            f"{arrival:>7} | {visited:>14} | {trace.solve_ms:6.1f}ms"
        )
        if visualize and not visualize_scenario(spec, n_braids=n_braids):
            print("Suite exited by user ('q').")
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run FMT* driving scenario suite.")
    parser.add_argument(
        "--no-visualize",
        action="store_true",
        help="Print the summary table without opening matplotlib windows.",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=None,
        help="Run only a specific scenario index.",
    )
    parser.add_argument(
        "--n-braids",
        type=int,
        default=3,
        help="Number of distinct homotopic braids to search for (default: 3).",
    )
    args = parser.parse_args()
    run_suite(visualize=not args.no_visualize, index=args.index, n_braids=args.n_braids)
