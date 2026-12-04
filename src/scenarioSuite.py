from __future__ import annotations

import argparse
import math

from driveSim import ScenarioSpec
from highwayScenario import create_highway_lane_change_scenario
from intersectionScenario import create_intersection_scenario
from scenarioVisualizer import PlanTrace, visualize_scenario


def build_suite() -> list[ScenarioSpec]:
    """Build a suite of 2 highway and 2 intersection scenarios."""
    hw_fast_adj = create_highway_lane_change_scenario(
        seed=42, adj_speed=26.0, n_samples=600, connection_radius=3.0
    )
    hw_fast_adj.name = "Highway 1: Lane Change (Fast Adjacent 26 m/s)"

    hw_slow_adj = create_highway_lane_change_scenario(
        seed=7, adj_speed=14.0, v_max=30.0, n_samples=600, connection_radius=3.0
    )
    hw_slow_adj.name = "Highway 2: Lane Change (Slow Adjacent 14 m/s)"

    int_platoon_4 = create_intersection_scenario(
        seed=42, platoon_size=4, platoon_spacing=5.5, n_samples=1000, connection_radius=4.0
    )
    int_platoon_4.name = "Intersection 1: Left Turn (4-Car Platoons)"

    int_platoon_5 = create_intersection_scenario(
        seed=99,
        platoon_size=5,
        platoon_spacing=5.0,
        oncoming_x0s=(10.0, 15.0, 32.0),
        cross_traffic_y0s=(),
        v_max=16.0,
        n_samples=1000,
        connection_radius=4.0,
    )
    int_platoon_5.name = "Intersection 2: Left Turn (3 Oncoming w/ Gap)"

    return [hw_fast_adj, hw_slow_adj, int_platoon_4, int_platoon_5]


def run_suite(
    visualize: bool = True, index: int | None = None, n_braids: int = 1
) -> None:
    """Run all scenarios (or a single index) and print a summary table."""
    suite = build_suite()
    if index is not None:
        suite = [suite[index]]

    print(
        f"{'Scenario':<46} | {'Status':<6} | {'Braids':>6} | {'Wpts':>4} | "
        f"{'Arrival':>7} | {'Visited':>14} | {'Solve':>8}"
    )
    print("-" * 109)

    for spec in suite:
        trace = PlanTrace.run(spec, n_braids=n_braids)
        status = "FOUND" if trace.paths else "FAILED"
        braids_str = f"{len(trace.paths)}/{n_braids}"
        wpts = len(trace.path) if trace.path else 0
        arrival = f"{trace.path[-1][2]:.2f}s" if trace.path else "—"
        pct = (100.0 * trace.final_visited / trace.total_nodes) if trace.total_nodes else 0.0
        visited = f"{trace.final_visited}/{trace.total_nodes} ({pct:4.1f}%)"
        print(
            f"{spec.name:<46} | {status:<6} | {braids_str:>6} | {wpts:>4} | "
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
        choices=(0, 1, 2, 3),
        help="Run only a specific scenario index (0-3).",
    )
    parser.add_argument(
        "--n-braids",
        type=int,
        default=1,
        help="Number of distinct homotopic braids to search for (default: 1).",
    )
    args = parser.parse_args()
    run_suite(visualize=not args.no_visualize, index=args.index, n_braids=args.n_braids)

