from __future__ import annotations

import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from FMT import Braid, FMTStar, Vector, euclidean_distance
from driveSim import (
    CallableObstacle,
    ConstantVelocityObstacle,
    DrivingScenario,
    EgoSpec,
    RoadBounds,
    StaticObstacle,
)


class TestFMTStar(unittest.TestCase):
    def test_initialization_sets_and_costs(self) -> None:
        planner = FMTStar(
            sample_free=lambda n: [(float(i), 0.0) for i in range(1, n + 1)],
            is_collision_free=lambda a, b: True,
            in_goal=lambda x: x[0] >= 5.0,
        )
        x_init = (0.0, 0.0)
        init_braid = Braid(())
        planner.initialize(x_init, n=5, connection_radius=1.5)

        self.assertEqual(len(planner.V), 6)
        self.assertEqual(planner.V_open, {x_init: {init_braid}})
        self.assertEqual(len(planner.V_unvisited), 5)
        self.assertEqual(planner.V_closed, {})
        self.assertEqual(planner.E, set())
        self.assertEqual(planner.cost_to_arrive[x_init][init_braid], 0.0)
        self.assertEqual(planner.parent, {x_init: {init_braid: None}})
        self.assertEqual(planner.front, (x_init, init_braid))
        self.assertEqual(planner._open_heap, [(0.0, x_init, init_braid)])

    def test_trivial_start_in_goal(self) -> None:
        planner = FMTStar(
            sample_free=lambda n: [(1.0, 0.0)],
            is_collision_free=lambda a, b: True,
            in_goal=lambda x: x == (0.0, 0.0),
        )
        path = planner.plan((0.0, 0.0), n=1, connection_radius=1.5)
        self.assertEqual(path, [(0.0, 0.0)])

    def test_straight_line_path(self) -> None:
        planner = FMTStar(
            sample_free=lambda n: [(float(i), 0.0) for i in range(1, n + 1)],
            is_collision_free=lambda a, b: True,
            in_goal=lambda x: x[0] >= 5.0,
        )
        path = planner.plan((0.0, 0.0), n=5, connection_radius=1.5)
        self.assertEqual(
            path,
            [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (4.0, 0.0), (5.0, 0.0)],
        )
        self.assertAlmostEqual(planner.cost_to_arrive[(5.0, 0.0)][Braid((), stage=1)], 5.0)

    def test_obstacle_detour(self) -> None:
        def is_collision_free(a: Vector, b: Vector) -> bool:
            if a[1] == 0.0 and b[1] == 0.0 and (a[0] == 1.0 or b[0] == 1.0):
                return False
            return True

        planner = FMTStar(
            sample_free=lambda n: [(1.0, 0.0), (1.0, 1.0), (2.0, 0.0)],
            is_collision_free=is_collision_free,
            in_goal=lambda x: x == (2.0, 0.0),
        )
        path = planner.plan((0.0, 0.0), n=3, connection_radius=1.5)
        self.assertEqual(path, [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)])

    def test_optimal_parent_selection(self) -> None:
        # From (0,0), both (1,0) and (0,2) are reachable with connection_radius=2.1,
        # and both can reach (2,0). Path via (1,0) has cost 2.0 vs 2.0 + 2*sqrt(2).
        planner = FMTStar(
            sample_free=lambda n: [(1.0, 0.0), (0.0, 2.0), (2.0, 0.0)],
            is_collision_free=lambda a, b: True,
            in_goal=lambda x: x == (2.0, 0.0),
        )
        path = planner.plan((0.0, 0.0), n=3, connection_radius=2.9)
        self.assertIsNotNone(path)
        self.assertEqual(planner.cost_to_arrive[(2.0, 0.0)][Braid((), stage=1)], 2.0)

    def test_unreachable_goal_returns_none(self) -> None:
        planner = FMTStar(
            sample_free=lambda n: [(1.0, 0.0), (10.0, 0.0)],
            is_collision_free=lambda a, b: True,
            in_goal=lambda x: x == (10.0, 0.0),
        )
        path = planner.plan((0.0, 0.0), n=2, connection_radius=1.5)
        self.assertIsNone(path)
        self.assertEqual(planner.V_open, {})
        self.assertEqual(planner._open_heap, [])

    def test_replan_resets_state(self) -> None:
        planner = FMTStar(
            sample_free=lambda n: [(float(i), 0.0) for i in range(1, n + 1)],
            is_collision_free=lambda a, b: True,
            in_goal=lambda x: x[0] >= 3.0,
        )
        path1 = planner.plan((0.0, 0.0), n=3, connection_radius=1.5)
        self.assertEqual(path1, [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0)])

        path2 = planner.plan((0.0, 0.0), n=3, connection_radius=3.5)
        self.assertEqual(path2, [(0.0, 0.0), (3.0, 0.0)])

    def test_randomized_2d_with_circle_obstacle(self) -> None:
        rng = random.Random(42)
        obs_center = (0.5, 0.5)
        obs_radius = 0.2
        goal = (0.95, 0.95)

        def point_free(p: Vector) -> bool:
            return euclidean_distance(p, obs_center) > obs_radius

        def segment_free(a: Vector, b: Vector, steps: int = 20) -> bool:
            for k in range(steps + 1):
                t = k / steps
                pt = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
                if not point_free(pt):
                    return False
            return True

        def sample_free(n: int) -> list[Vector]:
            pts = [goal]
            while len(pts) < n:
                p = (rng.random(), rng.random())
                if point_free(p):
                    pts.append(p)
            return pts

        connection_radius = 0.25
        planner = FMTStar(
            sample_free=sample_free,
            is_collision_free=segment_free,
            in_goal=lambda x: x == goal,
        )
        path = planner.plan(
            (0.05, 0.05), n=150, connection_radius=connection_radius
        )
        self.assertIsNotNone(path)
        assert path is not None
        self.assertEqual(path[0], (0.05, 0.05))
        self.assertEqual(path[-1], goal)

        total_cost = 0.0
        for u, v in zip(path, path[1:]):
            dist = euclidean_distance(u, v)
            self.assertLessEqual(dist, connection_radius + 1e-9)
            self.assertTrue(segment_free(u, v))
            total_cost += dist
        self.assertAlmostEqual(total_cost, planner.cost_to_arrive[goal][Braid((), stage=1)])

    def test_spacetime_asymmetric_cost(self) -> None:
        # State is (x, y, t); time must strictly increase and speed <= v_max.
        v_max = 1.5

        def spacetime_cost(a: Vector, b: Vector) -> float:
            dt = b[2] - a[2]
            if dt <= 0.0:
                return math.inf
            spatial_dist = math.hypot(b[0] - a[0], b[1] - a[1])
            if spatial_dist > v_max * dt:
                return math.inf
            return dt

        samples = [
            (1.0, 0.0, 1.0),
            (1.0, 0.0, 0.2),  # too fast from (0,0,0) -> unreachable
            (2.0, 0.0, 2.0),
        ]
        planner = FMTStar(
            sample_free=lambda n: samples,
            is_collision_free=lambda a, b: True,
            in_goal=lambda s: (s[0], s[1]) == (2.0, 0.0),
            cost=spacetime_cost,
        )
        path = planner.plan((0.0, 0.0, 0.0), n=len(samples), connection_radius=1.5)
        self.assertEqual(path, [(0.0, 0.0, 0.0), (1.0, 0.0, 1.0), (2.0, 0.0, 2.0)])
        self.assertAlmostEqual(planner.cost_to_arrive[(2.0, 0.0, 2.0)][Braid((), stage=1)], 2.0)

    def test_plan_n_braids_default_and_validation(self) -> None:
        planner = FMTStar(
            sample_free=lambda n: [(1.0, 0.0)],
            is_collision_free=lambda a, b: True,
            in_goal=lambda x: x == (1.0, 0.0),
        )
        path = planner.plan((0.0, 0.0), n=1, connection_radius=1.5)
        self.assertEqual(path, [(0.0, 0.0), (1.0, 0.0)])

        paths_custom = planner.plan((0.0, 0.0), n=1, connection_radius=1.5, n_braids=3)
        self.assertEqual(paths_custom, [[(0.0, 0.0), (1.0, 0.0)]])

        with self.assertRaises(AssertionError):
            planner.plan((0.0, 0.0), n=1, connection_radius=1.5, n_braids=0)

    def test_multi_braid_distinct_homotopies(self) -> None:
        # Obstacle at (2.0, 0.0). Upper path sweeps -pi (braid -1),
        # lower path sweeps +pi (braid +1).
        scenario = DrivingScenario(
            ego=EgoSpec(radius=0.2, v_max=10.0),
            road=RoadBounds(x_bounds=(-1.0, 5.0), y_bounds=(-3.0, 3.0), t_max=5.0),
            obstacles=[StaticObstacle(x=2.0, y=0.0, radius=0.5)],
            goal_fn=lambda s: (s[0], s[1]) == (4.0, 0.0),
        )
        samples = [
            (2.0, 1.5, 1.0),
            (2.0, -2.0, 1.2),
            (4.0, 0.0, 2.0),
            (4.0, 0.0, 2.4),
        ]
        planner = FMTStar(
            sample_free=lambda n: samples,
            is_collision_free=scenario.is_collision_free,
            in_goal=scenario.in_goal,
            cost=scenario.cost,
            edge_angles=scenario.edge_angles,
        )
        paths = planner.plan((0.0, 0.0, 0.0), n=len(samples), connection_radius=3.0, n_braids=2)
        self.assertIsInstance(paths, list)
        assert isinstance(paths, list)
        self.assertEqual(len(paths), 2)
        self.assertEqual(paths[0], [(0.0, 0.0, 0.0), (2.0, 1.5, 1.0), (4.0, 0.0, 2.0)])
        self.assertEqual(paths[1], [(0.0, 0.0, 0.0), (2.0, -2.0, 1.2), (4.0, 0.0, 2.0)])

    def test_pruning_max_winding_and_cost_bound(self) -> None:
        # Direct edge (0,0)->(2,0) has cost 1.0 and braid (0,),
        # detour via (1,1) has cost 5.0 and braid (2,) (exceeds max_winding=1).
        samples = [(1.0, 1.0), (2.0, 0.0)]
        planner = FMTStar(
            sample_free=lambda n: samples,
            is_collision_free=lambda a, b: True,
            in_goal=lambda x: x == (2.0, 0.0),
            cost=lambda a, b: 1.0 if a == (0.0, 0.0) and b == (2.0, 0.0) else 2.5,
            edge_angles=lambda a, b: (2.0 * math.pi,) if b == (1.0, 1.0) else (0.0,),
        )
        # With default max_winding=1, the winding=2 detour is pruned -> only 1 path found.
        paths_pruned = planner.plan(
            (0.0, 0.0), n=2, connection_radius=3.0, n_braids=2
        )
        self.assertEqual(paths_pruned, [[(0.0, 0.0), (2.0, 0.0)]])

        # With max_winding=2 and no cost_bound, both paths are found.
        paths_unbounded = planner.plan(
            (0.0, 0.0), n=2, connection_radius=3.0, n_braids=2, max_winding=2
        )
        self.assertEqual(
            paths_unbounded,
            [[(0.0, 0.0), (2.0, 0.0)], [(0.0, 0.0), (1.0, 1.0), (2.0, 0.0)]],
        )

        # With cost_bound=2.0 (c_best=1.0 -> limit=2.0), the cost-5.0 detour is pruned.
        paths_cost_bounded = planner.plan(
            (0.0, 0.0),
            n=2,
            connection_radius=3.0,
            n_braids=2,
            max_winding=2,
            cost_bound=2.0,
        )
        self.assertEqual(paths_cost_bounded, [[(0.0, 0.0), (2.0, 0.0)]])

    def test_multi_stage_waypoint_sequencing(self) -> None:
        # Must visit G1 at (0, 2) BEFORE G2 at (2, 0), even though (2, 0) is directly reachable.
        samples = [(0.0, 2.0), (2.0, 0.0)]
        planner = FMTStar(
            sample_free=lambda n: samples,
            is_collision_free=lambda a, b: True,
            in_goal=[
                lambda x: x == (0.0, 2.0),
                lambda x: x == (2.0, 0.0),
            ],
        )
        path = planner.plan((0.0, 0.0), n=2, connection_radius=3.0)
        self.assertEqual(path, [(0.0, 0.0), (0.0, 2.0), (2.0, 0.0)])

        # Reaching G2 without ever having visited G1 returns None.
        planner_missing_g1 = FMTStar(
            sample_free=lambda n: [(2.0, 0.0)],
            is_collision_free=lambda a, b: True,
            in_goal=[
                lambda x: x == (0.0, 2.0),
                lambda x: x == (2.0, 0.0),
            ],
        )
        self.assertIsNone(planner_missing_g1.plan((0.0, 0.0), n=1, connection_radius=3.0))

    def test_plan_with_edge_angles(self) -> None:
        planner = FMTStar(
            sample_free=lambda n: [(1.0, 0.0), (2.0, 0.0)],
            is_collision_free=lambda a, b: True,
            in_goal=lambda x: x == (2.0, 0.0),
            edge_angles=lambda a, b: (math.pi / 2.0, -math.pi / 2.0),
        )
        path = planner.plan((0.0, 0.0), n=2, connection_radius=1.5)
        self.assertEqual(path, [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)])


class TestBraid(unittest.TestCase):
    def test_zero_angles_initialization(self) -> None:
        b = Braid((0.0, 0.0, 0.0))
        self.assertEqual(b.n_obstacles, 3)
        self.assertEqual(b.values, (0, 0, 0))
        self.assertEqual(len(b), 3)
        self.assertEqual(list(b), [0, 0, 0])
        self.assertEqual(b[1], 0)

    def test_angle_quantization(self) -> None:
        b = Braid((0.2, math.pi, -math.pi, 2.0 * math.pi, -2.0 * math.pi))
        self.assertEqual(b.values, (0, 1, -1, 2, -2))
        self.assertEqual(b.n_obstacles, 5)

    def test_zero_obstacles(self) -> None:
        b = Braid(())
        self.assertEqual(b.n_obstacles, 0)
        self.assertEqual(b.values, ())
        self.assertEqual(len(b), 0)

    def test_equality_hashability_and_immutability(self) -> None:
        b1 = Braid((math.pi, -0.1))
        b2 = Braid((math.pi * 1.1, 0.1))
        b3 = Braid((-math.pi, 0.0))
        self.assertEqual(b1, b2)
        self.assertNotEqual(b1, b3)
        self.assertEqual(len({b1, b2, b3}), 2)

        with self.assertRaises(AttributeError):
            b1.values = (0, 0)  # type: ignore[misc]


class TestDriveSimEdgeAngles(unittest.TestCase):
    def test_edge_angles_static_and_moving_obstacles(self) -> None:
        static_obs = StaticObstacle(x=0.0, y=0.0, radius=0.5)
        moving_obs = ConstantVelocityObstacle(x0=0.0, y0=0.0, vx=1.0, vy=0.0, radius=0.5)
        callable_obs = CallableObstacle(trajectory=lambda t: (t, 0.0), radius=0.5)

        scenario = DrivingScenario(
            ego=EgoSpec(radius=0.5, v_max=10.0),
            road=RoadBounds(x_bounds=(-10.0, 10.0), y_bounds=(-10.0, 10.0), t_max=10.0),
            obstacles=[static_obs, moving_obs, callable_obs],
            goal_fn=lambda s: s[0] >= 5.0,
        )

        # At t=0: all obstacles at (0,0), ego at (1,0) -> rel=(1,0)
        # At t=1: static at (0,0), moving & callable at (1,0).
        # Ego at (1,1): static rel=(1,1) (+pi/4), moving & callable rel=(0,1) (+pi/2)
        angles = scenario.edge_angles((1.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        self.assertEqual(len(angles), 3)
        self.assertAlmostEqual(angles[0], math.pi / 4.0)
        self.assertAlmostEqual(angles[1], math.pi / 2.0)
        self.assertAlmostEqual(angles[2], math.pi / 2.0)

        planner = scenario.build_planner()
        self.assertIsNotNone(planner.edge_angles)

    def test_build_planner_preserves_multi_stage_goals(self) -> None:
        scenario = DrivingScenario(
            ego=EgoSpec(radius=0.5, v_max=10.0),
            road=RoadBounds(x_bounds=(-5.0, 5.0), y_bounds=(-5.0, 5.0), t_max=5.0),
            obstacles=[],
            goal_fn=[lambda s: s[0] >= 1.0, lambda s: s[1] >= 1.0],
        )
        planner = scenario.build_planner()
        self.assertEqual(len(planner.goals), 2)


if __name__ == "__main__":
    unittest.main()

