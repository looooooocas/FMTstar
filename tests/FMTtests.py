from __future__ import annotations

import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from FMT import FMTStar, State, euclidean_distance


class TestFMTStar(unittest.TestCase):
    def test_initialization_sets_and_costs(self) -> None:
        planner = FMTStar(
            sample_free=lambda n: [(float(i), 0.0) for i in range(1, n + 1)],
            is_collision_free=lambda a, b: True,
            in_goal=lambda x: x[0] >= 5.0,
        )
        x_init = (0.0, 0.0)
        planner.initialize(x_init, n=5, connection_radius=1.5)

        self.assertEqual(len(planner.V), 6)
        self.assertEqual(planner.V_open, {x_init})
        self.assertEqual(len(planner.V_unvisited), 5)
        self.assertEqual(planner.V_closed, set())
        self.assertEqual(planner.E, set())
        self.assertEqual(planner.cost_to_arrive[x_init], 0.0)
        for v in planner.V_unvisited:
            self.assertEqual(planner.cost_to_arrive[v], math.inf)
        self.assertEqual(planner.parent, {x_init: None})
        self.assertEqual(planner.front, x_init)
        self.assertEqual(planner._open_heap, [(0.0, x_init)])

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
        self.assertAlmostEqual(planner.cost_to_arrive[(5.0, 0.0)], 5.0)

    def test_obstacle_detour(self) -> None:
        def is_collision_free(a: State, b: State) -> bool:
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
        self.assertEqual(planner.cost_to_arrive[(2.0, 0.0)], 2.0)

    def test_unreachable_goal_returns_none(self) -> None:
        planner = FMTStar(
            sample_free=lambda n: [(1.0, 0.0), (10.0, 0.0)],
            is_collision_free=lambda a, b: True,
            in_goal=lambda x: x == (10.0, 0.0),
        )
        path = planner.plan((0.0, 0.0), n=2, connection_radius=1.5)
        self.assertIsNone(path)
        self.assertEqual(planner.V_open, set())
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

        def point_free(p: State) -> bool:
            return euclidean_distance(p, obs_center) > obs_radius

        def segment_free(a: State, b: State, steps: int = 20) -> bool:
            for k in range(steps + 1):
                t = k / steps
                pt = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
                if not point_free(pt):
                    return False
            return True

        def sample_free(n: int) -> list[State]:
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
        self.assertAlmostEqual(total_cost, planner.cost_to_arrive[goal])

    def test_spacetime_asymmetric_cost(self) -> None:
        # State is (x, y, t); time must strictly increase and speed <= v_max.
        v_max = 1.5

        def spacetime_cost(a: State, b: State) -> float:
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
        self.assertAlmostEqual(planner.cost_to_arrive[(2.0, 0.0, 2.0)], 2.0)


if __name__ == "__main__":
    unittest.main()

