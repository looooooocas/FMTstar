from __future__ import annotations

import heapq
import math
from typing import Callable, Iterable, Optional, Sequence, Tuple

Vector = Tuple[float, ...]


class Braid:
    """Immutable homotopic braid computed from accumulated obstacle rotation angles (radians)."""

    __slots__ = ("_values", "_stage")

    def __init__(self, angles: Iterable[float], stage: int = 0) -> None:
        assert stage >= 0
        self._values: tuple[int, ...] = tuple(
            round(theta / math.pi) for theta in angles
        )
        self._stage: int = stage

    @property
    def n_obstacles(self) -> int:
        return len(self._values)

    @property
    def values(self) -> tuple[int, ...]:
        return self._values

    @property
    def stage(self) -> int:
        return self._stage

    def __len__(self) -> int:
        return len(self._values)

    def __getitem__(self, index: int | slice) -> int | tuple[int, ...]:
        return self._values[index]

    def __iter__(self) -> Iterable[int]:
        return iter(self._values)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Braid):
            return NotImplemented
        return self._stage == other._stage and self._values == other._values

    def __lt__(self, other: Braid) -> bool:
        # Needed for heapq tie-breaking when two distinct braids reach the same Vector
        # with the exact same cost (heap tuples are ordered (cost, point, braid)).
        return (self._stage, self._values) < (other._stage, other._values)

    def __hash__(self) -> int:
        return hash((self._stage, self._values))

    def __repr__(self) -> str:
        if self._stage:
            return f"Braid({self._values}, stage={self._stage})"
        return f"Braid({self._values})"


def euclidean_distance(x: Vector, y: Vector) -> float:
    """Compute Euclidean distance between two vectors."""
    return math.dist(x, y)


class FMTStar:
    """Fast Marching Tree (FMT*) motion planner (Janson & Pavone, arXiv:1306.3532, Sec. 3.4)."""

    def __init__(
        self,
        sample_free: Callable[[int], Iterable[Vector]],
        is_collision_free: Callable[[Vector, Vector], bool],
        in_goal: Callable[[Vector], bool] | Sequence[Callable[[Vector], bool]],
        cost: Callable[[Vector, Vector], float] = euclidean_distance,
        edge_angles: Optional[Callable[[Vector, Vector], tuple[float, ...]]] = None,
    ) -> None:
        self.sample_free = sample_free
        self.is_collision_free = is_collision_free
        self.goals: tuple[Callable[[Vector], bool], ...] = (
            tuple(in_goal) if isinstance(in_goal, Sequence) else (in_goal,)
        )
        assert len(self.goals) >= 1
        self.in_goal = self.goals[-1]
        self.cost_fn = cost
        self.edge_angles = edge_angles

        # State initialized in `initialize()`
        self.x_init: Optional[Vector] = None
        self.connection_radius: float = 0.0
        self.V: set[Vector] = set()
        self.E: set[tuple[Vector, Vector]] = set()
        self.V_unvisited: set[Vector] = set()
        self.V_open: dict[Vector, set[Braid]] = {}
        self.V_closed: dict[Vector, set[Braid]] = {}
        self.cost_to_arrive: dict[Vector, dict[Braid, float]] = {}
        self.parent: dict[Vector, dict[Braid, Optional[tuple[Vector, Braid]]]] = {}
        self.accum_angle: dict[Vector, dict[Braid, tuple[float, ...]]] = {}
        self._open_heap: list[tuple[float, Vector, Braid]] = []
        self._near_out_cache: dict[Vector, set[Vector]] = {}
        self._near_in_cache: dict[Vector, set[Vector]] = {}
        self.front: Optional[tuple[Vector, Braid]] = None

    def initialize(self, x_init: Vector, n: int, connection_radius: float) -> None:
        """Initialize vertex sets, edge set, cost-to-arrive, and starting node (Sec. 3.4)."""
        self.x_init = x_init
        self.connection_radius = connection_radius

        # V <- {x_init} U SampleFree(n)
        samples = set(self.sample_free(n))
        self.V = {x_init} | samples

        # E <- empty
        self.E = set()

        init_angles: tuple[float, ...] = (
            (0.0,) * len(self.edge_angles(x_init, x_init))
            if self.edge_angles is not None
            else ()
        )
        # Advance stage immediately in case x_init already satisfies goals[0] (or more)
        init_braid = Braid(init_angles, stage=self._advance_stage(0, x_init))

        # Partition V into V_unvisited (spatial) and [Vector][Braid] V_open, V_closed
        self.V_unvisited = self.V - {x_init}
        self.V_open = {x_init: {init_braid}}
        self.V_closed = {}

        # Cost-to-arrive c[x_init][init_braid] = 0
        self.cost_to_arrive = {x_init: {init_braid: 0.0}}
        self.parent = {x_init: {init_braid: None}}
        self.accum_angle = {x_init: {init_braid: init_angles}}

        # Min-heap backing V_open for extracting minimum-cost frontier node
        self._open_heap = [(0.0, x_init, init_braid)]
        self._near_out_cache = {}
        self._near_in_cache = {}

        # front <- (x_init, init_braid)
        self.front = (x_init, init_braid)

    def _advance_stage(self, stage: int, point: Vector) -> int:
        """Advance stage through any consecutive satisfied goal regions."""
        while stage < len(self.goals) and self.goals[stage](point):
            stage += 1
        return stage

    def _near_out(self, v: Vector) -> set[Vector]:
        """Return (and cache) vertices u in V \\ {v} reachable from v within connection_radius."""
        if v not in self._near_out_cache:
            self._near_out_cache[v] = {
                u
                for u in self.V
                if u != v and self.cost_fn(v, u) <= self.connection_radius
            }
        return self._near_out_cache[v]

    def _near_in(self, v: Vector) -> set[Vector]:
        """Return (and cache) vertices u in V \\ {v} that can reach v within connection_radius."""
        if v not in self._near_in_cache:
            self._near_in_cache[v] = {
                u
                for u in self.V
                if u != v and self.cost_fn(u, v) <= self.connection_radius
            }
        return self._near_in_cache[v]

    def reconstruct_path(self, goal_point: Vector, goal_braid: Braid) -> list[Vector]:
        """Reconstruct path from x_init to (goal_point, goal_braid) using parent pointers."""
        path: list[Vector] = []
        curr: Optional[tuple[Vector, Braid]] = (goal_point, goal_braid)
        while curr is not None:
            path.append(curr[0])
            curr = self.parent[curr[0]][curr[1]]
        path.reverse()
        return path

    def plan(
        self,
        x_init: Vector,
        n: int,
        connection_radius: float,
        on_expand: Optional[Callable[[Vector, list[tuple[Vector, Vector]]], None]] = None,
        n_braids: int = 1,
        max_winding: int = 1,
        cost_bound: Optional[float] = None,
    ) -> Optional[list[Vector]] | list[list[Vector]]:
        """Run braid-lifted FMT* and return path(s) to the goal."""
        assert n_braids >= 1
        assert max_winding >= 0
        assert cost_bound is None or cost_bound >= 1.0
        self.initialize(x_init, n, connection_radius)

        solved_braids: set[Braid] = set()
        solved_paths: list[list[Vector]] = []
        c_best: Optional[float] = None

        while self.V_open:
            assert self.front is not None
            front_point, front_braid = self.front

            # Terminate search once the cheapest remaining frontier node exceeds cost_bound * c_best
            if (
                c_best is not None
                and cost_bound is not None
                and self.cost_to_arrive[front_point][front_braid] > cost_bound * c_best
            ):
                break

            # Pop front before pushing v_open_new so _open_heap stays 1-to-1 with V_open
            heapq.heappop(self._open_heap)

            if front_braid.stage == len(self.goals):
                if c_best is None:
                    c_best = self.cost_to_arrive[front_point][front_braid]
                if front_braid not in solved_braids:
                    solved_braids.add(front_braid)
                    solved_paths.append(self.reconstruct_path(front_point, front_braid))
                    if len(solved_paths) >= n_braids:
                        return solved_paths[0] if n_braids == 1 else solved_paths

                # Close this goal (point, braid) without expanding past it so other braids can finish.
                # Delete empty sets from V_open so `while self.V_open` stays accurate.
                self.V_open[front_point].remove(front_braid)
                if not self.V_open[front_point]:
                    del self.V_open[front_point]
                self.V_closed.setdefault(front_point, set()).add(front_braid)
                if not self.V_open:
                    break
                _, next_point, next_braid = self._open_heap[0]
                self.front = (next_point, next_braid)
                continue

            v_open_new: list[tuple[Vector, Braid]] = []
            new_edges: list[tuple[Vector, Vector]] = []
            x_near = self._near_out(front_point)

            for x in x_near:
                target_stage = self._advance_stage(front_braid.stage, x)
                # Cap braids per (x, target_stage) so earlier-stage visits don't block later stages
                if sum(1 for b in self.cost_to_arrive.get(x, ()) if b.stage == target_stage) >= n_braids:
                    continue

                # Only expand into the single target braid induced by front -> x
                front_angles = self.accum_angle[front_point][front_braid]
                if self.edge_angles is not None:
                    delta = self.edge_angles(front_point, x)
                    target_angles = tuple(a + da for a, da in zip(front_angles, delta))
                else:
                    target_angles = ()
                target_braid = Braid(target_angles, stage=target_stage)
                # Prune multi-turn loops around any obstacle (|winding| > max_winding)
                if any(abs(v) > max_winding for v in target_braid):
                    continue
                if target_braid in self.cost_to_arrive.get(x, ()):
                    continue

                # Candidate open parents (y_point, y_braid) that can reach x with target_braid
                y_near = [
                    (y, y_braid)
                    for y in self._near_in(x)
                    for y_braid in self.V_open.get(y, ())
                ]
                best_cand: Optional[tuple[Vector, Braid, tuple[float, ...], float]] = None
                for y_point, y_braid in y_near:
                    if y_point == front_point and y_braid == front_braid:
                        new_angles = target_angles
                    else:
                        # Skip parents that wouldn't land on the same target_stage at x
                        if self._advance_stage(y_braid.stage, x) != target_stage:
                            continue
                        prev_angles = self.accum_angle[y_point][y_braid]
                        if self.edge_angles is not None:
                            delta = self.edge_angles(y_point, x)
                            new_angles = tuple(
                                a + da for a, da in zip(prev_angles, delta)
                            )
                        else:
                            new_angles = ()
                        if Braid(new_angles, stage=target_stage) != target_braid:
                            continue
                    c_cand = self.cost_to_arrive[y_point][y_braid] + self.cost_fn(
                        y_point, x
                    )
                    if best_cand is None or c_cand < best_cand[3]:
                        best_cand = (y_point, y_braid, new_angles, c_cand)

                if best_cand is None:
                    continue

                y_min, y_min_braid, new_angles, c_x = best_cand
                # Skip edge collision check if candidate already exceeds cost_bound * c_best
                if c_best is not None and cost_bound is not None and c_x > cost_bound * c_best:
                    continue
                if self.is_collision_free(y_min, x):
                    self.E.add((y_min, x))
                    self.parent.setdefault(x, {})[target_braid] = (y_min, y_min_braid)
                    self.accum_angle.setdefault(x, {})[target_braid] = new_angles
                    self.cost_to_arrive.setdefault(x, {})[target_braid] = c_x
                    v_open_new.append((x, target_braid))
                    new_edges.append((y_min, x))
                    self.V_unvisited.discard(x)
                    heapq.heappush(self._open_heap, (c_x, x, target_braid))

            # Advance frontier: add newly reached nodes, close front
            for x, x_braid in v_open_new:
                self.V_open.setdefault(x, set()).add(x_braid)
            self.V_open[front_point].remove(front_braid)
            if not self.V_open[front_point]:
                del self.V_open[front_point]
            self.V_closed.setdefault(front_point, set()).add(front_braid)

            if on_expand is not None:
                on_expand(front_point, new_edges)

            if not self.V_open:
                break

            # Select next lowest-cost node in V_open
            _, next_point, next_braid = self._open_heap[0]
            self.front = (next_point, next_braid)

        return None if n_braids == 1 else solved_paths

