from __future__ import annotations

import heapq
import math
from typing import Callable, Iterable, Optional, Tuple

State = Tuple[float, ...]


def euclidean_distance(x: State, y: State) -> float:
    """Compute Euclidean distance between two states."""
    return math.dist(x, y)


class FMTStar:
    """Fast Marching Tree (FMT*) motion planner (Janson & Pavone, arXiv:1306.3532, Sec. 3.4)."""

    def __init__(
        self,
        sample_free: Callable[[int], Iterable[State]],
        is_collision_free: Callable[[State, State], bool],
        in_goal: Callable[[State], bool],
        cost: Callable[[State, State], float] = euclidean_distance,
        # NOTE (temporary): parent-aware cost hook for 3D (x, y, t) jerk/accel heuristics.
        # Kept separate from `cost` so `_near_out`/`_near_in` stay static and cacheable.
        transition_cost: Optional[
            Callable[[dict[State, Optional[State]], State, State], float]
        ] = None,
    ) -> None:
        self.sample_free = sample_free
        self.is_collision_free = is_collision_free
        self.in_goal = in_goal
        self.cost_fn = cost
        self.transition_cost = transition_cost

        # State initialized in `initialize()`
        self.x_init: Optional[State] = None
        self.connection_radius: float = 0.0
        self.V: set[State] = set()
        self.E: set[tuple[State, State]] = set()
        self.V_unvisited: set[State] = set()
        self.V_open: set[State] = set()
        self.V_closed: set[State] = set()
        self.cost_to_arrive: dict[State, float] = {}
        self.parent: dict[State, Optional[State]] = {}
        self._open_heap: list[tuple[float, State]] = []
        self._near_out_cache: dict[State, set[State]] = {}
        self._near_in_cache: dict[State, set[State]] = {}
        self.front: Optional[State] = None

    def initialize(self, x_init: State, n: int, connection_radius: float) -> None:
        """Initialize vertex sets, edge set, cost-to-arrive, and starting node (Sec. 3.4)."""
        self.x_init = x_init
        self.connection_radius = connection_radius

        # V <- {x_init} U SampleFree(n)
        samples = set(self.sample_free(n))
        self.V = {x_init} | samples

        # E <- empty
        self.E = set()

        # Partition V into V_unvisited, V_open, V_closed
        self.V_unvisited = self.V - {x_init}
        self.V_open = {x_init}
        self.V_closed = set()

        # Cost-to-arrive c(x_init) = 0, c(x) = inf for all other x in V
        self.cost_to_arrive = {v: (0.0 if v == x_init else math.inf) for v in self.V}
        self.parent = {x_init: None}

        # Min-heap backing V_open for extracting minimum-cost frontier node
        self._open_heap = [(0.0, x_init)]
        self._near_out_cache = {}
        self._near_in_cache = {}

        # front <- x_init
        self.front = x_init

    def _near_out(self, v: State) -> set[State]:
        """Return (and cache) vertices u in V \\ {v} reachable from v within connection_radius."""
        if v not in self._near_out_cache:
            self._near_out_cache[v] = {
                u
                for u in self.V
                if u != v and self.cost_fn(v, u) <= self.connection_radius
            }
        return self._near_out_cache[v]

    def _near_in(self, v: State) -> set[State]:
        """Return (and cache) vertices u in V \\ {v} that can reach v within connection_radius."""
        if v not in self._near_in_cache:
            self._near_in_cache[v] = {
                u
                for u in self.V
                if u != v and self.cost_fn(u, v) <= self.connection_radius
            }
        return self._near_in_cache[v]

    def _edge_cost(self, y: State, x: State) -> float:
        """Evaluate transition cost from y to x, using parent context if provided."""
        if self.transition_cost is not None:
            return self.transition_cost(self.parent, y, x)
        return self.cost_fn(y, x)

    def reconstruct_path(self, goal_state: State) -> list[State]:
        """Reconstruct path from x_init to goal_state using parent pointers."""
        path: list[State] = []
        curr: Optional[State] = goal_state
        while curr is not None:
            path.append(curr)
            curr = self.parent.get(curr)
        path.reverse()
        return path

    def plan(
        self,
        x_init: State,
        n: int,
        connection_radius: float,
        on_expand: Optional[Callable[[State, list[tuple[State, State]]], None]] = None,
    ) -> Optional[list[State]]:
        """Run FMT* (Sec. 3.4, Algorithm 2) and return a path to the goal or None."""
        self.initialize(x_init, n, connection_radius)

        assert self.front is not None
        while not self.in_goal(self.front):
            v_open_new: set[State] = set()
            new_edges: list[tuple[State, State]] = []
            # Unvisited neighbors reachable from current frontier node
            x_near = self._near_out(self.front) & self.V_unvisited

            # Pop front before pushing v_open_new so _open_heap stays 1-to-1 with V_open
            heapq.heappop(self._open_heap)

            for x in x_near:
                # Candidate parents in the active frontier that can reach x within connection_radius
                y_near = self._near_in(x) & self.V_open
                if not y_near:
                    continue

                # Pick locally optimal parent y_min (lazy: check collision only for y_min)
                y_min = min(
                    y_near,
                    key=lambda y: self.cost_to_arrive[y] + self._edge_cost(y, x),
                )

                if self.is_collision_free(y_min, x):
                    self.E.add((y_min, x))
                    self.parent[x] = y_min
                    v_open_new.add(x)
                    new_edges.append((y_min, x))
                    self.V_unvisited.remove(x)
                    c_x = self.cost_to_arrive[y_min] + self._edge_cost(y_min, x)
                    self.cost_to_arrive[x] = c_x
                    heapq.heappush(self._open_heap, (c_x, x))

            # Advance frontier: add newly reached nodes, close front
            self.V_open.update(v_open_new)
            self.V_open.remove(self.front)
            self.V_closed.add(self.front)

            if on_expand is not None:
                on_expand(self.front, new_edges)

            if not self.V_open:
                return None

            # Select next lowest-cost node in V_open
            self.front = self._open_heap[0][1]

        return self.reconstruct_path(self.front)

