from __future__ import annotations

import argparse
import itertools
import math
import time
from dataclasses import dataclass
from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from FMT import Vector
from driveSim import (
    CallableObstacle,
    ConstantVelocityObstacle,
    RoadBounds,
    ScenarioSpec,
    StaticObstacle,
)

TreeSnapshot = tuple[list[tuple[Vector, Vector]], set[Vector], set[Vector], Vector]


def _interpolate_path(path: list[Vector], t: float) -> tuple[float, float, float, float]:
    """Linearly interpolate (x, y, vx, vy) along a space-time path at time t."""
    if len(path) < 2:
        return path[0][0], path[0][1], 0.0, 0.0
    if t <= path[0][2]:
        dt = path[1][2] - path[0][2]
        vx = (path[1][0] - path[0][0]) / dt if dt > 0 else 0.0
        vy = (path[1][1] - path[0][1]) / dt if dt > 0 else 0.0
        return path[0][0], path[0][1], vx, vy
    if t >= path[-1][2]:
        dt = path[-1][2] - path[-2][2]
        vx = (path[-1][0] - path[-2][0]) / dt if dt > 0 else 0.0
        vy = (path[-1][1] - path[-2][1]) / dt if dt > 0 else 0.0
        return path[-1][0], path[-1][1], vx, vy
    for a, b in zip(path, path[1:]):
        if a[2] <= t <= b[2]:
            dt = b[2] - a[2]
            alpha = (t - a[2]) / dt if dt > 0 else 0.0
            vx = (b[0] - a[0]) / dt if dt > 0 else 0.0
            vy = (b[1] - a[1]) / dt if dt > 0 else 0.0
            return (
                a[0] + alpha * (b[0] - a[0]),
                a[1] + alpha * (b[1] - a[1]),
                vx,
                vy,
            )
    return path[-1][0], path[-1][1], 0.0, 0.0


def _obstacle_position(obs: object, t: float) -> Optional[tuple[float, float, float]]:
    """Return (x, y, radius) for supported obstacle types at time t."""
    if isinstance(obs, StaticObstacle):
        return (obs.x, obs.y, obs.radius)
    if isinstance(obs, ConstantVelocityObstacle):
        ox, oy = obs.position_at(t)
        return (ox, oy, obs.radius)
    if isinstance(obs, CallableObstacle):
        ox, oy = obs.trajectory(t)
        return (ox, oy, obs.radius)
    return None


def _set_3d_offsets(scatter: object, states: set[Vector]) -> None:
    if states:
        xs = [s[0] for s in states]
        ys = [s[1] for s in states]
        zs = [s[2] for s in states]
    else:
        xs, ys, zs = [], [], []
    scatter._offsets3d = (xs, ys, zs)  # type: ignore[attr-defined]


def _draw_drivable_fallback(ax: object, road: RoadBounds, grid_n: int = 80) -> None:
    """Shade non-drivable regions on a coarse grid when no custom draw_road is provided."""
    if road.drivable_fn is None:
        return
    xs = [
        road.x_bounds[0] + (i / (grid_n - 1)) * (road.x_bounds[1] - road.x_bounds[0])
        for i in range(grid_n)
    ]
    ys = [
        road.y_bounds[0] + (j / (grid_n - 1)) * (road.y_bounds[1] - road.y_bounds[0])
        for j in range(grid_n)
    ]
    mask = [[0.0 if road.is_drivable(x, y) else 1.0 for x in xs] for y in ys]
    ax.imshow(
        mask,
        extent=(road.x_bounds[0], road.x_bounds[1], road.y_bounds[0], road.y_bounds[1]),
        origin="lower",
        cmap="Greys",
        alpha=0.25,
        vmin=0.0,
        vmax=1.0,
        zorder=0,
    )


_PATH_COLORS = ("#10b981", "#a855f7", "#06b6d4", "#f97316", "#ec4899")


@dataclass
class PlanTrace:
    """Recorded FMT* planning run (data only, independent of matplotlib)."""

    vertices: set[Vector]
    snapshots: list[TreeSnapshot]
    paths: list[list[Vector]]
    solve_ms: float
    total_nodes: int
    final_visited: int

    @property
    def path(self) -> Optional[list[Vector]]:
        return self.paths[0] if self.paths else None

    @classmethod
    def run(
        cls,
        spec: ScenarioSpec,
        max_tree_frames: int = 50,
        n_braids: Optional[int] = None,
    ) -> PlanTrace:
        history: list[tuple[Vector, list[tuple[Vector, Vector]]]] = []
        planner = spec.scenario.build_planner()
        target_braids = spec.n_braids if n_braids is None else n_braids
        t_start = time.perf_counter()
        result = planner.plan(
            x_init=spec.x_init,
            n=spec.n_samples,
            connection_radius=spec.connection_radius,
            on_expand=lambda front, new_edges: history.append((front, new_edges)),
            n_braids=target_braids,
            max_winding=spec.max_winding,
            cost_bound=spec.cost_bound,
        )
        solve_ms = (time.perf_counter() - t_start) * 1000.0
        if target_braids == 1:
            paths = [result] if result is not None else []  # type: ignore[list-item]
        else:
            paths = list(result)  # type: ignore[arg-type]
        snapshots = cls._build_snapshots(spec.x_init, history, max_tree_frames)
        return cls(
            vertices=set(planner.V),
            snapshots=snapshots,
            paths=paths,
            solve_ms=solve_ms,
            total_nodes=len(planner.V),
            final_visited=len(planner.V_closed),
        )

    @staticmethod
    def _build_snapshots(
        x_init: Vector,
        history: list[tuple[Vector, list[tuple[Vector, Vector]]]],
        max_frames: int,
    ) -> list[TreeSnapshot]:
        if not history:
            return [([], {x_init}, set(), x_init)]

        step_size = max(1, math.ceil(len(history) / max_frames))
        snapshots: list[TreeSnapshot] = []
        edges: list[tuple[Vector, Vector]] = []
        v_open: set[Vector] = {x_init}
        v_closed: set[Vector] = set()

        for idx, (front, new_edges) in enumerate(history):
            edges.extend(new_edges)
            for _, child in new_edges:
                v_open.add(child)
            v_open.discard(front)
            v_closed.add(front)

            if (idx + 1) % step_size == 0 or idx == len(history) - 1:
                snapshots.append((list(edges), set(v_open), set(v_closed), front))
        return snapshots


class ScenarioAnimator:
    """Matplotlib slideshow animator for a ScenarioSpec and its PlanTrace."""

    def __init__(
        self, spec: ScenarioSpec, trace: PlanTrace, interval_ms: int = 100
    ) -> None:
        self.spec = spec
        self.trace = trace
        self.interval_ms = interval_ms
        self.n_tree = len(trace.snapshots)
        self.n_hold = 10 if trace.path else 5
        self.n_play = 50 if trace.path else 0
        self.n_play_pause = 10 if trace.path else 0
        self._paused = False
        self.quit_requested = False

        self.fig = plt.figure(figsize=(11, 8.5))
        gs = self.fig.add_gridspec(2, 1, height_ratios=[1.5, 1.0])
        self.ax_tree = self.fig.add_subplot(gs[0], projection="3d")
        self.ax_road = self.fig.add_subplot(gs[1])
        self.fig.suptitle(
            f"FMT* 3D Space-Time: {spec.name} (Space: Pause, Enter: Next, q: Quit)",
            y=0.98,
            fontsize=12,
        )
        self.tree_title = self.fig.text(
            0.5, 0.94, "", ha="center", va="top", fontsize=10
        )

        x0, y0, t0 = spec.x_init
        self._init_seg = [[(x0, y0, t0), (x0, y0, t0)]]
        self._init_tree_panel()
        self._init_road_panel()

    def _init_tree_panel(self) -> None:
        road = self.spec.scenario.road
        pad = self.spec.scenario.ego.radius
        self.ax_tree.set_xlim(*road.x_bounds)
        self.ax_tree.set_ylim(road.y_bounds[0] - pad, road.y_bounds[1] + pad)
        self.ax_tree.set_zlim(0.0, road.t_max)
        self.ax_tree.set_xlabel("x (m)")
        self.ax_tree.set_ylabel("y (m)")
        self.ax_tree.set_zlabel("t (s)")
        self.ax_tree.view_init(elev=22, azim=-60)

        if self.trace.vertices:
            self.ax_tree.scatter(
                [s[0] for s in self.trace.vertices],
                [s[1] for s in self.trace.vertices],
                [s[2] for s in self.trace.vertices],
                s=6,
                c="#cccccc",
                alpha=0.45,
                label="Samples V",
            )

        self.tree_lines = Line3DCollection(
            self._init_seg, colors="#3b82f6", linewidths=0.9, alpha=0.65
        )
        self.ax_tree.add_collection3d(self.tree_lines)
        self.closed_scatter = self.ax_tree.scatter([], [], [], s=16, c="#1d4ed8", label="V_closed")
        self.open_scatter = self.ax_tree.scatter([], [], [], s=22, c="#f59e0b", label="V_open")
        self.front_scatter = self.ax_tree.scatter([], [], [], s=70, c="#ef4444", marker="*", label="Current front")
        self.path_lines: list[object] = []
        num_lines = max(1, len(self.trace.paths))
        for i in range(num_lines):
            color = _PATH_COLORS[i % len(_PATH_COLORS)]
            label = "Optimal Path" if i == 0 else f"Braid {i + 1}"
            (line,) = self.ax_tree.plot([], [], [], color=color, linewidth=2.8 if i == 0 else 2.0, label=label)
            self.path_lines.append(line)
        self.ax_tree.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 0.98),
            ncol=5,
            fontsize=8,
            frameon=True,
        )

    def _init_road_panel(self) -> None:
        scenario = self.spec.scenario
        road = scenario.road
        pad = scenario.ego.radius
        self.ax_road.set_xlim(*road.x_bounds)
        self.ax_road.set_ylim(road.y_bounds[0] - pad, road.y_bounds[1] + pad)
        self.ax_road.set_xlabel("x (m)")
        self.ax_road.set_ylabel("y (m)")
        self.ax_road.set_aspect("equal", adjustable="box")

        if self.spec.draw_road is not None:
            self.spec.draw_road(self.ax_road)
        else:
            _draw_drivable_fallback(self.ax_road, road)

        for i, p in enumerate(self.trace.paths):
            color = _PATH_COLORS[i % len(_PATH_COLORS)]
            self.ax_road.plot(
                [s[0] for s in p],
                [s[1] for s in p],
                ":",
                color=color,
                linewidth=1.6 if i == 0 else 1.2,
                alpha=0.95 if i == 0 else 0.75,
            )

        x0, y0, _ = self.spec.x_init
        self.ego_patches: list[Circle] = []
        num_egos = max(1, len(self.trace.paths))
        for i in range(num_egos):
            color = _PATH_COLORS[i % len(_PATH_COLORS)]
            label = "Ego (Optimal)" if i == 0 else f"Ego (Braid {i + 1})"
            patch = Circle(
                (x0, y0),
                scenario.ego.radius,
                color=color,
                alpha=0.95 if i == 0 else 0.7,
                label=label,
                zorder=5 if i == 0 else 4,
            )
            self.ax_road.add_patch(patch)
            self.ego_patches.append(patch)

        self.obs_patches: list[tuple[object, Circle]] = []
        for obs in scenario.obstacles:
            pos = _obstacle_position(obs, 0.0)
            if pos is not None:
                patch = Circle((pos[0], pos[1]), pos[2], color="#dc2626", alpha=0.8, zorder=4)
                self.ax_road.add_patch(patch)
                self.obs_patches.append((obs, patch))

        self.road_title = self.ax_road.set_title("")

    def update(self, frame: int) -> list[object]:
        path = self.trace.path
        if frame < self.n_tree:
            edges, v_open, v_closed, front = self.trace.snapshots[frame]
            segs = (
                [[(a[0], a[1], a[2]), (b[0], b[1], b[2])] for a, b in edges]
                if edges
                else self._init_seg
            )
            self.tree_lines.set_segments(segs)
            _set_3d_offsets(self.closed_scatter, v_closed)
            _set_3d_offsets(self.open_scatter, v_open)
            _set_3d_offsets(self.front_scatter, {front})
            for line in self.path_lines:
                line.set_data_3d([], [], [])
            t_cur = 0.0
            visited = len(v_closed)
            self.road_title.set_text(f"Expanding FMT* tree (step {frame + 1}/{self.n_tree})")
        elif frame < self.n_tree + self.n_hold:
            if frame == self.n_tree:
                edges, _, _, _ = self.trace.snapshots[-1]
                self.tree_lines.set_segments(
                    [[(a[0], a[1], a[2]), (b[0], b[1], b[2])] for a, b in edges]
                )
                for line, p in zip(self.path_lines, self.trace.paths):
                    line.set_data_3d(
                        [s[0] for s in p], [s[1] for s in p], [s[2] for s in p]
                    )
            t_cur = 0.0
            visited = self.trace.final_visited
            self.road_title.set_text(
                f"{len(self.trace.paths)} braid path(s) found! Starting playback..."
                if self.trace.paths
                else "No path found."
            )
        else:
            if self.trace.paths:
                cycle = self.n_play + self.n_play_pause
                play_idx = min(
                    (frame - (self.n_tree + self.n_hold)) % cycle,
                    self.n_play - 1,
                )
                t_max_path = max(p[-1][2] for p in self.trace.paths)
                t_cur = (play_idx / max(1, self.n_play - 1)) * t_max_path
            else:
                t_cur = 0.0
            visited = self.trace.final_visited

        total = self.trace.total_nodes
        pct = (100.0 * visited / total) if total else 0.0
        self.tree_title.set_text(
            f"Nodes: {total} | Visited: {visited}/{total} ({pct:.1f}%) "
            f"| Time to find path: {self.trace.solve_ms:.1f} ms"
        )

        x0, y0, _ = self.spec.x_init
        ex, ey, vx, vy = _interpolate_path(path, t_cur) if path else (x0, y0, 0.0, 0.0)
        if frame >= self.n_tree + self.n_hold and path:
            speed = math.hypot(vx, vy)
            self.road_title.set_text(
                f"Playback (t = {t_cur:.2f}s)  |  Ego v = {speed:.2f} m/s "
                f"(vx = {vx:.2f}, vy = {vy:+.2f})"
            )

        if self.trace.paths:
            for patch, p in zip(self.ego_patches, self.trace.paths):
                px, py, _, _ = _interpolate_path(p, t_cur)
                patch.center = (px, py)
        else:
            self.ego_patches[0].center = (x0, y0)
        for obs, patch in self.obs_patches:
            pos = _obstacle_position(obs, t_cur)
            if pos is not None:
                patch.center = (pos[0], pos[1])

        return [
            self.tree_lines,
            self.closed_scatter,
            self.open_scatter,
            self.front_scatter,
            *self.path_lines,
            *self.ego_patches,
            self.tree_title,
            self.road_title,
        ]

    def build_animation(self) -> FuncAnimation:
        anim = FuncAnimation(
            self.fig,
            self.update,
            frames=itertools.count(),
            interval=self.interval_ms,
            cache_frame_data=False,
            blit=False,
        )

        def on_key(event: object) -> None:
            key = getattr(event, "key", None)
            if key == " ":
                if self._paused:
                    anim.resume()
                else:
                    anim.pause()
                self._paused = not self._paused
            elif key in ("enter", "return", "n", "right"):
                plt.close(self.fig)
            elif key == "q":
                self.quit_requested = True
                plt.close(self.fig)

        self.fig.canvas.mpl_connect("key_press_event", on_key)
        self.fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))
        return anim


def visualize_scenario(
    spec: ScenarioSpec, interval_ms: int = 100, n_braids: Optional[int] = None
) -> bool:
    """Run FMT* on `spec`, show visualizer, and return False if user pressed 'q' to quit."""
    trace = PlanTrace.run(spec, n_braids=n_braids)
    animator = ScenarioAnimator(spec, trace, interval_ms=interval_ms)
    _anim = animator.build_animation()
    plt.show()
    return not animator.quit_requested


if __name__ == "__main__":
    from highwayScenario import create_highway_lane_change_scenario
    from intersectionScenario import create_intersection_scenario

    parser = argparse.ArgumentParser(description="Visualize FMT* driving scenarios.")
    parser.add_argument(
        "--scenario",
        choices=("highway", "intersection"),
        default="intersection",
        help="Which scenario to visualize (default: intersection).",
    )
    args = parser.parse_args()
    spec = (
        create_highway_lane_change_scenario()
        if args.scenario == "highway"
        else create_intersection_scenario()
    )
    visualize_scenario(spec)
