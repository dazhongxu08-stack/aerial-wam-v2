"""Map speed cap for Town13 flights above 25 m/s.

Building boxes come from CARLA's level bounding boxes. A fast candidate is
flown through the env's capped velocity response for its first steps and then
a full brake. Every point of that path must keep ``clear_m`` from every box,
and wherever a box is closer than ``interior_m`` the speed there must already
be at or below ``interior_mps``. The depth camera keeps the near part of the
same coast; the map covers the rest of the stop.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from experiments.aerial.rl.env.carla_env import response_velocity

INTERIOR_MPS = 25.0


def load_carla_boxes(world) -> np.ndarray:
    """Building boxes as rows (x, y, z, ext_x, ext_y, ext_z, yaw_rad)."""
    import carla

    return np.array([[bb.location.x, bb.location.y, bb.location.z, bb.extent.x, bb.extent.y, bb.extent.z,
                      math.radians(bb.rotation.yaw)]
                     for bb in world.get_level_bbs(carla.CityObjectLabel.Buildings)], np.float64).reshape(-1, 7)


class BoxMap:
    def __init__(self, boxes: np.ndarray, z_margin_m: float = 0.0):
        self.boxes = np.asarray(boxes, np.float64).reshape(-1, 7)
        self.radius = np.hypot(self.boxes[:, 3], self.boxes[:, 4])
        self.z_margin_m = float(z_margin_m)

    def clearance(self, pts: np.ndarray) -> np.ndarray:
        """Horizontal distance from each (x, y, z) point to the nearest box within ``z_margin_m`` of its height.

        Level boxes undercut real roofs (Town13 roofs ~1-2 m above their box tops), so a
        point skimming a box top must still count it.
        """
        pts = np.asarray(pts, np.float64).reshape(-1, 3)
        out = np.full(len(pts), 1e9)
        if not len(pts) or not len(self.boxes):
            return out
        lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
        mid, half = (lo + hi) / 2.0, float(np.hypot(*(hi - lo))) / 2.0
        near = np.hypot(self.boxes[:, 0] - mid[0], self.boxes[:, 1] - mid[1]) - self.radius <= half + 50.0
        b = self.boxes[near]
        if not len(b):
            return out
        dx = pts[:, None, 0] - b[None, :, 0]
        dy = pts[:, None, 1] - b[None, :, 1]
        c, s = np.cos(b[:, 6]), np.sin(b[:, 6])
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        q = np.hypot(np.maximum(np.abs(lx) - b[:, 3], 0.0), np.maximum(np.abs(ly) - b[:, 4], 0.0))
        q[np.abs(pts[:, None, 2] - b[None, :, 2]) > b[None, :, 5] + self.z_margin_m] = 1e9
        return q.min(axis=1)


def stop_path(seq: np.ndarray, state: np.ndarray, dt: float, vel_response: float, max_accel_mps2: float,
              n_steps: int = 2, max_brake_steps: int = 200, sample_m: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    """Points and speeds along ``n_steps`` of ``seq`` and then a full brake, horizontal only."""
    st = np.asarray(state, np.float64)
    p = st[:3].copy()
    v = np.array([st[3], st[4], 0.0])
    yaw = float(st[6])
    pts: List[np.ndarray] = [p.copy()]
    spd: List[float] = [float(np.hypot(v[0], v[1]))]
    for t in range(int(n_steps) + int(max_brake_steps)):
        if t < n_steps:
            dx, dy, dyaw = float(seq[t, 0]), float(seq[t, 1]), float(seq[t, 3])
        else:
            if float(np.hypot(v[0], v[1])) < 0.05:
                break
            dx = dy = dyaw = 0.0
        c, s = math.cos(yaw), math.sin(yaw)
        cmd = ((c * dx - s * dy) / dt, (s * dx + c * dy) / dt, 0.0)
        v = response_velocity(v, cmd, vel_response, dt, max_accel_mps2)
        v[2] = 0.0
        step = v * dt
        n = max(1, int(math.ceil(float(np.linalg.norm(step)) / float(sample_m))))
        sp = float(np.hypot(v[0], v[1]))
        for k in range(1, n + 1):
            pts.append(p + step * (k / n))
            spd.append(sp)
        p = p + step
        yaw += dyaw
    return np.array(pts), np.array(spd)


def goal_speed_cap(d_goal_m: float, approach_m: float, max_accel_mps2: float,
                   floor_mps: float = INTERIOR_MPS) -> float:
    """Highest commanded speed that can still slow to ``floor_mps`` by the approach radius."""
    room = max(0.0, float(d_goal_m) - float(approach_m))
    return math.sqrt(float(floor_mps) ** 2 + 2.0 * float(max_accel_mps2) * room)


def corner_speed_cap(poly: np.ndarray, xy: np.ndarray, max_accel_mps2: float, min_turn_rad: float,
                     floor_mps: float = INTERIOR_MPS) -> float:
    """Highest commanded speed that can still slow to ``floor_mps`` at the next vertex of ``poly`` turning
    by at least ``min_turn_rad``, measured along the path from ``xy``'s projection."""
    poly = np.asarray(poly, np.float64)[:, :2]
    if len(poly) < 3:
        return math.inf
    seg = np.diff(poly, axis=0)
    heading = np.arctan2(seg[:, 1], seg[:, 0])
    turn = np.abs((np.diff(heading) + math.pi) % (2.0 * math.pi) - math.pi)
    s_vert = np.cumsum(np.linalg.norm(seg, axis=1))[:-1]
    s_here = float(path_progress(np.asarray(xy, np.float64).reshape(1, -1), poly, lateral_weight=0.0)[0])
    ahead = (turn >= float(min_turn_rad)) & (s_vert >= s_here - 1e-6)
    if not ahead.any():
        return math.inf
    return goal_speed_cap(float(s_vert[ahead].min()) - s_here, 0.0, max_accel_mps2, floor_mps)


def map_ok(cands: np.ndarray, state: np.ndarray, box_map: BoxMap, dt: float, vel_response: float,
           max_accel_mps2: float, check: Sequence[bool], clear_m: float = 5.0, interior_m: float = 20.0,
           interior_mps: float = INTERIOR_MPS, n_steps: int = 2) -> np.ndarray:
    """True for candidates not in ``check`` and for checked ones whose stop path keeps the map rules."""
    ok = np.ones(len(cands), dtype=bool)
    for i, seq in enumerate(np.asarray(cands, np.float64)):
        if not check[i]:
            continue
        pts, spd = stop_path(seq, state, dt, vel_response, max_accel_mps2, n_steps=n_steps)
        clr = box_map.clearance(pts)
        if (clr < float(clear_m)).any():
            ok[i] = False
        elif ((clr < float(interior_m)) & (spd > float(interior_mps) + 0.5)).any():
            ok[i] = False
    return ok


def fast_candidates(horizon: int, max_dx: float, dt: float, max_accel_mps2: float,
                    base_dx: float = INTERIOR_MPS * 0.2) -> List[tuple]:
    """Straight and shallow-arc candidates above ``base_dx`` m/step up to ``max_dx``.

    An arc's yaw per step is kept within what the acceleration cap can turn the
    velocity by at that speed.
    """
    out: List[tuple] = []
    speeds = [dx for dx in (8.0, 12.0, 16.0, 20.0) if base_dx < dx <= float(max_dx) + 1e-6]
    for dx in speeds:
        turn = float(max_accel_mps2) * dt * dt / dx if max_accel_mps2 > 0 else 0.06
        a = np.zeros((horizon, 4), np.float64)
        a[:, 0] = dx
        out.append((f"hs_{dx:.0f}", a))
        for yaw in (0.03, 0.06):
            if yaw > turn + 1e-9:
                continue
            for sign in (-1.0, 1.0):
                a = np.zeros((horizon, 4), np.float64)
                a[:, 0] = dx
                a[:, 3] = sign * yaw
                out.append((f"hs_{dx:.0f}_{'p' if sign > 0 else 'm'}{yaw:.2f}", a))
    return out


def clearance_grid(box_map: BoxMap, lo: np.ndarray, hi: np.ndarray, z: float, res_m: float,
                   cap_m: float = 60.0, tile: int = 48) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Box clearance at the centre of each ``res_m`` cell in [lo, hi], capped at ``cap_m``."""
    xs = np.arange(float(lo[0]), float(hi[0]) + res_m, res_m)
    ys = np.arange(float(lo[1]), float(hi[1]) + res_m, res_m)
    clr = np.empty((len(xs), len(ys)))
    for i in range(0, len(xs), tile):
        for j in range(0, len(ys), tile):
            gx, gy = np.meshgrid(xs[i:i + tile], ys[j:j + tile], indexing="ij")
            pts = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, float(z))], 1)
            clr[i:i + tile, j:j + tile] = box_map.clearance(pts).reshape(gx.shape)
    return xs, ys, np.minimum(clr, float(cap_m))


def plan_path(box_map: BoxMap, start: np.ndarray, goal: np.ndarray, res_m: float = 4.0, pad_m: float = 250.0,
              block_m: float = 6.0, prefer_m: float = 20.0, weight: float = 3.0) -> np.ndarray:
    """Polyline from ``start`` to ``goal`` at the start height through the box map.

    8-connected A* on a clearance grid. Cells under ``block_m`` are closed
    except the start and goal cells; cells under ``prefer_m`` cost up to
    ``1 + weight`` per metre. The path is then pulled straight wherever every
    point of a chord keeps the clearance (at most ``prefer_m``) of the nearest
    grid-path cell, less one cell and never under ``block_m``.
    Falls back to the straight line when no path exists.
    """
    import heapq

    start = np.asarray(start, np.float64)
    goal = np.asarray(goal, np.float64)
    z = float(start[2])
    lo = np.minimum(start[:2], goal[:2]) - pad_m
    hi = np.maximum(start[:2], goal[:2]) + pad_m
    xs, ys, clr = clearance_grid(box_map, lo, hi, z, res_m)
    nx, ny = clr.shape

    def cell(p):
        return (int(np.clip(round((p[0] - xs[0]) / res_m), 0, nx - 1)),
                int(np.clip(round((p[1] - ys[0]) / res_m), 0, ny - 1)))

    s, g = cell(start), cell(goal)
    pen = 1.0 + float(weight) * np.clip((float(prefer_m) - clr) / float(prefer_m), 0.0, 1.0)
    closed = clr < float(block_m)
    closed[s] = closed[g] = False
    nbr = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    best = {s: 0.0}
    parent = {}
    heap = [(0.0, s)]
    while heap:
        _, c = heapq.heappop(heap)
        if c == g:
            break
        gc = best[c]
        for dx, dy in nbr:
            n = (c[0] + dx, c[1] + dy)
            if not (0 <= n[0] < nx and 0 <= n[1] < ny) or closed[n]:
                continue
            step = res_m * (1.4142135623730951 if dx and dy else 1.0) * 0.5 * (pen[c] + pen[n])
            if gc + step < best.get(n, 1e30):
                best[n] = gc + step
                parent[n] = c
                h = res_m * math.hypot(n[0] - g[0], n[1] - g[1])
                heapq.heappush(heap, (gc + step + h, n))
    if g not in best:
        return np.stack([start, goal])
    cells = [g]
    while cells[-1] != s:
        cells.append(parent[cells[-1]])
    cells.reverse()
    pts = np.array([[xs[i], ys[j]] for i, j in cells])
    keep = np.array([min(float(clr[i, j]), float(prefer_m)) for i, j in cells])

    def chord_ok(a, b):
        n = max(2, int(math.ceil(float(np.hypot(*(pts[b] - pts[a]))) / (res_m / 2.0))) + 1)
        t = np.linspace(0.0, 1.0, n)[:, None]
        seg = pts[a] + t * (pts[b] - pts[a])
        c = box_map.clearance(np.column_stack([seg, np.full(n, z)]))
        near = np.linalg.norm(seg[:, None, :] - pts[None, a:b + 1, :], axis=-1).argmin(axis=1)
        need = np.maximum(keep[a + near] - res_m, float(block_m))
        return bool((np.minimum(c, float(prefer_m)) >= need - 1e-6).all())

    out = [0]
    i = 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not chord_ok(i, j):
            j = (i + j) // 2 if j - i > 8 else j - 1
        out.append(j)
        i = j
    poly = np.column_stack([pts[out], np.full(len(out), z)])
    poly[0] = start
    poly[-1] = goal
    return poly


def path_progress(points: np.ndarray, poly: np.ndarray, lateral_weight: float = 1.0) -> np.ndarray:
    """Arc length of each point's projection on ``poly`` minus its lateral offset."""
    poly = np.asarray(poly, np.float64)[:, :2]
    pts = np.asarray(points, np.float64)[:, :2]
    seg = np.diff(poly, axis=0)
    seglen = np.maximum(np.linalg.norm(seg, axis=1), 1e-9)
    s0 = np.concatenate([[0.0], np.cumsum(seglen)])[:-1]
    rel = pts[:, None, :] - poly[None, :-1, :]
    t = np.clip((rel * seg[None]).sum(-1) / (seglen ** 2)[None], 0.0, 1.0)
    proj = poly[None, :-1, :] + t[..., None] * seg[None]
    dist = np.linalg.norm(pts[:, None, :] - proj, axis=-1)
    k = dist.argmin(axis=1)
    idx = np.arange(len(pts))
    return s0[k] + t[idx, k] * seglen[k] - float(lateral_weight) * dist[idx, k]


def is_fast(cands: np.ndarray, dt: float, interior_mps: float = INTERIOR_MPS) -> np.ndarray:
    c = np.asarray(cands, np.float64)
    return np.hypot(c[:, 0, 0], c[:, 0, 1]) / float(dt) > float(interior_mps) + 1e-6


def fast_ok(cands: np.ndarray, state: np.ndarray, box_map: Optional[BoxMap], dt: float, vel_response: float,
            max_accel_mps2: float, d_goal_m: float, approach_m: float, clear_m: float = 5.0,
            interior_m: float = 20.0, corner_cap_mps: float = math.inf) -> Tuple[np.ndarray, np.ndarray]:
    """(allowed, fast) for one replan.

    Fast candidates need the map and the goal- and corner-speed caps. Once the drone is
    itself above the interior speed, every candidate's stop path needs the map.
    """
    fast = is_fast(cands, dt)
    if box_map is None:
        return ~fast, fast
    speed = float(np.hypot(state[3], state[4]))
    check = fast | (speed > INTERIOR_MPS + 0.5)
    ok = map_ok(cands, state, box_map, dt, vel_response, max_accel_mps2, check,
                clear_m=clear_m, interior_m=interior_m)
    cap = min(goal_speed_cap(d_goal_m, approach_m, max_accel_mps2), float(corner_cap_mps))
    c = np.asarray(cands, np.float64)
    ok &= ~fast | (np.hypot(c[:, 0, 0], c[:, 0, 1]) / float(dt) <= cap + 1e-6)
    return ok, fast
