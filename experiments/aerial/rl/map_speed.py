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


def load_carla_boxes(world, labels: Sequence[str] = ("Buildings",), min_top_m: float = -math.inf) -> np.ndarray:
    """Level boxes of ``labels`` as rows (x, y, z, ext_x, ext_y, ext_z, yaw_rad).

    Boxes topping out under ``min_top_m`` are left out. Trees and poles reach the
    Town13 cruise height and are not buildings, so a surface-model map lists
    them too. Terrain boxes span whole tiles and are never useful here.
    """
    import carla

    rows = []
    for name in labels:
        for bb in world.get_level_bbs(getattr(carla.CityObjectLabel, name)):
            if bb.location.z + bb.extent.z >= float(min_top_m):
                rows.append([bb.location.x, bb.location.y, bb.location.z, bb.extent.x, bb.extent.y, bb.extent.z,
                             math.radians(bb.rotation.yaw)])
    return np.array(rows, np.float64).reshape(-1, 7)


def perturb_boxes(boxes: np.ndarray, seed: int, xy_sigma_m: float = 0.0, shift_m: float = 0.0,
                  top_under_m: float = 0.0, drop_frac: float = 0.0) -> np.ndarray:
    """A prior map with the errors a real one would have; the world is unchanged.

    ``xy_sigma_m`` jitters each box centre, ``shift_m`` moves the whole map one way
    (registration error), ``top_under_m`` lowers each roof by up to that much with the
    bottom fixed, and ``drop_frac`` leaves buildings out of the map.
    """
    rng = np.random.default_rng(int(seed))
    b = np.array(boxes, np.float64).reshape(-1, 7)
    if xy_sigma_m > 0.0:
        b[:, :2] += rng.normal(0.0, float(xy_sigma_m), size=(len(b), 2))
    if shift_m > 0.0:
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        b[:, :2] += float(shift_m) * np.array([math.cos(ang), math.sin(ang)])
    if top_under_m > 0.0:
        cut = np.minimum(rng.uniform(0.0, float(top_under_m), size=len(b)), 2.0 * b[:, 5])
        b[:, 5] -= cut / 2.0
        b[:, 2] -= cut / 2.0
    if drop_frac > 0.0:
        b = b[rng.uniform(size=len(b)) >= float(drop_frac)]
    return b


def _column_centers(extent: float, pitch: float) -> np.ndarray:
    """Centres of ``pitch``-wide cells covering [-extent, extent], one cell when it already fits."""
    extent, pitch = float(extent), float(pitch)
    if extent <= pitch / 2.0:
        return np.array([0.0])
    xs = np.arange(-extent + pitch / 2.0, extent, pitch)
    if not len(xs) or float(xs[-1]) + pitch / 2.0 < extent - 1e-6:
        xs = np.append(xs, extent - pitch / 2.0)
    return xs


def slice_vegetation_boxes(boxes: np.ndarray, z_m: float, half_m: float, pitch_m: float, min_span_m: float,
                           occupied) -> Tuple[np.ndarray, dict]:
    """Replace wide vegetation boxes with the cruise-slab columns ``occupied`` confirms.

    A box narrower than ``min_span_m`` stays whole, so a thin trunk is never
    erased by the grid. A wider box keeps a ``pitch_m`` cell wherever a
    vertical sample inside the slab hits, and loses cells that miss. Buildings
    are not inputs. If every sample misses, the original boxes that reach the
    slab are returned unchanged: a raycast that cannot see vegetation must not
    open those corridors.
    """
    boxes = np.asarray(boxes, np.float64).reshape(-1, 7)
    z_m = float(z_m)
    half_m = max(float(half_m), 0.5)
    pitch_m = float(pitch_m)
    reach = (boxes[:, 2] + boxes[:, 5] >= z_m - half_m) & (boxes[:, 2] - boxes[:, 5] <= z_m + half_m)
    span = 2.0 * np.maximum(boxes[:, 3], boxes[:, 4])
    thin = reach & (span <= float(min_span_m))
    fat = reach & (span > float(min_span_m))
    stats = {"in": int(len(boxes)), "below": int((~reach).sum()), "thin": int(thin.sum()),
             "fat": int(fat.sum()), "columns": 0, "fallback": False}
    if pitch_m <= 0.0 or not fat.any():
        return boxes[reach], stats
    xy = []
    for b in boxes[fat]:
        lx, ly = np.meshgrid(_column_centers(b[3], pitch_m), _column_centers(b[4], pitch_m), indexing="ij")
        c, s = math.cos(float(b[6])), math.sin(float(b[6]))
        xy.append(np.column_stack([b[0] + c * lx.ravel() - s * ly.ravel(),
                                   b[1] + s * lx.ravel() + c * ly.ravel()]))
    xy = np.vstack(xy)
    hit = np.asarray(occupied(xy), dtype=bool).reshape(-1)
    if hit.shape != (len(xy),):
        raise ValueError(f"occupied returned {hit.shape} for {len(xy)} samples")
    if not hit.any():
        stats["fallback"] = True
        return boxes[reach], stats
    cells = np.zeros((int(hit.sum()), 7), np.float64)
    cells[:, :2] = xy[hit]
    cells[:, 2] = z_m
    cells[:, 3] = cells[:, 4] = pitch_m / 2.0
    cells[:, 5] = half_m
    stats["columns"] = int(len(cells))
    parts = [boxes[thin], cells]
    return np.vstack([p for p in parts if len(p)]), stats


def carla_slab_occupied(world, z_m: float, half_m: float, log=None):
    """True where a vertical CARLA ray through the cruise slab hits something.

    A failed ray counts as a hit, so a broken query keeps the column.
    """
    import carla

    z_m, half_m = float(z_m), max(float(half_m), 0.5)

    def occupied(xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        out = np.zeros(len(xy), dtype=bool)
        for i, (x, y) in enumerate(xy):
            if log is not None and i and i % 20000 == 0:
                log("vegetation slice ray %d/%d hits %d", i, len(xy), int(out[:i].sum()))
            try:
                hits = world.cast_ray(
                    carla.Location(x=float(x), y=float(y), z=z_m + half_m),
                    carla.Location(x=float(x), y=float(y), z=z_m - half_m))
            except Exception:
                out[i] = True
                continue
            out[i] = bool(hits)
        return out

    return occupied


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


class SeenMap:
    """Prior map plus cells where depth saw a surface the prior does not explain."""

    def __init__(self, prior: BoxMap, cell_m: float = 4.0, max_range_m: float = 40.0, explain_m: float = 3.0,
                 band_m: float = 10.0, min_hits: int = 3, max_points: int = 1500, min_frames: int = 2):
        self.prior = prior
        self.max_points = int(max_points)
        self.min_frames = int(min_frames)
        self._frames: dict = {}
        self.cell_m = float(cell_m)
        self.max_range_m = float(max_range_m)
        self.explain_m = float(explain_m)
        self.band_m = float(band_m)
        self.min_hits = int(min_hits)
        self.cells: set = set()
        self.map = prior

    def add(self, points: np.ndarray, state: np.ndarray) -> List[tuple]:
        """Add cells from camera ``points`` (forward, right, up) seen at ``state``; returns the new cells.

        A cell needs ``min_hits`` points in each of ``min_frames`` calls, so a
        one-frame depth error does not wall off a street.
        """
        pts = np.asarray(points, np.float64).reshape(-1, 3)
        pts = pts[(pts[:, 0] <= self.max_range_m) & (np.abs(pts[:, 2]) <= self.band_m)]
        if not len(pts):
            return []
        if len(pts) > self.max_points:
            pts = pts[:: int(math.ceil(len(pts) / self.max_points))]
        st = np.asarray(state, np.float64)
        c, s = math.cos(float(st[6])), math.sin(float(st[6]))
        world = np.column_stack([st[0] + c * pts[:, 0] - s * pts[:, 1], st[1] + s * pts[:, 0] + c * pts[:, 1],
                                 st[2] + pts[:, 2]])
        world = world[self.prior.clearance(world) > self.explain_m]
        if not len(world):
            return []
        keys, counts = np.unique(np.floor(world[:, :2] / self.cell_m).astype(np.int64), axis=0, return_counts=True)
        new = []
        for k, n in zip(keys, counts):
            key = (int(k[0]), int(k[1]))
            if n < self.min_hits or key in self.cells:
                continue
            self._frames[key] = self._frames.get(key, 0) + 1
            if self._frames[key] >= self.min_frames:
                new.append(key)
        if new:
            self.cells.update(new)
            self.map = BoxMap(np.vstack([self.prior.boxes, self.cell_boxes(self.cells, float(st[2]))]),
                              z_margin_m=self.prior.z_margin_m)
        return new

    def cell_boxes(self, cells, z: float) -> np.ndarray:
        h = self.cell_m / 2.0
        return np.array([[(i + 0.5) * self.cell_m, (j + 0.5) * self.cell_m, z, h, h, self.band_m, 0.0]
                         for i, j in cells], np.float64).reshape(-1, 7)


def path_blocked(poly: np.ndarray, cell_map: BoxMap, s_from: float, ahead_m: float, block_m: float,
                 step_m: float = 2.0) -> bool:
    """True if ``poly`` between arc length ``s_from`` and ``s_from + ahead_m`` passes within ``block_m`` of a box."""
    poly = np.asarray(poly, np.float64)
    seg = np.diff(poly, axis=0)
    seglen = np.linalg.norm(seg[:, :2], axis=1)
    s0 = np.concatenate([[0.0], np.cumsum(seglen)])
    s = np.arange(float(s_from), min(float(s0[-1]), float(s_from) + float(ahead_m)), float(step_m))
    if not len(s) or not len(cell_map.boxes):
        return False
    i = np.clip(np.searchsorted(s0, s, side="right") - 1, 0, len(seg) - 1)
    t = (s - s0[i]) / np.maximum(seglen[i], 1e-9)
    pts = poly[i] + t[:, None] * seg[i]
    return bool((cell_map.clearance(pts) < float(block_m)).any())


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
              block_m: float = 6.0, prefer_m: float = 20.0, weight: float = 3.0,
              end_free_m: float = 12.0, relax: Sequence[float] = (1.0, 2.0 / 3.0, 0.5),
              straight_fallback: bool = True) -> Optional[np.ndarray]:
    """Polyline from ``start`` to ``goal`` at the start height through the box map.

    8-connected A* on a clearance grid. Cells under ``block_m`` are closed
    except within ``end_free_m`` of the start and goal, which trees can ring
    closer than ``block_m``; cells under ``prefer_m`` cost up to
    ``1 + weight`` per metre. Without a path, ``block_m`` is scaled down by
    each ``relax`` factor in turn. The path is then pulled straight wherever
    every point of a chord keeps the clearance (at most ``prefer_m``) of the
    nearest grid-path cell, less one cell and never under the block distance.
    Without any path, returns the straight line, or None if not ``straight_fallback``.
    """
    start = np.asarray(start, np.float64)
    goal = np.asarray(goal, np.float64)
    z = float(start[2])
    lo = np.minimum(start[:2], goal[:2]) - pad_m
    hi = np.maximum(start[:2], goal[:2]) + pad_m
    grid = clearance_grid(box_map, lo, hi, z, res_m)
    for k in relax:
        poly = _plan_on_grid(box_map, grid, start, goal, res_m, block_m * float(k), prefer_m, weight, end_free_m)
        if poly is not None:
            return poly
    return np.stack([start, goal]) if straight_fallback else None


def _plan_on_grid(box_map: BoxMap, grid, start: np.ndarray, goal: np.ndarray, res_m: float, block_m: float,
                  prefer_m: float, weight: float, end_free_m: float) -> Optional[np.ndarray]:
    import heapq

    z = float(start[2])
    xs, ys, clr = grid
    nx, ny = clr.shape

    def cell(p):
        return (int(np.clip(round((p[0] - xs[0]) / res_m), 0, nx - 1)),
                int(np.clip(round((p[1] - ys[0]) / res_m), 0, ny - 1)))

    s, g = cell(start), cell(goal)
    pen = 1.0 + float(weight) * np.clip((float(prefer_m) - clr) / float(prefer_m), 0.0, 1.0)
    closed = clr < float(block_m)
    gi, gj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    for e in (s, g):
        closed[np.hypot(gi - e[0], gj - e[1]) * res_m <= float(end_free_m)] = False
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
        return None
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
        need = np.minimum(np.maximum(keep[a + near] - res_m, float(block_m)), keep[a + near])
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
