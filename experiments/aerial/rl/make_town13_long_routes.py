#!/usr/bin/env python3
"""Town13 eval-only routes long enough to reach 100 m/s at 2 g.

Starts and goals are road points outside building footprints with a tall
building within 80 m, at the 201 m cruise, 1.2–2 km apart. Both ends stay at
least ``--min-sep-m`` from every point of the ``--exclude`` annotations. A
route is kept only if its building-box A* path has one stretch of at least
``--open-run-m`` with ``--open-clear-m`` clearance and is no longer than
``--max-detour`` times the chord. Every route is ``split=holdout``.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from experiments.aerial.rl.make_town13_c25_routes import _buildings, _inside, _near
from experiments.aerial.rl.map_speed import BoxMap, load_carla_boxes, plan_path


def open_run_m(box_map: BoxMap, poly: np.ndarray, clear_m: float, step_m: float = 2.0) -> float:
    """Longest stretch of ``poly`` whose clearance stays at or above ``clear_m``."""
    best = cur = 0.0
    for a, b in zip(poly[:-1], poly[1:]):
        n = max(2, int(math.ceil(float(np.hypot(*(b[:2] - a[:2]))) / step_m)))
        pts = a + np.linspace(0.0, 1.0, n, endpoint=False)[:, None] * (b - a)
        ds = float(np.hypot(*(b[:2] - a[:2]))) / n
        for c in box_map.clearance(pts):
            cur = cur + ds if c >= clear_m else 0.0
            best = max(best, cur)
    return best


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roads", default="/tmp/town13_roads.npy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--cruise-z", type=float, default=201.0)
    ap.add_argument("--min-chord-m", type=float, default=1200.0)
    ap.add_argument("--max-chord-m", type=float, default=2000.0)
    ap.add_argument("--min-sep-m", type=float, default=80.0)
    ap.add_argument("--open-run-m", type=float, default=600.0)
    ap.add_argument("--open-clear-m", type=float, default=20.0)
    ap.add_argument("--max-detour", type=float, default=1.6)
    ap.add_argument("--z-margin-m", type=float, default=0.0)
    ap.add_argument("--max-tries", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--prefix", default="town13_long")
    args = ap.parse_args()

    import carla

    client = carla.Client(args.host, int(args.port))
    client.set_timeout(30.0)
    world = client.get_world()
    if "Town13" not in world.get_map().name:
        raise SystemExit(f"CARLA map is {world.get_map().name}, expected Town13")
    buildings = _buildings(world, carla)
    box_map = BoxMap(load_carla_boxes(world), z_margin_m=float(args.z_margin_m))
    roads = np.load(args.roads)
    city = np.array([_near(buildings, p[:2], 80.0).any() and not _inside(buildings, p[:2]) for p in roads])
    pool = roads[city]
    used = []
    for path in args.exclude:
        for ep in json.loads(Path(path).read_text(encoding="utf-8"))["episodes"]:
            used.extend(np.asarray(p[:2], np.float64) for p in ep["pos"])
    used_arr = np.asarray(used, np.float64).reshape(-1, 2)

    def free(xy) -> bool:
        if not len(used_arr):
            return True
        return bool(np.hypot(*(used_arr - np.asarray(xy[:2])[None]).T).min() >= float(args.min_sep_m))

    pool = pool[np.array([free(p) for p in pool], dtype=bool)]
    print(f"city road points away from {len(used_arr)} excluded points: {len(pool)}", flush=True)
    rng = np.random.default_rng(int(args.seed))
    episodes, ends, log = [], [], []
    for attempt in range(int(args.max_tries)):
        if len(episodes) >= int(args.n):
            break
        a = pool[int(rng.integers(len(pool)))]
        dist = np.hypot(pool[:, 0] - a[0], pool[:, 1] - a[1])
        ok = np.flatnonzero((dist >= args.min_chord_m) & (dist <= args.max_chord_m))
        if not len(ok):
            continue
        b = pool[int(rng.choice(ok))]
        if ends and min(math.hypot(*(p[:2] - e[:2])) for p in (a, b) for e in ends) < float(args.min_sep_m):
            continue
        start = np.array([a[0], a[1], args.cruise_z], np.float64)
        goal = np.array([b[0], b[1], args.cruise_z], np.float64)
        t0 = time.time()
        poly = plan_path(box_map, start, goal)
        length = float(np.linalg.norm(np.diff(poly[:, :2], axis=0), axis=1).sum())
        chord = float(np.hypot(*(goal[:2] - start[:2])))
        run = open_run_m(box_map, poly, float(args.open_clear_m))
        # A two-point result is either an open chord or the no-path fallback through buildings.
        planned = len(poly) > 2 or box_map.clearance(np.linspace(start, goal, 200)).min() >= 6.0
        keep = planned and length <= float(args.max_detour) * chord and run >= float(args.open_run_m)
        log.append({"try": attempt, "chord_m": round(chord), "path_m": round(length), "open_run_m": round(run),
                    "verts": len(poly), "keep": bool(keep), "plan_s": round(time.time() - t0, 1)})
        print(json.dumps(log[-1]), flush=True)
        if not keep:
            continue
        rid = f"{args.prefix}_{len(episodes):02d}"
        yaw = math.atan2(float(goal[1] - start[1]), float(goal[0] - start[0]))
        episodes.append({
            "route_id": rid,
            "pos": [[round(float(start[0]), 1), round(float(start[1]), 1), float(args.cruise_z)],
                    [round(float(goal[0]), 1), round(float(goal[1]), 1), float(args.cruise_z)]],
            "yaw": [yaw, yaw],
            "complexity_meta": {"split": "holdout", "map": "Town13", "chord_m": round(chord, 1),
                                "map_path_m": round(length, 1), "open_run_m": round(run, 1)},
        })
        ends.extend([start, goal])
    if len(episodes) < int(args.n):
        raise SystemExit(f"only found {len(episodes)} routes in {args.max_tries} tries, wanted {args.n}")
    doc = {
        "map": "Town13",
        "where": "Eval-only 1.2-2 km city routes with a long open stretch, for 100 m/s at 2 g. Never train on these.",
        "cruise_z_m": float(args.cruise_z),
        "episodes": episodes,
        "search_log": log,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(episodes)} routes -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
