#!/usr/bin/env python3
"""Town13 routes for the 25 m/s consequence collect.

Starts and goals are road points outside building footprints, with a tall
building within 80 m, so the rollouts happen in the built-up part of Town13.
The chord is 400–700 m at the same 201 m cruise used by the Town13 flights.
Every route is ``split=train`` so the collector accepts it. ``val_route_ids``
are held out when the consequence model is trained.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _buildings(world, carla) -> np.ndarray:
    label = getattr(getattr(carla, "CityObjectLabel", None), "Buildings", None)
    try:
        boxes = world.get_level_bbs(label) if label is not None else world.get_level_bbs()
    except TypeError:
        boxes = world.get_level_bbs()
    rows = []
    for bb in boxes:
        loc, ext = bb.location, bb.extent
        top = float(loc.z) + float(ext.z)
        if float(ext.z) < 8.0 or top < 195.0:
            continue
        rows.append((float(loc.x), float(loc.y), math.hypot(float(ext.x), float(ext.y)), top))
    if not rows:
        raise SystemExit("no tall buildings returned by CARLA")
    return np.asarray(rows, dtype=np.float64)


def _near(buildings: np.ndarray, xy: np.ndarray, pad: float) -> np.ndarray:
    d = np.hypot(buildings[:, 0] - xy[0], buildings[:, 1] - xy[1])
    return (d < buildings[:, 2] + pad) & (d > buildings[:, 2] + 6.0)


def _inside(buildings: np.ndarray, xy: np.ndarray, pad: float = 4.0) -> bool:
    d = np.hypot(buildings[:, 0] - xy[0], buildings[:, 1] - xy[1])
    return bool(np.any(d < buildings[:, 2] + pad))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roads", default="/tmp/town13_roads.npy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--n-val", type=int, default=8)
    ap.add_argument("--cruise-z", type=float, default=201.0)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--prefix", default="town13_c25")
    ap.add_argument("--split", default="train", choices=("train", "holdout"))
    ap.add_argument("--exclude", default="",
                    help="annotation whose start and goal points must stay at least 40 m away")
    args = ap.parse_args()

    import carla

    client = carla.Client(args.host, int(args.port))
    client.set_timeout(30.0)
    world = client.get_world()
    map_name = world.get_map().name
    if "Town13" not in map_name:
        raise SystemExit(f"CARLA map is {map_name}, expected Town13")
    buildings = _buildings(world, carla)
    roads = np.load(args.roads)
    near = np.array([_near(buildings, p[:2], 80.0).any() and not _inside(buildings, p[:2]) for p in roads])
    pool = roads[near]
    print(f"map={map_name} tall_buildings={len(buildings)} road_points={len(roads)} candidates={len(pool)}")
    if len(pool) < 20:
        raise SystemExit("too few road points beside tall buildings")
    rng = np.random.default_rng(int(args.seed))
    order = rng.permutation(len(pool))
    episodes = []
    used = []
    if args.exclude:
        prev = json.loads(Path(args.exclude).read_text(encoding="utf-8"))
        for ep in prev["episodes"]:
            for point in ep["pos"]:
                used.append(np.asarray(point[:2], dtype=np.float64))
    for i in order:
        a = pool[int(i)]
        if any(math.hypot(a[0] - u[0], a[1] - u[1]) < 40.0 for u in used):
            continue
        disp = pool[:, :2] - a[:2]
        dist = np.hypot(disp[:, 0], disp[:, 1])
        ok = np.flatnonzero((dist >= 400.0) & (dist <= 700.0))
        rng.shuffle(ok)
        goal = None
        for j in ok[:80]:
            b = pool[int(j)]
            if _inside(buildings, b[:2]):
                continue
            if any(math.hypot(float(b[0]) - u[0], float(b[1]) - u[1]) < 40.0 for u in used):
                continue
            goal = b
            break
        if goal is None:
            continue
        yaw = math.atan2(float(goal[1] - a[1]), float(goal[0] - a[0]))
        rid = f"{args.prefix}_{len(episodes):02d}"
        chord = float(math.hypot(goal[0] - a[0], goal[1] - a[1]))
        episodes.append({
            "route_id": rid,
            "pos": [
                [round(float(a[0]), 1), round(float(a[1]), 1), float(args.cruise_z)],
                [round(float(goal[0]), 1), round(float(goal[1]), 1), float(args.cruise_z)],
            ],
            "yaw": [yaw, yaw],
            "complexity_meta": {"split": args.split, "map": "Town13", "chord_m": round(chord, 1)},
        })
        used.append(a)
        used.append(goal)
        if len(episodes) >= int(args.n):
            break
    if len(episodes) < int(args.n):
        raise SystemExit(f"only found {len(episodes)} routes, wanted {args.n}")
    val = [episodes[i]["route_id"] for i in range(0, len(episodes), max(1, len(episodes) // int(args.n_val)))][: int(args.n_val)]
    doc = {
        "map": "Town13",
        "where": "Short chords beside tall buildings for a 25 m/s consequence collect. Not the AirSim city set and not the 10 km eval.",
        "cruise_z_m": float(args.cruise_z),
        "fwd_step_m": 5.0,
        "cruise_mps": 25.0,
        "val_route_ids": val,
        "episodes": episodes,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(episodes)} routes val={','.join(val)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
