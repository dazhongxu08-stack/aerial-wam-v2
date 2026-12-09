#!/usr/bin/env python3
"""Collect close Town13 depth pairs for the flight window.

Train routes only. A pose within ``--exclude-m`` of a holdout endpoint is
dropped, and the holdout file is never read as a source. The camera starts
on the cruise chord at 201 m. Frames whose flight-window minimum is already
inside 0.3–10 m are kept. A window minimum between 10 and 80 m is approached
to a 2, 4 and 8 m standoff and kept when that lands in the same band.
A few open frames are kept so the far bins do not collapse.

This does not fly the depth head. Walking the camera to the surface the
train chord can already see is the close geometry; a rollout would also
record frames from inside buildings.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np

logger = logging.getLogger("collect_town13_near")

NEAR = (0.3, 10.0)
APPROACH = (10.0, 80.0)
OPEN = (20.0, 150.0)
STANDOFFS = (2.0, 4.0, 8.0)


def _too_close(xy, banned, radius: float) -> bool:
    if banned.size == 0:
        return False
    return bool(np.any(np.hypot(banned[:, 0] - xy[0], banned[:, 1] - xy[1]) < radius))


def _endpoints(path: Path) -> np.ndarray:
    episodes = json.loads(path.read_text())["episodes"]
    pts = [ep["pos"][0][:2] for ep in episodes] + [ep["pos"][-1][:2] for ep in episodes]
    return np.asarray(pts, np.float64)


def _vfov(shape, hfov: float = 90.0) -> float:
    h, w = int(shape[0]), int(shape[1])
    return math.degrees(2.0 * math.atan(math.tan(math.radians(hfov) / 2.0) * (h / float(w))))


def _window_min_and_aim(depth: np.ndarray):
    """Flight-window minimum and the azimuth/elevation of that pixel."""
    from experiments.aerial.rl.env.carla_env import CLEARANCE_HALF_DEG, CLEARANCE_UP_DEG

    d = np.asarray(depth, np.float64)
    h, w = d.shape
    hfov, vfov = 90.0, _vfov(d.shape)
    half, up = CLEARANCE_HALF_DEG, CLEARANCE_UP_DEG
    hw = max(1, int(round(w * half / hfov)))
    down = max(1, int(round(h * half / vfov)))
    hh = max(1, int(round(h * up / vfov)))
    r0, r1 = max(0, h // 2 - hh), min(h, h // 2 + down + 1)
    c0, c1 = max(0, w // 2 - hw), min(w, w // 2 + hw + 1)
    patch = d[r0:r1, c0:c1]
    ok = np.isfinite(patch) & (patch > 0.05)
    if not np.any(ok):
        return float("inf"), 0.0, 0.0
    flat = np.where(ok, patch, np.inf).reshape(-1)
    k = int(np.argmin(flat))
    rr, cc = divmod(k, patch.shape[1])
    row, col = r0 + rr, c0 + cc
    az = (0.5 - (col + 0.5) / w) * hfov
    el = (0.5 - (row + 0.5) / h) * vfov
    return float(patch[rr, cc]), float(az), float(el)


def _move(x, y, yaw, az_deg, el_deg, slant, standoff):
    horiz = float(slant) * math.cos(math.radians(float(el_deg)))
    travel = horiz - float(standoff)
    if travel < 1.0:
        return None
    az = math.radians(float(az_deg))
    fwd, left = travel * math.cos(az), travel * math.sin(az)
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    return float(x + c * fwd - s * left), float(y + s * fwd + c * left)


def collect(root: Path, out_dir: Path, radius_m: float, near_cap: int) -> None:
    import cv2
    import yaml

    from experiments.aerial.rl.train_rl import _build_env

    train = json.loads((root / "experiments/aerial/phase3_unified/annotations/town13_c25_train.json").read_text())
    banned = _endpoints(root / "experiments/aerial/phase3_unified/annotations/town13_c25_holdout.json")
    cfg = yaml.safe_load((root / "configs/carla_town13.yaml").read_text()) or {}
    env = _build_env(cfg.get("env", cfg))
    routes = []
    for ep in train["episodes"]:
        a = np.asarray(ep["pos"][0], np.float64)
        b = np.asarray(ep["pos"][-1], np.float64)
        if _too_close(a[:2], banned, radius_m) or _too_close(b[:2], banned, radius_m):
            continue
        routes.append((ep["route_id"], a, b, (len(routes) % 5) == 4))
    if len(routes) < 8:
        raise SystemExit(f"only {len(routes)} train routes survive the holdout exclusion")
    logger.info("routes %d val %d", len(routes), sum(1 for r in routes if r[3]))

    jpegs, depths, splits, ids, kinds = [], [], [], [], []
    opened = False

    def render(x, y, yaw):
        nonlocal opened
        env._x, env._y, env._z, env._yaw = float(x), float(y), 201.0, float(yaw)
        if not opened:
            env._connect()
            settings = env._world.get_settings()
            if settings.synchronous_mode:
                settings.synchronous_mode = False
                env._world.apply_settings(settings)
            env._world.get_spectator().set_transform(env._transform())
            env._open_cameras()
            opened = True
        else:
            env._place_cameras()
        env._tick()
        env._tick()
        return np.asarray(env._rgb, np.uint8), np.asarray(env._depth, np.float32)

    def keep(rgb, gt, route_id, val, kind):
        if gt.ndim != 2 or float(np.median(gt)) < 0.3:
            return False
        ok, buf = cv2.imencode(".jpg", rgb[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            return False
        jpegs.append(buf.tobytes())
        depths.append(gt.astype(np.float16))
        splits.append(1 if val else 0)
        ids.append(route_id)
        kinds.append(kind)
        return True

    try:
        for route_id, a, b, val in routes:
            route_near = route_open = 0
            bearing = math.atan2(float(b[1] - a[1]), float(b[0] - a[0]))
            for t in np.linspace(0.08, 0.92, 16):
                p = a + float(t) * (b - a)
                if _too_close(p[:2], banned, radius_m):
                    continue
                for offset in (0.0, 0.5, -0.5, 1.0, -1.0):
                    if sum(k == "near" for k in kinds) >= near_cap and not val:
                        continue
                    yaw = bearing + offset
                    rgb, gt = render(p[0], p[1], yaw)
                    wmin, az, el = _window_min_and_aim(gt)
                    if NEAR[0] <= wmin <= NEAR[1]:
                        if keep(rgb, gt, route_id, val, "near"):
                            route_near += 1
                        continue
                    if APPROACH[0] < wmin < APPROACH[1]:
                        for stand in STANDOFFS:
                            moved = _move(p[0], p[1], yaw, az, el, wmin, stand)
                            if moved is None or _too_close(moved, banned, radius_m):
                                continue
                            rgb2, gt2 = render(moved[0], moved[1], yaw)
                            w2, _, _ = _window_min_and_aim(gt2)
                            if NEAR[0] <= w2 <= NEAR[1] and keep(rgb2, gt2, route_id, val, "near"):
                                route_near += 1
                    elif OPEN[0] <= wmin <= OPEN[1] and route_open * 4 < max(route_near, 1):
                        if keep(rgb, gt, route_id, val, "open"):
                            route_open += 1
            logger.info(
                "%s near %d open %d total near %d",
                route_id, route_near, route_open, sum(k == "near" for k in kinds),
            )
    finally:
        for attr in ("_rgb_cam", "_depth_cam"):
            cam = getattr(env, attr, None)
            if cam is not None:
                cam.stop()
                cam.destroy()
                setattr(env, attr, None)

    near = [k == "near" for k in kinds]
    val_near = sum(k == "near" and s == 1 for k, s in zip(kinds, splits))
    train_n = sum(s == 0 for s in splits)
    if train_n < 24 or val_near < 1:
        raise SystemExit(f"pairs too small train {train_n} val_near {val_near}")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "pairs.npz",
        jpeg=np.frombuffer(b"".join(jpegs), dtype=np.uint8),
        jpeg_offsets=np.cumsum([0] + [len(b) for b in jpegs], dtype=np.int64),
        depth=np.stack(depths),
        split=np.asarray(splits, np.uint8),
        route_id=np.asarray(ids),
        kind=np.asarray(kinds),
    )
    meta = {
        "n": len(kinds),
        "near": int(sum(near)),
        "open": int(sum(k == "open" for k in kinds)),
        "val_near": int(val_near),
        "train": int(train_n),
        "val": int(sum(splits)),
        "holdout_excluded_m": radius_m,
    }
    (out_dir / "COLLECT.json").write_text(json.dumps(meta, indent=1))
    logger.info("wrote %s %s", out_dir / "pairs.npz", json.dumps(meta))
    if val_near < 200:
        logger.info("val near frames %d, under the 200 target", val_near)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out-dir", default="artifacts/town13_depth_near_20261202")
    ap.add_argument("--exclude-m", type=float, default=80.0)
    ap.add_argument("--near-cap", type=int, default=4000)
    args = ap.parse_args()
    root = Path(args.root).resolve()
    collect(root, root / args.out_dir, float(args.exclude_m), int(args.near_cap))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
