#!/usr/bin/env python3
"""Collect Town13 rooftop skims for the depth head.

Train routes only. A pose within ``--exclude-m`` of a holdout endpoint is
dropped. From a cruise view that already shows a roof, the camera drops to
2–5 m above that roof and looks forward, which is the skim the brake tube
reads too near. Full-frame near planes are not kept.
"""
from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path

import numpy as np

from experiments.aerial.rl.collect_town13_roof_depth import (
    _endpoints,
    _inside,
    _save,
    _scene,
    _too_close,
)

logger = logging.getLogger("collect_town13_skim")
CRUISE_Z = 201.0
HOVERS = (2.0, 3.5, 5.0)
FORWARDS = (0.0, 10.0, 20.0)


def _roof_z(gt: np.ndarray, cam_z: float = CRUISE_Z):
    """Highest surface in the lower frame, in world z. None when nothing is roof-like."""
    h, w = gt.shape
    vfov = math.degrees(2.0 * math.atan(math.tan(math.radians(90.0) / 2.0) * h / float(w)))
    best = None
    for frac in (0.70, 0.84):
        row = int(frac * h)
        band = gt[max(0, row - 6): row + 6, w // 4: 3 * w // 4]
        fin = np.isfinite(band) & (band > 2.0) & (band < 160.0)
        if int(fin.sum()) < 20:
            continue
        depth = float(np.median(band[fin]))
        el = (0.5 - (row + 0.5) / h) * vfov
        z = cam_z + depth * math.sin(math.radians(el))
        if 120.0 <= z <= 198.0 and (best is None or z > best):
            best = z
    return best


def _near_plane(gt: np.ndarray) -> bool:
    g = np.asarray(gt)[::6, ::6]
    fin = np.isfinite(g) & (g > 0.05)
    if float(fin.mean()) < 0.85:
        return False
    med = float(np.median(g[fin]))
    if med >= 2.5:
        return False
    rel = np.abs(g[fin] - med) / max(med, 0.05)
    return float((rel < 0.2).mean()) > 0.9


def _clear(gt: np.ndarray) -> bool:
    h, w = gt.shape
    center = gt[h // 2 - 8: h // 2 + 8, w // 2 - 8: w // 2 + 8]
    fin = np.isfinite(center)
    return bool(fin.any()) and float(np.min(center[fin])) > 4.0


def collect(root: Path, out_dir: Path, radius_m: float, roof_train: int) -> None:
    import cv2
    import yaml

    from experiments.aerial.rl.train_rl import _build_env

    train = json_episodes(root)
    banned = _endpoints(root / "experiments/aerial/phase3_unified/annotations/town13_c25_holdout.json")
    cfg = yaml.safe_load((root / "configs/carla_town13.yaml").read_text()) or {}
    env = _build_env(cfg.get("env", cfg))
    routes = []
    for ep in train:
        a = np.asarray(ep["pos"][0], np.float64)
        b = np.asarray(ep["pos"][-1], np.float64)
        if _too_close(a[:2], banned, radius_m) or _too_close(b[:2], banned, radius_m):
            continue
        routes.append((ep["route_id"], a, b, (len(routes) % 5) == 4))
    if len(routes) < 8:
        raise SystemExit(f"only {len(routes)} train routes survive the holdout exclusion")
    logger.info("routes %d", len(routes))

    jpegs, depths, splits, ids, kinds = [], [], [], [], []
    opened = False

    def render(x, y, z, yaw):
        nonlocal opened
        env._x, env._y, env._z, env._yaw = float(x), float(y), float(z), float(yaw)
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

    def train_n():
        return sum(k == "roof" and s == 0 for k, s in zip(kinds, splits))

    def keep(rgb, gt, route_id, val):
        if _inside(rgb, gt) or _near_plane(gt) or not _clear(gt):
            return False
        if _scene(rgb, gt) != "roof":
            return False
        ok, buf = cv2.imencode(".jpg", rgb[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            return False
        jpegs.append(buf.tobytes())
        depths.append(gt.astype(np.float16))
        splits.append(1 if val else 0)
        ids.append(route_id)
        kinds.append("roof")
        if len(kinds) % 25 == 0:
            _save(out_dir, jpegs, depths, splits, ids, kinds, radius_m)
        return True

    try:
        for route_id, a, b, val in routes:
            if train_n() >= roof_train:
                break
            route_n = 0
            bearing = math.atan2(float(b[1] - a[1]), float(b[0] - a[0]))
            for t in np.linspace(0.08, 0.92, 8):
                if train_n() >= roof_train or route_n >= 12:
                    break
                p = a + float(t) * (b - a)
                if _too_close(p[:2], banned, radius_m):
                    continue
                found = None
                for offset in (0.0, 0.5, -0.5):
                    yaw = bearing + offset
                    rgb, gt = render(p[0], p[1], CRUISE_Z, yaw)
                    roof_z = _roof_z(gt)
                    if roof_z is not None and (found is None or roof_z > found[0]):
                        found = (roof_z, yaw)
                if found is None:
                    continue
                roof_z, yaw = found
                for hover in HOVERS:
                    z = roof_z + hover
                    if z < 150.0 or z > CRUISE_Z:
                        continue
                    for dist in FORWARDS:
                        if train_n() >= roof_train or route_n >= 12:
                            break
                        x = float(p[0]) + dist * math.cos(yaw)
                        y = float(p[1]) + dist * math.sin(yaw)
                        if _too_close((x, y), banned, radius_m):
                            continue
                        rgb2, gt2 = render(x, y, z, yaw)
                        if keep(rgb2, gt2, route_id, val):
                            route_n += 1
            logger.info("%s route_roof %d train_roof %d", route_id, route_n, train_n())
    finally:
        for attr in ("_rgb_cam", "_depth_cam"):
            cam = getattr(env, attr, None)
            if cam is not None:
                cam.stop()
                cam.destroy()
                setattr(env, attr, None)
    if not kinds:
        raise SystemExit("no skim frames kept")
    _save(out_dir, jpegs, depths, splits, ids, kinds, radius_m)


def json_episodes(root: Path):
    import json
    return json.loads(
        (root / "experiments/aerial/phase3_unified/annotations/town13_c25_train.json").read_text()
    )["episodes"]


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out-dir", default="artifacts/town13_depth_skim_20261208")
    ap.add_argument("--exclude-m", type=float, default=80.0)
    ap.add_argument("--roof-train", type=int, default=100)
    args = ap.parse_args()
    root = Path(args.root).resolve()
    collect(root, root / args.out_dir, float(args.exclude_m), int(args.roof_train))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
