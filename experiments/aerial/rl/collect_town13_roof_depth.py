#!/usr/bin/env python3
"""Collect Town13 roof-edge and dark-facade depth pairs.

Train routes only. A pose within ``--exclude-m`` of a holdout endpoint is
dropped, and the holdout file is never a source. The camera stays level at
the cruise height. Frames are kept when the flight window is still 8–45 m
out and the picture is a roof edge or a dark facade. The camera is not
walked in to the 2 m standoff: that pass is what turned these views into
close facades and into glass interiors.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np

logger = logging.getLogger("collect_town13_roof")

STANDOFFS = (36.0, 22.0, 14.0)
YAWS = (0.0, 0.5, -0.5, 1.0, -1.0)


def _too_close(xy, banned, radius: float) -> bool:
    if banned.size == 0:
        return False
    return bool(np.any(np.hypot(banned[:, 0] - xy[0], banned[:, 1] - xy[1]) < radius))


def _endpoints(path: Path) -> np.ndarray:
    episodes = json.loads(path.read_text())["episodes"]
    pts = [ep["pos"][0][:2] for ep in episodes] + [ep["pos"][-1][:2] for ep in episodes]
    return np.asarray(pts, np.float64)


def _window_min_and_aim(depth: np.ndarray):
    from experiments.aerial.rl.env.carla_env import CLEARANCE_HALF_DEG, CLEARANCE_UP_DEG

    d = np.asarray(depth, np.float64)
    h, w = d.shape
    hfov = 90.0
    vfov = math.degrees(2.0 * math.atan(math.tan(math.radians(hfov) / 2.0) * (h / float(w))))
    hw = max(1, int(round(w * CLEARANCE_HALF_DEG / hfov)))
    down = max(1, int(round(h * CLEARANCE_HALF_DEG / vfov)))
    up = max(1, int(round(h * CLEARANCE_UP_DEG / vfov)))
    r0, r1 = max(0, h // 2 - up), min(h, h // 2 + down + 1)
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


def _inside(rgb: np.ndarray, gt: np.ndarray) -> bool:
    """Sky-colored pixels sitting on a near surface: the camera is in glass."""
    if rgb.shape[:2] != gt.shape:
        return False
    a = rgb.astype(np.int16)
    sky = (a[..., 2] > a[..., 0] + 25) & (a[..., 2] > 150)
    frac = float(sky.mean())
    if frac <= 0.05:
        return False
    near = np.isfinite(gt[sky]) & (gt[sky] < 60.0)
    return float(near.mean()) > 0.8


def _scene(rgb: np.ndarray, gt: np.ndarray) -> str:
    from experiments.aerial.rl.finetune_town13_depth import _window

    h = gt.shape[0]
    rs, cs = _window(gt.shape)
    win = gt[rs, cs]
    fin = np.isfinite(win) & (win > 0.3)
    wmin = float(win[fin].min()) if fin.any() else 1e9
    a = rgb.astype(np.int16)
    sky = (a[..., 2] > a[..., 0] + 25) & (a[..., 2] > 150)
    sky_frac = float(sky.mean())
    sky_near = float((np.isfinite(gt[sky]) & (gt[sky] < 60)).mean()) if sky_frac > 0.02 else 0.0
    close_frac = float(((win < 12) & fin).sum() / max(int(fin.sum()), 1))

    def med(x):
        m = np.isfinite(x) & (x > 0.3)
        return float(np.median(x[m])) if m.any() else 1e9

    top, bot = med(gt[: h // 4]), med(gt[3 * h // 4 :])
    lum = rgb[rs, cs].astype(np.float32).mean(-1)
    band = fin & (win >= 15) & (win < 70)
    band_frac = float(band.mean())
    dark = float(np.median(lum[band])) if band_frac > 0.2 else 255.0
    if sky_frac > 0.05 and sky_near > 0.8:
        return "inside"
    if wmin < 12 and close_frac > 0.15:
        return "close"
    if bot < 25 and top > 80 and 8 <= wmin <= 45:
        return "roof"
    if band_frac > 0.25 and dark < 80 and wmin >= 12:
        return "dark"
    if sky_frac > 0.12 and wmin >= 30:
        return "open"
    if wmin >= 40:
        return "far"
    return "mid"


def _save(out_dir: Path, jpegs, depths, splits, ids, kinds, radius_m: float) -> None:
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
    train = [(k, s) for k, s in zip(kinds, splits) if s == 0]
    meta = {
        "n": len(kinds),
        "train": len(train),
        "val": int(sum(splits)),
        "roof_train": sum(k == "roof" for k, _ in train),
        "dark_train": sum(k == "dark" for k, _ in train),
        "roof": int(sum(k == "roof" for k in kinds)),
        "dark": int(sum(k == "dark" for k in kinds)),
        "holdout_excluded_m": radius_m,
    }
    (out_dir / "COLLECT.json").write_text(json.dumps(meta, indent=1))
    logger.info("saved %s", json.dumps(meta))


def collect(root: Path, out_dir: Path, radius_m: float, roof_train: int, dark_train: int,
            standoffs=STANDOFFS, want=("roof", "dark"), min_window_m: float = 0.0) -> None:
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
    logger.info("routes %d", len(routes))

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

    def counts():
        train_rows = [(k, s) for k, s in zip(kinds, splits) if s == 0]
        return sum(k == "roof" for k, _ in train_rows), sum(k == "dark" for k, _ in train_rows)

    def done():
        roof_n, dark_n = counts()
        roof_ok = roof_n >= roof_train if "roof" in want else True
        dark_ok = dark_n >= dark_train if "dark" in want else True
        return roof_ok and dark_ok

    def route_full():
        if "roof" in want and route_roof >= 40:
            return True
        return "dark" in want and "roof" not in want and route_dark >= 30

    def accept(rgb, gt, route_id, val, label, wmin):
        if label not in want:
            return False
        if min_window_m > 0.0 and wmin < min_window_m:
            return False
        return keep(rgb, gt, route_id, val, label)

    def keep(rgb, gt, route_id, val, kind):
        if gt.ndim != 2 or float(np.median(gt)) < 0.3 or _inside(rgb, gt):
            return False
        ok, buf = cv2.imencode(".jpg", rgb[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            return False
        jpegs.append(buf.tobytes())
        depths.append(gt.astype(np.float16))
        splits.append(1 if val else 0)
        ids.append(route_id)
        kinds.append(kind)
        if len(kinds) % 25 == 0:
            _save(out_dir, jpegs, depths, splits, ids, kinds, radius_m)
        return True

    try:
        for route_id, a, b, val in routes:
            if done():
                break
            route_roof = route_dark = 0
            bearing = math.atan2(float(b[1] - a[1]), float(b[0] - a[0]))
            for t in np.linspace(0.08, 0.92, 10):
                if done() or route_full():
                    break
                p = a + float(t) * (b - a)
                if _too_close(p[:2], banned, radius_m):
                    continue
                best = None
                for offset in YAWS:
                    yaw = bearing + offset
                    rgb, gt = render(p[0], p[1], yaw)
                    wmin, az, el = _window_min_and_aim(gt)
                    label = _scene(rgb, gt)
                    if accept(rgb, gt, route_id, val, label, wmin):
                        route_roof += label == "roof"
                        route_dark += label == "dark"
                    if 10.0 < wmin < 100.0 and (best is None or wmin < best[0]):
                        best = (wmin, az, el, yaw)
                if best is None:
                    continue
                wmin, az, el, yaw = best
                for stand in standoffs:
                    if done() or route_full():
                        break
                    moved = _move(p[0], p[1], yaw, az, el, wmin, stand)
                    if moved is None or _too_close(moved, banned, radius_m):
                        continue
                    rgb2, gt2 = render(moved[0], moved[1], yaw)
                    if _inside(rgb2, gt2):
                        break
                    w2, _, _ = _window_min_and_aim(gt2)
                    if w2 < 8.0:
                        break
                    label = _scene(rgb2, gt2)
                    if accept(rgb2, gt2, route_id, val, label, w2):
                        route_roof += label == "roof"
                        route_dark += label == "dark"
            roof_n, dark_n = counts()
            logger.info(
                "%s route_roof %d route_dark %d train_roof %d train_dark %d",
                route_id, route_roof, route_dark, roof_n, dark_n,
            )
    finally:
        for attr in ("_rgb_cam", "_depth_cam"):
            cam = getattr(env, attr, None)
            if cam is not None:
                cam.stop()
                cam.destroy()
                setattr(env, attr, None)
    if not kinds:
        raise SystemExit("no roof or dark frames kept")
    _save(out_dir, jpegs, depths, splits, ids, kinds, radius_m)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out-dir", default="artifacts/town13_depth_roof_20261207")
    ap.add_argument("--exclude-m", type=float, default=80.0)
    ap.add_argument("--roof-train", type=int, default=300)
    ap.add_argument("--dark-train", type=int, default=80)
    ap.add_argument("--standoffs", default="36,22,14",
                    help="metres to stop short of the aimed surface; never the 2 m walk-in")
    ap.add_argument("--kinds", default="roof,dark")
    ap.add_argument("--min-window-m", type=float, default=0.0,
                    help="keep only views whose forward window is at least this far")
    args = ap.parse_args()
    stands = tuple(float(s) for s in args.standoffs.split(",") if s.strip())
    if not stands or min(stands) < 8.0:
        raise SystemExit("standoffs stay at 8 m or farther")
    want = tuple(s.strip() for s in args.kinds.split(",") if s.strip())
    if not want or any(k not in ("roof", "dark") for k in want):
        raise SystemExit("kinds are roof and dark")
    root = Path(args.root).resolve()
    collect(
        root, root / args.out_dir, float(args.exclude_m),
        int(args.roof_train), int(args.dark_train), stands, want, float(args.min_window_m),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
