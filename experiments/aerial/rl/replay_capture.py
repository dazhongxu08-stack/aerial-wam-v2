#!/usr/bin/env python3
"""Re-capture 640x360 RGB and camera depth at logged flight poses.

Poses come from traj_*.npz (position per step) and steps_*.json (yaw per step).
The camera has zero pitch and roll in flight, so the same pose gives the same
frame in the static Town13 world. Output uses the pairs.npz layout so the
frame audit and the depth fine-tune can read it.
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/yao/aerial-wam-v2")

logger = logging.getLogger("replay_capture")


def _endpoints(path: Path) -> np.ndarray:
    eps = json.loads(path.read_text())["episodes"]
    pts = []
    for ep in eps:
        pts.append(ep["pos"][0][:2])
        pts.append(ep["pos"][-1][:2])
    return np.asarray(pts, np.float64)


def poses_from_runs(runs, stride: int, select: str):
    out = []
    for run in runs:
        for sp in sorted(glob.glob(str(Path(run) / "steps_*.json"))):
            rid = Path(sp).stem[len("steps_"):]
            tp = Path(run) / f"traj_{rid}.npz"
            if not tp.exists():
                continue
            steps = json.load(open(sp))
            traj = np.load(tp)["traj"]
            for k, r in enumerate(steps):
                if k >= len(traj):
                    break
                if select == "blocked_open":
                    allowed = r.get("cand_allowed") or []
                    g = r.get("gt_fwd_m")
                    fwd_blocked = bool(allowed) and not allowed[0]
                    if g is None or g < 15.0 or not fwd_blocked:
                        continue
                elif k % stride:
                    continue
                out.append({
                    "run": Path(run).name, "route": rid, "step": int(r.get("step", k)),
                    "xyz": [float(v) for v in traj[k]], "yaw": float(r["yaw"]),
                    "gt_fwd_m": r.get("gt_fwd_m"),
                    "all_blocked": bool(r.get("cand_allowed")) and not any(r["cand_allowed"]),
                })
    return out


def poses_from_consequence(data_dir, per_route: int, seed: int):
    """Logged collect poses. ``state`` is [x, y, z, vx, vy, vz, yaw]."""
    by_route = {}
    for ep in sorted(glob.glob(str(Path(data_dir) / "episodes" / "episode_*.npz"))):
        with np.load(ep, allow_pickle=True) as z:
            meta = json.loads(bytes(np.asarray(z["meta"], np.uint8)).decode("utf-8"))
            st = np.asarray(z["state"], np.float64)
        rid = meta["route_id"]
        for k in range(len(st)):
            by_route.setdefault(rid, []).append({
                "run": Path(ep).name, "route": rid, "step": int(k),
                "xyz": [float(v) for v in st[k, :3]], "yaw": float(st[k, 6]),
                "gt_fwd_m": None, "all_blocked": False,
            })
    rng = np.random.default_rng(seed)
    out = []
    for rid in sorted(by_route):
        ps = by_route[rid]
        if len(ps) > per_route:
            ps = [ps[i] for i in sorted(rng.choice(len(ps), per_route, replace=False))]
        out.extend(ps)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="", help="comma-separated flight dirs")
    ap.add_argument("--consequence-dir", default="", help="collect dir with episodes/episode_*.npz")
    ap.add_argument("--per-route", type=int, default=85)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--select", default="stride", choices=["stride", "blocked_open"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val-every", type=int, default=5, help="every Nth route id goes to split 1")
    ap.add_argument("--exclude-m", type=float, default=80.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")

    import cv2
    import yaml

    from experiments.aerial.rl.train_rl import _build_env

    root = Path("/home/yao/aerial-wam-v2")
    runs = [str(root / r) if not r.startswith("/") else r for r in args.runs.split(",") if r]
    if args.consequence_dir:
        cdir = args.consequence_dir if args.consequence_dir.startswith("/") else str(root / args.consequence_dir)
        runs = [cdir]
        poses = poses_from_consequence(cdir, args.per_route, args.seed)
    else:
        poses = poses_from_runs(runs, args.stride, args.select)
    banned = _endpoints(root / "experiments/aerial/phase3_unified/annotations/town13_c25_holdout.json")
    if args.exclude_m > 0:
        keep = []
        for p in poses:
            d = np.hypot(banned[:, 0] - p["xyz"][0], banned[:, 1] - p["xyz"][1])
            if np.any(d < args.exclude_m):
                continue
            keep.append(p)
        logger.info("poses %d, %d after %.0f m holdout-endpoint exclusion", len(poses), len(keep), args.exclude_m)
        poses = keep
    if args.limit > 0 and len(poses) > args.limit:
        rng = np.random.default_rng(args.seed)
        poses = [poses[i] for i in sorted(rng.choice(len(poses), args.limit, replace=False))]
    logger.info("capturing %d poses", len(poses))

    routes = sorted({p["route"] for p in poses})
    val_routes = {r for i, r in enumerate(routes) if args.val_every > 0 and i % args.val_every == args.val_every - 1}

    cfg = yaml.safe_load((root / "configs/carla_town13.yaml").read_text()) or {}
    env = _build_env(cfg.get("env", cfg))
    jpegs, depths, splits, rids, meta = [], [], [], [], []
    opened = False
    try:
        for i, p in enumerate(poses):
            env._x, env._y, env._z = p["xyz"]
            env._yaw = p["yaw"]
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
            gt = np.asarray(env._depth, np.float32)
            rgb = np.asarray(env._rgb, np.uint8)
            if gt.ndim != 2 or rgb.ndim != 3:
                continue
            ok, buf = cv2.imencode(".jpg", rgb[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if not ok:
                continue
            jpegs.append(buf.tobytes())
            depths.append(gt.astype(np.float16))
            splits.append(1 if p["route"] in val_routes else 0)
            rids.append(p["route"])
            meta.append(p)
            if len(depths) % 100 == 0:
                logger.info("kept %d / %d", len(depths), i + 1)
    finally:
        for attr in ("_rgb_cam", "_depth_cam"):
            cam = getattr(env, attr, None)
            if cam is not None:
                cam.stop()
                cam.destroy()
                setattr(env, attr, None)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "pairs.npz",
        jpeg=np.frombuffer(b"".join(jpegs), dtype=np.uint8),
        jpeg_offsets=np.cumsum([0] + [len(b) for b in jpegs], dtype=np.int64),
        depth=np.stack(depths),
        split=np.asarray(splits, np.uint8),
        route_id=np.asarray(rids),
    )
    (out / "POSES.json").write_text(json.dumps({
        "runs": runs, "select": args.select, "stride": args.stride,
        "exclude_m": args.exclude_m,
        "val_routes": sorted(val_routes), "n": len(meta), "poses": meta,
    }, indent=1))
    logger.info("wrote %s n %d train %d val %d", out / "pairs.npz", len(meta), splits.count(0), sum(splits))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
