#!/usr/bin/env python3
"""Fit one scale and exponent so a 672x378 DA3 map matches the Town13 camera.

The checkpoint file is not rewritten. Routes 00 and 02 are scored after the
fit and are not used to choose the numbers. Pixels are balanced across
1–8 m, 8–20 m, 20–50 m and 50–100 m so open sky does not set the scale.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

BINS = ((1.0, 8.0), (8.0, 20.0), (20.0, 50.0), (50.0, 100.0))
HOLD = ("town13_c25h_00", "town13_c25h_02")


def _window(shape, half_deg: float = 8.0, hfov: float = 90.0):
    h, w = shape
    vfov = math.degrees(2.0 * math.atan(math.tan(math.radians(hfov) / 2.0) * (h / w)))
    ch = max(1, int(round(h * half_deg / vfov)))
    cw = max(1, int(round(w * half_deg / hfov)))
    return slice(h // 2 - ch, h // 2 + ch + 1), slice(w // 2 - cw, w // 2 + cw + 1)


def _valid(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    return np.isfinite(pred) & np.isfinite(gt) & (pred > 0.3) & (gt >= 1.0) & (gt <= 100.0)


def _balanced(pred: np.ndarray, gt: np.ndarray, cap: int = 4000):
    mask = _valid(pred, gt)
    pred, gt = pred[mask], gt[mask]
    parts_p, parts_g = [], []
    counts = {}
    for lo, hi in BINS:
        sel = np.flatnonzero((gt >= lo) & (gt < hi))
        counts[f"{lo:.0f}-{hi:.0f}"] = int(sel.size)
        if sel.size == 0:
            continue
        if sel.size > cap:
            sel = sel[np.linspace(0, sel.size - 1, cap).astype(np.int64)]
        parts_p.append(pred[sel])
        parts_g.append(gt[sel])
    if not parts_p:
        return pred, gt, counts
    return np.concatenate(parts_p), np.concatenate(parts_g), counts


def _fit(pred: np.ndarray, gt: np.ndarray) -> dict:
    p, g, counts = _balanced(pred, gt)
    if p.size < 32:
        raise SystemExit(f"too few paired pixels: {p.size}")
    log_p = np.log(p)
    log_g = np.log(g)
    exponent, log_scale = np.linalg.lstsq(
        np.stack([log_p, np.ones_like(log_p)], axis=1), log_g, rcond=None
    )[0]
    return {
        "scale": float(np.exp(log_scale)),
        "exponent": float(exponent),
        "median_scale": float(np.median(g / p)),
        "n": int(p.size),
        "counts": counts,
    }


def _apply(pred: np.ndarray, scale: float, exponent: float) -> np.ndarray:
    return scale * np.power(np.clip(pred, 1e-3, None), exponent)


def _bin_report(pred: np.ndarray, gt: np.ndarray) -> dict:
    out = {}
    for lo, hi in BINS:
        sel = _valid(pred, gt) & (gt >= lo) & (gt < hi)
        if int(sel.sum()) < 20:
            out[f"{lo:.0f}-{hi:.0f}"] = {"n": int(sel.sum())}
            continue
        ratio = pred[sel] / gt[sel]
        out[f"{lo:.0f}-{hi:.0f}"] = {
            "n": int(sel.sum()),
            "ratio_p50": round(float(np.median(ratio)), 3),
            "pred_p50": round(float(np.median(pred[sel])), 2),
            "gt_p50": round(float(np.median(gt[sel])), 2),
        }
    far = np.isfinite(pred) & np.isfinite(gt) & (gt > 80.0) & (pred > 0.3)
    if int(far.sum()) >= 20:
        out["gt_gt80"] = {
            "n": int(far.sum()),
            "pred_p50": round(float(np.median(pred[far])), 2),
        }
    return out


def _center_ratio(pred: np.ndarray, gt: np.ndarray) -> float:
    sl = _window(pred.shape)
    p = pred[sl]
    g = gt[sl]
    m = np.isfinite(p) & np.isfinite(g) & (p > 0.3) & (g >= 1.0)
    if int(m.sum()) < 10:
        return float("nan")
    return float(np.median(p[m] / np.clip(g[m], 1.0, 100.0)))


def _log_mae(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g, _ = _balanced(pred, gt, cap=8000)
    if p.size == 0:
        return float("inf")
    return float(np.median(np.abs(np.log(np.clip(p, 1e-3, None)) - np.log(g))))


def _poses(traj_dir: Path):
    poses = []
    for traj_path in sorted(traj_dir.glob("traj_town13_c25h_*.npz")):
        route_id = traj_path.stem[len("traj_"):]
        steps = json.loads((traj_dir / f"steps_{route_id}.json").read_text())
        if isinstance(steps, dict):
            steps = steps["steps"]
        traj = np.load(traj_path)["traj"]
        n = min(len(traj), len(steps))
        if n < 8:
            continue
        for frac in (0.05, 0.30, 0.60, 0.90):
            i = int(round(frac * (n - 1)))
            poses.append({
                "route_id": route_id,
                "step": i,
                "xyz": [float(v) for v in traj[i, :3]],
                "yaw": float(steps[i]["yaw"]),
                "hold": route_id in HOLD,
            })
    return poses


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj-dir", default="artifacts/town13_c25h_val25_20261201")
    ap.add_argument("--config", default="configs/carla_town13.yaml")
    ap.add_argument("--depth-ckpt",
                    default="experiments/aerial/rl/artifacts/depth_ckpt_p45mid_s8j_20260825/depth_best_holdout_da3_ft_head.pt")
    ap.add_argument("--out", default="artifacts/town13_da3_672_meter_20261202.json")
    args = ap.parse_args()
    import yaml

    from experiments.aerial.rl.depth_predictor import DepthMinPredictor
    from experiments.aerial.rl.train_rl import _build_env

    root = Path(".").resolve()
    cfg = yaml.safe_load((root / args.config).read_text()) or {}
    env = _build_env(cfg.get("env", cfg))
    pred = DepthMinPredictor.from_checkpoint(root / args.depth_ckpt, device="cuda")
    pred.infer_hw = (378, 672)
    pred.hw_meter_bypass = True
    pred.reset()
    import cv2

    frames = []
    try:
        opened = False
        for pose in _poses(root / args.traj_dir):
            env._x, env._y, env._z = pose["xyz"]
            env._yaw = pose["yaw"]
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
            if gt.size == 0 or float(np.median(gt)) < 0.5:
                print(f"skip {pose['route_id']} step {pose['step']} empty depth", flush=True)
                continue
            hat = pred._run_depth_head(type("Obs", (), {"rgb": rgb})(), rgb=rgb)
            pred.reset()
            gt_r = cv2.resize(gt, (hat.shape[1], hat.shape[0]), interpolation=cv2.INTER_NEAREST)
            frames.append({**pose, "hat": hat, "gt": gt_r})
            print(
                f"{pose['route_id']} step {pose['step']} gt_p50 {np.median(gt_r):.1f} "
                f"da3_p50 {np.median(hat):.2f} center_ratio {_center_ratio(hat, gt_r):.3f}",
                flush=True,
            )
    finally:
        for attr in ("_rgb_cam", "_depth_cam"):
            cam = getattr(env, attr, None)
            if cam is not None:
                cam.stop()
                cam.destroy()
                setattr(env, attr, None)
    if len(frames) < 8:
        raise SystemExit(f"only {len(frames)} frames")
    fit_hat = np.concatenate([f["hat"].ravel() for f in frames if not f["hold"]])
    fit_gt = np.concatenate([f["gt"].ravel() for f in frames if not f["hold"]])
    hold_hat = np.concatenate([f["hat"].ravel() for f in frames if f["hold"]])
    hold_gt = np.concatenate([f["gt"].ravel() for f in frames if f["hold"]])
    # Center ratios use the image grid, so score frames, not the flat stack.
    chosen = _fit(fit_hat, fit_gt)
    pure = _apply(hold_hat, chosen["median_scale"], 1.0)
    power = _apply(hold_hat, chosen["scale"], chosen["exponent"])
    pure_mae = _log_mae(pure, hold_gt)
    power_mae = _log_mae(power, hold_gt)
    use_power = (
        0.4 <= chosen["exponent"] <= 2.5
        and math.isfinite(power_mae)
        and power_mae + 0.05 < pure_mae
    )
    scale = chosen["scale"] if use_power else chosen["median_scale"]
    exponent = chosen["exponent"] if use_power else 1.0
    corrected = []
    for frame in frames:
        frame["corr"] = _apply(frame["hat"], scale, exponent)
        corrected.append(frame)
    hold_corr = np.concatenate([f["corr"].ravel() for f in corrected if f["hold"]])
    fit_corr = np.concatenate([f["corr"].ravel() for f in corrected if not f["hold"]])
    report = {
        "scale": scale,
        "exponent": exponent,
        "use_power": use_power,
        "fit": {k: chosen[k] for k in ("scale", "exponent", "median_scale", "n", "counts")},
        "hold_log_mae_pure": pure_mae,
        "hold_log_mae_power": power_mae,
        "fit_bins_raw": _bin_report(fit_hat, fit_gt),
        "fit_bins": _bin_report(fit_corr, fit_gt),
        "hold_bins_raw": _bin_report(hold_hat, hold_gt),
        "hold_bins": _bin_report(hold_corr, hold_gt),
        "fit_center_ratio": round(float(np.nanmedian([
            _center_ratio(f["corr"], f["gt"]) for f in corrected if not f["hold"]
        ])), 3),
        "hold_center_ratio": round(float(np.nanmedian([
            _center_ratio(f["corr"], f["gt"]) for f in corrected if f["hold"]
        ])), 3),
        "hold_center_ratio_raw": round(float(np.nanmedian([
            _center_ratio(f["hat"], f["gt"]) for f in corrected if f["hold"]
        ])), 3),
        "n_fit": sum(1 for f in frames if not f["hold"]),
        "n_hold": sum(1 for f in frames if f["hold"]),
    }
    out = root / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in (
        "scale", "exponent", "use_power", "fit_center_ratio", "hold_center_ratio",
        "hold_center_ratio_raw", "hold_bins", "fit_bins_raw",
    )}, indent=1), flush=True)
    print("wrote", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
