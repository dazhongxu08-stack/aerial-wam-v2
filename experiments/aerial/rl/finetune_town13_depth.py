#!/usr/bin/env python3
"""Fine-tune the DA3 decoder on Town13 camera depth at 672x378.

The DINOv2 encoder stays frozen. A new checkpoint directory is written. The
224 head, the first Town13 head, the window-min head, and the near head are
not rewritten. This pass starts from the first Town13 head.

Close-range pixels in the flight window still cost four times as much when
the prediction is farther than the camera. Pixels at 20 m and beyond use a
symmetric log loss of the same weight, and pixels at 10 m and beyond are
anchored to the init head so a global shrink cannot buy the close-range
term. A checkpoint is eligible only when every distance-bin median ratio
stays inside [0.8, 1.25]. Among eligible evals, the lowest 0.3–10 m
flight-window p90 is kept. Every eval step is saved. Holdout endpoints stay
out of the pairs.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np

logger = logging.getLogger("finetune_town13_depth")

HW = (378, 672)  # height, width; both multiples of 14
BINS = ((1.0, 8.0), (8.0, 20.0), (20.0, 50.0), (50.0, 120.0))
SCALE_LO = 0.8
SCALE_HI = 1.25
FROZEN_DIRS = {
    "depth_ckpt_p45mid_s8j_20260825",
    "depth_ckpt_town13_672_20261202",
    "depth_ckpt_town13_672min_20261202",
    "depth_ckpt_town13_672near_20261202",
    "depth_ckpt_town13_672anchor_20261202",
    "depth_ckpt_town13_672clean_20261202",
    "depth_ckpt_town13_672long_20261203",
}
# Extra replay pairs train like flight frames. Only flight and replay are gated.
TRAIN_AS_FLIGHT = ("flight", "dagger", "replay")


def _window(shape, half_deg: float = 8.0, up_deg: float = 25.0, hfov: float = 90.0):
    """Flight window: ±half_deg in azimuth and down, up_deg upward."""
    h, w = int(shape[0]), int(shape[1])
    vfov = math.degrees(2.0 * math.atan(math.tan(math.radians(hfov) / 2.0) * (h / float(w))))
    down = max(1, int(round(h * half_deg / vfov)))
    up = max(1, int(round(h * up_deg / vfov)))
    cw = max(1, int(round(w * half_deg / hfov)))
    return slice(max(0, h // 2 - up), min(h, h // 2 + down + 1)), slice(max(0, w // 2 - cw), min(w, w // 2 + cw + 1))


def _endpoints(path: Path) -> np.ndarray:
    episodes = json.loads(path.read_text())["episodes"]
    pts = []
    for ep in episodes:
        pts.append(ep["pos"][0][:2])
        pts.append(ep["pos"][-1][:2])
    return np.asarray(pts, np.float64)


def _too_close(xy, banned, radius: float) -> bool:
    if banned.size == 0:
        return False
    d = np.hypot(banned[:, 0] - xy[0], banned[:, 1] - xy[1])
    return bool(np.any(d < radius))


def collect_pairs(root: Path, out_dir: Path, radius_m: float) -> None:
    import cv2
    import yaml

    from experiments.aerial.rl.train_rl import _build_env

    train = json.loads((root / "experiments/aerial/phase3_unified/annotations/town13_c25_train.json").read_text())
    banned = _endpoints(root / "experiments/aerial/phase3_unified/annotations/town13_c25_holdout.json")
    cfg = yaml.safe_load((root / "configs/carla_town13.yaml").read_text()) or {}
    env = _build_env(cfg.get("env", cfg))
    poses = []
    kept_routes = []
    for ep in train["episodes"]:
        a = np.asarray(ep["pos"][0], np.float64)
        b = np.asarray(ep["pos"][-1], np.float64)
        if _too_close(a[:2], banned, radius_m) or _too_close(b[:2], banned, radius_m):
            continue
        kept_routes.append(ep["route_id"])
        bearing = math.atan2(float(b[1] - a[1]), float(b[0] - a[0]))
        for t in (0.25, 0.60):
            p = a + t * (b - a)
            p[2] = 201.0
            if _too_close(p[:2], banned, radius_m):
                continue
            for offset in (0.0, 0.9, -0.9):
                poses.append({
                    "route_id": ep["route_id"],
                    "xyz": [float(p[0]), float(p[1]), float(p[2])],
                    "yaw": bearing + offset,
                    "val": (len(kept_routes) - 1) % 5 == 4,
                })
    if len(poses) < 40:
        raise SystemExit(f"only {len(poses)} poses after the holdout exclusion")
    logger.info("poses %d routes %d", len(poses), len(kept_routes))
    jpegs, depths, splits, routes = [], [], [], []
    opened = False
    try:
        for i, pose in enumerate(poses):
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
            if gt.ndim != 2 or float(np.median(gt)) < 1.0:
                continue
            rs, cs = _window(gt.shape)
            center = gt[rs, cs]
            if float(np.median(center)) < 1.5:
                continue
            ok, buf = cv2.imencode(".jpg", rgb[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if not ok:
                continue
            jpegs.append(buf.tobytes())
            depths.append(gt.astype(np.float16))
            splits.append(1 if pose["val"] else 0)
            routes.append(pose["route_id"])
            if len(depths) % 20 == 0:
                logger.info("kept %d / %d", len(depths), i + 1)
    finally:
        for attr in ("_rgb_cam", "_depth_cam"):
            cam = getattr(env, attr, None)
            if cam is not None:
                cam.stop()
                cam.destroy()
                setattr(env, attr, None)
    if sum(1 for s in splits if s == 0) < 24 or sum(splits) < 8:
        raise SystemExit(f"pairs too small train {splits.count(0)} val {sum(splits)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "pairs.npz",
        jpeg=np.frombuffer(b"".join(jpegs), dtype=np.uint8),
        jpeg_offsets=np.cumsum([0] + [len(b) for b in jpegs], dtype=np.int64),
        depth=np.stack(depths),
        split=np.asarray(splits, np.uint8),
        route_id=np.asarray(routes),
    )
    logger.info("wrote %s train %d val %d", out_dir / "pairs.npz", splits.count(0), sum(splits))


class _Arrays(dict):
    """Pairs held in memory. Indexing a compressed ``NpzFile`` inflates the whole array."""

    @property
    def files(self):
        return list(self.keys())


def _wall_window_stats(pred, gt):
    """Forward-window pixels whose camera depth is in [8, 40).

    Returns the prediction/camera ratios, how many of those pixels read at
    60 m or more, and the pixel count. No such pixels returns None, 0, 0.
    """
    rs, cs = _window(np.asarray(gt).shape)
    gs = np.asarray(gt, np.float32)[rs, cs]
    ps = np.asarray(pred, np.float32)[rs, cs]
    sel = np.isfinite(gs) & np.isfinite(ps) & (gs >= 8.0) & (gs < 40.0) & (ps > 0.05)
    n = int(sel.sum())
    if n == 0:
        return None, 0, 0
    return ps[sel] / gs[sel], int((ps[sel] >= 60.0).sum()), n


def _load_pairs(path: Path, extra=()):
    """``extra`` items are paths, or ``(path, kind)`` for flight, dagger, or replay."""
    sets = [(path, None)]
    for item in extra:
        if isinstance(item, tuple):
            kind = item[1]
            sets.append((Path(item[0]), None if kind is None else str(kind)))
        else:
            sets.append((Path(item), "flight"))
    raws, offs, depths, splits, kinds, routes = [], [], [], [], [], []
    base = 0
    for p, forced in sets:
        with np.load(p, allow_pickle=True) as f:
            files = set(f.files)
            off = np.asarray(f["jpeg_offsets"], np.int64)
            n = len(off) - 1
            raws.append(np.asarray(f["jpeg"]))
            offs.append(off[:-1] + base)
            base += int(off[-1])
            depths.append(np.asarray(f["depth"]))
            splits.append(np.asarray(f["split"])[:n])
            if forced is not None:
                kinds.append(np.asarray([forced] * n))
            elif "kind" in files:
                kinds.append(np.asarray(f["kind"])[:n].astype(str))
            else:
                kinds.append(None)
            routes.append(np.asarray(f["route_id"])[:n].astype(str) if "route_id" in files else np.asarray(["?"] * n))
    z = _Arrays({
        "jpeg": np.concatenate(raws),
        "jpeg_offsets": np.concatenate(offs + [np.asarray([base], np.int64)]),
        "depth": np.concatenate(depths),
        "split": np.concatenate(splits),
        "route_id": np.concatenate(routes),
    })
    if any(k is not None for k in kinds):
        z["kind"] = np.concatenate([k if k is not None else np.asarray(["other"] * len(s))
                                    for k, s in zip(kinds, splits)])
    n = len(z["jpeg_offsets"]) - 1
    train = np.flatnonzero(z["split"][:n] == 0)
    val = np.flatnonzero(z["split"][:n] == 1)
    return z, train, val


def _decode(z, ids, hw):
    import cv2

    raw = z["jpeg"]
    off = z["jpeg_offsets"]
    h, w = hw
    rgbs, gts = [], []
    for i in ids:
        bgr = cv2.imdecode(np.asarray(raw[int(off[i]):int(off[i + 1])], np.uint8), cv2.IMREAD_COLOR)
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        gt = cv2.resize(np.asarray(z["depth"][i], np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        rgbs.append(rgb)
        gts.append(gt)
    return np.stack(rgbs), np.stack(gts)


def _bin_report(pred, gt) -> dict:
    pred = np.asarray(pred, np.float32).reshape(-1)
    gt = np.asarray(gt, np.float32).reshape(-1)
    out = {}
    for lo, hi in BINS:
        sel = (gt >= lo) & (gt < hi) & (pred > 0.05)
        if int(sel.sum()) < 50:
            continue
        ratio = pred[sel] / gt[sel]
        out[f"{lo:.0f}-{hi:.0f}"] = {
            "n": int(sel.sum()),
            "pred_p50": round(float(np.median(pred[sel])), 2),
            "gt_p50": round(float(np.median(gt[sel])), 2),
            "ratio_p50": round(float(np.median(ratio)), 3),
        }
    return out


def _window_min_report(pred, gt) -> dict:
    """One minimum per frame, inside the same ±8° box the flight window uses."""
    pred = np.asarray(pred, np.float32)
    gt = np.asarray(gt, np.float32)
    if pred.ndim == 2:
        pred = pred[None]
        gt = gt[None]
    rs, cs = _window(pred.shape[-2:])
    p = pred[:, rs, cs].reshape(pred.shape[0], -1)
    g = gt[:, rs, cs].reshape(gt.shape[0], -1)
    valid = np.isfinite(g) & (g >= 0.3) & np.isfinite(p) & (p > 0.05)
    pmins, gmins = [], []
    for i in range(pred.shape[0]):
        if not np.any(valid[i]):
            continue
        pmins.append(float(p[i, valid[i]].min()))
        gmins.append(float(g[i, valid[i]].min()))
    out = {}
    if not pmins:
        return out
    pmins_a = np.asarray(pmins, np.float64)
    gmins_a = np.asarray(gmins, np.float64)
    ratios = pmins_a / np.maximum(gmins_a, 1e-3)
    for lo, hi in BINS:
        sel = (gmins_a >= lo) & (gmins_a < hi)
        if int(sel.sum()) < 1:
            continue
        out[f"{lo:.0f}-{hi:.0f}"] = {
            "n": int(sel.sum()),
            "pred_p50": round(float(np.median(pmins_a[sel])), 2),
            "gt_p50": round(float(np.median(gmins_a[sel])), 2),
            "ratio_p50": round(float(np.median(ratios[sel])), 3),
            "ratio_p90": round(float(np.percentile(ratios[sel], 90)), 3),
        }
    close = (gmins_a >= 0.3) & (gmins_a < 10.0)
    if int(close.sum()) >= 1:
        out["0.3-10"] = {
            "n": int(close.sum()),
            "pred_p50": round(float(np.median(pmins_a[close])), 2),
            "gt_p50": round(float(np.median(gmins_a[close])), 2),
            "ratio_p50": round(float(np.median(ratios[close])), 3),
            "ratio_p90": round(float(np.percentile(ratios[close], 90)), 3),
        }
    return out


def _close_p90(report: dict):
    band = report.get("window_min", {}).get("0.3-10", {})
    near = band.get("ratio_p90")
    if near is None:
        near = report.get("window_min", {}).get("1-8", {}).get("ratio_p50")
    if near is None:
        return None
    return float(near)


def _scale_ok(report: dict) -> bool:
    """Every distance-bin median ratio has to stay inside the scale band."""
    for lo, hi in BINS:
        ratio = report.get(f"{lo:.0f}-{hi:.0f}", {}).get("ratio_p50")
        if ratio is None or not (SCALE_LO <= float(ratio) <= SCALE_HI):
            return False
    return True


def _score(report: dict) -> float:
    """Lower is better. A bin median outside [SCALE_LO, SCALE_HI] is rejected."""
    if not _scale_ok(report):
        return math.inf
    near = _close_p90(report)
    if near is None:
        return math.inf
    return float(near)


def _subsample(log_p, log_g, limit: int = 8192):
    import torch

    if int(log_p.shape[0]) <= limit:
        return log_p, log_g
    sel = torch.randint(0, int(log_p.shape[0]), (limit,), device=log_p.device)
    return log_p[sel], log_g[sel]


def _loss(pred, gt, anchor=None, far_floor_m: float = 0.0, far_floor_weight: float = 4.0,
          window_min_weight: float = 0.0, close_anchor_m: float = 0.0,
          close_anchor_weight: float = 4.0, flight: bool = False, repair: bool = False):
    """``far_floor_m`` > 0: camera depth at 120 m or more (sky is 1000 m) must
    read at least ``far_floor_m``; those pixels leave the anchor term.

    On a flight frame, ``window_min_weight`` > 0 lifts a forward-window minimum
    only when the camera says at least 8 m and the head says under 6 m, and the
    target is 8 m. Pushing the minimum all the way to the camera depth is what
    inflated close-range p90. ``close_anchor_m`` > 0 pins both the close pixels
    and the close-window minimum to the init head."""
    import torch
    import torch.nn.functional as F

    pred = pred.clamp(min=0.05)
    # Repair mode leaves the bin, center, and mid-range terms off. Those terms
    # are what dragged a converged head farther and lifted the close-window p90.
    # Close pixels are replaced by the frozen init head inside the sky and brake
    # terms so that gradient does not land on them directly.
    work = pred
    if repair and anchor is not None and close_anchor_m > 0.0:
        close_px = ((gt >= 0.3) & (gt < float(close_anchor_m)) & torch.isfinite(gt)
                    & torch.isfinite(anchor))
        work = torch.where(close_px, anchor.detach().clamp(min=0.05), pred)
    rec = pred.sum() * 0.0
    if not repair:
        terms = []
        for lo, hi in BINS:
            mask = (gt >= lo) & (gt < hi)
            n = int(mask.sum())
            if n < 32:
                continue
            log_p, log_g = _subsample(pred[mask].log(), gt[mask].log())
            terms.append(F.smooth_l1_loss(log_p, log_g))
        if not terms:
            return pred.sum() * 0.0
        rec = torch.stack(terms).mean()
    rs, cs = _window(pred.shape[-2:])
    center_p = work[:, rs, cs]
    center_g = gt[:, rs, cs]
    if not repair:
        cm = (center_g >= 1.0) & (center_g < 120.0)
        if int(cm.sum()) >= 16:
            rec = rec + 0.5 * F.smooth_l1_loss(center_p[cm].log(), center_g[cm].log())
        flat_p = center_p.reshape(-1)
        flat_g = center_g.reshape(-1)
        close = (flat_g >= 0.3) & (flat_g < 10.0) & torch.isfinite(flat_g) & (flat_p > 0.05)
        if int(close.sum()) >= 1:
            log_p, log_g = _subsample(flat_p[close].clamp(min=0.05).log(), flat_g[close].log())
            per = F.smooth_l1_loss(log_p, log_g, reduction="none")
            weight = torch.where(log_p > log_g, torch.ones_like(per) * 4.0, torch.ones_like(per))
            rec = rec + (weight * per).mean()
        # Symmetric, and the same weight as a close pixel read too far. The old
        # one-sided floor let 74 m collapse to 21 m once the prediction cleared 40 m.
        far = (gt >= 20.0) & (gt < 120.0) & torch.isfinite(gt) & (pred > 0.05)
        if int(far.sum()) >= 32:
            log_p, log_g = _subsample(pred[far].log(), gt[far].log())
            rec = rec + 4.0 * F.smooth_l1_loss(log_p, log_g)
    if far_floor_m > 0.0:
        beyond = (gt >= 120.0) & torch.isfinite(gt)
        if int(beyond.sum()) >= 32:
            log_p, _ = _subsample(work[beyond].log(), gt[beyond].log())
            short = F.relu(math.log(float(far_floor_m)) - log_p)
            rec = rec + float(far_floor_weight) * F.smooth_l1_loss(short, torch.zeros_like(short))
    valid = torch.isfinite(center_g) & (center_g >= 0.3) & torch.isfinite(center_p)
    g_min = center_g.masked_fill(~valid, 1.0e6).flatten(1).min(dim=1).values
    p_min = center_p.masked_fill(~valid, 1.0e6).flatten(1).min(dim=1).values
    if flight and window_min_weight > 0.0:
        use = (g_min >= 8.0) & (p_min < 6.0) & (g_min < 1.0e5) & (p_min < 1.0e5)
        if int(use.sum()) >= 1:
            short = F.relu(math.log(8.0) - p_min[use].clamp(min=0.05).log())
            rec = rec + float(window_min_weight) * F.smooth_l1_loss(short, torch.zeros_like(short))
    if anchor is not None:
        held = (gt >= 10.0) & torch.isfinite(gt) & (pred > 0.05) & torch.isfinite(anchor)
        if far_floor_m > 0.0:
            held = held & (gt < 120.0)
        if flight and window_min_weight > 0.0:
            lift = torch.zeros_like(gt, dtype=torch.bool)
            lift[:, rs, cs] = (center_g >= 8.0) & (center_p.detach() < 6.0)
            held = held & ~lift
        if int(held.sum()) >= 32:
            log_p, log_a = _subsample(pred[held].log(), anchor[held].clamp(min=0.05).log())
            rec = rec + F.smooth_l1_loss(log_p, log_a)
        if close_anchor_m > 0.0:
            pin = ((gt >= 0.3) & (gt < float(close_anchor_m)) & torch.isfinite(gt)
                   & torch.isfinite(anchor) & (pred > 0.05))
            if int(pin.sum()) >= 16:
                log_p, log_a = _subsample(pred[pin].log(), anchor[pin].clamp(min=0.05).log())
                rec = rec + float(close_anchor_weight) * F.smooth_l1_loss(log_p, log_a)
            center_a = anchor[:, rs, cs]
            a_ok = valid & torch.isfinite(center_a) & (center_a > 0.05)
            a_min = center_a.masked_fill(~a_ok, 1.0e6).flatten(1).min(dim=1).values
            hold = (g_min < float(close_anchor_m)) & (g_min < 1.0e5) & (a_min < 1.0e5) & (p_min < 1.0e5)
            if int(hold.sum()) >= 1:
                log_p = p_min[hold].clamp(min=0.05).log()
                log_a = a_min[hold].clamp(min=0.05).log()
                per = F.smooth_l1_loss(log_p, log_a, reduction="none")
                farther = torch.where(log_p > log_a, torch.ones_like(per) * 2.0, torch.ones_like(per))
                rec = rec + float(close_anchor_weight) * (farther * per).mean()
    return rec


def _far_interior(gt):
    """Pixels at 80 m or more whose 8° neighborhood has nothing closer than 40 m."""
    import torch.nn.functional as F

    h, w = int(gt.shape[-2]), int(gt.shape[-1])
    vfov = math.degrees(2.0 * math.atan(math.tan(math.radians(90.0) / 2.0) * (h / float(w))))
    rad_h = max(1, int(round(h * 8.0 / max(vfov, 1e-3))))
    rad_w = max(1, int(round(w * 8.0 / 90.0)))
    close = (gt < 40.0).to(dtype=gt.dtype).unsqueeze(1)
    near = F.max_pool2d(
        close, kernel_size=(rad_h * 2 + 1, rad_w * 2 + 1), stride=1, padding=(rad_h, rad_w),
    )
    near = near[:, 0, :h, :w]
    return (gt >= 80.0) & (near <= 0)


def _forward(model, rgb):
    import torch

    if not torch.is_tensor(rgb):
        rgb = torch.from_numpy(rgb)
    model.keep_input_size = True
    depth, _ = model.predict_from_window(rgb.unsqueeze(1))
    return depth


def _encode(model, rgb):
    import torch

    if not torch.is_tensor(rgb):
        rgb = torch.from_numpy(rgb)
    model.keep_input_size = True
    x = model._prep_last_frame(rgb.unsqueeze(1))
    h, w = int(x.shape[-2]), int(x.shape[-1])
    with torch.no_grad():
        feats, _aux = model.encoder(x.unsqueeze(1), cam_token=None, export_feat_layers=[])
    return feats, h, w


def _depth_from_feats(model, feats, h: int, w: int):
    return model.decoder(feats, h, w, patch_start_idx=0)["depth"][:, 0]


def _named_state(model, prefix):
    """``prefix`` is a string or a tuple of strings."""
    return {k: v.detach().clone() for k, v in model.state_dict().items() if k.startswith(prefix)}


def _trainable_prefixes(model, unfreeze_blocks: int) -> tuple:
    if unfreeze_blocks <= 0:
        return ("decoder.",)
    n = len(model.encoder.pretrained.blocks)
    if unfreeze_blocks > n:
        raise SystemExit(f"--unfreeze-blocks {unfreeze_blocks} exceeds {n} encoder blocks")
    blocks = tuple(f"encoder.pretrained.blocks.{i}." for i in range(n - unfreeze_blocks, n))
    return ("decoder.",) + blocks + ("encoder.pretrained.norm.",)


def _load_named(model, state) -> None:
    current = model.state_dict()
    for k, v in state.items():
        current[k].copy_(v)


def _ema_update(ema, model, decay: float) -> None:
    import torch

    with torch.no_grad():
        current = model.state_dict()
        for k, v in ema.items():
            src = current[k]
            if torch.is_floating_point(src):
                v.mul_(decay).add_(src.detach(), alpha=1.0 - decay)
            else:
                v.copy_(src)


def _export_state(model, trained_state) -> dict:
    """CPU checkpoint: frozen weights from the live module, trained ones from EMA."""
    out = {}
    for k, v in model.state_dict().items():
        src = trained_state[k] if k in trained_state else v
        out[k] = src.detach().cpu().contiguous()
    return out


def _eval_ids(val_ids, limit: int):
    val_ids = np.asarray(val_ids)
    if len(val_ids) <= limit:
        return val_ids
    stride = max(1, int(math.ceil(len(val_ids) / float(limit))))
    return val_ids[::stride][:limit]


def _predict_pair(model, teacher, rgb):
    """Student depth plus the init decoder on the same frozen encoder features."""
    import torch

    feats, h, w = _encode(model, rgb)
    live = _named_state(model, "decoder.")
    model.decoder.eval()
    try:
        _load_named(model, teacher)
        with torch.no_grad():
            anchor = _depth_from_feats(model, feats, h, w)
    finally:
        _load_named(model, live)
    model.decoder.train()
    pred = _depth_from_feats(model, feats, h, w)
    return pred, anchor.detach()


def _predict_with_teacher(model, teacher_model, rgb):
    """Student with trainable encoder blocks, anchor from a frozen copy of the init head."""
    import torch

    with torch.no_grad():
        anchor = _forward(teacher_model, rgb)
    model.decoder.train()
    pred = _forward(model, rgb)
    return pred, anchor.detach()


def _evaluate(model, z, ids, device: str, limit: int = 24, depth_fn=None) -> dict:
    import torch

    model.decoder.eval()
    model.encoder.eval()
    use = ids[:limit]
    preds, gts = [], []
    for s in range(0, len(use), 1):
        rgb, gt = _decode(z, use[s:s + 1], HW)
        with torch.no_grad():
            if depth_fn is None:
                pr = _forward(model, torch.from_numpy(rgb).to(device)).float().cpu().numpy()
            else:
                pr = np.asarray(depth_fn(rgb), np.float32)
        preds.append(pr)
        gts.append(gt)
    pred_a = np.concatenate(preds)
    gt_a = np.concatenate(gts)
    report = _bin_report(pred_a, gt_a)
    report["window_min"] = _window_min_report(pred_a, gt_a)
    return report


def _flight_report(model, z, ids, device: str, depth_fn=None, scorer=None) -> dict:
    """Per-frame stop errors on replayed flight poses, in the ±8°/up 25° window.

    false_stop: camera window min >= 8 m and prediction < 6 m.
    missed_stop: camera window min < 6 m and prediction >= 6 m.
    far_misread: more than 20% of the >= 120 m pixels read under 30 m.
    With ``scorer`` the consequence-model agreement goes under ``agree`` and the
    flight's depth_prefix_ok agreement at cruise speeds under ``brake``.
    """
    import torch

    model.decoder.eval()
    model.encoder.eval()
    fs = ms = fm = col = 0
    n = 0
    wall_ratios = []
    wall_bad = wall_n = 0
    s_head, s_cam, brakes = [], [], []
    for i in ids:
        rgb, gt = _decode(z, [i], HW)
        with torch.no_grad():
            if depth_fn is None:
                p = _forward(model, torch.from_numpy(rgb).to(device)).float().cpu().numpy()[0]
            else:
                p = np.asarray(depth_fn(rgb), np.float32)[0]
            if scorer is not None:
                from experiments.aerial.rl.consequence_agreement import BRAKE_SPEEDS, brake_ok, pool_input

                s_head.append(scorer.survival(pool_input(torch.from_numpy(p[None]).to(device))).cpu().numpy())
                s_cam.append(scorer.survival(pool_input(torch.from_numpy(gt).to(device))).cpu().numpy())
                cands = scorer.cands.cpu().numpy()
                brakes.append((np.stack([brake_ok(p, cands, s) for s in BRAKE_SPEEDS]),
                               np.stack([brake_ok(gt[0], cands, s) for s in BRAKE_SPEEDS])))
        g = gt[0]
        ok = np.isfinite(g) & np.isfinite(p) & (p > 0.05)
        rs, cs = _window(g.shape)
        wv = ok[rs, cs] & (g[rs, cs] >= 0.3)
        if not np.any(wv):
            continue
        gw = float(g[rs, cs][wv].min())
        pw = float(p[rs, cs][wv].min())
        n += 1
        fs += int(gw >= 8.0 and pw < 6.0)
        ms += int(gw < 6.0 and pw >= 6.0)
        far = ok & (g >= 120.0)
        if int(far.sum()) > 50 and float(np.mean(p[far] < 30.0)) > 0.2:
            fm += 1
        sel = ok & (g >= 3.0) & (g < 200.0)
        if int(sel.sum()) > 50 and float(np.median(p[sel] / g[sel])) < 0.5:
            col += 1
        ratios, bad, counted = _wall_window_stats(p, g)
        if ratios is not None:
            wall_ratios.append(ratios)
            wall_bad += bad
            wall_n += counted
    d = float(max(n, 1))
    window_p90 = None
    if wall_ratios:
        window_p90 = round(float(np.percentile(np.concatenate(wall_ratios), 90)), 3)
    out = {"n": n, "false_stop": round(fs / d, 4), "missed_stop": round(ms / d, 4),
           "far_misread": round(fm / d, 4), "collapse": round(col / d, 4),
           "window_p90": window_p90, "wmid": round(wall_bad / float(max(wall_n, 1)), 4)}
    if s_head:
        from experiments.aerial.rl.consequence_agreement import agreement_report, brake_report

        out["agree"] = agreement_report(np.concatenate(s_head), np.concatenate(s_cam))
        out["brake"] = brake_report(brakes)
    return out


def _flight_ok(report: dict, limits: dict) -> bool:
    """Blocked flight frames and the older replay set both have to pass."""
    if not limits:
        return True
    subs = [report[name] for name in ("flight", "replay") if isinstance(report.get(name), dict)]
    if not subs:
        return True
    for fl in subs:
        for key, limit in limits.items():
            got = fl.get(key)
            if got is None or float(got) > float(limit):
                return False
    return True


def _refuse_frozen(out_ckpt: Path, init_ckpt: Path) -> None:
    if out_ckpt.resolve() == init_ckpt.resolve() or out_ckpt.parent.name in FROZEN_DIRS:
        raise SystemExit(f"refusing to write into a frozen checkpoint: {out_ckpt}")


def _write_ckpt(path: Path, payload: dict, state: dict, meta: dict) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    saved = dict(payload)
    saved["model"] = state
    saved["town13_finetune"] = meta
    tmp = path.with_suffix(".pt.tmp")
    torch.save(saved, tmp)
    tmp.replace(path)


def _score_text(score: float) -> str:
    return "inf" if not math.isfinite(score) else f"{score:.3f}"


def train(root: Path, pairs: Path, init_ckpt: Path, out_ckpt: Path, steps: int, lr: float,
          device: str, eval_every: int, eval_frames: int, ema_decay: float,
          unfreeze_blocks: int = 0, encoder_lr_mult: float = 0.1,
          grad_accum: int = 1, shard_every: int = 0, extra_pairs=(),
          far_floor_m: float = 0.0, far_floor_weight: float = 4.0,
          flight_eval_frames: int = 240, flight_limits=None,
          window_min_weight: float = 0.0, close_anchor_m: float = 0.0,
          close_anchor_weight: float = 4.0, repair: bool = False,
          close_ceiling_abs: float = 0.0, select_blocked: bool = False,
          consequence_ckpt=None, consequence_weight: float = 0.0,
          pooled_center_weight: float = 0.0, safety_gate: bool = False,
          near_guard_m: float = 12.0, near_guard_weight: float = 0.0, drop_pairs=None,
          brake_weight: float = 0.0, brake_pull_weight: float = 4.0,
          safety_baseline=None) -> int:
    import torch

    from experiments.aerial.rl.dynamics_torch import build_depth_head

    _refuse_frozen(out_ckpt, init_ckpt)
    scorer = None
    if consequence_ckpt is not None:
        from experiments.aerial.rl.consequence_agreement import Scorer

        scorer = Scorer(Path(consequence_ckpt), device)
    z, train_ids, val_ids = _load_pairs(pairs, extra_pairs)
    if drop_pairs is not None:
        drop = json.loads(Path(drop_pairs).read_text())
        n_pairs = len(z["jpeg_offsets"]) - 1
        bad = np.asarray(drop["ids"], dtype=np.int64)
        listed = int(drop["n_pairs"])
        # Extra pairs may be appended after the set the drop list was built on.
        if listed != n_pairs and not (listed < n_pairs and (bad.size == 0 or int(bad.max()) < listed)):
            raise SystemExit(f"drop list is for {listed} pairs, loaded {n_pairs}")
        train_ids = train_ids[~np.isin(train_ids, bad)]
        val_ids = val_ids[~np.isin(val_ids, bad)]
        logger.info("dropped %d pairs listed in %s", len(bad), drop_pairs)
    if len(train_ids) < 24 or len(val_ids) < 8:
        raise SystemExit(f"pairs train {len(train_ids)} val {len(val_ids)}")
    flight_ids = np.asarray([], dtype=np.int64)
    if "kind" in z.files:
        kind = np.asarray(z["kind"])
        near_ids = train_ids[kind[train_ids] == "near"]
        roof_ids = train_ids[np.isin(kind[train_ids], ("roof", "dark"))]
        far_ids = train_ids[~np.isin(kind[train_ids], ("near", "roof", "dark") + TRAIN_AS_FLIGHT)]
        blocked_ids = train_ids[kind[train_ids] == "flight"]
        other_fly = train_ids[np.isin(kind[train_ids], ("dagger", "replay"))]
        fly_ids = train_ids[np.isin(kind[train_ids], TRAIN_AS_FLIGHT)]
        flight_ids = val_ids[kind[val_ids] == "flight"]
        replay_ids = _eval_ids(val_ids[kind[val_ids] == "replay"], max(int(flight_eval_frames), 1))
        val_ids = val_ids[~np.isin(kind[val_ids], TRAIN_AS_FLIGHT)]
    else:
        near_ids = far_ids = roof_ids = fly_ids = blocked_ids = other_fly = np.asarray([], dtype=np.int64)
        flight_ids = replay_ids = np.asarray([], dtype=np.int64)
    # Blocked poses are listed twice so they are drawn about twice as often as
    # the static or ordinary flight pools. A single shared flight pool almost
    # never shows the closed-loop failure.
    pools = [p for p in (near_ids, far_ids, other_fly, blocked_ids, blocked_ids) if len(p)]
    held_ids = _eval_ids(val_ids, int(eval_frames))
    flight_limits = dict(flight_limits or {})
    logger.info(
        "train near %d other %d roof %d flight %d blocked-train %d eval %d blocked-val %d replay %d paired %d far floor %.0f m limits %s",
        len(near_ids), len(far_ids), len(roof_ids), len(fly_ids), len(blocked_ids), len(held_ids), len(flight_ids),
        len(replay_ids), int(len(blocked_ids) > 0), float(far_floor_m), json.dumps(flight_limits))
    payload = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    model = build_depth_head(payload)
    model.load_state_dict(payload["model"], strict=True)
    model.to(device)
    model.keep_input_size = True
    prefixes = _trainable_prefixes(model, int(unfreeze_blocks))
    enc_params = []
    for name, p in model.encoder.named_parameters():
        train_it = ("encoder." + name).startswith(prefixes)
        p.requires_grad_(train_it)
        if train_it:
            enc_params.append(p)
    model.encoder.eval()
    teacher = _named_state(model, "decoder.")
    teacher_model = None
    if enc_params:
        teacher_model = build_depth_head(payload)
        teacher_model.load_state_dict(payload["model"], strict=True)
        teacher_model.to(device).eval()
        teacher_model.keep_input_size = True
        for p in teacher_model.parameters():
            p.requires_grad_(False)
    ema = _named_state(model, prefixes)
    groups = [{"params": [p for p in model.decoder.parameters() if p.requires_grad], "lr": lr}]
    if enc_params:
        groups.append({"params": enc_params, "lr": lr * float(encoder_lr_mult)})
    trainable = [p for g in groups for p in g["params"]]
    logger.info("trainable %s params %d encoder %d", ",".join(prefixes[:2]) + ("..." if len(prefixes) > 2 else ""),
                sum(p.numel() for p in trainable), sum(p.numel() for p in enc_params))
    opt = torch.optim.AdamW(groups, lr=lr)
    rng = np.random.default_rng(0)
    best_score = math.inf
    best_step = None
    best_report = None
    history = []
    close_ceiling = None
    worse_streak = 0
    stop = False
    base_report = {}

    def blocked_score(report: dict) -> float:
        if scorer is not None:
            subs = [report[k] for k in ("flight", "replay") if "agree" in report.get(k, {})]
            return (sum(float(s["agree"]["false_refuse"]) + float(s["brake"]["false_block"]) for s in subs)
                    if subs else math.inf)
        fl = report.get("flight") or report.get("replay") or {}
        return float(fl.get("false_stop", math.inf)) + float(fl.get("far_misread", math.inf))

    def meta(step: int) -> dict:
        return {
            "init_ckpt": str(init_ckpt),
            "pairs": str(pairs),
            "hw": list(HW),
            "steps": int(steps),
            "lr": float(lr),
            "ema_decay": float(ema_decay),
            "scale_lo": SCALE_LO,
            "scale_hi": SCALE_HI,
            "step": int(step),
            "objective": "anchor_scale_gate",
            "weights": "ema",
            "unfreeze_blocks": int(unfreeze_blocks),
            "encoder_lr_mult": float(encoder_lr_mult),
            "grad_accum": int(grad_accum),
            "extra_pairs": [str(p) for p in extra_pairs],
            "far_floor_m": float(far_floor_m),
            "far_floor_weight": float(far_floor_weight),
            "flight_limits": flight_limits,
            "window_min_weight": float(window_min_weight),
            "close_anchor_m": float(close_anchor_m),
            "close_p90_ceiling": close_ceiling,
            "repair": bool(repair),
            "consequence_ckpt": None if consequence_ckpt is None else str(consequence_ckpt),
            "consequence_weight": float(consequence_weight),
            "pooled_center_weight": float(pooled_center_weight),
            "brake_weight": float(brake_weight),
            "brake_pull_weight": float(brake_pull_weight),
            "safety_gate": bool(safety_gate),
        }

    def evaluate(step: int, loss_value) -> None:
        nonlocal best_score, best_step, best_report, close_ceiling, worse_streak, stop
        live = _named_state(model, prefixes)
        _load_named(model, ema)
        try:
            report = _evaluate(model, z, held_ids, device, limit=len(held_ids))
            if len(flight_ids):
                report["flight"] = _flight_report(model, z, flight_ids, device, scorer=scorer)
            if len(replay_ids):
                report["replay"] = _flight_report(model, z, replay_ids, device, scorer=scorer)
            if safety_gate:
                report["static"] = _flight_report(model, z, held_ids, device, scorer=scorer)
        finally:
            _load_named(model, live)
        sc = _score(report)
        p90 = _close_p90(report)
        if safety_gate:
            # The close window-min ratio is reported, not gated. Safety is that no
            # set misses more stops, brake blocks, or consequence refusals than the
            # baseline (the long head when --safety-baseline is set, otherwise step 0).
            sc = 0.0 if _scale_ok(report) else math.inf
        if step == 0 and p90 is not None:
            close_ceiling = float(close_ceiling_abs) if close_ceiling_abs > 0.0 else float(p90)
        if step == 0 and select_blocked and not base_report:
            base_report.update(report)
        if not safety_gate:
            if close_ceiling is not None and p90 is not None and float(p90) > close_ceiling + 1e-4:
                sc = math.inf
            if step > 0 and close_ceiling is not None and p90 is not None and float(p90) > close_ceiling + 0.3:
                worse_streak += 1
            elif step > 0:
                worse_streak = 0
        if not _flight_ok(report, flight_limits):
            sc = math.inf
        if select_blocked and math.isfinite(sc):
            # Flight decides. Offline only has to show fewer blocked-pose stop
            # errors than the long head without missing more real walls.
            sc = blocked_score(report)
            for name in ("flight", "replay", "static"):
                if name in report and name in base_report:
                    if report[name]["missed_stop"] > base_report[name]["missed_stop"]:
                        sc = math.inf
                    if scorer is not None and (report[name]["agree"]["missed_refuse"]
                                               > base_report[name]["agree"]["missed_refuse"] + 0.005):
                        sc = math.inf
                    if scorer is not None and (report[name]["brake"]["missed_block"]
                                               > base_report[name]["brake"]["missed_block"] + 0.005):
                        sc = math.inf
            if step == 0 or ("flight" in base_report and sc >= blocked_score(base_report)):
                sc = math.inf
        eligible = math.isfinite(sc)
        row = {
            "step": int(step),
            "eligible": eligible,
            "score": None if not eligible else round(float(sc), 4),
            "val": report,
        }
        if loss_value is not None:
            row["loss"] = round(float(loss_value), 4)
        history.append(row)
        logger.info(
            "step %d loss %s eligible %d score %s %s",
            step,
            "na" if loss_value is None else f"{float(loss_value):.4f}",
            int(eligible),
            _score_text(sc),
            json.dumps(report),
        )
        # The disk has no room for a full copy at every eval. Each step keeps
        # only the trained weights, and the flyable file is written only when
        # the scale gate passes.
        if not shard_every or step % int(shard_every) == 0 or step == steps:
            _write_ckpt(
                out_ckpt.parent / f"step_{int(step):04d}_trained.pt",
                {},
                {k: v.detach().cpu().contiguous() for k, v in ema.items()},
                meta(step),
            )
        if eligible and sc < best_score:
            best_score = float(sc)
            best_step = int(step)
            best_report = report
            _write_ckpt(
                out_ckpt, payload, _export_state(model, ema),
                {**meta(step), "best_score": best_score, "best": report},
            )
            logger.info("best step %d score %.3f", best_step, best_score)
        if eligible and step > 0 and not select_blocked:
            stop = True
            logger.info("gate passed at step %d; stopping", step)
        elif worse_streak >= 2:
            stop = True
            logger.info("close p90 stayed %.2f above the long-head ceiling; stopping", 0.3)
        doc = {
            "history": history,
            "best_step": best_step,
            "best_score": None if best_step is None else best_score,
            "gate_passed": best_step is not None,
            "eval_ids": [int(i) for i in held_ids],
            "lr": float(lr),
            "ema_decay": float(ema_decay),
            "scale": [SCALE_LO, SCALE_HI],
            "step_weights": "trained",
            "unfreeze_blocks": int(unfreeze_blocks),
            "grad_accum": int(grad_accum),
            "far_floor_m": float(far_floor_m),
            "flight_limits": flight_limits,
            "flight_eval_ids": [int(i) for i in flight_ids],
            "replay_eval_ids": [int(i) for i in replay_ids],
            "close_p90_ceiling": close_ceiling,
            "window_min_weight": float(window_min_weight),
            "close_anchor_m": float(close_anchor_m),
        }
        (out_ckpt.parent / "TRAIN.json").write_text(json.dumps(doc, indent=1))

    if safety_baseline is not None:
        bpayload = torch.load(safety_baseline, map_location="cpu", weights_only=False)
        bmodel = build_depth_head(bpayload)
        bmodel.load_state_dict(bpayload["model"], strict=True)
        bmodel.to(device).eval()
        bmodel.keep_input_size = True
        base_report.update(_evaluate(bmodel, z, held_ids, device, limit=len(held_ids)))
        if len(flight_ids):
            base_report["flight"] = _flight_report(bmodel, z, flight_ids, device, scorer=scorer)
        if len(replay_ids):
            base_report["replay"] = _flight_report(bmodel, z, replay_ids, device, scorer=scorer)
        if safety_gate:
            base_report["static"] = _flight_report(bmodel, z, held_ids, device, scorer=scorer)
        del bmodel
        torch.cuda.empty_cache()
        logger.info("safety baseline %s", safety_baseline)
    evaluate(0, None)
    for step in range(1, steps + 1):
        model.decoder.train()
        model.encoder.eval()
        opt.zero_grad(set_to_none=True)
        total = 0.0
        draws = []
        if len(blocked_ids):
            # Every step sees a blocked pose and a close pose, so fixing a far
            # misread cannot walk the close window away from the long head.
            draws.append((blocked_ids, True))
            if len(near_ids):
                draws.append((near_ids, False))
            if len(roof_ids):
                draws.append((roof_ids, False))
            rest = [p for p in (far_ids, other_fly) if len(p)]
            if rest:
                pool = rest[int(rng.integers(len(rest)))]
                draws.append((pool, pool is other_fly))
        else:
            for _ in range(max(1, int(grad_accum))):
                if len(pools) >= 2:
                    pool = pools[int(rng.integers(len(pools)))]
                else:
                    pool = train_ids
                draws.append((pool, pool is blocked_ids or pool is other_fly))
        for pool, is_flight in draws:
            pick = rng.choice(pool, size=1, replace=False)
            rgb, gt = _decode(z, pick, HW)
            rgb_t = torch.from_numpy(rgb).to(device)
            gt_t = torch.from_numpy(gt).to(device)
            if teacher_model is None:
                pred, anchor = _predict_pair(model, teacher, rgb_t)
            else:
                pred, anchor = _predict_with_teacher(model, teacher_model, rgb_t)
            loss = _loss(
                pred, gt_t, anchor, far_floor_m, far_floor_weight,
                window_min_weight, close_anchor_m, close_anchor_weight, is_flight, repair,
            )
            if scorer is not None and consequence_weight > 0.0:
                from experiments.aerial.rl.consequence_agreement import agreement_loss

                loss = loss + float(consequence_weight) * agreement_loss(scorer, pred, gt_t)
            if pooled_center_weight > 0.0:
                from experiments.aerial.rl.consequence_agreement import pooled_center_loss

                loss = loss + float(pooled_center_weight) * pooled_center_loss(pred, gt_t)
            if near_guard_weight > 0.0:
                from experiments.aerial.rl.consequence_agreement import near_guard_loss

                loss = loss + float(near_guard_weight) * near_guard_loss(pred, gt_t, near_guard_m)
            if brake_weight > 0.0:
                from experiments.aerial.rl.brake_consistency import brake_consistency_loss

                loss = loss + float(brake_weight) * brake_consistency_loss(
                    pred, gt_t, pull_weight=float(brake_pull_weight))
            loss = loss / len(draws)
            loss.backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        _ema_update(ema, model, float(ema_decay))
        if step % int(eval_every) == 0 or step == steps:
            evaluate(step, total)
            if stop:
                break
    if best_step is None:
        logger.info("no eval passed the scale gate; depth_best.pt was not written")
        return 0
    logger.info("saved %s best step %d score %.3f", out_ckpt, best_step, best_score)
    return 0


def _parse_extra(root: Path, text: str):
    """``dir`` is flight. ``dir:dagger`` and ``dir:replay`` select the other kinds."""
    out = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            rel, kind = item.rsplit(":", 1)
        else:
            rel, kind = item, "flight"
        if kind == "native":
            path = root / rel / "pairs.npz"
            if not path.is_file():
                raise SystemExit(f"missing pairs: {path}")
            out.append((path, None))
            continue
        if kind not in TRAIN_AS_FLIGHT:
            raise SystemExit(f"unknown extra pair kind {kind}")
        path = root / rel / "pairs.npz"
        if not path.is_file():
            raise SystemExit(f"missing pairs: {path}")
        out.append((path, kind))
    return out


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--pairs-dir", default="artifacts/town13_depth_pairs_20261202")
    ap.add_argument("--init-ckpt",
                    default="experiments/aerial/rl/artifacts/depth_ckpt_town13_672_20261202/depth_best.pt")
    ap.add_argument("--out-ckpt",
                    default="experiments/aerial/rl/artifacts/depth_ckpt_town13_672dagger_20261205/depth_best.pt")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-frames", type=int, default=80)
    ap.add_argument("--ema-decay", type=float, default=0.99)
    ap.add_argument("--unfreeze-blocks", type=int, default=0,
                    help="train the last N DINOv2 blocks and the final norm; 0 keeps the encoder frozen")
    ap.add_argument("--encoder-lr-mult", type=float, default=0.1)
    ap.add_argument("--grad-accum", type=int, default=1, help="images per optimizer step")
    ap.add_argument("--shard-every", type=int, default=0,
                    help="write step_*_trained.pt every N steps; 0 writes one at every eval")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-collect", action="store_true")
    ap.add_argument("--exclude-m", type=float, default=80.0)
    ap.add_argument("--extra-pairs", default="",
                    help="comma-separated pair dirs; suffix :dagger or :replay overrides kind flight")
    ap.add_argument("--far-floor-m", type=float, default=0.0,
                    help="camera depth >= 120 m (sky included) must read at least this; 0 is off")
    ap.add_argument("--far-floor-weight", type=float, default=4.0)
    ap.add_argument("--flight-eval-frames", type=int, default=240)
    ap.add_argument("--flight-max-false-stop", type=float, default=-1.0)
    ap.add_argument("--flight-max-missed-stop", type=float, default=-1.0)
    ap.add_argument("--flight-max-far-misread", type=float, default=-1.0)
    ap.add_argument("--flight-max-window-p90", type=float, default=-1.0,
                    help="forward-window 8-40 m prediction/camera p90; negative is off")
    ap.add_argument("--flight-max-wmid", type=float, default=-1.0,
                    help="share of those 8-40 m pixels read at 60 m or more; negative is off")
    ap.add_argument("--window-min-weight", type=float, default=0.0,
                    help="penalize a forward-window minimum nearer than the camera")
    ap.add_argument("--close-anchor-m", type=float, default=0.0,
                    help="pin pixels closer than this to the init head; 0 is off")
    ap.add_argument("--close-anchor-weight", type=float, default=4.0)
    ap.add_argument("--repair", action="store_true",
                    help="skip the bin and mid-range losses; only sky, the 6 m brake, and anchors move")
    ap.add_argument("--close-ceiling", type=float, default=0.0,
                    help="close-window p90 ceiling; 0 uses the init head's own step-0 value")
    ap.add_argument("--select-blocked", action="store_true",
                    help="keep the step with the fewest blocked-pose false stops and far misreads "
                         "that holds the close ceiling and misses no more stops; do not stop early")
    ap.add_argument("--consequence-ckpt", default="",
                    help="frozen consequence model; reports and selects on its refusal agreement")
    ap.add_argument("--consequence-weight", type=float, default=0.0,
                    help="pull head-depth survival to camera-depth survival; 0 only reports")
    ap.add_argument("--pooled-center-weight", type=float, default=0.0,
                    help="center 56x56 block-min: no nearer than camera past 10 m, no farther under 40 m")
    ap.add_argument("--safety-gate", action="store_true",
                    help="with --select-blocked and --consequence-ckpt: gate on missed stops, brake blocks, "
                         "and refusals not rising on blocked, replay, and static sets instead of the close p90")
    ap.add_argument("--near-guard-m", type=float, default=12.0)
    ap.add_argument("--near-guard-weight", type=float, default=0.0,
                    help="worst 2%% of camera pixels under --near-guard-m must not read farther")
    ap.add_argument("--drop-pairs", default="",
                    help="json with n_pairs and ids: pairs left out of training and every eval set")
    ap.add_argument("--brake-weight", type=float, default=0.0,
                    help="lift brake-tube pixels the camera clears, and hold pixels the camera blocks")
    ap.add_argument("--brake-pull-weight", type=float, default=4.0,
                    help="extra weight when the camera blocks and the head reads farther")
    ap.add_argument("--safety-baseline", default="",
                    help="checkpoint the missed-brake gate compares against; empty uses this run's step 0")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    pairs = root / args.pairs_dir / "pairs.npz"
    if not args.skip_collect or not pairs.is_file():
        collect_pairs(root, root / args.pairs_dir, float(args.exclude_m))
    extra = _parse_extra(root, args.extra_pairs)
    limits = {k: v for k, v in (
        ("false_stop", args.flight_max_false_stop),
        ("missed_stop", args.flight_max_missed_stop),
        ("far_misread", args.flight_max_far_misread),
        ("window_p90", args.flight_max_window_p90),
        ("wmid", args.flight_max_wmid),
    ) if v >= 0.0}
    return train(
        root, pairs, root / args.init_ckpt, root / args.out_ckpt,
        args.steps, args.lr, args.device, args.eval_every, args.eval_frames, args.ema_decay,
        args.unfreeze_blocks, args.encoder_lr_mult, args.grad_accum, args.shard_every,
        extra, args.far_floor_m, args.far_floor_weight, args.flight_eval_frames, limits,
        args.window_min_weight, args.close_anchor_m, args.close_anchor_weight, args.repair,
        args.close_ceiling, args.select_blocked,
        (root / args.consequence_ckpt) if args.consequence_ckpt else None, args.consequence_weight,
        args.pooled_center_weight, args.safety_gate,
        args.near_guard_m, args.near_guard_weight,
        (root / args.drop_pairs) if args.drop_pairs else None,
        args.brake_weight, args.brake_pull_weight,
        (root / args.safety_baseline) if args.safety_baseline else None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
