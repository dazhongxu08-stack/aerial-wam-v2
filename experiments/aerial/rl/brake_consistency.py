"""Brake-pixel loss for the Town13 depth head.

The flight brake reads the forward cone and the body tube over two coast steps.
This loss moves only those pixels. When the camera passes a candidate, pixels
the head reads nearer than that candidate's clearance are lifted to the
clearance plus 0.5 m, and never beyond the camera. When the camera blocks,
those pixels may not read farther than the camera. The second coast step is
included: at 25 m/s the center pixel has to reach about 12.5 m, not the first
step's 7.5 m.
"""
from __future__ import annotations

import math

import numpy as np

from experiments.aerial.rl.consequence_agreement import BRAKE_SPEEDS, candidates
from experiments.aerial.rl.env.carla_env import (
    CLEARANCE_HOLD_M,
    CLEARANCE_STOP_M,
    CLEARANCE_UP_DEG,
    TUBE_MARGIN_M,
    TUBE_POOL,
)
from experiments.aerial.rl.mpc_consequence_eval import depth_prefix_ok

HFOV = 90.0
BODY = 1.0
RADIUS = BODY + TUBE_MARGIN_M
SLACK = 0.5
POOL = TUBE_POOL
CAPTURE = (360, 640)

_CACHE = None


def _vfov(shape):
    h, w = shape
    return math.degrees(2.0 * math.atan(math.tan(math.radians(HFOV) / 2.0) * (h / float(w))))


def _cone_mask(shape, az, el, vfov):
    h, w = shape
    if abs(az) > HFOV / 2.0 or abs(el) > vfov / 2.0 or abs(az) > 50.0 or abs(el) > 35.0:
        return np.zeros(shape, dtype=bool)
    col = (0.5 - float(az) / HFOV) * w
    row = (0.5 - float(el) / vfov) * h
    hw = max(1, int(round(w * 8.0 / HFOV)))
    down = max(1, int(round(h * 8.0 / vfov)))
    up = max(1, int(round(h * CLEARANCE_UP_DEG / vfov)))
    aim_r, aim_c = int(math.floor(row)), int(math.floor(col))
    r0, r1 = max(0, aim_r - up), min(h, aim_r + down + 1)
    c0, c1 = max(0, aim_c - hw), min(w, aim_c + hw + 1)
    mask = np.zeros(shape, dtype=bool)
    mask[r0:r1, c0:c1] = True
    return mask


def _cell_rays(shape):
    h, w = shape
    ph, pw = h // POOL, w // POOL
    fu = (w / 2.0) / math.tan(math.radians(HFOV) / 2.0)
    fv = (h / 2.0) / math.tan(math.radians(_vfov(shape)) / 2.0)
    right = ((np.arange(pw) + 0.5) * POOL - w / 2.0) / fu
    up = (h / 2.0 - (np.arange(ph) + 0.5) * POOL) / fv
    rx = np.broadcast_to(right[None, :], (ph, pw)).copy()
    uz = np.broadcast_to(up[:, None], (ph, pw)).copy()
    return rx, uz


def _cell_depth(depth):
    h, w = depth.shape
    ph, pw = h // POOL, w // POOL
    d = np.asarray(depth, np.float64)[: ph * POOL, : pw * POOL]
    d = np.where(np.isfinite(d) & (d > 0.05), d, np.inf)
    return d.reshape(ph, POOL, pw, POOL).min(axis=(1, 3))


def _segments(cands, speed, dt=0.2, vel_response=0.5, n_steps=2):
    out = []
    a = float(vel_response)
    for seq in np.asarray(cands, np.float64):
        vx, vy, vz, yaw, yaw_cam = float(speed), 0.0, 0.0, 0.0, 0.0
        at = np.zeros(3)
        steps = []
        for t in range(min(int(n_steps), len(seq))):
            dx, dy, dz, dyaw = (float(seq[t, k]) for k in range(4))
            c, s = math.cos(yaw), math.sin(yaw)
            vx = vx + a * ((c * dx - s * dy) / dt - vx)
            vy = vy + a * ((s * dx + c * dy) / dt - vy)
            vz = vz + a * (dz / dt - vz)
            sx, sy, sz = vx * dt, vy * dt, vz * dt
            cc, ss = math.cos(yaw_cam), math.sin(yaw_cam)
            fwd, right = cc * sx + ss * sy, -ss * sx + cc * sy
            seg = math.sqrt(fwd * fwd + right * right + sz * sz)
            steps.append({"fwd": fwd, "right": right, "up": sz, "seg": seg, "at": at.copy()})
            at = at + np.array([fwd, right, sz])
            yaw += dyaw
        out.append(steps)
    return out


def _build_geoms(cands, speed, shape):
    vfov = _vfov(shape)
    geoms = []
    for steps in _segments(cands, speed):
        built = []
        for st in steps:
            seg = st["seg"]
            if seg < 0.05:
                built.append({**st, "need": None, "u": None, "cone": None})
                continue
            u = np.array([st["fwd"], st["right"], st["up"]], np.float64) / seg
            need = max(CLEARANCE_HOLD_M, seg + max(BODY, CLEARANCE_STOP_M))
            az = math.degrees(math.atan2(-st["right"], st["fwd"]))
            el = math.degrees(math.asin(max(-1.0, min(1.0, st["up"] / seg))))
            built.append({
                **st, "need": need, "u": u,
                "cone": _cone_mask(shape, az, el, vfov),
            })
        geoms.append(built)
    return geoms


def _world():
    global _CACHE
    if _CACHE is None:
        _, cands = candidates(20)
        cands = np.asarray(cands)
        rays = _cell_rays(CAPTURE)
        _CACHE = {
            "cands": cands,
            "geoms": [_build_geoms(cands, s, CAPTURE) for s in BRAKE_SPEEDS],
            "rays": [(rays[0], rays[1]) for _ in BRAKE_SPEEDS],
        }
    return _CACHE


def _decide(depth, speed):
    state = np.array([0.0, 0.0, 0.0, float(speed), 0.0, 0.0, 0.0])
    return depth_prefix_ok(
        _world()["cands"], np.asarray(depth, np.float32), state,
        HFOV, _vfov(depth.shape), BODY, 0.2, 0.5, n_steps=2,
    )


def _paint_tube(target, depth, st, rx, uz):
    d = _cell_depth(depth)
    ax, ay, az = (float(v) for v in st["at"])
    u = st["u"]
    px, py, pz = d - ax, d * rx - ay, d * uz - az
    t = px * u[0] + py * u[1] + pz * u[2]
    r2 = px * px + py * py + pz * pz - t * t
    bad = (t > 0.0) & (r2 < RADIUS ** 2) & (t < st["need"]) & np.isfinite(d)
    ru = u[0] + rx * u[1] + uz * u[2]
    au = ax * u[0] + ay * u[1] + az * u[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        d_star = (st["need"] + SLACK + au) / ru
    ok = bad & (ru > 1e-3) & np.isfinite(d_star) & (d_star > 0)
    if not ok.any():
        return
    full = np.repeat(np.repeat(np.where(ok, d_star, np.nan), POOL, 0), POOL, 1)
    full = full[: target.shape[0], : target.shape[1]]
    m = np.isfinite(full)
    target[m] = np.fmax(target[m], full[m])


def _accumulate(pred, gt, cam_by_speed):
    world = _world()
    target = np.full(pred.shape, np.nan, np.float64)
    pull = np.zeros(pred.shape, dtype=bool)
    for geoms, cam_ok, rays in zip(world["geoms"], cam_by_speed, world["rays"]):
        rx, uz = rays
        for ci, steps in enumerate(geoms):
            for st in steps:
                if st["need"] is None:
                    continue
                if cam_ok[ci]:
                    if st["cone"] is not None:
                        bad = st["cone"] & np.isfinite(pred) & (pred > 0.05) & (pred < st["need"])
                        target[bad] = np.fmax(target[bad], st["need"] + SLACK)
                    _paint_tube(target, pred, st, rx, uz)
                elif st["cone"] is not None:
                    pull |= st["cone"] & np.isfinite(gt) & (gt > 0.05) & (gt < st["need"])
                    d = _cell_depth(gt)
                    ax, ay, az = (float(v) for v in st["at"])
                    u = st["u"]
                    px, py, pz = d - ax, d * rx - ay, d * uz - az
                    t = px * u[0] + py * u[1] + pz * u[2]
                    r2 = px * px + py * py + pz * pz - t * t
                    bad = (t > 0.0) & (r2 < RADIUS ** 2) & (t < st["need"]) & np.isfinite(d)
                    if bad.any():
                        full = np.repeat(np.repeat(bad, POOL, 0), POOL, 1)
                        pull[: full.shape[0], : full.shape[1]] |= full
    return target, pull


def consistency_maps(pred: np.ndarray, gt: np.ndarray):
    """Capture-grid lift target and pull mask. Target is already capped by the camera."""
    pred = np.asarray(pred, np.float64)
    gt = np.asarray(gt, np.float64)
    if pred.shape != CAPTURE or gt.shape != CAPTURE:
        raise ValueError(f"expected {CAPTURE}, got {pred.shape} {gt.shape}")
    cam = [_decide(gt, s) for s in BRAKE_SPEEDS]
    out = np.array(pred, np.float64, copy=True)
    pull = np.zeros(pred.shape, dtype=bool)
    for _ in range(4):
        target, pull = _accumulate(out, gt, cam)
        m = np.isfinite(target) & np.isfinite(gt)
        lifted = out.copy()
        lifted[m] = np.maximum(out[m], np.minimum(gt[m], target[m]))
        if np.max(np.abs(lifted - out)) < 0.05:
            out = lifted
            break
        out = lifted
    # The last pass has an empty target once the pixels already clear the brake.
    # The training target is the depth that pass converged to.
    lift = out > pred + 0.05
    return np.where(lift, out, np.nan), pull


def brake_consistency_loss(pred, gt, pull_weight: float = 4.0):
    """One-sided log loss on the brake pixels. ``pred`` and ``gt`` are ``[B,H,W]`` meters."""
    import torch
    import torch.nn.functional as F

    pred_c = pred if tuple(pred.shape[-2:]) == CAPTURE else F.interpolate(
        pred.unsqueeze(1), size=CAPTURE, mode="nearest")[:, 0]
    gt_c = gt if tuple(gt.shape[-2:]) == CAPTURE else F.interpolate(
        gt.unsqueeze(1).float(), size=CAPTURE, mode="nearest")[:, 0]
    terms = []
    for i in range(int(pred_c.shape[0])):
        p = pred_c[i]
        g = gt_c[i]
        with torch.no_grad():
            target, pull = consistency_maps(p.detach().float().cpu().numpy(), g.detach().float().cpu().numpy())
            target_t = torch.as_tensor(target, device=p.device, dtype=p.dtype)
            pull_t = torch.as_tensor(pull, device=p.device)
        lift = torch.isfinite(target_t) & (p > 0.05)
        if bool(lift.any()):
            terms.append(F.relu(torch.log(target_t[lift].clamp(min=0.3)) - torch.log(p[lift].clamp(min=0.3))).mean())
        hold = pull_t & torch.isfinite(g) & (g > 0.05) & (p > g)
        if bool(hold.any()):
            terms.append(float(pull_weight) * F.relu(
                torch.log(p[hold].clamp(min=0.3)) - torch.log(g[hold].clamp(min=0.3))).mean())
    if not terms:
        return pred.sum() * 0.0
    return torch.stack(terms).mean()
