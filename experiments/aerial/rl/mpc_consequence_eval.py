#!/usr/bin/env python3
"""Stage 3: shield-off MPC flight with the consequence-model ensemble.

Every ``--replan-every`` steps: sample one candidate 10-step sequence per family
(same families and macro sampler as the Stage 2 probes), keep those that pass
the hold-altitude rule, score them with the ensemble (mean survival, mean
predicted goal progress) and pick with ``select_candidate`` (the rule fixed on
the training-region held-out set). Execute the first steps of the pick, replan.
No shield, no hand-written turns: the only control logic is the model's choice.

Per route: arrived (within --success-dist of the goal), severe collision (any
collision ends the episode), progress ratio = max(0, d0 - d_final) / route
length, stuck (no 1 m gain on the best distance for --stuck-s seconds).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger("mpc_consequence")


def candidate_side(cands: np.ndarray) -> np.ndarray:
    """+1 / -1 for candidates ending turned (or displaced) to one side, 0 for straight or in-place.

    Yaw and lateral velocity share a sign convention (mirror_batch negates both)."""
    c = np.asarray(cands, np.float64)
    turn, lat = c[..., 3].sum(-1), c[..., 1].sum(-1)
    return np.where(np.abs(turn) > 0.15, np.sign(turn), np.where(np.abs(lat) > 0.2, np.sign(lat), 0.0))


def goal_offset(cands: np.ndarray, bearing: float, dt: float):
    """Angle of each candidate's net horizontal displacement from the goal direction (+ = the +yaw side), and its length.

    Body frame at plan time; +vy points to the +yaw side, the same sense as ``goal_bearing_body``."""
    c = np.asarray(cands, np.float64)
    th = np.cumsum(c[..., 3], -1) * dt
    dx = (c[..., 0] * np.cos(th) - c[..., 1] * np.sin(th)).sum(-1) * dt
    dy = (c[..., 0] * np.sin(th) + c[..., 1] * np.cos(th)).sum(-1) * dt
    return (np.arctan2(dy, dx) - bearing + np.pi) % (2 * np.pi) - np.pi, np.hypot(dx, dy)


def follow_fan(k: int, yaw_limit: float) -> np.ndarray:
    """Fixed yaw-then-forward fan both ways plus full-rate turns in place (yaw_fwd / yaw_only shapes)."""
    seqs = [np.tile([0.6, 0.0, 0.0, 0.0], (k, 1))]
    for sgn in (-1.0, 1.0):
        for frac in (0.5, 1.0):
            for m in (1, 2, 3, 4):
                a = np.zeros((k, 4))
                a[:m, 3], a[:m, 0], a[m:, 0] = sgn * frac * yaw_limit, 0.1, 0.6
                seqs.append(a)
        a = np.zeros((k, 4))
        a[:, 3] = sgn * yaw_limit
        seqs.append(a)
    return np.stack(seqs)


def follow_pick(alpha: np.ndarray, length: np.ndarray, safe: np.ndarray, sigma: float,
                min_len: float = 0.5, cross_tol: float = math.radians(15.0)) -> int:
    """Boundary following: the safe moving candidate heading closest to the goal, crossing to the other side by at
    most ``cross_tol``.

    -1 when no safe candidate moves at least ``min_len``."""
    a = sigma * np.asarray(alpha, np.float64)
    ok = np.asarray(safe, bool) & (np.asarray(length) >= min_len) & (a >= -cross_tol)
    return int(np.argmin(np.where(ok, np.abs(a), np.inf))) if ok.any() else -1


def near_pick(cands: np.ndarray, bearing: float, safe: np.ndarray, prog: np.ndarray, dt: float = 0.2,
              max_deg: float = 30.0, min_len: float = 0.3) -> int:
    """Most progressing safe candidate whose net displacement heads within ``max_deg`` of the goal; -1 if none."""
    alpha, length = goal_offset(cands, bearing, dt)
    ok = np.asarray(safe, bool) & (length >= min_len) & (np.abs(alpha) <= math.radians(max_deg))
    return int(np.argmax(np.where(ok, prog, -np.inf))) if ok.any() else -1


def nopass_pick(cands: np.ndarray, bearing: float, surv: np.ndarray, prog: np.ndarray, allowed: np.ndarray,
                margin: float, floor: float, min_prog: float, dt: float = 0.2, min_len: float = 0.5) -> int:
    """Most progressing moving candidate nearly as safe as the safest allowed one; -1 if none."""
    _, length = goal_offset(cands, bearing, dt)
    allowed = np.asarray(allowed, bool)
    s = np.asarray(surv, np.float64)
    bar = max(float(floor), float(s[allowed].max()) - float(margin))
    ok = allowed & (s >= bar) & (length >= min_len) & (np.asarray(prog) >= min_prog)
    return int(np.argmax(np.where(ok, prog, -np.inf))) if ok.any() else -1


def candidate_waypoints(cands: np.ndarray, state: np.ndarray, k: int) -> np.ndarray:
    """World (x, y, z-up) after each of the first ``k`` per-step body displacements of every candidate, (M, k, 3)."""
    c = np.asarray(cands, np.float64)[:, :int(k)]
    th = float(state[6]) + np.concatenate([np.zeros((len(c), 1)), np.cumsum(c[:, :-1, 3], -1)], -1)
    dx = c[..., 0] * np.cos(th) - c[..., 1] * np.sin(th)
    dy = c[..., 0] * np.sin(th) + c[..., 1] * np.cos(th)
    return (np.asarray(state[:3], np.float64)
            + np.stack([np.cumsum(dx, -1), np.cumsum(dy, -1), np.cumsum(c[..., 2], -1)], -1))


def depth_points(depth: np.ndarray, state: np.ndarray, max_range: float, cam_dz: float = -1.0,
                 hfov_deg: float = 90.0, vfov_deg: float = 58.7, voxel: float = 0.2) -> np.ndarray:
    """World points (x, y, z-up) of a pooled planar depth map closer than ``max_range``, voxel-deduplicated.

    The pooled map squeezes the 16:9 frame to a square, so the two axes get their own focal length."""
    d = np.asarray(depth, np.float64)
    h, w = d.shape
    fx, fy = (w / 2) / math.tan(math.radians(hfov_deg / 2)), (h / 2) / math.tan(math.radians(vfov_deg / 2))
    v, u = np.mgrid[0:h, 0:w]
    ok = np.isfinite(d) & (d > 0.05) & (d < max_range)
    fwd = d[ok]
    right = (u[ok] + 0.5 - w / 2) / fx * fwd
    down = (v[ok] + 0.5 - h / 2) / fy * fwd
    yaw = float(state[6])
    pts = np.stack([state[0] + fwd * math.cos(yaw) - right * math.sin(yaw),
                    state[1] + fwd * math.sin(yaw) + right * math.cos(yaw),
                    state[2] + cam_dz - down], -1)
    return np.unique(np.round(pts / voxel), axis=0) * voxel if len(pts) else pts.reshape(0, 3)


def memory_clear(wps: np.ndarray, here: np.ndarray, pts: np.ndarray, clear_m: float, dz_m: float,
                 slack: float = 0.1) -> np.ndarray:
    """True for candidates that keep ``clear_m`` horizontally from remembered points within ``dz_m``, or, when the
    drone is already closer than that, do not get more than ``slack`` closer than it is now."""
    flat = wps.reshape(-1, 3)
    allp = np.vstack([flat, np.asarray(here, np.float64)[None, :3]])
    lo, hi = allp.min(0) - clear_m, allp.max(0) + clear_m
    pts = pts[np.all((pts[:, :2] >= lo[:2]) & (pts[:, :2] <= hi[:2]), -1)]
    if not len(pts):
        return np.ones(len(wps), bool)

    def clearance(q: np.ndarray) -> np.ndarray:
        dxy = np.linalg.norm(q[:, None, :2] - pts[None, :, :2], axis=-1)
        return np.where(np.abs(q[:, None, 2] - pts[None, :, 2]) < dz_m, dxy, np.inf).min(-1)

    bar = min(clear_m, float(clearance(allp[-1:])[0]) - slack)
    return clearance(flat).reshape(wps.shape[:2]).min(-1) >= bar


def _cam_axes(state: np.ndarray, pts: np.ndarray, cam_dz: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward, image-right, and down of world points in the camera that ``depth_points`` uses."""
    st = np.asarray(state, np.float64)
    q = np.asarray(pts, np.float64)
    yaw = float(st[6])
    dx, dy = q[:, 0] - st[0], q[:, 1] - st[1]
    c, s = math.cos(yaw), math.sin(yaw)
    fwd = c * dx + s * dy
    right = s * dx - c * dy
    down = (st[2] + cam_dz) - q[:, 2]
    return fwd, right, down


def _seen_by_newer(state: np.ndarray, depth: np.ndarray, pts: np.ndarray, hfov_deg: float,
                   vfov_deg: float, cam_dz: float, max_range: float) -> np.ndarray:
    """True where ``pts`` fall on a valid pixel of a newer view, so that view replaces them."""
    d = np.asarray(depth, np.float64)
    h, w = d.shape
    fwd, right, down = _cam_axes(state, pts, cam_dz)
    fx = (w / 2) / math.tan(math.radians(hfov_deg / 2))
    fy = (h / 2) / math.tan(math.radians(vfov_deg / 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.rint(right / fwd * fx + w / 2 - 0.5).astype(int)
        v = np.rint(down / fwd * fy + h / 2 - 0.5).astype(int)
    inside = (fwd > 0.05) & (fwd < max_range) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    seen = np.zeros(len(pts), bool)
    if not inside.any():
        return seen
    vv, uu = v[inside], u[inside]
    pix = d[vv, uu]
    seen[inside] = np.isfinite(pix) & (pix > 0.05) & (pix < max_range)
    return seen


def _segment_gap(a: np.ndarray, b: np.ndarray, pts: np.ndarray) -> float:
    """Minimum horizontal distance from ``pts`` to the segment ``a``–``b``."""
    if len(pts) == 0:
        return math.inf
    a, b = np.asarray(a, np.float64)[:2], np.asarray(b, np.float64)[:2]
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-8:
        return float(np.linalg.norm(pts[:, :2] - a, axis=1).min())
    t = np.clip(((pts[:, 0] - a[0]) * ab[0] + (pts[:, 1] - a[1]) * ab[1]) / denom, 0.0, 1.0)
    proj = a + t[:, None] * ab
    return float(np.linalg.norm(pts[:, :2] - proj, axis=1).min())


def remembered_surface(frames: List[tuple[np.ndarray, np.ndarray]], here: np.ndarray,
                       keep_m: float = 40.0, dz_m: float = 8.0, max_range: float = 40.0,
                       hfov_deg: float = 90.0, vfov_deg: float = 58.7, cam_dz: float = -1.0) -> np.ndarray:
    """World points still standing after the newest view of each direction replaces older ones.

    ``frames`` is oldest first, each ``(depth, state)``. A frame whose camera is more than
    ``keep_m`` from ``here`` is dropped. A point more than ``dz_m`` off the current altitude
    is dropped. An older point that still projects into a newer valid pixel is dropped, so a
    false near reading does not stick once the camera looks there again.
    """
    here = np.asarray(here, np.float64)
    kept: List[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for depth, st in frames:
        st = np.asarray(st, np.float64)
        if math.hypot(float(st[0] - here[0]), float(st[1] - here[1])) > keep_m:
            continue
        pts = depth_points(depth, st, max_range, cam_dz, hfov_deg, vfov_deg)
        if len(pts):
            pts = pts[np.abs(pts[:, 2] - here[2]) < dz_m]
        kept.append((st, np.asarray(depth, np.float64), pts))
    pieces: List[np.ndarray] = []
    for i, (_, _, pts) in enumerate(kept):
        if len(pts) == 0:
            continue
        survive = np.ones(len(pts), bool)
        for st2, depth2, _ in kept[i + 1:]:
            survive &= ~_seen_by_newer(st2, depth2, pts, hfov_deg, vfov_deg, cam_dz, max_range)
            if not survive.any():
                break
        if survive.any():
            pieces.append(pts[survive])
    return np.concatenate(pieces) if pieces else np.zeros((0, 3), np.float64)


def step_seen_gap(frames: List[tuple[np.ndarray, np.ndarray]], state: np.ndarray, cands: np.ndarray,
                  keep_m: float = 40.0, dz_m: float = 8.0, max_range: float = 40.0) -> np.ndarray:
    """Horizontal meters from each candidate's first step to the remembered surface.

    Only the step that will be flown is measured. No remembered surface yields infinity.
    """
    state = np.asarray(state, np.float64)
    pts = remembered_surface(frames, state[:3], keep_m, dz_m, max_range)
    ends = candidate_waypoints(cands, state, 1)[:, 0]
    return np.array([_segment_gap(state[:3], end, pts) for end in ends], np.float64)


def step_seen_clear(frames: List[tuple[np.ndarray, np.ndarray]], state: np.ndarray, cands: np.ndarray,
                    clear_m: float = 1.0, keep_m: float = 40.0, dz_m: float = 8.0,
                    max_range: float = 40.0) -> np.ndarray:
    """True when the first step stays at least ``clear_m`` from the remembered surface."""
    return step_seen_gap(frames, state, cands, keep_m, dz_m, max_range) >= float(clear_m)


def alt_hold_dz(state: np.ndarray, hold_z: Optional[float], hold_gain: float = 0.5,
                hold_max: float = 0.2) -> float:
    """Vertical body step toward ``hold_z``, or 0 when no hold is set."""
    if hold_z is None:
        return 0.0
    return float(np.clip(hold_gain * (float(hold_z) - float(state[2])), -hold_max, hold_max))


def brake_action(state: np.ndarray, step_hz: float, limits: np.ndarray, hold_z: Optional[float] = None,
                 hold_gain: float = 0.5, hold_max: float = 0.2) -> np.ndarray:
    """Per-step body displacement that commands the opposite of the current horizontal velocity, no turn.

    With ``hold_z``, also steer the height toward it: a hard stop pitches the drone back and lifts it ~0.15 m."""
    vx, vy = float(state[3]), float(state[4])
    yaw = float(state[6])
    a = np.zeros(4)
    a[0] = -(vx * math.cos(yaw) + vy * math.sin(yaw)) / step_hz
    a[1] = -(-vx * math.sin(yaw) + vy * math.cos(yaw)) / step_hz
    a[2] = alt_hold_dz(state, hold_z, hold_gain, hold_max)
    return np.clip(a, -limits, limits)


def carrot_yaw_hold(bearing: float, latch: float, move_ok: bool, yaw_cap: float,
                    reverse_rad: float = 0.35) -> tuple[Optional[float], float]:
    """Yaw toward the schematic carrot when forward and goal_arc miss survival.

    Returns ``(None, 0)`` when a forward action already clears the line, so the
    normal selector runs. Otherwise the yaw rate has no forward creep. The sign
    stays until the heading error has clearly crossed to the other side.
    """
    if move_ok:
        return None, 0.0
    cap = abs(float(yaw_cap))
    b = float(bearing)
    side = 0.0 if abs(b) < 0.05 else (1.0 if b > 0.0 else -1.0)
    held = float(latch)
    if held == 0.0:
        held = side
    elif side != 0.0 and side != held and abs(b) >= float(reverse_rad):
        held = side
    if held == 0.0:
        return 0.0, 0.0
    return float(np.clip(held * abs(b), -cap, cap)), held


def stall_yaw(bearing: float, yaw_cap: float) -> float:
    """Yaw toward the goal and stop on it.

    A no-pass stall that keeps turning after the nose is already on the goal
    leaves on that new heading. The command is the remaining bearing, limited
    to ``yaw_cap``, so an aligned nose does not yaw away."""
    cap = abs(float(yaw_cap))
    return float(np.clip(float(bearing), -cap, cap))


def leaves_point(pos: np.ndarray, yaw: float, point: np.ndarray, action: np.ndarray) -> bool:
    """True when the body step that will actually be flown increases distance to ``point``.

    The progress head scores the whole 10-step macro, but only this step is flown. A macro
    that turns back toward the point later can score as progress while this step walks away.
    """
    pos = np.asarray(pos, np.float64)[:2]
    point = np.asarray(point, np.float64)[:2]
    dx, dy = float(action[0]), float(action[1])
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    nxt = pos + np.array([c * dx - s * dy, s * dx + c * dy], np.float64)
    return float(np.linalg.norm(point - nxt)) > float(np.linalg.norm(point - pos)) + 1e-6


def corner_turn(depth: np.ndarray, clearance_m: float = 4.0, open_m: float = 8.0) -> Optional[float]:
    """+1 yaws toward image right when only the image-left side is inside ``clearance_m``.

    The center of the image can be an open gap while the corner stays beside the body.
    Survival then stays above 0.95 and the forward step is the one that gets flown.
    ``None`` when both sides are close, or both are clear.
    """
    d = np.asarray(depth, np.float64)
    if d.ndim != 2 or min(d.shape) < 8:
        return None
    r0, r1 = d.shape[0] // 7, d.shape[0] * 5 // 7
    side = d.shape[1] // 3
    left = d[r0:r1, :side]
    right = d[r0:r1, d.shape[1] - side:]
    if left.size == 0 or right.size == 0:
        return None
    left_m = float(np.nanmin(left))
    right_m = float(np.nanmin(right))
    if not (math.isfinite(left_m) and math.isfinite(right_m)):
        return None
    if left_m < float(clearance_m) and right_m >= float(open_m):
        return 1.0
    if right_m < float(clearance_m) and left_m >= float(open_m):
        return -1.0
    return None


def open_turn_sign(depth: np.ndarray, cap: float = 10.0) -> float:
    """+1 (yaw rate > 0 turns toward the image right) when the right half of the depth image is more open, else -1."""
    col = np.minimum(np.asarray(depth, np.float64).min(0), cap)
    h = col.shape[0] // 2
    return 1.0 if col[h:].mean() > col[:h].mean() else -1.0


def cruise_yaw_cap(bearing: float, yaw_cap: float, trim_yaw: float = 0.0, trim_rad: float = 0.0) -> float:
    """A small heading error turns at ``trim_yaw``. A large one uses ``yaw_cap``.

    ``yaw_cap`` on an 8° error finishes the turn in one or two steps and then flies the new
    heading, which is how a long straight leg walks out to the side and corners back late.
    The shallow cap spreads that same correction into an arc."""
    cap = abs(float(yaw_cap))
    if trim_yaw > 0 and trim_rad > 0 and abs(float(bearing)) < float(trim_rad):
        return min(cap, abs(float(trim_yaw)))
    return cap


def goal_arc(bearing: float, k: int, dx: float, yaw_cap: float) -> np.ndarray:
    """Cruise forward while yawing toward the goal at up to ``yaw_cap`` rad/step, then straight.

    The whole horizon is what repeated one-step replans of this same rule would fly, so the
    consequence model scores the arc it will actually execute. A pure forward step while the
    nose is off the goal swings the bearing further out; this candidate is the one that can
    close that error without stopping to turn."""
    a = np.zeros((int(k), 4), dtype=np.float64)
    left = float(bearing)
    cap = abs(float(yaw_cap))
    for t in range(int(k)):
        step = float(np.clip(left, -cap, cap))
        a[t, 0] = float(dx)
        a[t, 3] = step
        left -= step
    return a


def velocity_yaw_limit_rad(speed_mps: float, max_accel_mps2: float, dt: float) -> float:
    """Largest yaw step that keeps the nose with the velocity.

    Lateral acceleration can rotate a velocity vector by ``a dt / v`` in one
    step. A faster yaw swings the depth band onto a surface the vehicle is not
    yet flying toward.
    """
    speed = abs(float(speed_mps))
    if speed < 1.0 or float(max_accel_mps2) <= 0.0 or float(dt) <= 0.0:
        return float("inf")
    return float(max_accel_mps2) * float(dt) / speed


def spread_yaw_to_velocity(seq: np.ndarray, yaw_max: float) -> np.ndarray:
    """Move yaw that exceeds ``yaw_max`` onto the following steps.

    A goal turn sampled at the action limit puts the whole bearing on the first
    step. At 80 m/s that is an 18° snap, and the velocity can rotate about 3°.
    The horizon still turns through the same angle, one flyable step at a time.
    """
    a = np.array(seq, dtype=np.float64, copy=True)
    if not math.isfinite(float(yaw_max)) or float(yaw_max) <= 0.0:
        return a
    cap = abs(float(yaw_max))
    carry = 0.0
    for t in range(len(a)):
        left = float(a[t, 3]) + carry
        step = float(np.clip(left, -cap, cap))
        a[t, 3] = step
        carry = left - step
    return a


def smooth_turn(seq: np.ndarray, move_dx: float, yaw_cap: float) -> np.ndarray:
    """Keep a turn candidate moving: yawing steps advance at least ``move_dx`` and yaw at most ``yaw_cap``.

    Replan-every-step only flies the first action. The sampled turn puts the yaw there and the
    forward motion later, so the flown step is a stop-and-spin. This is the same turn, scored
    as an arc."""
    a = np.array(seq, dtype=np.float64, copy=True)
    yawing = np.abs(a[:, 3]) > 1e-3
    if move_dx > 0:
        a[yawing, 0] = np.maximum(a[yawing, 0], float(move_dx))
    if yaw_cap > 0:
        a[yawing, 3] = np.clip(a[yawing, 3], -abs(float(yaw_cap)), abs(float(yaw_cap)))
    return a


def hold_straight(names: List[str], surv: np.ndarray, score: np.ndarray, allowed: np.ndarray,
                  chosen: int, surv_min: float, margin: float) -> int:
    """Stay on a passing straight candidate unless the alternative beats it by ``margin``.

    Ties and sub-margin gains are what turned a safe line into the graze on SM_NYCB_578."""
    if margin <= 0 or names[chosen] == "fwd":
        return int(chosen)
    fwd = [i for i, name in enumerate(names)
           if name == "fwd" and bool(allowed[i]) and float(surv[i]) >= float(surv_min)]
    if not fwd:
        return int(chosen)
    i = fwd[0]
    if float(score[chosen]) - float(score[i]) < float(margin):
        return i
    return int(chosen)


def fit_slide(dx: float, dy: float, max_deg: float) -> tuple:
    """Shrink the lateral step so the slide stays inside the camera view.

    A 45 deg slide is thrown out by the 35 deg visibility gate, so it can never
    be selected. The forward step is kept and the sideways step is reduced."""
    dx, dy = abs(float(dx)), abs(float(dy))
    if dx <= 1e-6 or max_deg <= 0 or max_deg >= 89:
        return dx, dy
    cap = dx * math.tan(math.radians(float(max_deg)))
    return dx, min(dy, cap)


def open_slide(side: float, k: int, dx: float, dy: float, yaw: float) -> np.ndarray:
    """Move toward the open image side while yawing that way.

    Body +y is left and a positive yaw turns toward image right, so the slide's
    lateral step is the opposite sign of ``side``. The consequence model scores
    this the same way as every other candidate."""
    a = np.zeros((int(k), 4), dtype=np.float64)
    a[:, 0] = float(dx)
    a[:, 1] = -float(side) * float(dy)
    a[:, 3] = float(side) * float(yaw)
    return a


def prefer_motion(names: List[str], cands: np.ndarray, surv: np.ndarray, allowed: np.ndarray,
                  chosen: int, surv_min: float, min_step: float = 0.3) -> int:
    """Replace a stop-turn with a passing step that actually moves.

    The progress head scores the whole 10-step macro, but only step 0 is flown.
    A yaw-in-place can win that score and the aircraft stops. A forward or slide
    step that already clears the survival threshold is the one to fly."""
    cands = np.asarray(cands, np.float64)
    step0 = np.linalg.norm(cands[:, 0, :2], axis=1)
    if float(step0[chosen]) >= float(min_step):
        return int(chosen)
    movers = [i for i in range(len(names))
              if bool(allowed[i]) and float(surv[i]) >= float(surv_min) and float(step0[i]) >= float(min_step)]
    if not movers:
        return int(chosen)
    return int(max(movers, key=lambda i: (float(surv[i]), float(step0[i]))))


def prefer_safer_turn(names: List[str], cands: np.ndarray, surv: np.ndarray, allowed: np.ndarray,
                      chosen: int, surv_min: float, sag: float, min_step: float = 0.3) -> int:
    """When straight flight still passes but its survival has sagged, take a safer moving turn.

    The progress head scores the whole horizon, so a turn that leaves the goal ray ends a meter
    or two farther away and loses to straight flight. In front of a facade that straight step is
    the one about to fail. A yaw_fwd or goal_turn_fwd that still clears the survival line and is
    moving replaces it. A yaw-in-place does not: its survival is high because it does not move."""
    if sag <= 0 or names[int(chosen)] not in ("fwd", "goal_arc"):
        return int(chosen)
    surv = np.asarray(surv, np.float64)
    cands = np.asarray(cands, np.float64)
    straight = float(surv[int(chosen)])
    if straight < float(surv_min) or straight >= float(sag):
        return int(chosen)
    step0 = np.linalg.norm(cands[:, 0, :2], axis=1)
    turns = [i for i, name in enumerate(names)
             if name in ("yaw_fwd", "goal_turn_fwd") and bool(allowed[i])
             and float(surv[i]) >= float(surv_min) and float(surv[i]) > straight
             and float(step0[i]) >= float(min_step)]
    if not turns:
        return int(chosen)
    return int(max(turns, key=lambda i: (float(surv[i]), float(step0[i]))))


def side_arc(sign: float, k: int, dx: float, yaw: float) -> np.ndarray:
    """Forward arc yawing to one image side for the whole horizon.

    Positive ``sign`` yaws toward image right. The consequence model scores this arc; only the
    first step is flown when the planner replans every step."""
    a = np.zeros((int(k), 4), dtype=np.float64)
    a[:, 0] = float(dx)
    a[:, 3] = math.copysign(abs(float(yaw)), float(sign))
    return a


def forward_clear_m(depth: np.ndarray) -> float:
    """Minimum depth in the central patch of a pooled depth image.

    Side buildings stay out of this patch. A wall on the nose does not.
    """
    d = np.asarray(depth, np.float64)
    if d.ndim != 2 or min(d.shape) < 8:
        return 0.0
    r0, r1 = d.shape[0] // 4, 3 * d.shape[0] // 4
    c0, c1 = d.shape[1] // 3, 2 * d.shape[1] // 3
    patch = d[r0:r1, c0:c1]
    if patch.size == 0 or not np.isfinite(patch).any():
        return 0.0
    return float(np.nanmin(patch))


def upper_halves(depth: np.ndarray):
    """Mean depth of the upper image-left and upper image-right, or ``(None, None)``."""
    d = np.asarray(depth, np.float64)
    if d.ndim != 2 or d.shape[0] < 2 or d.shape[1] < 2:
        return None, None
    upper = d[: d.shape[0] // 2]
    mid = upper.shape[1] // 2
    right = float(np.nanmean(upper[:, mid:]))
    left = float(np.nanmean(upper[:, :mid]))
    if not (math.isfinite(right) and math.isfinite(left)):
        return None, None
    return left, right


def gap_turn_sign(depth: np.ndarray) -> float:
    """+1 when the upper image-right is farther than the upper image-left.

    Column-min openness calls a street canyon open, because its nearest pixel is far, and calls
    the sky beside a facade blocked, because the roofline is close. The upper half is the gap.
    A flat upper image defaults to image right."""
    left, right = upper_halves(depth)
    if left is None or abs(right - left) <= 1e-3:
        return 1.0
    return 1.0 if right > left else -1.0


def upper_gap_sign(depth: np.ndarray, min_ratio: float = 0.10):
    """+1 or -1 when one upper half is farther by ``min_ratio`` of the nearer mean.

    ``None`` means the upper image does not show a side, so a detour must not start."""
    left, right = upper_halves(depth)
    if left is None:
        return None
    near = min(left, right)
    if near <= 1e-6 or abs(right - left) / near < float(min_ratio):
        return None
    return 1.0 if right > left else -1.0


def choose_skirt_side(surv_left: float, surv_right: float, tie_sign: float, margin: float = 0.02) -> float:
    """Pick the side arc with higher survival. A gap under ``margin`` defers to ``tie_sign``."""
    if abs(float(surv_right) - float(surv_left)) < float(margin):
        return 1.0 if float(tie_sign) >= 0 else -1.0
    return 1.0 if float(surv_right) > float(surv_left) else -1.0


def skirt_tie(surv_left: float, surv_right: float, surv_min: float, margin: float = 0.03) -> bool:
    """True when both side arcs clear survival and neither leads by ``margin``.

    One arc under ``surv_min`` is not a tie: the billboard case stays with the consequence
    picker. A wider survival gap is a real preference and stays there too. The upper image
    chooses the side."""
    left, right = float(surv_left), float(surv_right)
    if not (math.isfinite(left) and math.isfinite(right)):
        return False
    return abs(right - left) < float(margin) and min(left, right) >= float(surv_min)


def skirt_hold(held: float, yawed: float, yaw_cap: float, proposal: float, flips: int,
               max_flips: int = 1) -> tuple:
    """Return ``(side, flips, gave_up)``.

    The first call takes ``proposal``. That side is held until the nose has yawed ``yaw_cap``.
    The model may then switch once. A second cap, or the same side still losing, gives up."""
    if float(held) == 0.0:
        return float(proposal), int(flips), False
    if abs(float(yawed)) < float(yaw_cap):
        return float(held), int(flips), False
    if int(flips) >= int(max_flips) or float(proposal) == float(held):
        return 0.0, int(flips), True
    return float(proposal), int(flips) + 1, False


def skirt_gate(goal_open: bool, far: bool, closed_n: int, open_n: int, held: float, gave_up: bool,
               release: int, start: bool = False) -> tuple:
    """Return ``(skirt, clear, closed_n, open_n)``.

    ``start`` is a near tie between two side arcs that both clear survival, broken by the
    upper image. A decisive side preference does not start a detour. Once started, that
    side is held while the goal direction stays closed. After ``release`` open steps the nose
    goes back to alignment. Giving up on the yaw cap stays down until the goal has been open,
    so one closed step cannot restart the cap.
    """
    if not far:
        return False, True, 0, 0
    if goal_open:
        closed_n = 0
        open_n = int(open_n) + 1
        if float(held) != 0.0 and not gave_up and open_n < int(release):
            return True, False, closed_n, open_n
        if gave_up and open_n < int(release):
            return False, False, closed_n, open_n
        return False, True, closed_n, 0
    closed_n = int(closed_n) + 1
    open_n = 0
    if gave_up:
        return False, False, closed_n, open_n
    if float(held) != 0.0 or start:
        return True, False, closed_n, open_n
    return False, False, closed_n, open_n


def choose_align(names: List[str], surv: np.ndarray, allowed: np.ndarray, bearing: float,
                 surv_min: float, align_rad: float, slack: float = 0.02) -> int:
    """Pull the nose back with goal_arc once the heading error exceeds ``align_rad``.

    Straight flight while the nose is off the goal swings the bearing further out. Take the
    arc when it survives and is about as safe as going straight. A clearly less safe arc is
    left to the normal pick."""
    if align_rad <= 0 or abs(float(bearing)) < float(align_rad):
        return -1
    arcs = [i for i, name in enumerate(names)
            if name == "goal_arc" and bool(allowed[i]) and float(surv[i]) >= float(surv_min)]
    if not arcs:
        return -1
    i = max(arcs, key=lambda k: float(surv[k]))
    fwds = [j for j, name in enumerate(names)
            if name == "fwd" and bool(allowed[j]) and float(surv[j]) >= float(surv_min)]
    if fwds and float(surv[i]) + float(slack) < float(surv[fwds[0]]):
        return -1
    return int(i)


def choose_near(names: List[str], cands: np.ndarray, surv: np.ndarray, allowed: np.ndarray,
                bearing: float, surv_min: float, min_dx: float = 0.3) -> int:
    """One moving step toward the goal. Only step 0 is flown, so the 10-step net heading is ignored."""
    cands = np.asarray(cands, np.float64)
    passing = [i for i in range(len(names)) if bool(allowed[i]) and float(surv[i]) >= float(surv_min)]
    if not passing:
        return -1
    bearing = float(bearing)

    def dx(i: int) -> float:
        return float(cands[i, 0, 0])

    def closure(i: int) -> float:
        return bearing * float(cands[i, 0, 3])

    for name in ("near_arc", "goal_arc"):
        preferred = [i for i in passing if names[i] == name and dx(i) >= min_dx]
        if preferred:
            return int(max(preferred, key=lambda i: (closure(i), float(surv[i]))))
    movers = [i for i in passing if dx(i) >= min_dx and closure(i) > 0.0]
    if not movers:
        return -1
    return int(max(movers, key=lambda i: (closure(i), dx(i))))


def follow_side_choice(alpha: np.ndarray, length: np.ndarray, safe: np.ndarray, clear: np.ndarray, bearing: float) -> float:
    """Side whose strictly-on-side best candidate heads closer to the goal; ties go to the larger predicted clearance."""
    best = {}
    for sd in (-1.0, 1.0):
        i = follow_pick(alpha, length, safe, sd, cross_tol=0.0)
        if i >= 0:
            best[sd] = (abs(float(alpha[i])), -float(clear[i]))
    if not best:
        return 1.0 if bearing >= 0 else -1.0
    return min(best, key=best.get)


def polyline_lookahead(poly: np.ndarray, xy: np.ndarray, s_cursor: float, ahead_m: float):
    """Point on ``poly`` that is ``ahead_m`` past the vehicle's forward projection.

    The search stays inside a short arc ahead of ``s_cursor``, so a later
    crossing of the route cannot skip the vehicle forward. The cursor never
    moves backward. Returns the aim point, the updated cursor, and the aim arc length.
    """
    poly = np.asarray(poly, np.float64)
    xy = np.asarray(xy, np.float64)[:2]
    seg = np.diff(poly[:, :2], axis=0)
    seglen = np.linalg.norm(seg, axis=1)
    s_vert = np.concatenate([[0.0], np.cumsum(seglen)])
    total = float(s_vert[-1]) if len(s_vert) else 0.0
    window = max(float(ahead_m) * 4.0, 40.0)
    best_d, best_s = 1e18, float(s_cursor)
    for i, length in enumerate(seglen):
        if float(s_vert[i]) > float(s_cursor) + window:
            break
        if length < 1e-6 or float(s_vert[i + 1]) < float(s_cursor):
            continue
        t0 = 0.0 if float(s_vert[i]) >= float(s_cursor) else (float(s_cursor) - float(s_vert[i])) / float(length)
        t = float(np.dot(xy - poly[i, :2], seg[i]) / (float(length) * float(length)))
        t = min(1.0, max(t0, t))
        proj = poly[i, :2] + t * seg[i]
        dist = float(np.hypot(proj[0] - xy[0], proj[1] - xy[1]))
        if dist < best_d:
            best_d = dist
            best_s = float(s_vert[i] + t * float(length))
    cursor = max(float(s_cursor), best_s)
    target = min(total, cursor + float(ahead_m))
    j = int(np.searchsorted(s_vert, target, side="right") - 1)
    j = max(0, min(j, max(len(seglen) - 1, 0)))
    length = float(seglen[j]) if len(seglen) else 0.0
    t = 0.0 if length < 1e-6 else (target - float(s_vert[j])) / length
    t = min(1.0, max(0.0, t))
    nxt = min(j + 1, len(poly) - 1)
    point = poly[j] * (1.0 - t) + poly[nxt] * t
    return point, cursor, target


def aim_at_range(origin_xy: np.ndarray, steer, distance_m: float, z: float) -> np.ndarray:
    """Point along the steer direction, ``distance_m`` from the vehicle.

    The lookahead point supplies direction only. Speed scoring uses the
    remaining route length, so a short steer point is not the destination.
    """
    origin = np.asarray(origin_xy, np.float64)[:2]
    steer_a = np.asarray(steer, np.float64)
    delta = steer_a[:2] - origin
    norm = float(np.hypot(delta[0], delta[1]))
    dist = max(0.0, float(distance_m))
    if norm < 1e-3 or dist <= norm + 1e-6:
        if steer_a.shape[0] > 2:
            return np.array([steer_a[0], steer_a[1], steer_a[2]], np.float64)
        return np.array([origin[0], origin[1], float(z)], np.float64)
    step = delta / norm
    return np.array([origin[0] + step[0] * dist, origin[1] + step[1] * dist, float(z)], np.float64)


def survival_at_distance(surv: np.ndarray, cands: np.ndarray, dist_m: float) -> np.ndarray:
    """Survival through the first step whose horizontal travel reaches ``dist_m``.

    A candidate that never covers ``dist_m`` keeps its horizon-end survival.
    ``dist_m <= 0`` is the horizon end for every candidate.
    """
    surv = np.asarray(surv, np.float64)
    if surv.ndim == 1 or float(dist_m) <= 0.0:
        return surv if surv.ndim == 1 else surv[..., -1]
    step = np.hypot(np.asarray(cands, np.float64)[..., 0], np.asarray(cands, np.float64)[..., 1])
    cum = np.cumsum(step, axis=1)
    reached = cum >= float(dist_m)
    idx = np.where(reached.any(axis=1), np.argmax(reached, axis=1), surv.shape[1] - 1)
    return surv[np.arange(surv.shape[0]), idx]


def speed_ladder(horizon: int, max_dx: float) -> List[tuple]:
    """Straight speeds and shallow arcs inside the trained forward range.

    Straight steps are 1–5 m. Arcs are 3–5 m/step at ±0.03 and ±0.06 rad/step,
    enough to move tens of metres off a facade inside the 100 m horizon.
    """
    out: List[tuple] = []
    speeds = [s for s in (1.0, 2.0, 3.0, 4.0, 5.0) if s <= float(max_dx) + 1e-6]
    for dx in speeds:
        a = np.zeros((horizon, 4), np.float64)
        a[:, 0] = dx
        out.append((f"spd_{dx:.0f}", a))
    for dx in speeds:
        if dx < 3.0:
            continue
        for yaw in (0.03, 0.06):
            for sign in (-1.0, 1.0):
                a = np.zeros((horizon, 4), np.float64)
                a[:, 0] = dx
                a[:, 3] = sign * yaw
                tag = "p" if sign > 0 else "m"
                out.append((f"arc_{dx:.0f}_{tag}{yaw:.2f}", a))
    return out


def approach_dx_cap(distance_m: float, radius_m: float, gain: float, dt: float, fwd_cap: float) -> float:
    """Horizontal command allowed on the next step inside the approach radius.

    ``radius_m <= 0`` or a goal beyond the radius leaves ``fwd_cap`` unchanged.
    Inside, speed is ``gain`` m/s per metre still to go, and at least one 0.5 m
    step so the short goal-aimed candidates remain available.
    """
    if float(radius_m) <= 0.0 or float(distance_m) > float(radius_m):
        return float(fwd_cap)
    speed = max(0.5 / float(dt), float(gain) * float(distance_m))
    return min(float(fwd_cap), speed * float(dt))


def approach_sequences(bearing: float, horizon: int, yaw_lim: float,
                       distances=(0.5, 1.0, 1.5, 2.0)) -> List[tuple]:
    """Yaw toward the goal, then hold a fixed 0.5–2 m step for the rest of the horizon."""
    out: List[tuple] = []
    for dx in distances:
        a = np.zeros((int(horizon), 4), np.float64)
        left = float(bearing)
        for t in range(int(horizon)):
            step = float(np.clip(left, -float(yaw_lim), float(yaw_lim)))
            if abs(left) > 0.05:
                a[t, 3] = step
                a[t, 0] = min(float(dx), 0.5)
                left -= step
            else:
                a[t, 0] = float(dx)
        out.append((f"app_{dx:.1f}", a))
    return out


def closest_progress(cands: np.ndarray, state: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Negative closest approach to the goal along each open-loop candidate.

    Higher is better, the same direction as the model's horizon-end progress.
    """
    wps = candidate_waypoints(cands, state, int(np.asarray(cands).shape[1]))
    dist = np.linalg.norm(wps - np.asarray(goal, np.float64)[None, None, :], axis=-1)
    return -dist.min(axis=1)


def bleed_horizontal(action: np.ndarray, state: np.ndarray, speed_cap: float, dt: float) -> np.ndarray:
    """Scale the horizontal command so the lagged speed stays within ``speed_cap``.

    Direction, yaw and vertical are unchanged, so the step stays inside the
    candidate depth-pick already accepted. A zero command still coasts at half
    speed; that is the simulator's own response.
    """
    a = np.asarray(action, np.float64).copy()
    vx, vy, yaw = float(state[3]), float(state[4]), float(state[6])
    c, s = math.cos(yaw), math.sin(yaw)
    cvx = (c * float(a[0]) - s * float(a[1])) / float(dt)
    cvy = (s * float(a[0]) + c * float(a[1])) / float(dt)

    def speed_after(k: float) -> float:
        nx = vx + 0.5 * (k * cvx - vx)
        ny = vy + 0.5 * (k * cvy - vy)
        return math.hypot(nx, ny)

    if speed_after(1.0) <= float(speed_cap):
        return a
    lo, hi = 0.0, 1.0
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        if speed_after(mid) > float(speed_cap):
            hi = mid
        else:
            lo = mid
    a[0] *= lo
    a[1] *= lo
    return a


def model_prev(prev: np.ndarray, fwd_cap: float, limits: np.ndarray) -> np.ndarray:
    """Copy of the previous command inside the range the 25 m/s model trained on.

    A brake legally commands a negative forward step. Training actions never go
    below zero, and this network uses that vector as its only speed cue. The
    executed brake is left unchanged; only the copy scored on the next step is
    clamped. ``fwd_cap <= 0`` returns the vector untouched, so the frozen 1 m
    recipe is unchanged.
    """
    a = np.asarray(prev, np.float32).copy()
    if float(fwd_cap) <= 0.0:
        return a
    lim = np.asarray(limits, np.float32)
    a[0] = np.clip(a[0], 0.0, float(fwd_cap))
    a[1] = np.clip(a[1], -float(lim[1]), float(lim[1]))
    a[2] = np.clip(a[2], -float(lim[2]), float(lim[2]))
    a[3] = np.clip(a[3], -float(lim[3]), float(lim[3]))
    return a


def parse_da3_hw(text: str):
    """``672x378`` → ``(height, width)``. Empty keeps the checkpoint size."""
    raw = str(text or "").strip().lower()
    if not raw:
        return None
    w_s, h_s = raw.split("x")
    width, height = int(w_s), int(h_s)
    if width % 14 or height % 14 or width < 14 or height < 14:
        raise SystemExit(f"DA3 size must be multiples of 14, got {width}x{height}")
    return height, width


def parse_da3_meter(text: str):
    """``scale,exponent`` for a larger DA3 grid. Empty keeps the 224 median match."""
    raw = str(text or "").strip()
    if not raw:
        return None
    scale_s, exp_s = raw.split(",")
    scale, exponent = float(scale_s), float(exp_s)
    if scale <= 0.0 or exponent <= 0.0:
        raise SystemExit(f"DA3 meter scale and exponent must be positive, got {raw}")
    return scale, exponent


def pool_model_depth(depth: np.ndarray, cover: bool) -> np.ndarray:
    """56x56 min pool. ``cover`` stretches up to a multiple of 56 so the bottom row is kept."""
    d = np.asarray(depth, np.float32)
    if cover:
        import cv2
        th = int(math.ceil(d.shape[0] / 56) * 56)
        tw = int(math.ceil(d.shape[1] / 56) * 56)
        if d.shape[0] != th or d.shape[1] != tw:
            d = cv2.resize(d, (tw, th), interpolation=cv2.INTER_NEAREST)
    from experiments.aerial.rl.collect_consequence_dataset import pool_min as _pool_min
    return _pool_min(d)


def capture_depth(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize a depth map onto the capture grid without smoothing the near edge."""
    img = np.asarray(image, np.float32)
    if img.shape == (int(height), int(width)):
        return img
    import cv2

    return cv2.resize(img, (int(width), int(height)), interpolation=cv2.INTER_NEAREST)


def capture_depth_min(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Shrink a depth map onto the capture grid and keep the nearest source pixel.

    Nearest-neighbour resize can skip the pixel that sets the forward line, and
    the line then reads long. Each capture cell keeps the minimum of the source
    pixels that land in it.
    """
    img = np.asarray(image, np.float32)
    width, height = int(width), int(height)
    if img.shape == (height, width):
        return img
    h, w = img.shape[:2]
    ys = np.minimum((np.arange(h) * height) // h, height - 1)
    xs = np.minimum((np.arange(w) * width) // w, width - 1)
    out = np.full((height, width), np.inf, np.float32)
    valid = np.isfinite(img) & (img > 0.05)
    idx = (ys[:, None] * width + xs[None, :]).reshape(-1)
    vals = np.where(valid, img, np.inf).reshape(-1)
    np.minimum.at(out.reshape(-1), idx, vals)
    return out


def depth_prefix_ok(
    cands: np.ndarray, depth: np.ndarray, state: np.ndarray, hfov_deg: float, vfov_deg: float,
    body_radius_m: float, dt: float, vel_response: float = 0.5, n_steps: int = 2,
    half_deg: float = 8.0, up_deg: Optional[float] = None, max_accel_mps2: float = 0.0,
    max_brake_steps: int = 200, trust_m: float = 0.0,
) -> np.ndarray:
    """True when the first lagged steps stay inside the depth-block window.

    With ``max_accel_mps2`` > 0 the velocity follows the env's capped response,
    and after the ``n_steps`` prefix the check continues with a full brake
    until the speed is gone. Every coast segment, viewed in the current camera
    from where it starts, must pass the same window.
    ``trust_m`` > 0 stops the brake check once the coast is that far out; the
    map speed cap covers the rest of the stop.

    The tested segment is the one ``CarlaEnv.step`` will fly: velocity moves
    halfway from its current value to the command. A small strafe while still
    moving fast is therefore tested along that coast, not along the command.
    Both segments are viewed in the current camera, the second from where the
    first ends. The test is ``CarlaEnv._depth_block``'s ``motion_allow_m``.
    """
    from experiments.aerial.rl.env.carla_env import camera_points, motion_allow_m, response_velocity

    cands = np.asarray(cands, np.float64)
    st = np.asarray(state, np.float64)
    ok = np.ones(len(cands), dtype=bool)
    a = float(vel_response)
    points = camera_points(depth, hfov_deg, vfov_deg)
    cap = float(max_accel_mps2)
    for i, seq in enumerate(cands):
        vx, vy, vz = float(st[3]), float(st[4]), float(st[5])
        yaw = float(st[6])
        yaw_cam = yaw
        at = np.zeros(3)
        prefix = min(int(n_steps), len(seq))
        total = prefix + (int(max_brake_steps) if cap > 0.0 else 0)
        for t in range(total):
            if t < prefix:
                dx, dy, dz, dyaw = (float(seq[t, k]) for k in range(4))
            else:
                if vx * vx + vy * vy + vz * vz < 0.05 ** 2:
                    break
                if trust_m > 0.0 and float(np.linalg.norm(at)) > float(trust_m):
                    break
                dx = dy = dz = dyaw = 0.0
            c, s = math.cos(yaw), math.sin(yaw)
            cmd = ((c * dx - s * dy) / dt, (s * dx + c * dy) / dt, dz / dt)
            if cap > 0.0:
                vx, vy, vz = (float(v) for v in response_velocity((vx, vy, vz), cmd, a, dt, cap))
            else:
                vx = vx + a * (cmd[0] - vx)
                vy = vy + a * (cmd[1] - vy)
                vz = vz + a * (cmd[2] - vz)
            sx, sy, sz = vx * dt, vy * dt, vz * dt
            cc, ss = math.cos(yaw_cam), math.sin(yaw_cam)
            fwd, right = cc * sx + ss * sy, -ss * sx + cc * sy
            seg = math.sqrt(fwd * fwd + right * right + sz * sz)
            if seg >= 0.05:
                allow = motion_allow_m(depth, fwd, right, sz, hfov_deg, vfov_deg, body_radius_m,
                                       points=points - at if t else points)
                if seg > allow:
                    ok[i] = False
                    break
            at = at + np.array([fwd, right, sz])
            yaw += dyaw
    return ok


# Speeds at or under this stay on the existing depth brake. Faster commands
# need the stopping line: the body tube along the current velocity, long
# enough for a 2 g stop. The simulator camera is recorded beside it and does
# not grant or refuse the command.
RELEASED_MPS = 25.0


def stop_distance_m(speed_mps: float) -> float:
    """Metres to stop from ``speed_mps`` at 2 g: v² / (4 g)."""
    from experiments.aerial.rl.env.carla_env import G_MPS2

    v = float(speed_mps)
    return (v * v) / (4.0 * G_MPS2)


def goal_stop_clearance_m(distance_m: float, speed_mps: float, dt: float) -> float:
    """Metres left for a 2 g stop after this step's travel at the current speed."""
    return max(0.0, float(distance_m) - max(0.0, float(speed_mps)) * float(dt))


def next_turn_distance_m(poly: np.ndarray, xy: np.ndarray, min_turn_rad: float = math.radians(20.0)) -> float:
    """Arc length from ``xy`` to the next polyline vertex that turns at least ``min_turn_rad``.

    A route with no such vertex is unlimited. This reads the mission polyline, not a map.
    """
    poly = np.asarray(poly, np.float64)[:, :2]
    if len(poly) < 3:
        return float("inf")
    seg = np.diff(poly, axis=0)
    heading = np.arctan2(seg[:, 1], seg[:, 0])
    turn = np.abs((np.diff(heading) + math.pi) % (2.0 * math.pi) - math.pi)
    s_vert = np.cumsum(np.linalg.norm(seg, axis=1))[:-1]
    from experiments.aerial.rl.map_speed import path_progress

    s_here = float(path_progress(np.asarray(xy, np.float64).reshape(1, -1), poly, lateral_weight=0.0)[0])
    ahead = (turn >= float(min_turn_rad)) & (s_vert + 1e-6 >= s_here)
    if not np.any(ahead):
        return float("inf")
    return max(0.0, float(s_vert[np.flatnonzero(ahead)[0]] - s_here))


def corner_speed_limit_mps(
    distance_m: float, speed_mps: float, dt: float, max_accel_mps2: float, floor_mps: float = RELEASED_MPS,
) -> float:
    """Fastest command that can still brake at ``max_accel_mps2`` to ``floor_mps`` by a turn.

    The turn distance is shortened by one step at the current speed. No turn means no cap.
    """
    if not math.isfinite(float(distance_m)):
        return float("inf")
    room = max(0.0, float(distance_m) - max(0.0, float(speed_mps)) * float(dt))
    return math.sqrt(float(floor_mps) ** 2 + 2.0 * float(max_accel_mps2) * room)


def speed_cap_mps(clear_m: float) -> float:
    """Fastest speed whose 2 g stop fits in ``clear_m``. Unseen is unlimited."""
    if not math.isfinite(float(clear_m)):
        return float("inf")
    from experiments.aerial.rl.env.carla_env import G_MPS2

    return math.sqrt(max(0.0, float(clear_m)) * 4.0 * G_MPS2)


def stopping_line_clearance_m(
    depth: np.ndarray, state: np.ndarray, hfov_deg: float, vfov_deg: float, body_radius_m: float,
) -> float:
    """Metres along the current velocity until the body tube meets a surface.

    The tube radius is the body plus the same 1 m margin the depth block uses.
    Below 1 m/s the line is the nose, because the velocity heading is not a
    direction yet. A surface off that ray, including the upper edge of the
    old forward window, does not shorten it. A pooled cell that covers the
    axis counts at its own range, so a far plane narrower than the tube is a
    finite distance and can permit a faster command.
    """
    from experiments.aerial.rl.env.carla_env import TUBE_MARGIN_M, TUBE_POOL, camera_points, tube_clearance_m

    st = np.asarray(state, np.float64)
    vx, vy, vz = float(st[3]), float(st[4]), float(st[5])
    yaw = float(st[6])
    c, s = math.cos(yaw), math.sin(yaw)
    fwd, right = c * vx + s * vy, -s * vx + c * vy
    if math.sqrt(fwd * fwd + right * right + vz * vz) < 1.0:
        direction = (1.0, 0.0, 0.0)
    else:
        direction = (fwd, right, vz)
    image = np.asarray(depth)
    points = camera_points(image, float(hfov_deg), float(vfov_deg))
    h, w = image.shape[:2]
    fu = (w / 2.0) / math.tan(math.radians(float(hfov_deg)) / 2.0)
    fv = (h / 2.0) / math.tan(math.radians(float(vfov_deg)) / 2.0)
    # Half-diagonal of the pooled cell. The axis sits on the corner between
    # cells, so a half-width circle misses the far plane.
    tan_half = math.hypot(TUBE_POOL / 2.0 / fu, TUBE_POOL / 2.0 / fv)
    return tube_clearance_m(points, direction, float(body_radius_m) + TUBE_MARGIN_M, tan_half)


def level_band_m(depth: np.ndarray, hfov_deg: float, vfov_deg: float) -> float:
    """Nearest depth inside ±4° of the nose, level with the camera.

    The velocity tube misses a tower a few degrees off the current heading.
    The ±8° window also sees roofs beside an open corridor and would forbid
    100 m/s there. Four degrees catches the tower at the braking point and
    leaves that corridor open.
    """
    from experiments.aerial.rl.env.carla_env import image_clearance_m

    return image_clearance_m(depth, 0.0, 0.0, float(hfov_deg), float(vfov_deg), 4.0, 4.0)


def trusted_stop_line_m(
    clear_m: float, prev_m: Optional[float], flown_m: float, turn_deg: float,
    near_m: float = 160.0, long_run: int = 0, close_run: int = 0,
) -> tuple:
    """Hold the previous line when a small turn makes this reading jump farther.

    Inside ``near_m`` the hold chains and shortens by the distance flown, so a
    depth line that drifts longer does not raise the cap while the vehicle is
    closing. Beyond that, one step still refuses the longer reading and the
    next step may accept it. A reading that drops by more than the distance
    flown plus 25 m stays on the previous line, shortened by the flight, until
    that short reading itself falls for three steps. A turn past 8° accepts a
    reading that did not drop. Returns the line to use, whether this step held,
    and the line the next step compares against.
    """
    clear = float(clear_m)
    if prev_m is None or not math.isfinite(float(prev_m)):
        return clear, False, clear
    prev = float(prev_m)
    flown = max(0.0, float(flown_m))
    sudden = math.isfinite(clear) and clear < prev - flown - 25.0
    if abs(float(turn_deg)) > 8.0 and not sudden:
        return clear, False, clear
    if sudden and int(close_run) < 3:
        held = max(0.0, prev - flown)
        return held, True, held
    farther = (not math.isfinite(clear)) or clear > prev + flown + 1.0
    if not farther:
        return clear, False, clear
    if prev < float(near_m):
        # A reading that stays beyond near_m for several steps is an opening.
        # One or two long frames are the depth line drifting far.
        if math.isfinite(clear) and clear >= float(near_m) and int(long_run) >= 5:
            return clear, False, clear
        held = max(0.0, prev - flown)
        return held, True, held
    return prev, True, clear


def speed_after_command_mps(
    speed_mps: float, command_mps: np.ndarray, dt: float,
    vel_response: float = 0.5, max_accel_mps2: float = 0.0,
) -> np.ndarray:
    """Speed after one step: halfway to the command, then the 2 g clamp.

    Matches ``response_velocity`` for a command along the current velocity.
    A command within about 8 m/s of the current speed does not reach 2 g.
    """
    from experiments.aerial.rl.env.carla_env import G_MPS2

    v = np.maximum(0.0, float(speed_mps))
    cmd = np.maximum(0.0, np.asarray(command_mps, np.float64))
    raw = v + float(vel_response) * (cmd - v)
    cap = float(max_accel_mps2) * float(dt) if float(max_accel_mps2) > 0.0 else 2.0 * G_MPS2 * float(dt)
    return np.minimum(v + cap, np.maximum(v - cap, raw))


def horizontal_speed_after_mps(
    state: np.ndarray, cands: np.ndarray, dt: float,
    vel_response: float = 0.5, max_accel_mps2: float = 0.0,
) -> np.ndarray:
    """Horizontal speed after one body command, including the 3-D acceleration clamp.

    Yaw is applied by the simulator on its own. A forward command along a heading
    that has already turned is no longer opposite the velocity, so part of the
    2 g step rotates the velocity instead of slowing it.
    """
    from experiments.aerial.rl.env.carla_env import G_MPS2

    vx, vy, vz = (float(state[3]), float(state[4]), float(state[5]))
    yaw = float(state[6])
    step = np.asarray(cands, np.float64)[:, 0]
    c, s = math.cos(yaw), math.sin(yaw)
    cvx = (c * step[:, 0] - s * step[:, 1]) / float(dt)
    cvy = (s * step[:, 0] + c * step[:, 1]) / float(dt)
    cvz = step[:, 2] / float(dt)
    rx = vx + float(vel_response) * (cvx - vx)
    ry = vy + float(vel_response) * (cvy - vy)
    rz = vz + float(vel_response) * (cvz - vz)
    dvx, dvy, dvz = rx - vx, ry - vy, rz - vz
    n = np.sqrt(dvx * dvx + dvy * dvy + dvz * dvz)
    cap = float(max_accel_mps2) * float(dt) if float(max_accel_mps2) > 0.0 else 2.0 * G_MPS2 * float(dt)
    scale = np.where(n > cap, cap / np.maximum(n, 1e-12), 1.0)
    return np.hypot(vx + dvx * scale, vy + dvy * scale)


def stopping_line_allowed(
    cands: np.ndarray, clear_m: float, dt: float, released_mps: float = RELEASED_MPS,
    speed_mps: Optional[float] = None, floor_mps: float = 0.0,
    vel_response: float = 0.5, max_accel_mps2: float = 0.0,
    state: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Keep commands at or under the released speed. Faster ones need the line.

    Without ``speed_mps`` a command of speed v needs v²/(4g) metres. With it,
    the command is judged by the speed after this step. The distance left
    after the step has to cover that speed down to ``floor_mps``. Passing
    ``state`` uses the body command against the real velocity, so a heading
    that has turned away cannot keep a command that no longer brakes at 2 g.
    If nothing fits, the commands that leave the lowest speed stay. An unseen
    line does not add a limit.
    """
    from experiments.aerial.rl.env.carla_env import G_MPS2

    step = np.hypot(np.asarray(cands, np.float64)[:, 0, 0], np.asarray(cands, np.float64)[:, 0, 1])
    cmd = step / float(dt)
    if not math.isfinite(float(clear_m)):
        return np.ones(len(cmd), dtype=bool)
    if speed_mps is None and state is None:
        need = (cmd * cmd) / (4.0 * G_MPS2)
        return (cmd <= float(released_mps) + 1e-6) | (need <= float(clear_m) + 1e-6)
    if state is not None:
        v_next = horizontal_speed_after_mps(state, cands, dt, vel_response, max_accel_mps2)
        speed = float(np.hypot(float(state[3]), float(state[4])))
    else:
        v_next = speed_after_command_mps(speed_mps, cmd, dt, vel_response, max_accel_mps2)
        speed = max(0.0, float(speed_mps))
    flown = 0.5 * (speed + v_next) * float(dt)
    remain = float(clear_m) - flown
    floor = float(floor_mps)
    need = np.maximum(0.0, v_next * v_next - floor * floor) / (4.0 * G_MPS2)
    fits = need <= remain + 1e-6
    if state is None:
        return (cmd <= float(released_mps) + 1e-6) | fits
    # A result already at or under the released speed stays available, so the
    # corner can be flown at that floor. Faster results have to fit. While any
    # of those faster results fit, large yaw stays too: dropping it on an open
    # leg makes the model leave the cruise. When the only remaining results are
    # the floor, or nothing fits and only the hardest brake remains, a pure yaw
    # has that same speed and would be chosen over going forward.
    under = v_next <= float(released_mps) + 0.5
    keep = under | fits
    saturated = not np.any(keep)
    if saturated:
        keep = v_next <= float(np.min(v_next)) + 0.3
    only_floor = not np.any(keep & (v_next > float(released_mps) + 0.5))
    # A pure yaw shares the floor speed and would replace the brake. Below
    # 15 m/s the remaining stop is a few metres, and the approach still has
    # to turn onto the goal.
    if saturated or (only_floor and speed > 15.0):
        yaw = np.abs(np.asarray(cands, np.float64)[:, 0, 3])
        if np.any(keep & (yaw <= 0.07)):
            keep = keep & (yaw <= 0.07)
    return keep


def aligned_brake_required(
    v_next: np.ndarray, allowed: np.ndarray, released_mps: float = RELEASED_MPS,
) -> bool:
    """True when every surviving command is the same saturated brake above the floor.

    Those commands share the 2 g clamp, so a body-forward one with yaw does not
    slow the velocity any more than stopping does. The step should oppose the
    velocity and leave the heading alone.
    """
    kept = np.asarray(v_next, np.float64)[np.asarray(allowed, bool)]
    if kept.size == 0:
        return False
    return bool(float(kept.min()) > float(released_mps) + 0.5 and float(kept.max() - kept.min()) <= 1.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotation", default="experiments/aerial/phase3_unified/annotations/outdoor_complex_od_holdout.json")
    ap.add_argument("--routes", default="", help="comma list of route_id; empty = all")
    ap.add_argument("--ckpts", required=True, help="comma list of consequence checkpoints (ensemble)")
    ap.add_argument("--depth-ckpt", default="experiments/aerial/rl/artifacts/depth_ckpt_p45mid_s8j_20260825/depth_best_holdout_da3_ft_head.pt")
    ap.add_argument("--config", default="configs/_tmp_feasible_side_h125.yaml")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--surv-min", type=float, default=0.7)
    ap.add_argument("--replan-every", type=int, default=3)
    ap.add_argument("--success-dist", type=float, default=3.0)
    ap.add_argument("--max-steps-per-m", type=float, default=4.0)
    ap.add_argument("--budget-ref", choices=("chord", "astar"), default="chord",
                    help="length the step budget scales with: annotation polyline, or complexity_meta astar_1p5_m")
    ap.add_argument("--stuck-s", type=float, default=60.0)
    ap.add_argument("--polyline-ahead-m", type=float, default=0.0,
                    help="if >0, steering direction is the point this far ahead on the route. "
                         "The consequence model is aimed at the remaining route length in that direction. "
                         "0 aims at the endpoint")
    ap.add_argument("--min-z-m", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policy", default="model", choices=("model", "goal_line"),
                    help="goal_line = baseline that always takes the goal_turn_fwd candidate (model ignored)")
    ap.add_argument("--input-depth", default="da3", choices=("da3", "gt"),
                    help="gt = simulator depth as model input; diagnostic only, must match the checkpoints")
    ap.add_argument("--da3-hw", default="",
                    help="WxH network input, both multiples of 14. Empty keeps the checkpoint size. "
                         "672x378 matches the 16:9 camera and is not squashed back to 224")
    ap.add_argument("--da3-meter", default="",
                    help="scale,exponent applied to a larger DA3 grid so meters match the camera. "
                         "Empty keeps matching that grid's median to the 224 head")
    ap.add_argument("--alt-fix", action="store_true",
                    help="hold-altitude rule also on the executed prefix; add a descend candidate when >1 m above the goal")
    ap.add_argument("--alt-band", action="store_true",
                    help="executed prefix must keep altitude within 1 m of the [start, goal] altitude band")
    ap.add_argument("--goal-arc-yaw", type=float, default=0.0,
                    help="if >0, add a goal_arc candidate: fly at --fwd-dx while yawing toward the goal "
                         "at up to this many rad/step, then straight. Scored like every other candidate; "
                         "0 leaves the candidate set unchanged")
    ap.add_argument("--fwd-hold-m", type=float, default=0.0,
                    help="if >0 and straight forward still clears the survival threshold, keep it unless the "
                         "chosen candidate beats its score by at least this many meters")
    ap.add_argument("--move-dx", type=float, default=0.0,
                    help="if >0, yaw_fwd and goal_turn_fwd steps that yaw also advance at least this far, "
                         "so a one-step replan does not stop and spin")
    ap.add_argument("--move-yaw", type=float, default=0.0,
                    help="if >0 together with --move-dx, cap that yaw (rad/step) so the moving turn is an arc")
    ap.add_argument("--yield-sag", type=float, default=0.0,
                    help="if >0, when the chosen fwd or goal_arc still clears the survival line but its survival "
                         "is below this, fly a moving yaw_fwd or goal_turn_fwd that survives better. "
                         "0 keeps the progress pick")
    ap.add_argument("--skirt-min-d", type=float, default=0.0,
                    help="if >0, after --skirt-after-m of progress and while the goal is still at least this "
                         "far, fly a shallow side arc when forward and goal_arc both miss survival, both "
                         "side arcs clear survival, and they are within --skirt-tie. The upper image picks "
                         "the side. A one-sided or wider gap stays with the consequence picker. 0 leaves "
                         "the no-pass spin unchanged")
    ap.add_argument("--skirt-after-m", type=float, default=40.0,
                    help="distance already closed before --skirt-min-d may replace the no-pass spin")
    ap.add_argument("--skirt-yaw", type=float, default=0.10,
                    help="yaw of the skirt arc (rad/step), held to one side")
    ap.add_argument("--skirt-yaw-cap-deg", type=float, default=35.0,
                    help="hold the skirt side until the nose has yawed this far, then allow one flip")
    ap.add_argument("--skirt-release", type=int, default=1,
                    help="open steps required before alignment may take the nose back from a skirt")
    ap.add_argument("--skirt-tie", type=float, default=0.03,
                    help="both side arcs must clear survival and differ by less than this before a skirt starts")
    ap.add_argument("--skirt-gap", type=float, default=0.10,
                    help="the farther upper half must exceed the nearer by this fraction, or the skirt does not start")
    ap.add_argument("--align-bearing-deg", type=float, default=0.0,
                    help="if >0, once the nose is at least this far off the goal, fly goal_arc when it survives "
                         "and is within 0.02 of straight-forward survival")
    ap.add_argument("--trim-yaw", type=float, default=0.0,
                    help="if >0, goal_arc yaws at most this many rad/step while the heading error is inside "
                         "--trim-bearing-deg, so a small error becomes a shallow arc instead of a late corner")
    ap.add_argument("--trim-bearing-deg", type=float, default=25.0,
                    help="heading error below this uses --trim-yaw; at or above it, goal_arc uses --goal-arc-yaw")
    ap.add_argument("--align-slack", type=float, default=0.02,
                    help="goal_arc may be this much less safe than straight forward and still be forced")
    ap.add_argument("--slide-dx", type=float, default=0.0,
                    help="if >0, add an open_slide candidate: move this far forward while sliding and yawing "
                         "toward the more open image side. 0 leaves the candidate set unchanged")
    ap.add_argument("--slide-dy", type=float, default=0.35,
                    help="lateral step (m) of open_slide, toward the open side")
    ap.add_argument("--slide-yaw", type=float, default=0.08,
                    help="yaw (rad/step) of open_slide, toward the open side")
    ap.add_argument("--spin-yaw", type=float, default=0.0,
                    help="if >0, the in-place fallback yaws at most this many rad/step instead of the full limit")
    ap.add_argument("--near-tight-bearing-deg", type=float, default=0.0,
                    help="inside the near-goal rule, a heading error above this uses the tight arc; 0 keeps 0.25 rad")
    ap.add_argument("--near-tight-yaw", type=float, default=0.30,
                    help="yaw cap (rad/step) of the tight near arc")
    ap.add_argument("--near-tight-dx", type=float, default=0.40,
                    help="forward step (m) of the tight near arc")
    ap.add_argument("--near-arc-yaw", type=float, default=0.0,
                    help="if >0, inside the near-goal rule fly a moving arc toward the goal at up to this yaw "
                         "(rad/step) instead of a 10-step plan whose first step is only a turn")
    ap.add_argument("--fwd-dx", type=float, default=0.8, help="forward command of the fwd family")
    ap.add_argument("--fwd-step-m", type=float, default=0.0,
                    help="if >0, sample and fly forward actions up to this many meters per step "
                         "(5 is 25 m/s at 5 Hz) and raise the env forward cap to match. 0 keeps LIMITS")
    ap.add_argument("--depth-block", action="store_true",
                    help="stop a step the depth camera shows would enter a surface")
    ap.add_argument("--depth-pick", action="store_true",
                    help="drop candidates whose first two steps fail the depth-block window. "
                         "This is a geometric rule, recorded separately from the model's survival pick")
    ap.add_argument("--speed-ladder", action="store_true",
                    help="with --fwd-step-m, also score straight 1-5 m steps and 3-5 m shallow arcs")
    ap.add_argument("--model-fast", action="store_true",
                    help="offer the 40-100 m/s candidates with no box map; the consequence model keeps "
                         "its survival score and the depth brake runs until the speed is gone")
    ap.add_argument("--map-step-m", type=float, default=0.0,
                    help="if >0, add forward candidates above 25 m/s up to this many m/step; each must pass "
                         "the CARLA building-box stop check. Needs --max-accel-g")
    ap.add_argument("--map-clear-m", type=float, default=5.0)
    ap.add_argument("--map-xy-noise-m", type=float, default=0.0,
                    help="prior-map error: per-box centre jitter (sigma); the world is unchanged")
    ap.add_argument("--map-shift-m", type=float, default=0.0, help="prior-map error: whole-map offset")
    ap.add_argument("--map-top-under-m", type=float, default=0.0,
                    help="prior-map error: each roof lowered by up to this much")
    ap.add_argument("--map-drop-frac", type=float, default=0.0,
                    help="prior-map error: fraction of buildings missing from the map")
    ap.add_argument("--map-noise-seed", type=int, default=0)
    ap.add_argument("--seen-map", action="store_true",
                    help="with --map-path, add surfaces the depth pick sees and the prior map lacks, and "
                         "replan from here when they block the path ahead")
    ap.add_argument("--seen-range-m", type=float, default=40.0)
    ap.add_argument("--replan-ahead-m", type=float, default=300.0)
    ap.add_argument("--max-replans", type=int, default=200)
    ap.add_argument("--replan-gap-steps", type=int, default=10,
                    help="at least this many steps between --seen-map replans")
    ap.add_argument("--map-labels", default="Buildings",
                    help="comma-separated CityObjectLabel names in the prior map, e.g. Buildings,Vegetation,Poles,Static")
    ap.add_argument("--map-min-top-m", type=float, default=float("-inf"),
                    help="leave out map boxes whose top is below this height")
    ap.add_argument("--map-veg-pitch-m", type=float, default=0.0,
                    help="replace vegetation boxes wider than --map-veg-min-span-m with the cruise-slab "
                         "columns a vertical ray hits; 0 keeps the full boxes")
    ap.add_argument("--map-veg-z", type=float, default=201.0, help="cruise height for --map-veg-pitch-m")
    ap.add_argument("--map-veg-min-span-m", type=float, default=8.0,
                    help="vegetation boxes this wide or narrower stay whole")
    ap.add_argument("--map-veg-cache", default="",
                    help="load the sliced vegetation boxes from here, or save them after the raycast")
    ap.add_argument("--cmd-delay-steps", type=int, default=0,
                    help="env flies each command this many steps late; the planner is not told")
    ap.add_argument("--wind-mps", type=float, default=0.0,
                    help="env horizontal wind sigma per axis (Ornstein-Uhlenbeck)")
    ap.add_argument("--wind-tau-s", type=float, default=3.0)
    ap.add_argument("--wind-comp-tau-s", type=float, default=0.0,
                    help="if >0, the autopilot cancels the wind it has estimated with this time constant")
    ap.add_argument("--corner-turn-deg", type=float, default=0.0,
                    help="with --map-path, cap fast speed to slow to 25 m/s at path vertices turning this much")
    ap.add_argument("--map-z-margin-m", type=float, default=0.0,
                    help="count building boxes whose top/bottom is within this of the flight height")
    ap.add_argument("--map-path", action="store_true",
                    help="replace each route with an A* path through the building boxes; needs "
                         "--map-step-m and --polyline-ahead-m")
    ap.add_argument("--fast-prog-steps", type=int, default=0,
                    help="if >0 and a fast candidate is allowed, rank by the closest approach within this "
                         "many steps instead of the whole horizon")
    ap.add_argument("--map-interior-m", type=float, default=20.0,
                    help="within this distance of a building box the speed stays at or below 25 m/s")
    ap.add_argument("--depth-trust-m", type=float, default=0.0,
                    help="if >0, the depth pick checks the brake coast only this far out")
    ap.add_argument("--max-accel-g", type=float, default=0.0,
                    help="if >0, cap the env's velocity change per step at this many g and check the "
                         "depth pick through a full brake. 0 keeps the first-order response")
    ap.add_argument("--surv-dist-m", type=float, default=0.0,
                    help="if >0, the survival gate uses the collision probability before this many "
                         "metres of horizontal travel instead of the horizon end. 0 keeps the horizon")
    ap.add_argument("--approach-m", type=float, default=0.0,
                    help="if >0, within this distance of the goal cap the step with the remaining "
                         "distance, add 0.5-2 m goal-aimed steps, and score the closest point on "
                         "the open-loop trajectory. 0 leaves the cruise rule unchanged")
    ap.add_argument("--approach-gain", type=float, default=0.75,
                    help="inside --approach-m, speed cap in m/s per metre still to go")
    ap.add_argument("--cruise-mps", type=float, default=0.0,
                    help="if >0, fly a forward step at this speed when the central depth is at least "
                         "--cruise-clear-m and the goal is farther than --cruise-near-m. The model still "
                         "scores the trained step; only the executed forward displacement is scaled")
    ap.add_argument("--cruise-clear-m", type=float, default=80.0,
                    help="central depth required before --cruise-mps replaces the trained forward step")
    ap.add_argument("--cruise-near-m", type=float, default=60.0,
                    help="inside this distance to the goal, keep the trained forward step so the 3 m ball is reachable")
    ap.add_argument("--goal-bypass", action="store_true",
                    help="when the goal is still far and its distance has not dropped for --bypass-after-s, "
                         "yaw toward the open side and fly a straight leg past the blockage. Two tries, "
                         "then the stuck timer uses --bypass-giveup-s")
    ap.add_argument("--bypass-after-s", type=float, default=8.0)
    ap.add_argument("--bypass-yaw-deg", type=float, default=70.0,
                    help="how far to yaw off the goal before the bypass leg")
    ap.add_argument("--bypass-leg-m", type=float, default=220.0,
                    help="straight meters flown after the bypass yaw, at the trained forward step")
    ap.add_argument("--bypass-giveup-s", type=float, default=180.0,
                    help="seconds without the goal getting 1 m closer before a bypass counts as stuck")
    ap.add_argument("--dx-scale", type=float, default=1.0,
                    help="scale forward commands of the sampled candidates, capped at 1.0 (the training range)")
    ap.add_argument("--goal-surv-min", type=float, default=0.0,
                    help="if >0, survival threshold used for the pick within --goal-surv-dist of the goal")
    ap.add_argument("--goal-surv-dist", type=float, default=8.0)
    ap.add_argument("--extra-families", default="",
                    help="comma list from EXTRA_MACROS (hover, spin, back) added to the candidates")
    ap.add_argument("--fov-max-deg", type=float, default=0.0,
                    help="if >0, executed horizontal motion must be within this angle of the nose (camera sees +-45)")
    ap.add_argument("--escape-after-s", type=float, default=0.0,
                    help="if >0, after this long without 1 m of goal progress, spend --escape-s choosing the survivor "
                         "with the largest predicted forward clearance instead of the largest goal progress")
    ap.add_argument("--escape-s", type=float, default=4.0)
    ap.add_argument("--commit-after-s", type=float, default=0.0,
                    help="if >0, within --commit-dist of the goal and this long without 1 m of goal progress, lock one "
                         "side (the one whose surviving candidates have the larger predicted forward clearance) for "
                         "--commit-s; picks stay goal-progress among that side's candidates")
    ap.add_argument("--commit-s", type=float, default=4.0)
    ap.add_argument("--commit-dist", type=float, default=15.0)
    ap.add_argument("--follow-after-s", type=float, default=0.0,
                    help="if >0, within --follow-dist of the goal and this long without 1 m of goal progress, follow the "
                         "obstacle boundary on one side of the goal direction (follow_pick) until --follow-leave-m closer "
                         "than where it started with the goal direction clear; one side switch after --follow-max-s, a "
                         "270 deg turn or getting --follow-away-m farther than where that side started; the leave "
                         "distance is kept across the switch; after both sides, back to the default rule")
    ap.add_argument("--follow-dist", type=float, default=15.0)
    ap.add_argument("--follow-leave-m", type=float, default=1.5)
    ap.add_argument("--follow-leave-deg", type=float, default=20.0)
    ap.add_argument("--follow-max-s", type=float, default=8.0)
    ap.add_argument("--follow-away-m", type=float, default=4.0)
    ap.add_argument("--follow-mline-m", type=float, default=0.0,
                    help="if >0 (Bug2), leaving the boundary also requires being within this distance of the "
                         "start-goal line")
    ap.add_argument("--progress-ckpts", default="",
                    help="comma list of checkpoints whose dgoal head gives the goal progress (e.g. geodesic-label "
                         "models); survival and clearance still come from --ckpts")
    ap.add_argument("--nopass-margin", type=float, default=0.0,
                    help="if >0, when no allowed candidate reaches the survival threshold, pick the most progressing "
                         "moving candidate (>= 0.5 m net, predicted progress >= --nopass-min-prog) whose survival is "
                         "within this margin of the safest allowed one and >= --nopass-floor, instead of the safest")
    ap.add_argument("--park-before-reset", type=float, default=0.0,
                    help="if >0, hover this many seconds --park-alt-m above the start before the reset teleport; the "
                         "teleport keeps the velocity the previous episode ended with")
    ap.add_argument("--park-alt-m", type=float, default=0.0,
                    help="parking 20-40 m up made the eval drone sink ~3 m on its first step after the teleport down")
    ap.add_argument("--settle-after-reset", type=float, default=0.0,
                    help="if >0, hover after reset until the speed drops below --settle-speed or this many seconds "
                         "pass, then observe again; reset does not zero the velocity")
    ap.add_argument("--settle-speed", type=float, default=0.1)
    ap.add_argument("--brake-speed", type=float, default=0.0,
                    help="if >0, when no allowed candidate reaches the survival threshold (and no nopass pick) and the "
                         "horizontal speed exceeds this (m/s), command the opposite velocity for one step instead of "
                         "the safest candidate; zero-velocity picks only coast to a stop")
    ap.add_argument("--brake-hold-alt", action="store_true",
                    help="brake steps also steer the height toward the middle of the start/goal altitude band; braking "
                         "alone climbs ~0.15 m per stop and lifted od_hard_02 above SM_NYCB_579's rendered roof, whose "
                         "collision extends ~7 m higher")
    ap.add_argument("--spin-nopass", action="store_true",
                    help="when no allowed candidate reaches the survival threshold (and no nopass pick or brake), turn "
                         "in place at full yaw rate toward the more open image half, keeping that side until one passes; "
                         "the safest candidate otherwise still creeps forward (every family has dx >= 0)")
    ap.add_argument("--mem-clear-m", type=float, default=0.0,
                    help="if >0, disallow candidates whose first --mem-steps waypoints come within this horizontal "
                         "distance of points seen in the last --mem-frames model-input depth frames (walls that left "
                         "the view), or closer than the drone already is; ignored when it would disallow every "
                         "candidate")
    ap.add_argument("--mem-steps", type=int, default=3)
    ap.add_argument("--mem-frames", type=int, default=25)
    ap.add_argument("--mem-range", type=float, default=6.0)
    ap.add_argument("--mem-dz", type=float, default=1.0)
    ap.add_argument("--seen-clear-m", type=float, default=0.0,
                    help="if >0, drop a candidate whose first step comes within this many meters horizontally "
                         "of a surface seen on this flight. The newest view of a direction replaces older points. "
                         "A frame whose camera is farther than --seen-keep-m is dropped. Points more than "
                         "--seen-dz-m off the current altitude are ignored. An empty set brakes or spins; "
                         "it is not filled back in. 0 leaves the candidate set unchanged")
    ap.add_argument("--seen-keep-m", type=float, default=40.0,
                    help="drop a remembered view once the aircraft is farther than this from that camera")
    ap.add_argument("--seen-dz-m", type=float, default=8.0,
                    help="ignore remembered points farther than this above or below the aircraft")
    ap.add_argument("--no-corner-turn", action="store_true",
                    help="do not replace the chosen step with an in-place yaw toward the open side")
    ap.add_argument("--schematic", default="",
                    help="prior schematic JSON. A grid is occupancy; polylines are optional and ignored when a grid is set. Empty keeps the task goal")
    ap.add_argument("--scene-memory", default="",
                    help="seen-scene JSON. Empty leaves memory off. Loaded if present, written when --scene-mode records")
    ap.add_argument("--scene-mode", choices=("record", "use", "both"), default="both",
                    help="record writes depth views and does not steer; use places the subgoal from those "
                         "views and drops a schematic edge whose heading was blocked; both does both")
    ap.add_argument("--scene-horizon-m", type=float, default=8.0,
                    help="subgoal distance cap, the consequence horizon (drone ~8 m). Not a candidate veto")
    ap.add_argument("--scene-pose", choices=("metric", "rough"), default="metric",
                    help="metric keeps the live pose; rough applies a remembered offset at the live pose after a scene match")
    ap.add_argument("--use-far", action="store_true",
                    help="place the subgoal on this flight's far continuation. Off unless set. "
                         "Needs --scene-memory with --scene-mode use or both. Does not change survival or drop candidates")
    ap.add_argument("--nopass-floor", type=float, default=0.85)
    ap.add_argument("--nopass-min-prog", type=float, default=-1.0)
    ap.add_argument("--nopass-stall-prog", type=float, default=0.0,
                    help="if >0 (with --nopass-margin), when the best passing candidate predicts less progress than "
                         "this and the pick barely moves, take the most progressing passing candidate that moves")
    ap.add_argument("--near-goal-dist", type=float, default=0.0,
                    help="if >0, within this distance of the goal and --near-goal-after-s without 1 m of goal "
                         "progress, add slow goal-turn candidates (--near-goal-dx) and pick the most progressing "
                         "survivor heading within --near-goal-deg of the goal; survival threshold unchanged")
    ap.add_argument("--near-goal-after-s", type=float, default=3.0)
    ap.add_argument("--near-goal-dx", default="0.3,0.5")
    ap.add_argument("--near-goal-deg", type=float, default=30.0)
    ap.add_argument("--keep-frames", type=int, default=15,
                    help="frames kept in last_frames_*.npz; 0 keeps the whole flight")
    ap.add_argument("--use-spawn-z", action="store_true",
                    help="start and goal at the validated spawn_z_ok (validate_od_routes_airsim) instead of the annotation z")
    ap.add_argument("--hover-after-reset", action="store_true",
                    help="hold a hover from reset until the first action; the first plan takes ~2 s and an "
                         "uncommanded drone can sink several metres in that gap")
    ap.add_argument("--alt-band-return", type=float, default=0.0,
                    help="outside the band, required commanded return toward it per executed step (m)")
    ap.add_argument("--tune-on-train", action="store_true",
                    help="fly train routes instead, for choosing decision settings without touching held-out routes")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.follow_after_s > 0 and (args.commit_after_s > 0 or args.escape_after_s > 0):
        raise SystemExit("--follow-after-s excludes --commit-after-s and --escape-after-s")

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
    root = Path(__file__).resolve().parents[3]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import torch
    import yaml

    from experiments.aerial.rl.collect_consequence_dataset import (
        EXTRA_MACROS, LIMITS, encode_jpeg, goal_bearing_body, pool_min, sample_macro,
    )
    from experiments.aerial.rl.consequence_model import (
        altitude_allowed, altitude_band_allowed, depth_input, history_inputs, goal_features, load_checkpoint, select_candidate, survival,
        visible_motion_allowed,
    )
    from experiments.aerial.rl.depth_predictor import DepthMinPredictor
    from experiments.aerial.rl.precompute_env_consequence import env_pair
    from experiments.aerial.rl.scene_memory import open_guide
    from experiments.aerial.rl.probe_counterfactual_airsim import FAMILIES
    from experiments.aerial.rl.train_rl import _build_env

    extra = tuple(s for s in args.extra_families.split(",") if s)
    if any(s not in EXTRA_MACROS for s in extra):
        raise SystemExit(f"unknown extra families {extra}; choose from {EXTRA_MACROS}")
    fams = tuple(FAMILIES) + extra
    dev = torch.device(args.device)
    models = [load_checkpoint(root / p, device=args.device) for p in args.ckpts.split(",") if p]
    prog_models = [load_checkpoint(root / p, device=args.device) for p in args.progress_ckpts.split(",") if p]
    for m in models + prog_models:
        m.eval()
    hist_len = max([8] + [max(m.frame_offsets) + 1 for m in models + prog_models]
                   + [m.hist_actions + 1 for m in models + prog_models])
    H = models[0].horizon
    fan = follow_fan(H, float(LIMITS[3]))
    act_lim = None
    if float(args.fwd_step_m) > 0.0:
        act_lim = LIMITS.copy()
        act_lim[0] = float(args.fwd_step_m)
        logger.info("forward candidates up to %.2f m/step (%.1f m/s)", float(args.fwd_step_m), float(args.fwd_step_m) * 5.0)
        logger.info("model previous-action forward clamped to 0..%.1f m", float(args.fwd_step_m))
    if args.depth_pick:
        logger.info("depth pick: drop candidates whose first 2 lagged steps enter the capture-depth window")
    if args.input_depth == "da3" and (args.depth_pick or args.depth_block):
        logger.info("geometric depth window uses DA3 resized onto the capture grid")
    da3_hw = parse_da3_hw(args.da3_hw)
    da3_meter = parse_da3_meter(args.da3_meter)
    if args.speed_ladder and act_lim is not None:
        logger.info("speed ladder: straight 1-5 m/step and 3-5 m arcs at ±0.03/±0.06 rad/step")
    if float(args.surv_dist_m) > 0.0:
        logger.info("survival gate is the collision probability before %.0f m of horizontal travel",
                    float(args.surv_dist_m))
    if float(args.approach_m) > 0.0:
        logger.info("approach: within %.0f m, speed cap %.2f m/s per metre, closest-point progress",
                    float(args.approach_m), float(args.approach_gain))
    near_dx = [float(x) for x in args.near_goal_dx.split(",") if x]
    pred = DepthMinPredictor.from_checkpoint(root / args.depth_ckpt, device=args.device)
    if da3_hw is not None:
        pred.infer_hw = da3_hw
        pred.reset()
        logger.info("DA3 input %dx%d, decoder grid kept", da3_hw[1], da3_hw[0])
        if da3_meter is not None:
            pred.hw_meter = da3_meter
            logger.info("DA3 meter scale %.4f exponent %.3f", da3_meter[0], da3_meter[1])

    routes = json.loads((root / args.annotation).read_text(encoding="utf-8"))["episodes"]
    want = "train" if args.tune_on_train else "holdout"
    if any(r.get("complexity_meta", {}).get("split") != want for r in routes):
        raise SystemExit(f"refusing: this mode flies {want} routes only")
    only = [r for r in args.routes.split(",") if r]
    if only:
        routes = [r for r in routes if r["route_id"] in only]

    cfg = yaml.safe_load((root / args.config).read_text()) or {}
    env_cfg = dict(cfg.get("env") or {})
    env_cfg.setdefault("backend", "airsim")
    env_cfg.update({"step_hz": 5.0, "grab_depth": True})
    if args.cruise_mps > 0:
        env_cfg["max_fwd_mps"] = float(args.cruise_mps)
    if float(args.fwd_step_m) > 0.0:
        env_cfg["max_fwd_mps"] = float(args.fwd_step_m) * 5.0
    if args.depth_block:
        env_cfg["depth_block"] = True
    if float(args.max_accel_g) > 0.0:
        from experiments.aerial.rl.env.carla_env import G_MPS2

        env_cfg["max_accel_mps2"] = float(args.max_accel_g) * G_MPS2
        logger.info("acceleration cap %.2f g (%.2f m/s^2); the depth pick checks the full brake",
                    float(args.max_accel_g), env_cfg["max_accel_mps2"])
    if args.map_path and (float(args.map_step_m) <= 0.0 or float(args.polyline_ahead_m) <= 0.0):
        raise SystemExit("--map-path needs --map-step-m and --polyline-ahead-m")
    if args.model_fast and (float(args.map_step_m) > 0.0 or args.map_path or float(args.depth_trust_m) > 0.0):
        raise SystemExit("--model-fast keeps the consequence survival score and the whole brake; "
                         "it does not take a box map or --depth-trust-m")
    if float(args.map_step_m) > 0.0:
        if float(args.max_accel_g) <= 0.0:
            raise SystemExit("--map-step-m needs --max-accel-g")
        env_cfg["max_fwd_mps"] = max(float(env_cfg.get("max_fwd_mps", 5.0)), float(args.map_step_m) * 5.0)
    if args.model_fast:
        if float(args.max_accel_g) <= 0.0:
            raise SystemExit("--model-fast needs --max-accel-g")
        env_cfg["max_fwd_mps"] = max(float(env_cfg.get("max_fwd_mps", 5.0)), 100.0)
        logger.info("model fast: no box map, the consequence model picks the command; "
                    "this frame's depth line caps speed and does not change yaw")
    env_cfg["cmd_delay_steps"] = int(args.cmd_delay_steps)
    env_cfg["wind_mps"] = float(args.wind_mps)
    env_cfg["wind_tau_s"] = float(args.wind_tau_s)
    env_cfg["wind_comp_tau_s"] = float(args.wind_comp_tau_s)
    env = _build_env(env_cfg)
    if abs(float(getattr(getattr(env, "config", None), "max_accel_mps2", 0.0))
           - float(env_cfg.get("max_accel_mps2", 0.0))) > 1e-6:
        raise SystemExit("env did not take max_accel_mps2")
    ecfg = getattr(env, "config", None)
    if (int(getattr(ecfg, "cmd_delay_steps", 0)) != int(args.cmd_delay_steps)
            or abs(float(getattr(ecfg, "wind_mps", 0.0)) - float(args.wind_mps)) > 1e-9):
        raise SystemExit("env did not take cmd_delay_steps / wind_mps")
    step_hz = 5.0
    box_map = None
    if float(args.map_step_m) > 0.0:
        from experiments.aerial.rl.map_speed import BoxMap, load_carla_boxes

        env._connect()
        from experiments.aerial.rl.map_speed import perturb_boxes

        labels = [x.strip() for x in str(args.map_labels).split(",") if x.strip()]
        if float(args.map_veg_pitch_m) > 0.0 and "Vegetation" in labels:
            from experiments.aerial.rl.map_speed import carla_slab_occupied, slice_vegetation_boxes

            rest = [x for x in labels if x != "Vegetation"]
            other = (load_carla_boxes(env._world, rest, float(args.map_min_top_m)) if rest
                     else np.zeros((0, 7)))
            veg = load_carla_boxes(env._world, ["Vegetation"], float(args.map_min_top_m))
            cache = Path(str(args.map_veg_cache)) if str(args.map_veg_cache) else None
            if cache is not None and cache.is_file():
                sliced = np.load(cache)["boxes"]
                logger.info("vegetation slice: loaded %d boxes from %s", len(sliced), cache)
            else:
                sliced, veg_stats = slice_vegetation_boxes(
                    veg, float(args.map_veg_z), float(args.map_z_margin_m), float(args.map_veg_pitch_m),
                    float(args.map_veg_min_span_m),
                    carla_slab_occupied(env._world, float(args.map_veg_z), float(args.map_z_margin_m), logger.info))
                logger.info("vegetation slice: %s", veg_stats)
                if cache is not None:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(cache, boxes=np.asarray(sliced, np.float64).reshape(-1, 7))
            true_boxes = np.vstack([other, np.asarray(sliced, np.float64).reshape(-1, 7)])
        else:
            true_boxes = load_carla_boxes(env._world, labels, float(args.map_min_top_m))
        prior = perturb_boxes(true_boxes, int(args.map_noise_seed), float(args.map_xy_noise_m),
                              float(args.map_shift_m), float(args.map_top_under_m), float(args.map_drop_frac))
        logger.info("prior map %d of %d boxes (xy sigma %.1f m, shift %.1f m, roofs -%.1f m, drop %.2f)",
                    len(prior), len(true_boxes), float(args.map_xy_noise_m), float(args.map_shift_m),
                    float(args.map_top_under_m), float(args.map_drop_frac))
        box_map = BoxMap(prior, z_margin_m=float(args.map_z_margin_m))
        logger.info("map speed: %d building boxes, fast candidates to %.0f m/step, clear %.1f m, "
                    "25 m/s within %.0f m of a box", len(box_map.boxes), float(args.map_step_m),
                    float(args.map_clear_m), float(args.map_interior_m))
    if float(args.depth_trust_m) > 0.0:
        logger.info("depth pick checks the brake coast to %.0f m", float(args.depth_trust_m))

    out = root / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / "MPC_EVAL.json"
    results: Dict[str, Any] = (json.loads(res_path.read_text()) if res_path.is_file()
                               else {"args": vars(args), "episodes": []})
    done_ids = {e["route_id"] for e in results["episodes"]}
    rng = np.random.default_rng(args.seed)
    guide = open_guide(args.schematic, args.scene_memory, args.scene_horizon_m, args.scene_pose, args.scene_mode,
                       args.use_far)

    def score(dseq: List[np.ndarray], aseq: List[np.ndarray], state: np.ndarray, goal: np.ndarray,
              prev: np.ndarray, cands: np.ndarray, rgb: np.ndarray, pose_seq=None):
        M = len(cands)
        g = torch.as_tensor(np.repeat(goal_features(state, goal)[None], M, 0), device=dev)
        seen = model_prev(prev, float(args.fwd_step_m), LIMITS)
        pa = torch.as_tensor(np.repeat(seen[None], M, 0), device=dev)
        a = torch.as_tensor(cands.astype(np.float32), device=dev)
        env = None
        if any(getattr(m, "env_dim", 0) for m in models + prog_models):
            e, _ = env_pair(pred._model, [rgb])
            env = torch.as_tensor(np.repeat(e[:1].astype(np.float32), M, 0), device=dev)
        s_all, p_all, f_all, q_all = [], [], [], []
        remembered = {}
        scene = None
        if any(getattr(m, "pose_scene_dim", 0) for m in models):
            from experiments.aerial.rl.pose_scene import scene_in_body
            if pose_seq:
                grid = scene_in_body([d for d, _ in pose_seq], [st for _, st in pose_seq])
            else:
                grid = np.zeros((2, 32, 32), np.float32)
            scene = torch.as_tensor(grid, device=dev)
        scene_depth = scene_state = body = None
        if any(getattr(m, "scene_pose_dim", 0) for m in models):
            from experiments.aerial.rl.consequence_model import depth_input as _depth_input
            from experiments.aerial.rl.scene_pose import LENGTH
            past = list(pose_seq or [])[:-1][-LENGTH:]
            if past:
                scene_depth = torch.as_tensor(
                    np.stack([_depth_input(d) for d, _ in past])[None], device=dev)
                scene_state = torch.as_tensor(
                    np.stack([st for _, st in past])[None], device=dev)
                body = torch.as_tensor(np.asarray(state, np.float32)[None], device=dev)
        with torch.no_grad():
            for i, m in enumerate(models + prog_models):
                d_k, a_k = history_inputs(dseq, aseq, m.frame_offsets, m.hist_actions)
                d_k = d_k[0] if len(m.frame_offsets) == 1 else d_k
                d = torch.as_tensor(np.repeat(d_k[None], M, 0), device=dev)
                ha = torch.as_tensor(np.repeat(a_k[None], M, 0), device=dev) if m.hist_actions else None
                kwargs = {}
                if getattr(m, "env_dim", 0):
                    kwargs["env"] = env
                if i < len(models) and getattr(m, "view_memory_dim", 0):
                    if id(m) not in remembered:
                        frames = np.stack([depth_input(fr) for fr in dseq]).astype(np.float32)
                        remembered[id(m)] = m.remember(torch.as_tensor(frames, device=dev))
                    kwargs["memory"] = remembered[id(m)]
                if i < len(models) and getattr(m, "pose_scene_dim", 0):
                    kwargs["scene"] = scene
                if i < len(models) and getattr(m, "scene_pose_dim", 0) and scene_depth is not None:
                    kwargs["scene_depth"] = scene_depth
                    kwargs["scene_state"] = scene_state
                    kwargs["body_state"] = body
                o = m(d, g, pa, a, ha, **kwargs)
                if i >= len(models):
                    q_all.append((-o["dgoal"][..., -1]).cpu().numpy())
                    continue
                curve = survival(o["hazard_logit"]).cpu().numpy()
                s_all.append(survival_at_distance(curve, cands, float(args.surv_dist_m)))
                p_all.append((-o["dgoal"][..., -1]).cpu().numpy())
                f_all.append(o["log_cones"][..., -1, 0].cpu().numpy())
        return np.mean(s_all, 0), np.mean(q_all or p_all, 0), np.mean(f_all, 0)

    for r in routes:
        if r["route_id"] in done_ids:
            continue
        pos = np.asarray(r["pos"], dtype=np.float64)
        start, goal = pos[0].copy(), pos[-1].copy()
        if args.use_spawn_z and r.get("complexity_meta", {}).get("spawn_z_ok") is not None:
            start[2] = goal[2] = float(r["complexity_meta"]["spawn_z_ok"])
        if hasattr(env, "align_route"):
            pos, _ = env.align_route(pos, float(r["yaw"][0]))
            start, goal = pos[0].copy(), pos[-1].copy()
        if args.map_path:
            from experiments.aerial.rl.map_speed import plan_path

            pos = plan_path(box_map, start, goal)
            logger.info("%s map path: %d vertices, %.0f m (chord %.0f m)", r["route_id"], len(pos),
                        float(np.sum(np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1))),
                        float(np.linalg.norm(goal[:2] - start[:2])))
        ref_len = float(np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1)))

        def mline_dist(xy: np.ndarray, a: np.ndarray = start[:2].copy(), b: np.ndarray = goal[:2].copy()) -> float:
            ab = b - a
            t = float(np.clip(np.dot(xy - a, ab) / max(1e-9, float(np.dot(ab, ab))), 0.0, 1.0))
            return float(np.linalg.norm(xy - (a + t * ab)))

        yaw0 = float(env.aligned_yaw) if hasattr(env, "align_route") else float(r["yaw"][0])
        if guide is not None:
            guide.bind(r["route_id"], goal)
        budget_len = ref_len
        if args.budget_ref == "astar":
            astar = r.get("complexity_meta", {}).get("astar_1p5_m")
            if astar is None:
                raise SystemExit(f"{r['route_id']}: --budget-ref astar needs complexity_meta.astar_1p5_m")
            budget_len = float(astar)
        max_steps = int(args.max_steps_per_m * budget_len)
        if args.park_before_reset > 0 and hasattr(env, "_airsim"):
            c, airsim_ = env._connect(), env._airsim
            c.enableApiControl(True, **env._vk)
            c.armDisarm(True, **env._vk)
            c.simSetVehiclePose(airsim_.Pose(airsim_.Vector3r(float(start[0]), float(start[1]),
                                                              -(float(start[2]) + args.park_alt_m)),
                                             airsim_.to_quaternion(0.0, 0.0, 0.0)), True, **env._vk)
            c.hoverAsync(**env._vk)
            time.sleep(args.park_before_reset)
        try:
            obs = env.reset({"pos": [start.tolist(), goal.tolist()], "yaw": [yaw0, yaw0]})
        except RuntimeError as exc:
            logger.warning("%s reset failed: %s", r["route_id"], exc)
            results["episodes"].append({"route_id": r["route_id"], "end_reason": "reset_failed"})
            res_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
            continue
        if (args.hover_after_reset or args.settle_after_reset > 0) and hasattr(env, "_vk"):
            env._client.hoverAsync(**env._vk)
        settle_s = 0.0
        if args.settle_after_reset > 0:
            t_settle = time.time()
            while time.time() - t_settle < args.settle_after_reset:
                v = env.observe_state()[3:6]
                if float(np.linalg.norm(v)) < args.settle_speed:
                    break
                time.sleep(0.1)
            settle_s = time.time() - t_settle
            obs = env.observe()
        pred.reset()
        get_contact = getattr(env, "collision_info", lambda: {})
        reset_contact = get_contact()
        z_ref = float(np.asarray(obs.position)[2])
        z_lo, z_hi = min(z_ref, float(goal[2])) - 1.0, max(z_ref, float(goal[2])) + 1.0
        d0 = float(np.linalg.norm(np.asarray(obs.position) - goal))
        best_d, best_step = d0, 0
        s_cursor, arc_s = 0.0, 0.0
        arc_offset, n_replans = 0.0, 0
        last_replan, pending_replan = -10 ** 9, False
        seen = None
        if args.seen_map and args.map_path and box_map is not None:
            from experiments.aerial.rl.map_speed import SeenMap

            seen = SeenMap(box_map, max_range_m=float(args.seen_range_m))
        if args.polyline_ahead_m > 0:
            best_d = ref_len
        escape_until, escape_end = -1, 0
        commit_until, commit_end, commit_side = -1, 0, 0.0
        follow_side, follow_start, follow_end, follow_d, follow_turn, follow_switched = 0.0, 0, 0, 0.0, 0.0, False
        follow_side_d = 0.0
        spin_side = 0.0
        skirt_side, skirt_flips, skirt_yaw0, skirt_gave_up = 0.0, 0, 0.0, False
        bypass_mode, bypass_side, bypass_yawed, bypass_leg_left, bypass_tries = "", 0.0, 0.0, 0.0, 0
        skirt_closed, skirt_open = 0, 0
        prev = np.zeros(4, np.float32)
        plan: List[np.ndarray] = []
        steps: List[Dict[str, Any]] = []
        traj = [np.asarray(obs.position, dtype=np.float64).tolist()]
        end = "max_steps"
        t0 = time.time()
        depth = pred.predict_depth(obs, rgb=(None if da3_hw is None else np.array(env._rgb, copy=True)))
        recent: deque = deque(maxlen=int(args.keep_frames) or None)

        def remember(o: Any, d_hat: np.ndarray) -> None:
            recent.append((encode_jpeg(np.asarray(o.rgb)), pool_min(np.asarray(d_hat, np.float32)),
                           pool_min(np.asarray(o.depth, np.float32))))

        remember(obs, depth)
        dhist: deque = deque(maxlen=hist_len)
        ahist: deque = deque(maxlen=hist_len)
        dhist.append(pool_model_depth(np.asarray(obs.depth if args.input_depth == "gt" else depth, np.float32), da3_hw is not None))
        want_scene = any(getattr(m, "pose_scene_dim", 0) or getattr(m, "scene_pose_dim", 0) for m in models)
        pose_hist: List[tuple] = []

        def note_pose() -> None:
            if not want_scene:
                return
            pose_hist.append((np.array(dhist[-1], np.float32, copy=True),
                              np.asarray(obs.state, np.float64).copy()))

        note_pose()
        mem: deque = deque(maxlen=max(1, int(args.mem_frames)))
        seen_hist: List[tuple] = []

        def remember_seen() -> None:
            if args.seen_clear_m <= 0:
                return
            seen_hist.append((np.array(dhist[-1], np.float32, copy=True),
                              np.asarray(obs.state, np.float64).copy()))

        if args.mem_clear_m > 0:
            mem.append(depth_points(dhist[-1], np.asarray(obs.state, np.float64), args.mem_range))
        remember_seen()
        scene_kf, scene_surv, scene_yaw = None, 1.0, float(np.asarray(obs.state, np.float64)[6])
        prev_stop_line: Optional[float] = None
        prev_stop_xy: Optional[np.ndarray] = None
        prev_stop_vel: Optional[np.ndarray] = None
        prev_stop_yaw: Optional[float] = None
        long_run = 0
        close_run = 0
        prev_raw_line: Optional[float] = None
        for step in range(max_steps):
            if not plan or step % int(args.replan_every) == 0:
                state = np.asarray(obs.state, dtype=np.float64)
                line_blocked = 0
                force_aligned_brake = False
                stop_line_m: Optional[float] = None
                stop_line_gt_m: Optional[float] = None
                band_m: Optional[float] = None
                stop_cap_mps: Optional[float] = None
                stop_line_jump = False
                aim = goal
                if args.polyline_ahead_m > 0:
                    steer, s_cursor, arc_s = polyline_lookahead(
                        pos, state[:2], s_cursor, float(args.polyline_ahead_m))
                    arc_s += arc_offset
                    remain = max(0.0, float(ref_len) - float(arc_offset) - float(s_cursor))
                    aim = aim_at_range(state[:2], steer, remain, float(goal[2]))
                subgoal_source, kf_id = "goal", None
                placed_source = "goal"
                placed_aim = aim
                if guide is not None:
                    vector = None
                    if guide.wants_vector:
                        vector, _ = env_pair(pred._model, [np.asarray(obs.rgb)])
                        vector = np.asarray(vector[0], np.float32)
                    depth_view = np.array(dhist[-1], np.float32, copy=True) if guide.record else None
                    proposal = guide.step_view(state, goal, vector, depth_view)
                    aim, subgoal_source, kf_id = proposal.aim, proposal.source, proposal.kf_id
                    placed_source = subgoal_source
                    placed_aim = np.array(aim, np.float64, copy=True)
                schematic_aim = np.array(aim, np.float64, copy=True) if subgoal_source == "schematic" else None
                bearing = goal_bearing_body(state[:3], float(state[6]), aim)
                cands, names = [], []
                for fam in fams:
                    name, seq = sample_macro(rng, H, bearing, name=fam, limits=act_lim)
                    if fam == "fwd":
                        seq[:, 0] = float(args.fwd_step_m) if args.fwd_step_m > 0 else args.fwd_dx
                    if args.move_dx > 0 and name in ("yaw_fwd", "goal_turn_fwd"):
                        seq = smooth_turn(seq, args.move_dx, args.move_yaw)
                    if args.dx_scale != 1.0:
                        dx_cap = float(act_lim[0]) if act_lim is not None else 1.0
                        seq[:, 0] = np.where(seq[:, 0] > 0, np.minimum(seq[:, 0] * args.dx_scale, dx_cap), seq[:, 0])
                    cands.append(seq)
                    names.append(name)
                if args.speed_ladder and act_lim is not None:
                    for lname, lseq in speed_ladder(H, float(act_lim[0])):
                        cands.append(lseq)
                        names.append(lname)
                if box_map is not None or args.model_fast:
                    from experiments.aerial.rl.map_speed import fast_candidates

                    # Without a box map, fast stays all false, so the survival score is the
                    # model's and is not replaced with 1.
                    step_cap = float(args.map_step_m) if float(args.map_step_m) > 0.0 else 20.0
                    for hname, hseq in fast_candidates(H, step_cap, 1.0 / step_hz,
                                                       float(env.config.max_accel_mps2)):
                        cands.append(hseq)
                        names.append(hname)
                if args.alt_fix and state[2] > goal[2] + 1.0:
                    name, seq = sample_macro(rng, H, bearing, name="descend")
                    cands.append(seq)
                    names.append(name)
                if args.goal_arc_yaw > 0:
                    arc_dx = args.fwd_dx if args.dx_scale == 1.0 else min(args.fwd_dx * args.dx_scale, 1.0)
                    arc_cap = cruise_yaw_cap(bearing, args.goal_arc_yaw, args.trim_yaw,
                                             math.radians(args.trim_bearing_deg))
                    cands.append(goal_arc(bearing, H, arc_dx, arc_cap))
                    names.append("goal_arc")
                if args.slide_dx > 0:
                    side = open_turn_sign(dhist[-1])
                    view = args.fov_max_deg - 3.0 if args.fov_max_deg > 0 else 32.0
                    sdx, sdy = fit_slide(args.slide_dx, args.slide_dy, view)
                    cands.append(open_slide(side, H, sdx, sdy, args.slide_yaw))
                    names.append("open_slide")
                d_here = float(np.linalg.norm(state[:3] - goal))
                if float(args.approach_m) > 0.0 and d_here <= float(args.approach_m):
                    for aname, aseq in approach_sequences(bearing, H, float(LIMITS[3])):
                        cands.append(aseq)
                        names.append(aname)
                near_due = (args.near_goal_dist > 0 and d_here <= args.near_goal_dist
                            and (step - best_step) / step_hz >= args.near_goal_after_s)
                if near_due:
                    if args.near_arc_yaw > 0:
                        near_dx_cmd = args.fwd_dx if args.dx_scale == 1.0 else min(args.fwd_dx * args.dx_scale, 1.0)
                        # A cruise arc turns on about a 4 m radius and skims past the 3 m ball.
                        # Tighten while the nose is still well off the goal.
                        tight_rad = (math.radians(args.near_tight_bearing_deg)
                                     if args.near_tight_bearing_deg > 0 else 0.25)
                        if abs(bearing) > tight_rad:
                            cap, near_dx_cmd = args.near_tight_yaw, min(near_dx_cmd, args.near_tight_dx)
                        else:
                            cap = args.near_arc_yaw
                        cands.append(goal_arc(bearing, H, near_dx_cmd, cap))
                        names.append("near_arc")
                    for dx in near_dx:
                        _, seq = sample_macro(rng, H, bearing, name="goal_turn_fwd")
                        seq[seq[:, 3] == 0, 0] = dx
                        cands.append(seq)
                        names.append("near_creep")
                cands = np.stack(cands)
                follow_due = (args.follow_after_s > 0 and not follow_side and d_here <= args.follow_dist
                              and (step - max(best_step, follow_end)) / step_hz >= args.follow_after_s)
                if follow_side or follow_due:
                    cands = np.concatenate([cands, fan])
                    names += ["follow_fan"] * len(fan)
                # The nose only yaws as fast as the velocity can rotate. The model
                # still picks the command; a goal turn keeps its angle across the horizon.
                yaw_max = velocity_yaw_limit_rad(
                    math.hypot(float(state[3]), float(state[4])),
                    float(env.config.max_accel_mps2), 1.0 / step_hz)
                if math.isfinite(yaw_max):
                    cands = np.stack([spread_yaw_to_velocity(seq, yaw_max) for seq in cands])
                allowed = altitude_allowed(cands, state, goal)
                if args.alt_fix:
                    allowed &= altitude_allowed(cands[:, :int(args.replan_every)], state, goal)
                if args.alt_band:
                    banded = allowed & altitude_band_allowed(
                        cands, state[2], z_lo, z_hi, int(args.replan_every), args.alt_band_return)
                    allowed = banded if banded.any() else allowed
                if args.fov_max_deg > 0:
                    seen = allowed & visible_motion_allowed(cands, int(args.replan_every), args.fov_max_deg)
                    allowed = seen if seen.any() else allowed
                mem_blocked = 0
                if args.mem_clear_m > 0:
                    clear = memory_clear(candidate_waypoints(cands, state, args.mem_steps), state[:3],
                                         np.concatenate(mem), args.mem_clear_m, args.mem_dz)
                    mem_blocked = int((allowed & ~clear).sum())
                    allowed = allowed & clear if (allowed & clear).any() else allowed
                seen_blocked = 0
                if args.seen_clear_m > 0 and seen_hist:
                    seen_ok = step_seen_clear(seen_hist, state, cands, args.seen_clear_m,
                                              args.seen_keep_m, args.seen_dz_m)
                    seen_blocked = int((allowed & ~seen_ok).sum())
                    allowed = allowed & seen_ok
                model_allowed = allowed.copy()
                geom = np.ones(len(cands), dtype=bool)
                depth_blocked = 0
                if args.depth_pick and hasattr(env, "config"):
                    cfg = env.config
                    hfov = float(cfg.fov_deg)
                    aspect = float(cfg.capture_height) / float(cfg.capture_width)
                    vfov = math.degrees(2.0 * math.atan(math.tan(math.radians(hfov) / 2.0) * aspect))
                    if args.input_depth == "da3" and depth is not None:
                        depth_img = capture_depth(depth, cfg.capture_width, cfg.capture_height)
                    else:
                        raw = getattr(env, "_depth", None)
                        depth_img = np.asarray(raw if raw is not None else obs.depth, np.float32)
                    geom = depth_prefix_ok(
                        cands, depth_img, state, hfov, vfov,
                        float(cfg.body_radius_m), 1.0 / step_hz, float(cfg.vel_response), n_steps=2,
                        max_accel_mps2=float(getattr(cfg, "max_accel_mps2", 0.0)),
                        trust_m=float(args.depth_trust_m))
                    depth_blocked = int((allowed & ~geom).sum())
                    allowed = allowed & geom
                    # The stop line keeps the nearest DA3 pixel. The capture shrink
                    # used for the depth check can skip that pixel and read long.
                    line_img = depth_img
                    if args.input_depth == "da3" and depth is not None:
                        line_img = capture_depth_min(depth, cfg.capture_width, cfg.capture_height)
                    tube_m = stopping_line_clearance_m(
                        line_img, state, hfov, vfov, float(cfg.body_radius_m))
                    band_m = level_band_m(line_img, hfov, vfov)
                    stop_line_m = min(tube_m, band_m)
                    raw_gt = getattr(env, "_depth", None)
                    if args.input_depth == "da3" and raw_gt is not None:
                        gt_tube = stopping_line_clearance_m(
                            raw_gt, state, hfov, vfov, float(cfg.body_radius_m))
                        stop_line_gt_m = min(gt_tube, level_band_m(raw_gt, hfov, vfov))
                    vel = np.array([float(state[3]), float(state[4]), float(state[5])], np.float64)
                    yaw_now = float(state[6])
                    # The consequence model sees this depth and picks the command.
                    # The band minimum is logged beside it. It does not delete candidates.
                    speed_now = math.hypot(float(state[3]), float(state[4]))
                    budget = goal_stop_clearance_m(
                        stop_line_m if math.isfinite(stop_line_m) else float("inf"),
                        speed_now, 1.0 / step_hz)
                    line_blocked = 0
                    stop_line_jump = False
                    cap_mps = speed_cap_mps(budget)
                    stop_cap_mps = None if not math.isfinite(cap_mps) else float(cap_mps)
                    prev_stop_xy = state[:2].copy()
                    prev_stop_vel = vel
                    prev_stop_yaw = yaw_now
                if seen is not None and args.depth_pick and hasattr(env, "config"):
                    from experiments.aerial.rl.env.carla_env import camera_points
                    from experiments.aerial.rl.map_speed import BoxMap as CellMap, path_blocked, plan_path as replan_path

                    new_cells = seen.add(camera_points(depth_img, hfov, vfov), state)
                    if new_cells:
                        pending_replan = True
                    if (pending_replan and n_replans < int(args.max_replans)
                            and step - last_replan >= int(args.replan_gap_steps)):
                        pending_replan = False
                        if path_blocked(pos, CellMap(seen.cell_boxes(seen.cells, float(state[2]))), s_cursor,
                                        float(args.replan_ahead_m), 6.0):
                            here = np.array([float(state[0]), float(state[1]), float(state[2])])
                            new_pos = replan_path(seen.map, here, goal, straight_fallback=False)
                            last_replan = step
                            n_replans += 1
                            if new_pos is None:
                                logger.info("%s replan %d at step %d: no path, keeping the old one", r["route_id"], n_replans, step)
                            else:
                                pos = new_pos
                                arc_offset, s_cursor = float(arc_s), 0.0
                                new_len = float(np.sum(np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1)))
                                ref_len = arc_offset + new_len
                                best_d, best_step = new_len, step
                                logger.info("%s replan %d at step %d: %d seen cells, new path %d vertices %.0f m",
                                            r["route_id"], n_replans, step, len(seen.cells), len(pos), new_len)
                fast = np.zeros(len(cands), dtype=bool)
                map_blocked = 0
                if box_map is not None:
                    from experiments.aerial.rl.map_speed import corner_speed_cap, fast_ok

                    corner_cap = float("inf")
                    if args.map_path and float(args.corner_turn_deg) > 0.0:
                        corner_cap = corner_speed_cap(pos, state[:2], float(env.config.max_accel_mps2),
                                                      float(np.radians(float(args.corner_turn_deg))))
                    mok, fast = fast_ok(cands, state, seen.map if seen is not None else box_map, 1.0 / step_hz, float(env.config.vel_response),
                                        float(env.config.max_accel_mps2), d_here, float(args.approach_m),
                                        clear_m=float(args.map_clear_m), interior_m=float(args.map_interior_m),
                                        corner_cap_mps=corner_cap)
                    map_blocked = int((allowed & ~mok).sum())
                    allowed = allowed & mok
                speed_now = math.hypot(float(state[3]), float(state[4]))
                goal_clear = goal_stop_clearance_m(d_here, speed_now, 1.0 / step_hz)
                goal_ok = stopping_line_allowed(
                    cands, d_here, 1.0 / step_hz, speed_mps=speed_now, state=state,
                    vel_response=float(env.config.vel_response),
                    max_accel_mps2=float(env.config.max_accel_mps2))
                goal_blocked = int((allowed & ~goal_ok).sum())
                allowed = allowed & goal_ok
                goal_cap_mps = speed_cap_mps(goal_clear)
                turn_m = next_turn_distance_m(pos, state[:2])
                corner_cap_mps = corner_speed_limit_mps(
                    turn_m, speed_now, 1.0 / step_hz, float(env.config.max_accel_mps2))
                corner_ok = stopping_line_allowed(
                    cands, turn_m, 1.0 / step_hz, speed_mps=speed_now, floor_mps=RELEASED_MPS,
                    state=state, vel_response=float(env.config.vel_response),
                    max_accel_mps2=float(env.config.max_accel_mps2))
                corner_blocked = int((allowed & ~corner_ok).sum())
                allowed = allowed & corner_ok
                if float(args.approach_m) > 0.0 and d_here <= float(args.approach_m):
                    dx_cap = approach_dx_cap(
                        d_here, float(args.approach_m), float(args.approach_gain),
                        1.0 / step_hz, float(act_lim[0]) if act_lim is not None else float(LIMITS[0]))
                    allowed = allowed & (np.hypot(cands[:, 0, 0], cands[:, 0, 1]) <= dx_cap + 1e-6)
                if hasattr(env, "config"):
                    force_aligned_brake = aligned_brake_required(
                        horizontal_speed_after_mps(
                            state, cands, 1.0 / step_hz,
                            float(env.config.vel_response),
                            float(env.config.max_accel_mps2)),
                        allowed)
                if subgoal_source == "dropped":
                    s = np.zeros(len(cands), np.float64)
                    p = np.zeros(len(cands), np.float64)
                    fwd_clear = np.zeros(len(cands), np.float64)
                else:
                    s, p, fwd_clear = score(list(dhist), list(ahist), state, aim, prev, cands, np.asarray(obs.rgb),
                                            pose_hist)
                    surv_for_aim = (args.goal_surv_min if args.goal_surv_min > 0 and d_here <= args.goal_surv_dist
                                    else args.surv_min)
                    if (guide is not None and subgoal_source not in ("goal", "seen")
                            and not (allowed & (s >= surv_for_aim)).any()):
                        if guide.blocks_heading(state[:3], goal):
                            subgoal_source = "dropped"
                            s = np.zeros(len(cands), np.float64)
                            p = np.zeros(len(cands), np.float64)
                            fwd_clear = np.zeros(len(cands), np.float64)
                        else:
                            s, p, fwd_clear = score(list(dhist), list(ahist), state, goal, prev, cands,
                                                    np.asarray(obs.rgb), pose_hist)
                            aim, subgoal_source = goal, "goal_fallback"
                if fast.any():
                    s = np.where(fast, 1.0, s)
                    if (allowed & fast).any():
                        k = int(args.fast_prog_steps) or int(cands.shape[1])
                        if args.map_path:
                            from experiments.aerial.rl.map_speed import path_progress

                            p = path_progress(candidate_waypoints(cands, state, k)[:, -1], pos)
                        else:
                            p = closest_progress(cands[:, :k], state, goal)
                if float(args.approach_m) > 0.0 and d_here <= float(args.approach_m):
                    p = closest_progress(cands, state, goal)
                if (args.escape_after_s > 0 and step >= escape_until
                        and (step - max(best_step, escape_end)) / step_hz >= args.escape_after_s):
                    escape_until = step + int(round(args.escape_s * step_hz))
                    escape_end = escape_until
                escaping = step < escape_until
                pick_allowed = allowed
                if args.commit_after_s > 0:
                    side = candidate_side(cands)
                    safe = allowed & (s >= args.surv_min)
                    if (step >= commit_until and np.linalg.norm(state[:3] - goal) <= args.commit_dist
                            and (step - max(best_step, commit_end)) / step_hz >= args.commit_after_s):
                        best = {sd: float(fwd_clear[safe & (side == sd)].max()) for sd in (-1.0, 1.0)
                                if (safe & (side == sd)).any()}
                        if best:
                            commit_side = max(best, key=best.get)
                            commit_until = step + int(round(args.commit_s * step_hz))
                            commit_end = commit_until
                    if step < commit_until and (safe & (side == commit_side)).any():
                        pick_allowed = allowed & (side == commit_side)
                committing = pick_allowed is not allowed
                follow_c, alpha, nopass_used, braking, spinning, holding = -1, None, False, False, False, False
                skirting, skirt_log, gap_sign, gap_m = False, None, None, None
                reorienting = False
                aim_yaw = 0.0
                if follow_side or follow_due:
                    alpha, dlen = goal_offset(cands, bearing, 1.0 / step_hz)
                    safe = allowed & (s >= args.surv_min)
                    if follow_due:
                        follow_side = follow_side_choice(alpha, dlen, safe, fwd_clear, bearing)
                        follow_start, follow_d, follow_turn, follow_switched = step, d_here, 0.0, False
                        follow_side_d = d_here
                    elif (d_here <= follow_d - args.follow_leave_m
                          and (args.follow_mline_m <= 0 or mline_dist(state[:2]) <= args.follow_mline_m)
                          and (safe & (dlen >= 0.5) & (np.abs(alpha) <= math.radians(args.follow_leave_deg))).any()):
                        follow_side, follow_end = 0.0, step
                    elif ((step - follow_start) / step_hz >= args.follow_max_s or abs(follow_turn) >= 1.5 * math.pi
                          or d_here > follow_side_d + args.follow_away_m):
                        if follow_switched:
                            follow_side, follow_end = 0.0, step
                        else:
                            follow_side, follow_start, follow_turn, follow_side_d = -follow_side, step, 0.0, d_here
                            follow_switched = True
                    if follow_side:
                        follow_c = follow_pick(alpha, dlen, safe, follow_side)
                        if follow_c < 0:
                            spin = [i for i in range(len(cands)) if names[i] == "follow_fan" and allowed[i]
                                    and dlen[i] < 0.5 and np.sign(cands[i, 0, 3]) == follow_side]
                            follow_c = spin[0] if spin else -1
                surv_pick = (args.goal_surv_min if args.goal_surv_min > 0 and d_here <= args.goal_surv_dist
                             else args.surv_min)
                depth_override = False
                if args.depth_pick and (model_allowed & (s >= surv_pick)).any():
                    model_c = int(select_candidate(
                        s, fwd_clear if escaping else p, model_allowed, surv_pick))
                    depth_override = not bool(geom[model_c])
                if args.policy == "goal_line":
                    c = names.index("goal_turn_fwd")
                elif follow_c >= 0:
                    c = follow_c
                elif near_due and args.near_arc_yaw > 0 and (
                        near_c := choose_near(names, cands, s, pick_allowed, bearing, surv_pick)) >= 0:
                    c = near_c
                elif near_due and args.near_arc_yaw <= 0 and (
                        near_c := near_pick(cands, bearing, allowed & (s >= args.surv_min), p,
                                            1.0 / step_hz, args.near_goal_deg)) >= 0:
                    c = near_c
                else:
                    c = select_candidate(s, fwd_clear if escaping else p, pick_allowed, surv_pick)
                    passing = pick_allowed & (s >= surv_pick)
                    c_np = -1
                    if args.nopass_margin > 0 and not escaping and pick_allowed.any():
                        if not passing.any():
                            c_np = nopass_pick(cands, bearing, s, p, pick_allowed, args.nopass_margin,
                                               args.nopass_floor, args.nopass_min_prog, 1.0 / step_hz)
                        elif (args.nopass_stall_prog > 0 and float(p[passing].max()) < args.nopass_stall_prog
                              and goal_offset(cands[c:c + 1], bearing, 1.0 / step_hz)[1][0] < 0.5):
                            c_np = nopass_pick(cands, bearing, s, p, passing, 1.0, surv_pick,
                                               args.nopass_min_prog, 1.0 / step_hz)
                    if c_np >= 0:
                        c, nopass_used = c_np, True
                    elif (args.brake_speed > 0 and not passing.any()
                          and math.hypot(float(state[3]), float(state[4])) > args.brake_speed):
                        braking = True
                    elif args.spin_nopass and not passing.any() and subgoal_source == "seen":
                        if (args.brake_speed > 0
                                and math.hypot(float(state[3]), float(state[4])) > args.brake_speed):
                            braking = True
                        elif abs(float(bearing)) > math.radians(20.0):
                            cap = min(float(LIMITS[3]), args.spin_yaw) if args.spin_yaw > 0 else float(LIMITS[3])
                            reorienting, aim_yaw = True, stall_yaw(float(bearing), cap)
                        else:
                            holding = True
                    elif args.spin_nopass and not passing.any():
                        spinning = True
                        spin_side = spin_side or open_turn_sign(dhist[-1])
                    elif not pick_allowed.any():
                        spinning = True
                        spin_side = spin_side or open_turn_sign(dhist[-1])
                    if passing.any():
                        spin_side = 0.0
                    if args.fwd_hold_m > 0 and not braking and not spinning:
                        c = hold_straight(names, s, fwd_clear if escaping else p, pick_allowed, c,
                                          surv_pick, args.fwd_hold_m)
                    if args.slide_dx > 0 and args.move_dx > 0 and not braking and not spinning:
                        c = prefer_motion(names, cands, s, pick_allowed, c, surv_pick)
                    if args.align_bearing_deg > 0 and not braking and not spinning:
                        aligned = choose_align(names, s, pick_allowed, bearing, surv_pick,
                                               math.radians(args.align_bearing_deg), args.align_slack)
                        if aligned >= 0:
                            c = aligned
                    if args.yield_sag > 0 and not braking and not spinning:
                        c = prefer_safer_turn(names, cands, s, pick_allowed, c, surv_pick, args.yield_sag)
                    if args.skirt_min_d > 0:
                        goal_open = any(names[i] in ("fwd", "goal_arc") and bool(pick_allowed[i])
                                        and float(s[i]) >= float(surv_pick) for i in range(len(names)))
                        far = d_here >= args.skirt_min_d and (d0 - d_here) >= args.skirt_after_m
                        side_surv = None
                        if far and not goal_open and not skirt_gave_up:
                            yaw_step = args.skirt_yaw if args.skirt_yaw > 0 else 0.10
                            arcs = np.stack([
                                side_arc(-1.0, H, args.fwd_dx, yaw_step),
                                side_arc(1.0, H, args.fwd_dx, yaw_step),
                            ])
                            s_side, _, _ = score(list(dhist), list(ahist), state, aim, prev, arcs,
                                                 np.asarray(obs.rgb), pose_hist)
                            side_surv = (float(s_side[0]), float(s_side[1]))
                            skirt_log = side_surv
                            left_m, right_m = upper_halves(dhist[-1])
                            if left_m is not None:
                                gap_m = (left_m, right_m)
                                gap_sign = upper_gap_sign(dhist[-1], args.skirt_gap)
                        start = bool(side_surv is not None and gap_sign is not None
                                     and skirt_tie(side_surv[0], side_surv[1], surv_pick, args.skirt_tie))
                        do_skirt, clear, skirt_closed, skirt_open = skirt_gate(
                            goal_open, far, skirt_closed, skirt_open, skirt_side, skirt_gave_up,
                            max(1, int(args.skirt_release)), start)
                        if clear:
                            skirt_side, skirt_flips, skirt_gave_up = 0.0, 0, False
                        if do_skirt and skirt_side != 0.0 and goal_open:
                            skirting, braking, spinning = True, False, False
                        elif do_skirt:
                            proposal = float(gap_sign) if gap_sign is not None else float(
                                skirt_side if skirt_side != 0.0 else 1.0)
                            yawed = 0.0 if skirt_side == 0.0 else (
                                (float(state[6]) - skirt_yaw0 + math.pi) % (2.0 * math.pi) - math.pi)
                            side, skirt_flips, gave_up = skirt_hold(
                                skirt_side, yawed, math.radians(args.skirt_yaw_cap_deg), proposal, skirt_flips)
                            if gave_up or side == 0.0:
                                skirt_side, skirt_gave_up = 0.0, True
                            else:
                                if side != skirt_side:
                                    skirt_yaw0 = float(state[6])
                                skirt_side = float(side)
                                skirting, braking, spinning = True, False, False
                if subgoal_source == "dropped":
                    fast = args.brake_speed > 0 and math.hypot(float(state[3]), float(state[4])) > args.brake_speed
                    if fast:
                        braking, spinning, skirting = True, False, False
                    else:
                        braking, spinning, skirting = False, True, False
                        spin_side = spin_side or open_turn_sign(dhist[-1])
                elif (args.seen_clear_m <= 0 and not args.no_corner_turn
                      and not (guide is not None and guide.use_seen)
                      and not braking and not spinning and not skirting
                      and not reorienting
                      and (side_turn := corner_turn(dhist[-1])) is not None
                      and (abs(float(cands[c, 0, 0])) > 0.2 or abs(float(cands[c, 0, 1])) > 0.2
                           or float(cands[c, 0, 3]) * side_turn <= 0.0)):
                    # One side is the corner, the other side is open. Do not fly the step.
                    cap = min(float(LIMITS[3]), args.spin_yaw) if args.spin_yaw > 0 else float(LIMITS[3])
                    fast = args.brake_speed > 0 and math.hypot(float(state[3]), float(state[4])) > args.brake_speed
                    if fast:
                        braking, reorienting = True, True
                        aim_yaw = float(side_turn) * cap
                    else:
                        reorienting, aim_yaw = True, float(side_turn) * cap
                elif (not braking and not spinning and not skirting and schematic_aim is not None
                      and leaves_point(state[:2], float(state[6]), schematic_aim[:2], cands[c, 0])):
                    # Only this step is flown. If it walks away from the schematic point, yaw
                    # toward the point instead. The 10-step progress score can still look fine.
                    cap = min(float(LIMITS[3]), args.spin_yaw) if args.spin_yaw > 0 else float(LIMITS[3])
                    yaw_cmd = stall_yaw(
                        goal_bearing_body(state[:3], float(state[6]), schematic_aim), cap)
                    fast = args.brake_speed > 0 and math.hypot(float(state[3]), float(state[4])) > args.brake_speed
                    if fast:
                        braking, reorienting = True, True
                    else:
                        reorienting, aim_yaw = True, float(yaw_cmd)
                if force_aligned_brake:
                    braking = True
                    spinning = False
                    reorienting = False
                    skirting = False
                    holding = False
                plan = [np.asarray(a, np.float64) for a in cands[c]]
                hold_z = 0.5 * (z_lo + z_hi) if args.brake_hold_alt else None
                if braking:
                    brake_lim = act_lim if act_lim is not None else LIMITS
                    plan = [brake_action(state, step_hz, np.asarray(brake_lim, np.float64), hold_z)] + [np.zeros(4)] * (H - 1)
                elif reorienting:
                    plan = [np.array([0.0, 0.0, alt_hold_dz(state, hold_z), aim_yaw])] + [np.zeros(4)] * (H - 1)
                elif holding:
                    plan = [np.array([0.0, 0.0, alt_hold_dz(state, hold_z), 0.0])] + [np.zeros(4)] * (H - 1)
                elif spinning:
                    spin_yaw = min(float(LIMITS[3]), args.spin_yaw) if args.spin_yaw > 0 else float(LIMITS[3])
                    plan = [np.array([0.0, 0.0, alt_hold_dz(state, hold_z), spin_side * spin_yaw])] + [np.zeros(4)] * (H - 1)
                elif skirting:
                    yaw_step = args.skirt_yaw if args.skirt_yaw > 0 else 0.10
                    plan = [np.asarray(a, np.float64) for a in side_arc(skirt_side, H, args.fwd_dx, yaw_step)]
                family = ("brake" if braking else "hold" if holding else "yaw_aim" if reorienting
                          else "spin_nopass" if spinning else "skirt" if skirting else names[c])
                if args.goal_bypass and d_here > 20.0 and bypass_tries < 6:
                    stalled_s = (step - best_step) / step_hz
                    if bypass_mode == "" and stalled_s >= float(args.bypass_after_s):
                        bypass_mode = "yaw"
                        bypass_side = open_turn_sign(dhist[-1])
                        bypass_yawed = 0.0
                    if bypass_mode == "yaw":
                        # Stop at 45 deg off the goal. Adding a fixed turn on top of an
                        # existing offset points the nose away from the goal.
                        if abs(float(bearing)) >= math.radians(45.0):
                            bypass_mode = "leg"
                            bypass_leg_left = float(args.bypass_leg_m)
                        else:
                            yaw_step = min(float(LIMITS[3]), math.radians(12.0))
                            # Positive body yaw turns toward a positive bearing, so the
                            # offset grows with the opposite sign. Near zero, use the open side.
                            if abs(float(bearing)) < math.radians(8.0):
                                grow = bypass_side if bypass_side != 0.0 else 1.0
                            else:
                                grow = -1.0 if float(bearing) >= 0.0 else 1.0
                            bypass_yawed += yaw_step
                            if bypass_yawed >= math.radians(80.0):
                                bypass_mode = "leg"
                                bypass_leg_left = float(args.bypass_leg_m)
                            else:
                                plan = [np.array([0.0, 0.0, 0.0, grow * yaw_step])] + [np.zeros(4)] * (H - 1)
                                family = "bypass_yaw"
                    if bypass_mode == "leg":
                        if d_here > best_d + 40.0:
                            bypass_mode = ""
                            bypass_tries += 1
                            cap = min(float(LIMITS[3]), 0.25)
                            plan = [np.array([0.0, 0.0, 0.0, float(np.clip(bearing, -cap, cap))])] + [np.zeros(4)] * (H - 1)
                            family = "bypass_yaw"
                        else:
                            plan = [np.array([float(args.fwd_dx), 0.0, 0.0, 0.0])] + [np.zeros(4)] * (H - 1)
                            family = "bypass_leg"
                            bypass_leg_left -= float(args.fwd_dx)
                            if bypass_leg_left <= 0.0:
                                bypass_mode = ""
                                bypass_tries += 1
                if guide is not None:
                    scene_kf = kf_id
                    scene_yaw = float(state[6])
                    # The in-place turn is not a miss. Recording survival 0 would block each
                    # heading on the way to the schematic point, including that point's own.
                    if reorienting or holding:
                        scene_surv = max(float(s[c]), float(args.surv_min))
                    else:
                        scene_surv = 0.0 if (braking or spinning) else float(s[c])
                steps.append({"step": step, "family": family,
                              "surv": round(float(skirt_log[0 if skirt_side < 0 else 1]), 3) if skirting and skirt_log else round(float(s[c]), 3),
                              "skirt": 0 if not skirting else int(skirt_side),
                              "skirt_surv": None if skirt_log is None else [round(skirt_log[0], 3), round(skirt_log[1], 3)],
                              "gap": None if gap_sign is None else int(gap_sign),
                              "gap_m": None if gap_m is None else [round(gap_m[0], 2), round(gap_m[1], 2)],
                              "pred_prog": round(float(p[c]), 2), "escape": bool(escaping),
                              "commit": int(commit_side) if committing else 0,
                              "follow": int(follow_side), "near": bool(near_due), "nopass": bool(nopass_used),
                              "alpha_deg": None if alpha is None else round(math.degrees(float(alpha[c])), 1),
                              "n_pass": int((allowed & (s >= args.surv_min)).sum()),
                              "d_goal": round(float(np.linalg.norm(state[:3] - goal)), 1),
                              "yaw": round(float(state[6]), 4),
                              "z_off": round(float(state[2] - goal[2]), 2),
                              "speed": round(math.hypot(float(state[3]), float(state[4])), 2),
                              "mem_blocked": mem_blocked, "seen_blocked": seen_blocked,
                              "depth_blocked": int(depth_blocked),
                              "line_blocked": int(line_blocked),
                              "stop_line_m": None if stop_line_m is None or not math.isfinite(stop_line_m) else round(float(stop_line_m), 2),
                              "stop_line_gt_m": None if stop_line_gt_m is None or not math.isfinite(stop_line_gt_m) else round(float(stop_line_gt_m), 2),
                              "stop_cap_mps": None if stop_cap_mps is None else round(float(stop_cap_mps), 1),
                              "band_m": None if band_m is None or not math.isfinite(band_m) else round(float(band_m), 1),
                              "goal_blocked": int(goal_blocked),
                              "goal_cap_mps": None if not math.isfinite(goal_cap_mps) else round(float(goal_cap_mps), 1),
                              "turn_m": None if not math.isfinite(turn_m) else round(float(turn_m), 1),
                              "corner_blocked": int(corner_blocked),
                              "corner_cap_mps": None if not math.isfinite(corner_cap_mps) else round(float(corner_cap_mps), 1),
                              "stop_line_jump": bool(stop_line_jump),
                              "map_blocked": int(map_blocked),
                              "depth_override": bool(depth_override),
                              "cand_family": names, "cand_surv": np.round(s, 3).tolist(),
                              "cand_pred_prog": np.round(p, 2).tolist(), "cand_allowed": allowed.tolist()})
                if guide is not None:
                    steps[-1]["subgoal"] = subgoal_source
                    steps[-1]["aim_m"] = round(float(np.linalg.norm(np.asarray(aim)[:2] - state[:2])), 1)
                    steps[-1]["placed_m"] = round(float(np.linalg.norm(np.asarray(placed_aim)[:2] - state[:2])), 1)
                    if guide.use_far and guide.continuation.far_point is not None:
                        far = guide.continuation.far_point
                        steps[-1]["far_m"] = round(float(np.linalg.norm(far[:2] - state[:2])), 1)
                        steps[-1]["placed"] = placed_source
            planned = np.asarray(plan.pop(0), np.float64)
            fly = planned.copy()
            goal_d = float(np.linalg.norm(np.asarray(obs.position, dtype=np.float64)[:3] - goal))
            if float(args.approach_m) > 0.0 and goal_d <= float(args.approach_m):
                cap_v = max(0.5 * step_hz, float(args.approach_gain) * goal_d)
                st_now = np.asarray(obs.state, np.float64)
                if math.hypot(float(st_now[3]), float(st_now[4])) > cap_v:
                    fly = bleed_horizontal(fly, st_now, cap_v, 1.0 / step_hz)
            # This frame's depth line caps speed. Yaw stays the model's.
            if steps and steps[-1].get("stop_cap_mps") is not None:
                cap_now = float(steps[-1]["stop_cap_mps"])
                st_now = np.asarray(obs.state, np.float64)
                if math.hypot(float(st_now[3]), float(st_now[4])) > cap_now + 0.5:
                    fly = bleed_horizontal(fly, st_now, cap_now, 1.0 / step_hz)
            if (args.cruise_mps > 0.0 and bypass_mode == "" and float(fly[0]) > 0.2
                    and abs(float(fly[3])) < 0.03
                    and goal_d > float(args.cruise_near_m)
                    and forward_clear_m(dhist[-1]) >= float(args.cruise_clear_m)):
                fly[0] = float(args.cruise_mps) / step_hz
            if follow_side:
                follow_turn += float(fly[3]) / step_hz
            if steps and hasattr(env, "config") and getattr(env, "_depth", None) is not None:
                from experiments.aerial.rl.env.carla_env import nose_clearance_m
                cfg = env.config
                aspect = float(cfg.capture_height) / float(cfg.capture_width)
                vfov = math.degrees(2.0 * math.atan(math.tan(math.radians(float(cfg.fov_deg)) / 2.0) * aspect))
                gt_fwd = nose_clearance_m(env._depth, float(cfg.fov_deg), vfov)
                steps[-1]["gt_fwd_m"] = None if not math.isfinite(gt_fwd) else round(float(gt_fwd), 2)
            if args.input_depth == "da3" and args.depth_block and depth is not None and hasattr(env, "config"):
                env._depth = capture_depth(depth, env.config.capture_width, env.config.capture_height)
            obs, _ = env.step(fly)
            prev = (fly if float(args.approach_m) > 0.0 and goal_d <= float(args.approach_m)
                    else planned).astype(np.float32)
            depth = pred.predict_depth(obs, rgb=(None if da3_hw is None else np.array(env._rgb, copy=True)))
            remember(obs, depth)
            ahist.append(prev)
            dhist.append(pool_model_depth(np.asarray(obs.depth if args.input_depth == "gt" else depth, np.float32), da3_hw is not None))
            note_pose()
            if args.mem_clear_m > 0:
                mem.append(depth_points(dhist[-1], np.asarray(obs.state, np.float64), args.mem_range))
            remember_seen()
            p_now = np.asarray(obs.position, dtype=np.float64)
            traj.append(p_now.tolist())
            d_now = float(np.linalg.norm(p_now - goal))
            if steps and step % 20 == 0:
                last = steps[-1]
                logger.info(
                    "line step=%d spd=%.1f cap=%s line=%s gt_line=%s turn=%s corner_cap=%s fam=%s jump=%s line_blocked=%s corner_blocked=%s",
                    step, math.hypot(float(obs.state[3]), float(obs.state[4])),
                    last.get("stop_cap_mps"), last.get("stop_line_m"), last.get("stop_line_gt_m"),
                    last.get("turn_m"), last.get("corner_cap_mps"),
                    last.get("family"), int(bool(last.get("stop_line_jump"))),
                    last.get("line_blocked"), last.get("corner_blocked"))
            if (args.cruise_mps > 0.0 or args.goal_bypass) and step % 500 == 0:
                logger.info("step=%d d=%.0f z=%.1f spd=%.1f bypass=%s",
                            step, d_now, float(p_now[2]),
                            math.hypot(float(obs.state[3]), float(obs.state[4])), bypass_mode or "-")
            if guide is not None and guide.record:
                guide.note(scene_kf, scene_yaw, scene_surv,
                           float(np.linalg.norm(np.asarray(traj[-2]) - goal)), d_now,
                           bool(obs.collided), float(args.surv_min), p_now)
            if bool(obs.collided):
                # A depth stop only cancels the translation and drops the speed.
                # Ending the route there would turn every close approach into a miss.
                if get_contact().get("object_name") != "depth":
                    end = "collision"
                    break
                if steps:
                    steps[-1]["depth_stop"] = True
            if d_now <= float(args.success_dist):
                end = "arrived"
                break
            if p_now[2] < float(args.min_z_m):
                end = "altitude_low"
                break
            if args.polyline_ahead_m > 0:
                _, s_cursor, arc_s = polyline_lookahead(
                    pos, p_now[:2], s_cursor, float(args.polyline_ahead_m))
                arc_s += arc_offset
                remain = float(ref_len - arc_s)
                if remain <= best_d - 1.0:
                    best_d, best_step = remain, step
                    if bypass_mode == "":
                        bypass_tries, bypass_yawed = 0, 0.0
                elif (step - best_step) / step_hz >= float(
                        args.bypass_giveup_s if (args.goal_bypass and (bypass_mode or bypass_tries)) else args.stuck_s):
                    end = "stuck"
                    break
                if step % 100 == 0:
                    logger.info("polyline step=%d arc=%.0f/%.0f remain_goal=%.0f z=%.1f",
                                step, arc_s, ref_len, d_now, float(p_now[2]))
            elif d_now <= best_d - 1.0:
                best_d, best_step = d_now, step
                if bypass_mode == "":
                    bypass_tries, bypass_yawed = 0, 0.0
            elif (step - best_step) / step_hz >= float(
                    args.bypass_giveup_s if (args.goal_bypass and (bypass_mode or bypass_tries)) else args.stuck_s):
                end = "stuck"
                break
        p_end = np.asarray(traj[-1])
        d_final = float(np.linalg.norm(p_end - goal))
        d_min = float(min(np.linalg.norm(np.asarray(traj) - goal, axis=1)))
        fam_count: Dict[str, int] = {}
        for s_ in steps:
            fam_count[s_["family"]] = fam_count.get(s_["family"], 0) + 1
        ep = {
            "route_id": r["route_id"],
            "route_len_m": round(ref_len, 1),
            "map_replans": int(n_replans),
            "seen_cells": len(seen.cells) if seen is not None else 0,
            "arc_m": round(float(arc_s), 1),
            "arc_progress_ratio": round(float(arc_s) / max(1e-3, ref_len), 3),
            "end_reason": end,
            "arrived": end == "arrived",
            "severe_collision": end == "collision",
            "stuck": end == "stuck",
            "progress_ratio": round(float(np.clip(max(0.0, d0 - d_final) / max(1e-3, ref_len), 0, 1)), 3),
            "collided_at_step": len(traj) - 1 if end == "collision" else None,
        "d_start_m": round(d0, 1),
            "d_final_m": round(d_final, 1),
            "d_min_m": round(d_min, 1),
            "steps": len(traj) - 1,
            "wall_s": round(time.time() - t0, 1),
            "picked_families": fam_count,
            "z_range": [round(float(np.min(np.asarray(traj)[:, 2])), 1), round(float(np.max(np.asarray(traj)[:, 2])), 1)],
            "reset_contact": reset_contact,
            "settle_s": round(settle_s, 2),
            "start_offset_m": round(float(np.linalg.norm(np.asarray(traj[0]) - start)), 2),
            "collision_contact": get_contact() if end == "collision" else None,
            "depth_stops": sum(1 for s_ in steps if s_.get("depth_stop")),
            "gt_fwd_lt1": sum(1 for s_ in steps if s_.get("gt_fwd_m") is not None and float(s_["gt_fwd_m"]) < 1.0),
        }
        np.savez_compressed(out / f"traj_{r['route_id']}.npz", traj=np.asarray(traj, np.float32), goal=goal)
        jpgs = [x[0] for x in recent]
        np.savez_compressed(
            out / f"last_frames_{r['route_id']}.npz",
            jpeg=np.frombuffer(b"".join(jpgs), dtype=np.uint8),
            jpeg_offsets=np.cumsum([0] + [len(b) for b in jpgs]).astype(np.int64),
            da3_depth56=np.stack([x[1] for x in recent]).astype(np.float16),
            gt_depth56=np.stack([x[2] for x in recent]).astype(np.float16),
        )
        (out / f"steps_{r['route_id']}.json").write_text(json.dumps(steps), encoding="utf-8")
        results["episodes"].append(ep)
        eps = [e for e in results["episodes"] if "arrived" in e]
        results["summary"] = {
            "n": len(eps),
            "arrived": sum(e["arrived"] for e in eps),
            "severe_collision": sum(e["severe_collision"] for e in eps),
            "stuck": sum(e["stuck"] for e in eps),
            "mean_progress_ratio": round(float(np.mean([e["progress_ratio"] for e in eps])), 3),
            "gt_fwd_lt1": sum(int(e.get("gt_fwd_lt1", 0)) for e in eps),
        }
        res_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
        logger.info("%s end=%s prog=%.2f d_final=%.1f steps=%d gt<1=%d fam=%s", r["route_id"], end,
                    ep["progress_ratio"], d_final, ep["steps"], ep["gt_fwd_lt1"], fam_count)
        if guide is not None and guide.record:
            guide.save()
    logger.info("SUMMARY %s", results.get("summary"))
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
