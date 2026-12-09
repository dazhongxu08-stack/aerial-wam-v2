"""Progress toward the open column nearest the goal.

The straight-line goal sits behind a facade at the Town13 stalls, so every
safe action increases that distance and the only positive score is a turn
into the wall. This label puts a subgoal on the image column that is open
and closest in azimuth to the goal. Flying into that opening reduces the
label. The network still receives the final goal; only the trained progress
changes. A hit keeps the best progress reached, so the horizon-end output is
the metres actually closed rather than an untrained tail.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

BAND_ROWS = (20, 36)
MIN_CLEAR_M = 8.0
MIN_REACH_M = 2.0


def column_azimuths(n: int, hfov_deg: float) -> np.ndarray:
    """Left-positive azimuth of each pooled column, radians."""
    return (0.5 - (np.arange(n) + 0.5) / float(n)) * math.radians(float(hfov_deg))


def horizon_clearance(depth56: np.ndarray, rows: Tuple[int, int] = BAND_ROWS) -> np.ndarray:
    """Nearest depth in a level band, per column. ``depth56`` is (56, 56) or (N, 56, 56)."""
    d = np.asarray(depth56, np.float64)
    single = d.ndim == 2
    if single:
        d = d[None]
    band = d[:, rows[0]:rows[1]]
    band = np.where(np.isfinite(band) & (band > 0.05), band, np.inf)
    clear = band.min(axis=1)
    return clear[0] if single else clear


def choose_open_column(
    clear: np.ndarray,
    bearing: np.ndarray,
    hfov_deg: float,
    min_clear: float = MIN_CLEAR_M,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Column nearest the goal bearing among those at least ``min_clear`` open.

    A row with nothing that open falls back to its farthest column.
    Returns column index, azimuth (left-positive), and that column's clearance.
    """
    clear = np.asarray(clear, np.float64)
    bearing = np.asarray(bearing, np.float64)
    single = clear.ndim == 1
    if single:
        clear = clear[None]
        bearing = bearing[None]
    w = clear.shape[1]
    az = column_azimuths(w, hfov_deg)
    feasible = np.isfinite(clear) & (clear >= float(min_clear))
    has = feasible.any(axis=1)
    farthest = np.argmax(np.where(np.isfinite(clear), clear, -np.inf), axis=1)
    use = feasible.copy()
    use[~has, farthest[~has]] = True
    err = np.abs(np.arctan2(np.sin(az[None] - bearing[:, None]), np.cos(az[None] - bearing[:, None])))
    err = np.where(use, err, np.inf)
    col = np.argmin(err, axis=1).astype(np.int64)
    picked = clear[np.arange(len(col)), col]
    if single:
        return col[0], az[col[0]], picked[0]
    return col, az[col], picked


def relabel_open_subgoal(
    ep: Dict,
    w: Dict[str, np.ndarray],
    ahead_m: float = 80.0,
    min_clear_m: float = MIN_CLEAR_M,
    hfov_deg: float = 90.0,
) -> Dict[str, np.ndarray]:
    """Replace ``dgoal`` with the best closing of the open subgoal.

    Negative means closer, matching the final-goal label. Windows whose image
    has nowhere to stand a subgoal keep the original label. After a collision
    the remaining steps repeat the best value and stay valid, so the last
    step is trained.
    """
    state = np.asarray(ep["state"], np.float64)
    depth = np.asarray(ep["depth56"], np.float64)
    goal = np.asarray(ep["meta"]["goal"], np.float64)
    dg0 = np.asarray(w["dgoal"], np.float32)
    alive = np.asarray(w["alive"], np.float64)
    hit = np.asarray(w["hit"], np.float64)
    t_count, horizon = dg0.shape
    n = min(t_count, len(state) - 1, len(depth))
    clear = horizon_clearance(depth[:n])
    bearing = np.arctan2(goal[1] - state[:n, 1], goal[0] - state[:n, 0]) - state[:n, 6]
    col, az, picked = choose_open_column(clear, bearing, hfov_deg, min_clear_m)
    reach = np.minimum(float(ahead_m), np.maximum(0.0, picked - 2.0))
    use = np.isfinite(picked) & (reach >= MIN_REACH_M)
    heading = state[:n, 6] + az
    sub_x = state[:n, 0] + reach * np.cos(heading)
    sub_y = state[:n, 1] + reach * np.sin(heading)
    d0 = np.hypot(state[:n, 0] - sub_x, state[:n, 1] - sub_y)
    idx = np.arange(n)[:, None] + 1 + np.arange(horizon)[None, :]
    idx_c = np.clip(idx, 0, len(state) - 1)
    d_fut = np.hypot(state[idx_c, 0] - sub_x[:, None], state[idx_c, 1] - sub_y[:, None])
    delta = d_fut - d0[:, None]
    step_ok = alive[:n] > 0
    running = np.zeros(n, np.float64)
    seen = np.zeros(n, dtype=bool)
    best = np.zeros((n, horizon), np.float64)
    for k in range(horizon):
        good = step_ok[:, k]
        step = np.where(good, delta[:, k], running)
        running = np.where(good, np.where(seen, np.minimum(running, step), step), running)
        seen |= good
        best[:, k] = running
    hit_at = np.where(hit[:n] > 0, np.arange(horizon), horizon).min(axis=1)
    dg = np.array(dg0[:n], copy=True)
    dv = np.array(alive[:n], copy=True)
    for k in range(horizon):
        after = (hit_at < horizon) & (k > hit_at) & use
        take = use & ((step_ok[:, k]) | after)
        held = best[np.arange(n), np.clip(hit_at, 0, horizon - 1)]
        value = np.where(after, held, best[:, k])
        dg[:, k] = np.where(take, value, dg[:, k])
        dv[:, k] = np.where(take, 1.0, np.where(use, 0.0, dv[:, k]))
    w["dgoal"] = dg.astype(np.float32)
    w["dgoal_valid"] = dv.astype(np.float32)
    if n < t_count:
        pad_g = np.concatenate([w["dgoal"], dg0[n:]], axis=0)
        pad_v = np.concatenate([w["dgoal_valid"], np.zeros_like(dg0[n:])], axis=0)
        w["dgoal"] = pad_g
        w["dgoal_valid"] = pad_v
    return w
