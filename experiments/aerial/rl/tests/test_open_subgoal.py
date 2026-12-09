from __future__ import annotations

import math

import numpy as np

from experiments.aerial.rl.consequence_model import episode_windows
from experiments.aerial.rl.open_subgoal import choose_open_column, horizon_clearance, relabel_open_subgoal


def _depth(clear_fn) -> np.ndarray:
    d = np.full((56, 56), 3.0, np.float32)
    for c in range(56):
        d[:, c] = clear_fn(c)
    return d


def test_open_column_prefers_the_goal_when_the_center_is_clear():
    clear = np.full(56, 40.0)
    col, az, picked = choose_open_column(clear, np.array(0.0), 90.0)
    assert picked == 40.0
    assert abs(float(az)) < math.radians(2.0)
    assert 26 <= int(col) <= 29


def test_open_column_leaves_a_wall_for_the_nearer_opening():
    clear = np.full(56, 40.0)
    clear[24:33] = 2.0
    _col, az, picked = choose_open_column(clear, np.array(0.0), 90.0)
    assert picked >= 8.0
    assert abs(float(az)) > math.radians(4.0)


def test_open_column_goes_left_when_that_is_where_the_goal_and_the_gap_are():
    clear = np.full(56, 2.0)
    clear[:12] = 50.0
    _col, az, picked = choose_open_column(clear, np.array(1.2), 90.0)
    assert picked == 50.0
    assert float(az) > 0.0


def test_relabel_rewards_flying_into_the_opening_and_keeps_it_after_a_hit():
    n = 8
    state = np.zeros((n, 7), np.float32)
    state[:, 0] = np.arange(n)
    depth = np.stack([_depth(lambda c: 40.0) for _ in range(n)])
    coll = np.zeros(n, bool)
    coll[4] = True
    ep = {
        "state": state,
        "action": np.tile(np.array([1.0, 0, 0, 0], np.float32), (n, 1)),
        "collided": coll,
        "depth56": depth,
        "da3_depth56": depth,
        "macro": np.zeros(n, np.int16),
        "meta": {"goal": [100.0, 0.0, 0.0]},
    }
    w = episode_windows(ep, horizon=6)
    out = relabel_open_subgoal(ep, w, ahead_m=80.0)
    # Moving toward +x closes a subgoal that sits ahead. The label is negative.
    assert float(out["dgoal"][0, 0]) < 0.0
    assert float(out["dgoal"][0, 2]) <= float(out["dgoal"][0, 0])
    # collided[4] ends the window; later steps repeat that progress and stay valid.
    assert float(out["dgoal_valid"][0, 5]) == 1.0
    assert float(out["dgoal"][0, 5]) == float(out["dgoal"][0, 3])
    assert np.isfinite(horizon_clearance(depth[0])).all()
