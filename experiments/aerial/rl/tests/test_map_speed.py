import math

import numpy as np

from experiments.aerial.rl.env.carla_env import G_MPS2
from experiments.aerial.rl.map_speed import (
    BoxMap, corner_speed_cap, fast_candidates, fast_ok, goal_speed_cap, path_progress, plan_path, stop_path,
)

A = 2.0 * G_MPS2
DT = 0.2


def _box(x, y, ex=10.0, ey=10.0, z=200.0, ez=50.0):
    return [x, y, z, ex, ey, ez, 0.0]


def _state(speed, z=200.0):
    return np.array([0.0, 0.0, z, float(speed), 0.0, 0.0, 0.0])


def _fwd(dx, h=20):
    a = np.zeros((1, h, 4))
    a[0, :, 0] = dx
    return a


def test_clearance_ignores_boxes_outside_the_flight_height():
    m = BoxMap(np.array([_box(30.0, 0.0, z=50.0, ez=20.0)]))
    assert m.clearance(np.array([[0.0, 0.0, 200.0]]))[0] > 1e8
    m = BoxMap(np.array([_box(30.0, 0.0)]))
    assert np.isclose(m.clearance(np.array([[0.0, 0.0, 200.0]]))[0], 20.0)


def test_z_margin_counts_a_roof_just_below_the_flight_height():
    roof = np.array([_box(30.0, 0.0, z=184.0, ez=15.0)])
    assert BoxMap(roof).clearance(np.array([[0.0, 0.0, 201.0]]))[0] > 1e8
    assert np.isclose(BoxMap(roof, z_margin_m=10.0).clearance(np.array([[0.0, 0.0, 201.0]]))[0], 20.0)
    assert BoxMap(roof, z_margin_m=10.0).clearance(np.array([[0.0, 0.0, 215.0]]))[0] > 1e8


def test_full_stop_from_100_takes_about_255_m():
    pts, spd = stop_path(np.zeros((20, 4)), _state(100.0), DT, 0.5, A, n_steps=0)
    assert 230.0 < pts[-1, 0] < 270.0
    assert spd[-1] < 0.1


def test_fast_candidate_needs_the_whole_stop_clear():
    near = BoxMap(np.array([_box(240.0, 0.0)]))
    far = BoxMap(np.array([_box(600.0, 0.0)]))
    ok_near, fast = fast_ok(_fwd(20.0), _state(100.0), near, DT, 0.5, A, 5000.0, 30.0)
    ok_far, _ = fast_ok(_fwd(20.0), _state(100.0), far, DT, 0.5, A, 5000.0, 30.0)
    assert fast[0] and not ok_near[0] and ok_far[0]


def test_interior_keeps_25_mps_beside_a_building():
    side = BoxMap(np.array([_box(200.0, 25.0, ex=200.0, ey=10.0)]))
    ok, _ = fast_ok(_fwd(20.0), _state(25.0), side, DT, 0.5, A, 5000.0, 30.0)
    assert not ok[0]
    ok, _ = fast_ok(_fwd(5.0), _state(25.0), side, DT, 0.5, A, 5000.0, 30.0)
    assert ok[0]


def test_slow_candidates_skip_the_map_below_interior_speed():
    wall = BoxMap(np.array([_box(12.0, 0.0)]))
    ok, fast = fast_ok(_fwd(5.0), _state(10.0), wall, DT, 0.5, A, 5000.0, 30.0)
    assert ok[0] and not fast[0]


def test_goal_cap_slows_to_25_by_the_approach_radius():
    assert np.isclose(goal_speed_cap(30.0, 30.0, A), 25.0)
    assert goal_speed_cap(300.0, 30.0, A) > 80.0
    ok, _ = fast_ok(_fwd(20.0), _state(25.0), BoxMap(np.zeros((0, 7))), DT, 0.5, A, 60.0, 30.0)
    assert not ok[0]


def test_plan_goes_around_a_wall_with_clearance():
    wall = BoxMap(np.array([_box(100.0, 0.0, ex=5.0, ey=80.0)]))
    start, goal = np.array([0.0, 0.0, 200.0]), np.array([200.0, 0.0, 200.0])
    poly = plan_path(wall, start, goal, res_m=4.0, pad_m=150.0)
    assert np.allclose(poly[0], start) and np.allclose(poly[-1], goal)
    t = np.linspace(0.0, 1.0, 40)[:, None]
    dense = np.concatenate([a + t * (b - a) for a, b in zip(poly[:-1], poly[1:])])
    assert wall.clearance(dense).min() >= 6.0 - 1e-6
    assert np.linalg.norm(np.diff(poly, axis=0), axis=1).sum() > 250.0
    assert len(poly) <= 8


def test_straightening_keeps_clearance_away_from_a_tight_start():
    boxes = np.array([_box(0.0, 14.0, ex=6.0, ey=6.0), _box(150.0, 30.0, ex=40.0, ey=6.0)])
    m = BoxMap(boxes)
    poly = plan_path(m, np.array([0.0, 0.0, 200.0]), np.array([300.0, 0.0, 200.0]), pad_m=100.0)
    t = np.linspace(0.0, 1.0, 40)[:, None]
    dense = np.concatenate([a + t * (b - a) for a, b in zip(poly[:-1], poly[1:])])
    mid = dense[np.abs(dense[:, 0] - 150.0) < 30.0]
    assert m.clearance(mid).min() >= 20.0 - 1e-6


def test_plan_is_straight_in_the_open():
    poly = plan_path(BoxMap(np.zeros((0, 7))), np.array([0.0, 0.0, 200.0]), np.array([300.0, 40.0, 200.0]))
    assert len(poly) == 2


def test_path_progress_rewards_staying_on_the_path():
    poly = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [100.0, 100.0, 0.0]])
    p = path_progress(np.array([[50.0, 0.0], [50.0, 10.0], [100.0, 50.0]]), poly)
    assert np.allclose(p, [50.0, 40.0, 150.0])


def test_fast_arcs_stay_inside_the_turn_the_cap_allows():
    names = [n for n, _ in fast_candidates(20, 20.0, DT, A)]
    assert "hs_20" in names and "hs_20_p0.03" in names and "hs_20_p0.06" not in names
    assert "hs_12_p0.06" in names
    assert not any(n.startswith("hs_4") or n.startswith("hs_5") for n in names)


def test_corner_cap_slows_to_25_at_a_sharp_turn():
    poly = np.array([[0.0, 0.0], [500.0, 0.0], [500.0, 500.0]])
    assert np.isclose(corner_speed_cap(poly, np.array([500.0, 0.0]), A, math.radians(20)), 25.0)
    assert np.isclose(corner_speed_cap(poly, np.array([245.0, 3.0]), A, math.radians(20)),
                      goal_speed_cap(255.0, 0.0, A))
    assert corner_speed_cap(poly, np.array([500.0, 100.0]), A, math.radians(20)) == math.inf
    assert corner_speed_cap(np.array([[0.0, 0.0], [500.0, 0.0], [1000.0, 50.0]]),
                            np.array([0.0, 0.0]), A, math.radians(20)) == math.inf


def test_corner_cap_holds_back_fast_candidates():
    allowed, fast = fast_ok(_fwd(20.0), _state(25.0), BoxMap(np.zeros((0, 7))), DT, 0.5, A, 5000.0, 30.0,
                            corner_cap_mps=30.0)
    assert fast.all() and not allowed.any()
