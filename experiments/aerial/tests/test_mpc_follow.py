import math

import numpy as np

from experiments.aerial.rl.env.carla_env import image_clearance_m, tube_clearance_m
from experiments.aerial.rl.mpc_consequence_eval import (
    aim_at_range, aligned_brake_required, corner_speed_limit_mps, follow_fan, follow_pick,
    follow_side_choice, goal_offset, goal_stop_clearance_m, level_band_m, next_turn_distance_m,
    capture_depth, capture_depth_min, polyline_lookahead, spread_yaw_to_velocity,
    stopping_line_allowed, velocity_yaw_limit_rad,
)

YAW = 0.3141592653589793


def test_goal_offset_straight_and_turned():
    fwd = np.tile([0.6, 0.0, 0.0, 0.0], (1, 10, 1))
    a, d = goal_offset(fwd, 0.0, 0.2)
    assert abs(a[0]) < 1e-9 and abs(d[0] - 1.2) < 1e-9
    a, _ = goal_offset(fwd, math.radians(30), 0.2)
    assert abs(math.degrees(a[0]) + 30) < 1e-6
    left = np.zeros((1, 10, 4))
    left[0, :4, 3], left[0, 4:, 0] = YAW, 0.6
    a, _ = goal_offset(left, 0.0, 0.2)
    assert a[0] > math.radians(10)
    strafe = np.zeros((1, 10, 4))
    strafe[0, :, 1] = 0.4
    a, _ = goal_offset(strafe, 0.0, 0.2)
    assert abs(math.degrees(a[0]) - 90) < 1e-6


def test_lookahead_direction_keeps_remaining_distance():
    poly = np.array([[4100.0, 1500.0, 201.0], [5700.0, 1500.0, 201.0]])
    steer, cursor, aim_arc = polyline_lookahead(poly, poly[0, :2], 0.0, 60.0)
    assert abs(cursor) < 1e-6 and abs(aim_arc - 60.0) < 1e-6
    assert abs(steer[0] - 4160.0) < 1e-6
    aim = aim_at_range(poly[0, :2], steer, 1600.0, 201.0)
    assert abs(aim[0] - 5700.0) < 1e-4 and abs(aim[1] - 1500.0) < 1e-6
    near = aim_at_range(poly[0, :2], steer, 30.0, 201.0)
    assert abs(near[0] - steer[0]) < 1e-6 and abs(near[2] - steer[2]) < 1e-6


def test_goal_stop_drops_100_before_the_knife_edge():
    # One step at 100 m/s covers 20 m. Braking must start with that much room
    # left inside the 255 m, 2 g stop.
    clear = goal_stop_clearance_m(275.0, 100.0, 0.2)
    assert abs(clear - 255.0) < 1e-6
    cands = np.zeros((2, 4, 4))
    cands[0, :, 0] = 20.0
    cands[1, :, 0] = 5.0
    ok = stopping_line_allowed(cands, clear, 0.2)
    assert bool(ok[0]) and bool(ok[1])
    late = stopping_line_allowed(cands, goal_stop_clearance_m(255.0, 100.0, 0.2), 0.2)
    assert not bool(late[0]) and bool(late[1])


def test_a_turned_heading_cannot_keep_a_brake_that_misses_the_curve():
    # Heading has already yawed 0.9 rad off the velocity. A 25 m/s body-forward
    # command then rotates the velocity and sheds less than an aligned brake.
    yaw = 0.9
    speed = 40.0
    state = np.array([0.0, 0.0, 0.0, speed, 0.0, 0.0, yaw])
    yawed = np.zeros((1, 4, 4))
    yawed[0, :, 0] = 5.0
    aligned = np.zeros((1, 4, 4))
    aligned[0, :, 0] = 5.0 * math.cos(yaw)
    aligned[0, :, 1] = -5.0 * math.sin(yaw)
    ok = stopping_line_allowed(
        np.concatenate([yawed, aligned]), 8.0, 0.2, speed_mps=speed, floor_mps=25.0,
        max_accel_mps2=2.0 * 9.80665, state=state)
    assert ok.tolist() == [False, True]


def test_a_saturated_brake_keeps_forward_and_drops_the_pure_yaw():
    # Nothing reaches the floor in one step, and the arc is already too short.
    # The pure yaw sheds the same 2 g as the forward brake and must not win.
    state = np.array([0.0, 0.0, 0.0, 40.0, 0.0, 0.0, 0.0])
    yawed = np.zeros((1, 4, 4))
    yawed[0, :, 3] = 0.30
    straight = np.zeros((1, 4, 4))
    straight[0, :, 0] = 5.0
    ok = stopping_line_allowed(
        np.concatenate([yawed, straight]), 4.0, 0.2, speed_mps=40.0, floor_mps=25.0,
        max_accel_mps2=2.0 * 9.80665, state=state)
    assert ok.tolist() == [False, True]


def test_an_open_line_keeps_the_fast_command_and_the_turn():
    # Dropping the turn on an open leg is what made the cruise leave 100 m/s.
    state = np.array([0.0, 0.0, 0.0, 80.0, 0.0, 0.0, 0.0])
    yawed = np.zeros((1, 4, 4))
    yawed[0, :, 3] = 0.30
    fast = np.zeros((1, 4, 4))
    fast[0, :, 0] = 20.0
    ok = stopping_line_allowed(
        np.concatenate([yawed, fast]), 400.0, 0.2, speed_mps=80.0, floor_mps=25.0,
        max_accel_mps2=2.0 * 9.80665, state=state)
    assert ok.tolist() == [True, True]


def test_a_slow_approach_keeps_the_turn():
    # Under 15 m/s the floor would otherwise delete the turn, and the vehicle
    # stops short of the goal and strafes.
    state = np.array([0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0])
    yawed = np.zeros((1, 4, 4))
    yawed[0, :, 3] = 0.30
    creep = np.zeros((1, 4, 4))
    creep[0, :, 0] = 1.0
    ok = stopping_line_allowed(
        np.concatenate([yawed, creep]), 12.0, 0.2, speed_mps=2.0,
        max_accel_mps2=2.0 * 9.80665, state=state)
    assert ok.tolist() == [True, True]


def test_the_vertex_keeps_the_floor_speed_and_drops_the_pure_yaw():
    state = np.array([0.0, 0.0, 0.0, 25.0, 0.0, 0.0, 0.0])
    yawed = np.zeros((1, 4, 4))
    yawed[0, :, 3] = 0.30
    floor = np.zeros((1, 4, 4))
    floor[0, :, 0] = 5.0
    fast = np.zeros((1, 4, 4))
    fast[0, :, 0] = 20.0
    ok = stopping_line_allowed(
        np.concatenate([yawed, floor, fast]), 0.0, 0.2, speed_mps=25.0, floor_mps=25.0,
        max_accel_mps2=2.0 * 9.80665, state=state)
    assert ok.tolist() == [False, True, False]
    v_next = np.array([36.0, 36.2, 70.0])
    assert aligned_brake_required(v_next, np.array([True, True, False]))
    assert not aligned_brake_required(v_next, np.array([True, True, True]))


def test_a_command_near_the_current_speed_does_not_hold_the_brake_curve():
    # 80 m/s into a 160 m corner: holding speed leaves the post-step stop
    # short. A command low enough to reach 2 g still fits. The 25 m/s band stays.
    cands = np.zeros((3, 4, 4))
    cands[0, :, 0] = 16.0
    cands[1, :, 0] = 12.0
    cands[2, :, 0] = 5.0
    ok = stopping_line_allowed(
        cands, 160.0, 0.2, speed_mps=80.0, floor_mps=25.0, max_accel_mps2=2.0 * 9.80665)
    assert ok.tolist() == [False, True, True]
    # Same rule on an obstacle line. 100 m/s still fits in 300 m.
    cruise = np.zeros((1, 4, 4))
    cruise[0, :, 0] = 20.0
    assert stopping_line_allowed(
        cruise, 300.0, 0.2, speed_mps=100.0, max_accel_mps2=2.0 * 9.80665)[0]


def test_corner_cap_brakes_to_25_before_a_right_angle():
    poly = np.array([[0.0, 0.0, 201.0], [1000.0, 0.0, 201.0], [1000.0, 800.0, 201.0]])
    far = next_turn_distance_m(poly, np.array([700.0, 0.0]))
    assert abs(far - 300.0) < 1e-6
    # 300 m out at 100 m/s still has room for a 100 m/s command after one step.
    assert corner_speed_limit_mps(far, 100.0, 0.2, 19.6133) > 100.0
    near = next_turn_distance_m(poly, np.array([820.0, 0.0]))
    assert abs(near - 180.0) < 1e-6
    assert corner_speed_limit_mps(near, 100.0, 0.2, 19.6133) < 100.0
    assert next_turn_distance_m(poly[:2], np.array([100.0, 0.0])) == math.inf
    assert next_turn_distance_m(poly, np.array([1000.0, 200.0])) == math.inf
    # At the vertex the cap is the 25 m/s floor, so a 100 m/s step is refused and a 25 m/s step stays.
    assert abs(corner_speed_limit_mps(0.0, 25.0, 0.2, 19.6133) - 25.0) < 1e-6


def test_level_band_ignores_the_corridor_sidelobe():
    # The open east cruise has a surface inside ±8° and none inside ±4°.
    # The tower at the braking point sits inside ±4°.
    height, width = 360, 640
    depth = np.full((height, width), 1000.0)
    depth[height // 2, width // 2] = 265.0
    sidelobe = int((0.5 - 6.0 / 90.0) * width)
    depth[height // 2, sidelobe] = 180.0
    hfov = 90.0
    vfov = math.degrees(2.0 * math.atan(math.tan(math.radians(45.0)) * height / width))
    assert abs(level_band_m(depth, hfov, vfov) - 265.0) < 1e-6
    assert abs(image_clearance_m(depth, 0.0, 0.0, hfov, vfov, 8.0, 8.0) - 180.0) < 1e-6
    budget = goal_stop_clearance_m(265.0, 96.0, 0.2)
    assert budget < 255.0
    cands = np.zeros((2, 4, 4))
    cands[0, :, 0] = 20.0
    cands[1, :, 0] = 16.0
    ok = stopping_line_allowed(cands, budget, 0.2)
    assert not bool(ok[0]) and bool(ok[1])


def test_tube_ignores_a_near_speckle():
    # One cell at 1.2 m with the corridor at 180 m is not a wall. A wall at
    # 8 m puts several cells on the ray.
    speckle = np.array([[1.2, 0.0, 0.0], [180.0, 0.2, 0.0], [182.0, -0.2, 0.1]])
    assert tube_clearance_m(speckle, (1.0, 0.0, 0.0), 2.0) > 100.0
    wall = np.array([[8.0, 0.0, 0.0], [8.4, 0.3, 0.0], [8.8, -0.2, 0.2], [40.0, 0.0, 0.0]])
    assert abs(tube_clearance_m(wall, (1.0, 0.0, 0.0), 2.0) - 8.0) < 1e-6


def test_follow_fan_shapes():
    f = follow_fan(10, YAW)
    assert f.shape == (19, 10, 4)
    assert (f[..., 0] >= 0).all() and (f[..., 1] == 0).all() and (f[..., 2] == 0).all()
    spins = [i for i in range(len(f)) if f[i, :, 0].max() == 0]
    assert sorted(np.sign(f[spins, 0, 3]).tolist()) == [-1.0, 1.0]


def test_follow_pick_stays_on_side():
    alpha = np.radians([-40.0, -12.0, 10.0, 60.0, 0.0, -3.0])
    length = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 1.0])
    safe = np.ones(6, bool)
    assert follow_pick(alpha, length, safe, 1.0) == 5
    assert follow_pick(alpha, length, safe, -1.0) == 5
    safe[5] = False
    assert follow_pick(alpha, length, safe, 1.0) == 2
    assert follow_pick(alpha, length, safe, -1.0) == 2
    safe[1] = safe[2] = False
    assert follow_pick(alpha, length, safe, 1.0) == 3
    assert follow_pick(alpha, length, safe, -1.0) == 0
    assert follow_pick(alpha, length, np.zeros(6, bool), 1.0) == -1


def test_follow_side_choice():
    alpha = np.radians([-30.0, 20.0, 0.0])
    length = np.ones(3)
    clear = np.array([0.0, 0.0, 0.0])
    assert follow_side_choice(alpha, length, np.array([True, True, False]), clear, 0.0) == 1.0
    assert follow_side_choice(np.radians([-20.0, 20.0, 0.0]), length, np.array([True, True, False]),
                              np.array([2.0, 1.0, 0.0]), 0.0) == -1.0
    assert follow_side_choice(alpha, length, np.zeros(3, bool), clear, -0.5) == -1.0


def test_fast_goal_turn_spreads_across_the_horizon():
    # 80 m/s at 2 g can rotate the velocity about 2.8° per step, not 18°.
    yaw_max = velocity_yaw_limit_rad(80.0, 2.0 * 9.80665, 0.2)
    assert abs(math.degrees(yaw_max) - 2.8) < 0.15
    seq = np.zeros((20, 4))
    seq[0, 3] = YAW
    seq[0, 0] = 0.2
    out = spread_yaw_to_velocity(seq, yaw_max)
    assert abs(out[:, 3].sum() - YAW) < 1e-9
    assert abs(out[0, 3] - yaw_max) < 1e-9
    assert abs(out[0, 0] - 0.2) < 1e-9
    assert (np.abs(out[:, 3]) <= yaw_max + 1e-9).all()
    # Below the limit a cruise arc is unchanged, and a slow nose is not limited.
    arc = np.zeros((20, 4))
    arc[:, 3] = -0.03
    assert np.allclose(spread_yaw_to_velocity(arc, yaw_max), arc)
    assert velocity_yaw_limit_rad(0.5, 19.6, 0.2) == math.inf


def test_capture_shrink_keeps_the_near_band_pixel():
    # 672x378 onto 224x224. Nearest resize can skip the near pixel; the line
    # then reads the far background. The minimum shrink keeps the near pixel.
    depth = np.full((378, 672), 400.0, np.float32)
    depth[378 // 2 + 1, 672 // 2] = 140.0
    skipped = capture_depth(depth, 224, 224)
    kept = capture_depth_min(depth, 224, 224)
    assert level_band_m(kept, 90.0, 90.0) <= 140.0 + 1e-3
    assert float(np.min(kept)) <= 140.0 + 1e-3
    assert skipped.shape == (224, 224)
