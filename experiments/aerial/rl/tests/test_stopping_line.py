import math

import numpy as np

from experiments.aerial.rl.mpc_consequence_eval import (
    RELEASED_MPS,
    speed_cap_mps,
    stop_distance_m,
    stopping_line_allowed,
    stopping_line_clearance_m,
    trusted_stop_line_m,
)

HFOV = 90.0
VFOV = math.degrees(2.0 * math.atan(math.tan(math.radians(HFOV) / 2.0) * (360 / 640)))
G = 9.80665


def _state(speed, yaw=0.0):
    return np.array([0.0, 0.0, 0.0, float(speed), 0.0, 0.0, float(yaw)])


def _cmd(step_m):
    seq = np.zeros((1, 8, 4), np.float64)
    seq[0, :, 0] = float(step_m)
    return seq


def test_two_g_distance_at_the_released_speed_and_at_100():
    assert math.isclose(stop_distance_m(25.0), 25.0 ** 2 / (4.0 * G), rel_tol=1e-9)
    assert math.isclose(stop_distance_m(100.0), 254.9, abs_tol=0.1)


def test_nose_wall_sets_the_line_and_refuses_100():
    wall = np.full((360, 640), 64.0, np.float32)
    clear = stopping_line_clearance_m(wall, _state(52.0), HFOV, VFOV, 1.0)
    assert math.isclose(clear, 64.0, abs_tol=0.5)
    assert speed_cap_mps(clear) < 52.0
    allowed = stopping_line_allowed(np.concatenate([_cmd(5.0), _cmd(8.0), _cmd(20.0)]), clear, 0.2)
    assert allowed.tolist() == [True, True, False]


def test_a_high_surface_does_not_shorten_the_stopping_line():
    depth = np.full((360, 640), 400.0, np.float32)
    depth[:80, :] = 30.0
    clear = stopping_line_clearance_m(depth, _state(40.0), HFOV, VFOV, 1.0)
    assert clear > 300.0


def test_released_band_stays_when_the_line_is_short():
    allowed = stopping_line_allowed(_cmd(5.0), 10.0, 0.2)
    assert allowed[0]
    assert RELEASED_MPS == 25.0
    assert not stopping_line_allowed(_cmd(8.0), 10.0, 0.2)[0]


def test_a_sudden_short_reading_holds_until_it_closes():
    held, jumped, remember = trusted_stop_line_m(149.0, 361.0, flown_m=18.0, turn_deg=0.0, close_run=0)
    assert jumped and held == 343.0 and remember == 343.0
    held, jumped, remember = trusted_stop_line_m(155.0, remember, flown_m=18.0, turn_deg=0.0, close_run=0)
    assert jumped and held == 325.0 and remember == 325.0
    accepted, jumped, remember = trusted_stop_line_m(149.0, 361.0, flown_m=18.0, turn_deg=0.0, close_run=3)
    assert not jumped and accepted == 149.0 and remember == 149.0
    # The 12° yaw that faced the route still does not accept a 300 m drop.
    held, jumped, remember = trusted_stop_line_m(158.0, 470.0, flown_m=20.0, turn_deg=12.0, close_run=0)
    assert jumped and held == 450.0 and remember == 450.0
    prev = 470.0
    for raw in (158.0, 171.0, 177.0, 144.0, 150.0):
        held, jumped, prev = trusted_stop_line_m(raw, prev, flown_m=20.0, turn_deg=0.0, close_run=0)
        assert jumped and held > 300.0
    # Three falling steps of a real surface are accepted. A smooth closure is immediate.
    prev = 400.0
    line, jumped = None, None
    for i, raw in enumerate((200.0, 180.0, 160.0), start=1):
        line, jumped, prev = trusted_stop_line_m(raw, prev, flown_m=20.0, turn_deg=0.0, close_run=i)
    assert line == 160.0 and not jumped
    closed, jumped, remember = trusted_stop_line_m(140.0, 160.0, flown_m=18.0, turn_deg=0.0, close_run=1)
    assert not jumped and closed == 140.0


def test_a_small_turn_does_not_raise_the_cap_on_a_jump():
    # Inside 160 m a farther reading keeps closing by the distance flown,
    # and the next step compares against that shorter line.
    held, jumped, remember = trusted_stop_line_m(84.0, 64.0, flown_m=8.0, turn_deg=2.0)
    assert jumped and held == 56.0 and remember == 56.0
    held2, jumped2, remember2 = trusted_stop_line_m(126.0, remember, flown_m=8.0, turn_deg=2.0)
    assert jumped2 and held2 == 48.0 and remember2 == 48.0
    opened, jumped_far, remembered_far = trusted_stop_line_m(200.0, 64.0, flown_m=8.0, turn_deg=20.0)
    assert not jumped_far and opened == 200.0 and remembered_far == 200.0
    steady, steady_jump, steady_mem = trusted_stop_line_m(70.0, 64.0, flown_m=8.0, turn_deg=1.0)
    assert not steady_jump and steady == 70.0 and steady_mem == 70.0
    # A line that jumps out of the near band is refused once, then remembered.
    far_hold, far_jump, far_mem = trusted_stop_line_m(400.0, 300.0, flown_m=20.0, turn_deg=1.0)
    assert far_jump and far_hold == 300.0 and far_mem == 400.0
    # A near line that jumps to 257 m keeps closing. The long reading is not a new baseline.
    jumped_far, jumped, remembered = trusted_stop_line_m(257.0, 77.0, flown_m=8.0, turn_deg=2.0, long_run=2)
    assert jumped and jumped_far == 69.0 and remembered == 69.0
    # The same jump, sustained for five steps, is an opening and is accepted.
    opened_late, late_jump, late_mem = trusted_stop_line_m(257.0, 77.0, flown_m=8.0, turn_deg=2.0, long_run=5)
    assert not late_jump and opened_late == 257.0 and late_mem == 257.0


def test_a_far_plane_permits_100_when_it_covers_the_axis():
    far = np.full((360, 640), 1000.0, np.float32)
    clear = stopping_line_clearance_m(far, _state(30.0), HFOV, VFOV, 1.0)
    assert math.isfinite(clear)
    assert clear > 900.0
    assert stopping_line_allowed(_cmd(20.0), clear, 0.2)[0]
    side = far.copy()
    side[:, :80] = 40.0
    assert stopping_line_clearance_m(side, _state(30.0), HFOV, VFOV, 1.0) > 900.0


def test_an_unseen_line_does_not_add_a_cap():
    empty = np.full((360, 640), np.inf, np.float32)
    clear = stopping_line_clearance_m(empty, _state(10.0), HFOV, VFOV, 1.0)
    assert math.isinf(clear)
    assert math.isinf(speed_cap_mps(clear))
    assert stopping_line_allowed(_cmd(20.0), clear, 0.2)[0]
