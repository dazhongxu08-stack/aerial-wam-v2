import math

import numpy as np

from experiments.aerial.rl.env.carla_env import G_MPS2, response_velocity
from experiments.aerial.rl.mpc_consequence_eval import depth_prefix_ok

HFOV = 90.0
VFOV = math.degrees(2.0 * math.atan(math.tan(math.radians(HFOV) / 2.0) * (360 / 640)))
CAP = 2.0 * G_MPS2


def _forward(step_m, n=20):
    seq = np.zeros((1, n, 4), np.float64)
    seq[0, :, 0] = step_m
    return seq


def _state(speed):
    return np.array([0.0, 0.0, 0.0, float(speed), 0.0, 0.0, 0.0])


def test_zero_cap_matches_the_first_order_response():
    v = np.array([25.0, 1.0, -0.5])
    cmd = np.array([0.0, 5.0, 2.0])
    out = response_velocity(v, cmd, 0.5, 0.2, 0.0)
    assert np.allclose(out, v + 0.5 * (cmd - v))


def test_cap_limits_the_change_per_step():
    out = response_velocity(np.array([25.0, 0.0, 0.0]), np.zeros(3), 0.5, 0.2, CAP)
    assert math.isclose(25.0 - float(out[0]), CAP * 0.2, rel_tol=1e-9)


def test_zero_cap_keeps_the_two_step_check():
    rng = np.random.default_rng(0)
    for _ in range(20):
        depth = rng.uniform(4.0, 120.0, size=(360, 640)).astype(np.float32)
        cands = rng.uniform(0.0, 5.0, size=(6, 20, 4))
        cands[..., 1:] *= 0.05
        state = _state(rng.uniform(0.0, 25.0))
        a = depth_prefix_ok(cands, depth, state, HFOV, VFOV, 1.0, 0.2, 0.5, n_steps=2)
        b = depth_prefix_ok(cands, depth, state, HFOV, VFOV, 1.0, 0.2, 0.5, n_steps=2, max_accel_mps2=0.0)
        assert np.array_equal(a, b)


def test_two_g_brake_sees_a_wall_the_two_step_check_misses():
    wall = np.full((360, 640), 15.0, np.float32)
    brake = np.zeros((1, 20, 4), np.float64)
    assert depth_prefix_ok(brake, wall, _state(25.0), HFOV, VFOV, 1.0, 0.2, 0.5, n_steps=2)[0]
    assert not depth_prefix_ok(brake, wall, _state(25.0), HFOV, VFOV, 1.0, 0.2, 0.5, n_steps=2,
                               max_accel_mps2=CAP)[0]


def test_two_g_brake_passes_when_the_stop_fits():
    open_ = np.full((360, 640), 60.0, np.float32)
    assert depth_prefix_ok(_forward(5.0), open_, _state(25.0), HFOV, VFOV, 1.0, 0.2, 0.5, n_steps=2,
                           max_accel_mps2=CAP)[0]
