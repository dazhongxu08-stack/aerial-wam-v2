from __future__ import annotations

import math

import numpy as np
import pytest

from experiments.aerial.rl.collect_consequence_dataset import (
    BACK_LIMIT,
    LIMITS,
    MACROS,
    goal_bearing_body,
    pool_min,
    sample_macro,
)


def test_macros_stay_in_box_and_never_reverse():
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(400):
        name, seq = sample_macro(rng, 8, bearing=float(rng.uniform(-math.pi, math.pi)))
        seen.add(name)
        assert seq.shape == (8, 4)
        assert np.all(seq[:, 0] >= 0.0)
        assert np.all(np.abs(seq) <= LIMITS + 1e-9)
    assert seen == set(MACROS)


def test_extra_macros_hover_spin_back():
    rng = np.random.default_rng(0)
    _, hover = sample_macro(rng, 10, 0.3, name="hover")
    assert np.all(hover == 0.0)
    _, spin = sample_macro(rng, 10, 0.3, name="spin")
    assert np.all(spin[:, :3] == 0.0) and np.all(np.abs(spin[:, 3]) > 0.0)
    for _ in range(50):
        _, back = sample_macro(rng, 10, 0.3, name="back")
        assert back[0, 0] < 0.0 and np.all(back[:, 0] >= -BACK_LIMIT - 1e-9)
        assert np.all(back[:, 1:] == 0.0)
        moving = np.flatnonzero(back[:, 0] < 0.0)
        assert moving[0] == 0 and np.all(np.diff(moving) == 1) and len(moving) >= 3


def test_goal_turn_turns_toward_goal_then_goes_forward():
    rng = np.random.default_rng(1)
    for bearing in (0.9, -0.9):
        while True:
            name, seq = sample_macro(rng, 10, bearing=bearing)
            if name == "goal_turn_fwd":
                break
        turned = float(np.sum(seq[:, 3]))
        assert math.copysign(1.0, turned) == math.copysign(1.0, bearing)
        assert abs(turned - bearing) < 0.06
        assert seq[-1, 0] >= 0.4 and abs(seq[-1, 3]) < 1e-9


def test_goal_bearing_is_body_left_positive():
    pos = np.array([0.0, 0.0, 20.0])
    goal = np.array([0.0, 10.0, 20.0])
    assert goal_bearing_body(pos, 0.0, goal) == math.pi / 2
    assert abs(goal_bearing_body(pos, math.pi / 2, goal)) < 1e-9


def test_fwd_step_limit_reaches_cruise():
    rng = np.random.default_rng(0)
    lim = LIMITS.copy()
    lim[0] = 5.0
    fast = 0
    for _ in range(200):
        _, seq = sample_macro(rng, 8, 0.2, name="fwd", limits=lim)
        assert np.all(seq[:, 0] <= 5.0 + 1e-9)
        assert np.all(seq[:, 0] >= 0.8 - 1e-9)
        if float(seq[0, 0]) >= 4.2 - 1e-6:
            fast += 1
        assert np.all(np.abs(seq[:, 1:]) <= LIMITS[1:] + 1e-9)
    assert fast > 100


def test_image_clearance_uses_the_aimed_window():
    from experiments.aerial.rl.env.carla_env import image_clearance_m

    d = np.full((90, 180), 40.0, dtype=np.float32)
    d[45, 90] = 3.0
    d[45, 10] = 1.0
    assert image_clearance_m(d, 0.0, 0.0, 90.0, 45.0) == 3.0
    assert image_clearance_m(d, 40.0, 0.0, 90.0, 45.0) == 1.0
    assert image_clearance_m(d, 80.0, 0.0, 90.0, 45.0) == float("inf")


def test_image_clearance_looks_up_without_taking_the_ground():
    from experiments.aerial.rl.env.carla_env import CLEARANCE_HALF_DEG, CLEARANCE_UP_DEG, image_clearance_m

    d = np.full((90, 180), 40.0, dtype=np.float32)
    d[5, 90] = 2.0
    d[80, 90] = 1.0
    assert CLEARANCE_HALF_DEG == 8.0
    assert CLEARANCE_UP_DEG == 25.0
    assert image_clearance_m(d, 0.0, 0.0, 90.0, 45.0) == 40.0
    assert image_clearance_m(d, 0.0, 0.0, 90.0, 45.0, CLEARANCE_HALF_DEG, CLEARANCE_UP_DEG) == 2.0


def _side_wall_depth(h=90, w=180, hfov=90.0, right_m=1.5):
    """Planar depth of a wall parallel to the path, ``right_m`` to the right."""
    f = (w / 2.0) / math.tan(math.radians(hfov) / 2.0)
    ratio = ((np.arange(w) + 0.5) - w / 2.0) / f
    row = np.where(ratio > 1e-6, right_m / np.maximum(ratio, 1e-6), 200.0)
    return np.tile(np.minimum(row, 200.0), (h, 1)).astype(np.float32)


def test_motion_window_is_not_mirrored():
    from experiments.aerial.rl.env.carla_env import motion_allow_m

    depth = np.full((90, 180), 80.0, np.float32)
    depth[:, 130:] = 4.0
    vfov = 2 * math.degrees(math.atan(math.tan(math.radians(45.0)) * 90 / 180))
    assert motion_allow_m(depth, 1.0, 0.6, 0.0, 90.0, vfov) == 0.0
    assert motion_allow_m(depth, 1.0, -0.6, 0.0, 90.0, vfov) > 5.0


def test_tube_stops_a_wall_beside_the_path():
    from experiments.aerial.rl.env.carla_env import image_clearance_m, motion_allow_m

    depth = _side_wall_depth()
    vfov = 2 * math.degrees(math.atan(math.tan(math.radians(45.0)) * 90 / 180))
    assert image_clearance_m(depth, 0.0, 0.0, 90.0, vfov, 8.0, 25.0) > 8.0
    assert motion_allow_m(depth, 3.0, 0.0, 0.0, 90.0, vfov) == 0.0
    far = _side_wall_depth(right_m=4.0)
    assert motion_allow_m(far, 3.0, 0.0, 0.0, 90.0, vfov) > 3.0


def test_unseen_move_waits_near_a_surface_but_backing_off_does_not():
    from experiments.aerial.rl.env.carla_env import motion_allow_m

    vfov = 2 * math.degrees(math.atan(math.tan(math.radians(45.0)) * 90 / 180))
    near = np.full((90, 180), 4.0, np.float32)
    open_ = np.full((90, 180), 50.0, np.float32)
    assert motion_allow_m(near, 0.0, 0.3, 0.0, 90.0, vfov) == 0.0
    assert motion_allow_m(open_, 0.0, 0.3, 0.0, 90.0, vfov) == float("inf")
    assert motion_allow_m(near, -0.4, 0.0, 0.0, 90.0, vfov) == float("inf")


def test_score_rejects_a_long_window_minimum():
    from experiments.aerial.rl.finetune_town13_depth import _score

    bins = {
        "1-8": {"ratio_p50": 1.05},
        "8-20": {"ratio_p50": 1.0},
        "20-50": {"ratio_p50": 1.0},
        "50-120": {"ratio_p50": 1.0},
    }
    short = {**bins, "window_min": {"1-8": {"ratio_p50": 1.05}}}
    long = {**bins, "window_min": {"1-8": {"ratio_p50": 1.40}}}
    assert math.isfinite(_score(short))
    assert _score(long) > _score(short)


def test_window_min_report_uses_the_nearest_pixel():
    from experiments.aerial.rl.finetune_town13_depth import _window_min_report

    gt = np.full((1, 378, 672), 30.0, np.float32)
    pred = np.full((1, 378, 672), 30.0, np.float32)
    gt[:, 189, 336] = 4.0
    pred[:, 189, 336] = 8.0
    report = _window_min_report(pred, gt)
    assert report["1-8"]["gt_p50"] == 4.0
    assert report["1-8"]["pred_p50"] == 8.0
    assert report["1-8"]["ratio_p50"] == 2.0


def test_far_floor_stays_off_near_edges():
    torch = pytest.importorskip("torch")
    from experiments.aerial.rl.finetune_town13_depth import _far_interior

    gt = torch.full((1, 64, 64), 100.0)
    gt[:, :, 32] = 3.0
    mask = _far_interior(gt)
    assert bool(mask[0, 32, 0])
    assert not bool(mask[0, 32, 34])


def test_close_clearance_allows_yaw_only():
    from experiments.aerial.rl.env.carla_env import clearance_allow_m
    from experiments.aerial.rl.mpc_consequence_eval import depth_prefix_ok

    assert clearance_allow_m(3.0) == 0.0
    assert clearance_allow_m(20.0, 1.0) == 18.0
    assert clearance_allow_m(float("inf")) == float("inf")
    depth = np.full((90, 180), 40.0, np.float32)
    depth[45, 90] = 3.0
    state = np.zeros(7)
    translate = np.zeros((1, 2, 4))
    translate[0, 0, 0] = 0.8
    yaw_only = np.zeros((1, 2, 4))
    yaw_only[0, 0, 3] = 0.2
    assert not bool(depth_prefix_ok(translate, depth, state, 90.0, 45.0, 1.0, 0.2)[0])
    assert bool(depth_prefix_ok(yaw_only, depth, state, 90.0, 45.0, 1.0, 0.2)[0])
    depth[45, 90] = 20.0
    assert bool(depth_prefix_ok(translate, depth, state, 90.0, 45.0, 1.0, 0.2)[0])


def test_carla_frame_must_come_from_the_commanded_pose():
    from experiments.aerial.rl.env.carla_env import CarlaDroneEnv

    env = CarlaDroneEnv()
    # Images report a large-map local pose, offset from the world pose.
    env._tick_cmd = (6081.78, 4848.04, 201.0, 90.61)
    env._tick_img = (-918.22, -151.96, 201.0, 90.61)
    env._x, env._y, env._z, env._yaw = 6081.27, 4895.96, 201.0, math.radians(119.26)
    assert env._pose_matches((-918.73, -104.04, 201.0, 119.26))
    assert env._pose_matches(None)
    assert not env._pose_matches((-918.22, -151.96, 201.0, 90.61))
    assert not env._pose_matches((-918.73, -104.04, 201.0, 90.61))
    env._tick_cmd = env._tick_img = None
    env._yaw = math.radians(179.95)
    assert env._pose_matches((0.0, 0.0, 201.0, -179.98))
    assert not env._pose_matches((0.0, 0.0, 201.0, 120.0))


def test_score_uses_the_close_window_p90():
    from experiments.aerial.rl.finetune_town13_depth import _score

    bins = {
        "1-8": {"ratio_p50": 1.0},
        "8-20": {"ratio_p50": 1.0},
        "20-50": {"ratio_p50": 1.0},
        "50-120": {"ratio_p50": 1.0},
    }
    tight = {**bins, "window_min": {"0.3-10": {"ratio_p90": 1.05}, "1-8": {"ratio_p50": 1.4}}}
    loose = {**bins, "window_min": {"0.3-10": {"ratio_p90": 1.40}, "1-8": {"ratio_p50": 1.0}}}
    assert _score(loose) > _score(tight)


def test_score_rejects_a_collapsed_distance_bin():
    from experiments.aerial.rl.finetune_town13_depth import _score

    def report(ratios, p90):
        return {
            "1-8": {"ratio_p50": ratios[0]},
            "8-20": {"ratio_p50": ratios[1]},
            "20-50": {"ratio_p50": ratios[2]},
            "50-120": {"ratio_p50": ratios[3]},
            "window_min": {"0.3-10": {"ratio_p90": p90}},
        }

    assert math.isfinite(_score(report((0.8, 1.25, 1.0, 1.0), 2.0)))
    assert _score(report((1.0, 1.0, 1.0, 1.0), 1.05)) < _score(report((1.0, 1.0, 1.0, 1.0), 1.40))
    assert math.isinf(_score(report((1.152, 0.705, 0.413, 0.275), 1.05)))
    assert math.isinf(_score(report((1.0, 1.0, 1.0, 1.26), 1.0)))


def test_far_loss_penalizes_both_directions():
    torch = pytest.importorskip("torch")
    from experiments.aerial.rl.finetune_town13_depth import _loss

    gt = torch.full((1, 64, 64), 80.0)
    matched = gt.clone()
    shrunk = torch.full_like(gt, 20.0)
    stretched = torch.full_like(gt, 240.0)
    assert float(_loss(shrunk, gt)) > float(_loss(matched, gt)) + 0.5
    assert float(_loss(stretched, gt)) > float(_loss(matched, gt)) + 0.5


def test_anchor_holds_nonclose_pixels():
    torch = pytest.importorskip("torch")
    from experiments.aerial.rl.finetune_town13_depth import _loss

    gt = torch.full((1, 64, 64), 80.0)
    anchor = torch.full_like(gt, 70.0)
    held = torch.full_like(gt, 70.0)
    drifted = torch.full_like(gt, 20.0)
    assert float(_loss(drifted, gt, anchor)) > float(_loss(held, gt, anchor)) + 0.5


def test_far_floor_penalizes_sky_read_near_and_drops_its_anchor():
    torch = pytest.importorskip("torch")
    from experiments.aerial.rl.finetune_town13_depth import _loss

    gt = torch.full((1, 64, 64), 1000.0)
    gt[:, 40:, :] = 30.0
    good = gt.clamp(max=200.0)
    near_sky = good.clone()
    near_sky[:, :40, :] = 5.0
    assert float(_loss(near_sky, gt)) == pytest.approx(float(_loss(good, gt)), abs=1e-4)
    assert float(_loss(near_sky, gt, far_floor_m=60.0)) > float(_loss(good, gt, far_floor_m=60.0)) + 0.5
    wrong_anchor = near_sky.clone()
    assert float(_loss(good, gt, wrong_anchor, far_floor_m=60.0)) < float(_loss(good, gt, wrong_anchor)) - 0.5


def test_window_min_penalizes_reading_an_open_view_as_near():
    torch = pytest.importorskip("torch")
    from experiments.aerial.rl.finetune_town13_depth import _loss

    gt = torch.full((1, 64, 64), 40.0)
    open_pred = gt.clone()
    collapsed = gt.clone()
    collapsed[:, 20:40, 26:38] = 4.0
    mild = torch.full_like(gt, 20.0)
    plain = float(_loss(collapsed, gt)) - float(_loss(open_pred, gt))
    aimed = float(_loss(collapsed, gt, window_min_weight=8.0, flight=True)) - float(
        _loss(open_pred, gt, window_min_weight=8.0, flight=True))
    assert aimed > plain + 0.3
    assert float(_loss(collapsed, gt, window_min_weight=8.0)) == pytest.approx(float(_loss(collapsed, gt)), abs=1e-4)
    untouched = float(_loss(mild, gt, window_min_weight=8.0, flight=True)) - float(_loss(mild, gt))
    assert untouched == pytest.approx(0.0, abs=1e-4)


def test_sky_mask_starts_shut_and_learns_a_sky_label():
    torch = pytest.importorskip("torch")
    from experiments.aerial.rl.sky_mask import SkyMask, mask_loss

    mask = SkyMask()
    rgb = torch.rand(1, 32, 32, 3)
    depth = torch.full((1, 32, 32), 12.0)
    assert torch.equal(mask(rgb, depth), depth)
    sky = torch.full_like(depth, 200.0)
    sky[:, 16:] = 8.0
    prob = mask.probability(rgb, depth)
    loss = mask_loss(prob, depth, sky)
    loss.backward()
    assert float(mask.net[-1].weight.grad.abs().sum()) > 0


def test_luminance_rule_lifts_only_bright_upper_near_pixels():
    torch = pytest.importorskip("torch")
    from experiments.aerial.rl.sky_lift import SkyLift

    lift = SkyLift()
    lift.rule = {"frac": 0.75, "lum": 0.48, "lift_to": 80.0, "depth_cut": 40.0}
    rgb = torch.zeros(1, 32, 32, 3)
    rgb[:, :24, :, :] = 0.6
    depth = torch.full((1, 32, 32), 10.0)
    out = lift(rgb, depth)
    assert float(out[0, 0, 0]) >= 80.0
    assert float(out[0, 23, 0]) >= 80.0
    assert float(out[0, 24, 0]) == pytest.approx(10.0)
    dark = torch.full_like(rgb, 0.2)
    assert torch.allclose(lift(dark, depth), depth)
    far = torch.full_like(depth, 50.0)
    assert torch.allclose(lift(rgb, far), far)


def test_sky_lift_starts_as_the_identity_and_can_raise_sky():
    torch = pytest.importorskip("torch")
    from experiments.aerial.rl.sky_lift import SkyLift, sky_loss

    lift = SkyLift()
    rgb = torch.zeros(1, 32, 32, 3)
    depth = torch.full((1, 32, 32), 5.0)
    assert torch.allclose(lift(rgb, depth), depth, atol=0.01)
    sky = torch.full_like(depth, 1000.0)
    pred, gate = lift.factors(rgb, depth)
    loss = sky_loss(pred, depth, sky, flight=True, gate=gate)
    loss.backward()
    assert float(lift.net[-1].weight.grad.abs().sum()) > 0
    close = torch.full_like(depth, 5.0)
    drifted = torch.full_like(depth, 12.0)
    assert float(sky_loss(drifted, depth, close, flight=False)) > float(
        sky_loss(depth, depth, close, flight=False)) + 0.5


def test_repair_skips_the_scale_terms_and_still_holds_close_and_sky():
    torch = pytest.importorskip("torch")
    from experiments.aerial.rl.finetune_town13_depth import _loss

    gt = torch.full((1, 64, 64), 40.0)
    mild = torch.full_like(gt, 20.0)
    assert float(_loss(mild, gt, repair=True)) == pytest.approx(0.0, abs=1e-5)
    close_gt = torch.full_like(gt, 5.0)
    anchor = close_gt.clone()
    drifted = torch.full_like(gt, 12.0)
    assert float(_loss(drifted, close_gt, anchor, close_anchor_m=10.0, repair=True)) > float(
        _loss(close_gt, close_gt, anchor, close_anchor_m=10.0, repair=True)) + 0.5
    sky = torch.full_like(gt, 1000.0)
    assert float(_loss(torch.full_like(gt, 5.0), sky, far_floor_m=60.0, repair=True)) > float(
        _loss(torch.full_like(gt, 80.0), sky, far_floor_m=60.0, repair=True)) + 0.5


def test_close_anchor_holds_pixels_under_the_limit():
    torch = pytest.importorskip("torch")
    from experiments.aerial.rl.finetune_town13_depth import _loss

    gt = torch.full((1, 64, 64), 5.0)
    anchor = torch.full_like(gt, 5.0)
    held = gt.clone()
    drifted = torch.full_like(gt, 20.0)
    assert float(_loss(drifted, gt, anchor, close_anchor_m=10.0)) > float(
        _loss(held, gt, anchor, close_anchor_m=10.0)) + 0.5


def test_extra_pairs_merge_as_flight_frames(tmp_path):
    from experiments.aerial.rl.finetune_town13_depth import _decode, _load_pairs

    def write(path, n, kind=None, shade=0):
        import cv2

        jpegs = []
        for i in range(n):
            ok, buf = cv2.imencode(".jpg", np.full((36, 64, 3), shade + i, np.uint8))
            assert ok
            jpegs.append(buf.tobytes())
        extra = {} if kind is None else {"kind": np.asarray([kind] * n)}
        np.savez(path, jpeg=np.frombuffer(b"".join(jpegs), np.uint8),
                 jpeg_offsets=np.cumsum([0] + [len(b) for b in jpegs]).astype(np.int64),
                 depth=np.full((n, 36, 64), 10.0 + shade, np.float16),
                 split=np.asarray([0] * (n - 1) + [1], np.uint8),
                 route_id=np.asarray(["r"] * n), **extra)

    base, extra = tmp_path / "base.npz", tmp_path / "extra.npz"
    write(base, 3, kind="near", shade=0)
    write(extra, 4, shade=100)
    z, train, val = _load_pairs(base, [extra])
    assert list(z["kind"]) == ["near"] * 3 + ["flight"] * 4
    assert list(train) == [0, 1, 3, 4, 5] and list(val) == [2, 6]
    _, gt = _decode(z, [5], (36, 64))
    assert float(gt[0].mean()) == pytest.approx(110.0)
    z0, train0, val0 = _load_pairs(base)
    assert list(z0["kind"]) == ["near"] * 3 and list(train0) == [0, 1] and list(val0) == [2]


def test_flight_gate_needs_every_limit():
    from experiments.aerial.rl.finetune_town13_depth import _flight_ok

    report = {"flight": {"false_stop": 0.004, "missed_stop": 0.02, "far_misread": 0.0}}
    assert _flight_ok(report, {"false_stop": 0.005, "far_misread": 0.01})
    assert not _flight_ok(report, {"false_stop": 0.005, "missed_stop": 0.01})
    assert _flight_ok({}, {"false_stop": 0.0})
    assert _flight_ok(report, {})


def test_unfreeze_selects_the_last_encoder_blocks():
    from types import SimpleNamespace

    from experiments.aerial.rl.finetune_town13_depth import _trainable_prefixes

    model = SimpleNamespace(encoder=SimpleNamespace(pretrained=SimpleNamespace(blocks=list(range(24)))))
    assert _trainable_prefixes(model, 0) == ("decoder.",)
    got = _trainable_prefixes(model, 4)
    assert got[0] == "decoder."
    assert "encoder.pretrained.blocks.20." in got and "encoder.pretrained.blocks.23." in got
    assert "encoder.pretrained.blocks.19." not in got
    assert "encoder.pretrained.blocks.2.".startswith(got) is False
    assert got[-1] == "encoder.pretrained.norm."


def test_window_min_loss_penalizes_reading_near_as_far():
    torch = pytest.importorskip("torch")
    from experiments.aerial.rl.finetune_town13_depth import _loss

    gt = torch.full((1, 64, 64), 20.0)
    gt[:, 32, 32] = 4.0
    too_far = torch.full((1, 64, 64), 20.0)
    too_far[:, 32, 32] = 8.0
    too_near = torch.full((1, 64, 64), 20.0)
    too_near[:, 32, 32] = 2.0
    assert float(_loss(too_far, gt)) > float(_loss(too_near, gt))


def test_pool_min_keeps_nearest_pixel():
    d = np.full((224, 224), 50.0, dtype=np.float32)
    d[101, 7] = 2.5
    p = pool_min(d)
    assert p.shape == (56, 56)
    assert float(p[101 // 4, 7 // 4]) == 2.5
    assert float(p.max()) == 50.0
