import numpy as np
import torch

from experiments.aerial.rl.feature_probe import FeatureProbe, patch_labels
from experiments.aerial.rl.finetune_town13_depth import _flight_ok, _wall_window_stats


def test_feature_probe_lifts_only_far_patches_read_near():
    probe = FeatureProbe(2)
    probe.weight.copy_(torch.tensor([10.0, 0.0]))
    grid = torch.zeros(2, 2, 2)
    grid[0, :, 0] = 1.0
    grid[1, :, 0] = -1.0
    depth = torch.tensor([[5.0, 50.0], [5.0, 50.0]])
    prob = probe.prob_map(grid, (2, 2))
    out = probe.lift(depth, prob)
    assert out[0, 0] == 80.0
    assert out[0, 1] == 50.0
    assert out[1, 0] == 5.0


def test_patch_labels_mark_sky_and_weight_close_walls():
    gt = np.full((28, 28), 1000.0, np.float32)
    gt[14:, :14] = 4.0
    gt[14:, 14:] = 60.0
    label, weight = patch_labels(gt, 2, 2)
    assert label[0, 0] == 1 and label[0, 1] == 1
    assert label[1, 0] == 0 and weight[1, 0] == 4.0
    assert label[1, 1] == -1


def test_wall_window_flags_pixels_lifted_past_60():
    gt = np.full((32, 64), 20.0, np.float32)
    pred = np.full((32, 64), 20.0, np.float32)
    ratios, bad, n = _wall_window_stats(pred, gt)
    assert n > 0 and bad == 0
    assert float(np.percentile(ratios, 90)) == 1.0

    pred = np.full((32, 64), 80.0, np.float32)
    ratios, bad, n = _wall_window_stats(pred, gt)
    assert bad == n
    assert float(np.percentile(ratios, 90)) == 4.0


def test_flight_gate_rejects_lifted_walls():
    limits = {"false_stop": 0.006, "window_p90": 1.25, "wmid": 0.02}
    ok = {"false_stop": 0.0, "window_p90": 1.1, "wmid": 0.01}
    assert _flight_ok({"flight": ok, "replay": ok}, limits)
    lifted = dict(ok, wmid=0.2)
    assert not _flight_ok({"flight": lifted, "replay": ok}, limits)
    missing = dict(ok)
    missing["window_p90"] = None
    assert not _flight_ok({"flight": ok, "replay": missing}, limits)


def test_consequence_pool_matches_flight_pool():
    from experiments.aerial.rl.consequence_agreement import pool_input
    from experiments.aerial.rl.consequence_model import depth_input
    from experiments.aerial.rl.mpc_consequence_eval import pool_model_depth

    rng = np.random.default_rng(0)
    depth = rng.uniform(0.2, 300.0, (378, 672)).astype(np.float32)
    depth[10:20, 30:40] = 1000.0
    want = depth_input(pool_model_depth(depth, True).astype(np.float32))
    got = pool_input(torch.from_numpy(depth)[None])[0].numpy()
    assert np.allclose(got, want, atol=2e-3)


def test_agreement_report_counts_refusals_both_ways():
    from experiments.aerial.rl.consequence_agreement import agreement_report

    cam = np.array([[0.99, 0.99], [0.5, 0.5], [0.99, 0.5], [0.5, 0.5]])
    head = np.array([[0.5, 0.5], [0.99, 0.5], [0.99, 0.5], [0.5, 0.5]])
    r = agreement_report(head, cam)
    assert r["false_refuse"] == 0.25 and r["missed_refuse"] == 0.25
    assert r["lost_pass"] == 0.25


def test_pooled_center_loss_lifts_far_blocks_and_holds_walls():
    from experiments.aerial.rl.consequence_agreement import pooled_center_loss

    gt = torch.full((1, 378, 672), 90.0)
    same = pooled_center_loss(gt.clone(), gt)
    assert float(same) == 0.0
    near = gt.clone()
    near[0, 180, 330] = 9.0
    pred = near.clone().requires_grad_(True)
    loss = pooled_center_loss(pred, gt)
    loss.backward()
    assert float(loss) > 0.0 and float(pred.grad[0, 180, 330]) < 0.0
    wall = torch.full((1, 378, 672), 20.0)
    assert float(pooled_center_loss(wall * 3.0, wall)) > 0.0


def test_context_probe_reads_frame_and_patch_depth():
    from experiments.aerial.rl.feature_probe import context_inputs

    grid = torch.randn(2, 3, 4)
    depth = torch.full((28, 42), 10.0)
    depth[:14, :14] = 2.0
    x = context_inputs(grid, depth)
    assert x.shape == (2, 3, 10)
    assert torch.allclose(x[1, 2, 4:8], grid.mean(dim=(0, 1)))
    assert abs(float(x[0, 0, -1]) - float(np.log(2.0))) < 1e-5
    probe = FeatureProbe(10, context=True)
    probe.weight[-1] = -5.0
    prob = probe.prob_map(grid, (28, 42), depth)
    assert prob.shape == (28, 42) and float(prob[0, 0]) > float(prob[20, 30])


def test_brake_ok_blocks_cruise_only_for_a_near_wall():
    from experiments.aerial.rl.consequence_agreement import brake_ok, candidates

    _names, cands = candidates(20)
    open_sky = np.full((378, 672), 1000.0, np.float32)
    assert brake_ok(open_sky, cands, 25.0).all()
    wall = open_sky.copy()
    wall[100:300, 250:420] = 9.0
    ok = brake_ok(wall, cands, 25.0)
    assert not ok[0]
    far_wall = open_sky.copy()
    far_wall[100:300, 250:420] = 60.0
    assert brake_ok(far_wall, cands, 25.0)[0]


def test_scale_probe_only_lifts_and_targets_camera_ratio():
    from experiments.aerial.rl.feature_probe import patch_scale_targets

    gt = np.full((28, 28), 1000.0, np.float32)
    gt[14:, :] = 5.0
    pred = np.full((28, 28), 10.0, np.float32)
    y, near, ok = patch_scale_targets(gt, pred, 2, 2)
    assert ok.all() and near[1, 0] and not near[0, 0]
    assert abs(float(y[0, 0]) - 2.5) < 1e-6 and abs(float(y[1, 0]) - float(np.log(0.5))) < 1e-6
    probe = FeatureProbe(1)
    probe.mode, probe.thr = "scale", 0.5
    depth = torch.full((2, 2), 10.0)
    corr = torch.tensor([[2.0, -1.0], [0.0, 10.0]])
    out = probe.lift(depth, corr)
    assert abs(float(out[0, 0]) - 10.0 * float(np.exp(1.0))) < 1e-4
    assert float(out[0, 1]) == 10.0 and float(out[1, 0]) == 10.0
    assert abs(float(out[1, 1]) - 10.0 * float(np.exp(2.5))) < 1e-3


def test_scale_probe_floor_keeps_near_reads():
    probe = FeatureProbe(1)
    probe.mode, probe.thr, probe.floor_m = "scale", 1.0, 8.0
    depth = torch.tensor([[5.0, 9.0]])
    out = probe.lift(depth, torch.ones(1, 2))
    assert float(out[0, 0]) == 5.0 and float(out[0, 1]) > 20.0
    spec = probe.spec()
    assert FeatureProbe.from_spec(spec).floor_m == 8.0


def test_brake_loss_uses_the_second_coast_step_and_holds_walls():
    from experiments.aerial.rl.brake_consistency import brake_consistency_loss

    far = torch.full((1, 360, 640), 40.0)
    pred = far.clone()
    pred[0, 170:190, 310:330] = 3.0
    pred.requires_grad_(True)
    loss = brake_consistency_loss(pred, far)
    assert float(loss) > 0.1
    loss.backward()
    assert float(pred.grad[0, 180, 320]) < 0.0
    assert float(pred.grad[0, 0, 0]) == 0.0

    short = far.clone()
    short[0, 170:190, 310:330] = 8.0
    assert float(brake_consistency_loss(short, far)) > 0.05
    done = far.clone()
    done[0, 170:190, 310:330] = 13.0
    assert float(brake_consistency_loss(done, far)) == 0.0

    wall = torch.full((1, 360, 640), 5.0)
    optimistic = torch.full((1, 360, 640), 30.0, requires_grad=True)
    pulled = brake_consistency_loss(optimistic, wall)
    assert float(pulled) > 0.1
    pulled.backward()
    assert float(optimistic.grad[0, 180, 320]) > 0.0
    assert float(brake_consistency_loss(wall, wall)) == 0.0
    nearer = wall.clone()
    nearer[0, 170:190, 310:330] = 3.0
    assert float(brake_consistency_loss(nearer, wall)) == 0.0


def test_near_guard_only_penalizes_close_over_reads():
    from experiments.aerial.rl.consequence_agreement import near_guard_loss

    gt = torch.full((1, 32, 32), 50.0)
    gt[:, :8] = 5.0
    pred = gt.clone()
    assert float(near_guard_loss(pred, gt)) == 0.0
    pred[:, 16:] = 5.0
    assert float(near_guard_loss(pred, gt)) == 0.0
    pred[:, 0, :4] = 20.0
    assert float(near_guard_loss(pred, gt)) > 0.05


def test_flight_segments_and_false_planes():
    from experiments.aerial.rl.scene_brake_gate import false_near_plane, flight_segments, segments_ok

    assert flight_segments([1, 2, 3, 10, 11]) == [(1, 3), (10, 11)]
    assert flight_segments([]) == []
    assert segments_ok([{"n": 10, "false25": 0.1}, {"n": 3, "false25": 1.0}])
    assert not segments_ok([{"n": 10, "false25": 0.2}])
    assert not segments_ok([])
    assert false_near_plane(1.0, 1.35, 44.0)
    assert not false_near_plane(1.0, 5.6, 3.0)
    assert not false_near_plane(1.0, 0.5, 2.0)


def test_depth_correct_starts_unchanged_and_the_brake_loss_raises_mu():
    from experiments.aerial.rl.brake_consistency import brake_consistency_loss
    from experiments.aerial.rl.depth_correct import DepthCorrect

    head = DepthCorrect()
    depth = torch.full((1, 64, 64), 3.0)
    neck = torch.zeros(1, 128, 64, 64)
    rgb = torch.zeros(1, 64, 64, 3)
    corr, mu, _ = head(depth, neck, rgb)
    assert torch.allclose(corr, depth)
    assert torch.allclose(mu, torch.zeros_like(mu))

    blob = torch.full((1, 360, 640), 40.0)
    blob[0, 170:190, 310:330] = 3.0
    gt = torch.full((1, 360, 640), 40.0)
    corr, _, _ = head(blob, torch.zeros(1, 128, 360, 640), torch.zeros(1, 360, 640, 3))
    loss = brake_consistency_loss(corr, gt)
    loss.backward()
    assert float(loss) > 0.1
    assert float(head.out.bias.grad[0]) < 0.0
