"""Does the frozen consequence model refuse the same moves on head depth as on camera depth?

The Town13 25 m/s consequence model was trained on camera (GT) depth. In
flight it reads the depth head. This scores both inputs at the same frame in
a fixed cruise context (previous step 5 m forward, goal straight ahead) over
the flight's forward and speed-ladder candidates, survival at 20 m. A second
context has the previous step at 0, the drone after a brake.

Rates count each frame once per context.
false_refuse: the 5 m forward step passes on camera depth and is refused on head depth.
missed_refuse: refused on camera depth and passed on head depth.
lost_pass: share of frames where some candidate passes on camera depth and none on head depth.

The same pooling is available in torch so the depth head can be trained to
give the consequence model the survival it gives camera depth.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np

logger = logging.getLogger("consequence_agreement")

POOL_HW = (392, 672)  # 56 * 7 by 56 * 12, the flight's pool_model_depth cover size
FWD_STEP_M = 5.0
SURV_DIST_M = 20.0
SURV_MIN = 0.95
GOAL_DIST_M = 200.0


def candidates(horizon: int) -> tuple:
    """Forward 5 m plus the speed ladder, as the 25 m/s flight builds them."""
    from experiments.aerial.rl.mpc_consequence_eval import speed_ladder

    names, seqs = ["fwd"], [np.tile(np.array([FWD_STEP_M, 0.0, 0.0, 0.0]), (horizon, 1))]
    for name, seq in speed_ladder(horizon, FWD_STEP_M):
        names.append(name)
        seqs.append(seq)
    return names, np.stack(seqs).astype(np.float32)


def surv_index(cands: np.ndarray, dist_m: float = SURV_DIST_M) -> np.ndarray:
    step = np.hypot(cands[..., 0], cands[..., 1])
    reached = np.cumsum(step, axis=1) >= float(dist_m)
    return np.where(reached.any(axis=1), np.argmax(reached, axis=1), cands.shape[1] - 1)


def pool_input(depth):
    """[B,H,W] meters -> [B,56,56] ``depth_input`` units, differentiable through the min."""
    import torch
    import torch.nn.functional as F

    from experiments.aerial.rl.consequence_model import DEPTH_MAX_M, DEPTH_MIN_M

    d = depth.float()
    d = torch.where(torch.isfinite(d) & (d > 0), d, torch.full_like(d, DEPTH_MAX_M))
    if tuple(d.shape[-2:]) != POOL_HW:
        d = F.interpolate(d.unsqueeze(1), size=POOL_HW, mode="nearest")[:, 0]
    fh, fw = POOL_HW[0] // 56, POOL_HW[1] // 56
    d = -F.max_pool2d(-d.unsqueeze(1), kernel_size=(fh, fw))[:, 0]
    d = d.clamp(DEPTH_MIN_M, DEPTH_MAX_M)
    return torch.log(d / DEPTH_MIN_M) / math.log(DEPTH_MAX_M / DEPTH_MIN_M)


class Scorer:
    """Frozen consequence model in the fixed cruise context."""

    def __init__(self, ckpt: Path, device: str):
        import torch

        from experiments.aerial.rl.consequence_model import load_checkpoint

        self.model = load_checkpoint(Path(ckpt), device=device).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.names, cands = candidates(int(self.model.horizon))
        self.idx = torch.as_tensor(surv_index(cands), device=device)
        self.cands = torch.as_tensor(cands, device=device)
        self.goal = torch.tensor([0.0, 1.0, math.log1p(GOAL_DIST_M) / 5.0, 0.0], device=device)
        # Cruising, and stopped after a brake: model_prev clamps a brake to 0 forward.
        self.prevs = torch.tensor([[FWD_STEP_M, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], device=device)
        self.device = device

    def survival(self, d_in):
        """[B,56,56] input units -> [B,C,M] survival at 20 m, C cruise contexts, M candidates."""
        return self.log_survival(d_in).exp()

    def log_survival(self, d_in):
        """Log of ``survival``; keeps a gradient where survival has saturated at 0."""
        import torch.nn.functional as F

        b, c, m = int(d_in.shape[0]), int(self.prevs.shape[0]), int(self.cands.shape[0])
        n = b * c * m
        d = d_in.view(b, 1, 1, 56, 56).expand(b, c, m, 56, 56).reshape(n, 56, 56)
        g = self.goal.expand(n, 4)
        pa = self.prevs.view(1, c, 1, 4).expand(b, c, m, 4).reshape(n, 4)
        a = self.cands.view(1, 1, *self.cands.shape).expand(b, c, *self.cands.shape)
        a = a.reshape(n, *self.cands.shape[1:])
        hazard = self.model(d, g, pa, a)["hazard_logit"]
        curve = F.logsigmoid(-hazard).cumsum(-1).reshape(b, c, m, -1)
        return curve.gather(3, self.idx.view(1, 1, m, 1).expand(b, c, m, 1))[..., 0]


def agreement_loss(scorer: Scorer, pred, gt):
    """Head-depth log survival pulled to the camera-depth log survival.

    A move refused on camera depth and passed on head depth costs twice as
    much as the reverse, so the fix cannot open real walls.
    """
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        target = scorer.log_survival(pool_input(gt)).clamp(min=-12.0)
    # cuDNN refuses a GRU backward in eval mode; the frozen scorer stays in eval.
    with torch.backends.cudnn.flags(enabled=False):
        got = scorer.log_survival(pool_input(pred))
    per = F.smooth_l1_loss(got, target, reduction="none")
    weight = torch.where(got > target, torch.full_like(per, 2.0), torch.ones_like(per))
    return (weight * per).mean()


CENTER = (slice(14, 42), slice(14, 42))


def pooled_center_loss(pred, gt, near_m: float = 10.0, wall_m: float = 40.0, slack: float = 0.03):
    """The consequence model's own input, center of the 56x56 block-min grid.

    A block the camera puts at ``near_m`` or more must not read nearer than the
    camera. A block under ``wall_m`` must not read farther, at twice the weight.
    Units are ``depth_input`` (log meters scaled to [0, 1]).
    """
    import torch
    import torch.nn.functional as F

    from experiments.aerial.rl.consequence_model import depth_input

    ph = pool_input(pred)[:, CENTER[0], CENTER[1]]
    with torch.no_grad():
        pc = pool_input(gt)[:, CENTER[0], CENTER[1]]
    lo = float(depth_input(np.array([near_m], np.float32))[0])
    hi = float(depth_input(np.array([wall_m], np.float32))[0])
    short = (pc >= lo) & (ph < pc - slack)
    long_ = (pc < hi) & (ph > pc + slack)
    loss = ph.sum() * 0.0
    if bool(short.any()):
        loss = loss + F.smooth_l1_loss(ph[short], pc[short], beta=0.05)
    if bool(long_.any()):
        loss = loss + 2.0 * F.smooth_l1_loss(ph[long_], pc[long_], beta=0.05)
    return loss


def near_guard_loss(pred, gt, near_m: float = 12.0, slack: float = 0.05, top_frac: float = 0.02,
                    min_px: int = 64):
    """Camera pixels under ``near_m`` must not read farther, per frame over the
    worst ``top_frac`` of them. A brake miss comes from a handful of such pixels
    that a mean over all close pixels never sees."""
    import torch
    import torch.nn.functional as F

    p = pred.clamp(min=0.05).flatten(1)
    g = gt.flatten(1)
    near = torch.isfinite(g) & (g >= 0.3) & (g < float(near_m))
    over = F.relu(p.log() - g.clamp(min=0.3).log() - float(slack))
    over = torch.where(near, over, torch.zeros_like(over))
    terms = []
    for b in range(p.shape[0]):
        n = int(near[b].sum())
        if n < min_px:
            continue
        k = max(int(min_px), int(n * float(top_frac)))
        terms.append(over[b].topk(k).values.mean())
    if not terms:
        return pred.sum() * 0.0
    return torch.stack(terms).mean()


def agreement_report(s_head: np.ndarray, s_cam: np.ndarray) -> dict:
    """``[N,M]`` or ``[N,C,M]`` survivals; contexts count as separate rows."""
    s_head = np.asarray(s_head, np.float64)
    s_cam = np.asarray(s_cam, np.float64)
    s_head = s_head.reshape(-1, s_head.shape[-1])
    s_cam = s_cam.reshape(-1, s_cam.shape[-1])
    n = max(int(s_head.shape[0]), 1)
    ok_h, ok_c = s_head[:, 0] >= SURV_MIN, s_cam[:, 0] >= SURV_MIN
    any_h, any_c = (s_head >= SURV_MIN).any(1), (s_cam >= SURV_MIN).any(1)
    return {
        "n": int(s_head.shape[0]),
        "cam_refuse": round(float(np.mean(~ok_c)), 4),
        "head_refuse": round(float(np.mean(~ok_h)), 4),
        "false_refuse": round(float(np.sum(ok_c & ~ok_h)) / n, 4),
        "missed_refuse": round(float(np.sum(~ok_c & ok_h)) / n, 4),
        "lost_pass": round(float(np.sum(any_c & ~any_h)) / n, 4),
        "fwd_logit_mae": round(float(np.mean(np.abs(
            _logit(s_head[:, 0]) - _logit(s_cam[:, 0])))), 3),
    }


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def score_frames(scorer: Scorer, z, ids, depth_fn, hw) -> dict:
    """``depth_fn(rgb [1,H,W,3] uint8) -> [1,H,W]`` meters."""
    import torch

    from experiments.aerial.rl.finetune_town13_depth import _decode

    heads, cams = [], []
    for i in ids:
        rgb, gt = _decode(z, [i], hw)
        with torch.no_grad():
            pred = torch.as_tensor(np.asarray(depth_fn(rgb), np.float32), device=scorer.device)
            cam = torch.as_tensor(gt, device=scorer.device)
            heads.append(scorer.survival(pool_input(pred)).cpu().numpy())
            cams.append(scorer.survival(pool_input(cam)).cpu().numpy())
    return agreement_report(np.concatenate(heads), np.concatenate(cams))


def diagnose(scorer: Scorer, z, ids, depth_fn, hw) -> dict:
    """Which part of the 56x56 input makes the head refuse what the camera passes.

    Each false refusal is rescored with one region of the head input replaced
    by camera depth. ``fixed`` is the share of false refusals that pass again.
    """
    import torch

    from experiments.aerial.rl.finetune_town13_depth import _decode

    third = [(0, 19), (19, 37), (37, 56)]
    regions = {f"r{a}c{b}": (rs, cs) for a, rs in enumerate(third) for b, cs in enumerate(third)}
    regions.update({"top": ((0, 28), (0, 56)), "bottom": ((28, 56), (0, 56)),
                    "center_band": ((14, 42), (14, 42))})
    fixed = {k: 0 for k in list(regions) + ["head_nearer", "head_farther"]}
    cells = {k: [] for k in regions}
    surv_rows = []
    count = 0
    for i in ids:
        rgb, gt = _decode(z, [i], hw)
        with torch.no_grad():
            dh = pool_input(torch.as_tensor(np.asarray(depth_fn(rgb), np.float32), device=scorer.device))
            dc = pool_input(torch.as_tensor(gt, device=scorer.device))
            sh = scorer.survival(dh)[0, :, 0]
            sc = scorer.survival(dc)[0, :, 0]
            bad = (sc >= SURV_MIN) & (sh < SURV_MIN)
            if not bool(bad.any()):
                continue
            nb = int(bad.sum())
            count += nb
            surv_rows.extend(sh[bad].cpu().tolist())
            masks = {}
            for k, ((r0, r1), (c0, c1)) in regions.items():
                m = torch.zeros_like(dh, dtype=torch.bool)
                m[:, r0:r1, c0:c1] = True
                masks[k] = m
                ratio = (dh[0, r0:r1, c0:c1] - dc[0, r0:r1, c0:c1]).mean()
                cells[k].append(float(ratio))
            masks["head_nearer"] = dh < dc - 0.05
            masks["head_farther"] = dh > dc + 0.05
            for k, m in masks.items():
                s = scorer.survival(torch.where(m, dc, dh))[0, :, 0]
                fixed[k] += int((bad & (s >= SURV_MIN)).sum())
    d = float(max(count, 1))
    return {"false_refusals": count,
            "head_fwd_surv_p50": round(float(np.median(surv_rows)), 4) if surv_rows else None,
            "head_fwd_surv_p10": round(float(np.percentile(surv_rows, 10)), 4) if surv_rows else None,
            "fixed": {k: round(v / d, 3) for k, v in fixed.items()},
            "input_gap_mean": {k: round(float(np.mean(v)), 3) for k, v in cells.items() if v}}


CAPTURE_WH = (640, 360)
HFOV_DEG = 90.0
BODY_RADIUS_M = 1.0
VEL_RESPONSE = 0.5
BRAKE_SPEEDS = (25.0, 12.0)


def brake_ok(depth: np.ndarray, cands: np.ndarray, speed: float) -> np.ndarray:
    """The flight's ``depth_prefix_ok`` at forward ``speed`` on the capture grid."""
    from experiments.aerial.rl.mpc_consequence_eval import capture_depth, depth_prefix_ok

    w, h = CAPTURE_WH
    vfov = math.degrees(2.0 * math.atan(math.tan(math.radians(HFOV_DEG) / 2.0) * h / float(w)))
    img = capture_depth(np.asarray(depth, np.float32), w, h)
    state = np.array([0.0, 0.0, 0.0, float(speed), 0.0, 0.0, 0.0])
    return depth_prefix_ok(cands, img, state, HFOV_DEG, vfov, BODY_RADIUS_M, 0.2, VEL_RESPONSE, n_steps=2)


def brake_report(rows) -> dict:
    """``rows`` of (head_ok [S,M], cam_ok [S,M]) per frame, S cruise speeds.

    false_block: the camera passes some candidate and the head passes none.
    missed_block: the camera passes none and the head passes some.
    fwd_false: the 5 m forward step passes on the camera and is blocked on the head.
    """
    head = np.stack([r[0] for r in rows]).reshape(-1, rows[0][0].shape[-1])
    cam = np.stack([r[1] for r in rows]).reshape(-1, rows[0][1].shape[-1])
    n = float(max(len(head), 1))
    any_h, any_c = head.any(1), cam.any(1)
    return {"n": int(len(head)),
            "cam_block": round(float(np.mean(~any_c)), 4),
            "head_block": round(float(np.mean(~any_h)), 4),
            "false_block": round(float(np.sum(any_c & ~any_h)) / n, 4),
            "missed_block": round(float(np.sum(~any_c & any_h)) / n, 4),
            "fwd_false": round(float(np.sum(cam[:, 0] & ~head[:, 0])) / n, 4),
            "fwd_missed": round(float(np.sum(~cam[:, 0] & head[:, 0])) / n, 4)}


def brake_frames(z, ids, depth_fn, hw, cands, diagnose: bool = False) -> dict:
    from experiments.aerial.rl.finetune_town13_depth import _decode

    rows = []
    h, w = hw
    regions = {
        "window": (slice(0, h // 2 + h // 10), slice(w // 2 - w // 11, w // 2 + w // 11)),
        "center_third": (slice(h // 3, 2 * h // 3), slice(w // 3, 2 * w // 3)),
        "left": (slice(0, h), slice(0, w // 3)),
        "right": (slice(0, h), slice(2 * w // 3, w)),
        "top": (slice(0, h // 2), slice(0, w)),
        "bottom": (slice(h // 2, h), slice(0, w)),
    }
    fixed = {k: 0 for k in list(regions) + ["head_nearer_0.67"]}
    culprit_gt, culprit_head = [], []
    nbad = 0
    for i in ids:
        rgb, gt = _decode(z, [i], hw)
        pred = np.asarray(depth_fn(rgb), np.float32)[0]
        g = gt[0]
        ho = np.stack([brake_ok(pred, cands, s) for s in BRAKE_SPEEDS])
        co = np.stack([brake_ok(g, cands, s) for s in BRAKE_SPEEDS])
        rows.append((ho, co))
        if not diagnose:
            continue
        for si, s in enumerate(BRAKE_SPEEDS):
            if not (co[si].any() and not ho[si].any()):
                continue
            nbad += 1
            for k, (rs, cs) in regions.items():
                mix = pred.copy()
                mix[rs, cs] = g[rs, cs]
                fixed[k] += int(brake_ok(mix, cands, s).any())
            nearer = np.isfinite(g) & (pred < 0.67 * g)
            fixed["head_nearer_0.67"] += int(brake_ok(np.where(nearer, g, pred), cands, s).any())
            sel = nearer & (pred < 20.0)
            if sel.any():
                culprit_gt.append(g[sel])
                culprit_head.append(pred[sel])
    out = brake_report(rows)
    if diagnose and nbad:
        cg = np.concatenate(culprit_gt) if culprit_gt else np.zeros(0)
        ch = np.concatenate(culprit_head) if culprit_head else np.zeros(0)
        bins = {}
        for lo, hi in ((0, 10), (10, 20), (20, 40), (40, 80), (80, 150), (150, 1e9)):
            m = (cg >= lo) & (cg < hi)
            if m.any():
                bins[f"{lo:.0f}-{hi:.0f}"] = {"px": int(m.sum()), "head_p50": round(float(np.median(ch[m])), 1)}
        out["diagnose"] = {"false_blocks": nbad, "fixed": {k: round(v / nbad, 3) for k, v in fixed.items()},
                           "near_read_px_by_cam_m": bins}
    return out


def _head_fn(ckpt: Path, device: str):
    """Depth head as flown: decoder, then the feature probe when the checkpoint carries one."""
    import torch

    from experiments.aerial.rl.dynamics_torch import build_depth_head
    from experiments.aerial.rl.finetune_town13_depth import _forward

    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = build_depth_head(payload)
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval()
    model.keep_input_size = True
    probe = None
    spec = payload.get("feature_probe")
    if isinstance(spec, dict) and spec.get("state"):
        from experiments.aerial.rl.feature_probe import FeatureProbe

        probe = FeatureProbe.from_spec(spec)
        probe.to(device).eval()
        probe.attach(model)

    def fn(rgb):
        with torch.no_grad():
            d = _forward(model, torch.from_numpy(rgb).to(device)).float()
            if probe is not None:
                d = probe(d)
        return d.cpu().numpy()

    return fn


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--consequence-ckpt",
                    default="experiments/aerial/rl/artifacts/consequence_town13_c25_20261201/consequence_best.pt")
    ap.add_argument("--depth-ckpts", required=True, help="comma list")
    ap.add_argument("--pairs-dir", default="artifacts/town13_depth_mix_fix_20261202")
    ap.add_argument("--extra-pairs", default="")
    ap.add_argument("--frames", type=int, default=240, help="per kind, strided over val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--diagnose", action="store_true",
                    help="also swap input regions to camera depth on each false refusal")
    ap.add_argument("--all-frames", action="store_true",
                    help="score train and val splits alike; for diagnostic sets such as holdout poses")
    ap.add_argument("--brake", action="store_true",
                    help="also score the flight's depth_prefix_ok at cruise speeds on head and camera depth")
    args = ap.parse_args()

    from experiments.aerial.rl.finetune_town13_depth import (
        HW, TRAIN_AS_FLIGHT, _eval_ids, _load_pairs, _parse_extra,
    )

    root = Path(args.root).resolve()
    z, _train, val = _load_pairs(root / args.pairs_dir / "pairs.npz", _parse_extra(root, args.extra_pairs))
    if args.all_frames:
        val = np.arange(len(z["jpeg_offsets"]) - 1)
    kind = np.asarray(z["kind"]) if "kind" in z.files else np.asarray(["other"] * len(z["split"]))
    sets = {"blocked": val[kind[val] == "flight"], "replay": val[kind[val] == "replay"],
            "dagger": val[kind[val] == "dagger"], "static": val[~np.isin(kind[val], TRAIN_AS_FLIGHT)]}
    sets = {k: _eval_ids(v, int(args.frames)) for k, v in sets.items() if len(v)}
    scorer = Scorer(root / args.consequence_ckpt, args.device)
    out = {"consequence_ckpt": args.consequence_ckpt, "context": {
        "fwd_step_m": FWD_STEP_M, "surv_dist_m": SURV_DIST_M, "surv_min": SURV_MIN,
        "goal_dist_m": GOAL_DIST_M, "candidates": scorer.names}, "heads": {}}
    for ck in [c.strip() for c in args.depth_ckpts.split(",") if c.strip()]:
        fn = _head_fn(root / ck, args.device)
        out["heads"][ck] = {name: score_frames(scorer, z, ids, fn, HW) for name, ids in sets.items()}
        if args.diagnose:
            out["heads"][ck]["diagnose"] = {name: diagnose(scorer, z, sets[name], fn, HW)
                                            for name in ("blocked", "replay", "dagger") if name in sets}
        if args.brake:
            out["heads"][ck]["brake"] = {name: brake_frames(z, ids, fn, HW, scorer.cands.cpu().numpy(),
                                                            args.diagnose)
                                         for name, ids in sets.items()}
            logger.info("%s brake %s", ck, json.dumps(out["heads"][ck]["brake"]))
        logger.info("%s %s", ck, json.dumps(out["heads"][ck]))
        Path(args.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
