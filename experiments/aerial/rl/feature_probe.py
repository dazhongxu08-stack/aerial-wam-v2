"""A linear sky/far probe on the DA3 encoder's last-layer patch features.

The Town13 long head stays frozen. The probe reads the same encoder pass the
head already runs, scores each 14 px patch as far (camera >= ``--far-m``) or
not, and raises a pixel to ``lift_to`` only where the probe says far and the
head reads it nearer than ``depth_cut``. Pixels the probe calls near are never
changed, so close range and walls keep the long-head reading.

Fit: patch labels come from camera depth. A patch is far when at least 90%
of its pixels are >= ``--far-m`` (120 m), and near when at least 90% are in
[0.3, ``--near-m``) (40 m). A 40 m far label also covers dark glass facades.
Near patches under 8 m weigh more, since lifting one would miss a stop.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

PATCH = 14


def last_patch_grid(feats, h: int, w: int) -> torch.Tensor:
    """Encoder output -> ``[gh, gw, C]`` for the last frame of the first batch item."""
    patch = feats[-1][0]
    patch = patch[0, -1] if patch.dim() == 4 else patch[0]
    gh, gw = h // PATCH, w // PATCH
    return patch[: gh * gw].reshape(gh, gw, -1)


def context_inputs(grid: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
    """Patch features plus the frame mean feature and the head's log mean / min depth per patch.

    ``depth`` is the head's ``[gh*14, gw*14]`` map before any lift.
    """
    gh, gw = int(grid.shape[0]), int(grid.shape[1])
    d = depth.float()[: gh * PATCH, : gw * PATCH].clamp(min=0.05).unsqueeze(0).unsqueeze(0)
    mean = F.avg_pool2d(d, PATCH)[0, 0].log()
    low = (-F.max_pool2d(-d, PATCH))[0, 0].log()
    frame = grid.float().mean(dim=(0, 1)).expand(gh, gw, -1)
    return torch.cat([grid.float(), frame, mean.unsqueeze(-1), low.unsqueeze(-1)], dim=-1)


class FeatureProbe(nn.Module):
    def __init__(self, dim: int, context: bool = False) -> None:
        super().__init__()
        self.register_buffer("weight", torch.zeros(dim))
        self.register_buffer("bias", torch.zeros(()))
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("sd", torch.ones(dim))
        self.thr = 0.5
        self.lift_to = 80.0
        self.depth_cut = 40.0
        self.context = bool(context)
        # "lift" raises far patches to ``lift_to``. "scale" multiplies by
        # exp(clamp(thr * logit, 0, max_log)), a lift-only per-patch correction.
        self.mode = "lift"
        self.max_log = 2.5
        # Scale mode leaves pixels the head reads nearer than this unchanged.
        self.floor_m = 0.0
        self._feats = None
        self._hw = None

    def logits(self, grid: torch.Tensor) -> torch.Tensor:
        x = (grid.float() - self.mu) / self.sd
        return x @ self.weight + self.bias

    def prob_map(self, grid: torch.Tensor, size, depth=None) -> torch.Tensor:
        """``depth`` is required for a context probe."""
        if self.context:
            grid = context_inputs(grid, depth)
        # The probe is linear, so upsampling logits equals upsampling features first.
        lg = self.logits(grid).unsqueeze(0).unsqueeze(0)
        lg = F.interpolate(lg, size=tuple(size), mode="bilinear", align_corners=False)
        if self.mode == "scale":
            return lg[0, 0]
        return torch.sigmoid(lg[0, 0])

    def lift(self, depth: torch.Tensor, prob: torch.Tensor) -> torch.Tensor:
        """``prob`` is the far probability, or the log correction in scale mode."""
        if self.mode == "scale":
            up = depth * torch.exp((float(self.thr) * prob).clamp(0.0, float(self.max_log)))
            return torch.where(depth >= float(self.floor_m), up, depth)
        mask = (prob > float(self.thr)) & (depth < float(self.depth_cut))
        return torch.where(mask, depth.clamp(min=float(self.lift_to)), depth)

    def attach(self, model) -> None:
        """Keep the encoder output from the head's own forward."""

        def hook(_module, inputs, output):
            x = inputs[0]
            self._feats = output[0]
            self._hw = (int(x.shape[-2]), int(x.shape[-1]))

        model.encoder.register_forward_hook(hook)

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        if self._feats is None:
            return depth
        h, w = self._hw
        grid = last_patch_grid(self._feats, h, w).to(depth.device)
        d = depth
        squeeze = d.dim() == 3
        if squeeze:
            d = d[0]
        prob = self.prob_map(grid, d.shape[-2:], d)
        out = self.lift(d, prob)
        self._feats = None
        return out.unsqueeze(0) if squeeze else out

    def spec(self) -> dict:
        return {
            "state": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "thr": float(self.thr),
            "lift_to": float(self.lift_to),
            "depth_cut": float(self.depth_cut),
            "context": bool(self.context),
            "mode": self.mode,
            "max_log": float(self.max_log),
            "floor_m": float(self.floor_m),
        }

    @classmethod
    def from_spec(cls, spec: dict) -> "FeatureProbe":
        state = spec["state"]
        probe = cls(int(state["weight"].numel()), bool(spec.get("context", False)))
        probe.load_state_dict(state)
        probe.thr = float(spec["thr"])
        probe.lift_to = float(spec["lift_to"])
        probe.depth_cut = float(spec["depth_cut"])
        probe.mode = str(spec.get("mode", "lift"))
        probe.max_log = float(spec.get("max_log", 2.5))
        probe.floor_m = float(spec.get("floor_m", 0.0))
        return probe


def patch_labels(gt: np.ndarray, gh: int, gw: int, far_m: float = 120.0, near_m: float = 40.0):
    """``gt`` is ``[gh*14, gw*14]``. Returns labels (1 far, 0 near, -1 skip) and weights."""
    g = np.asarray(gt, np.float32)[: gh * PATCH, : gw * PATCH]
    g = g.reshape(gh, PATCH, gw, PATCH).transpose(0, 2, 1, 3).reshape(gh, gw, -1)
    fin = np.isfinite(g)
    far = np.mean(fin & (g >= float(far_m)), axis=-1)
    near = np.mean(fin & (g >= 0.3) & (g < float(near_m)), axis=-1)
    close = np.mean(fin & (g >= 0.3) & (g < 8.0), axis=-1)
    label = np.full((gh, gw), -1, np.int8)
    label[far >= 0.9] = 1
    label[near >= 0.9] = 0
    weight = np.ones((gh, gw), np.float32)
    weight[(label == 0) & (close >= 0.5)] = 4.0
    return label, weight


def patch_scale_targets(gt: np.ndarray, pred: np.ndarray, gh: int, gw: int, max_log: float = 2.5):
    """Per patch log(camera median / head median), camera capped at 200 m.

    Returns targets, a near flag (camera median under 10 m), and a valid mask.
    """
    def grid(a):
        a = np.asarray(a, np.float32)[: gh * PATCH, : gw * PATCH]
        return a.reshape(gh, PATCH, gw, PATCH).transpose(0, 2, 1, 3).reshape(gh, gw, -1)

    g, p = grid(gt), grid(pred)
    fin = np.isfinite(g) & (g > 0.3)
    valid = np.mean(fin, axis=-1) >= 0.8
    gm = np.median(np.where(fin, np.minimum(g, 200.0), np.nan), axis=-1)
    pm = np.median(np.maximum(p, 0.3), axis=-1)
    y = np.clip(np.log(np.nan_to_num(gm, nan=1.0) / pm), -1.0, float(max_log))
    return y.astype(np.float32), (np.nan_to_num(gm, nan=1e3) < 10.0), valid & np.isfinite(gm)


def fit_scale(X: torch.Tensor, Y: torch.Tensor, near: torch.Tensor, extra: torch.Tensor,
              steps: int = 400, l2: float = 1e-3, over: float = 4.0, near_over: float = 8.0):
    """Linear log-correction. A correction above the camera costs ``over``, and
    ``over * near_over`` on a patch the camera puts under 10 m."""
    mu = X.mean(0)
    sd = X.std(0).clamp(min=1e-3)
    Xn = (X - mu) / sd
    w = torch.zeros(X.shape[1], device=X.device, requires_grad=True)
    b = torch.zeros((), device=X.device, requires_grad=True)
    up = torch.where(near, torch.full_like(Y, over * near_over), torch.full_like(Y, over))
    opt = torch.optim.Adam([w, b], lr=1e-2)
    for _ in range(int(steps)):
        r = Xn @ w + b - Y
        per = F.smooth_l1_loss(r, torch.zeros_like(r), reduction="none", beta=0.1)
        loss = (torch.where(r > 0, up, torch.ones_like(up)) * extra * per).mean() + l2 * (w * w).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return w.detach(), b.detach(), mu, sd


def fit(X: torch.Tensor, Y: torch.Tensor, W: torch.Tensor, steps: int = 400, l2: float = 1e-3):
    mu = X.mean(0)
    sd = X.std(0).clamp(min=1e-3)
    Xn = (X - mu) / sd
    w = torch.zeros(X.shape[1], device=X.device, requires_grad=True)
    b = torch.zeros((), device=X.device, requires_grad=True)
    pos = float((Y == 1).float().mul(W).sum())
    neg = float((Y == 0).float().mul(W).sum())
    cls_w = torch.where(Y == 1, torch.full_like(W, neg / max(pos, 1.0)), torch.ones_like(W)) * W
    opt = torch.optim.Adam([w, b], lr=1e-2)
    for _ in range(int(steps)):
        loss = F.binary_cross_entropy_with_logits(Xn @ w + b, Y.float(), weight=cls_w)
        loss = loss + l2 * (w * w).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return w.detach(), b.detach(), mu, sd


def main() -> int:
    from experiments.aerial.rl.dynamics_torch import build_depth_head
    from experiments.aerial.rl.finetune_town13_depth import (
        HW, _close_p90, _decode, _eval_ids, _evaluate, _flight_ok, _flight_report,
        _load_pairs, _parse_extra, _refuse_frozen, _scale_ok, _encode, _depth_from_feats,
    )

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--pairs-dir", required=True)
    ap.add_argument("--extra-pairs", default="")
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--out-ckpt", required=True)
    ap.add_argument("--fit-frames", type=int, default=900)
    ap.add_argument("--patches-per-frame", type=int, default=300)
    ap.add_argument("--eval-frames", type=int, default=80)
    ap.add_argument("--replay-frames", type=int, default=333)
    ap.add_argument("--thr", default="0.5,0.6,0.7,0.8,0.9,0.95")
    ap.add_argument("--lift-to", type=float, default=80.0)
    ap.add_argument("--depth-cut", type=float, default=40.0)
    ap.add_argument("--close-ceiling", type=float, default=1.29)
    ap.add_argument("--max-false-stop", type=float, default=0.006)
    ap.add_argument("--max-missed-stop", type=float, default=0.009)
    ap.add_argument("--max-far-misread", type=float, default=0.01)
    ap.add_argument("--max-window-p90", type=float, default=1.25)
    ap.add_argument("--max-wmid", type=float, default=0.02)
    ap.add_argument("--hard-rounds", type=int, default=2)
    ap.add_argument("--hard-weight", type=float, default=8.0)
    ap.add_argument("--relative", action="store_true",
                    help="false stop and far misread only need to beat the long head; flight decides")
    ap.add_argument("--far-m", type=float, default=120.0,
                    help="a patch is far when 90%% of its camera pixels are at least this")
    ap.add_argument("--near-m", type=float, default=40.0,
                    help="a patch is near when 90%% of its camera pixels are in [0.3, near-m)")
    ap.add_argument("--consequence-ckpt", default="",
                    help="with --relative, select on the frozen consequence model's false refusals "
                         "and reject any threshold that adds missed refusals")
    ap.add_argument("--context", action="store_true",
                    help="also read the frame mean feature and the head's patch depth")
    ap.add_argument("--scale", action="store_true",
                    help="regress a lift-only log correction per patch; --thr then lists strength@floor_m")
    ap.add_argument("--load-probe", default="",
                    help="probe.pt to gate instead of fitting a new one")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    init_ckpt = root / args.init_ckpt
    out_ckpt = root / args.out_ckpt
    _refuse_frozen(out_ckpt, init_ckpt)
    z, train_ids, val_ids = _load_pairs(root / args.pairs_dir / "pairs.npz", _parse_extra(root, args.extra_pairs))
    kind = np.asarray(z["kind"])
    rng = np.random.default_rng(0)

    payload = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    model = build_depth_head(payload)
    model.load_state_dict(payload["model"], strict=True)
    model.to(args.device).eval()
    model.keep_input_size = True
    for p in model.parameters():
        p.requires_grad_(False)

    def fit_probe() -> FeatureProbe:
        # Fit on train-split frames only: blocked poses first, then the rest.
        blocked = train_ids[kind[train_ids] == "flight"]
        others = train_ids[kind[train_ids] != "flight"]
        n_other = max(0, int(args.fit_frames) - len(blocked))
        fit_ids = np.concatenate([blocked, rng.choice(others, size=min(n_other, len(others)), replace=False)])
        logger.info("fit frames %d (blocked %d)", len(fit_ids), len(blocked))
        xs, ys, ws = [], [], []
        for k, i in enumerate(fit_ids):
            rgb, gt = _decode(z, [int(i)], HW)
            rgb_t = torch.from_numpy(rgb).to(args.device)
            feats, h, w = _encode(model, rgb_t)
            grid = last_patch_grid(feats, h, w)
            gh, gw = grid.shape[:2]
            head = None
            if args.context or args.scale:
                with torch.no_grad():
                    head = _depth_from_feats(model, feats, h, w)[0]
            if args.context:
                grid = context_inputs(grid, head)
            if args.scale:
                tgt, near_p, ok_p = patch_scale_targets(gt[0], head.float().cpu().numpy(), gh, gw)
                lab = np.where(ok_p, 1, -1)
                wt = near_p.astype(np.float32)
            else:
                lab, wt = patch_labels(gt[0], gh, gw, args.far_m, args.near_m)
            sel = np.flatnonzero(lab.reshape(-1) >= 0)
            if sel.size == 0:
                continue
            if sel.size > int(args.patches_per_frame):
                sel = rng.choice(sel, size=int(args.patches_per_frame), replace=False)
            flat = grid.reshape(gh * gw, -1)
            xs.append(flat[torch.as_tensor(sel, device=flat.device)].float())
            if args.scale:
                ys.append(torch.as_tensor(tgt.reshape(-1)[sel], device=flat.device))
            else:
                ys.append(torch.as_tensor(lab.reshape(-1)[sel], device=flat.device))
            ws.append(torch.as_tensor(wt.reshape(-1)[sel], device=flat.device))
            if (k + 1) % 200 == 0:
                logger.info("features %d / %d", k + 1, len(fit_ids))
        X, Y, W = torch.cat(xs), torch.cat(ys), torch.cat(ws)
        if args.scale:
            near_t = W > 0.5
            extra = torch.ones_like(Y)
            logger.info("patches %d near %d target p50 %.2f p90 %.2f", len(Y), int(near_t.sum()),
                        float(Y.median()), float(Y.quantile(0.9)) if len(Y) < 16_000_000 else float("nan"))
            wv, b, mu, sd = fit_scale(X, Y, near_t, extra)
            # A near patch corrected past the camera is a wall read too far. Those
            # get more weight and the correction is fit again.
            for rnd in range(int(args.hard_rounds)):
                with torch.no_grad():
                    corr = ((X - mu) / sd) @ wv + b
                hard = near_t & (corr.clamp(min=0.0) > Y.clamp(min=0.0) + 0.1)
                logger.info("hard round %d near patches over-corrected %d", rnd + 1, int(hard.sum()))
                if int(hard.sum()) == 0:
                    break
                extra = torch.where(hard, extra * float(args.hard_weight), extra)
                wv, b, mu, sd = fit_scale(X, Y, near_t, extra)
        else:
            logger.info("patches %d far %d near %d", len(Y), int((Y == 1).sum()), int((Y == 0).sum()))
            wv, b, mu, sd = fit(X, Y, W)
            # A near patch the probe calls far is a wall that would be lifted. Those
            # get more weight and the probe is fit again.
            for rnd in range(int(args.hard_rounds)):
                with torch.no_grad():
                    prob = torch.sigmoid(((X - mu) / sd) @ wv + b)
                hard = (Y == 0) & (prob > 0.3)
                logger.info("hard round %d near patches called far %d", rnd + 1, int(hard.sum()))
                if int(hard.sum()) == 0:
                    break
                W = torch.where(hard, W * float(args.hard_weight), W)
                wv, b, mu, sd = fit(X, Y, W)
        del X, Y, W, xs, ys, ws
        torch.cuda.empty_cache()
        probe = FeatureProbe(int(wv.numel()), args.context).to(args.device)
        if args.scale:
            probe.mode = "scale"
        probe.weight.copy_(wv)
        probe.bias.copy_(b)
        probe.mu.copy_(mu)
        probe.sd.copy_(sd)
        probe.lift_to = float(args.lift_to)
        probe.depth_cut = float(args.depth_cut)
        probe.fit_ids = fit_ids
        return probe

    if args.load_probe:
        probe = FeatureProbe.from_spec(torch.load(root / args.load_probe, weights_only=False)).to(args.device)
        fit_ids = np.asarray([], dtype=np.int64)
    else:
        probe = fit_probe()
        fit_ids = probe.fit_ids

    # Gate sets: held-out blocked poses, the older replay set, and static frames.
    blocked_val = val_ids[kind[val_ids] == "flight"]
    replay_val = _eval_ids(val_ids[kind[val_ids] == "replay"], int(args.replay_frames))
    static_val = _eval_ids(val_ids[~np.isin(kind[val_ids], ("flight", "dagger", "replay"))], int(args.eval_frames))
    cache = {}
    for name, ids in (("blocked", blocked_val), ("replay", replay_val), ("static", static_val)):
        rows = []
        for i in ids:
            rgb, _gt = _decode(z, [int(i)], HW)
            rgb_t = torch.from_numpy(rgb).to(args.device)
            feats, h, w = _encode(model, rgb_t)
            with torch.no_grad():
                depth = _depth_from_feats(model, feats, h, w)[0]
                prob = probe.prob_map(last_patch_grid(feats, h, w), depth.shape[-2:], depth)
            rows.append((depth.half().cpu(), prob.half().cpu()))
        cache[name] = (ids, rows)
        logger.info("cached %s %d", name, len(ids))

    def depth_fn_for(name: str, thr, floor: float = 0.0):
        ids, rows = cache[name]
        it = iter(rows)

        def fn(_rgb):
            depth, prob = next(it)
            d = depth.float()
            if thr is None:
                return d.numpy()[None]
            probe.thr = float(thr)
            probe.floor_m = float(floor)
            return probe.lift(d, prob.float()).numpy()[None]

        return ids, fn

    limits = {
        "false_stop": args.max_false_stop, "missed_stop": args.max_missed_stop,
        "far_misread": args.max_far_misread, "window_p90": args.max_window_p90, "wmid": args.max_wmid,
    }
    if args.relative:
        limits = {"window_p90": args.max_window_p90, "wmid": args.max_wmid}
    scorer = None
    if args.consequence_ckpt:
        from experiments.aerial.rl.consequence_agreement import Scorer

        scorer = Scorer(root / args.consequence_ckpt, args.device)
    results = []
    best = None
    base = None
    settings = [(None, 0.0)]
    for item in [t for t in args.thr.split(",") if t]:
        strength, _, floor = item.partition("@")
        settings.append((float(strength), float(floor) if floor else 0.0))
    for thr, floor in settings:
        report = {}
        ids, fn = depth_fn_for("static", thr, floor)
        report.update(_evaluate(model, z, ids, args.device, limit=len(ids), depth_fn=fn))
        ids, fn = depth_fn_for("blocked", thr, floor)
        report["flight"] = _flight_report(model, z, ids, args.device, depth_fn=fn, scorer=scorer)
        ids, fn = depth_fn_for("replay", thr, floor)
        report["replay"] = _flight_report(model, z, ids, args.device, depth_fn=fn, scorer=scorer)
        p90 = _close_p90(report)
        ok = (_scale_ok(report) and p90 is not None and float(p90) <= float(args.close_ceiling)
              and _flight_ok(report, limits))
        if thr is None:
            base = report
        elif args.relative and ok:
            for name in ("flight", "replay"):
                now, ref = report[name], base[name]
                if now["missed_stop"] > ref["missed_stop"]:
                    ok = False
                if now["false_stop"] > ref["false_stop"] or now["far_misread"] > ref["far_misread"]:
                    ok = False
                if scorer is not None and now["agree"]["missed_refuse"] > ref["agree"]["missed_refuse"] + 0.005:
                    ok = False
                if scorer is not None and now["brake"]["missed_block"] > ref["brake"]["missed_block"] + 0.005:
                    ok = False
            if scorer is not None:
                better = (report["flight"]["agree"]["false_refuse"] + report["flight"]["brake"]["false_block"]
                          < base["flight"]["agree"]["false_refuse"] + base["flight"]["brake"]["false_block"])
            else:
                better = (report["flight"]["false_stop"] < base["flight"]["false_stop"]
                          or report["flight"]["far_misread"] < base["flight"]["far_misread"])
            ok = ok and better
        tag = "long" if thr is None else f"thr{thr}@{floor:g}"
        logger.info("%s close_p90 %s scale %d blocked %s replay %s %s", tag, p90, int(_scale_ok(report)),
                    json.dumps(report["flight"]), json.dumps(report["replay"]), "PASS" if ok else "FAIL")
        results.append({"thr": thr, "floor_m": floor, "pass": bool(ok), "close_p90": p90, "report": report})
        if thr is None or not ok:
            continue
        # Among passing thresholds keep the fewest blocked-pose refusals, else stop errors and far misreads.
        if scorer is not None:
            key = (report["flight"]["agree"]["false_refuse"] + report["flight"]["brake"]["false_block"],
                   report["replay"]["agree"]["false_refuse"] + report["replay"]["brake"]["false_block"])
        else:
            key = (report["flight"]["false_stop"] + report["flight"]["far_misread"],
                   report["replay"]["false_stop"] + report["replay"]["far_misread"])
        if best is None or key < best[0]:
            best = (key, thr, floor)

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    probe.thr = 0.5 if best is None else float(best[1])
    probe.floor_m = 0.0 if best is None else float(best[2])
    probe_state = probe.spec()
    torch.save(probe_state, out_ckpt.parent / "probe.pt")
    doc = {"init_ckpt": str(init_ckpt), "fit_frames": int(len(fit_ids)), "limits": limits,
           "relative": bool(args.relative), "hard_rounds": int(args.hard_rounds),
           "close_ceiling": float(args.close_ceiling), "lift_to": probe.lift_to,
           "depth_cut": probe.depth_cut, "far_m": float(args.far_m), "near_m": float(args.near_m),
           "consequence_ckpt": args.consequence_ckpt or None, "context": bool(args.context),
           "mode": probe.mode,
           "best_thr": None if best is None else best[1],
           "best_floor_m": None if best is None else best[2],
           "load_probe": args.load_probe or None,
           "gate_passed": best is not None, "results": results}
    (out_ckpt.parent / "PROBE.json").write_text(json.dumps(doc, indent=1, default=float))
    if best is None:
        logger.info("no threshold passed; depth_best.pt was not written")
        return 0
    saved = dict(payload)
    saved["feature_probe"] = probe_state
    tmp = out_ckpt.with_suffix(".pt.tmp")
    torch.save(saved, tmp)
    tmp.replace(out_ckpt)
    logger.info("saved %s thr %.2f floor %.1f m", out_ckpt, probe.thr, probe.floor_m)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
