"""Pixel mask on a frozen Town13 depth head.

The mask starts shut, so depth matches the long head. It may open only on
pixels it calls collapsed sky, and those pixels are raised to at least 80 m.
Close walls are negative labels. The flight window ratio stops the run if the
mask opens on real structure.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class SkyMask(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 8, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -2.0)

    def probability(self, rgb: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        image = rgb.float()
        if float(image.detach().max()) > 1.5:
            image = image / 255.0
        if image.dim() == 3:
            image = image.unsqueeze(0)
        if image.shape[-1] == 3:
            image = image.permute(0, 3, 1, 2).contiguous()
        d = depth.float()
        if d.dim() == 3:
            d = d.unsqueeze(1)
        log_d = (d.clamp(min=0.05).log() / 6.0)
        if log_d.shape[-2:] != image.shape[-2:]:
            log_d = F.interpolate(log_d, size=image.shape[-2:], mode="bilinear", align_corners=False)
        logits = self.net(torch.cat([image, log_d], dim=1))
        if logits.shape[-2:] != d.shape[-2:]:
            logits = F.interpolate(logits, size=d.shape[-2:], mode="bilinear", align_corners=False)
        return torch.sigmoid(logits[:, 0])

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        d = depth.float()
        squeezed = d.dim() == 3
        if not squeezed:
            d = d.squeeze(1)
        prob = self.probability(rgb, d)
        lift = (prob > 0.5) & (d < 40.0)
        out = torch.where(lift, torch.clamp(d, min=80.0), d)
        return out if squeezed else out.unsqueeze(1)


def mask_loss(prob: torch.Tensor, frozen: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    from experiments.aerial.rl.finetune_town13_depth import _subsample

    rec = prob.sum() * 0.0
    pos = (gt >= 120.0) & torch.isfinite(gt) & torch.isfinite(frozen)
    neg = (gt >= 0.3) & (gt < 40.0) & torch.isfinite(gt)
    if int(pos.sum()) >= 32:
        p, target = _subsample(prob[pos], torch.ones_like(prob[pos]))
        rec = rec + 2.0 * F.binary_cross_entropy(p.clamp(1e-4, 1 - 1e-4), target)
    if int(neg.sum()) >= 32:
        p, target = _subsample(prob[neg], torch.zeros_like(prob[neg]))
        rec = rec + 4.0 * F.binary_cross_entropy(p.clamp(1e-4, 1 - 1e-4), target)
    return rec


def _window_ratio_p90(pred: torch.Tensor, gt: torch.Tensor) -> float | None:
    import numpy as np
    from experiments.aerial.rl.finetune_town13_depth import _window

    p = pred.detach().float().cpu().numpy()
    g = gt.detach().float().cpu().numpy()
    if p.ndim == 2:
        p = p[None]
        g = g[None]
    ratios = []
    rs, cs = _window(p.shape[-2:])
    for i in range(p.shape[0]):
        gs, ps = g[i, rs, cs], p[i, rs, cs]
        sel = np.isfinite(gs) & (gs >= 8.0) & (gs < 40.0) & np.isfinite(ps) & (ps > 0.05)
        if int(sel.sum()) > 5:
            ratios.append(ps[sel] / gs[sel])
    if not ratios:
        return None
    return float(np.percentile(np.concatenate(ratios), 90))


def train(root: Path, pairs: Path, init_ckpt: Path, out_ckpt: Path, steps: int, lr: float,
          device: str, eval_every: int, eval_frames: int, extra_pairs=(),
          flight_eval_frames: int = 400, flight_limits=None) -> int:
    from experiments.aerial.rl.dynamics_torch import build_depth_head
    from experiments.aerial.rl.finetune_town13_depth import (
        HW, _close_p90, _decode, _evaluate, _flight_ok, _flight_report, _forward,
        _load_pairs, _refuse_frozen, _score,
    )

    _refuse_frozen(out_ckpt, init_ckpt)
    z, train_ids, val_ids = _load_pairs(pairs, extra_pairs)
    if "kind" not in z.files:
        raise RuntimeError("pairs need a kind field")
    kind = z["kind"]
    near_ids = train_ids[kind[train_ids] == "near"]
    other_ids = train_ids[(kind[train_ids] != "near") & (kind[train_ids] != "flight")]
    fly_ids = train_ids[kind[train_ids] == "flight"]
    from experiments.aerial.rl.finetune_town13_depth import _eval_ids
    flight_ids = _eval_ids(val_ids[kind[val_ids] == "flight"], int(flight_eval_frames))
    val_ids = val_ids[kind[val_ids] != "flight"]
    held_ids = val_ids[: int(eval_frames)]
    flight_limits = dict(flight_limits or {})
    logger.info("sky mask train near %d other %d flight %d eval %d flight eval %d",
                len(near_ids), len(other_ids), len(fly_ids), len(held_ids), len(flight_ids))
    payload = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    model = build_depth_head(payload)
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval()
    model.keep_input_size = True
    for p in model.parameters():
        p.requires_grad_(False)
    mask = SkyMask().to(device)
    opt = torch.optim.AdamW(mask.parameters(), lr=lr)
    rng = __import__("numpy").random.default_rng(0)
    best_score = math.inf
    best_step = None
    stop = False
    history = []

    def predict(rgb):
        rgb_t = torch.from_numpy(rgb).to(device)
        with torch.no_grad():
            frozen = _forward(model, rgb_t)
        return mask(rgb_t, frozen).detach().float().cpu().numpy()

    def evaluate(step: int) -> None:
        nonlocal best_score, best_step, stop
        mask.eval()
        report = _evaluate(model, z, held_ids, device, limit=len(held_ids), depth_fn=predict)
        if len(flight_ids):
            report["flight"] = _flight_report(model, z, flight_ids, device, depth_fn=predict)
            import numpy as np
            from experiments.aerial.rl.finetune_town13_depth import _window
            chunks = []
            for i in list(flight_ids)[::3]:
                rgb, gt = _decode(z, [int(i)], HW)
                with torch.no_grad():
                    frozen = _forward(model, torch.from_numpy(rgb).to(device))
                    pred = mask(torch.from_numpy(rgb).to(device), frozen)
                p = pred[0].detach().float().cpu().numpy()
                g = gt[0]
                rs, cs = _window(p.shape)
                gs, ps = g[rs, cs], p[rs, cs]
                sel = np.isfinite(gs) & (gs >= 8.0) & (gs < 40.0) & np.isfinite(ps) & (ps > 0.05)
                if int(sel.sum()) > 5:
                    chunks.append(ps[sel] / gs[sel])
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            report["flight_window_p90"] = None if not chunks else round(float(np.percentile(np.concatenate(chunks), 90)), 3)
        sc = _score(report)
        p90 = _close_p90(report)
        win = report.get("flight_window_p90")
        if p90 is not None and float(p90) > 1.29 and step > 0:
            sc = math.inf
            stop = True
            logger.info("close p90 %.3f passed 1.29; stopping", float(p90))
        if win is not None and float(win) > 1.25 and step > 0:
            sc = math.inf
            stop = True
            logger.info("flight window p90 %.3f passed 1.25; stopping", float(win))
        if not _flight_ok(report, flight_limits):
            sc = math.inf
        eligible = math.isfinite(sc) and step > 0
        history.append({"step": int(step), "eligible": eligible,
                        "score": None if not eligible else round(float(sc), 4), "val": report})
        logger.info("step %d eligible %d score %s %s", step, int(eligible),
                    "inf" if not math.isfinite(sc) else f"{float(sc):.3f}", json.dumps(report))
        out_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in mask.state_dict().items()},
                   out_ckpt.parent / f"mask_step_{int(step):04d}.pt")
        if eligible and sc < best_score:
            best_score = float(sc)
            best_step = int(step)
            saved = dict(payload)
            saved["sky_lift"] = {"mask": {k: v.detach().cpu() for k, v in mask.state_dict().items()}}
            tmp = out_ckpt.with_suffix(".pt.tmp")
            torch.save(saved, tmp)
            tmp.replace(out_ckpt)
            logger.info("gate passed at step %d score %.3f", best_step, best_score)
            stop = True
        (out_ckpt.parent / "TRAIN.json").write_text(json.dumps({
            "history": history, "best_step": best_step,
            "best_score": None if best_step is None else best_score,
            "gate_passed": best_step is not None,
            "flight_limits": flight_limits,
        }, indent=1))
        mask.train()

    evaluate(0)
    pools = [(n, p) for n, p in (("flight", fly_ids), ("near", near_ids), ("other", other_ids)) if len(p)]
    for step in range(1, steps + 1):
        if stop:
            break
        mask.train()
        flight_pool = next((p for n, p in pools if n == "flight"), None)
        if flight_pool is not None and float(rng.random()) < 0.8:
            pool = flight_pool
        else:
            pool = pools[int(rng.integers(len(pools)))][1]
        rgb, gt = None, None
        for _try in range(8):
            pick = rng.choice(pool, size=1, replace=False)
            rgb, gt = _decode(z, pick, HW)
            if int((gt >= 120.0).sum()) >= 1000:
                break
        rgb_t = torch.from_numpy(rgb).to(device)
        gt_t = torch.from_numpy(gt).to(device)
        with torch.no_grad():
            frozen = _forward(model, rgb_t)
        prob = mask.probability(rgb_t, frozen)
        loss = mask_loss(prob, frozen, gt_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mask.parameters(), 1.0)
        opt.step()
        if step % int(eval_every) == 0 or step == steps:
            logger.info("train loss %.4f open %.4f", float(loss.detach()), float((prob.detach() > 0.5).float().mean()))
            evaluate(step)
    if best_step is None:
        logger.info("no eval passed; depth_best.pt was not written")
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--pairs-dir", required=True)
    ap.add_argument("--extra-pairs", default="")
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--out-ckpt", required=True)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-frames", type=int, default=80)
    ap.add_argument("--flight-eval-frames", type=int, default=400)
    ap.add_argument("--flight-max-false-stop", type=float, default=0.006)
    ap.add_argument("--flight-max-missed-stop", type=float, default=0.009)
    ap.add_argument("--flight-max-far-misread", type=float, default=0.01)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    extra = [root / d / "pairs.npz" for d in args.extra_pairs.split(",") if d]
    limits = {k: v for k, v in (("false_stop", args.flight_max_false_stop),
                                ("missed_stop", args.flight_max_missed_stop),
                                ("far_misread", args.flight_max_far_misread)) if v >= 0.0}
    return train(
        root, root / args.pairs_dir / "pairs.npz", root / args.init_ckpt, root / args.out_ckpt,
        args.steps, args.lr, args.device, args.eval_every, args.eval_frames, extra,
        args.flight_eval_frames, limits,
    )


if __name__ == "__main__":
    raise SystemExit(main())
