#!/usr/bin/env python3
"""Replay a logged Town13 holdout flight through a depth head. Scoring only.

Frames are re-rendered at the logged poses (``replay_capture`` output with
POSES.json). Each frame is scored twice, on head depth and on camera depth:

brake   the flight's ``depth_prefix_ok`` over forward plus the speed ladder.
refuse  the frozen consequence model's 5 m forward survival at 20 m, cruise
        context, under the flight's 0.95 bar.

Per route it reports how often the head blocks or refuses a forward step the
camera passes, and how often it passes one the camera blocks. The holdout
frames are only ever scored here; nothing in this file trains on them.
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.aerial.rl.consequence_agreement import (
    BRAKE_SPEEDS,
    SURV_MIN,
    Scorer,
    brake_ok,
    candidates,
    pool_input,
)

logger = logging.getLogger("holdout_replay_eval")
LONG = "experiments/aerial/rl/artifacts/depth_ckpt_town13_672long_20261203/depth_best.pt"
CONSEQUENCE = "experiments/aerial/rl/artifacts/consequence_town13_c25_20261201/consequence_best.pt"
REPLAY = "artifacts/town13_depth_audit_20261208/holdout_replay_long"


def _corrected(path: Path, device: str):
    import torch

    from experiments.aerial.rl.depth_correct import DepthCorrect
    from experiments.aerial.rl.dynamics_torch import build_depth_head
    from experiments.aerial.rl.train_depth_correct import _depth_fn

    payload = torch.load(path, map_location="cpu", weights_only=False)
    spec = payload.get("depth_correct")
    if spec is None:
        return None
    base = build_depth_head(payload)
    base.load_state_dict(payload["model"], strict=True)
    base.to(device).eval()
    base.keep_input_size = True
    head = DepthCorrect(max_log=float(spec["max_log"])).to(device)
    head.attach(base)
    head.load_state_dict(spec["state"])
    head.eval()
    return _depth_fn(base, head, device)


def _head(path: Path, device: str, flip: bool):
    from experiments.aerial.rl.scene_brake_gate import _load

    fn = _corrected(path, device) or _load(path, device)
    if not flip:
        return fn

    def both(rgb):
        a = np.asarray(fn(rgb), np.float32)
        b = np.asarray(fn(np.ascontiguousarray(rgb[:, :, ::-1])), np.float32)[:, :, ::-1]
        return np.exp(0.5 * (np.log(np.clip(a, 0.05, None)) + np.log(np.clip(b, 0.05, None))))

    return both


def _flags(pred, gt, cands, scorer, device):
    import torch

    out = {}
    for s, speed in enumerate(BRAKE_SPEEDS):
        head = brake_ok(pred, cands, speed)
        cam = brake_ok(gt, cands, speed)
        out[f"brake_fwd_false{speed:g}"] = bool(cam[0] and not head[0])
        out[f"brake_fwd_miss{speed:g}"] = bool(head[0] and not cam[0])
        out[f"brake_all_false{speed:g}"] = bool(cam.any() and not head.any())
        out[f"brake_all_miss{speed:g}"] = bool(head.any() and not cam.any())
    with torch.no_grad():
        sh = scorer.survival(pool_input(torch.as_tensor(pred[None], device=device)))[0, 0].cpu().numpy()
        sc = scorer.survival(pool_input(torch.as_tensor(gt[None], device=device)))[0, 0].cpu().numpy()
    out["refuse_fwd_false"] = bool(sc[0] >= SURV_MIN and sh[0] < SURV_MIN)
    out["refuse_fwd_miss"] = bool(sh[0] >= SURV_MIN and sc[0] < SURV_MIN)
    out["refuse_all_false"] = bool((sc >= SURV_MIN).any() and not (sh >= SURV_MIN).any())
    out["refuse_all_miss"] = bool((sh >= SURV_MIN).any() and not (sc >= SURV_MIN).any())
    out["surv_head"] = round(float(sh[0]), 4)
    out["surv_cam"] = round(float(sc[0]), 4)
    return out


def _summary(rows):
    keys = [k for k in rows[0] if k.startswith(("brake_", "refuse_"))]
    return {"n": len(rows), **{k: round(sum(r[k] for r in rows) / len(rows), 3) for k in keys}}


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--replay", default=REPLAY)
    ap.add_argument("--ckpt", default=LONG)
    ap.add_argument("--flip", action="store_true", help="average the head with its left-right mirror")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply head depth before scoring")
    ap.add_argument("--consequence-ckpt", default=CONSEQUENCE)
    ap.add_argument("--tail-steps", type=int, default=150, help="also score the last N logged steps of each route")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from experiments.aerial.rl.finetune_town13_depth import HW, _decode

    root = Path(args.root).resolve()
    rdir = root / args.replay
    z = np.load(rdir / "pairs.npz")
    poses = json.loads((rdir / "POSES.json").read_text())["poses"]
    if len(poses) != len(z["jpeg_offsets"]) - 1:
        raise SystemExit("POSES.json does not match pairs.npz")
    last = defaultdict(int)
    for p in poses:
        last[p["route"]] = max(last[p["route"]], int(p["step"]))
    _, cands = candidates(20)
    cands = np.asarray(cands)
    scorer = Scorer(root / args.consequence_ckpt, args.device)
    fn = _head(root / args.ckpt, args.device, args.flip)
    by_route, tail = defaultdict(list), defaultdict(list)
    rows = []
    for i, p in enumerate(poses):
        rgb, gt = _decode(z, [i], HW)
        pred = np.asarray(fn(rgb), np.float32)[0] * float(args.scale)
        flags = _flags(pred, gt[0], cands, scorer, args.device)
        rec = {"route": p["route"], "step": int(p["step"]), **flags}
        rows.append(rec)
        by_route[p["route"]].append(rec)
        if int(p["step"]) >= last[p["route"]] - int(args.tail_steps):
            tail[p["route"]].append(rec)
        if (i + 1) % 200 == 0:
            logger.info("%d / %d", i + 1, len(poses))
    doc = {
        "ckpt": str(args.ckpt),
        "flip": bool(args.flip),
        "scale": float(args.scale),
        "replay": str(args.replay),
        "all": _summary(rows),
        "routes": {r: _summary(v) for r, v in sorted(by_route.items())},
        "tail": {r: _summary(v) for r, v in sorted(tail.items())},
    }
    Path(args.out).write_text(json.dumps(doc, indent=1))
    Path(args.out).with_suffix(".rows.json").write_text(json.dumps(rows))
    print(json.dumps({"all": doc["all"], "tail": doc["tail"]}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
