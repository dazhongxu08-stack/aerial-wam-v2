#!/usr/bin/env python3
"""Where the Town13 head's brake errors sit relative to the brake threshold.

Scoring only. For every validation frame and cruise speed:

flip scale  smallest k with brake_ok(k * depth) passing some candidate, for the
            head and for the camera. Head passes iff s_head <= 1.
decisive    s_head / s_cam, the depth error the brake actually sees.

Wrong frames are also repaired with the camera on pixels whose error exceeds a
tolerance (near reads for false brakes, far reads for missed brakes). If only
small tolerances fix them, the errors are precision near the threshold; if
large tolerances fix them, the errors are gross misreads.
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.aerial.rl.consequence_agreement import BRAKE_SPEEDS, brake_ok, candidates
from experiments.aerial.rl.finetune_town13_depth import HW, _decode, _load_pairs, _parse_extra
from experiments.aerial.rl.scene_brake_gate import _feats, _load, _scene
from experiments.aerial.rl.train_depth_correct import EXTRAS, LONG

logger = logging.getLogger("brake_margin_diag")
LOG_K = 1.4  # flip scale searched in [e^-1.4, e^1.4], about 0.25 to 4
ITERS = 9
TOLS = (0.05, 0.1, 0.2, 0.5, 1.0)
MULTS = (0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.3, 1.5)


def _passes(depth, cands, speed, k):
    return bool(brake_ok(np.asarray(depth, np.float32) * np.float32(k), cands, speed).any())


def _flip(depth, cands, speed):
    lo, hi = -LOG_K, LOG_K
    if _passes(depth, cands, speed, np.exp(lo)):
        return float(np.exp(lo))
    if not _passes(depth, cands, speed, np.exp(hi)):
        return float("inf")
    for _ in range(ITERS):
        mid = 0.5 * (lo + hi)
        if _passes(depth, cands, speed, np.exp(mid)):
            hi = mid
        else:
            lo = mid
    return float(np.exp(hi))


def _repairs(pred, gt, cands, speed, false_brake):
    fin = np.isfinite(gt) & (gt > 0.3)
    sky = ~np.isfinite(gt) | (gt >= 120.0)
    out = {}
    for tol in TOLS:
        if false_brake:
            m = fin & (pred < gt / (1.0 + tol))
            fixed = _passes(np.where(m, gt, pred), cands, speed, 1.0)
        else:
            m = fin & (pred > gt * (1.0 + tol))
            fixed = not _passes(np.where(m, gt, pred), cands, speed, 1.0)
        out[f"{tol:g}"] = bool(fixed)
    if false_brake:
        out["sky"] = _passes(np.where(sky, np.where(np.isfinite(gt), gt, 1e4), pred), cands, speed, 1.0)
    return out


def _pct(x, qs=(10, 25, 50, 75, 90)):
    x = np.asarray([v for v in x if np.isfinite(v)], np.float64)
    if not len(x):
        return None
    return {f"p{q}": round(float(np.percentile(x, q)), 3) for q in qs}


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--ckpt", default=LONG)
    ap.add_argument("--pairs-dir", default="artifacts/town13_depth_mix_fix_20261202")
    ap.add_argument("--extra-pairs", default=EXTRAS)
    ap.add_argument("--drop-pairs", default="artifacts/town13_depth_audit_20261206/inside_building_drop.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="/tmp/brake_margin_diag.json")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    z, _, _ = _load_pairs(root / args.pairs_dir / "pairs.npz", _parse_extra(root, args.extra_pairs))
    n = len(z["jpeg_offsets"]) - 1
    drop = json.loads((root / args.drop_pairs).read_text())
    keep = np.ones(n, dtype=bool)
    keep[np.asarray(drop["ids"], dtype=np.int64)] = False
    val = np.flatnonzero((np.asarray(z["split"])[:n] == 1) & keep)
    if args.limit:
        val = val[: args.limit]
    kinds = np.asarray(z["kind"]).astype(str)
    logger.info("val frames %d", len(val))
    _, cands = candidates(20)
    cands = np.asarray(cands)
    fn = _load(root / args.ckpt, args.device)
    rows = []
    for j, i in enumerate(val):
        rgb, gt = _decode(z, [int(i)], HW)
        g = gt[0]
        scene = _scene(_feats(rgb[0], g))
        if scene == "inside":
            continue
        pred = np.asarray(fn(rgb), np.float32)[0]
        for si, speed in enumerate(BRAKE_SPEEDS):
            s_h, s_c = _flip(pred, cands, speed), _flip(g, cands, speed)
            head_ok, cam_ok = s_h <= 1.0, s_c <= 1.0
            row = {"id": int(i), "kind": str(kinds[i]), "scene": scene, "speed": float(speed),
                   "s_head": s_h, "s_cam": s_c, "head_ok": head_ok, "cam_ok": cam_ok}
            if cam_ok != head_ok:
                row["repair"] = _repairs(pred, g, cands, speed, false_brake=cam_ok)
            rows.append(row)
        if (j + 1) % 100 == 0:
            logger.info("%d / %d", j + 1, len(val))
    doc = {"ckpt": str(args.ckpt), "frames": len({r["id"] for r in rows}), "by_speed": {}}
    for speed in BRAKE_SPEEDS:
        rs = [r for r in rows if r["speed"] == speed]
        cam_ok = np.array([r["cam_ok"] for r in rs])
        s_h = np.array([r["s_head"] for r in rs])
        s_c = np.array([r["s_cam"] for r in rs])
        both = np.isfinite(s_h) & np.isfinite(s_c) & (s_h > np.exp(-LOG_K) * 1.001) & (s_c > np.exp(-LOG_K) * 1.001)
        dec = s_h[both] / s_c[both]
        curve = {}
        for m in MULTS:
            head_ok = s_h <= m
            curve[f"{m:g}"] = {"false": round(float(np.mean(cam_ok & ~head_ok)), 4),
                               "miss": round(float(np.mean(~cam_ok & head_ok)), 4)}
        near = np.isfinite(s_c) & (np.abs(np.log(np.where(np.isfinite(s_c), s_c, 1.0))) < np.log(1.1))
        wrong = [r for r in rs if r["cam_ok"] != r["head_ok"]]
        rep = {}
        for kind_name, want in (("false", True), ("miss", False)):
            sel = [r for r in wrong if r["cam_ok"] == want]
            if not sel:
                continue
            keys = sel[0]["repair"].keys()
            rep[kind_name] = {"n": len(sel), **{k: round(sum(r["repair"][k] for r in sel) / len(sel), 3) for k in keys}}
            rep[kind_name]["decisive"] = _pct([r["s_head"] / r["s_cam"] for r in sel])
            rep[kind_name]["s_cam"] = _pct([r["s_cam"] for r in sel])
        scenes = defaultdict(lambda: {"n": 0, "false": 0, "miss": 0})
        for r in rs:
            sc = scenes[r["scene"]]
            sc["n"] += 1
            sc["false"] += int(r["cam_ok"] and not r["head_ok"])
            sc["miss"] += int(r["head_ok"] and not r["cam_ok"])
        doc["by_speed"][f"{speed:g}"] = {
            "n": len(rs),
            "cam_near_threshold_10pct": round(float(np.mean(near)), 4),
            "decisive_all": _pct(dec),
            "decisive_abs_log_p50": round(float(np.median(np.abs(np.log(dec)))), 4) if len(dec) else None,
            "global_scale_curve": curve,
            "wrong": rep,
            "scenes": {k: {**v, "false_rate": round(v["false"] / v["n"], 3), "miss_rate": round(v["miss"] / v["n"], 3)}
                       for k, v in sorted(scenes.items())},
        }
    Path(args.out).write_text(json.dumps(doc, indent=1))
    Path(args.out).with_suffix(".rows.json").write_text(json.dumps(rows))
    print(json.dumps(doc["by_speed"], indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
