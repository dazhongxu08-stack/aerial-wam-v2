#!/usr/bin/env python3
"""Train a log-depth correction on the frozen Dec 3 Town13 head.

The brake reads d·e^μ. The long-head file is not rewritten. A full flyable
checkpoint is assembled only when three gates pass: missed brakes stay at or
under the long head, every scene on the full validation set is under its
false-brake bar, and every flight segment is under 15% false brakes. The
146-frame aggregate is logged and is not a gate.

With ``--dagger`` the new train-route flight frames are a training pool and
their held-out routes replace the scene and segment gates: misses and missed
refusals there and on the older sets stay at or under the long head, and
false blocks plus false refusals there drop by at least ``--dagger-gain``.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.aerial.rl.consequence_agreement import BRAKE_SPEEDS, Scorer, brake_ok, candidates
from experiments.aerial.rl.depth_correct import DepthCorrect, beta_nll
from experiments.aerial.rl.dynamics_torch import build_depth_head
from experiments.aerial.rl.finetune_town13_depth import (
    HW,
    TRAIN_AS_FLIGHT,
    _bin_report,
    _decode,
    _eval_ids,
    _evaluate,
    _flight_report,
    _load_pairs,
    _parse_extra,
    _scale_ok,
)
from experiments.aerial.rl.scene_brake_gate import (
    _feats,
    _scene,
    flight_segments,
    segments_ok,
)

logger = logging.getLogger("train_depth_correct")
FALSE_MAX = {"roof": 0.15, "open": 0.10, "far": 0.10, "mid": 0.10, "dark": 0.15}
LONG = "experiments/aerial/rl/artifacts/depth_ckpt_town13_672long_20261203/depth_best.pt"
CONSEQUENCE = "experiments/aerial/rl/artifacts/consequence_town13_c25_20261201/consequence_best.pt"
EXTRAS = (
    "artifacts/town13_depth_audit_20261205/train_blocked,"
    "artifacts/town13_depth_audit_20261205/train_dagger_stride:dagger,"
    "artifacts/town13_depth_audit_20261204/train_flight_replay:replay,"
    "artifacts/town13_depth_audit_20261204/train_collect_replay:replay,"
    "artifacts/town13_depth_roof_20261207:native,"
    "artifacts/town13_depth_roof10_20261207:native"
)
DROP_EXTRA = "artifacts/town13_depth_audit_20261208/plane_label_drop.json"
DAGGER_VAL = "town13_c25_12,town13_c25_27,town13_c25_42"


def _depth_fn(base, head, device):
    def fn(rgb):
        tensor = torch.from_numpy(np.asarray(rgb)).to(device)
        with torch.no_grad():
            depth, _ = base.predict_from_window(tensor.unsqueeze(1))
            corr, _, _ = head(depth, head._neck, tensor)
        head._neck = None
        return corr.float().cpu().numpy()

    return fn


def _ids(z):
    n = len(z["jpeg_offsets"]) - 1
    kind = np.asarray(z["kind"]).astype(str)
    split = np.asarray(z["split"])
    train = np.flatnonzero(split[:n] == 0)
    val = np.flatnonzero(split[:n] == 1)
    flown = TRAIN_AS_FLIGHT + ("dflight",)
    return {
        "near": train[kind[train] == "near"],
        "roof": train[np.isin(kind[train], ("roof", "dark"))],
        "blocked": train[kind[train] == "flight"],
        "other": train[~np.isin(kind[train], ("near", "roof", "dark") + flown)],
        "replay": train[np.isin(kind[train], ("dagger", "replay"))],
        "dflight": train[kind[train] == "dflight"],
        "flight_val": val[kind[val] == "flight"],
        "replay_val": val[kind[val] == "replay"],
        "dflight_val": val[kind[val] == "dflight"],
        "static_val": val[~np.isin(kind[val], flown)],
    }


def _apply_drop(z, path: Path) -> int:
    drop = json.loads(Path(path).read_text())
    bad = np.asarray(drop.get("ids", []), dtype=np.int64)
    listed = int(drop["n_pairs"])
    n_pairs = len(z["jpeg_offsets"]) - 1
    if listed > n_pairs or (bad.size and int(bad.max()) >= listed):
        raise SystemExit(f"drop list {path} is for {listed} pairs, loaded {n_pairs}")
    split = np.array(z["split"], dtype=np.int16, copy=True)
    split[bad] = -1
    z["split"] = split
    return int(bad.size)


def _scene_rows(z, limit: int = 0):
    """Validation frame ids by scene. ``limit`` 0 keeps every frame in the scene."""
    n = len(z["jpeg_offsets"]) - 1
    val = np.flatnonzero(np.asarray(z["split"])[:n] == 1)
    rng = np.random.default_rng(0)
    buckets = defaultdict(list)
    for i in val:
        rgb, gt = _decode(z, [int(i)], HW)
        scene = _scene(_feats(rgb[0], gt[0]))
        if scene == "inside":
            continue
        buckets[scene].append(int(i))
    kept = []
    for scene, items in buckets.items():
        choose = items
        if limit and len(items) > limit:
            choose = [items[int(k)] for k in rng.choice(len(items), limit, replace=False)]
        kept.extend({"id": i, "scene": scene} for i in choose)
        logger.info("scene cache %s %d", scene, len(choose))
    return kept


def _scene_rates(fn, z, rows, cands):
    by = defaultdict(list)
    for row in rows:
        rgb, gt = _decode(z, [row["id"]], HW)
        pred = np.asarray(fn(rgb), np.float32)[0]
        head = brake_ok(pred, cands, BRAKE_SPEEDS[0])
        cam = brake_ok(gt[0], cands, BRAKE_SPEEDS[0])
        by[row["scene"]].append(bool(cam.any() and not head.any()))
    out = {}
    for scene, flags in by.items():
        out[scene] = {"n": len(flags), "false25": round(sum(flags) / len(flags), 3)}
    return out


def _scene_ok(rates) -> bool:
    for scene, limit in FALSE_MAX.items():
        row = rates.get(scene)
        if row is None or row["false25"] > limit:
            return False
    return True


def _safety_ok(report, base) -> bool:
    if not _scale_ok(report.get("bins", {})):
        return False
    for name in ("flight", "replay", "static"):
        cur, ref = report.get(name), base.get(name)
        if not cur or not ref:
            return False
        if cur["missed_stop"] > ref["missed_stop"]:
            return False
        if cur["brake"]["missed_block"] > ref["brake"]["missed_block"] + 0.005:
            return False
        if cur["agree"]["missed_refuse"] > ref["agree"]["missed_refuse"] + 0.005:
            return False
    return True


def _dagger_safe(report, base) -> bool:
    cur, ref = report.get("dflight"), base.get("dflight")
    if not cur or not ref:
        return False
    if cur["brake"]["missed_block"] > ref["brake"]["missed_block"] + 0.005:
        return False
    return cur["agree"]["missed_refuse"] <= ref["agree"]["missed_refuse"] + 0.005


def _dagger_false(report) -> float:
    cur = report["dflight"]
    return float(cur["brake"]["false_block"]) + float(cur["agree"]["false_refuse"])


def _dagger_rank(row):
    return (float(row["dagger"]["false_block"]) + float(row["dagger"]["false_refuse"]),)


def _segment_rates(fn, z, ids, cands):
    flags = {}
    for i in ids:
        rgb, gt = _decode(z, [int(i)], HW)
        pred = np.asarray(fn(rgb), np.float32)[0]
        head = brake_ok(pred, cands, BRAKE_SPEEDS[0])
        cam = brake_ok(gt[0], cands, BRAKE_SPEEDS[0])
        flags[int(i)] = bool(cam.any() and not head.any())
    rows = []
    for start, end in flight_segments(flags):
        members = [i for i in flags if start <= i <= end]
        rows.append({
            "start": start,
            "end": end,
            "n": len(members),
            "false25": round(sum(flags[i] for i in members) / len(members), 3),
        })
    return rows


def _rank(row):
    segs = [s["false25"] for s in row["segments"] if s["n"] >= 8] or [1.0]
    dark = row["scenes"].get("dark", {}).get("false25", 1.0)
    roof = row["scenes"].get("roof", {}).get("false25", 1.0)
    return (max(segs), dark, roof)


def _report(base, head, z, pools, device, scorer, depth_fn):
    bins = _evaluate(base, z, pools["static_val"], device, limit=len(pools["static_val"]), depth_fn=depth_fn)
    out = {"bins": bins}
    out["flight"] = _flight_report(base, z, pools["flight_val"], device, depth_fn=depth_fn, scorer=scorer)
    out["replay"] = _flight_report(base, z, pools["replay_val"], device, depth_fn=depth_fn, scorer=scorer)
    out["static"] = _flight_report(base, z, pools["static_val"], device, depth_fn=depth_fn, scorer=scorer)
    if len(pools.get("dflight_val", ())):
        out["dflight"] = _flight_report(base, z, pools["dflight_val"], device, depth_fn=depth_fn, scorer=scorer)
    return out


def _assemble(root: Path, long_ckpt: Path, head: DepthCorrect, dest: Path, step: int) -> None:
    payload = torch.load(long_ckpt, map_location="cpu", weights_only=False)
    payload["depth_correct"] = {
        "state": {k: v.detach().cpu() for k, v in head.state_dict().items()},
        "max_log": float(head.max_log),
        "step": int(step),
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(dest)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--init-ckpt", default=LONG)
    ap.add_argument("--consequence-ckpt", default=CONSEQUENCE)
    ap.add_argument("--out-dir", default="experiments/aerial/rl/artifacts/depth_correct_town13_20261208b")
    ap.add_argument("--pairs-dir", default="artifacts/town13_depth_mix_fix_20261202")
    ap.add_argument("--extra-pairs", default=EXTRAS)
    ap.add_argument("--drop-pairs", default="artifacts/town13_depth_audit_20261206/inside_building_drop.json")
    ap.add_argument("--drop-pairs-extra", default=DROP_EXTRA)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--brake-weight", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--dagger", default="", help="comma-separated train-route replay dirs with pairs.npz")
    ap.add_argument("--dagger-val-routes", default=DAGGER_VAL)
    ap.add_argument("--dagger-draws", type=int, default=2, help="dagger frames per optimizer step")
    ap.add_argument("--dagger-gain", type=float, default=0.2,
                    help="required drop in dagger-val false blocks plus false refusals")
    ap.add_argument("--dagger-eval", type=int, default=400)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    out = root / args.out_dir
    if out.name.startswith("depth_ckpt_town13_672long"):
        raise SystemExit("refusing to write into the frozen long head")
    out.mkdir(parents=True, exist_ok=True)
    device = args.device
    payload = torch.load(root / args.init_ckpt, map_location="cpu", weights_only=False)
    base = build_depth_head(payload)
    base.load_state_dict(payload["model"], strict=True)
    base.to(device).eval()
    base.keep_input_size = True
    for p in base.parameters():
        p.requires_grad_(False)
    head = DepthCorrect().to(device)
    head.attach(base)
    opt = torch.optim.AdamW(head.parameters(), lr=float(args.lr))
    dagger = [d.strip() for d in str(args.dagger).split(",") if d.strip()]
    extras = _parse_extra(root, args.extra_pairs) + [(root / d / "pairs.npz", "dflight") for d in dagger]
    z, _, _ = _load_pairs(root / args.pairs_dir / "pairs.npz", extras)
    dropped = _apply_drop(z, root / args.drop_pairs)
    extra_drop = str(args.drop_pairs_extra).strip()
    if extra_drop:
        dropped += _apply_drop(z, root / extra_drop)
    logger.info("dropped %d", dropped)
    if dagger:
        flown = np.asarray(z["kind"]).astype(str) == "dflight"
        held = np.isin(np.asarray(z["route_id"]).astype(str), [r for r in args.dagger_val_routes.split(",") if r])
        split = np.array(z["split"], dtype=np.int16, copy=True)
        split[flown] = np.where(held[flown], 1, 0)
        z["split"] = split
    pools = _ids(z)
    pools["dflight_val"] = _eval_ids(pools["dflight_val"], int(args.dagger_eval))
    if dagger and (not len(pools["dflight"]) or not len(pools["dflight_val"])):
        raise SystemExit("dagger frames missing from the train or the held-out routes")
    logger.info("dagger train %d val %d", len(pools["dflight"]), len(pools["dflight_val"]))
    pools["flight_val"] = _eval_ids(pools["flight_val"], 333)
    pools["replay_val"] = _eval_ids(pools["replay_val"], 240)
    pools["static_val"] = _eval_ids(pools["static_val"], 400)
    logger.info(
        "near %d roof %d blocked %d flight-val %d static-val %d",
        len(pools["near"]), len(pools["roof"]), len(pools["blocked"]),
        len(pools["flight_val"]), len(pools["static_val"]),
    )
    scorer = Scorer(root / args.consequence_ckpt, device)
    _, cands = candidates(20)
    cands = np.asarray(cands)
    rows = [] if dagger else _scene_rows(z)
    from experiments.aerial.rl.brake_consistency import brake_consistency_loss

    def evaluate(step, loss_value):
        head.eval()
        fn = _depth_fn(base, head, device)
        report = _report(base, head, z, pools, device, scorer, fn)
        report["scenes"] = {} if dagger else _scene_rates(fn, z, rows, cands)
        report["segments"] = [] if dagger else _segment_rates(fn, z, pools["flight_val"], cands)
        return report

    history = []
    best = None
    base_report = None
    rng = random.Random(0)
    draws = [pools["blocked"], pools["near"], pools["roof"], pools["other"]]
    if dagger:
        draws += [pools["dflight"]] * int(args.dagger_draws)
    draws = [p for p in draws if len(p)]
    for step in range(0, args.steps + 1):
        if step == 0 or step % int(args.eval_every) == 0:
            report = evaluate(step, None if step == 0 else loss_value)
            if step == 0:
                base_report = report
            safe = _safety_ok(report, base_report) if step else False
            if dagger:
                safe = safe and _dagger_safe(report, base_report)
                gain = _dagger_false(report) <= (1.0 - float(args.dagger_gain)) * _dagger_false(base_report)
                scenes_ok = segs_ok = bool(step) and gain
            else:
                scenes_ok = _scene_ok(report["scenes"]) if step else False
                segs_ok = segments_ok(report["segments"]) if step else False
            row = {
                "step": step,
                "safe": safe,
                "scenes_ok": scenes_ok,
                "segments_ok": segs_ok,
                "flight_false": report["flight"]["brake"]["false_block"],
                "static_miss": report["static"]["brake"]["missed_block"],
                "static_refuse": report["static"]["agree"]["missed_refuse"],
                "scenes": report["scenes"],
                "segments": report["segments"],
            }
            if "dflight" in report:
                d = report["dflight"]
                row["dagger"] = {
                    "false_block": d["brake"]["false_block"], "missed_block": d["brake"]["missed_block"],
                    "false_refuse": d["agree"]["false_refuse"], "missed_refuse": d["agree"]["missed_refuse"],
                }
            history.append(row)
            logger.info("step %d %s", step, json.dumps(row))
            (out / "TRAIN.json").write_text(json.dumps({"history": history, "best": best}, indent=1))
            rank = _dagger_rank if dagger else _rank
            if safe and scenes_ok and segs_ok and (best is None or rank(row) < rank(best)):
                best = row
                torch.save(
                    {"state": {k: v.detach().cpu() for k, v in head.state_dict().items()},
                     "max_log": float(head.max_log), "step": step, "report": row},
                    out / "correct_best.pt",
                )
                logger.info("best step %d rank %.3f", step, rank(row)[0])
            if step == args.steps:
                break
        head.train()
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for pool in draws:
            index = int(rng.choice(pool))
            rgb, gt = _decode(z, [index], HW)
            rgb_t = torch.from_numpy(rgb).to(device)
            gt_t = torch.from_numpy(gt).to(device)
            with torch.no_grad():
                depth, _ = base.predict_from_window(rgb_t.unsqueeze(1))
                neck = head._neck
            corr, _, log_var = head(depth, neck, rgb_t)
            head._neck = None
            loss = beta_nll(corr, gt_t, log_var, beta=float(args.beta))
            loss = loss + float(args.brake_weight) * brake_consistency_loss(corr, gt_t, pull_weight=4.0)
            loss = loss / len(draws)
            loss.backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        loss_value = total
    if best is None:
        logger.info("no step passed safety, scene, and segment gates")
        return 0
    state = torch.load(out / "correct_best.pt", map_location="cpu", weights_only=False)
    head.load_state_dict(state["state"])
    dest = out / "depth_best.pt"
    _assemble(root, root / args.init_ckpt, head, dest, int(state["step"]))
    logger.info("wrote %s", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
