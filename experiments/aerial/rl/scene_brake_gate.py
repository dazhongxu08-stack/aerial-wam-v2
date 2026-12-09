#!/usr/bin/env python3
"""Scene brake gates for one Town13 depth head. Scoring only; this does not fly.

False brakes are decided per scene on the validation frames and per contiguous
flight segment. The holdout aggregate is reported and is not itself a gate.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.aerial.rl.consequence_agreement import BRAKE_SPEEDS, brake_ok, candidates
from experiments.aerial.rl.finetune_town13_depth import BINS, HW, _decode, _window

LONG = "experiments/aerial/rl/artifacts/depth_ckpt_town13_672long_20261203/depth_best.pt"
FALSE_MAX = {"roof": 0.15, "open": 0.10, "far": 0.10, "mid": 0.10, "dark": 0.15}
HOLD_FALSE_MAX = 0.15
WINDOW_MIN = {"open": 0.85, "far": 0.85, "mid": 0.85}
SEGMENT_FALSE_MAX = 0.15
SEGMENT_MIN_N = 8
FLIGHT_PAIRS = "artifacts/town13_depth_audit_20261205/train_blocked/pairs.npz"


def flight_segments(ids, gap: int = 3) -> list:
    """Contiguous id runs. The flight-val set is a handful of these runs."""
    ordered = sorted(int(i) for i in ids)
    if not ordered:
        return []
    spans = []
    start = prev = ordered[0]
    for i in ordered[1:]:
        if i - prev > gap:
            spans.append((start, prev))
            start = i
        prev = i
    spans.append((start, prev))
    return spans


def segments_ok(rows, limit: float = SEGMENT_FALSE_MAX, min_n: int = SEGMENT_MIN_N) -> bool:
    """Each flight segment long enough to score stays under the false-brake bar."""
    scored = [r for r in rows if r["n"] >= min_n]
    if not scored:
        return False
    return all(r["false25"] <= limit for r in scored)


def false_near_plane(plane_frac: float, gt_med: float, head_ratio: float) -> bool:
    """A full-frame near plane the long head reads as far: the glass-label pattern.

    A real wall the head also reads as near stays in the set. The head distance
    is ``gt_med * head_ratio``.
    """
    return plane_frac >= 0.9 and gt_med < 2.5 and gt_med * head_ratio >= 12.0


def _cache(path: Path):
    z = np.load(path)
    n = len(z["jpeg_offsets"]) - 1
    return {
        "jpeg": np.asarray(z["jpeg"]),
        "jpeg_offsets": np.asarray(z["jpeg_offsets"]),
        "depth": np.asarray(z["depth"]),
        "route_id": np.asarray(z["route_id"]) if "route_id" in z.files else np.asarray(["?"] * n),
        "kind": np.asarray(z["kind"]).astype(str) if "kind" in z.files else None,
        "split": np.asarray(z["split"]) if "split" in z.files else None,
        "n": n,
    }


def _feats(rgb, gt):
    h = gt.shape[0]
    rs, cs = _window(gt.shape)
    win = gt[rs, cs]
    fin = np.isfinite(win) & (win > 0.3)
    wmin = float(win[fin].min()) if fin.any() else 1e9
    a = rgb.astype(np.int16)
    sky = (a[..., 2] > a[..., 0] + 25) & (a[..., 2] > 150)
    sky_frac = float(sky.mean())
    sky_near = float((np.isfinite(gt[sky]) & (gt[sky] < 60)).mean()) if sky_frac > 0.02 else 0.0
    close_frac = float(((win < 12) & fin).sum() / max(int(fin.sum()), 1))

    def med(x):
        m = np.isfinite(x) & (x > 0.3)
        return float(np.median(x[m])) if m.any() else 1e9

    top, bot = med(gt[: h // 4]), med(gt[3 * h // 4 :])
    lum = rgb[rs, cs].astype(np.float32).mean(-1)
    band = fin & (win >= 15) & (win < 70)
    dark = float(np.median(lum[band])) if float(band.mean()) > 0.2 else 255.0
    return wmin, sky_frac, sky_near, close_frac, top, bot, dark, float(band.mean())


def _scene(feat) -> str:
    wmin, sky_frac, sky_near, close_frac, top, bot, dark, band = feat
    if sky_frac > 0.05 and sky_near > 0.8:
        return "inside"
    if wmin < 12 and close_frac > 0.15:
        return "close"
    if bot < 25 and top > 80 and 8 <= wmin <= 45:
        return "roof"
    if band > 0.25 and dark < 80 and wmin >= 12:
        return "dark"
    if sky_frac > 0.12 and wmin >= 30:
        return "open"
    if wmin >= 40:
        return "far"
    return "mid"


def _frames(root: Path):
    specs = [
        (root / "artifacts/town13_depth_audit_20261204/holdout_blocked_diag/pairs.npz", "holdout", None),
        (root / "artifacts/town13_depth_mix_fix_20261202/pairs.npz", "val", ("near", "open")),
        (root / "artifacts/town13_depth_roof_20261207/pairs.npz", "roof", None),
        (root / "artifacts/town13_depth_roof10_20261207/pairs.npz", "roof10", None),
    ]
    rows = []
    for path, src, kinds in specs:
        if not path.is_file():
            continue
        z = _cache(path)
        for i in range(z["n"]):
            if src != "holdout" and z["split"] is not None and int(z["split"][i]) != 1:
                continue
            if kinds is not None and str(z["kind"][i]) not in kinds:
                continue
            rgb, gt = _decode(z, [i], HW)
            feat = _feats(rgb[0], gt[0])
            rows.append({
                "src": src,
                "scene": _scene(feat),
                "rgb": rgb,
                "gt": gt[0],
            })
    return rows


def _load(path: Path, device: str):
    import torch
    from experiments.aerial.rl.dynamics_torch import build_depth_head
    from experiments.aerial.rl.finetune_town13_depth import _forward

    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = build_depth_head(payload)
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval()
    model.keep_input_size = True

    def fn(rgb):
        with torch.no_grad():
            return _forward(model, torch.from_numpy(rgb).to(device)).float().cpu().numpy()

    return fn


def _score(fn, rows, cands):
    by = defaultdict(list)
    bins = {f"{lo:.0f}-{hi:.0f}": [] for lo, hi in BINS}
    hold_false = {s: 0 for s in range(len(BRAKE_SPEEDS))}
    hold_n = 0
    for r in rows:
        pred = np.asarray(fn(r["rgb"]), np.float32)[0]
        g = r["gt"]
        if r["scene"] == "inside":
            continue
        ho = np.stack([brake_ok(pred, cands, s) for s in BRAKE_SPEEDS])
        co = np.stack([brake_ok(g, cands, s) for s in BRAKE_SPEEDS])
        rs, cs = _window(g.shape)
        gw, pw = g[rs, cs], pred[rs, cs]
        fin = np.isfinite(gw) & (gw > 0.3) & np.isfinite(pw) & (pw > 0.05)
        ratio = float(np.median(pw[fin] / gw[fin])) if fin.any() else None
        flat_g = g.reshape(-1)
        flat_p = pred.reshape(-1)
        take = np.isfinite(flat_g) & (flat_p > 0.05)
        pick = np.flatnonzero(take)
        if len(pick) > 4000:
            pick = pick[:: max(1, len(pick) // 4000)]
        for lo, hi in BINS:
            sel = pick[(flat_g[pick] >= lo) & (flat_g[pick] < hi)]
            if len(sel):
                bins[f"{lo:.0f}-{hi:.0f}"].append(flat_p[sel] / flat_g[sel])
        rec = {
            "src": r["src"],
            "false": [bool(co[s].any() and not ho[s].any()) for s in range(len(BRAKE_SPEEDS))],
            "miss": [bool((not co[s].any()) and ho[s].any()) for s in range(len(BRAKE_SPEEDS))],
            "ratio": ratio,
        }
        by[r["scene"]].append(rec)
        if r["src"] == "holdout":
            hold_n += 1
            for s in range(len(BRAKE_SPEEDS)):
                hold_false[s] += int(rec["false"][s])
    return by, bins, hold_false, hold_n


def _flight_segment_rates(fn, path: Path, cands) -> list:
    """False-brake rate of each contiguous validation run in the flight pairs."""
    if not path.is_file():
        return []
    z = _cache(path)
    ids = [i for i in range(z["n"]) if z["split"] is None or int(z["split"][i]) == 1]
    flags = {}
    for i in ids:
        rgb, gt = _decode(z, [i], HW)
        pred = np.asarray(fn(rgb), np.float32)[0]
        head = brake_ok(pred, cands, BRAKE_SPEEDS[0])
        cam = brake_ok(gt[0], cands, BRAKE_SPEEDS[0])
        flags[i] = bool(cam.any() and not head.any())
    rows = []
    for start, end in flight_segments(ids):
        members = [i for i in ids if start <= i <= end]
        rows.append({
            "start": start,
            "end": end,
            "n": len(members),
            "false25": round(sum(flags[i] for i in members) / len(members), 3),
        })
    return rows


def _rate(rows, field, speed):
    if not rows:
        return None
    return sum(1 for r in rows if r[field][speed]) / len(rows)


def _med(rows):
    vals = [r["ratio"] for r in rows if r["ratio"] is not None]
    return None if not vals else float(np.median(vals))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--long", default=LONG)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="/tmp/scene_brake_gate.json")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    rows = _frames(root)
    print(f"frames {len(rows)}", flush=True)
    _, cands = candidates(20)
    cands = np.asarray(cands)
    reports = {}
    segments = []
    for key, path in (("long", root / args.long), ("cand", root / args.ckpt)):
        print(f"scoring {key}", flush=True)
        fn = _load(path, args.device)
        reports[key] = _score(fn, rows, cands)
        if key == "cand":
            segments = _flight_segment_rates(fn, root / FLIGHT_PAIRS, cands)
        del fn
    scenes = sorted(set(reports["long"][0]) | set(reports["cand"][0]))
    table = {}
    fails = []
    for sc in scenes:
        lr, cr = reports["long"][0].get(sc, []), reports["cand"][0].get(sc, [])
        row = {
            "n": len(cr),
            "long_false25": _rate(lr, "false", 0),
            "cand_false25": _rate(cr, "false", 0),
            "long_miss25": _rate(lr, "miss", 0),
            "cand_miss25": _rate(cr, "miss", 0),
            "long_false12": _rate(lr, "false", 1),
            "cand_false12": _rate(cr, "false", 1),
            "long_miss12": _rate(lr, "miss", 1),
            "cand_miss12": _rate(cr, "miss", 1),
            "long_ratio": _med(lr),
            "cand_ratio": _med(cr),
        }
        table[sc] = {k: (None if v is None else round(float(v), 3)) for k, v in row.items()}
        print(sc, json.dumps(table[sc]), flush=True)
        if sc in FALSE_MAX:
            got = row["cand_false25"]
            if got is None or got > FALSE_MAX[sc]:
                fails.append(f"{sc} false25 {got} > {FALSE_MAX[sc]}")
        if sc == "close":
            for speed, name in ((0, "25"), (1, "12")):
                a, b = row[f"cand_miss{name}"], row[f"long_miss{name}"]
                if a is None or b is None or a > b + 1e-9:
                    fails.append(f"close miss{name} {a} > long {b}")
            ratio = row["cand_ratio"]
            if ratio is None or not (0.95 <= ratio <= 1.05):
                fails.append(f"close window ratio {ratio}")
        if sc in WINDOW_MIN:
            ratio = row["cand_ratio"]
            if ratio is None or ratio < WINDOW_MIN[sc]:
                fails.append(f"{sc} window ratio {ratio} < {WINDOW_MIN[sc]}")
    bins = {}
    for name in reports["cand"][1]:
        parts = reports["cand"][1][name]
        ratio = None if not parts else float(np.median(np.concatenate(parts)))
        bins[name] = None if ratio is None else round(ratio, 3)
        if ratio is None or not (0.8 <= ratio <= 1.25):
            fails.append(f"bin {name} ratio {ratio}")
    hold_n = reports["cand"][3]
    hold = None if hold_n == 0 else reports["cand"][2][0] / hold_n
    if not segments:
        fails.append("flight segments missing")
    elif not segments_ok(segments):
        bad = [s for s in segments if s["n"] >= SEGMENT_MIN_N and s["false25"] > SEGMENT_FALSE_MAX]
        fails.append(f"flight segments {bad}")
    # Missed brakes on the whole scored set, both speeds, must not rise.
    for speed, name in ((0, "25"), (1, "12")):
        def overall(key, speed=speed):
            rows_ = [r for sc in reports[key][0].values() for r in sc]
            return _rate(rows_, "miss", speed)
        a, b = overall("cand"), overall("long")
        if a is None or b is None or a > b + 1e-9:
            fails.append(f"overall miss{name} {a} > long {b}")
    doc = {
        "ckpt": str(args.ckpt),
        "scenes": table,
        "bins": bins,
        "holdout_false25": None if hold is None else round(float(hold), 3),
        "holdout_n": hold_n,
        "holdout_over_aggregate_bar": bool(hold is not None and hold > HOLD_FALSE_MAX),
        "segments": segments,
        "fails": fails,
        "passed": not fails,
    }
    Path(args.out).write_text(json.dumps(doc, indent=1))
    print(json.dumps({"passed": doc["passed"], "fails": fails, "bins": bins,
                      "holdout_false25": doc["holdout_false25"]}), flush=True)
    return 0 if not fails else 2


if __name__ == "__main__":
    raise SystemExit(main())
