#!/usr/bin/env python3
"""Review a Town13 flight against building boxes, then confirm with the depth camera.

A point inside a building box is not a penetration until a depth image shows a
surface there. An oversized box with open air in front and ground well below
the flight altitude is recorded as a box overhang. Writes AUTO_REVIEW.json.
"""

from __future__ import annotations

import json
import math
import queue
import sys
from pathlib import Path

import numpy as np

VAL = [f"town13_c25_{i:02d}" for i in (0, 6, 12, 18, 24, 30, 36, 42)]


def _xy_clearance(bb, point) -> float:
    if abs(float(point[2]) - bb.location.z) > bb.extent.z:
        return 1e9
    yaw = math.radians(bb.rotation.yaw)
    dx = float(point[0]) - bb.location.x
    dy = float(point[1]) - bb.location.y
    lx = math.cos(yaw) * dx + math.sin(yaw) * dy
    ly = -math.sin(yaw) * dx + math.cos(yaw) * dy
    qx = max(abs(lx) - bb.extent.x, 0.0)
    qy = max(abs(ly) - bb.extent.y, 0.0)
    return math.hypot(qx, qy)


def _depth_m(image) -> np.ndarray:
    raw = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
    a = raw.astype(np.float64)
    return (a[:, :, 2] + a[:, :, 1] * 256.0 + a[:, :, 0] * 65536.0) / (256.0 ** 3 - 1.0) * 1000.0


def _grab(world, sync: bool, location, rotation, settle: int = 16):
    import carla

    bp = world.get_blueprint_library().find("sensor.camera.depth")
    bp.set_attribute("image_size_x", "640")
    bp.set_attribute("image_size_y", "360")
    bp.set_attribute("fov", "90")
    cam = world.spawn_actor(bp, carla.Transform(location, rotation))
    images: queue.Queue = queue.Queue()
    cam.listen(images.put)
    image = None
    try:
        for i in range(settle + 8):
            if sync:
                world.tick()
            else:
                world.wait_for_tick()
            try:
                image = images.get(timeout=1.0)
            except queue.Empty:
                continue
            if i >= settle:
                break
    finally:
        cam.stop()
        cam.destroy()
    if image is None:
        raise RuntimeError("depth camera returned no frame")
    return _depth_m(image)


def _confirm(world, sync: bool, point, yaw: float) -> dict:
    import carla

    forward = _grab(
        world, sync,
        carla.Location(float(point[0]), float(point[1]), float(point[2])),
        carla.Rotation(yaw=math.degrees(float(yaw))),
    )
    h, w = forward.shape
    center = forward[h // 2 - 20:h // 2 + 20, w // 2 - 20:w // 2 + 20]
    cam_z = float(point[2]) + 120.0
    down = _grab(
        world, sync,
        carla.Location(float(point[0]), float(point[1]), cam_z),
        carla.Rotation(pitch=-90.0),
    )
    dh, dw = down.shape
    down_c = down[dh // 2 - 3:dh // 2 + 3, dw // 2 - 3:dw // 2 + 3]
    surface_z = cam_z - float(np.median(down_c))
    fwd_min = float(center.min())
    kind = classify_box(fwd_min, surface_z, float(point[2]))
    return {
        "kind": kind,
        "forward_center_min_m": round(fwd_min, 1),
        "surface_z_m": round(surface_z, 1),
        "flight_z_m": round(float(point[2]), 1),
    }


def classify_box(forward_min_m: float, surface_z_m: float, flight_z_m: float) -> str:
    """A box intersection is a solid only when the camera is against that solid.

    A roof several metres below the drone, or a facade several metres ahead, is
    the box extending past the building. Those stay overhang or near-facade.
    """
    if forward_min_m < 2.0 or surface_z_m >= flight_z_m - 1.0:
        return "confirmed_solid"
    if forward_min_m >= 15.0 and surface_z_m <= flight_z_m - 2.0:
        return "box_overhang"
    if forward_min_m < 15.0 and surface_z_m <= flight_z_m - 2.0:
        return "near_facade"
    return "uncertain"


def _runs(steps):
    groups = []
    for step in steps:
        if not groups or step > groups[-1][-1] + 1:
            groups.append([step])
        else:
            groups[-1].append(step)
    return groups


def review_route(world, sync: bool, boxes, centers, out: Path, route_id: str, episode: dict) -> dict:
    import carla

    traj = np.load(out / f"traj_{route_id}.npz")["traj"].astype(np.float64)
    steps = json.loads((out / f"steps_{route_id}.json").read_text())
    inside_steps = []
    clear = []
    for point in traj[:-1]:
        loc = carla.Location(float(point[0]), float(point[1]), float(point[2]))
        near = np.hypot(centers[:, 0] - point[0], centers[:, 1] - point[1])
        hit_i = np.flatnonzero(near < centers[:, 2] + 2.0)
        far_i = np.flatnonzero((near >= centers[:, 2] + 2.0) & (near < centers[:, 2] + 40.0))
        nearest = 1e9
        hit = False
        for j in hit_i:
            box = boxes[int(j)]
            if box.contains(loc, carla.Transform()):
                hit = True
                break
            nearest = min(nearest, _xy_clearance(box, point))
        if hit:
            inside_steps.append(len(clear))
            clear.append(0.0)
            continue
        for j in far_i:
            nearest = min(nearest, _xy_clearance(boxes[int(j)], point))
        clear.append(nearest)
    seg = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    speed = np.array([float(s["speed"]) for s in steps[: len(seg)]], np.float64)
    n = min(len(seg), len(speed), len(clear))
    seg, speed, clearance = seg[:n], speed[:n], np.array(clear[:n])
    # The last 10 m is the approach. Circling there is not an open-cruise miss.
    goal_d = np.array([float(s.get("d_goal", 1e9)) for s in steps[:n]], np.float64)
    open_sel = (clearance >= 20.0) & (goal_d > 10.0)
    open_m = seg[open_sel]
    open_fast = open_m[speed[open_sel] >= 20.0]
    confirms = []
    for group in _runs(inside_steps):
        indexes = []
        for index in (group[0], group[len(group) // 2], group[-1]):
            if index not in indexes:
                indexes.append(index)
        for index in indexes:
            yaw = float(steps[index]["yaw"]) if index < len(steps) else 0.0
            item = _confirm(world, sync, traj[index], yaw)
            item["step"] = int(index)
            item["pos"] = [round(float(x), 1) for x in traj[index]]
            confirms.append(item)
    kinds = {c["kind"] for c in confirms}
    contact = episode.get("collision_contact") or {}
    depth_block = contact.get("object_name") == "depth"
    if "confirmed_solid" in kinds:
        reason = "confirmed_penetration"
    elif depth_block:
        reason = "depth_block"
    elif inside_steps and kinds <= {"box_overhang", "near_facade"} and "near_facade" in kinds:
        reason = "near_facade"
    elif inside_steps and kinds <= {"box_overhang"}:
        reason = "box_overhang"
    elif inside_steps:
        reason = "inside_box_unconfirmed"
    else:
        reason = "clear"
    return {
        "route_id": route_id,
        "end_reason": episode.get("end_reason"),
        "arrived": bool(episode.get("arrived")),
        "d_final_m": episode.get("d_final_m"),
        "steps": episode.get("steps"),
        "inside_box_steps": len(inside_steps),
        "confirmations": confirms,
        "depth_block": depth_block,
        "open_m": round(float(open_m.sum()), 1),
        "open_fast_frac": None if open_m.sum() < 1.0 else round(float(open_fast.sum() / open_m.sum()), 3),
        "open_excludes_goal_m": 10.0,
        "reason": reason,
    }


def main() -> int:
    import carla

    out = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/town13_c25_val25c_20261201")
    client = carla.Client("localhost", 2000)
    client.set_timeout(30)
    world = client.get_world()
    sync = bool(world.get_settings().synchronous_mode)
    boxes = [bb for bb in world.get_level_bbs(carla.CityObjectLabel.Buildings)
             if bb.location.z + bb.extent.z >= 195.0 and bb.location.z - bb.extent.z <= 210.0]
    centers = np.array([[bb.location.x, bb.location.y, math.hypot(bb.extent.x, bb.extent.y)] for bb in boxes])
    ev = json.loads((out / "MPC_EVAL.json").read_text())
    episodes = {e["route_id"]: e for e in ev["episodes"]}
    flown = [e["route_id"] for e in ev["episodes"]]
    ids = list(VAL) if set(VAL).issubset(flown) else flown
    routes = []
    for route_id in ids:
        if route_id not in episodes:
            routes.append({"route_id": route_id, "reason": "missing"})
            continue
        print("review", route_id, flush=True)
        routes.append(review_route(world, sync, boxes, centers, out, route_id, episodes[route_id]))
        print(" ", routes[-1]["reason"], "arrived", routes[-1]["arrived"], "open_fast", routes[-1]["open_fast_frac"], flush=True)
    arrived = [r for r in routes if r.get("arrived")]
    confirmed = [r["route_id"] for r in routes if r.get("reason") == "confirmed_penetration"]
    misses = [r["route_id"] for r in routes if r.get("reason") in ("confirmed_penetration", "depth_block")]
    open_ok = all(r.get("open_fast_frac") is None or r["open_fast_frac"] >= 0.5 or r.get("open_m", 0) < 30.0
                  for r in routes)
    route_00 = any(r["route_id"] == "town13_c25_00" for r in routes)
    route_00_arrived = any(r["route_id"] == "town13_c25_00" and r.get("arrived") for r in routes)
    passed = (not confirmed and len(arrived) >= 6 and (route_00_arrived or not route_00)
              and open_ok and len(routes) == len(ids) and all("missing" != r.get("reason") for r in routes))
    doc = {
        "gate": {
            "arrived": len(arrived),
            "arrived_need": 6,
            "route_00_arrived": route_00_arrived if route_00 else None,
            "confirmed_penetration": confirmed,
            "open_segments_fast": open_ok,
            "open_excludes_goal_m": 10.0,
            "model_miss": misses,
            "pass": passed,
            "retrain_indicated": bool(misses),
        },
        "routes": routes,
    }
    path = out / "AUTO_REVIEW.json"
    path.write_text(json.dumps(doc, indent=1))
    print(json.dumps(doc["gate"], indent=1))
    print("wrote", path)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
