"""Offline capture session for a later 3D Gaussian model of a site.

Each kept view is one front-camera JPEG plus the dog odometry pose from the
same moment. Intrinsics stay empty: this recorder does not invent K or D.
Point the ``record`` command at the local D5 service once the dog is back on
Wi-Fi. ``demo`` and the tests never open the network.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class View:
    t: float
    jpeg: bytes
    position: Tuple[float, float, float]
    orientation: Tuple[float, float, float, float]
    yaw: float
    nano: Optional[int] = None


def yaw_xyzw(orientation: Sequence[float]) -> float:
    x, y, z, w = (float(v) for v in orientation[:4])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def jpeg_size(blob: bytes) -> Optional[Tuple[int, int]]:
    """Return width, height from a baseline or progressive JPEG, if present."""
    if len(blob) < 4 or blob[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 9 < len(blob):
        if blob[i] != 0xFF:
            i += 1
            continue
        marker = blob[i + 1]
        if marker in (0xC0, 0xC1, 0xC2):
            height = int.from_bytes(blob[i + 5 : i + 7], "big")
            width = int.from_bytes(blob[i + 7 : i + 9], "big")
            if width > 0 and height > 0:
                return width, height
            return None
        if marker in (0xD8, 0xD9):
            i += 2
            continue
        if i + 4 > len(blob):
            break
        length = int.from_bytes(blob[i + 2 : i + 4], "big")
        if length < 2:
            break
        i += 2 + length
    return None


def pose_from_state(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Read d5w_localization_data out of a /v1/state document."""
    telemetry = state.get("telemetry") if isinstance(state, dict) else None
    sample = telemetry.get("d5w_localization_data") if isinstance(telemetry, dict) else None
    body = sample.get("json") if isinstance(sample, dict) else None
    if not isinstance(body, dict):
        return None
    position = body.get("position")
    orientation = body.get("orientation")
    if not isinstance(position, list) or len(position) < 3:
        return None
    if not isinstance(orientation, list) or len(orientation) < 4:
        return None
    try:
        pos = (float(position[0]), float(position[1]), float(position[2]))
        quat = tuple(float(v) for v in orientation[:4])
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in pos + quat):
        return None
    nano = body.get("nanoSecond")
    try:
        nano_i = int(nano) if nano is not None else None
    except (TypeError, ValueError):
        nano_i = None
    return {"position": pos, "orientation": quat, "yaw": yaw_xyzw(quat), "nano": nano_i}


def _angle_delta(a: float, b: float) -> float:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def keep_reason(
    previous: Optional[View],
    position: Tuple[float, float, float],
    yaw: float,
    *,
    min_step_m: float,
    min_yaw_rad: float,
) -> str:
    if previous is None:
        return "first"
    step = math.hypot(position[0] - previous.position[0], position[1] - previous.position[1])
    if step >= min_step_m:
        return "step"
    if _angle_delta(yaw, previous.yaw) >= min_yaw_rad:
        return "yaw"
    return ""


class SessionWriter:
    """Write frames/ and poses.jsonl. K and D are stored as null on purpose."""

    def __init__(
        self,
        out_dir: Path,
        *,
        min_step_m: float = 0.12,
        min_yaw_deg: float = 8.0,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.frames = self.out_dir / "frames"
        self.min_step_m = float(min_step_m)
        self.min_yaw_rad = math.radians(float(min_yaw_deg))
        self.kept: List[View] = []
        self.reasons: List[str] = []
        self.dropped = {"empty_image": 0, "no_pose": 0, "too_close": 0}
        self._size: Optional[Tuple[int, int]] = None
        self.frames.mkdir(parents=True, exist_ok=True)

    def consider(self, t: float, jpeg: bytes, state: Dict[str, Any]) -> str:
        if not jpeg:
            self.dropped["empty_image"] += 1
            return ""
        pose = pose_from_state(state)
        if pose is None:
            self.dropped["no_pose"] += 1
            return ""
        reason = keep_reason(
            self.kept[-1] if self.kept else None,
            pose["position"],
            pose["yaw"],
            min_step_m=self.min_step_m,
            min_yaw_rad=self.min_yaw_rad,
        )
        if not reason:
            self.dropped["too_close"] += 1
            return ""
        view = View(
            t=float(t),
            jpeg=jpeg,
            position=pose["position"],
            orientation=pose["orientation"],
            yaw=pose["yaw"],
            nano=pose["nano"],
        )
        index = len(self.kept) + 1
        name = f"{index:06d}.jpg"
        (self.frames / name).write_bytes(jpeg)
        if self._size is None:
            self._size = jpeg_size(jpeg)
        self.kept.append(view)
        self.reasons.append(reason)
        return reason

    def finish(self) -> Dict[str, Any]:
        poses = self.out_dir / "poses.jsonl"
        lines = []
        prev: Optional[View] = None
        for index, view in enumerate(self.kept, start=1):
            step = 0.0 if prev is None else math.hypot(
                view.position[0] - prev.position[0],
                view.position[1] - prev.position[1],
            )
            lines.append(json.dumps({
                "index": index,
                "file": f"frames/{index:06d}.jpg",
                "t": view.t,
                "nanoSecond": view.nano,
                "position": list(view.position),
                "orientation_xyzw": list(view.orientation),
                "yaw": view.yaw,
                "step_m": step,
                "reason": self.reasons[index - 1],
            }, ensure_ascii=False))
            prev = view
        poses.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        summary = review_views(self.kept)
        summary.update({
            "purpose": "site-3dgs",
            "pose_frame": "dog-odometry",
            "pose_source": "d5w_localization_data",
            "image_source": "/snapshot.jpg",
            "camera": {
                "name": "d5-front-fisheye",
                "model": "fisheye",
                "width": None if self._size is None else self._size[0],
                "height": None if self._size is None else self._size[1],
                "K": None,
                "D": None,
                "note": "Intrinsics stay empty until a checkerboard calib is written.",
            },
            "min_step_m": self.min_step_m,
            "min_yaw_deg": math.degrees(self.min_yaw_rad),
            "dropped": dict(self.dropped),
            "reasons": {name: self.reasons.count(name) for name in ("first", "step", "yaw")},
        })
        (self.out_dir / "session.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return summary


def review_views(views: Sequence[View]) -> Dict[str, Any]:
    path = 0.0
    for prev, view in zip(views, views[1:]):
        path += math.hypot(view.position[0] - prev.position[0], view.position[1] - prev.position[1])
    loop = 0.0
    duration = 0.0
    if len(views) >= 2:
        a, b = views[0], views[-1]
        loop = math.hypot(b.position[0] - a.position[0], b.position[1] - a.position[1])
        duration = b.t - a.t
    notes = []
    if len(views) < 20:
        notes.append("short")
    if path < 1.0:
        notes.append("little_motion")
    if path >= 3.0 and loop > 1.5:
        notes.append("open_loop")
    return {
        "n_frames": len(views),
        "path_length_m": path,
        "loop_gap_m": loop,
        "duration_s": duration,
        "notes": notes,
    }


def review_dir(out_dir: Path) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    document = json.loads((out_dir / "session.json").read_text(encoding="utf-8"))
    frames = sorted((out_dir / "frames").glob("*.jpg"))
    pose_lines = [
        json.loads(line)
        for line in (out_dir / "poses.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    missing = [
        row["file"] for row in pose_lines if not (out_dir / row["file"]).is_file()
    ]
    extra = sorted(set(f"frames/{path.name}" for path in frames) - {row["file"] for row in pose_lines})
    document["files_match"] = not missing and not extra and len(frames) == len(pose_lines)
    document["missing_files"] = missing
    document["extra_files"] = extra
    return document


def _state_at(position: Sequence[float], yaw: float, nano: int = 0) -> Dict[str, Any]:
    half = yaw * 0.5
    return {
        "telemetry": {
            "d5w_localization_data": {
                "json": {
                    "position": [float(v) for v in position],
                    "orientation": [0.0, 0.0, math.sin(half), math.cos(half)],
                    "nanoSecond": nano,
                }
            }
        }
    }


def write_demo(out_dir: Path, jpeg: bytes) -> Dict[str, Any]:
    """A closed 2 m square, one view every 0.2 m, plus a yaw sweep at the end."""
    writer = SessionWriter(out_dir, min_step_m=0.12, min_yaw_deg=8.0)
    t = 0.0
    corners = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0), (0.0, 0.0)]
    for start, end in zip(corners, corners[1:]):
        for step in range(0, 11):
            blend = step / 10.0
            x = start[0] + (end[0] - start[0]) * blend
            y = start[1] + (end[1] - start[1]) * blend
            yaw = math.atan2(end[1] - start[1], end[0] - start[0])
            writer.consider(t, jpeg, _state_at((x, y, -0.27), yaw, nano=int(t * 1e9)))
            t += 0.4
    for turn in range(0, 9):
        writer.consider(t, jpeg, _state_at((0.0, 0.0, -0.27), turn * math.radians(10), nano=int(t * 1e9)))
        t += 0.3
    return writer.finish()


def _fetch(url: str, timeout: float) -> bytes:
    request = urllib.request.Request(url)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def record_http(
    out_dir: Path,
    base: str,
    seconds: float,
    *,
    poll_s: float = 0.2,
    min_step_m: float = 0.12,
    min_yaw_deg: float = 8.0,
    timeout: float = 2.0,
) -> Dict[str, Any]:
    """Poll the local D5 service. Does nothing until ``record`` is invoked."""
    writer = SessionWriter(out_dir, min_step_m=min_step_m, min_yaw_deg=min_yaw_deg)
    root = base.rstrip("/")
    deadline = time.time() + float(seconds)
    try:
        while time.time() < deadline:
            now = time.time()
            try:
                jpeg = _fetch(root + "/snapshot.jpg", timeout)
            except (urllib.error.URLError, TimeoutError, OSError):
                jpeg = b""
            try:
                state = json.loads(_fetch(root + "/v1/state", timeout).decode("utf-8"))
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
                state = {}
            writer.consider(now, jpeg, state if isinstance(state, dict) else {})
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            time.sleep(min(poll_s, remaining))
    finally:
        writer.finish()
    return review_dir(out_dir)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare a D5 site capture for later 3D Gaussian training")
    sub = parser.add_subparsers(dest="cmd", required=True)
    demo = sub.add_parser("demo", help="write a synthetic closed-loop session, no network")
    demo.add_argument("--out", required=True)
    rec = sub.add_parser("record", help="poll the local D5 service once the dog is connected")
    rec.add_argument("--out", required=True)
    rec.add_argument("--base", default="http://127.0.0.1:8111")
    rec.add_argument("--seconds", type=float, required=True)
    rec.add_argument("--poll", type=float, default=0.2)
    rec.add_argument("--min-step-m", type=float, default=0.12)
    rec.add_argument("--min-yaw-deg", type=float, default=8.0)
    rev = sub.add_parser("review", help="check frames and poses in an existing session")
    rev.add_argument("session")
    args = parser.parse_args(argv)
    if args.cmd == "demo":
        summary = write_demo(Path(args.out), _TINY_JPEG)
    elif args.cmd == "record":
        try:
            summary = record_http(
                Path(args.out),
                args.base,
                args.seconds,
                poll_s=args.poll,
                min_step_m=args.min_step_m,
                min_yaw_deg=args.min_yaw_deg,
            )
        except KeyboardInterrupt:
            summary = review_dir(Path(args.out))
    else:
        summary = review_dir(Path(args.session))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


# 1x1 baseline JPEG. Used only by the offline demo.
_TINY_JPEG = bytes.fromhex(
    "ffd8ffe000104a46494600010100000100010000"
    "ffdb004300080606070605080707070909080a0c140d0c0b0b0c1912130f141d1a1f1e1d1a1c1c"
    "20242e2720222c231c1c2837292c30313434341f27393d38323c2e333432"
    "ffc0000b080001000101011100"
    "ffc4001f0000010501010101010100000000000000000102030405060708090a0b"
    "ffc400b5100002010303020403050504040000017d010203000411051221314106135161072271"
    "14328191a1082342b1c11552d1f02433627282090a161718191a25262728292a3435363738393a"
    "434445464748494a535455565758595a636465666768696a737475767778797a83848586878889"
    "8a92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3"
    "d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1f2f3f4f5f6f7f8f9fa"
    "ffda00080001003f00fbffd9"
)


if __name__ == "__main__":
    raise SystemExit(main())
