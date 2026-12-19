"""Offline D5 capture sessions. No network and no invented camera calib."""

import json
import math
from pathlib import Path

from aerial_finder.d5_capture import (
    SessionWriter,
    jpeg_size,
    pose_from_state,
    review_dir,
    write_demo,
    _TINY_JPEG,
)


def _state(x, y, yaw, z=-0.27):
    half = yaw * 0.5
    return {
        "telemetry": {
            "d5w_localization_data": {
                "json": {
                    "position": [x, y, z],
                    "orientation": [0.0, 0.0, math.sin(half), math.cos(half)],
                    "nanoSecond": 10,
                }
            }
        }
    }


def test_pose_requires_position_and_quaternion():
    pose = pose_from_state(_state(1.0, 2.0, 0.0))
    assert pose["position"] == (1.0, 2.0, -0.27)
    assert pose["yaw"] == 0.0
    assert pose_from_state({"telemetry": {}}) is None
    assert pose_from_state({"telemetry": {"d5w_localization_data": {"json": {"position": [0, 0, 0]}}}}) is None


def test_writer_keeps_steps_and_yaws_and_leaves_intrinsics_empty(tmp_path: Path):
    writer = SessionWriter(tmp_path, min_step_m=0.12, min_yaw_deg=8.0)
    assert writer.consider(0.0, b"", _state(0, 0, 0)) == ""
    assert writer.consider(0.1, _TINY_JPEG, {"telemetry": {}}) == ""
    assert writer.consider(1.0, _TINY_JPEG, _state(0, 0, 0)) == "first"
    assert writer.consider(1.2, _TINY_JPEG, _state(0.05, 0, 0)) == ""
    assert writer.consider(1.4, _TINY_JPEG, _state(0.20, 0, 0)) == "step"
    assert writer.consider(1.6, _TINY_JPEG, _state(0.20, 0, math.radians(3))) == ""
    assert writer.consider(1.8, _TINY_JPEG, _state(0.20, 0, math.radians(12))) == "yaw"
    summary = writer.finish()
    assert summary["n_frames"] == 3
    assert summary["camera"]["K"] is None
    assert summary["camera"]["D"] is None
    assert summary["camera"]["model"] == "fisheye"
    assert summary["camera"]["width"] == 1
    assert summary["camera"]["height"] == 1
    assert summary["dropped"] == {"empty_image": 1, "no_pose": 1, "too_close": 2}
    assert jpeg_size(_TINY_JPEG) == (1, 1)
    saved = json.loads((tmp_path / "session.json").read_text(encoding="utf-8"))
    assert saved["pose_frame"] == "dog-odometry"
    poses = [json.loads(line) for line in (tmp_path / "poses.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["reason"] for row in poses] == ["first", "step", "yaw"]
    assert (tmp_path / "frames" / "000001.jpg").read_bytes() == _TINY_JPEG
    checked = review_dir(tmp_path)
    assert checked["files_match"] is True
    assert checked["notes"] == ["short", "little_motion"]


def test_demo_closes_the_loop(tmp_path: Path):
    summary = write_demo(tmp_path, _TINY_JPEG)
    assert summary["n_frames"] >= 20
    assert summary["path_length_m"] == 8.0 or abs(summary["path_length_m"] - 8.0) < 1e-6
    assert summary["loop_gap_m"] < 1e-6
    assert "open_loop" not in summary["notes"]
    assert "little_motion" not in summary["notes"]
    assert review_dir(tmp_path)["files_match"] is True
