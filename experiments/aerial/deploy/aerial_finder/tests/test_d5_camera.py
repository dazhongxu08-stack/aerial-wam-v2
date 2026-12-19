"""D5 front-camera port: raw until K and D are tuned, then a 90° pinhole."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pytest

from aerial_finder.backends.d5_camera import D5CameraBackend, D5FrontCamera, default_calib_path
from aerial_finder.iface.gateway import serve
from aerial_finder.iface.ports import Facade

ROOT = Path(__file__).resolve().parents[1]
K = [[500.0, 0.0, 640.0], [0.0, 500.0, 433.0], [0.0, 0.0, 1.0]]
D = [0.0, 0.0, 0.0, 0.0]


def _frame(_url: str) -> np.ndarray:
    return np.full((866, 1280, 3), 128, np.uint8)


def _cam(tmp_path: Path) -> D5FrontCamera:
    dest = tmp_path / "d5_front_camera.json"
    data = json.loads(default_calib_path().read_text(encoding="utf-8"))
    data["K"] = None
    data["D"] = None
    data["metric_scale"] = None
    data["tuned"] = False
    dest.write_text(json.dumps(data), encoding="utf-8")
    return D5FrontCamera(str(dest), reader=_frame)


def test_shipped_calib_has_intrinsics_without_metric_scale():
    data = json.loads(default_calib_path().read_text(encoding="utf-8"))
    assert data["url"] == "rtsp://10.254.254.1:8554/camera"
    assert data["width"] == 1280 and data["height"] == 866
    assert data["hfov_deg"] == 90.0 and data["out_size"] == 640
    assert data["K"] is not None and data["D"] is not None
    assert data["metric_scale"] is None


def test_untuned_grab_stays_raw(tmp_path: Path):
    cam = _cam(tmp_path)
    assert cam.status().image_ready is False
    assert cam.status().depth_ready is False
    grab = cam.grab(str(tmp_path / "frames"))
    assert grab.ok and grab.kind == "raw"
    assert grab.width == 1280 and grab.height == 866 and grab.size_match
    assert grab.model_width == 0 and grab.path.endswith("_raw.jpg")
    assert Path(grab.path).is_file()


def test_observe_is_closed_until_tune(tmp_path: Path):
    called = {"n": 0}

    def reader(_url: str) -> np.ndarray:
        called["n"] += 1
        return _frame(_url)

    backend = D5CameraBackend(calib=str(_cam(tmp_path).path), reader=reader)
    assert called["n"] == 0
    with pytest.raises(RuntimeError, match="fisheye calib"):
        backend.observe()
    assert called["n"] == 0
    with pytest.raises(RuntimeError, match="motion"):
        backend.step(np.zeros(4))


def test_tune_opens_the_90_degree_frame(tmp_path: Path):
    cam = _cam(tmp_path)
    before = cam.path.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="together"):
        cam.tune({"K": K})
    assert cam.path.read_text(encoding="utf-8") == before

    st = cam.tune({"K": K, "D": D})
    assert st.image_ready and st.fx == pytest.approx(320.0)
    assert st.depth_ready is False
    grab = cam.grab()
    assert grab.kind == "pinhole"
    assert (grab.model_width, grab.model_height) == (640, 640)
    assert grab.valid_frac is not None and grab.valid_frac > 0.5

    cam.tune({"metric_scale": 0.4})
    assert cam.depth_ready and cam.metric_scale == pytest.approx(0.4)
    with pytest.raises(ValueError, match="positive"):
        cam.tune({"metric_scale": 0})
    assert cam.metric_scale == pytest.approx(0.4)

    backend = D5CameraBackend(calib=str(cam.path), reader=_frame)
    frame, state = backend.observe()
    assert frame.rgb.shape == (640, 640, 3)
    assert frame.valid is not None and frame.valid.shape == (640, 640)
    assert frame.rgb_intr.fx == pytest.approx(320.0)
    assert state.pos[2] == pytest.approx(0.4)


def test_camera_http_tune_and_grab(tmp_path: Path):
    cam = _cam(tmp_path)

    class Parser:
        def parse(self, req):
            raise AssertionError(req)

    facade = Facade(Parser(), camera=cam)
    httpd = serve(facade, "127.0.0.1", 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        with urlopen(base + "/v1/camera/status", timeout=2) as resp:
            status = json.loads(resp.read().decode())
        assert status["image_ready"] is False
        body = json.dumps({"K": K, "D": D, "metric_scale": 0.5}).encode()
        req = Request(base + "/v1/camera/tune", data=body, headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=2) as resp:
            tuned = json.loads(resp.read().decode())
        assert tuned["depth_ready"] is True
        grab_body = json.dumps({"save_dir": str(tmp_path / "http")}).encode()
        req = Request(base + "/v1/camera/grab", data=grab_body, headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=2) as resp:
            grab = json.loads(resp.read().decode())
        assert grab["kind"] == "pinhole" and grab["model_width"] == 640
        assert Path(grab["path"]).is_file()
    finally:
        httpd.shutdown()
        httpd.server_close()
