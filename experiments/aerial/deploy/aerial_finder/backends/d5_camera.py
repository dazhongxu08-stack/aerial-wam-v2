"""D5 front camera: RTSP fisheye in, 90° pinhole out once a calib is tuned.

The shipped calib has no K, D, or metric scale. ``grab`` still returns the raw
frame. ``model_bgr`` and ``D5CameraBackend.observe`` stay closed until tune
writes a Kannala-Brandt model. Motion is not part of this interface.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..fisheye import FisheyeRectifier
from ..geo import GeoRef
from ..iface.schema import CameraGrab, CameraStatus
from ..types import Frame, Intrinsics, VehicleState

DEFAULTS: Dict[str, Any] = {
    "url": "rtsp://10.254.254.1:8554/camera",
    "width": 1280,
    "height": 866,
    "K": None,
    "D": None,
    "hfov_deg": 90.0,
    "out_size": 640,
    "metric_scale": None,
    "invalid_m": 30.0,
    "cam_height_m": 0.4,
    "note": "K, D and metric_scale are empty until tune.",
}
_PATCH_KEYS = {"url", "width", "height", "K", "D", "hfov_deg", "out_size", "metric_scale",
               "invalid_m", "cam_height_m", "note"}


def default_calib_path() -> Path:
    return Path(__file__).resolve().parents[1] / "configs" / "d5_front_camera.json"


def read_rtsp(url: str, timeout_s: float = 6.0, discard: int = 2) -> np.ndarray:
    """Open the D5 RTSP camera and return one BGR frame."""
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"cannot open {url}")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        frame = None
        deadline = time.time() + float(timeout_s)
        kept = 0
        while time.time() < deadline and kept <= int(discard):
            ok, bgr = cap.read()
            if ok and bgr is not None:
                frame = bgr
                kept += 1
            else:
                time.sleep(0.02)
        if frame is None:
            raise RuntimeError(f"no frame from {url}")
        return frame
    finally:
        cap.release()


def _matrix(k: Any) -> np.ndarray:
    a = np.asarray(k, np.float64)
    if a.size == 9:
        a = a.reshape(3, 3)
    if a.shape != (3, 3) or not np.isfinite(a).all() or a[0, 0] <= 0 or a[1, 1] <= 0:
        raise ValueError("K must be a 3x3 fisheye matrix with positive focal lengths")
    return a


def _distortion(d: Any) -> np.ndarray:
    a = np.asarray(d, np.float64).reshape(-1)
    if a.size != 4 or not np.isfinite(a).all():
        raise ValueError("D must be 4 finite Kannala-Brandt coefficients")
    return a


def _jsonable(data: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(data)
    out["K"] = None if out.get("K") is None else _matrix(out["K"]).round(8).tolist()
    out["D"] = None if out.get("D") is None else _distortion(out["D"]).round(8).tolist()
    out["tuned"] = out["K"] is not None and out["D"] is not None
    for key in ("hfov_deg", "metric_scale", "invalid_m", "cam_height_m"):
        if out.get(key) is not None:
            out[key] = float(out[key])
    out["width"] = int(out["width"])
    out["height"] = int(out["height"])
    out["out_size"] = int(out["out_size"])
    return out


def _validate(data: Dict[str, Any]) -> None:
    if not str(data.get("url") or "").strip():
        raise ValueError("url required")
    for key in ("width", "height", "out_size"):
        if int(data[key]) <= 0:
            raise ValueError(f"{key} must be positive")
    hfov = float(data["hfov_deg"])
    if not 10.0 <= hfov <= 170.0:
        raise ValueError("hfov_deg must be between 10 and 170")
    if data.get("K") is None or data.get("D") is None:
        if data.get("K") is not None or data.get("D") is not None:
            raise ValueError("K and D are set together")
    else:
        _matrix(data["K"])
        _distortion(data["D"])
    scale = data.get("metric_scale")
    if scale is not None and (not np.isfinite(float(scale)) or float(scale) <= 0.0):
        raise ValueError("metric_scale must be positive")
    if float(data["invalid_m"]) <= 0.0:
        raise ValueError("invalid_m must be positive")
    if not np.isfinite(float(data["cam_height_m"])):
        raise ValueError("cam_height_m must be finite")


class D5FrontCamera:
    """Image port for the D5's current RTSP camera."""

    def __init__(self, path: Optional[str] = None, reader: Optional[Callable[[str], np.ndarray]] = None) -> None:
        self.path = Path(path).expanduser() if path else default_calib_path()
        self.reader = reader or read_rtsp
        self.data = self._load()
        self.rectifier: Optional[FisheyeRectifier] = None
        self._compile()

    def _load(self) -> Dict[str, Any]:
        data = dict(DEFAULTS)
        if self.path.is_file():
            data.update(json.loads(self.path.read_text(encoding="utf-8")))
        return data

    def _write(self, data: Dict[str, Any]) -> None:
        payload = _jsonable(data)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.path)

    def _compile(self) -> None:
        self.rectifier = None
        if self.data.get("K") is None or self.data.get("D") is None:
            return
        self.rectifier = FisheyeRectifier(str(self.path), out_size=int(self.data["out_size"]),
                                          hfov_deg=float(self.data["hfov_deg"]))
        blank = np.zeros((int(self.data["height"]), int(self.data["width"]), 3), np.uint8)
        self.rectifier.apply(blank)

    @property
    def image_ready(self) -> bool:
        return self.rectifier is not None

    @property
    def depth_ready(self) -> bool:
        scale = self.data.get("metric_scale")
        return self.image_ready and scale is not None and float(scale) > 0.0

    @property
    def metric_scale(self) -> Optional[float]:
        scale = self.data.get("metric_scale")
        return None if scale is None else float(scale)

    @property
    def invalid_m(self) -> float:
        return float(self.data["invalid_m"])

    def status(self) -> CameraStatus:
        fx = None if self.rectifier is None else float(self.rectifier.intr.fx)
        return CameraStatus(
            ok=True,
            url=str(self.data["url"]),
            tuned=self.image_ready,
            image_ready=self.image_ready,
            depth_ready=self.depth_ready,
            src_width=int(self.data["width"]),
            src_height=int(self.data["height"]),
            hfov_deg=float(self.data["hfov_deg"]),
            out_size=int(self.data["out_size"]),
            metric_scale=self.metric_scale,
            fx=fx,
            note=str(self.data.get("note") or ""),
        )

    def read(self) -> np.ndarray:
        bgr = self.reader(str(self.data["url"]))
        if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise RuntimeError("camera reader must return a BGR image")
        return bgr

    def model_bgr(self, bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Intrinsics]:
        if self.rectifier is None:
            raise RuntimeError("D5 front camera has no fisheye calib")
        rect, valid = self.rectifier.apply(bgr)
        return rect, valid, self.rectifier.intr

    def grab(self, save_dir: str = "") -> CameraGrab:
        st = self.status()
        t0 = time.perf_counter()
        try:
            bgr = self.read()
        except Exception as exc:
            return CameraGrab.from_status(st, ok=False, error=str(exc), age_s=time.perf_counter() - t0)
        height, width = bgr.shape[:2]
        kind, valid_frac = "raw", None
        out = bgr
        if self.rectifier is not None:
            rect, valid, _intr = self.model_bgr(bgr)
            out, kind = rect, "pinhole"
            valid_frac = float((valid > 0).mean())
        path = ""
        if save_dir:
            folder = Path(save_dir).expanduser()
            folder.mkdir(parents=True, exist_ok=True)
            path = str(folder / f"{time.strftime('%Y%m%d_%H%M%S')}_{kind}.jpg")
            if not cv2.imwrite(path, out):
                raise RuntimeError(f"cannot write {path}")
        return CameraGrab.from_status(
            st, ok=True, width=int(width), height=int(height), kind=kind, path=path,
            valid_frac=valid_frac, size_match=(int(width), int(height)) == (st.src_width, st.src_height),
            model_width=int(out.shape[1]) if kind == "pinhole" else 0,
            model_height=int(out.shape[0]) if kind == "pinhole" else 0,
            age_s=time.perf_counter() - t0,
        )

    def tune(self, patch: Dict[str, Any]) -> CameraStatus:
        unknown = set(patch) - _PATCH_KEYS
        if unknown:
            raise ValueError(f"unknown tune fields: {', '.join(sorted(unknown))}")
        merged = dict(self.data)
        merged.update(patch)
        _validate(merged)
        old = self.path.read_text(encoding="utf-8") if self.path.is_file() else None
        try:
            self._write(merged)
            self.data = self._load()
            self._compile()
        except Exception as exc:
            if old is None:
                self.path.unlink(missing_ok=True)
            else:
                self.path.write_text(old, encoding="utf-8")
            self.data = self._load()
            self._compile()
            raise ValueError(f"calib rejected: {exc}") from exc
        return self.status()


class D5CameraBackend:
    """Backend image side. ``observe`` yields the 90° frame; ``step`` is not implemented."""

    def __init__(self, url: str = "", calib: str = "", step_hz: float = 5.0,
                 cam_height_m: Optional[float] = None, geo: Sequence[float] = (0.0, 0.0, 0.0),
                 reader: Optional[Callable[[str], np.ndarray]] = None) -> None:
        self.cam = D5FrontCamera(calib or None, reader=reader)
        if url:
            self.cam.data["url"] = url
        if cam_height_m is not None:
            self.cam.data["cam_height_m"] = float(cam_height_m)
        self.step_hz = float(step_hz)
        self.geo_ref = GeoRef(*(float(v) for v in geo))

    @property
    def metric_scale(self) -> Optional[float]:
        return self.cam.metric_scale

    @property
    def invalid_m(self) -> float:
        return self.cam.invalid_m

    def observe(self) -> Tuple[Frame, VehicleState]:
        if not self.cam.image_ready:
            raise RuntimeError("D5 front camera has no fisheye calib")
        bgr = self.cam.read()
        rect, valid, intr = self.cam.model_bgr(bgr)
        rgb = np.ascontiguousarray(rect[:, :, ::-1])
        st = VehicleState(pos=np.array([0.0, 0.0, float(self.cam.data["cam_height_m"])]), yaw=0.0,
                          t=time.perf_counter())
        return Frame(rgb=rgb, rgb_intr=intr, valid=valid, t=st.t), st

    def step(self, action: np.ndarray) -> None:
        raise RuntimeError("D5 motion is not on this interface")

    def hover(self) -> None:
        return None

    def close(self) -> None:
        return None
