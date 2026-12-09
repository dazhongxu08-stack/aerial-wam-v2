"""Runtime wrapper: DepthHead → ``obs.info['depth_min_pred']`` (frozen §4 ④ wiring).

Kept separate from ``dynamics_torch`` so the collector can depend on a tiny
protocol without importing torch at module import time on GPU-less hosts.
The real ``_DepthHead`` is loaded lazily inside ``from_checkpoint``.
"""
from __future__ import annotations

import json
import logging
import math
import os
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)

from experiments.aerial.rl.depth_geometry import CONE_KEYS, azimuth_clearances, cone_clearances
from experiments.aerial.rl.env.obs import Observation


def read_forward_scale(path: Path | str, payload: Optional[Dict[str, Any]] = None) -> float:
    """Positive multiplier for a loaded depth map. Missing sidecar means 1."""
    return read_forward_calibration(path, payload)["scale"]


def read_forward_calibration(
    path: Path | str, payload: Optional[Dict[str, Any]] = None
) -> Dict[str, float]:
    """``depth -> scale * depth ** exponent``. Missing sidecar is the identity."""
    spec = {"scale": 1.0, "exponent": 1.0}
    raw: Optional[Dict[str, Any]] = None
    if isinstance(payload, dict) and (
        payload.get("forward_scale") is not None or payload.get("forward_exponent") is not None
    ):
        raw = payload
    else:
        sidecar = Path(str(path) + ".forward_scale.json")
        if sidecar.is_file():
            raw = json.loads(sidecar.read_text())
    if raw is None:
        return spec
    if raw.get("scale") is not None or raw.get("forward_scale") is not None:
        spec["scale"] = float(raw.get("scale", raw.get("forward_scale")))
    if raw.get("exponent") is not None or raw.get("forward_exponent") is not None:
        spec["exponent"] = float(raw.get("exponent", raw.get("forward_exponent")))
    if not math.isfinite(spec["scale"]) or spec["scale"] <= 0.0:
        raise ValueError(f"forward scale must be finite and positive, got {spec['scale']}")
    if not math.isfinite(spec["exponent"]) or spec["exponent"] <= 0.0:
        raise ValueError(f"forward exponent must be finite and positive, got {spec['exponent']}")
    return spec


class DepthMinPredictor:
    """Maintain a short RGB history and emit scalar ``depth_min_pred``.

    Spec: collector must set ``obs.info['depth_min_pred']`` **before**
    ``safety.should_override``. When no checkpoint is loaded this is a no-op
    (returns None) so V0 default collection stays shield-inert.

    P0a adds :meth:`predict_cones` (five directional clearances on D̂). The
    collector/shield still consume only :meth:`predict_min` until P0b.
    """

    def __init__(self, *, n_frames: int = 4, device: str = "cpu") -> None:
        self.n_frames = int(n_frames)
        self.device = device
        self._hist: Deque[np.ndarray] = deque(maxlen=self.n_frames)
        self._model: Any = None
        self.last_depth: Optional[np.ndarray] = None
        self.forward_scale = 1.0
        self.forward_exponent = 1.0
        self._office_scale = None
        self._office_meter = None

    @classmethod
    def from_checkpoint(
        cls,
        path: Path | str,
        *,
        device: str = "cpu",
    ) -> "DepthMinPredictor":
        import torch
        from experiments.aerial.rl.dynamics_torch import build_depth_head

        try:
            from experiments.aerial.deploy.rtw_blob import unpack
        except ImportError:
            unpack = None
        payload = unpack(path) if unpack is not None else None
        if payload is None:
            payload = torch.load(str(path), map_location="cpu", weights_only=False)
        n_frames = int(payload.get("n_frames", 4))
        # Factory dispatches on payload["backbone"] ("scratch" default → _DepthHead;
        # "da3" → DA3DepthHead). Canonical depth_step_5000.pt has no backbone key →
        # rebuilds as scratch, unchanged.
        model = build_depth_head(payload)
        model.load_state_dict(payload["model"], strict=True)
        model.to(device)
        model.eval()
        pred = cls(n_frames=n_frames, device=device)
        pred._model = model
        calib = read_forward_calibration(path, payload)
        pred.forward_scale = calib["scale"]
        pred.forward_exponent = calib["exponent"]
        pred._office_scale = None
        spec = payload.get("office_scale")
        if isinstance(spec, dict) and spec.get("state"):
            from experiments.aerial.rl.office_depth_scale import OfficeDepthScale

            mod = OfficeDepthScale()
            state = spec["state"]
            if "bank_code" in state:
                mod.bank_code = state["bank_code"].detach().clone()
                mod.bank_mul = state["bank_mul"].detach().clone()
                if "bank_max_dist" in state:
                    mod.bank_max_dist = state["bank_max_dist"].detach().clone()
            mod.load_state_dict(state, strict=False)
            mod.use_thirds = bool(spec.get("thirds"))
            mod.use_bank = bool(spec.get("bank"))
            mod.to(device)
            mod.eval()
            pred._office_scale = mod
        pred._office_meter = None
        pred._sky_lift = None
        lift_spec = payload.get("sky_lift")
        if isinstance(lift_spec, dict) and (lift_spec.get("state") or lift_spec.get("rule")):
            from experiments.aerial.rl.sky_lift import SkyLift

            lift = SkyLift()
            state = lift_spec.get("state")
            if state:
                lift.load_state_dict(state)
            rule = lift_spec.get("rule")
            if isinstance(rule, dict):
                lift.rule = {
                    "frac": float(rule["frac"]),
                    "lum": float(rule["lum"]),
                    "lift_to": float(rule["lift_to"]),
                    "depth_cut": float(rule["depth_cut"]),
                }
            lift.to(device).eval()
            pred._sky_lift = lift
        pred._feature_probe = None
        probe_spec = payload.get("feature_probe")
        if isinstance(probe_spec, dict) and probe_spec.get("state"):
            from experiments.aerial.rl.feature_probe import FeatureProbe

            probe = FeatureProbe.from_spec(probe_spec)
            probe.to(device).eval()
            probe.attach(model)
            pred._feature_probe = probe
        pred._depth_correct = None
        correct_spec = payload.get("depth_correct")
        if isinstance(correct_spec, dict) and correct_spec.get("state"):
            from experiments.aerial.rl.depth_correct import DepthCorrect

            correct = DepthCorrect(max_log=float(correct_spec.get("max_log", 1.5)))
            correct.load_state_dict(correct_spec["state"])
            correct.to(device).eval()
            correct.attach(model)
            pred._depth_correct = correct
        meter_spec = payload.get("office_meter")
        if isinstance(meter_spec, dict) and meter_spec.get("state"):
            from experiments.aerial.rl.office_meter_field import OfficeMeterField

            meter = OfficeMeterField()
            meter.load_state_dict(meter_spec["state"])
            meter.to(device)
            meter.eval()
            pred._office_meter = meter
        pred.infer_hw = None
        return pred

    def reset(self) -> None:
        self._hist.clear()
        self.last_depth = None

    def _run_depth_head(self, obs: Observation, rgb: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """Push one frame into history; return 2-D D̂ or None if unloaded/empty.

        ``infer_hw`` is ``(height, width)``, both multiples of 14. It runs the
        network at that size and keeps the decoder grid. The 224 checkpoint
        path is unchanged when ``infer_hw`` is None.
        """
        if self._model is None:
            self.last_depth = None
            return None
        import torch

        rgb = np.asarray(obs.rgb if rgb is None else rgb, dtype=np.uint8)
        infer_hw = getattr(self, "infer_hw", None)
        if infer_hw:
            th, tw = int(infer_hw[0]), int(infer_hw[1])
            if rgb.shape[0] != th or rgb.shape[1] != tw:
                import cv2

                rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR)
            # Assign directly. nn.Module hasattr is false until the attribute exists,
            # and the head squashes any other grid back to 224 when the flag is absent.
            self._model.keep_input_size = True
            seen = getattr(self, "_logged_depth_tags", None)
            if seen is None:
                seen = set()
                self._logged_depth_tags = seen
            if "frame" not in seen:
                seen.add("frame")
                logger.info("DA3 frame %dx%d", tw, th)
        else:
            target = int(getattr(self._model, "image_size", 0) or 0)
            if target > 0 and rgb.shape[:2] != (target, target):
                import cv2  # lazy: only when resizing for DA3 / mismatched capture

                rgb = cv2.resize(rgb, (target, target), interpolation=cv2.INTER_LINEAR)
        self._hist.append(rgb)
        # Pad left with the oldest frame if history is still warming up.
        frames = list(self._hist)
        while len(frames) < self.n_frames:
            frames.insert(0, frames[0])
        stack = np.stack(frames[-self.n_frames :], axis=0)  # [L,H,W,3]
        tensor = torch.from_numpy(stack).unsqueeze(0)  # [1,L,H,W,3]
        # Opt-in so sim evals keep fp32 numerics; Orin sets AERIAL_DA3_FP16=1.
        fp16 = str(self.device).startswith("cuda") and os.environ.get("AERIAL_DA3_FP16") == "1"
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            depth, _ = self._model.predict_from_window(tensor.to(self.device))
            self._log_depth_span("raw", depth.detach())
            rgb_t = torch.from_numpy(frames[-1]).to(depth.device)
            if getattr(self, "_depth_correct", None) is not None:
                depth = self._depth_correct.correct_depth(depth, rgb_t.unsqueeze(0))
            # Both adapters are convolutional and follow the depth grid, so a
            # larger input uses the same metric correction as the 224 path.
            if self._office_scale is not None:
                depth, _ = self._office_scale(rgb_t.unsqueeze(0), depth)
            if self._office_meter is not None:
                depth, _ = self._office_meter(rgb_t.unsqueeze(0), depth)
            if getattr(self, "_sky_lift", None) is not None:
                depth = self._sky_lift(rgb_t.unsqueeze(0), depth)
            if getattr(self, "_feature_probe", None) is not None:
                depth = self._feature_probe(depth)
            self._log_depth_span("metric", depth.detach())
        out = depth.squeeze(0).detach().float().cpu().numpy()
        scale = float(self.forward_scale)
        exponent = float(self.forward_exponent)
        if scale != 1.0 or exponent != 1.0:
            out = scale * np.power(np.clip(out, 0.0, None), exponent)
        if infer_hw and not getattr(self, "hw_meter_bypass", False):
            hw = getattr(self, "hw_meter", None)
            if hw is not None:
                # Camera-fit meters. The 224 median match pulls this grid back to
                # the compressed checkpoint scale, so the two are not combined.
                meter_s, meter_e = float(hw[0]), float(hw[1])
                out = meter_s * np.power(np.clip(out, 0.0, None), meter_e)
                seen = getattr(self, "_logged_depth_tags", None)
                if seen is None:
                    seen = set()
                    self._logged_depth_tags = seen
                if "hw_meter" not in seen:
                    seen.add("hw_meter")
                    logger.info("DA3 camera meters scale %.4f exponent %.3f", meter_s, meter_e)
            else:
                ref = self._checkpoint_meters(np.asarray(obs.rgb, np.uint8))
                out = self._match_median(out, ref)
        self._log_depth_span("scaled", out)
        self.last_depth = out
        return out

    def _checkpoint_meters(self, frame: np.ndarray) -> np.ndarray:
        """One 224 forward, the same square input the checkpoint was tuned on."""
        import torch

        target = int(getattr(self._model, "image_size", 224) or 224)
        img = np.asarray(frame, np.uint8)
        if img.shape[0] != target or img.shape[1] != target:
            import cv2

            img = cv2.resize(img, (target, target), interpolation=cv2.INTER_LINEAR)
        fp16 = str(self.device).startswith("cuda") and os.environ.get("AERIAL_DA3_FP16") == "1"
        self._model.keep_input_size = False
        try:
            tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                depth, _ = self._model.predict_from_window(tensor.to(self.device))
                rgb_t = torch.from_numpy(img).to(depth.device)
                if getattr(self, "_depth_correct", None) is not None:
                    depth = self._depth_correct.correct_depth(depth, rgb_t.unsqueeze(0))
                if self._office_scale is not None:
                    depth, _ = self._office_scale(rgb_t.unsqueeze(0), depth)
                if self._office_meter is not None:
                    depth, _ = self._office_meter(rgb_t.unsqueeze(0), depth)
                if getattr(self, "_sky_lift", None) is not None:
                    depth = self._sky_lift(rgb_t.unsqueeze(0), depth)
        finally:
            if getattr(self, "infer_hw", None):
                self._model.keep_input_size = True
        out = depth.squeeze(0).detach().float().cpu().numpy()
        scale = float(self.forward_scale)
        exponent = float(self.forward_exponent)
        if scale != 1.0 or exponent != 1.0:
            out = scale * np.power(np.clip(out, 0.0, None), exponent)
        return out

    def _match_median(self, fine: np.ndarray, ref: np.ndarray) -> np.ndarray:
        a = fine[np.isfinite(fine) & (fine > 0)]
        b = ref[np.isfinite(ref) & (ref > 0)]
        if a.size == 0 or b.size == 0:
            return fine
        ratio = float(np.median(b) / max(float(np.median(a)), 1e-3))
        ratio = min(40.0, max(0.25, ratio))
        prev = getattr(self, "_meter_ratio", None)
        if prev is not None:
            ratio = 0.8 * float(prev) + 0.2 * ratio
        self._meter_ratio = ratio
        n = int(getattr(self, "_align_n", 0)) + 1
        self._align_n = n
        if n == 1 or n % 100 == 0:
            logger.info(
                "DA3 meter x%.2f (224 p50=%.1f, fine p50=%.1f)",
                ratio, float(np.median(b)), float(np.median(a)),
            )
        return fine * np.float32(ratio)

    def _log_depth_span(self, tag: str, depth) -> None:
        seen = getattr(self, "_logged_depth_tags", None)
        if seen is None:
            seen = set()
            self._logged_depth_tags = seen
        if tag in seen:
            return
        seen.add(tag)
        d = np.asarray(depth.detach().float().cpu().numpy() if hasattr(depth, "detach") else depth, np.float32)
        d = np.squeeze(d)
        finite = d[np.isfinite(d) & (d > 0)]
        if finite.size == 0:
            logger.info("DA3 depth %s empty shape=%s", tag, tuple(d.shape))
            return
        logger.info(
            "DA3 depth %s shape=%s min=%.2f p10=%.2f p50=%.2f p90=%.2f max=%.2f",
            tag, tuple(d.shape), float(finite.min()), float(np.percentile(finite, 10)),
            float(np.median(finite)), float(np.percentile(finite, 90)), float(finite.max()),
        )

    def _min_from_depth(self, d: np.ndarray) -> Optional[float]:
        finite = d[np.isfinite(d) & (d > 0)]
        if finite.size == 0:
            return None
        return float(np.min(finite))

    def _cones_from_depth(
        self, d: np.ndarray, *, center_frac: float = 0.5
    ) -> Optional[Dict[str, float]]:
        cones = cone_clearances(d, center_frac=center_frac)
        if all(cones[k] == float("inf") for k in CONE_KEYS):
            return None
        return cones

    def predict_depth(self, obs: Observation, rgb: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """Full D̂ map for open-vocab back-projection (eval / debug)."""
        return self._run_depth_head(obs, rgb=rgb)

    def predict_min(self, obs: Observation) -> Optional[float]:
        """Push ``obs.rgb`` into history; return min ``D̂`` or None if unloaded."""
        d = self._run_depth_head(obs)
        if d is None:
            return None
        return self._min_from_depth(d)

    def predict_cones(
        self,
        obs: Observation,
        *,
        center_frac: float = 0.5,
    ) -> Optional[Dict[str, float]]:
        """Push ``obs.rgb`` into history; return five-direction clearances on D̂.

        Keys (see :mod:`depth_geometry`): ``forward``, ``left``, ``right``,
        ``up``, ``down``. Each value is the min finite+positive depth in that
        region; ``inf`` means no obstacle seen there.

        Not wired into the collector/shield until P0b — :meth:`predict_min`
        remains available as the full-field min fallback. P0b collector fills
        ``obs.info['depth_cones_pred']`` from this method when present.
        """
        d = self._run_depth_head(obs)
        if d is None:
            return None
        return self._cones_from_depth(d, center_frac=center_frac)

    def predict_min_and_cones(
        self,
        obs: Observation,
        *,
        center_frac: float = 0.5,
    ) -> tuple[Optional[float], Optional[Dict[str, float]]]:
        """Single depth-head pass: full-field min + five cones on the same D̂."""
        d = self._run_depth_head(obs)
        if d is None:
            return None, None
        return self._min_from_depth(d), self._cones_from_depth(d, center_frac=center_frac)

    def predict_min_cones_and_azimuth(
        self,
        obs: Observation,
        *,
        center_frac: float = 0.5,
        azimuth_n_bins: int = 8,
        azimuth_hfov_deg: float = 90.0,
    ) -> tuple[Optional[float], Optional[Dict[str, float]], Optional[Dict[str, Any]]]:
        """Single depth-head pass: full-field min + five cones + N-bin azimuth
        clearance on the SAME D̂.

        MUST call ``_run_depth_head`` at most once per step: it pushes
        ``obs.rgb`` into the sliding history window, so calling it twice in
        one step (e.g. once for cones, once for azimuth) would double-feed
        the same frame and desync the multi-frame history from real time.
        Use this instead of separately calling :meth:`predict_min_and_cones`
        and a standalone azimuth method.
        """
        d = self._run_depth_head(obs)
        if d is None:
            return None, None, None
        return (
            self._min_from_depth(d),
            self._cones_from_depth(d, center_frac=center_frac),
            azimuth_clearances(
                d, n_bins=azimuth_n_bins, center_frac=center_frac, hfov_deg=azimuth_hfov_deg
            ),
        )


class GTDepthAdapter:
    """Diagnostic-only: same ``predict_min_and_cones`` interface as
    :class:`DepthMinPredictor`, but reads AirSim's true DepthPlanar
    (``obs.depth``) instead of running the D̂ network.

    Privileged (ground-truth mesh depth) — never for deploy or for training
    the deployed π. Purpose: isolate whether a chronic-shield-intervention
    failure on a route is caused by D̂ bias/noise (this adapter flies clean)
    or by a genuine obstacle occupying the corridor (this adapter also gets
    intervened on heavily). Requires the env to grab per-step depth
    (``grab_depth=True``); otherwise ``obs.depth`` is None and this is a
    silent no-op (matches ``DepthMinPredictor`` with no checkpoint loaded).
    """

    def reset(self) -> None:
        return None

    def _min_from_depth(self, d: np.ndarray) -> Optional[float]:
        finite = d[np.isfinite(d) & (d > 0)]
        if finite.size == 0:
            return None
        return float(np.min(finite))

    def _cones_from_depth(
        self, d: np.ndarray, *, center_frac: float = 0.5
    ) -> Optional[Dict[str, float]]:
        cones = cone_clearances(d, center_frac=center_frac)
        if all(cones[k] == float("inf") for k in CONE_KEYS):
            return None
        return cones

    def predict_min(self, obs: Observation) -> Optional[float]:
        d = getattr(obs, "depth", None)
        if d is None:
            return None
        return self._min_from_depth(np.asarray(d, dtype=np.float32))

    def predict_cones(
        self, obs: Observation, *, center_frac: float = 0.5
    ) -> Optional[Dict[str, float]]:
        d = getattr(obs, "depth", None)
        if d is None:
            return None
        return self._cones_from_depth(np.asarray(d, dtype=np.float32), center_frac=center_frac)

    def predict_min_and_cones(
        self, obs: Observation, *, center_frac: float = 0.5
    ) -> tuple[Optional[float], Optional[Dict[str, float]]]:
        d = getattr(obs, "depth", None)
        if d is None:
            return None, None
        d = np.asarray(d, dtype=np.float32)
        return self._min_from_depth(d), self._cones_from_depth(d, center_frac=center_frac)

    def predict_min_cones_and_azimuth(
        self,
        obs: Observation,
        *,
        center_frac: float = 0.5,
        azimuth_n_bins: int = 8,
        azimuth_hfov_deg: float = 90.0,
    ) -> tuple[Optional[float], Optional[Dict[str, float]], Optional[Dict[str, Any]]]:
        d = getattr(obs, "depth", None)
        if d is None:
            return None, None, None
        d = np.asarray(d, dtype=np.float32)
        return (
            self._min_from_depth(d),
            self._cones_from_depth(d, center_frac=center_frac),
            azimuth_clearances(
                d, n_bins=azimuth_n_bins, center_frac=center_frac, hfov_deg=azimuth_hfov_deg
            ),
        )
