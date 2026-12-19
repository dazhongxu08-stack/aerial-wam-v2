"""CARLA drone env with the same reset/step contract as ``AirSimDroneEnv``.

The flight loop still sends a 4-D body delta. This env turns that into a world
step, renders RGB and metric depth, and reports a hit when a ray from the body
meets the map. Episode coordinates that do not land on a Town12 road are moved
onto a map spawn point; the route's horizontal offset and the requested height
above ground are kept. Town12 arrivals are not the AirSim city baseline.
"""
from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from experiments.aerial.rl.env.action import body_delta_limits, body_delta_to_velocity_ned, clip_body_delta
from experiments.aerial.rl.env.obs import Observation

# Azimuth and the downward side stay at 8°. The upward side reaches 25°
# (the camera's upper edge is about +29°) so a level step sees a roof
# overhead. A symmetric 25° box would treat the ground below a 201 m
# cruise as an obstacle.
CLEARANCE_HALF_DEG = 8.0
CLEARANCE_UP_DEG = 25.0
# A reading under 6 m is already at the wall: this head reports about 3 m
# when the camera is at 0.3 m, and a 1 m stop margin then walks in.
# At or beyond 6 m, stop 2 m short of the surface.
CLEARANCE_HOLD_M = 6.0
CLEARANCE_STOP_M = 2.0
# The ±8° window is narrower than a 1 m body until the surface is 7 m out, so
# a wall 1 m beside the path never enters it. The tube is the swept body plus
# this margin.
TUBE_MARGIN_M = 1.0
TUBE_POOL = 4
G_MPS2 = 9.80665


def response_velocity(v, v_cmd, vel_response: float, dt: float, max_accel_mps2: float = 0.0):
    """Velocity after one step: halfway to the command, then the acceleration cap.

    ``max_accel_mps2`` 0 keeps the first-order response alone, which lets a
    25 m/s step halve its speed in 0.2 s. A positive cap limits the 3-D change
    per step to ``max_accel_mps2 * dt``, which also bounds how fast the path
    can bend.
    """
    v = np.asarray(v, dtype=np.float64)
    out = v + float(vel_response) * (np.asarray(v_cmd, dtype=np.float64) - v)
    cap = float(max_accel_mps2) * float(dt)
    if cap > 0.0:
        dv = out - v
        n = float(np.linalg.norm(dv))
        if n > cap:
            out = v + dv * (cap / n)
    return out


def clearance_allow_m(clear_m: float, body_radius_m: float = 1.0) -> float:
    """Metres of translation the clearance still permits.

    An unseen direction (infinite clearance) is not limited. Below
    ``CLEARANCE_HOLD_M`` the allowance is zero, so a pure yaw still passes
    and any translation does not. Otherwise the step stops
    ``CLEARANCE_STOP_M`` short of the surface, and never inside the body.
    """
    clear = float(clear_m)
    if not math.isfinite(clear):
        return float("inf")
    if clear < CLEARANCE_HOLD_M:
        return 0.0
    return clear - max(float(body_radius_m), CLEARANCE_STOP_M)


def nose_clearance_m(depth: np.ndarray, hfov_deg: float, vfov_deg: float) -> float:
    """Nearest depth in the flight window straight ahead."""
    return image_clearance_m(
        depth, 0.0, 0.0, hfov_deg, vfov_deg, CLEARANCE_HALF_DEG, CLEARANCE_UP_DEG,
    )


def image_clearance_m(
    depth: np.ndarray,
    az_deg: float,
    el_deg: float,
    hfov_deg: float,
    vfov_deg: float,
    half_deg: float = 8.0,
    up_deg: Optional[float] = None,
) -> float:
    """Nearest depth in a window around a body direction.

    ``az_deg`` is left-positive and ``el_deg`` is up-positive, matching the
    camera: column 0 is left, row 0 is up. ``half_deg`` is the azimuth and
    downward radius. ``up_deg`` is the upward radius; omitted, it matches
    ``half_deg``. Directions the camera cannot see return infinity so an
    unseen strafe is not turned into a hit.
    """
    d = np.asarray(depth, dtype=np.float64)
    if d.ndim != 2 or abs(float(az_deg)) > 50.0 or abs(float(el_deg)) > 35.0:
        return float("inf")
    h, w = d.shape
    col = (0.5 - float(az_deg) / float(hfov_deg)) * w
    row = (0.5 - float(el_deg) / float(vfov_deg)) * h
    hw = max(1, int(round(w * float(half_deg) / float(hfov_deg))))
    down = max(1, int(round(h * float(half_deg) / float(vfov_deg))))
    up_angle = float(half_deg if up_deg is None else up_deg)
    up = max(1, int(round(h * up_angle / float(vfov_deg))))
    aim_r = int(math.floor(row))
    aim_c = int(math.floor(col))
    r0 = max(0, aim_r - up)
    r1 = min(h, aim_r + down + 1)
    c0 = max(0, aim_c - hw)
    c1 = min(w, aim_c + hw + 1)
    patch = d[r0:r1, c0:c1]
    ok = np.isfinite(patch) & (patch > 0.05)
    if not np.any(ok):
        return float("inf")
    return float(patch[ok].min())


def camera_points(depth: np.ndarray, hfov_deg: float, vfov_deg: float, pool: int = TUBE_POOL) -> np.ndarray:
    """(forward, right, up) points of a planar depth map, min-pooled by ``pool``."""
    d = np.asarray(depth, dtype=np.float64)
    h, w = d.shape
    ph, pw = h // pool, w // pool
    d = d[: ph * pool, : pw * pool]
    d = np.where(np.isfinite(d) & (d > 0.05), d, np.inf)
    d = d.reshape(ph, pool, pw, pool).min(axis=(1, 3))
    fu = (w / 2.0) / math.tan(math.radians(float(hfov_deg)) / 2.0)
    fv = (h / 2.0) / math.tan(math.radians(float(vfov_deg)) / 2.0)
    right = ((np.arange(pw) + 0.5) * pool - w / 2.0) / fu
    up = (h / 2.0 - (np.arange(ph) + 0.5) * pool) / fv
    ok = np.isfinite(d)
    pts = np.stack([d, d * right[None, :], d * up[:, None]], axis=-1)
    return pts[ok]


def tube_clearance_m(points: np.ndarray, direction, radius_m: float, tan_half: float = 0.0) -> float:
    """Distance along ``direction`` to the first point within ``radius_m`` of that ray.

    ``tan_half`` is the tangent of the pooled cell's half-angle. A far cell is
    wider than the tube, so the cell that covers the axis is counted when its
    footprint reaches the tube, not only when its centre lies inside it.
    """
    u = np.asarray(direction, dtype=np.float64)
    n = float(np.linalg.norm(u))
    if n < 1e-9 or len(points) == 0:
        return float("inf")
    u = u / n
    pts = np.asarray(points, np.float64)
    t = pts @ u
    r2 = np.einsum("ij,ij->i", pts, pts) - t * t
    rad = float(radius_m) + np.linalg.norm(pts, axis=1) * float(tan_half)
    hit = (t > 0.0) & (r2 < rad * rad)
    if not np.any(hit):
        return float("inf")
    # One pooled cell at a few metres is a depth speckle. A real surface that
    # close fills the tube with several cells. Farther than this, one cell is
    # kept: a distant plane can be narrower than the tube.
    near_m, support_m, need = 12.0, 4.0, 3
    distances = np.sort(t[hit])
    for i, dist in enumerate(distances):
        if float(dist) >= near_m:
            return float(dist)
        if int(np.searchsorted(distances, float(dist) + support_m, side="right")) - i >= need:
            return float(dist)
    return float("inf")


def motion_allow_m(
    depth: np.ndarray,
    fwd: float,
    right: float,
    up: float,
    hfov_deg: float,
    vfov_deg: float,
    body_radius_m: float = 1.0,
    points: Optional[np.ndarray] = None,
) -> float:
    """Metres of a body-frame segment (forward, right, up) the camera permits.

    Body +y is the camera's right: a 2 m body +y step in Town13 moved a wall in
    the left quarter from 0.24 m to 12.9 m. A seen direction takes the nearer of
    the window and the body tube. An unseen direction is a retreat when it is
    mostly backward, and is limited by the tube only. Any other unseen move is
    refused while a visible surface is inside ``CLEARANCE_HOLD_M``.
    """
    seg = math.sqrt(fwd * fwd + right * right + up * up)
    if seg < 0.05:
        return float("inf")
    if points is None:
        points = camera_points(depth, hfov_deg, vfov_deg)
    az_left = math.degrees(math.atan2(-right, fwd))
    el = math.degrees(math.asin(max(-1.0, min(1.0, up / seg))))
    tube = tube_clearance_m(points, (fwd, right, up), float(body_radius_m) + TUBE_MARGIN_M)
    if abs(az_left) <= float(hfov_deg) / 2.0 and abs(el) <= float(vfov_deg) / 2.0:
        cone = image_clearance_m(
            depth, az_left, el, hfov_deg, vfov_deg, CLEARANCE_HALF_DEG, CLEARANCE_UP_DEG,
        )
        return clearance_allow_m(min(cone, tube), body_radius_m)
    if fwd <= -0.5 * seg:
        return clearance_allow_m(tube, body_radius_m)
    if len(points) and float(points[:, 0].min()) < CLEARANCE_HOLD_M:
        return 0.0
    return clearance_allow_m(tube, body_radius_m)


def _annotation_yaw_rad(yaw: float) -> float:
    y = float(yaw)
    if abs(y) > 2.0 * math.pi + 1e-3:
        return math.radians(y)
    return y


def _import_carla() -> Any:
    try:
        import carla  # type: ignore
        return carla
    except ImportError:
        extra = os.environ.get("CARLA_PYTHON", "")
        candidates = [Path(extra)] if extra else []
        candidates += [Path("/home/yao/carla/py310"), Path.home() / "carla" / "py310"]
        for path in candidates:
            if path.is_dir() and str(path) not in sys.path:
                sys.path.insert(0, str(path))
        import carla  # type: ignore
        return carla


@dataclass
class CarlaEnvConfig:
    host: str = "127.0.0.1"
    port: int = 2000
    width: int = 224
    height: int = 224
    # AirSim renders 16:9 at 90 deg horizontal and squeezes to width x height.
    # Render the same way so vertical coverage matches the training images.
    capture_width: int = 640
    capture_height: int = 360
    step_hz: float = 5.0
    fov_deg: float = 90.0
    town: str = "Town12"
    grab_depth: bool = True
    body_radius_m: float = 1.0
    # cast_ray misses Town13 buildings the depth camera can see. When set, a
    # step that would cross the visible surface stops at the body radius.
    # Flights that do not set this keep the ray-only check.
    depth_block: bool = False
    vel_response: float = 0.5
    # 0 keeps the first-order response only. A positive value caps the 3-D
    # velocity change per step, for example 2 g.
    max_accel_mps2: float = 0.0
    # The step flies the command from this many steps earlier; the planner is not told.
    cmd_delay_steps: int = 0
    # Horizontal wind, an Ornstein-Uhlenbeck process with this standard deviation per
    # axis and correlation time. The drone's velocity is air-relative; the state
    # reports ground velocity.
    wind_mps: float = 0.0
    wind_tau_s: float = 3.0
    # If >0, the autopilot's ground-velocity loop estimates the wind with this time
    # constant and cancels it, so only the estimate error moves the drone. 0 leaves
    # the wind uncompensated.
    wind_comp_tau_s: float = 0.0
    # Forward clip. 5 m/s matches MAX_BODY_VELOCITY. A cruise run can raise it
    # without changing the consequence model's trained action range.
    max_fwd_mps: float = 5.0
    # Town12 streams map tiles around the spectator. Tiles outside this radius
    # render nothing and stop ray hits, so the spectator follows the drone.
    tile_stream_m: float = 12000.0
    snap_road_m: float = 40.0
    seed: int = 0


class CarlaDroneEnv:
    """Kinematic quadrotor on a running CARLA server."""

    def __init__(self, config: Optional[CarlaEnvConfig] = None, **kwargs: Any) -> None:
        self.config = config or CarlaEnvConfig(**kwargs)
        self._carla: Any = None
        self._client: Any = None
        self._world: Any = None
        self._rgb_cam: Any = None
        self._depth_cam: Any = None
        self._rgb: Optional[np.ndarray] = None
        self._depth: Optional[np.ndarray] = None
        self._rgb_frame = -1
        self._depth_frame = -1
        self._rgb_pose: Optional[tuple] = None
        self._depth_pose: Optional[tuple] = None
        self._tick_cmd: Optional[tuple] = None
        self._tick_img: Optional[tuple] = None
        self.stale_fallbacks = 0
        self._goal: Optional[np.ndarray] = None
        self._x = self._y = self._z = self._yaw = 0.0
        self._vx = self._vy = self._vz = 0.0
        self._t0 = time.perf_counter()
        self._contact: Dict[str, Any] = {}
        self._spawn_note = ""
        self._align_i = 0
        self.aligned_yaw: Optional[float] = None
        self._cmd_queue: List[np.ndarray] = []
        self._wind = np.zeros(2, dtype=np.float64)
        self._wind_est = np.zeros(2, dtype=np.float64)
        self._wind_rng = np.random.default_rng(int(self.config.seed) + 7919)

    def _connect(self) -> Any:
        if self._world is not None:
            return self._world
        carla = _import_carla()
        self._carla = carla
        client = carla.Client(self.config.host, int(self.config.port))
        client.set_timeout(60.0)
        world = client.get_world()
        name = world.get_map().name
        if self.config.town not in name:
            world = client.load_world(self.config.town)
        settings = world.get_settings()
        if float(settings.tile_stream_distance) < float(self.config.tile_stream_m):
            settings.tile_stream_distance = float(self.config.tile_stream_m)
            world.apply_settings(settings)
        # Stay asynchronous. A 5 Hz synchronous step is longer than CARLA's
        # physics substep and crashed the Town12 server on the first tick.
        self._client = client
        self._world = world
        return world

    def _open_cameras(self) -> None:
        carla = self._carla
        lib = self._world.get_blueprint_library()
        w, h = int(self.config.capture_width), int(self.config.capture_height)
        spec = (("sensor.camera.rgb", w, h, "_rgb_cam", self._on_rgb),)
        if self.config.grab_depth:
            spec += (("sensor.camera.depth", w, h, "_depth_cam", self._on_depth),)
        for kind, w, h, attr, callback in spec:
            bp = lib.find(kind)
            bp.set_attribute("image_size_x", str(w))
            bp.set_attribute("image_size_y", str(h))
            bp.set_attribute("fov", str(float(self.config.fov_deg)))
            cam = self._world.spawn_actor(bp, self._transform())
            cam.listen(callback)
            setattr(self, attr, cam)

    @staticmethod
    def _image_pose(image: Any) -> Optional[tuple]:
        tf = getattr(image, "transform", None)
        if tf is None:
            return None
        return (float(tf.location.x), float(tf.location.y), float(tf.location.z), float(tf.rotation.yaw))

    def _on_rgb(self, image: Any) -> None:
        raw = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
        # Pose before frame id: _tick reads the frame id first, then the pose.
        self._rgb_pose = self._image_pose(image)
        self._rgb = np.ascontiguousarray(raw[:, :, 2::-1])
        self._rgb_frame = int(image.frame)

    def _on_depth(self, image: Any) -> None:
        raw = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
        b = raw[:, :, 0].astype(np.float32)
        g = raw[:, :, 1].astype(np.float32)
        r = raw[:, :, 2].astype(np.float32)
        norm = (r + g * 256.0 + b * 65536.0) / 16777215.0
        self._depth_pose = self._image_pose(image)
        self._depth = (norm * 1000.0).astype(np.float32)
        self._depth_frame = int(image.frame)

    def _transform(self) -> Any:
        carla = self._carla
        # CARLA yaw is degrees, 0 along +x, positive toward +y. That matches the
        # body-delta yaw used by body_delta_to_velocity_ned.
        rot = carla.Rotation(pitch=0.0, yaw=math.degrees(self._yaw), roll=0.0)
        return carla.Transform(carla.Location(x=self._x, y=self._y, z=self._z), rot)

    def _place_cameras(self) -> None:
        tf = self._transform()
        self._world.get_spectator().set_transform(tf)
        if self._rgb_cam is not None:
            self._rgb_cam.set_transform(tf)
        if self._depth_cam is not None:
            self._depth_cam.set_transform(tf)

    def _expected_image_pose(self) -> Optional[tuple]:
        """Commanded pose in the image's coordinates.

        Town13 reports image transforms relative to a large-map origin, not in
        world coordinates. The previous image pose plus the commanded motion is
        where the next image has to be taken.
        """
        if self._tick_cmd is None or self._tick_img is None:
            return None
        cx, cy, cz, _ = self._tick_cmd
        ix, iy, iz, _ = self._tick_img
        return (ix + self._x - cx, iy + self._y - cy, iz + self._z - cz, math.degrees(self._yaw))

    @staticmethod
    def _same_pose(a: Optional[tuple], b: Optional[tuple], tol_m: float = 0.05, tol_deg: float = 0.1) -> bool:
        if a is None or b is None:
            return a is None and b is None
        if math.hypot(a[0] - b[0], a[1] - b[1]) > tol_m or abs(a[2] - b[2]) > tol_m:
            return False
        return abs((a[3] - b[3] + 180.0) % 360.0 - 180.0) <= tol_deg

    def _pose_matches(self, pose: Optional[tuple]) -> bool:
        """The image was rendered at the commanded camera pose.

        In asynchronous mode the first frames after ``set_transform`` are still
        rendered from the previous pose, with new frame ids.
        """
        if pose is None:
            return True
        want = self._expected_image_pose()
        if want is None:
            return abs((pose[3] - math.degrees(self._yaw) + 180.0) % 360.0 - 180.0) <= 0.1
        return self._same_pose(pose, want)

    def _tick(self) -> None:
        prev_rgb = self._rgb_frame
        prev_depth = self._depth_frame
        start = time.perf_counter()
        deadline = start + 30.0
        relaxed = False
        while time.perf_counter() < deadline:
            rgb_ready = self._rgb is not None and self._rgb_frame != prev_rgb
            depth_ready = (not self.config.grab_depth) or (
                self._depth is not None and self._depth_frame != prev_depth
            )
            if rgb_ready and depth_ready:
                rgb_pose = self._rgb_pose
                depth_pose = self._depth_pose if self.config.grab_depth else rgb_pose
                if relaxed:
                    # The large-map origin can move. Then only the yaw and the
                    # agreement of the two cameras can be checked.
                    yaw_ok = rgb_pose is None or abs(
                        (rgb_pose[3] - math.degrees(self._yaw) + 180.0) % 360.0 - 180.0) <= 0.1
                    pose_ok = yaw_ok and self._same_pose(rgb_pose, depth_pose)
                else:
                    pose_ok = (self._pose_matches(rgb_pose) and self._pose_matches(depth_pose)
                               and self._same_pose(rgb_pose, depth_pose))
                if pose_ok:
                    self._tick_cmd = (self._x, self._y, self._z, math.degrees(self._yaw))
                    self._tick_img = rgb_pose
                    return
            if not relaxed and time.perf_counter() - start > 2.0:
                relaxed = True
                self.stale_fallbacks += 1
            time.sleep(0.005)
        raise RuntimeError("CARLA camera did not return a frame at the commanded pose")

    def align_route(self, positions: np.ndarray, yaw0: float) -> tuple[np.ndarray, float]:
        """Move a route onto a Town12 road. Length and shape are unchanged."""
        self._connect()
        pos = np.asarray(positions, dtype=np.float64).copy()
        start, goal, yaw, note = self._on_road(pos[0], pos[-1], _annotation_yaw_rad(yaw0))
        self._align_i += 1
        pos = pos + (start - pos[0])
        if goal is not None:
            pos[-1] = np.asarray(goal, dtype=np.float64)
        self.aligned_yaw = float(yaw)
        self._spawn_note = note
        return pos, float(yaw)

    def reset(self, episode: Optional[Dict[str, Any]] = None) -> Observation:
        self._connect()
        start = np.zeros(3, dtype=np.float64)
        yaw0 = 0.0
        goal = None
        if episode is not None:
            positions = np.asarray(episode["pos"], dtype=np.float64)
            yaws = np.asarray(episode.get("yaw", [0.0]), dtype=np.float64).reshape(-1)
            start = positions[0].copy()
            goal = positions[-1].copy()
            yaw0 = _annotation_yaw_rad(float(yaws[0]))
        start, goal, yaw0, note = self._on_road(start, goal, yaw0)
        self._spawn_note = note
        self._goal = None if goal is None else goal.copy()
        self._x, self._y, self._z = (float(v) for v in start)
        self._yaw = float(yaw0)
        self._vx = self._vy = self._vz = 0.0
        self._contact = {}
        self._cmd_queue = []
        self._wind = self._wind_rng.normal(0.0, float(self.config.wind_mps), size=2) \
            if float(self.config.wind_mps) > 0.0 else np.zeros(2, dtype=np.float64)
        self._wind_est = self._wind.copy() if float(self.config.wind_comp_tau_s) > 0.0 else np.zeros(2)
        self._world.get_spectator().set_transform(self._transform())
        if self._rgb_cam is None:
            for _ in range(2):
                self._world.wait_for_tick(seconds=20.0)
            self._open_cameras()
        else:
            self._place_cameras()
        self._tick()
        return self._observation()

    def _on_road(self, start: np.ndarray, goal: Optional[np.ndarray], yaw0: float):
        carla = self._carla
        mp = self._world.get_map()
        loc = carla.Location(x=float(start[0]), y=float(start[1]), z=float(start[2]))
        wp = mp.get_waypoint(loc, project_to_road=True)
        dist = math.inf
        if wp is not None:
            d = wp.transform.location
            dist = math.hypot(d.x - start[0], d.y - start[1])
        if wp is not None and dist <= float(self.config.snap_road_m):
            road_z = float(wp.transform.location.z)
            z = float(start[2])
            if z < road_z + 2.0:
                z = road_z + (z if z > 2.0 else 24.0)
            start = np.array([wp.transform.location.x, wp.transform.location.y, z])
            return start, goal, yaw0, f"road waypoint, moved {dist:.0f} m"
        points = mp.get_spawn_points()
        if not points:
            raise RuntimeError(f"no spawn points on {self.config.town}")
        pick = int(self.config.seed) + int(self._align_i)
        sp = points[pick % len(points)]
        agl = float(start[2]) if 2.0 < float(start[2]) < 80.0 else 24.0
        snapped = np.array([sp.location.x, sp.location.y, sp.location.z + agl], dtype=np.float64)
        if goal is not None:
            goal = snapped + (np.asarray(goal, dtype=np.float64) - start)
        yaw0 = math.radians(float(sp.rotation.yaw))
        return snapped, goal, yaw0, f"snapped to spawn {pick % len(points)}"

    def step(self, action: np.ndarray) -> tuple[Observation, Dict[str, Any]]:
        self._connect()
        dt = 1.0 / float(self.config.step_hz)
        limits = body_delta_limits(dt)
        cap = float(self.config.max_fwd_mps)
        if cap > 0.0:
            limits = np.array(limits, copy=True)
            limits[0] = max(float(limits[0]), cap * dt)
        cmd = clip_body_delta(action, limits)
        delay = int(self.config.cmd_delay_steps)
        if delay > 0:
            self._cmd_queue.append(cmd)
            cmd = self._cmd_queue.pop(0) if len(self._cmd_queue) > delay else np.zeros_like(cmd)
        cvx, cvy, cvz_ned, _yaw_rate = body_delta_to_velocity_ned(cmd, self._yaw, dt)
        # First-order velocity response. Without it a brake command (minus the
        # current velocity) flips the sign every step and the speed never drops.
        vx, vy, vz = (float(v) for v in response_velocity(
            (self._vx, self._vy, self._vz), (cvx, cvy, -cvz_ned),
            float(self.config.vel_response), dt, float(self.config.max_accel_mps2)))
        vz_ned = -vz
        yaw0 = float(self._yaw)
        self._yaw = math.atan2(math.sin(self._yaw + float(cmd[3])), math.cos(self._yaw + float(cmd[3])))
        sigma = float(self.config.wind_mps)
        if sigma > 0.0:
            k = math.exp(-dt / max(float(self.config.wind_tau_s), 1e-6))
            self._wind = k * self._wind + sigma * math.sqrt(1.0 - k * k) * self._wind_rng.normal(size=2)
            tau = float(self.config.wind_comp_tau_s)
            if tau > 0.0:
                self._wind_est = self._wind_est + min(1.0, dt / tau) * (self._wind - self._wind_est)
        wx, wy = (float(v) for v in self._wind - self._wind_est)
        nxt = np.array([self._x + (vx + wx) * dt, self._y + (vy + wy) * dt, self._z + vz * dt], dtype=np.float64)
        here = np.array([self._x, self._y, self._z], dtype=np.float64)
        hit = self._ray(here, nxt)
        if hit is None and self.config.depth_block:
            hit = self._depth_block(here, nxt, yaw0)
        if hit is None:
            self._x, self._y, self._z = (float(v) for v in nxt)
            self._contact = {}
        else:
            self._x, self._y, self._z = hit["stop"]
            self._contact = hit
            vx = vy = vz = 0.0
        self._vx, self._vy, self._vz = vx, vy, vz
        self._place_cameras()
        self._tick()
        info = {"cmd": cmd.tolist(), "vx": vx, "vy": vy, "vz_ned": vz_ned, "spawn": self._spawn_note}
        return self._observation(), info

    def _depth_block(self, a: np.ndarray, b: np.ndarray, yaw: float) -> Optional[Dict[str, Any]]:
        if self._depth is None:
            return None
        seg = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
        seg_len = float(np.linalg.norm(seg))
        if seg_len < 0.05:
            return None
        yaw = float(yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        fwd = c * float(seg[0]) + s * float(seg[1])
        right = -s * float(seg[0]) + c * float(seg[1])
        hfov = math.radians(float(self.config.fov_deg))
        aspect = float(self.config.capture_height) / float(self.config.capture_width)
        vfov = math.degrees(2.0 * math.atan(math.tan(hfov / 2.0) * aspect))
        allow = motion_allow_m(
            self._depth, fwd, right, float(seg[2]), float(self.config.fov_deg), vfov,
            float(self.config.body_radius_m),
        )
        if seg_len <= allow:
            return None
        stop = np.asarray(a, dtype=np.float64) + seg * (max(0.0, allow) / seg_len)
        return {
            "has_collided": True,
            "object_name": "depth",
            "impact_ned": [float(stop[0]), float(stop[1]), -float(stop[2])],
            "penetration_m": 0.0,
            "time_stamp": int(time.time() * 1000),
            "stop": stop.tolist(),
        }

    def _ray(self, a: np.ndarray, b: np.ndarray) -> Optional[Dict[str, Any]]:
        carla = self._carla
        start = carla.Location(x=float(a[0]), y=float(a[1]), z=float(a[2]))
        end = carla.Location(x=float(b[0]), y=float(b[1]), z=float(b[2]))
        try:
            hits = self._world.cast_ray(start, end)
        except Exception:  # noqa: BLE001
            return None
        if not hits:
            return None
        seg = b - a
        seg_len = float(np.linalg.norm(seg))
        point = None
        stop = None
        gap = None
        for candidate in hits:
            loc = getattr(candidate, "location", candidate)
            cand = np.array([loc.x, loc.y, loc.z], dtype=np.float64)
            rel = cand - a
            dist = float(np.linalg.norm(rel))
            if dist < 0.05 or dist > seg_len + 1.0:
                continue
            if seg_len > 1e-6:
                along = float(np.dot(rel, seg) / (seg_len * seg_len))
                if along < -0.05 or along > 1.05:
                    continue
                off = float(np.linalg.norm(rel - along * seg))
                if off > 2.0:
                    continue
            if gap is None or dist < gap:
                point, stop, gap = candidate, cand, dist
        if point is None or stop is None or gap is None:
            return None
        label = str(getattr(point, "label", "carla"))
        return {
            "has_collided": True,
            "object_name": label,
            "impact_ned": [float(loc.x), float(loc.y), -float(loc.z)],
            "penetration_m": 0.0,
            "time_stamp": int(time.time() * 1000),
            "stop": (a + (stop - a) * max(0.0, (gap - self.config.body_radius_m) / max(gap, 1e-6))).tolist(),
        }

    def observe(self, *, force_depth: bool = False) -> Observation:
        del force_depth
        if self._rgb_cam is None:
            raise RuntimeError("CARLA camera is not open")
        self._place_cameras()
        self._tick()
        return self._observation()

    def observe_state(self) -> np.ndarray:
        return np.array(
            [self._x, self._y, self._z, self._vx + float(self._wind[0] - self._wind_est[0]),
             self._vy + float(self._wind[1] - self._wind_est[1]), self._vz, self._yaw],
            dtype=np.float32,
        )

    def _observation(self) -> Observation:
        if self._rgb is None:
            raise RuntimeError("CARLA RGB frame missing")
        import cv2  # type: ignore

        size = (int(self.config.width), int(self.config.height))
        rgb = self._rgb
        if (rgb.shape[1], rgb.shape[0]) != size:
            rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_LINEAR)
        depth = None
        if self._depth is not None:
            depth = self._depth
            if (depth.shape[1], depth.shape[0]) != size:
                depth = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST)
            depth = np.array(depth, dtype=np.float32, copy=True)
        return Observation(
            rgb=np.ascontiguousarray(rgb, dtype=np.uint8),
            state=self.observe_state(),
            collided=bool(self._contact),
            depth=depth,
            imu={"ang_vel": [0.0, 0.0, 0.0], "lin_acc": [0.0, 0.0, 9.8]},
            t=time.perf_counter() - self._t0,
            info={"goal": None if self._goal is None else self._goal.tolist(), "spawn": self._spawn_note},
        )

    def collision_info(self) -> Dict[str, Any]:
        if not self._contact:
            return {}
        return {k: v for k, v in self._contact.items() if k != "stop"}

    def close(self) -> None:
        for cam in (self._rgb_cam, self._depth_cam):
            if cam is None:
                continue
            try:
                cam.stop()
                cam.destroy()
            except Exception:  # noqa: BLE001
                pass
        self._rgb_cam = None
        self._depth_cam = None
        self._world = None
        self._client = None

    def __enter__(self) -> "CarlaDroneEnv":
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.close()
        return False

    @property
    def goal(self) -> Optional[np.ndarray]:
        return self._goal
