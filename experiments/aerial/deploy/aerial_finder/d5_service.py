"""Mac service for the D5 Wi-Fi control plane.

The Android bridge forwards raw samples. This process encodes SDK requests,
decodes dog data, and serves the control page. A speed sample is sent only
when the page asks for one.
"""

from __future__ import annotations

import argparse
import atexit
import importlib.util
import json
import os
import shutil
import signal
import struct
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

from aerial_finder.d5_frame import (
    COMMAND_ACTION_STARTED,
    COMMAND_NAME,
    COMMAND_SUCCESS,
    QUERY_SUCCESS,
    STATUS_OMNI_TERRAIN_LOADED,
    STATUS_OMNI_TERRAIN_UNLOADED,
    STATUS_STANDING_LOCK,
    command_json,
    decode_sample,
    encode_request,
    encode_sample,
    gear_json,
    posture_json,
    speed_json,
    stand_plan,
    status_view,
    style_json,
)
from aerial_finder.d5_task import parse_task

_PAGE = Path(__file__).with_name("d5_panel.html")
_FRAME = Path("/tmp/d5-live.jpg")
_GRABBER_PID = Path("/tmp/d5-camera-grabber.pid")
_GRABBER_SRC = r"""
import os, sys, time
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|stimeout;5000000|max_delay;500000"
import cv2
url, dest = sys.argv[1], sys.argv[2]
while True:
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        time.sleep(1.0)
        continue
    misses = 0
    while misses < 30:
        ok, frame = cap.read()
        if not ok or frame is None:
            misses += 1
            time.sleep(0.05)
            continue
        misses = 0
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if not ok:
            continue
        tmp = dest + ".tmp"
        with open(tmp, "wb") as handle:
            handle.write(buf.tobytes())
        os.replace(tmp, dest)
    cap.release()
    time.sleep(0.5)
"""

_QUERY_TOPICS = {
    "status": "d5w_locomotion_status_query_request",
    "gear": "d5w_locomotion_gear_query_request",
    "style": "d5w_locomotion_style_query_request",
    "battery": "d5w_battery_query_request",
}
_COMMAND_TOPIC = "d5w_locomotion_command_request"
_PUBLISH_TOPICS = (
    "d5w_locomotion_speed",
    "d5w_locomotion_posture",
    "d5w_locomotion_gear_setting",
    "d5w_locomotion_style_setting",
)
_TELEMETRY = (
    "d5w_localization_data",
    "d5w_localization_status",
    "d5w_navigation_status",
    "d5w_imu_data",
)


def _response_topic(request_topic: str) -> str:
    if request_topic.endswith("_request"):
        return request_topic[: -len("_request")] + "_response"
    raise ValueError(request_topic)


def _listener(listener_type, store, name: str, role: str):
    class _Match(listener_type):
        def on_publication_matched(self, _writer, status) -> None:
            if role == "writer":
                store[name] = status.current_count

        def on_subscription_matched(self, _reader, status) -> None:
            if role == "reader":
                store[name] = status.current_count

        def on_offered_incompatible_qos(self, _writer, status) -> None:
            store[name + " qos"] = int(getattr(status, "last_policy_id", -1))

    return _Match()


def _bridge():
    path = Path(__file__).resolve().parent / "tools" / "d5_wifi_bridge.py"
    spec = importlib.util.spec_from_file_location("d5_wifi_bridge", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class D5Link:
    """One CycloneDDS participant on the Wi-Fi domain the Android bridge publishes."""

    def __init__(self, peer: str, iface: str = "en0", index: str = "8") -> None:
        os.environ.pop("CYCLONEDDS_URI", None)
        bridge = _bridge()
        from cyclonedds.domain import Domain, DomainParticipant
        from cyclonedds.pub import DataWriter
        from cyclonedds.sub import DataReader
        from cyclonedds.topic import Topic

        self._stream = bridge.Stream
        self._listener_type = __import__("cyclonedds.core", fromlist=["Listener"]).Listener
        self._domain = Domain(102, bridge._xml(iface, (peer,), "true", index))
        self._participant = DomainParticipant(102)
        self._lock = threading.Lock()
        self._seq = 0
        self._request_no = 1
        self._pointer = f"0x{id(self):x}".encode("ascii")
        self._pid = str(os.getpid()).encode("ascii")
        self._machine = f"mac-{uuid.getnode():012x}".encode("ascii")
        self.peer = peer
        self.matched: Dict[str, int] = {}
        self.latest: Dict[str, Dict[str, Any]] = {}
        self.queries: Dict[str, Dict[str, Any]] = {}
        self._readers = {}
        self._writers = {}
        holders = []

        def add_writer(name: str, kind: str) -> None:
            listener = _listener(self._listener_type, self.matched, name, "writer")
            holders.append(listener)
            topic = Topic(self._participant, name, self._stream)
            self._writers[name] = DataWriter(
                self._participant, topic, qos=bridge._qos(kind), listener=listener,
            )

        def add_reader(name: str, kind: str) -> None:
            listener = _listener(self._listener_type, self.matched, name, "reader")
            holders.append(listener)
            topic = Topic(self._participant, name, self._stream)
            self._readers[name] = DataReader(
                self._participant, topic, qos=bridge._qos(kind), listener=listener,
            )

        for name in list(_QUERY_TOPICS.values()) + [_COMMAND_TOPIC]:
            add_writer(name, "reliable")
            add_reader(_response_topic(name), "reliable")
        for name in _PUBLISH_TOPICS:
            add_writer(name, "besteffort")
        for name in _TELEMETRY:
            add_reader(name, "besteffort")
        self._holders = holders

    def wait_writer(self, name: str, timeout: float = 5.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.matched.get(name, 0) >= 1:
                return True
            time.sleep(0.05)
        return False

    def wait_until_command_matched(self, timeout: float = 5.0) -> bool:
        return self.wait_writer(_COMMAND_TOPIC, timeout)

    def _request_payload(self, body: bytes) -> bytes:
        request_id = struct.pack(">I", self._request_no & 0xFFFFFFFF)
        self._request_no += 1
        seq = self._seq
        self._seq += 1
        return encode_request(
            body,
            pointer=self._pointer,
            pid=self._pid,
            machine=self._machine,
            request_id=request_id,
            seq=seq,
        )

    def request(self, request_topic: str, body: bytes, timeout: float) -> Dict[str, Any]:
        response_topic = _response_topic(request_topic)
        payload = self._request_payload(body)
        request_id = decode_sample(payload)["request_id_hex"]
        with self._lock:
            reader = self._readers[response_topic]
            quiet = time.time() + 0.3
            while time.time() < quiet:
                if reader.take(20):
                    quiet = time.time() + 0.3
            self._writers[request_topic].write(self._stream(m_data=payload))
            deadline = time.time() + timeout
            while time.time() < deadline:
                for sample in reader.take(8):
                    decoded = decode_sample(bytes(sample.m_data))
                    echoed = decoded.get("request_id_hex") or ""
                    if echoed and echoed != request_id:
                        continue
                    decoded["topic"] = response_topic
                    self.latest[response_topic] = decoded
                    return decoded
                time.sleep(0.05)
        raise TimeoutError(f"no sample on {response_topic} within {timeout:.0f}s")

    def publish(self, topic: str, body: bytes, timeout: float = 5.0) -> Dict[str, Any]:
        if not self.wait_writer(topic, timeout):
            raise TimeoutError(f"Wi-Fi bridge has not subscribed to {topic}")
        payload = encode_sample(body)
        with self._lock:
            self._writers[topic].write(self._stream(m_data=payload))
        return {"topic": topic, "sent": True, "json": json.loads(body.decode("utf-8"))}

    def poll_telemetry(self) -> None:
        with self._lock:
            for name in _TELEMETRY:
                samples = self._readers[name].take(8)
                if not samples:
                    continue
                decoded = decode_sample(bytes(samples[-1].m_data))
                decoded["topic"] = name
                self.latest[name] = decoded

    def _query(self, kind: str, timeout: float) -> Dict[str, Any]:
        decoded = self.request(_QUERY_TOPICS[kind], b"", timeout)
        document = decoded.get("json") if isinstance(decoded.get("json"), dict) else {}
        view = {
            "json": document,
            "raw": decoded.get("json_raw") or "",
            "requestId": decoded.get("request_id_hex") or "",
        }
        if kind == "status":
            view.update(status_view(document))
        self.queries[kind] = view
        return view

    def status(self, timeout: float = 8.0) -> Dict[str, Any]:
        return self._query("status", timeout)

    def battery(self, timeout: float = 8.0) -> Dict[str, Any]:
        return self._query("battery", timeout)

    def gear(self, timeout: float = 8.0) -> Dict[str, Any]:
        return self._query("gear", timeout)

    def style(self, timeout: float = 8.0) -> Dict[str, Any]:
        return self._query("style", timeout)

    def command(self, command_type: int, timeout: float = 15.0) -> Dict[str, Any]:
        if not self.wait_until_command_matched():
            raise TimeoutError("Wi-Fi bridge has not subscribed to locomotion_command_request")
        decoded = self.request(_COMMAND_TOPIC, command_json(command_type), timeout)
        document = decoded.get("json") if isinstance(decoded.get("json"), dict) else {}
        result = {
            "command": COMMAND_NAME[int(command_type)],
            "commandType": int(command_type),
            "errorCode": document.get("errorCode"),
            "errorMsg": document.get("errorMsg") or "",
            "raw": decoded.get("json_raw") or "",
        }
        if result["errorCode"] not in (COMMAND_SUCCESS, COMMAND_ACTION_STARTED):
            raise RuntimeError(f"{result['command']} rejected: {result}")
        return result

    def stand(self, timeout: float = 15.0) -> Dict[str, Any]:
        current = self.status()
        if current.get("errorCode") != QUERY_SUCCESS:
            raise RuntimeError(f"status query rejected: {current}")
        steps = [self.command(command, timeout) for command in stand_plan(int(current["status"]))]
        return {"status": current, "steps": steps}

    def stop(self) -> Dict[str, Any]:
        return self.publish("d5w_locomotion_speed", speed_json(0, 0, 0))

    def execute_action(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """Run the accepted task on the dog and return the locomotion result."""
        action = spec["action"]
        if action == "status":
            return {"status": self.status(), "battery": self.battery()}
        if action == "stand":
            return self.stand()
        if action == "lie":
            return self.command(6)
        if action == "stop":
            return self.stop()
        if action != "forward":
            raise ValueError(f"unknown action: {action}")
        current = self.status()
        if current.get("errorCode") != QUERY_SUCCESS:
            raise RuntimeError(f"status query rejected: {current}")
        stood = None
        if int(current["status"]) not in (
            STATUS_STANDING_LOCK,
            STATUS_OMNI_TERRAIN_UNLOADED,
            STATUS_OMNI_TERRAIN_LOADED,
        ):
            stood = self.stand()
        gear = self.publish("d5w_locomotion_gear_setting", gear_json(2))
        moved = self.publish("d5w_locomotion_speed", speed_json(spec["x"], 0, 0))
        time.sleep(float(spec["seconds"]))
        halted = self.stop()
        after = self.status()
        return {
            "before": current,
            "stood": stood,
            "gear": gear,
            "moved": moved,
            "halted": halted,
            "after": after,
        }

    def snapshot(self) -> Dict[str, Any]:
        return {
            "peer": self.peer,
            "matched": dict(self.matched),
            "queries": self.queries,
            "telemetry": {name: self.latest.get(name) for name in _TELEMETRY if name in self.latest},
        }


def _json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def _read_body(handler: BaseHTTPRequestHandler) -> Tuple[Dict[str, Any], str]:
    try:
        length = int(handler.headers.get("Content-Length", 0))
        raw = handler.rfile.read(length) if length else b"{}"
        document = json.loads(raw or b"{}")
    except (ValueError, json.JSONDecodeError) as exc:
        return {}, str(exc)
    if not isinstance(document, dict):
        return {}, "body must be a JSON object"
    return document, ""


def _python_with_cv2() -> str:
    candidates = ["/usr/bin/python3", "/opt/homebrew/bin/python3", shutil.which("python3") or ""]
    seen = []
    for exe in candidates:
        if exe and exe not in seen:
            seen.append(exe)
    for exe in seen:
        try:
            proc = subprocess.run([exe, "-c", "import cv2"], capture_output=True, timeout=8)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if proc.returncode == 0:
            return exe
    return ""


def _stop_grabber() -> None:
    if not _GRABBER_PID.exists():
        return
    try:
        os.kill(int(_GRABBER_PID.read_text().strip()), signal.SIGTERM)
    except (OSError, ValueError):
        pass
    try:
        _GRABBER_PID.unlink()
    except OSError:
        pass


def start_grabber(peer: str) -> None:
    """Keep the latest JPEG from the Wi-Fi relay of the dog's RTSP camera."""
    exe = _python_with_cv2()
    if not exe:
        print("d5-camera opencv python not found", flush=True)
        return
    _stop_grabber()
    url = f"rtsp://{peer}:8555/camera"
    proc = subprocess.Popen(
        [exe, "-c", _GRABBER_SRC, url, str(_FRAME)],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _GRABBER_PID.write_text(str(proc.pid))
    atexit.register(_stop_grabber)
    print(f"d5-camera {url}", flush=True)


def _latest_jpeg() -> bytes:
    try:
        stat = _FRAME.stat()
    except OSError:
        return b""
    if time.time() - stat.st_mtime > 3.0:
        return b""
    try:
        return _FRAME.read_bytes()
    except OSError:
        return b""


class TaskDesk:
    """Accept one Mac task, run the dog action, and keep the result."""

    def __init__(self, link: D5Link) -> None:
        self.link = link
        self._lock = threading.Lock()
        self._busy = False
        self.latest: Optional[Dict[str, Any]] = None
        self.history: list = []

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {"busy": self._busy, "latest": self.latest, "history": list(self.history[-20:])}

    def get(self, task_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            for item in self.history:
                if item["id"] == task_id:
                    return dict(item)
        return None

    def accept(self, body: Dict[str, Any]) -> Dict[str, Any]:
        spec = parse_task(body)
        with self._lock:
            if self._busy:
                raise RuntimeError("a task is already running")
            self._busy = True
            record = {
                "id": uuid.uuid4().hex[:12],
                "accepted": True,
                "text": spec["text"],
                "action": spec["action"],
                "state": "accepted",
                "result": None,
                "error": "",
            }
            self.latest = dict(record)
        try:
            result = self.link.execute_action(spec)
            record["state"] = "done"
            record["result"] = result
        except Exception as exc:
            record["state"] = "failed"
            record["error"] = str(exc)
        with self._lock:
            self._busy = False
            self.latest = dict(record)
            self.history.append(dict(record))
        return dict(record)


def serve(link: D5Link, host: str = "127.0.0.1", port: int = 8111) -> ThreadingHTTPServer:
    desk = TaskDesk(link)
    start_grabber(link.peer)
    def _pump() -> None:
        while True:
            try:
                link.poll_telemetry()
            except Exception:
                pass
            time.sleep(0.05)

    def _queries() -> None:
        while True:
            for method in (link.status, link.battery, link.gear, link.style):
                try:
                    method(timeout=1.5)
                except Exception:
                    pass
            time.sleep(2.0)

    threading.Thread(target=_pump, name="d5-telemetry", daemon=True).start()
    threading.Thread(target=_queries, name="d5-queries", daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _reply(self, code: int, obj: Any, content_type: str = "application/json; charset=utf-8") -> None:
            body = obj if isinstance(obj, bytes) else _json_bytes(obj)
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                return self._reply(200, _PAGE.read_bytes(), "text/html; charset=utf-8")
            if path == "/snapshot.jpg":
                frame = _latest_jpeg()
                if not frame:
                    return self._reply(503, b"", "text/plain")
                return self._reply(200, frame, "image/jpeg")
            if path in ("/v1/health", "/health"):
                return self._reply(200, {"ok": True, "peer": link.peer, "matched": link.matched})
            if path == "/v1/state":
                return self._reply(200, link.snapshot())
            if path == "/v1/telemetry":
                return self._reply(200, link.latest)
            if path == "/v1/tasks":
                return self._reply(200, desk.snapshot())
            if path.startswith("/v1/tasks/"):
                task_id = path[len("/v1/tasks/"):]
                found = desk.get(task_id)
                if found is None:
                    return self._reply(404, {"error": "task not found"})
                return self._reply(200, found)
            self._reply(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            body, err = _read_body(self)
            if err:
                return self._reply(400, {"error": err})
            try:
                if path == "/v1/locomotion/command":
                    return self._reply(200, link.command(int(body["commandType"])))
                if path == "/v1/locomotion/stand":
                    return self._reply(200, link.stand())
                if path == "/v1/locomotion/speed":
                    raw = speed_json(body.get("x", 0), body.get("y", 0), body.get("yaw", 0))
                    return self._reply(200, link.publish("d5w_locomotion_speed", raw))
                if path == "/v1/locomotion/posture":
                    raw = posture_json(body.get("roll", 0), body.get("pitch", 0))
                    return self._reply(200, link.publish("d5w_locomotion_posture", raw))
                if path == "/v1/locomotion/gear":
                    raw = gear_json(int(body["speedGear"]))
                    return self._reply(200, link.publish("d5w_locomotion_gear_setting", raw))
                if path == "/v1/locomotion/style":
                    raw = style_json(int(body["style"]))
                    return self._reply(200, link.publish("d5w_locomotion_style_setting", raw))
                if path == "/v1/query/status":
                    return self._reply(200, link.status())
                if path == "/v1/query/battery":
                    return self._reply(200, link.battery())
                if path == "/v1/query/gear":
                    return self._reply(200, link.gear())
                if path == "/v1/query/style":
                    return self._reply(200, link.style())
                if path == "/v1/tasks":
                    record = desk.accept(body)
                    code = 200 if record["state"] == "done" else 409
                    return self._reply(code, record)
            except KeyError as exc:
                return self._reply(400, {"error": f"missing {exc.args[0]}"})
            except TimeoutError as exc:
                return self._reply(504, {"error": str(exc)})
            except (RuntimeError, ValueError) as exc:
                return self._reply(409, {"error": str(exc)})
            self._reply(404, {"error": "not found"})

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="D5 Wi-Fi control page")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--peer", default="192.168.2.38")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", parents=[common])
    sub.add_parser("stand", parents=[common])
    sub.add_parser("lie", parents=[common])
    serve_parser = sub.add_parser("serve", parents=[common])
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8111)
    task_parser = sub.add_parser("task", parents=[common])
    task_parser.add_argument("--text", default="")
    task_parser.add_argument("--action", default="")
    task_parser.add_argument("--host", default="127.0.0.1")
    task_parser.add_argument("--port", type=int, default=8111)
    args = parser.parse_args(argv)
    if args.cmd == "task":
        import urllib.error
        import urllib.request

        payload = json.dumps({"text": args.text, "action": args.action}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"http://{args.host}:{args.port}/v1/tasks",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=40) as resp:
                print(resp.read().decode("utf-8"), flush=True)
                return 0
        except urllib.error.HTTPError as exc:
            print(exc.read().decode("utf-8"), flush=True)
            return 1
    link = D5Link(args.peer)
    if args.cmd == "serve":
        if not link.wait_until_command_matched():
            print("d5-service waiting for the Wi-Fi bridge", flush=True)
        httpd = serve(link, args.host, args.port)
        print(f"d5-service http://{args.host}:{args.port} peer={args.peer}", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            httpd.shutdown()
        return 0
    if args.cmd == "status":
        print(json.dumps(link.status(), ensure_ascii=False), flush=True)
        return 0
    if args.cmd == "lie":
        print(json.dumps(link.command(6), ensure_ascii=False), flush=True)
        return 0
    print(json.dumps(link.stand(), ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
