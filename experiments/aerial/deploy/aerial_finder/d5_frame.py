"""Encode and decode D5 SDK samples.

The Android board copies these bytes between the dog and Wi-Fi. It does not
interpret them. Layout matches ``AmafosStreamUtils::encode_proto_frame`` in
``libpudu_d5w_client.so.2.1.6``: protobuf field 1 is the nlohmann JSON body,
field 2 is the requester identity, and a kind-2 request adds field 4.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple


# locomotion_define.h, enums start at UNDEFINED = 1.
COMMAND_INITIALIZATION = 4
COMMAND_STANDING_LOCK = 5

STATUS_UNDEFINED = 1
STATUS_UNINITIALIZED = 2
STATUS_INITIALIZED = 3
STATUS_EMERGENCY_STOP = 4
STATUS_DAMPING_MODE = 5
STATUS_STANDING_LOCK = 6
STATUS_LYING_LOCK = 7
STATUS_OMNI_TERRAIN_UNLOADED = 8
STATUS_OMNI_TERRAIN_LOADED = 9
STATUS_BODY_WEGGLE = 10

QUERY_SUCCESS = 2
COMMAND_SUCCESS = 2
COMMAND_ACTION_STARTED = 3

STATUS_NAME = {
    1: "UNDEFINED",
    2: "UNINITIALIZED",
    3: "INITIALIZED",
    4: "EMERGENCY_STOP",
    5: "DAMPING_MODE",
    6: "STANDING_LOCK",
    7: "LYING_LOCK",
    8: "OMNI_TERRAIN_UNLOADED",
    9: "OMNI_TERRAIN_LOADED",
    10: "BODY_WEGGLE",
}

COMMAND_NAME = {
    2: "EMERGENCY_STOP",
    3: "DAMPING_MODE",
    4: "INITIALIZATION",
    5: "STANDING_LOCK",
    6: "LYING_LOCK",
    7: "OMNI_TERRAIN_UNLOADED",
    8: "OMNI_TERRAIN_LOADED",
    9: "BODY_WEGGLE",
}

GEAR_NAME = {2: "LOW", 3: "MEDIUM", 4: "HIGH"}
STYLE_NAME = {2: "CRAWL", 3: "WALK"}

_NEED_INIT = frozenset((
    STATUS_UNINITIALIZED,
    STATUS_EMERGENCY_STOP,
    STATUS_DAMPING_MODE,
))


def command_json(command_type: int) -> bytes:
    """Body of ``LocomotionCommand::serialize`` for one command type."""
    if int(command_type) not in COMMAND_NAME:
        raise ValueError(f"unknown command type {command_type}")
    return json.dumps({"commandType": int(command_type)}, separators=(",", ":")).encode("utf-8")


def _bounded(value: Any, low: float, high: float, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} is not a number") from exc
    if number < low or number > high:
        raise ValueError(f"{name} is outside [{low}, {high}]")
    return number


def speed_json(x: Any, y: Any, yaw: Any) -> bytes:
    """``LocomotionSpeed::serialize``. Signs are direction; magnitude is 0 to 1."""
    body = {
        "x": _bounded(x, -1.0, 1.0, "x"),
        "y": _bounded(y, -1.0, 1.0, "y"),
        "yaw": _bounded(yaw, -1.0, 1.0, "yaw"),
    }
    return json.dumps(body, separators=(",", ":")).encode("utf-8")


def posture_json(roll: Any, pitch: Any) -> bytes:
    """``Posture::serialize``. Roll is ±0.3 rad, pitch is ±0.4 rad."""
    body = {
        "roll": _bounded(roll, -0.3, 0.3, "roll"),
        "pitch": _bounded(pitch, -0.4, 0.4, "pitch"),
    }
    return json.dumps(body, separators=(",", ":")).encode("utf-8")


def gear_json(speed_gear: int) -> bytes:
    if int(speed_gear) not in GEAR_NAME:
        raise ValueError("speed gear must be low, medium, or high")
    return json.dumps({"speedGear": int(speed_gear)}, separators=(",", ":")).encode("utf-8")


def style_json(style: int) -> bytes:
    if int(style) not in STYLE_NAME:
        raise ValueError("style must be crawl or walk")
    return json.dumps({"style": int(style)}, separators=(",", ":")).encode("utf-8")


def encode_sample(body: bytes) -> bytes:
    """Publisher sample. Kind 0 writes protobuf field 1 and nothing else."""
    return _length_delimited(0x0A, body)


def stand_plan(status: int) -> List[int]:
    """Commands that take the dog to standing lock from a queried status.

    The SDK requires initialization after power-on, emergency stop, or damping.
    Other reported states go straight to standing lock. This never emits a
    speed, emergency stop, or damping command.
    """
    if status not in STATUS_NAME or status == STATUS_UNDEFINED:
        raise ValueError(f"locomotion status {status} is not a known state")
    if status in _NEED_INIT:
        return [COMMAND_INITIALIZATION, COMMAND_STANDING_LOCK]
    return [COMMAND_STANDING_LOCK]


def _varint(value: int) -> bytes:
    if value < 0:
        raise ValueError("negative varint")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _take_varint(buf: bytes, index: int) -> Tuple[int, int]:
    value = 0
    shift = 0
    while True:
        if index >= len(buf) or shift > 63:
            raise ValueError("truncated varint")
        byte = buf[index]
        index += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, index
        shift += 7


def _length_delimited(tag: int, payload: bytes) -> bytes:
    if not payload:
        return b""
    return bytes((tag,)) + _varint(len(payload)) + payload


def _fields(buf: bytes) -> List[Tuple[int, int, Any]]:
    index = 0
    found = []
    while index < len(buf):
        key, index = _take_varint(buf, index)
        field, wire = key >> 3, key & 7
        if wire == 0:
            value, index = _take_varint(buf, index)
            found.append((field, wire, value))
        elif wire == 2:
            length, index = _take_varint(buf, index)
            end = index + length
            if end > len(buf):
                raise ValueError("truncated length-delimited field")
            found.append((field, wire, buf[index:end]))
            index = end
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
    return found


def encode_request(
    body: bytes,
    *,
    pointer: bytes,
    pid: bytes,
    machine: bytes,
    request_id: bytes,
    seq: int,
) -> bytes:
    """One ``CycloneDDSRequester::request`` sample, kind 2, seq starting at 0."""
    if len(request_id) != 4:
        raise ValueError("request id is 4 bytes")
    if seq < 0:
        raise ValueError("negative request sequence")
    nested = b"".join((
        _length_delimited(0x0A, pointer),
        _length_delimited(0x12, pid),
        _length_delimited(0x1A, machine),
        _length_delimited(0x22, request_id),
    ))
    frame = bytearray()
    frame += _length_delimited(0x0A, body)
    frame += _length_delimited(0x12, nested)
    if seq == 0:
        frame += b"\x22\x00"
    else:
        frame += _length_delimited(0x22, b"\x08" + _varint(seq))
    return bytes(frame)


def _text(payload: bytes) -> str:
    return payload.decode("utf-8")


def decode_sample(payload: bytes) -> Dict[str, Any]:
    """Decode one forwarded sample into JSON plus the requester identity."""
    parsed: Dict[str, Any] = {
        "json": None,
        "json_raw": "",
        "pointer": "",
        "pid": "",
        "machine": "",
        "request_id_hex": "",
        "seq": None,
    }
    if not payload:
        return parsed
    for field, wire, value in _fields(payload):
        if wire != 2:
            continue
        if field == 1:
            text = _text(value)
            parsed["json_raw"] = text
            try:
                parsed["json"] = json.loads(text)
            except json.JSONDecodeError:
                parsed["json"] = None
        elif field == 2:
            for inner, inner_wire, inner_value in _fields(value):
                if inner_wire != 2:
                    continue
                if inner == 1:
                    parsed["pointer"] = _text(inner_value)
                elif inner == 2:
                    parsed["pid"] = _text(inner_value)
                elif inner == 3:
                    parsed["machine"] = _text(inner_value)
                elif inner == 4:
                    parsed["request_id_hex"] = inner_value.hex()
        elif field == 4:
            parsed["seq"] = 0
            for inner, inner_wire, inner_value in _fields(value):
                if inner == 1 and inner_wire == 0:
                    parsed["seq"] = inner_value
    return parsed


def status_view(document: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Name the status integer inside a locomotion status query result."""
    if not isinstance(document, dict):
        return {"errorCode": None, "errorMsg": "", "status": None, "statusName": ""}
    status = document.get("status")
    return {
        "errorCode": document.get("errorCode"),
        "errorMsg": document.get("errorMsg") or "",
        "status": status,
        "statusName": STATUS_NAME.get(status, ""),
    }
