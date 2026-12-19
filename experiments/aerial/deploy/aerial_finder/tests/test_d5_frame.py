"""Byte layout of the D5 request frame decoded on the Mac."""

from pathlib import Path

from aerial_finder.d5_frame import (
    COMMAND_INITIALIZATION,
    COMMAND_NAME,
    COMMAND_STANDING_LOCK,
    STATUS_DAMPING_MODE,
    STATUS_EMERGENCY_STOP,
    STATUS_INITIALIZED,
    STATUS_LYING_LOCK,
    STATUS_STANDING_LOCK,
    STATUS_UNINITIALIZED,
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

_IDENTITY = dict(
    pointer=b"0x1",
    pid=b"7",
    machine=b"ab",
    request_id=b"\x11\x22\x33\x44",
)


def test_status_query_omits_empty_json_and_keeps_kind2():
    raw = encode_request(b"", seq=0, **_IDENTITY)
    assert raw == bytes.fromhex(
        "12 12"
        " 0a 03 307831"
        " 12 01 37"
        " 1a 02 6162"
        " 22 04 11223344"
        " 22 00"
    )


def test_standing_lock_frame_is_command_type_5():
    body = command_json(COMMAND_STANDING_LOCK)
    assert body == b'{"commandType":5}'
    raw = encode_request(body, seq=0, **_IDENTITY)
    assert raw.startswith(bytes.fromhex("0a 11") + body)
    decoded = decode_sample(raw)
    assert decoded["json"] == {"commandType": 5}
    assert decoded["pointer"] == "0x1"
    assert decoded["pid"] == "7"
    assert decoded["machine"] == "ab"
    assert decoded["request_id_hex"] == "11223344"
    assert decoded["seq"] == 0


def test_second_request_writes_the_sequence_counter():
    raw = encode_request(b"", seq=1, **_IDENTITY)
    assert raw.endswith(bytes.fromhex("22 02 08 01"))
    assert decode_sample(raw)["seq"] == 1


def test_telemetry_is_field1_json_only():
    body = b'{"statusInfo":2,"statusLevel":4}'
    raw = bytes.fromhex("0a 20") + body
    decoded = decode_sample(raw)
    assert decoded["json"] == {"statusInfo": 2, "statusLevel": 4}
    assert decoded["seq"] is None
    assert decoded["pointer"] == ""


def test_status_view_names_the_enum():
    assert status_view({"errorCode": 2, "errorMsg": "", "status": 6})["statusName"] == "STANDING_LOCK"


def test_stand_plan_initializes_only_when_the_sdk_requires_it():
    assert stand_plan(STATUS_UNINITIALIZED) == [COMMAND_INITIALIZATION, COMMAND_STANDING_LOCK]
    assert stand_plan(STATUS_EMERGENCY_STOP) == [COMMAND_INITIALIZATION, COMMAND_STANDING_LOCK]
    assert stand_plan(STATUS_DAMPING_MODE) == [COMMAND_INITIALIZATION, COMMAND_STANDING_LOCK]
    assert stand_plan(STATUS_INITIALIZED) == [COMMAND_STANDING_LOCK]
    assert stand_plan(STATUS_LYING_LOCK) == [COMMAND_STANDING_LOCK]
    assert stand_plan(STATUS_STANDING_LOCK) == [COMMAND_STANDING_LOCK]
    assert COMMAND_INITIALIZATION == 4
    assert 2 not in stand_plan(STATUS_INITIALIZED)
    assert 3 not in stand_plan(STATUS_INITIALIZED)


def test_every_command_and_the_publisher_samples():
    assert command_json(6) == b'{"commandType":6}'
    assert set(COMMAND_NAME) == {2, 3, 4, 5, 6, 7, 8, 9}
    speed = speed_json(0, 0, 0)
    assert speed == b'{"x":0.0,"y":0.0,"yaw":0.0}'
    assert encode_sample(speed) == bytes.fromhex("0a 1b") + speed
    assert decode_sample(encode_sample(speed))["json"]["yaw"] == 0.0
    assert posture_json(0.1, -0.2) == b'{"roll":0.1,"pitch":-0.2}'
    assert gear_json(3) == b'{"speedGear":3}'
    assert style_json(2) == b'{"style":2}'
    try:
        speed_json(2, 0, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("speed above 1 must be rejected")


def test_panel_exposes_every_command_and_data_topic():
    html = Path(__file__).resolve().parents[1].joinpath("d5_panel.html").read_text(encoding="utf-8")
    for command_type in COMMAND_NAME:
        assert f", {command_type}," in html
    for label in ("趴下", "站起来", "紧急停止", "D5 Ground Console"):
        assert label in html
    assert "<kbd>W</kbd>" in html and "<kbd>A</kbd>" in html
    assert "/snapshot.jpg" in html
    for topic in ("d5w_localization_data", "d5w_imu_data", "d5w_navigation_status"):
        assert topic in html
