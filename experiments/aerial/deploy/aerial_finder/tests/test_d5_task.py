"""Task text maps onto one dog action."""

from aerial_finder.d5_task import parse_task


def test_chinese_and_english_task_text():
    assert parse_task({"text": "查询状态"})["action"] == "status"
    assert parse_task({"text": "请站起来"})["action"] == "stand"
    assert parse_task({"text": "趴下"})["action"] == "lie"
    assert parse_task({"instruction": "停下"})["action"] == "stop"
    assert parse_task({"text": "前进一点"})["action"] == "forward"
    assert parse_task({"action": "stand"})["action"] == "stand"


def test_unknown_task_is_rejected():
    try:
        parse_task({"text": "去找红色凳子"})
    except ValueError as exc:
        assert "unknown task" in str(exc)
    else:
        raise AssertionError("unknown task must be rejected")
    try:
        parse_task({})
    except ValueError as exc:
        assert "required" in str(exc)
    else:
        raise AssertionError("empty task must be rejected")


def test_forward_limits_stay_short_and_slow():
    spec = parse_task({"action": "forward", "seconds": 0.6, "x": 0.2})
    assert spec["seconds"] == 0.6
    assert spec["x"] == 0.2
    try:
        parse_task({"action": "forward", "seconds": 3})
    except ValueError:
        pass
    else:
        raise AssertionError("long forward must be rejected")
