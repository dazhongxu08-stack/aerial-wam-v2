"""Parse a Mac task and name the dog action that runs after it is accepted."""
from __future__ import annotations

from typing import Any, Dict, Tuple

# Longer phrases first so "站起来" wins over "站".
_PHRASES: Tuple[Tuple[str, str], ...] = (
    ("查询状态", "status"),
    ("当前状态", "status"),
    ("站起来", "stand"),
    ("起立", "stand"),
    ("趴下", "lie"),
    ("停下", "stop"),
    ("停止", "stop"),
    ("前进", "forward"),
    ("往前", "forward"),
    ("status", "status"),
    ("stand", "stand"),
    ("lie", "lie"),
    ("stop", "stop"),
    ("forward", "forward"),
)

ACTIONS = ("status", "stand", "lie", "stop", "forward")


def parse_task(body: Dict[str, Any]) -> Dict[str, Any]:
    """Return ``{text, action, seconds, x}``. Unknown text is rejected."""
    if not isinstance(body, dict):
        raise ValueError("body must be a JSON object")
    text = str(body.get("text") or body.get("instruction") or "").strip()
    action = str(body.get("action") or "").strip().lower()
    if not action:
        if not text:
            raise ValueError("text or action required")
        lowered = text.lower()
        for phrase, name in _PHRASES:
            if phrase in text or phrase in lowered:
                action = name
                break
        if not action:
            raise ValueError(f"unknown task: {text}")
    if action not in ACTIONS:
        raise ValueError(f"unknown action: {action}")
    seconds = float(body.get("seconds", 0.6))
    speed = float(body.get("x", 0.2))
    if action == "forward":
        if not 0.1 <= seconds <= 1.5:
            raise ValueError("forward seconds must be in [0.1, 1.5]")
        if not 0.05 <= speed <= 0.3:
            raise ValueError("forward x must be in [0.05, 0.3]")
    return {
        "text": text or action,
        "action": action,
        "seconds": seconds,
        "x": speed,
    }
