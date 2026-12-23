"""Lightweight Linux Mint (X11) desktop control using xdotool, wmctrl, and scrot."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any


def _run(cmd: list[str], timeout: int = 5) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def available_tools() -> dict[str, bool]:
    return {t: shutil.which(t) is not None for t in ("xdotool", "wmctrl", "scrot", "xclip")}


def list_windows() -> list[dict[str, str]]:
    res = _run(["wmctrl", "-l"])
    windows: list[dict[str, str]] = []
    for line in res.stdout.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4:
            windows.append({"id": parts[0], "desktop": parts[1], "title": parts[3]})
    return windows


def app_window(name: str) -> str | None:
    needle = name.lower()
    for win in list_windows():
        if needle in win["title"].lower():
            return win["id"]
    return None


def focus(window_id: str) -> bool:
    return _run(["wmctrl", "-ia", window_id]).returncode == 0


def active_window_id() -> str:
    return _run(["xdotool", "getactivewindow"]).stdout.strip()


def press(combo: str) -> None:
    normalized = combo.replace("win", "super").replace("enter", "Return")
    _run(["xdotool", "key", "--clearmodifiers", normalized])


def type_text(text: str, delay_ms: int = 12) -> None:
    _run(["xdotool", "type", "--clearmodifiers", "--delay", str(delay_ms), text])


def click_at(x: int, y: int, *, double: bool = False, right: bool = False) -> None:
    button = "3" if right else "1"
    args = ["xdotool", "mousemove", "--sync", str(x), str(y), "click"]
    if double:
        args.extend(["--repeat", "2", "--delay", "80"])
    args.append(button)
    _run(args)


def scroll(x: int, y: int, direction: str, steps: int = 3) -> None:
    button = "4" if direction.lower() == "up" else "5"
    _run(["xdotool", "mousemove", "--sync", str(x), str(y), "click", "--repeat", str(steps), button])


def drag(start: tuple[int, int], end: tuple[int, int]) -> None:
    _run([
        "xdotool", "mousemove", "--sync", str(start[0]), str(start[1]),
        "mousedown", "1",
        "mousemove", "--sync", str(end[0]), str(end[1]),
        "mouseup", "1",
    ])


def capture_screen(out_path: str = "/tmp/ultron_screen.png", active_only: bool = False) -> Path:
    target = Path(out_path)
    if target.exists():
        target.unlink()
    cmd = ["scrot", "-u", str(target)] if active_only else ["scrot", str(target)]
    res = _run(cmd, timeout=10)
    if res.returncode != 0 or not target.exists():
        raise RuntimeError(f"scrot failed: {res.stderr.strip()}")
    return target


# -- Ultron brain tool contract ---------------------------------------------------

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "linux_list_windows",
            "description": "List open desktop windows on Linux Mint.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "linux_focus_window",
            "description": "Bring an open Linux window to the front by title substring.",
            "parameters": {
                "type": "object",
                "properties": {"title": {"type": "string"}},
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "linux_click",
            "description": "Click at screen coordinates (x, y) on Linux.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "double": {"type": "boolean"},
                    "right": {"type": "boolean"},
                },
                "required": ["x", "y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "linux_type",
            "description": "Type text into the currently focused Linux window.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "linux_press",
            "description": "Press a key or hotkey combo (e.g. 'ctrl+l', 'Return', 'alt+Tab').",
            "parameters": {
                "type": "object",
                "properties": {"combo": {"type": "string"}},
                "required": ["combo"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "linux_screenshot",
            "description": "Capture the current screen or active window to a PNG file.",
            "parameters": {
                "type": "object",
                "properties": {"active_only": {"type": "boolean"}},
            },
        },
    },
]

NAMES = {t["function"]["name"] for t in TOOLS}


def execute(action: str, args: dict[str, Any]) -> str:
    if action == "linux_list_windows":
        wins = list_windows()
        return "\n".join(f"{w['id']} | {w['title']}" for w in wins) or "No open windows."
    if action == "linux_focus_window":
        wid = app_window(args["title"])
        if not wid:
            return f"Window matching '{args['title']}' not found."
        return f"Focused {args['title']}" if focus(wid) else f"Failed to focus {args['title']}"
    if action == "linux_click":
        click_at(
            int(args["x"]),
            int(args["y"]),
            double=bool(args.get("double", False)),
            right=bool(args.get("right", False)),
        )
        return f"Clicked ({args['x']}, {args['y']})"
    if action == "linux_type":
        type_text(str(args["text"]))
        return "Typed text."
    if action == "linux_press":
        press(str(args["combo"]))
        return f"Pressed {args['combo']}"
    if action == "linux_screenshot":
        path = capture_screen(active_only=bool(args.get("active_only", False)))
        return f"Saved screenshot to {path}"
    return f"Unknown Linux desktop action: {action}"


def run(name: str, args: dict[str, Any], said: str = "") -> str:
    return execute(name, args)
