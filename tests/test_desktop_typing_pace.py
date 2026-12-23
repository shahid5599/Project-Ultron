"""Typed letters are spaced far enough apart for slow readers like Notepad."""

from __future__ import annotations

import sys

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows only")


def test_each_letter_is_followed_by_a_pause(monkeypatch):
    from types import SimpleNamespace

    from ultron.server import desktop_control as d

    pauses = []
    monkeypatch.setattr(d, "_user32", SimpleNamespace(SendInput=lambda *a: 1))
    monkeypatch.setattr(d.time, "sleep", pauses.append)
    d.type_text("abc")
    assert pauses == [0.02] * 3
