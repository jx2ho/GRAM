from __future__ import annotations

from unittest.mock import MagicMock

import pytest

import gram.core.input as input_module
from gram.core.input import InputError, resolve_screen_point
from gram.core.windows import ClientBounds


def test_resolve_screen_point_applies_client_origin_and_offset() -> None:
    bounds = ClientBounds(left=200, top=100, width=800, height=600)

    assert resolve_screen_point(bounds, (400, 300), (5, -10)) == (605, 390)


def test_resolve_screen_point_rejects_outside_click() -> None:
    bounds = ClientBounds(left=200, top=100, width=800, height=600)

    with pytest.raises(InputError, match="영역 밖"):
        resolve_screen_point(bounds, (799, 599), (1, 0))


def test_click_once_leaves_cursor_at_clicked_point(monkeypatch: pytest.MonkeyPatch) -> None:
    bounds = ClientBounds(left=200, top=100, width=800, height=600)
    user32 = MagicMock()
    user32.SetCursorPos.return_value = True

    monkeypatch.setattr(input_module, "get_client_bounds", lambda _hwnd: bounds)
    monkeypatch.setattr(input_module, "focus_window", lambda _hwnd: None)
    monkeypatch.setattr(input_module.ctypes, "WinDLL", lambda *_args, **_kwargs: user32)
    monkeypatch.setattr(input_module.time, "sleep", lambda _seconds: None)

    point = input_module.click_once(1234, (50, 60))

    assert point == (250, 160)
    user32.SetCursorPos.assert_called_once_with(250, 160)
    assert user32.mouse_event.call_count == 2
