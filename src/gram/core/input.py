from __future__ import annotations

import ctypes
import time
from ctypes import wintypes

from gram.core.windows import ClientBounds, WindowError, focus_window, get_client_bounds


class InputError(RuntimeError):
    """Raised when a click would be unsafe or cannot be sent."""


def resolve_screen_point(
    bounds: ClientBounds,
    relative_point: tuple[int, int],
    offset: tuple[int, int] = (0, 0),
) -> tuple[int, int]:
    """Validate a client-relative point and convert it to screen coordinates."""
    relative_x = relative_point[0] + offset[0]
    relative_y = relative_point[1] + offset[1]
    if not (0 <= relative_x < bounds.width and 0 <= relative_y < bounds.height):
        raise InputError("클릭 좌표가 선택한 창의 클라이언트 영역 밖입니다.")
    return bounds.left + relative_x, bounds.top + relative_y


def click_once(
    hwnd: int,
    relative_point: tuple[int, int],
    offset: tuple[int, int] = (0, 0),
    expected_bounds: ClientBounds | None = None,
) -> tuple[int, int]:
    """Focus the selected window and send exactly one physical left click."""
    try:
        bounds = get_client_bounds(hwnd)
        if expected_bounds is not None and bounds != expected_bounds:
            raise InputError(
                "탐지 후 창 위치 또는 크기가 바뀌어 클릭을 중단했습니다."
            )
        screen_point = resolve_screen_point(bounds, relative_point, offset)
        focus_window(hwnd)
    except WindowError as exc:
        raise InputError(str(exc)) from exc

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    user32.GetCursorPos.restype = wintypes.BOOL
    user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
    user32.SetCursorPos.restype = wintypes.BOOL
    user32.mouse_event.argtypes = [
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_size_t,
    ]

    original = wintypes.POINT()
    has_original = bool(user32.GetCursorPos(ctypes.byref(original)))
    if not user32.SetCursorPos(*screen_point):
        raise InputError("마우스 커서를 탐지 좌표로 이동하지 못했습니다.")

    mouseeventf_leftdown = 0x0002
    mouseeventf_leftup = 0x0004
    try:
        user32.mouse_event(mouseeventf_leftdown, 0, 0, 0, 0)
        user32.mouse_event(mouseeventf_leftup, 0, 0, 0, 0)
        time.sleep(0.05)
    finally:
        if has_original:
            user32.SetCursorPos(original.x, original.y)
    return screen_point
