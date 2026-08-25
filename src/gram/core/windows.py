from __future__ import annotations

import ctypes
import sys
import time
from dataclasses import dataclass
from ctypes import wintypes


class WindowError(RuntimeError):
    """Raised when a target window cannot be used safely."""


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str


@dataclass(frozen=True)
class ClientBounds:
    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height


def _require_windows() -> None:
    if sys.platform != "win32":
        raise WindowError("G.R.A.M. v0.1은 Windows에서만 실행할 수 있습니다.")


def _user32() -> ctypes.WinDLL:
    _require_windows()
    return ctypes.WinDLL("user32", use_last_error=True)


def enable_dpi_awareness() -> None:
    """Keep Win32 coordinates aligned with physical capture pixels."""
    _require_windows()
    try:
        shcore = ctypes.WinDLL("shcore", use_last_error=True)
        shcore.SetProcessDpiAwareness.argtypes = [ctypes.c_int]
        shcore.SetProcessDpiAwareness.restype = ctypes.c_long
        shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        user32 = _user32()
        user32.SetProcessDPIAware()


def list_windows() -> list[WindowInfo]:
    """Return visible, titled top-level Windows windows."""
    user32 = _user32()
    enum_proc_type = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HWND, wintypes.LPARAM
    )
    windows: list[WindowInfo] = []

    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int

    @enum_proc_type
    def callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buffer = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buffer, length + 1)
        title = buffer.value.strip()
        if title:
            windows.append(WindowInfo(hwnd=int(hwnd), title=title))
        return True

    user32.EnumWindows.argtypes = [enum_proc_type, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL
    if not user32.EnumWindows(callback, 0):
        raise WindowError("실행 중인 창 목록을 조회하지 못했습니다.")
    return windows


def get_client_bounds(hwnd: int) -> ClientBounds:
    """Get the fully visible on-screen client rectangle for a window."""
    user32 = _user32()
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetClientRect.restype = wintypes.BOOL
    user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    user32.ClientToScreen.restype = wintypes.BOOL

    if not user32.IsWindow(hwnd):
        raise WindowError("선택한 창이 더 이상 존재하지 않습니다.")
    if not user32.IsWindowVisible(hwnd):
        raise WindowError("선택한 창이 보이지 않습니다.")
    if user32.IsIconic(hwnd):
        raise WindowError("최소화된 창은 캡처할 수 없습니다.")

    rect = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        raise WindowError("선택한 창의 클라이언트 영역을 가져오지 못했습니다.")
    width = rect.right - rect.left
    height = rect.bottom - rect.top
    if width <= 0 or height <= 0:
        raise WindowError("선택한 창의 클라이언트 영역 크기가 올바르지 않습니다.")

    origin = wintypes.POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(origin)):
        raise WindowError("창 내부 좌표를 화면 좌표로 변환하지 못했습니다.")

    bounds = ClientBounds(origin.x, origin.y, width, height)
    _validate_inside_virtual_screen(bounds, user32)
    return bounds


def _validate_inside_virtual_screen(bounds: ClientBounds, user32: ctypes.WinDLL) -> None:
    sm_xvirtualscreen = 76
    sm_yvirtualscreen = 77
    sm_cxvirtualscreen = 78
    sm_cyvirtualscreen = 79
    left = user32.GetSystemMetrics(sm_xvirtualscreen)
    top = user32.GetSystemMetrics(sm_yvirtualscreen)
    right = left + user32.GetSystemMetrics(sm_cxvirtualscreen)
    bottom = top + user32.GetSystemMetrics(sm_cyvirtualscreen)
    if (
        bounds.left < left
        or bounds.top < top
        or bounds.right > right
        or bounds.bottom > bottom
    ):
        raise WindowError("선택한 창이 화면 밖에 걸쳐 있어 안전하게 캡처할 수 없습니다.")


def focus_window(hwnd: int) -> None:
    """Bring the selected window forward and verify that it received focus."""
    user32 = _user32()
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.SetForegroundWindow(hwnd)
    time.sleep(0.15)
    if int(user32.GetForegroundWindow() or 0) != hwnd:
        raise WindowError(
            "선택한 창을 전면으로 가져오지 못해 클릭을 중단했습니다. "
            "창을 직접 활성화한 뒤 다시 시도하세요."
        )
