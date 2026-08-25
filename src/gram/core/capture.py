from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import mss
import numpy as np

from gram.core.windows import ClientBounds, get_client_bounds


class CaptureError(RuntimeError):
    """Raised when a client-area capture fails."""


@dataclass(frozen=True)
class CaptureResult:
    image: np.ndarray
    bounds: ClientBounds


def capture_client(hwnd: int) -> CaptureResult:
    """Capture only the selected window's visible client area as BGR pixels."""
    bounds = get_client_bounds(hwnd)
    monitor = {
        "left": bounds.left,
        "top": bounds.top,
        "width": bounds.width,
        "height": bounds.height,
    }
    try:
        with mss.mss() as screen:
            bgra = np.asarray(screen.grab(monitor))
    except (mss.exception.ScreenShotError, OSError) as exc:
        raise CaptureError(f"선택한 창을 캡처하지 못했습니다: {exc}") from exc
    if bgra.size == 0:
        raise CaptureError("캡처 결과가 비어 있습니다.")
    return CaptureResult(image=bgra[:, :, :3].copy(), bounds=bounds)


def save_capture(image: np.ndarray, output_path: Path) -> Path:
    """Save an image while supporting non-ASCII Windows paths."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    extension = output_path.suffix or ".png"
    success, encoded = cv2.imencode(extension, image)
    if not success:
        raise CaptureError(f"캡처 이미지를 인코딩하지 못했습니다: {output_path}")
    try:
        encoded.tofile(str(output_path))
    except OSError as exc:
        raise CaptureError(f"캡처 이미지를 저장하지 못했습니다: {exc}") from exc
    return output_path.resolve()

