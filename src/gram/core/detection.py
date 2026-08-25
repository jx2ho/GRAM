from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


class DetectionError(RuntimeError):
    """Raised when template matching cannot be performed."""


@dataclass(frozen=True)
class MatchResult:
    template_name: str
    confidence: float
    left: int
    top: int
    width: int
    height: int

    @property
    def center(self) -> tuple[int, int]:
        return self.left + self.width // 2, self.top + self.height // 2


def load_template(path: Path) -> np.ndarray:
    if not path.is_file():
        raise DetectionError(f"템플릿 파일을 찾을 수 없습니다: {path}")
    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
    except OSError as exc:
        raise DetectionError(f"템플릿 파일을 읽지 못했습니다: {exc}") from exc
    template = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if template is None:
        raise DetectionError(f"지원하지 않거나 손상된 이미지입니다: {path}")
    return template


def find_template(image: np.ndarray, template: np.ndarray, name: str) -> MatchResult:
    """Find the single best template match in a BGR screenshot."""
    if image.ndim != 3 or template.ndim != 3:
        raise DetectionError("캡처와 템플릿은 BGR 컬러 이미지여야 합니다.")
    image_height, image_width = image.shape[:2]
    template_height, template_width = template.shape[:2]
    if template_width > image_width or template_height > image_height:
        raise DetectionError("템플릿 이미지가 캡처 영역보다 큽니다.")

    if float(np.std(template)) < 1e-6:
        scores = cv2.matchTemplate(image, template, cv2.TM_SQDIFF)
        min_score, _max_score, min_location, _max_location = cv2.minMaxLoc(scores)
        max_squared_error = 255.0**2 * template.size
        confidence = 1.0 - float(min_score) / max_squared_error
        location = min_location
    else:
        scores = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
        _min_score, max_score, _min_location, max_location = cv2.minMaxLoc(scores)
        confidence = float(max_score)
        location = max_location

    if not np.isfinite(confidence):
        raise DetectionError("템플릿 매칭 신뢰도를 계산하지 못했습니다.")
    return MatchResult(
        template_name=name,
        confidence=max(0.0, min(1.0, confidence)),
        left=int(location[0]),
        top=int(location[1]),
        width=template_width,
        height=template_height,
    )


def detect_template(image: np.ndarray, template_path: Path) -> MatchResult:
    return find_template(image, load_template(template_path), template_path.name)
