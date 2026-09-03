from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from gram.core.masking import (
    MaskError,
    load_mask,
    mask_path_for_template,
    validate_mask,
)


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
    mask_name: str | None = None
    mask_valid_ratio: float | None = None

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


def find_template(
    image: np.ndarray,
    template: np.ndarray,
    name: str,
    mask: np.ndarray | None = None,
    mask_name: str | None = None,
) -> MatchResult:
    """Find the single best template match in a BGR screenshot."""
    if image.ndim != 3 or template.ndim != 3:
        raise DetectionError("캡처와 템플릿은 BGR 컬러 이미지여야 합니다.")
    image_height, image_width = image.shape[:2]
    template_height, template_width = template.shape[:2]
    if template_width > image_width or template_height > image_height:
        raise DetectionError("템플릿 이미지가 캡처 영역보다 큽니다.")

    mask_valid_ratio: float | None = None
    if mask is not None:
        try:
            mask_valid_ratio = validate_mask(mask, template.shape)
        except MaskError as exc:
            raise DetectionError(str(exc)) from exc
        masked_pixels = template[mask > 0]
        method = (
            cv2.TM_SQDIFF
            if float(np.std(masked_pixels)) < 1e-6
            else cv2.TM_CCOEFF_NORMED
        )
        scores = cv2.matchTemplate(image, template, method, mask=mask)
        if method == cv2.TM_SQDIFF:
            finite_scores = np.where(np.isfinite(scores), scores, np.inf)
            flat_index = int(np.argmin(finite_scores))
            location = tuple(int(value) for value in np.unravel_index(flat_index, scores.shape)[::-1])
            min_score = float(finite_scores.flat[flat_index])
            valid_values = int(np.count_nonzero(mask)) * template.shape[2]
            max_squared_error = 255.0**2 * valid_values
            confidence = 1.0 - min_score / max_squared_error
        else:
            finite_scores = np.where(np.isfinite(scores), scores, -np.inf)
            flat_index = int(np.argmax(finite_scores))
            location = tuple(int(value) for value in np.unravel_index(flat_index, scores.shape)[::-1])
            confidence = float(finite_scores.flat[flat_index])
    elif float(np.std(template)) < 1e-6:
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
        mask_name=mask_name if mask is not None else None,
        mask_valid_ratio=mask_valid_ratio,
    )


def detect_template(
    image: np.ndarray,
    template_path: Path,
    mask_path: Path | None = None,
) -> MatchResult:
    template = load_template(template_path)
    resolved_mask_path = mask_path
    if resolved_mask_path is None:
        sidecar_path = mask_path_for_template(template_path)
        if sidecar_path.is_file():
            resolved_mask_path = sidecar_path
    if resolved_mask_path is None:
        return find_template(image, template, template_path.name)
    try:
        mask = load_mask(resolved_mask_path)
    except MaskError as exc:
        raise DetectionError(str(exc)) from exc
    return find_template(
        image,
        template,
        template_path.name,
        mask=mask,
        mask_name=resolved_mask_path.name,
    )
