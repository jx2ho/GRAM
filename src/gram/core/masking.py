from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


MIN_MASK_SAMPLES = 3
MAX_MASK_SAMPLES = 5
DEFAULT_PIXEL_TOLERANCE = 12
DEFAULT_MIN_VALID_RATIO = 0.05
DEFAULT_MIN_COMPONENT_PIXELS = 4


class MaskError(RuntimeError):
    """Raised when a stability mask cannot be created or used safely."""


@dataclass(frozen=True)
class StabilityMask:
    mask: np.ndarray
    sample_count: int
    valid_pixels: int
    total_pixels: int

    @property
    def valid_ratio(self) -> float:
        return self.valid_pixels / self.total_pixels


def mask_path_for_template(template_path: Path) -> Path:
    """Return the optional mask sidecar path for a template image."""
    return template_path.with_name(f"{template_path.stem}.mask.png")


def sample_dir_for_template(template_path: Path) -> Path:
    """Return the directory used to retain a template's source samples."""
    return template_path.with_name(f"{template_path.stem}.samples")


def build_stability_mask(
    samples: Sequence[np.ndarray],
    *,
    pixel_tolerance: int = DEFAULT_PIXEL_TOLERANCE,
    min_valid_ratio: float = DEFAULT_MIN_VALID_RATIO,
    min_component_pixels: int = DEFAULT_MIN_COMPONENT_PIXELS,
) -> StabilityMask:
    """Build a binary mask from pixels that remain stable across all samples."""
    if not MIN_MASK_SAMPLES <= len(samples) <= MAX_MASK_SAMPLES:
        raise MaskError(
            f"마스크 샘플은 {MIN_MASK_SAMPLES}~{MAX_MASK_SAMPLES}개여야 합니다."
        )
    if not 0 <= pixel_tolerance <= 255:
        raise MaskError("픽셀 허용 오차는 0~255 사이여야 합니다.")
    if not 0.0 < min_valid_ratio <= 1.0:
        raise MaskError("최소 유효 픽셀 비율은 0보다 크고 1 이하여야 합니다.")
    if min_component_pixels < 1:
        raise MaskError("최소 연결 영역 크기는 1 이상이어야 합니다.")

    first_shape = samples[0].shape
    if len(first_shape) != 3 or first_shape[2] != 3:
        raise MaskError("샘플은 BGR 컬러 이미지여야 합니다.")
    for index, sample in enumerate(samples, start=1):
        if sample.shape != first_shape:
            raise MaskError(
                f"샘플 {index}의 크기가 첫 샘플과 다릅니다: "
                f"{sample.shape} != {first_shape}"
            )
        if sample.dtype != np.uint8:
            raise MaskError(f"샘플 {index}은 8비트 이미지여야 합니다.")

    stacked = np.stack(samples).astype(np.int16, copy=False)
    channel_variation = np.ptp(stacked, axis=0)
    stable_pixels = np.max(channel_variation, axis=2) <= pixel_tolerance
    mask = stable_pixels.astype(np.uint8) * 255
    mask = _remove_small_components(mask, min_component_pixels)

    valid_pixels = int(np.count_nonzero(mask))
    total_pixels = int(mask.size)
    valid_ratio = valid_pixels / total_pixels
    if valid_pixels == 0 or valid_ratio < min_valid_ratio:
        raise MaskError(
            "안정 픽셀이 부족해 안전한 마스크를 만들 수 없습니다: "
            f"유효 비율={valid_ratio:.2%}, 최소={min_valid_ratio:.2%}"
        )
    return StabilityMask(
        mask=mask,
        sample_count=len(samples),
        valid_pixels=valid_pixels,
        total_pixels=total_pixels,
    )


def validate_mask(
    mask: np.ndarray,
    template_shape: tuple[int, ...],
    *,
    min_valid_ratio: float = DEFAULT_MIN_VALID_RATIO,
) -> float:
    """Validate a mask against a template and return its active-pixel ratio."""
    if mask.ndim != 2:
        raise MaskError("마스크는 단일 채널 이미지여야 합니다.")
    if mask.shape != template_shape[:2]:
        raise MaskError(
            "마스크 크기가 템플릿과 다릅니다: "
            f"{mask.shape} != {template_shape[:2]}"
        )
    valid_pixels = int(np.count_nonzero(mask))
    valid_ratio = valid_pixels / mask.size
    if valid_pixels == 0 or valid_ratio < min_valid_ratio:
        raise MaskError(
            "마스크 유효 픽셀이 부족합니다: "
            f"유효 비율={valid_ratio:.2%}, 최소={min_valid_ratio:.2%}"
        )
    return valid_ratio


def load_mask(path: Path) -> np.ndarray:
    if not path.is_file():
        raise MaskError(f"마스크 파일을 찾을 수 없습니다: {path}")
    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
    except OSError as exc:
        raise MaskError(f"마스크 파일을 읽지 못했습니다: {exc}") from exc
    mask = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise MaskError(f"지원하지 않거나 손상된 마스크입니다: {path}")
    return np.where(mask > 0, 255, 0).astype(np.uint8)


def _remove_small_components(mask: np.ndarray, min_pixels: int) -> np.ndarray:
    component_count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    cleaned = np.zeros_like(mask)
    for label in range(1, component_count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area >= min_pixels:
            cleaned[labels == label] = 255
    return cleaned
