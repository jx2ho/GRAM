from __future__ import annotations

import numpy as np
import pytest
import cv2

from gram.core.detection import DetectionError, detect_template, find_template
from gram.core.masking import build_stability_mask, mask_path_for_template


def test_find_template_returns_exact_location() -> None:
    rng = np.random.default_rng(42)
    image = rng.integers(0, 25, size=(100, 140, 3), dtype=np.uint8)
    template = rng.integers(80, 255, size=(18, 24, 3), dtype=np.uint8)
    image[37:55, 61:85] = template

    result = find_template(image, template, "test_button.png")

    assert result.confidence == pytest.approx(1.0, abs=1e-5)
    assert (result.left, result.top) == (61, 37)
    assert result.center == (73, 46)


def test_find_template_rejects_larger_template() -> None:
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    template = np.zeros((11, 10, 3), dtype=np.uint8)

    with pytest.raises(DetectionError, match="캡처 영역보다 큽니다"):
        find_template(image, template, "too_large.png")


def test_find_template_supports_constant_black_template() -> None:
    image = np.full((30, 30, 3), 255, dtype=np.uint8)
    image[12:18, 9:17] = 0
    template = np.zeros((6, 8, 3), dtype=np.uint8)

    result = find_template(image, template, "black_area.png")

    assert result.confidence == pytest.approx(1.0, abs=1e-5)
    assert (result.left, result.top) == (9, 12)


def test_find_template_with_mask_ignores_dynamic_background() -> None:
    rng = np.random.default_rng(1234)
    ui = rng.integers(50, 255, size=(9, 13, 3), dtype=np.uint8)
    samples = []
    for _index in range(3):
        sample = rng.integers(0, 256, size=(25, 31, 3), dtype=np.uint8)
        sample[8:17, 10:23] = ui
        samples.append(sample)
    stability = build_stability_mask(samples, pixel_tolerance=0)

    image = rng.integers(0, 256, size=(80, 110, 3), dtype=np.uint8)
    target_left, target_top = 57, 32
    image[target_top + 8 : target_top + 17, target_left + 10 : target_left + 23] = ui

    result = find_template(
        image,
        samples[0],
        "dynamic_button.png",
        mask=stability.mask,
        mask_name="dynamic_button.mask.png",
    )

    assert result.confidence == pytest.approx(1.0, abs=1e-5)
    assert (result.left, result.top) == (target_left, target_top)
    assert result.mask_name == "dynamic_button.mask.png"
    assert result.mask_valid_ratio == pytest.approx(stability.valid_ratio)


def test_find_template_rejects_mask_with_too_few_valid_pixels() -> None:
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    template = np.zeros((10, 10, 3), dtype=np.uint8)
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[0, 0] = 255

    with pytest.raises(DetectionError, match="유효 픽셀이 부족"):
        find_template(image, template, "unsafe.png", mask=mask)


def test_detect_template_automatically_uses_mask_sidecar(tmp_path) -> None:
    rng = np.random.default_rng(99)
    template = rng.integers(0, 256, size=(12, 16, 3), dtype=np.uint8)
    mask = np.zeros((12, 16), dtype=np.uint8)
    mask[2:10, 3:13] = 255
    image = rng.integers(0, 256, size=(50, 70, 3), dtype=np.uint8)
    image[21:33, 34:50] = template
    template_path = tmp_path / "button.png"
    mask_path = mask_path_for_template(template_path)
    assert cv2.imwrite(str(template_path), template)
    assert cv2.imwrite(str(mask_path), mask)

    result = detect_template(image, template_path)

    assert (result.left, result.top) == (34, 21)
    assert result.mask_name == "button.mask.png"
