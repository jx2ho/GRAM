from __future__ import annotations

import numpy as np
import pytest

from gram.core.detection import DetectionError, find_template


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
