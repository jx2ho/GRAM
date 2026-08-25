from __future__ import annotations

import pytest

from gram.gui import fit_dimensions


def test_fit_dimensions_keeps_small_image_at_original_size() -> None:
    assert fit_dimensions(640, 360, 1000, 560) == (640, 360, 1.0)


def test_fit_dimensions_scales_large_image_proportionally() -> None:
    width, height, scale = fit_dimensions(1920, 1080, 1000, 560)

    assert (width, height) == (996, 560)
    assert scale == pytest.approx(560 / 1080)

