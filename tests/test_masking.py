from __future__ import annotations

import numpy as np
import pytest

from gram.core.masking import MaskError, build_stability_mask


def _dynamic_samples() -> tuple[list[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(20260825)
    ui = rng.integers(60, 255, size=(10, 14, 3), dtype=np.uint8)
    samples: list[np.ndarray] = []
    for _index in range(4):
        sample = rng.integers(0, 256, size=(28, 36, 3), dtype=np.uint8)
        sample[9:19, 11:25] = ui
        samples.append(sample)
    return samples, ui


def test_build_stability_mask_keeps_ui_and_removes_dynamic_background() -> None:
    samples, _ui = _dynamic_samples()

    result = build_stability_mask(samples, pixel_tolerance=0)

    assert result.sample_count == 4
    assert np.all(result.mask[9:19, 11:25] == 255)
    assert np.count_nonzero(result.mask[:8]) == 0
    assert result.valid_ratio == pytest.approx(140 / (28 * 36))


def test_build_stability_mask_rejects_mismatched_sample_size() -> None:
    samples, _ui = _dynamic_samples()
    samples[-1] = np.zeros((27, 36, 3), dtype=np.uint8)

    with pytest.raises(MaskError, match="크기가 첫 샘플과 다릅니다"):
        build_stability_mask(samples)


def test_build_stability_mask_rejects_too_few_samples() -> None:
    samples, _ui = _dynamic_samples()

    with pytest.raises(MaskError, match="3~5개"):
        build_stability_mask(samples[:2])


def test_build_stability_mask_rejects_insufficient_stable_pixels() -> None:
    rng = np.random.default_rng(7)
    samples = [
        rng.integers(0, 256, size=(24, 30, 3), dtype=np.uint8)
        for _index in range(3)
    ]

    with pytest.raises(MaskError, match="안정 픽셀이 부족"):
        build_stability_mask(samples, pixel_tolerance=0)
