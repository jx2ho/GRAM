from __future__ import annotations

import pytest

from gram.core.input import InputError, resolve_screen_point
from gram.core.windows import ClientBounds


def test_resolve_screen_point_applies_client_origin_and_offset() -> None:
    bounds = ClientBounds(left=200, top=100, width=800, height=600)

    assert resolve_screen_point(bounds, (400, 300), (5, -10)) == (605, 390)


def test_resolve_screen_point_rejects_outside_click() -> None:
    bounds = ClientBounds(left=200, top=100, width=800, height=600)

    with pytest.raises(InputError, match="영역 밖"):
        resolve_screen_point(bounds, (799, 599), (1, 0))

