from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from cvi.basis import CVIBasis as _CVIBasis


@pytest.fixture
def default_knots() -> np.ndarray:
    """20 evenly spaced knots from -6 to 6, including 0."""
    knots = np.linspace(-6, 6, 20)
    # Ensure 0 is exactly a knot
    closest_idx = np.argmin(np.abs(knots))
    knots[closest_idx] = 0.0
    return knots


@pytest.fixture
def basis_20(default_knots: np.ndarray) -> _CVIBasis:
    """CVIBasis with 20 knots."""
    from cvi.basis import CVIBasis

    return CVIBasis(default_knots)


@pytest.fixture
def basis_10() -> _CVIBasis:
    """CVIBasis with 10 knots."""
    from cvi.basis import CVIBasis

    knots = np.linspace(-6, 6, 10)
    closest_idx = np.argmin(np.abs(knots))
    knots[closest_idx] = 0.0
    return CVIBasis(knots)
