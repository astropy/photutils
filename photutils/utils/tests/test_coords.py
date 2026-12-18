# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the _coords module.
"""

import numpy as np
import pytest
from numpy.testing import assert_equal

from photutils.utils._coords import apply_separation


def _apply_separation_reference(xycoords, min_separation):
    """
    Apply a minimum separation by comparing each coordinate with all
    the kept coordinates.
    """
    kept = []
    for xy in xycoords:
        if all(np.hypot(*(xy - other)) > min_separation for other in kept):
            kept.append(xy)
    return np.array(kept)


@pytest.mark.parametrize('min_separation', [0.3, 1, 2, 5.0, 12.0, 100.0])
@pytest.mark.parametrize('whole_pixels', [False, True])
def test_apply_separation(min_separation, whole_pixels):
    """
    Test apply_separation against a reference, including repeated
    coordinates and coordinates exactly at the minimum separation.
    """
    rng = np.random.default_rng(0)
    xycoords = rng.uniform(0, 30, (200, 2))
    if whole_pixels:
        xycoords = np.round(xycoords)
    expected = _apply_separation_reference(xycoords, min_separation)
    result = apply_separation(xycoords, min_separation)
    assert_equal(result, expected)

    # The first coordinates do not depend on max_coords
    for max_coords in (1, 5, 1000):
        result = apply_separation(xycoords, min_separation,
                                  max_coords=max_coords)
        assert_equal(result, expected[:max_coords])


def test_apply_separation_empty():
    """
    Test apply_separation with no coordinates.
    """
    result = apply_separation(np.empty((0, 2)), 1.0)
    assert result.shape == (0, 2)
