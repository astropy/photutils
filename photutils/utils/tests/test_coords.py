# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the _coords module.
"""

import numpy as np
import pytest
from astropy.utils.exceptions import AstropyUserWarning
from numpy.testing import assert_equal

from photutils.utils._coords import apply_separation, make_random_xycoords


@pytest.mark.parametrize('min_sep', [0.0, 5.7, 10.0, 17.4])
def test_make_random_xycoords(min_sep):
    """
    Test make_random_xycoords with various minimum separations.
    """
    xmin, xmax = 97, 903
    ymin, ymax = 0, 501
    n_coords = 100
    xycoords = make_random_xycoords(n_coords, (xmin, xmax), (ymin, ymax),
                                    min_separation=min_sep, seed=0)

    assert xycoords.shape == (n_coords, 2)
    assert xycoords[:, 0].min() >= xmin
    assert xycoords[:, 0].max() <= xmax
    assert xycoords[:, 1].min() >= ymin
    assert xycoords[:, 1].max() <= ymax

    # Check that the minimum separation is met
    if min_sep > 0:
        dists2 = ((xycoords[:, None, 0] - xycoords[None, :, 0])**2
                  + (xycoords[:, None, 1] - xycoords[None, :, 1])**2)
        dists2 = dists2[dists2 > 0]
        assert dists2.min() >= min_sep**2


def test_make_random_xycoords_size_zero():
    """
    Test that size=0 returns an empty array with shape (0, 2).
    """
    xycoords = make_random_xycoords(0, (0, 10), (0, 10), seed=0)
    assert xycoords.shape == (0, 2)


def test_make_random_xycoords_invalid_range():
    """
    Test that invalid x_range or y_range raises ValueError.
    """
    match = 'x_range and y_range must be .* with min < max'
    with pytest.raises(ValueError, match=match):
        make_random_xycoords(5, (10, 0), (0, 10), seed=0)
    with pytest.raises(ValueError, match=match):
        make_random_xycoords(5, (0, 10), (10, 0), seed=0)


def test_make_random_xycoords_crowded():
    """
    Test that a warning is issued when coordinates are too crowded.
    """
    match = 'coordinates within the given shape and minimum separation'
    with pytest.warns(AstropyUserWarning, match=match):
        make_random_xycoords(50, (0, 50), (10, 30), min_separation=10, seed=0)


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
