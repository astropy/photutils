# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the _positions module.
"""

import numpy as np
import pytest
from numpy.testing import assert_equal
from scipy.spatial.distance import pdist

from photutils.simulation._positions import (draw_separated_xycoords,
                                             make_random_xycoords)


@pytest.mark.parametrize('min_sep', [0.0, 5.7, 10.0, 17.4])
def test_make_random_xycoords(min_sep):
    """
    Test make_random_xycoords with various minimum separations.
    """
    xmin, xmax = 97, 903
    ymin, ymax = 0, 501
    n_coords = 100
    xycoords = make_random_xycoords(n_coords, (xmin, xmax), (ymin, ymax),
                                    min_separation=min_sep, rng=0)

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
    xycoords = make_random_xycoords(0, (0, 10), (0, 10), rng=0)
    assert xycoords.shape == (0, 2)


def test_make_random_xycoords_invalid_range():
    """
    Test that invalid x_range or y_range raises ValueError.
    """
    match = 'x_range and y_range must be .* with min < max'
    with pytest.raises(ValueError, match=match):
        make_random_xycoords(5, (10, 0), (0, 10), rng=0)
    with pytest.raises(ValueError, match=match):
        make_random_xycoords(5, (0, 10), (10, 0), rng=0)


def test_make_random_xycoords_crowded():
    """
    Test that the coordinates are all made if they fit, even if the
    first candidates are not enough.
    """
    for seed in range(3):
        xycoords = make_random_xycoords(260, (0, 200), (0, 200),
                                        min_separation=10, rng=seed)
        assert xycoords.shape == (260, 2)
        assert pdist(xycoords).min() > 10


def test_make_random_xycoords_crowded_small():
    """
    Test that a coordinate that can be placed only in a small part of
    the ranges is found.
    """
    # For a coordinate near the center, the other one must be in a corner
    for seed in range(20):
        xycoords = make_random_xycoords(2, (0, 10), (0, 10),
                                        min_separation=6.8, rng=seed)
        assert pdist(xycoords).min() > 6.8


@pytest.mark.parametrize('size', [2, 50, 400])
def test_make_random_xycoords_do_not_fit(size):
    """
    Test that an error is raised if the coordinates do not fit.
    """
    match = (rf'Unable to place {size} sources with a min_separation of 100 '
             r'pixels. Only \d+ could be placed')
    with pytest.raises(ValueError, match=match):
        make_random_xycoords(size, (0, 50), (10, 30), min_separation=100,
                             rng=0)


def test_draw_separated_xycoords_last_batch():
    """
    Test that the coordinates are returned if the last one is placed by
    the last batch of candidates.
    """
    # All of the candidates of a batch are at the same position, so the
    # initial draw and each of the 100 batches add one coordinate
    n_draws = 0

    def draw(size):
        nonlocal n_draws
        xycoords = np.full((size, 2), 10.0 * n_draws)
        n_draws += 1
        return xycoords

    xycoords = draw_separated_xycoords(101, draw, 5.0)
    assert n_draws == 101
    assert_equal(xycoords, 10.0 * np.arange(101)[:, None] * np.ones(2))
