# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the isophote test helpers.
"""

import pytest

from photutils.isophote.tests.helpers import make_test_image


@pytest.mark.parametrize(('x_center', 'y_center'),
                         [(30, 60), (None, 60), (30, None)])
def test_make_test_image_center(x_center, y_center):
    """
    Test that the image has no spike at its center pixel, which is
    replaced with an interpolated value, for an image that is not
    square and a center off its diagonal.
    """
    nx = 120
    ny = 90
    data = make_test_image(nx=nx, ny=ny, x_center=x_center, y_center=y_center,
                           seed=0)
    assert data.shape == (ny, nx)
    xcen = nx // 2 if x_center is None else x_center
    ycen = ny // 2 if y_center is None else y_center
    neighbors = [data[ycen, xcen - 1], data[ycen, xcen + 1],
                 data[ycen - 1, xcen], data[ycen + 1, xcen]]
    assert data.max() == max(neighbors)
    assert min(neighbors) < data[ycen, xcen] < max(neighbors)
