# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the footprints module.
"""

import numpy as np
import pytest
from numpy.testing import assert_equal

from photutils.utils.footprints import circular_footprint


def test_footprints():
    """
    Test circular_footprint with various radii and invalid inputs.
    """
    footprint = circular_footprint(1)
    result = np.array([[0, 1, 0],
                       [1, 1, 1],
                       [0, 1, 0]])
    assert_equal(footprint, result)

    footprint = circular_footprint(2)
    result = np.array([[0, 0, 1, 0, 0],
                       [0, 1, 1, 1, 0],
                       [1, 1, 1, 1, 1],
                       [0, 1, 1, 1, 0],
                       [0, 0, 1, 0, 0]])
    assert_equal(footprint, result)

    match = 'radius must be a positive integer'
    for radius in (0, -1):
        with pytest.raises(ValueError, match=match):
            circular_footprint(radius)

    match = 'radius must be an integer'
    for radius in (2.0, 5.1, np.inf, np.nan, True):
        with pytest.raises(TypeError, match=match):
            circular_footprint(radius)
