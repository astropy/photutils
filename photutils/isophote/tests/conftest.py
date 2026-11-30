# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Common test fixtures for the isophote tests.
"""

import copy

import pytest

from photutils.isophote.ellipse import Ellipse
from photutils.isophote.tests.make_test_data import make_test_image


@pytest.fixture(name='galaxy_image', scope='session')
def fixture_galaxy_image():
    """
    Return a read-only image of the default simulated galaxy.

    The galaxy is centered in a 512x512 image and has an ellipticity
    of 0.2 and a position angle of 0. The image is read-only, so a test
    cannot change it for the other tests. A test that changes the image
    must change a copy.
    """
    data = make_test_image(seed=0)
    data.flags.writeable = False
    return data


@pytest.fixture(name='galaxy_isolist_shared', scope='session')
def fixture_galaxy_isolist_shared(galaxy_image):
    """
    Return the isophotes fitted to the default simulated galaxy with
    the default parameters.

    The list is shared by all tests, so tests must use the
    ``galaxy_isolist`` fixture instead.
    """
    return Ellipse(galaxy_image).fit_image()


@pytest.fixture(name='galaxy_isolist')
def fixture_galaxy_isolist(galaxy_isolist_shared):
    """
    Return a copy of the isophotes fitted to the default simulated
    galaxy with the default parameters.

    Each test gets its own copy, so a test can change it.
    """
    return copy.deepcopy(galaxy_isolist_shared)
