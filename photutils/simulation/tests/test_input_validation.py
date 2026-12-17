# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the input validation of the photutils.simulation tools.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.modeling.models import Gaussian1D, Moffat2D
from astropy.table import QTable
from astropy.utils.masked import Masked

from photutils.simulation import (Uniform, make_gaussian_noise, make_gwcs,
                                  make_image, make_sources, make_wcs)


def test_make_image_progress_bar():
    sources = QTable({'x_0': [10.0], 'y_0': [10.0]})
    match = 'progress_bar must be a boolean'
    with pytest.raises(TypeError, match=match):
        make_image((20, 20), Moffat2D(), sources, model_shape=7,
                   progress_bar='yes')


@pytest.mark.parametrize('min_separation', [-1.0, np.nan])
def test_make_sources_min_separation(min_separation):
    match = 'min_separation must be a finite nonnegative number'
    with pytest.raises(ValueError, match=match):
        make_sources(3, shape=(50, 50),
                     params={'flux': Uniform(1, 2)},
                     min_separation=min_separation)


def test_make_sources_density_inputs():
    shape = (50, 60)
    match = 'density requires shape'
    with pytest.raises(ValueError, match=match):
        make_sources(3, density=Moffat2D())

    match = 'density must be a 2D array, a 2D astropy model, or a function'
    for density in ((25, 25), [[1, 2], [3, 4]], 1.0):
        with pytest.raises(TypeError, match=match):
            make_sources(3, shape=shape, density=density)

    match = 'density must be a 2D model'
    with pytest.raises(ValueError, match=match):
        make_sources(3, shape=shape, density=Gaussian1D())

    match = r'density must have the same shape as the image, \(50, 60\)'
    for density in (np.ones((60, 50)), np.ones(60), lambda x, y: (x + y)[0]):
        with pytest.raises(ValueError, match=match):
            make_sources(3, shape=shape, density=density)

    match = 'density must be an array of real numbers'
    for density in (np.full(shape, 'a'), np.ones(shape, dtype=complex)):
        with pytest.raises(TypeError, match=match):
            make_sources(3, shape=shape, density=density)

    match = 'density must not contain negative or nonfinite values'
    for value in (-1.0, np.nan, np.inf):
        density = np.ones(shape)
        density[3, 4] = value
        with pytest.raises(ValueError, match=match):
            make_sources(3, shape=shape, density=density)

    density = np.zeros(shape)
    match = 'density is zero everywhere that sources can be placed'
    with pytest.raises(ValueError, match=match):
        make_sources(3, shape=shape, density=density)
    density[0, 0] = 1.0
    with pytest.raises(ValueError, match=match):
        make_sources(3, shape=shape, density=density, border=1)


@pytest.mark.parametrize('convert', [np.ma.array, Masked])
def test_make_sources_density_masked(convert):
    match = 'density must not be a masked array'
    with pytest.raises(TypeError, match=match):
        make_sources(3, shape=(50, 50),
                     density=convert(np.ones((50, 50))))


class ConvertedDistribution:
    """
    A distribution whose values are converted by a function.
    """

    def __init__(self, convert):
        self.convert = convert

    def sample(self, *, shape=(), rng=None):
        rng = np.random.default_rng(rng)
        return self.convert(rng.uniform(10, 40, shape))


@pytest.mark.parametrize('convert', [np.ma.array, Masked, u.Quantity])
def test_make_sources_masked_or_units(convert):
    """
    Test that distributions that return masked arrays or Quantity
    objects raise an error instead of losing the mask or unit.
    """
    match = r"params\['flux'\] values must not be a masked array"
    dist = ConvertedDistribution(convert)
    with pytest.raises(TypeError, match=match):
        make_sources(3, params={'flux': dist})


def test_make_gaussian_noise_inputs():
    match = 'shape must be >= 1'
    with pytest.raises(ValueError, match=match):
        make_gaussian_noise((0, 5), sigma=1.0)
    match = 'shape must be an integer or a pair of integers'
    with pytest.raises(TypeError, match=match):
        make_gaussian_noise(2.5, sigma=1.0)
    match = 'mean must be a finite number'
    with pytest.raises(ValueError, match=match):
        make_gaussian_noise((5, 5), mean=np.nan, sigma=1.0)
    match = 'sigma must be a finite nonnegative number'
    for sigma in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match=match):
            make_gaussian_noise((5, 5), sigma=sigma)
    match = 'sigma must be a real number'
    with pytest.raises(TypeError, match=match):
        make_gaussian_noise((5, 5), sigma='1.0')


@pytest.mark.parametrize('func', [make_wcs, make_gwcs])
def test_wcs_inputs(func):
    match = 'shape must be an integer or a pair of integers'
    with pytest.raises(TypeError, match=match):
        func(2.5)
    match = "unexpected keyword argument 'galactic'"
    with pytest.raises(TypeError, match=match):
        func((50, 50), galactic=True)
