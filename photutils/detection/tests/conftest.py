# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Fixtures used in tests.
"""

import numpy as np
import pytest
from astropy.modeling.models import Gaussian2D

from photutils.psf import CircularGaussianPRF
from photutils.simulation import Uniform, make_random_image


@pytest.fixture(name='kernel')
def fixture_kernel():
    """
    A 2D Gaussian kernel.
    """
    size = 5
    cen = (size - 1) / 2
    y, x = np.mgrid[0:size, 0:size]
    g = Gaussian2D(1, cen, cen, 1.2, 1.2, theta=0)
    return g(x, y)


@pytest.fixture(name='data')
def fixture_data():
    """
    A 2D image with 25 sources generated using a circular Gaussian PRF
    model.
    """
    shape = (101, 101)
    model_shape = (11, 11)
    # Convert sigma=1.5 to FWHM = sigma * 2 * sqrt(2 * ln(2))
    fwhm = 1.5 * 2.0 * np.sqrt(2.0 * np.log(2.0))
    psf_model = CircularGaussianPRF(flux=1, fwhm=fwhm)
    n_sources = 25
    data, _ = make_random_image(
        shape, psf_model, n_sources,
        params={'flux': Uniform(100, 200)},
        model_shape=model_shape, min_separation=10, rng=0,
        border=(10, 10), progress_bar=False)
    return data
