# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Helper functions that make the test images shared by the subpackages.
"""

from astropy.table import QTable

from photutils.psf import GaussianPRF
from photutils.simulation import (Uniform, make_gaussian_noise, make_image,
                                  make_sources)


def make_4gaussians_image():
    """
    Make an image of four 2D Gaussian sources.

    The image has a constant background of 5 and Gaussian noise with a
    standard deviation of 5. It is the same for every call.

    Returns
    -------
    data : 2D `~numpy.ndarray`
        The image, with shape (100, 200).
    """
    sources = QTable({'x': [160, 25, 150, 90],
                      'y': [70, 40, 25, 60],
                      'flux': [12000, 5600, 8500, 50000],
                      'x_fwhm': [36, 12, 7, 19],
                      'y_fwhm': [6, 6, 7, 11],
                      'theta': [145, 20, 0, 60]})
    shape = (100, 200)
    data = make_image(shape, GaussianPRF(), sources)
    return data + make_gaussian_noise(shape, mean=5.0, sigma=5.0, rng=0)


def make_100gaussians_sources():
    """
    Make the table of the sources in `make_100gaussians_image`.

    Returns
    -------
    sources : `~astropy.table.QTable`
        The table of `~photutils.psf.GaussianPRF` parameters.
    """
    params = {'flux': Uniform(500, 1000),
              'x_fwhm': Uniform(2.5, 11.5),
              'y_fwhm': Uniform(2.5, 11.5),
              'theta': Uniform(0, 180)}
    return make_sources(100, shape=(300, 500), params=params, rng=0)


def make_100gaussians_image():
    """
    Make an image of 100 2D Gaussian sources with random positions,
    fluxes, widths, and orientations.

    The image has a constant background of 5 and Gaussian noise with a
    standard deviation of 2. It is the same for every call.

    Returns
    -------
    data : 2D `~numpy.ndarray`
        The image, with shape (300, 500).
    """
    shape = (300, 500)
    data = make_image(shape, GaussianPRF(), make_100gaussians_sources())
    return data + make_gaussian_noise(shape, mean=5.0, sigma=2.0, rng=1)
