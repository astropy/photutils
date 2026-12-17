# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Private fixed example images of 2D Gaussian sources.

These images are used by the Photutils tests and benchmarks. They have
the same pixel values as the deprecated
``photutils.datasets.make_4gaussians_image`` and
``photutils.datasets.make_100gaussians_image`` functions, so the test
values that depend on them do not change.
"""

import pathlib

import numpy as np
from astropy.modeling.models import Gaussian2D
from astropy.table import QTable
from astropy.utils.data import get_pkg_data_path

from photutils.simulation.images import make_image
from photutils.simulation.noise import make_gaussian_noise
from photutils.simulation.sources import make_source_models

__all__ = ['DATA_DIR', 'make_4gaussians_image', 'make_100gaussians_image']

DATA_DIR = pathlib.Path(get_pkg_data_path('simulation', 'data',
                                          package='photutils'))


def make_gaussians_image(filename, shape, *, noise, noise_sigma,
                         bbox_factor=None):
    """
    Make an image of 2D Gaussians from a parameter file.

    The image has a constant background of 5. The noise is made with a
    fixed seed, so the image is the same for every call.

    Parameters
    ----------
    filename : str
        The name of the ECSV file of `~astropy.modeling.models.Gaussian2D`
        parameters in ``DATA_DIR``.

    shape : 2-tuple of int
        The shape of the output image.

    noise : bool
        Whether to add Gaussian noise.

    noise_sigma : float
        The standard deviation of the Gaussian noise.

    bbox_factor : `None` or float, optional
        The size of the region in which each source is rendered, in
        units of its standard deviations on each side. If `None`, the
        default bounding box of the model is used.

    Returns
    -------
    data : 2D `~numpy.ndarray`
        The image.
    """
    sources = QTable.read(DATA_DIR / filename, format='ascii.ecsv')
    if bbox_factor is not None:
        bboxes = [model.bounding_box(factor=bbox_factor)
                  for model in make_source_models(Gaussian2D(), sources)]
        sources['model_shape'] = np.ceil(np.diff(bboxes)[..., 0]).astype(int)
    data = make_image(shape, Gaussian2D(), sources)
    data += 5.0  # background
    if noise:
        data += make_gaussian_noise(shape, sigma=noise_sigma, rng=0)
    return data


def make_4gaussians_image(*, noise=True):
    """
    Make the fixed example image of four 2D Gaussians.

    Parameters
    ----------
    noise : bool, optional
        Whether to add Gaussian noise with a standard deviation of 5.

    Returns
    -------
    data : 2D `~numpy.ndarray`
        The image, with shape (100, 200).
    """
    return make_gaussians_image('4gaussians_params.ecsv', (100, 200),
                                noise=noise, noise_sigma=5.0)


def make_100gaussians_image(*, noise=True):
    """
    Make the fixed example image of 100 2D Gaussians.

    Parameters
    ----------
    noise : bool, optional
        Whether to add Gaussian noise with a standard deviation of 2.

    Returns
    -------
    data : 2D `~numpy.ndarray`
        The image, with shape (300, 500).
    """
    return make_gaussians_image('100gaussians_params.ecsv', (300, 500),
                                noise=noise, noise_sigma=2.0,
                                bbox_factor=6.0)
