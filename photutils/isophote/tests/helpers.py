# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Helper functions for the isophote tests.
"""

import warnings

import astropy.units as u
import numpy as np
from astropy.table import QTable

from photutils.datasets import make_noise_image
from photutils.isophote.geometry import EllipseGeometry
from photutils.utils.exceptions import PhotutilsDeprecationWarning

# The fixed parameters of a fit in which all the ellipse parameters are
# fitted. The array is read-only so that it cannot be changed in place.
DEFAULT_FIX = np.array([False, False, False, False])
DEFAULT_FIX.flags.writeable = False

# All the integration modes of the samples
INTEGRATION_MODES = ('nearest_neighbor', 'bilinear', 'mean', 'median')


def make_geometry(x_center, y_center, sma, ellipticity, orientation, *,
                  step=0.1, linear_growth=False, fix_center=False,
                  fix_orientation=False, fix_ellipticity=False):
    """
    Make an `~photutils.isophote.EllipseGeometry` with the given fit
    settings.

    The fit settings of a geometry are private. They are set by the
    `~photutils.isophote.Ellipse` fit methods. This helper sets them
    for the tests of the sampling and fitting code that reads them.

    Parameters
    ----------
    x_center, y_center, sma, ellipticity : float
        The ellipse parameters (see
        `~photutils.isophote.EllipseGeometry`).

    orientation : `~astropy.units.Quantity`
        The orientation of the semimajor axis.

    step : float, optional
        The step value (see `~photutils.isophote.Ellipse.fit_image`).

    linear_growth, fix_center, fix_orientation, fix_ellipticity : bool, \
            optional
        The other fit settings (see
        `~photutils.isophote.Ellipse.fit_image`).

    Returns
    -------
    geometry : `~photutils.isophote.EllipseGeometry`
        The geometry.
    """
    geometry = EllipseGeometry(x_center, y_center, sma, ellipticity,
                               orientation)
    geometry._set_fit_settings(step=step, linear_growth=linear_growth,
                               fix_center=fix_center,
                               fix_orientation=fix_orientation,
                               fix_ellipticity=fix_ellipticity)
    geometry._reset_sma_dependent_attributes()
    return geometry


def record_deprecation_warnings(func):
    """
    Call a function with all warnings shown and record its deprecation
    warnings.

    Parameters
    ----------
    func : callable
        The function to call without arguments.

    Returns
    -------
    records : list of `warnings.WarningMessage`
        The recorded `~photutils.utils.exceptions.PhotutilsDeprecationWarning`
        warnings.

    result : object
        The value returned by ``func``.
    """
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter('always')
        result = func()
    records = [record for record in records
               if issubclass(record.category, PhotutilsDeprecationWarning)]
    return records, result


def make_geometry_table():
    """
    Make a small table with the columns required by
    `~photutils.isophote.IsophoteList.from_table`.

    Returns
    -------
    table : `~astropy.table.QTable`
        A table of four isophote geometries.
    """
    return QTable({'sma': [0.0, 2.0, 4.0, 8.0],
                   'x_center': [50.0, 50.1, 50.2, 50.3],
                   'y_center': [40.0, 40.1, 40.2, 40.3],
                   'ellipticity': [0.0, 0.1, 0.2, 0.3],
                   'orientation': [0.0, 10.0, 20.0, 30.0] * u.deg,
                   'orientation_err': [np.nan, 1.0, 1.0, 1.0] * u.deg})


def make_test_image(*, nx=512, ny=512, x_center=None, y_center=None,
                    background=100.0, noise=1.0e-6, i0=100.0, sma=40.0,
                    eps=0.2, pa=0.0, seed=None):
    """
    Make a simulated image for testing the isophote subpackage.

    Parameters
    ----------
    nx, ny : int, optional
        The image size.

    x_center, y_center : float, optional
        The center position. A coordinate that is `None` (the default)
        is set to the image center.

    background : float, optional
        The constant background level to add to the image values.

    noise : float, optional
        The standard deviation of the Gaussian noise to add to the image.

    i0 : float, optional
        The surface brightness over the reference elliptical isophote.

    sma : float, optional
        The semimajor axis length of the reference elliptical isophote.

    eps : float, optional
        The ellipticity of the reference isophote.

    pa : float, optional
        The position angle of the reference isophote.

    seed : int, optional
        A seed to initialize the `numpy.random.BitGenerator`. If `None`,
        then fresh, unpredictable entropy will be pulled from the OS.

    Returns
    -------
    data : 2D `~numpy.ndarray`
        The resulting simulated image.
    """
    xcen = nx / 2 if x_center is None else x_center
    ycen = ny / 2 if y_center is None else y_center

    g = EllipseGeometry(xcen, ycen, sma, eps, pa * u.rad)

    y, x = np.mgrid[0:ny, 0:nx]
    radius, angle = g.to_polar(x, y)
    e_radius = g.radius(angle)
    tmp_image = radius / e_radius

    image = i0 * np.exp(-7.669 * (tmp_image**0.25 - 1.0)) + background

    # Central pixel is messed up, so replace it with interpolated value.
    image[int(ycen), int(xcen)] = (image[int(ycen), int(xcen - 1)]
                                   + image[int(ycen), int(xcen + 1)]
                                   + image[int(ycen - 1), int(xcen)]
                                   + image[int(ycen + 1), int(xcen)]) / 4.0

    image += make_noise_image(image.shape, distribution='gaussian', mean=0.0,
                              stddev=noise, seed=seed)

    return image


def make_outlier_image():
    """
    Make an image of the default simulated galaxy with a bright spot
    on the ellipse with a semimajor axis length of 40 pixels.

    Returns
    -------
    data : 2D `~numpy.ndarray`
        The simulated image.
    """
    data = make_test_image(seed=0)
    data[254:259, 294:299] += 1.0e4
    return data
