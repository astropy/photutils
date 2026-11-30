# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Helper functions for the isophote tests.
"""

import warnings

import astropy.units as u
import numpy as np
from astropy.table import QTable

from photutils.isophote.tests.make_test_data import make_test_image
from photutils.utils.exceptions import PhotutilsDeprecationWarning

# The fixed parameters of a fit in which all the ellipse parameters are
# fitted. The array is read-only so that it cannot be changed in place.
DEFAULT_FIX = np.array([False, False, False, False])
DEFAULT_FIX.flags.writeable = False

# All the integration modes of the samples
INTEGRATION_MODES = ('nearest_neighbor', 'bilinear', 'mean', 'median')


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
                   'x0': [50.0, 50.1, 50.2, 50.3],
                   'y0': [40.0, 40.1, 40.2, 40.3],
                   'ellipticity': [0.0, 0.1, 0.2, 0.3],
                   'orientation': [0.0, 10.0, 20.0, 30.0] * u.deg,
                   'orientation_err': [np.nan, 1.0, 1.0, 1.0] * u.deg})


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
