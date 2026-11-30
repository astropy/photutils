# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Helper functions for the isophote tests.
"""

import warnings

import numpy as np

from photutils.utils.exceptions import PhotutilsDeprecationWarning

# The fixed parameters of a fit in which all the ellipse parameters are
# fitted. The array is read-only so that it cannot be changed in place.
DEFAULT_FIX = np.array([False, False, False, False])
DEFAULT_FIX.flags.writeable = False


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
