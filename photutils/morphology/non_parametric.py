# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for measuring nonparametric morphologies of sources.
"""

import numpy as np

from photutils.utils._deprecation import deprecated_positional_kwargs
from photutils.utils._misc import split_masked_array
from photutils.utils._validation import (mask_nonfinite, validate_array,
                                         validate_mask)

__all__ = ['gini']


@deprecated_positional_kwargs(since='3.0', until='4.0')
def gini(data, mask=None):
    r"""
    Calculate the `Gini coefficient
    <https://en.wikipedia.org/wiki/Gini_coefficient>`_ of an array.

    The Gini coefficient of the distribution of absolute flux values
    is calculated using the prescription from `Lotz et al. 2004
    <https://ui.adsabs.harvard.edu/abs/2004AJ....128..163L/abstract>`_
    (Eq. 6) as:

    .. math::

        G = \frac{1}{\overline{|x|} \, n \, (n - 1)}
            \sum_{i=1}^{n} (2i - n - 1) \left | x_i \right |

    where the :math:`n` pixel values :math:`x_i` are sorted in order
    of increasing absolute value and :math:`\overline{|x|}` is the mean
    of their absolute values. If all pixel values are zero, the Gini
    coefficient is zero.

    The Gini coefficient is a way of measuring the inequality in a given
    set of values. In the context of galaxy morphology, it measures how
    the light of a galaxy image is distributed among its pixels. A Gini
    coefficient value of 0 corresponds to a galaxy image with the light
    evenly distributed over all pixels while a Gini coefficient value of
    1 represents a galaxy image with all its light concentrated in just
    one pixel.

    Measuring the Gini coefficient usually requires some preprocessing
    to define the galaxy region in the image, based on the quality of
    the input data. There is no general standard for doing this, so it
    is left to the user.

    Negative pixel values are used via their absolute value. Invalid
    values (NaN and inf) in the input are automatically masked, and an
    `~astropy.utils.exceptions.AstropyUserWarning` is emitted if any
    of them is not already masked. If only a single unmasked pixel
    remains, the Gini coefficient is 0.0. If no unmasked pixels remain,
    NaN is returned.

    Parameters
    ----------
    data : array_like
        The data array or object that can be converted to an array. The
        array may have any dimensionality (e.g., a 1D array or a 2D
        image), with its values treated as a flattened set. If ``data``
        is a `~numpy.ma.MaskedArray` or an
        `~astropy.utils.masked.Masked` array, its mask is combined with
        the input ``mask``.

    mask : array_like (bool), optional
        A boolean mask with the same shape as ``data`` where `True`
        values indicate masked pixels. Masked pixels are excluded from
        the calculation.

    Returns
    -------
    result : float
        The Gini coefficient of the input array. NaN is returned if
        there are no finite, unmasked values.

    Raises
    ------
    TypeError
        If ``mask`` is provided and is not a boolean array.

    ValueError
        If ``mask`` is provided and does not have the same shape as
        ``data``.
    """
    data, data_mask = split_masked_array(data, None)
    data = np.asarray(data)
    mask = validate_array(validate_mask(mask), 'mask', ndim=data.ndim,
                          shape=data.shape)
    if mask is not None:
        if data_mask is not None:
            mask = mask | data_mask
    else:
        mask = data_mask

    mask = mask_nonfinite(data, mask=mask)
    values = np.ravel(data) if mask is None else np.ravel(data[~mask])
    values = np.abs(values)
    n_pixels = values.size
    if n_pixels == 0:
        return np.nan

    if n_pixels == 1:
        return 0.0

    normalization = np.mean(values) * n_pixels * (n_pixels - 1)
    if normalization == 0.0:
        return 0.0

    kernel = ((2.0 * np.arange(1, n_pixels + 1) - n_pixels - 1)
              * np.sort(values))

    return np.sum(kernel) / normalization
