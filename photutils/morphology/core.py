# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for measuring morphological properties of sources.
"""

import numpy as np

from photutils.utils._deprecation import deprecated_positional_kwargs
from photutils.utils._misc import split_masked_array
from photutils.utils._validation import validate_array, validate_mask

__all__ = ['data_properties']


@deprecated_positional_kwargs(since='3.0', until='4.0')
def data_properties(data, mask=None, background=None, wcs=None):
    """
    Calculate the morphological properties (and centroid) of a 2D array
    (e.g., an image cutout of an object) using image moments.

    Parameters
    ----------
    data : array_like or `~astropy.units.Quantity`
        The 2D array of the image. Nonfinite values (NaN and inf)
        are masked, and they are recorded by the ``non_finite_data``
        flag in the ``flags`` of the returned catalog. If ``data`` is a
        `~numpy.ma.MaskedArray` or an `~astropy.utils.masked.Masked`
        array, its mask is combined with the input ``mask``.

    mask : array_like (bool), optional
        A boolean mask, with the same shape as ``data``, where a `True`
        value indicates the corresponding element of ``data`` is masked.
        Masked data are excluded from all calculations.

    background : float, array_like, or `~astropy.units.Quantity`, optional
        The background level previously present in the input ``data``.
        ``background`` may be a scalar value or a 2D array with the same
        shape as ``data``. If ``data`` is a `~astropy.units.Quantity`,
        then ``background`` must have the same units. The input
        ``background`` is not subtracted from ``data``, which should
        already be background-subtracted. Providing it only enables
        background-related properties to be measured. If `None`, then
        all background properties will be NaN.

    wcs : WCS object or `None`, optional
        A world coordinate system (WCS) transformation that
        supports the `astropy shared interface for WCS
        <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_ (e.g.,
        `astropy.wcs.WCS`, `gwcs.wcs.WCS`). The WCS must be a
        two-dimensional celestial WCS. An invalid WCS is deprecated and
        is ignored. If `None`, then all sky-based properties will be
        set to `None`.

    Returns
    -------
    result : `~photutils.segmentation.SourceCatalog` instance
        A scalar `~photutils.segmentation.SourceCatalog` object (single
        source) containing the morphological properties.

    Raises
    ------
    ValueError
        If ``data`` is not a 2D array.

    ValueError
        If ``data`` is empty.

    TypeError
        If ``mask`` is provided and is not a boolean array.

    ValueError
        If ``mask`` is provided and does not have the same shape as
        ``data``.

    ValueError
        If ``mask`` is provided and all pixels are masked.

    ValueError
        If ``background`` is provided and is not a scalar or a 2D array
        with the same shape as ``data``.
    """
    # Avoid a circular import with photutils.segmentation
    from photutils.segmentation import SegmentationImage, SourceCatalog

    data, data_mask = split_masked_array(data, None)
    data = validate_array(data, 'data')
    if data.size == 0:
        msg = 'data must not be empty'
        raise ValueError(msg)

    seg_arr = np.ones(data.shape, dtype=int)
    mask = validate_array(validate_mask(mask), 'mask', shape=data.shape)
    if mask is not None:
        if data_mask is not None:
            mask = mask | data_mask
    else:
        mask = data_mask

    if mask is not None:
        if np.all(mask):
            msg = 'All pixels in data are masked'
            raise ValueError(msg)
        seg_arr[mask] = 0

    segment_image = SegmentationImage(seg_arr)

    if background is not None:
        # asanyarray and the multiplication below preserve Quantity
        # units
        background = np.asanyarray(background)
        if background.ndim == 0:
            background = np.full(data.shape, 1.0) * background
        elif background.shape != data.shape:
            msg = ('background must be a scalar or a 2D array with the '
                   'same shape as data')
            raise ValueError(msg)

    # mask is encoded in seg_arr (masked pixels set to 0), so
    # mask=None is intentional here
    return SourceCatalog(data, segment_image, mask=None,
                         background=background, wcs=wcs)[0]
