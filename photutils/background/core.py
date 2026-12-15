# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for estimating the background and background RMS in an array of
any dimension.
"""

import abc
import re
import textwrap
import warnings

import astropy.units as u
import numpy as np
from astropy.stats import biweight_location, biweight_scale, mad_std
from astropy.utils.masked import Masked

from photutils.utils._deprecation import deprecated_positional_kwargs
from photutils.utils._parameters import SigmaClipSentinelDefault
from photutils.utils._repr import make_repr, make_str
from photutils.utils._stats import nanmean, nanmedian, nanstd
from photutils.utils._validation import validate_number, validate_sigma_clip

__all__ = [
    'BackgroundBase',
    'BackgroundRMSBase',
    'BiweightLocationBackground',
    'BiweightScaleBackgroundRMS',
    'MADStdBackgroundRMS',
    'MMMBackground',
    'MeanBackground',
    'MedianBackground',
    'ModeEstimatorBackground',
    'SExtractorBackground',
    'StdBackgroundRMS',
]


SIGMA_CLIP = SigmaClipSentinelDefault(sigma=3.0, maxiters=10)

_SIGMA_CLIP_PARAM_DOC = (
    'sigma_clip : `~astropy.stats.SigmaClip` or `None`, optional\n'
    '    A `~astropy.stats.SigmaClip` object that defines the sigma\n'
    '    clipping parameters. If `None` then no sigma clipping will be\n'
    '    performed. The default is a `~astropy.stats.SigmaClip`\n'
    '    instance with ``sigma=3.0`` and ``maxiters=10``.'
)


_SIGMA_CLIP_PLACEHOLDER_RE = re.compile(r'^([ \t]*)<sigma_clip_param>[ \t]*$',
                                        re.MULTILINE)


def _insert_sigma_clip_doc(cls):
    """
    Class decorator that replaces the ``<sigma_clip_param>`` placeholder
    in a class docstring with the shared ``sigma_clip`` parameter
    description.

    The description is indented to match the placeholder line. On
    Python 3.12, class docstrings are not dedented at compile time, so
    a replacement without the indentation of the placeholder would
    leave the description lines at the same indentation as the
    parameter name.
    """
    def replace(match):
        return textwrap.indent(_SIGMA_CLIP_PARAM_DOC, match.group(1))

    cls.__doc__ = _SIGMA_CLIP_PLACEHOLDER_RE.sub(replace, cls.__doc__)
    return cls


def _use_fast_flat_clip(sigma_clip):
    """
    Return whether an ``axis=None`` sigma clip can be routed through
    astropy's fast C implementation.

    astropy versions before 8.1 send ``axis=None`` clipping to a slower
    Python code path because their dispatch to the fast C implementation
    requires an explicit axis. This happens even when the ``cenfunc``
    and ``stdfunc`` options are supported by the C implementation. When
    this function returns `True`, `_prepare_data` instead clips the
    raveled data along ``axis=0`` to use the fast C path.

    This function and the raveled clip in `_prepare_data` can be
    removed when photutils requires astropy >= 8.1, which uses the fast
    C implementation for ``axis=None``.

    Parameters
    ----------
    sigma_clip : `~astropy.stats.SigmaClip`
        The sigma-clipping instance.

    Returns
    -------
    result : bool
        Whether the fast C clipping path can be used.
    """
    return (isinstance(sigma_clip.cenfunc, str)
            and sigma_clip.cenfunc in ('median', 'mean')
            and isinstance(sigma_clip.stdfunc, str)
            and sigma_clip.stdfunc in ('std', 'mad_std')
            and not sigma_clip.grow)


def _prepare_data(sigma_clip, data, axis):
    """
    Prepare input data for a background estimation step.

    Applies sigma clipping when a `~astropy.stats.SigmaClip` instance
    is provided, or replaces masked values with NaN when the input is a
    `~numpy.ma.MaskedArray` and sigma clipping is disabled. An
    `~astropy.utils.masked.Masked` input is handled as a
    `~numpy.ma.MaskedArray`, and the unit of a masked
    `~astropy.units.Quantity` is applied to the result.

    Parameters
    ----------
    sigma_clip : `~astropy.stats.SigmaClip` or `None`
        The sigma-clipping object to apply. If `None`, no clipping is
        performed.

    data : `~numpy.ndarray`, `~numpy.ma.MaskedArray`, or \
            `~astropy.utils.masked.Masked`
        The input data array.

    axis : int, tuple of int, or `None`
        The axis along which sigma clipping is applied.

    Returns
    -------
    data : `~numpy.ndarray`
        The prepared data array. With sigma clipping and ``axis`` not
        `None`, the array has the input shape and the clipped and masked
        values are replaced by NaN. With sigma clipping and
        ``axis=None``, the array may be 1D, holding either the raveled
        data with clipped values replaced by NaN or only the unclipped
        values. Without sigma clipping, a `~numpy.ma.MaskedArray` input
        is returned as a `~numpy.ndarray` with masked values replaced by
        NaN, and any other input is returned unchanged.
    """
    # A MaskedArray cannot hold a Quantity, so the unit of a masked
    # Quantity is removed here and applied to the prepared data
    unit = None
    if isinstance(data, Masked):
        unit = getattr(data, 'unit', None)
        values = data.unmasked if unit is None else data.unmasked.value
        data = np.ma.MaskedArray(values, mask=data.mask)

    if sigma_clip is not None:
        if axis is None and _use_fast_flat_clip(sigma_clip):
            # Clip the raveled data along axis=0 to use astropy's
            # fast C implementation. Clipped values are replaced by
            # NaN (rather than removed), which is equivalent for the
            # NaN-aware statistics used by the estimator classes. This
            # branch can be removed when astropy >= 8.1 is required.
            data = sigma_clip(np.ravel(data), axis=0, masked=False)
        else:
            data = sigma_clip(data, axis=axis, masked=False)
    elif isinstance(data, np.ma.MaskedArray):
        # Convert to ndarray with masked values replaced by NaN. Integer
        # and bool data are converted to float64 first, because NaN
        # cannot be stored in them, while float32 data stay float32.
        dtype = np.result_type(data.dtype, 1.0)
        data = data.astype(dtype, copy=False).filled(np.nan)

    return data if unit is None else data << unit


def _prepare_biweight_location(location, data, axis):
    """
    Prepare the ``M`` location input for the astropy biweight functions.

    The astropy biweight functions in versions before 8.1 require ``M``
    to be an array with the shape of the result (the shape of ``data``
    with ``axis`` removed). A scalar ``M`` is therefore expanded to that
    shape.

    This function can be removed when photutils requires astropy >= 8.1,
    whose biweight functions accept a scalar ``M`` for any ``axis``.

    Parameters
    ----------
    location : float, `~numpy.ndarray`, or `None`
        The input ``M`` value.

    data : `~numpy.ndarray`
        The data array.

    axis : int, tuple of int, or `None`
        The axis along which the biweight is calculated.

    Returns
    -------
    location : `~numpy.ndarray` or `None`
        The ``M`` array, or `None` if the input is `None`.
    """
    if location is None:
        return None

    location = np.asanyarray(location)
    if location.ndim == 0 and axis is not None:
        shape = tuple(np.delete(np.shape(data), axis))
        location = np.full(shape, location)
    return location


def _apply_masked(result, masked):
    """
    Optionally return the result as a masked array with NaN values
    masked.

    Parameters
    ----------
    result : `~numpy.ndarray` or scalar
        The computed background or background RMS value(s).

    masked : bool
        If `True` and ``result`` is an array with at least one
        dimension, return a `~numpy.ma.MaskedArray` with NaN values
        masked, or an `~astropy.utils.masked.Masked` array if ``result``
        is a `~astropy.units.Quantity`. Otherwise return ``result``
        unchanged.

    Returns
    -------
    result : `~numpy.ndarray`, `~numpy.ma.MaskedArray`, \
            `~astropy.utils.masked.Masked`, or scalar
        The result, optionally wrapped as a masked array.
    """
    # A scalar result (e.g., a 0-d Quantity) is never masked
    if masked and isinstance(result, np.ndarray) and result.ndim > 0:
        # A MaskedArray cannot hold the unit of a Quantity
        if isinstance(result, u.Quantity):
            return Masked(result, mask=np.isnan(result))
        return np.ma.masked_where(np.isnan(result), result)
    return result


class _BackgroundCommonBase:
    """
    Internal mixin providing shared infrastructure for `BackgroundBase`
    and `BackgroundRMSBase`.

    This class is not part of the public API and should not be
    instantiated directly or subclassed outside of this module.
    """

    _repr_params = ('sigma_clip',)

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def __init__(self, sigma_clip=SIGMA_CLIP):
        self.sigma_clip = validate_sigma_clip(sigma_clip)

    def __repr__(self):
        return make_repr(self, self._repr_params)

    def __str__(self):
        return make_str(self, self._repr_params)


class BackgroundBase(_BackgroundCommonBase, abc.ABC):
    """
    Base class for classes that estimate background values.

    Parameters
    ----------
    sigma_clip : `~astropy.stats.SigmaClip` or `None`, optional
        A `~astropy.stats.SigmaClip` object that defines the sigma
        clipping parameters. If `None` then no sigma clipping will be
        performed. The default is a `~astropy.stats.SigmaClip` instance
        with ``sigma=3.0`` and ``maxiters=10``.
    """

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def __call__(self, data, axis=None, masked=False):
        return self.calc_background(data, axis=axis, masked=masked)

    @abc.abstractmethod
    def calc_background(self, data, *, axis=None, masked=False):
        """
        Calculate the background value.

        Parameters
        ----------
        data : array_like, `~numpy.ma.MaskedArray`, \
                `~astropy.utils.masked.Masked`, or `~astropy.units.Quantity`
            The array for which to calculate the background value. NaN
            values are ignored. If sigma clipping is enabled, an
            `~astropy.utils.exceptions.AstropyUserWarning` is emitted
            when ``data`` contains unmasked NaN or inf values.

        axis : int, tuple of int, or `None`, optional
            The array axis along which the background is calculated. If
            `None`, then the entire array is used.

        masked : bool, optional
            If `True`, an array result is returned as a
            `~numpy.ma.MaskedArray` with NaN values masked, or as an
            `~astropy.utils.masked.Masked` array if ``data`` is a
            `~astropy.units.Quantity`. If `False`, an array result is
            returned as a `~numpy.ndarray`, where values that could not
            be calculated (e.g., all values along the axis are masked,
            NaN, or clipped) are NaN. A scalar result is returned as a
            NumPy floating-point scalar in either case. The default is
            `False`.

        Returns
        -------
        result : float, `~numpy.ndarray`, `~numpy.ma.MaskedArray`, or \
                `~astropy.utils.masked.Masked`
            The calculated background value. An array result is a
            `~numpy.ndarray` if ``masked`` is `False` or a
            `~numpy.ma.MaskedArray` if ``masked`` is `True`. A scalar
            result is always returned as a NumPy floating-point scalar.
            The result dtype depends on the estimator, on the dtype of
            the input data, and on the sigma clipping. Floating-point
            input keeps its dtype. Integer input gives a ``float32``
            result with sigma clipping and a ``float64`` result without
            it. The biweight estimators always return a ``float64``
            result. If ``data`` is a `~astropy.units.Quantity`, the
            result is a `~astropy.units.Quantity` with the same unit.
            A masked `~astropy.units.Quantity` result is an
            `~astropy.utils.masked.Masked` array, because a
            `~numpy.ma.MaskedArray` cannot hold a unit.
        """


class BackgroundRMSBase(_BackgroundCommonBase, abc.ABC):
    """
    Base class for classes that estimate background RMS values.

    Parameters
    ----------
    sigma_clip : `~astropy.stats.SigmaClip` or `None`, optional
        A `~astropy.stats.SigmaClip` object that defines the sigma
        clipping parameters. If `None` then no sigma clipping will be
        performed. The default is a `~astropy.stats.SigmaClip` instance
        with ``sigma=3.0`` and ``maxiters=10``.
    """

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def __call__(self, data, axis=None, masked=False):
        return self.calc_background_rms(data, axis=axis, masked=masked)

    @abc.abstractmethod
    def calc_background_rms(self, data, *, axis=None, masked=False):
        """
        Calculate the background RMS value.

        Parameters
        ----------
        data : array_like, `~numpy.ma.MaskedArray`, \
                `~astropy.utils.masked.Masked`, or `~astropy.units.Quantity`
            The array for which to calculate the background RMS value. NaN
            values are ignored. If sigma clipping is enabled, an
            `~astropy.utils.exceptions.AstropyUserWarning` is emitted
            when ``data`` contains unmasked NaN or inf values.

        axis : int, tuple of int, or `None`, optional
            The array axis along which the background RMS is calculated.
            If `None`, then the entire array is used.

        masked : bool, optional
            If `True`, an array result is returned as a
            `~numpy.ma.MaskedArray` with NaN values masked, or as an
            `~astropy.utils.masked.Masked` array if ``data`` is a
            `~astropy.units.Quantity`. If `False`, an array result is
            returned as a `~numpy.ndarray`, where values that could not
            be calculated (e.g., all values along the axis are masked,
            NaN, or clipped) are NaN. A scalar result is returned as a
            NumPy floating-point scalar in either case. The default is
            `False`.

        Returns
        -------
        result : float, `~numpy.ndarray`, `~numpy.ma.MaskedArray`, or \
                `~astropy.utils.masked.Masked`
            The calculated background RMS value. An array result is a
            `~numpy.ndarray` if ``masked`` is `False` or a
            `~numpy.ma.MaskedArray` if ``masked`` is `True`. A scalar
            result is always returned as a NumPy floating-point scalar.
            The result dtype depends on the estimator, on the dtype of
            the input data, and on the sigma clipping. Floating-point
            input keeps its dtype. Integer input gives a ``float32``
            result with sigma clipping and a ``float64`` result without
            it. The biweight estimators always return a ``float64``
            result. If ``data`` is a `~astropy.units.Quantity`, the
            result is a `~astropy.units.Quantity` with the same unit.
            A masked `~astropy.units.Quantity` result is an
            `~astropy.utils.masked.Masked` array, because a
            `~numpy.ma.MaskedArray` cannot hold a unit.
        """


@_insert_sigma_clip_doc
class MeanBackground(BackgroundBase):
    """
    Class to calculate the background in an array as the (sigma-clipped)
    mean.

    Parameters
    ----------
    <sigma_clip_param>

    Examples
    --------
    >>> import numpy as np
    >>> from astropy.stats import SigmaClip
    >>> from photutils.background import MeanBackground
    >>> data = np.arange(100.0)
    >>> sigma_clip = SigmaClip(sigma=3.0)
    >>> bkg = MeanBackground(sigma_clip=sigma_clip)

    The background value can be calculated by using the
    `calc_background` method, e.g.:

    >>> bkg_value = bkg.calc_background(data)
    >>> print(bkg_value)
    49.5

    Alternatively, the background value can be calculated by calling the
    class instance as a function, e.g.:

    >>> bkg_value = bkg(data)
    >>> print(bkg_value)
    49.5
    """

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def calc_background(self, data, axis=None, masked=False):
        data = _prepare_data(self.sigma_clip, data, axis)
        # Ignore RuntimeWarning where axis is all NaN
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            result = nanmean(data, axis=axis)
        return _apply_masked(result, masked)


@_insert_sigma_clip_doc
class MedianBackground(BackgroundBase):
    """
    Class to calculate the background in an array as the (sigma-clipped)
    median.

    Parameters
    ----------
    <sigma_clip_param>

    Examples
    --------
    >>> import numpy as np
    >>> from astropy.stats import SigmaClip
    >>> from photutils.background import MedianBackground
    >>> data = np.arange(100.0)
    >>> sigma_clip = SigmaClip(sigma=3.0)
    >>> bkg = MedianBackground(sigma_clip=sigma_clip)

    The background value can be calculated by using the
    `calc_background` method, e.g.:

    >>> bkg_value = bkg.calc_background(data)
    >>> print(bkg_value)
    49.5

    Alternatively, the background value can be calculated by calling the
    class instance as a function, e.g.:

    >>> bkg_value = bkg(data)
    >>> print(bkg_value)
    49.5
    """

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def calc_background(self, data, axis=None, masked=False):
        data = _prepare_data(self.sigma_clip, data, axis)
        # Ignore RuntimeWarning where axis is all NaN
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            result = nanmedian(data, axis=axis)
        return _apply_masked(result, masked)


@_insert_sigma_clip_doc
class ModeEstimatorBackground(BackgroundBase):
    """
    Class to calculate the background in an array using a mode estimator
    of the form ``(median_factor * median) - (mean_factor * mean)``.

    Parameters
    ----------
    median_factor : float, optional
        The multiplicative factor for the median value. It must be
        nonnegative. The default is 3.0.

    mean_factor : float, optional
        The multiplicative factor for the mean value. It must be
        nonnegative. The default is 2.0.

    <sigma_clip_param>

    Examples
    --------
    >>> import numpy as np
    >>> from astropy.stats import SigmaClip
    >>> from photutils.background import ModeEstimatorBackground
    >>> data = np.arange(100.0)
    >>> sigma_clip = SigmaClip(sigma=3.0)
    >>> bkg = ModeEstimatorBackground(median_factor=3.0, mean_factor=2.0,
    ...                               sigma_clip=sigma_clip)

    The background value can be calculated by using the
    `calc_background` method, e.g.:

    >>> bkg_value = bkg.calc_background(data)
    >>> print(bkg_value)
    49.5

    Alternatively, the background value can be calculated by calling the
    class instance as a function, e.g.:

    >>> bkg_value = bkg(data)
    >>> print(bkg_value)
    49.5
    """

    _repr_params = ('median_factor', 'mean_factor', 'sigma_clip')

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def __init__(self, median_factor=3.0, mean_factor=2.0,
                 sigma_clip=SIGMA_CLIP):
        super().__init__(sigma_clip=sigma_clip)
        self.median_factor = validate_number(
            median_factor, 'median_factor', allow_zero=True)
        self.mean_factor = validate_number(
            mean_factor, 'mean_factor', allow_zero=True)

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def calc_background(self, data, axis=None, masked=False):
        data = _prepare_data(self.sigma_clip, data, axis)
        # Ignore RuntimeWarning where axis is all NaN
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            result = ((self.median_factor * nanmedian(data, axis=axis))
                      - (self.mean_factor * nanmean(data, axis=axis)))
        return _apply_masked(result, masked)


@_insert_sigma_clip_doc
class MMMBackground(ModeEstimatorBackground):
    """
    Class to calculate the background in an array using the mode
    estimator of the DAOPHOT MMM algorithm.

    The background is calculated using a mode estimator of the form
    ``(3 * median) - (2 * mean)``. The estimator is applied to the
    (sigma-clipped) data. The full iterative DAOPHOT MMM sky-fitting
    procedure is not implemented.

    Parameters
    ----------
    <sigma_clip_param>

    Examples
    --------
    >>> import numpy as np
    >>> from astropy.stats import SigmaClip
    >>> from photutils.background import MMMBackground
    >>> data = np.arange(100.0)
    >>> sigma_clip = SigmaClip(sigma=3.0)
    >>> bkg = MMMBackground(sigma_clip=sigma_clip)

    The background value can be calculated by using the
    `calc_background` method, e.g.:

    >>> bkg_value = bkg.calc_background(data)
    >>> print(bkg_value)
    49.5

    Alternatively, the background value can be calculated by calling the
    class instance as a function, e.g.:

    >>> bkg_value = bkg(data)
    >>> print(bkg_value)
    49.5
    """

    # The median and mean factors are fixed.
    _repr_params = ('sigma_clip',)

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def __init__(self, sigma_clip=SIGMA_CLIP):
        super().__init__(median_factor=3.0, mean_factor=2.0,
                         sigma_clip=sigma_clip)


@_insert_sigma_clip_doc
class SExtractorBackground(BackgroundBase):
    """
    Class to calculate the background in an array using the
    SourceExtractor algorithm.

    The background is calculated using a mode estimator of the form
    ``(2.5 * median) - (1.5 * mean)``. If ``abs(mean - median) / std
    >= 0.3`` then the median is used instead. If the standard deviation
    is zero then the mean is used.

    Parameters
    ----------
    <sigma_clip_param>

    Examples
    --------
    >>> import numpy as np
    >>> from astropy.stats import SigmaClip
    >>> from photutils.background import SExtractorBackground
    >>> data = np.arange(100.0)
    >>> sigma_clip = SigmaClip(sigma=3.0)
    >>> bkg = SExtractorBackground(sigma_clip=sigma_clip)

    The background value can be calculated by using the
    `calc_background` method, e.g.:

    >>> bkg_value = bkg.calc_background(data)
    >>> print(bkg_value)
    49.5

    Alternatively, the background value can be calculated by calling the
    class instance as a function, e.g.:

    >>> bkg_value = bkg(data)
    >>> print(bkg_value)
    49.5
    """

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def calc_background(self, data, axis=None, masked=False):
        data = _prepare_data(self.sigma_clip, data, axis)
        # Ignore RuntimeWarning where axis is all NaN
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)

            _median = nanmedian(data, axis=axis)
            # A scalar median means the reduction consumed all axes
            is_scalar = np.ndim(_median) == 0
            _median = np.atleast_1d(_median)
            _mean = np.atleast_1d(nanmean(data, axis=axis))
            _std = np.atleast_1d(nanstd(data, axis=axis))
            result = (2.5 * _median) - (1.5 * _mean)

            # Set the background to the mean where the std is zero
            mean_mask = _std == 0
            result[mean_mask] = _mean[mean_mask]

            # Set the background to the median when the absolute
            # difference between the mean and median divided by the
            # standard deviation is greater than or equal to 0.3
            med_mask = (np.abs(_mean - _median) / _std) >= 0.3
            mask = np.logical_and(med_mask, np.logical_not(mean_mask))
            result[mask] = _median[mask]

            # If the reduction consumed all axes, return a scalar
            # float, consistent with the other estimator classes
            if is_scalar:
                result = result[0]

        return _apply_masked(result, masked)


@_insert_sigma_clip_doc
class BiweightLocationBackground(BackgroundBase):
    """
    Class to calculate the background in an array using the biweight
    location.

    Parameters
    ----------
    c : float, optional
        Tuning constant for the biweight estimator. It must be
        positive. The default is 6.0.

    M : float, `~numpy.ndarray`, or `None`, optional
        The location estimate about which the biweight is computed. An
        array must have the shape of the result, which is the shape of
        ``data`` with ``axis`` removed. If `None`, the median of the
        input data (along ``axis``) is used. The default is `None`.

    <sigma_clip_param>

    Examples
    --------
    >>> import numpy as np
    >>> from astropy.stats import SigmaClip
    >>> from photutils.background import BiweightLocationBackground
    >>> data = np.arange(100.0)
    >>> sigma_clip = SigmaClip(sigma=3.0)
    >>> bkg = BiweightLocationBackground(sigma_clip=sigma_clip)

    The background value can be calculated by using the
    `calc_background` method, e.g.:

    >>> bkg_value = bkg.calc_background(data)
    >>> print(bkg_value)
    49.5

    Alternatively, the background value can be calculated by calling the
    class instance as a function, e.g.:

    >>> bkg_value = bkg(data)
    >>> print(bkg_value)
    49.5
    """

    _repr_params = ('c', 'M', 'sigma_clip')

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def __init__(self, c=6.0, M=None, sigma_clip=SIGMA_CLIP):
        super().__init__(sigma_clip=sigma_clip)
        self.c = validate_number(c, 'c')
        self.M = M

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def calc_background(self, data, axis=None, masked=False):
        data = _prepare_data(self.sigma_clip, data, axis)
        m_value = _prepare_biweight_location(self.M, data, axis)
        # Ignore RuntimeWarning where axis is all NaN
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            result = biweight_location(data, c=self.c, M=m_value, axis=axis,
                                       ignore_nan=True)
        return _apply_masked(result, masked)


@_insert_sigma_clip_doc
class StdBackgroundRMS(BackgroundRMSBase):
    """
    Class to calculate the background RMS in an array as the
    (sigma-clipped) standard deviation.

    Parameters
    ----------
    <sigma_clip_param>

    Examples
    --------
    >>> import numpy as np
    >>> from astropy.stats import SigmaClip
    >>> from photutils.background import StdBackgroundRMS
    >>> data = np.arange(100.0)
    >>> sigma_clip = SigmaClip(sigma=3.0)
    >>> bkgrms = StdBackgroundRMS(sigma_clip=sigma_clip)

    The background RMS value can be calculated by using the
    `calc_background_rms` method, e.g.:

    >>> bkgrms_value = bkgrms.calc_background_rms(data)
    >>> print(bkgrms_value)
    28.86607004772212

    Alternatively, the background RMS value can be calculated by calling
    the class instance as a function, e.g.:

    >>> bkgrms_value = bkgrms(data)
    >>> print(bkgrms_value)
    28.86607004772212
    """

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def calc_background_rms(self, data, axis=None, masked=False):
        data = _prepare_data(self.sigma_clip, data, axis)
        # Ignore RuntimeWarning where axis is all NaN
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            result = nanstd(data, axis=axis)
        return _apply_masked(result, masked)


@_insert_sigma_clip_doc
class MADStdBackgroundRMS(BackgroundRMSBase):
    r"""
    Class to calculate the background RMS in an array using the
    `median absolute deviation (MAD)
    <https://en.wikipedia.org/wiki/Median_absolute_deviation>`_.

    The standard deviation estimator is given by:

    .. math::

        \sigma \approx \frac{\textrm{MAD}}{\Phi^{-1}(3/4)}
            \approx 1.4826 \ \textrm{MAD}

    where :math:`\Phi^{-1}(P)` is the normal inverse cumulative
    distribution function evaluated at probability :math:`P = 3/4`.

    Parameters
    ----------
    <sigma_clip_param>

    Examples
    --------
    >>> import numpy as np
    >>> from astropy.stats import SigmaClip
    >>> from photutils.background import MADStdBackgroundRMS
    >>> data = np.arange(100.0)
    >>> sigma_clip = SigmaClip(sigma=3.0)
    >>> bkgrms = MADStdBackgroundRMS(sigma_clip=sigma_clip)

    The background RMS value can be calculated by using the
    `calc_background_rms` method, e.g.:

    >>> bkgrms_value = bkgrms.calc_background_rms(data)
    >>> print(bkgrms_value)
    37.06505546264005

    Alternatively, the background RMS value can be calculated by calling
    the class instance as a function, e.g.:

    >>> bkgrms_value = bkgrms(data)
    >>> print(bkgrms_value)
    37.06505546264005
    """

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def calc_background_rms(self, data, axis=None, masked=False):
        data = _prepare_data(self.sigma_clip, data, axis)
        # Ignore RuntimeWarning where axis is all NaN
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            result = mad_std(data, axis=axis, ignore_nan=True)
        return _apply_masked(result, masked)


@_insert_sigma_clip_doc
class BiweightScaleBackgroundRMS(BackgroundRMSBase):
    """
    Class to calculate the background RMS in an array as the
    (sigma-clipped) biweight scale.

    Parameters
    ----------
    c : float, optional
        Tuning constant for the biweight estimator. It must be
        positive. The default is 9.0.

    M : float, `~numpy.ndarray`, or `None`, optional
        The location estimate about which the biweight is computed. An
        array must have the shape of the result, which is the shape of
        ``data`` with ``axis`` removed. If `None`, the median of the
        input data (along ``axis``) is used. The default is `None`.

    <sigma_clip_param>

    Notes
    -----
    The biweight scale is not an unbiased estimate of the standard
    deviation of normally distributed data. For a large sample that is
    not sigma clipped, it is 0.9% larger than the standard deviation
    for the default tuning constant (4.6% for ``c=6`` and 0.3% for
    ``c=12``). Sigma clipping lowers the result. With the default
    clipping at 3 standard deviations and the default tuning constant,
    the result is within 0.1% of the standard deviation for several
    hundred values or more. For a small sample the result is smaller,
    by about 2% for 25 values.

    Examples
    --------
    >>> import numpy as np
    >>> from astropy.stats import SigmaClip
    >>> from photutils.background import BiweightScaleBackgroundRMS
    >>> data = np.arange(100.0)
    >>> sigma_clip = SigmaClip(sigma=3.0)
    >>> bkgrms = BiweightScaleBackgroundRMS(sigma_clip=sigma_clip)

    The background RMS value can be calculated by using the
    `calc_background_rms` method, e.g.:

    >>> bkgrms_value = bkgrms.calc_background_rms(data)
    >>> print(bkgrms_value)
    30.094338485893392

    Alternatively, the background RMS value can be calculated by calling
    the class instance as a function, e.g.:

    >>> bkgrms_value = bkgrms(data)
    >>> print(bkgrms_value)
    30.094338485893392
    """

    _repr_params = ('c', 'M', 'sigma_clip')

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def __init__(self, c=9.0, M=None, sigma_clip=SIGMA_CLIP):
        super().__init__(sigma_clip=sigma_clip)
        self.c = validate_number(c, 'c')
        self.M = M

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def calc_background_rms(self, data, axis=None, masked=False):
        data = _prepare_data(self.sigma_clip, data, axis)
        m_value = _prepare_biweight_location(self.M, data, axis)
        # Ignore RuntimeWarning where axis is all NaN
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            result = biweight_scale(data, c=self.c, M=m_value, axis=axis,
                                    ignore_nan=True)
        return _apply_masked(result, masked)
