# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for calculating the properties of sources defined by a
segmentation image.
"""

import functools
import warnings
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import cached_property

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.stats import gaussian_fwhm_to_sigma
from scipy.ndimage import map_coordinates

from photutils._future_column_names import get_future_column_names
from photutils.aperture import (BoundingBox, CircularAperture,
                                EllipticalAperture, RectangularAnnulus)
from photutils.aperture._batch_photometry import (FLAG_COL_BBOX_CLIPPED,
                                                  FLAG_COL_MASKED,
                                                  FLAG_COL_N_PIXELS,
                                                  FLAG_COL_NONFINITE_DATA,
                                                  FLAG_COL_NONFINITE_ERROR,
                                                  FLAG_COL_SEG,
                                                  FLAG_COL_SEG_MASKED,
                                                  FLAG_COL_UNCORRECTED,
                                                  FLAG_COL_UNCORRECTED_MASKED,
                                                  FLAG_COL_VALID, SHAPE_CIRCLE,
                                                  SHAPE_ELLIPSE,
                                                  batch_aperture_sums)
from photutils.aperture._batch_results import BatchApertureSums
from photutils.aperture._common import batch_image_dtype
from photutils.aperture._segmentation import (SEG_METHOD_CODES,
                                              batch_segmentation_image)
from photutils.segmentation._batch_catalog import (
    batch_adaptive_flux, batch_adaptive_masked_fraction,
    batch_adaptive_moments, batch_central_moments, batch_centroid_win,
    batch_flux_radius_prepare, batch_flux_radius_solve, batch_kron_radius,
    batch_local_background, batch_minmax_index, batch_moment_err,
    batch_perimeter, batch_quad_boxes, batch_raw_moments, batch_segment_gather)
from photutils.segmentation._batch_results import BatchFluxRadiusArgs
from photutils.segmentation.core import SegmentationImage
from photutils.segmentation.flags import (SEGMENTATION_FLAGS,
                                          decode_segmentation_flags)
from photutils.utils._deprecation import (DeprecatedDimensionlessArray,
                                          create_empty_deprecated_qtable,
                                          deprecated, deprecated_getattr,
                                          deprecated_positional_kwargs,
                                          deprecated_renamed_argument)
from photutils.utils._flags import update_flag_docstring
from photutils.utils._misc import (_get_meta, deepcopy_instance,
                                   get_cached_property_names,
                                   split_masked_array)
from photutils.utils._moments import (PIXEL_VARIANCE, adaptive_moments_errors,
                                      centroid_from_moments,
                                      covariance_determinant,
                                      covariance_from_moments,
                                      eigvals_from_covariance,
                                      floor_covariance_eigvals,
                                      inertia_tensor_from_moments,
                                      is_invalid_covariance,
                                      is_singular_covariance,
                                      orientation_from_covariance,
                                      pixel_to_sky_covariance,
                                      regularize_covariance,
                                      sky_orientation_from_covariance)
from photutils.utils._parameters import validate_table_columns
from photutils.utils._quantity_helpers import process_quantities
from photutils.utils._wcs_helpers import warn_invalid_wcs
from photutils.utils.cutouts import CutoutImage
from photutils.utils.exceptions import PhotutilsDeprecationWarning

__all__ = ['SourceCatalog']

# Default table columns for the to_table() output
_DEFAULT_COLUMNS = ('label', 'x_centroid', 'y_centroid', 'sky_centroid',
                    'bbox_xmin', 'bbox_xmax', 'bbox_ymin', 'bbox_ymax',
                    'area', 'semimajor_axis', 'semiminor_axis',
                    'orientation', 'eccentricity', 'min_value',
                    'max_value', 'segment_flux', 'segment_flux_err',
                    'kron_flux', 'kron_flux_err', 'flags')

# The centroid property selected by each value of the ``centroid``
# keyword of the circular aperture methods
_APERTURE_CENTROIDS = {'isophotal': 'centroid',
                       'windowed': 'centroid_win',
                       'quadratic': 'centroid_quad',
                       'adaptive': 'centroid_adaptive'}

# The inner rectangle of the local background annulus is this factor
# times the segment bounding box size
_LOCAL_BKG_SCALE = 1.5

# The minimum number of usable local background annulus pixels. The
# local background of a source with fewer pixels is zero.
_LOCAL_BKG_MIN_PIXELS = 10

# The default limits of the adaptive moments fit (the SourceCatalog
# ``adaptive_max_iter``, ``adaptive_max_shift``, and
# ``adaptive_max_moment`` keywords). They are the maximum number of
# iterations, the maximum drift of the center from its starting
# position along either axis in pixels, and the maximum absolute value
# of a second moment in pixels**2. These are the default
# ``max_mom2_iter``, ``max_ashift``, and ``max_amoment`` of
# ``galsim.hsm.HSMParams``.
_ADAPTIVE_MAX_ITER = 400
_ADAPTIVE_MAX_SHIFT = 15.0
_ADAPTIVE_MAX_MOMENT = 8000.0

# The largest ``adaptive_max_iter``, which the adaptive moments kernel
# takes as a C int
_ADAPTIVE_MAX_ITER_LIMIT = 2**31 - 1

# The record of one source in the adaptive moments kernel output, with
# the fit ``(x, y, mxx, myy, mxy, rho4)``, the status code, and the
# number of iterations. A structured array, unlike a tuple of arrays,
# is sliced per source when a catalog is indexed.
_ADAPTIVE_DTYPE = np.dtype([('moments', np.float64, (6,)),
                            ('status', np.intp), ('n_iter', np.intp)])

# The record of one source in the propagated errors of the adaptive
# moments fit, with the flux variance and the covariance matrix of the
# fit parameters ``(x, y, mxx, mxy, myy)``
_ADAPTIVE_ERROR_DTYPE = np.dtype([('flux_var', np.float64),
                                  ('param_cov', np.float64, (5, 5))])


class _SegmentValues:
    """
    The unmasked pixel values within the segments of many sources,
    packed into one array.

    This is the container form of the ``batch_segment_gather`` outputs.
    Indexing it with an integer, slice, index array, or boolean mask
    returns a new container holding the selected sources (an integer
    index gives a one-source container, never a bare array), which lets
    `SourceCatalog.__getitem__` slice the cached values along the
    source axis. Iterating over it yields the 1D array of each source.

    Parameters
    ----------
    packed : 1D `~numpy.ndarray`
        The packed values of all sources in row-major pixel order, with
        a single NaN placeholder for a source with no unmasked pixels.

    offsets : 1D `~numpy.ndarray`
        The start offset of each source in ``packed``, with length
        ``n_sources + 1``.

    counts : 1D `~numpy.ndarray`
        The number of unmasked pixels of each source (zero for a
        completely masked source, which occupies one placeholder slot).
    """

    __slots__ = ('counts', 'offsets', 'packed')

    def __init__(self, packed, offsets, counts):
        self.packed = packed
        self.offsets = offsets
        self.counts = counts

    def __len__(self):
        return len(self.counts)

    def __iter__(self):
        return iter(self.values)

    def __getitem__(self, index):
        idx = np.atleast_1d(np.arange(len(self))[index])
        sizes = self.sizes[idx]
        offsets = np.zeros(len(idx) + 1, dtype=np.intp)
        np.cumsum(sizes, out=offsets[1:])
        # The position of each selected value in the parent packed array
        pos = (np.repeat(self.offsets[idx] - offsets[:-1], sizes)
               + np.arange(offsets[-1]))
        return _SegmentValues(self.packed[pos], offsets, self.counts[idx])

    @property
    def sizes(self):
        """
        The number of packed slots of each source (one for a completely
        masked source).
        """
        return np.diff(self.offsets)

    @property
    def values(self):
        """
        A list of the 1D value arrays of each source (a single NaN for
        a completely masked source).
        """
        return np.split(self.packed, self.offsets[1:-1])

    def reduce(self, ufunc, *, transform=None):
        """
        Reduce the values of each source with a ufunc.

        Parameters
        ----------
        ufunc : `~numpy.ufunc`
            The NumPy ufunc to apply (e.g., `~numpy.add`,
            `~numpy.minimum`, `~numpy.maximum`).

        transform : callable or `None`, optional
            An optional transformation to apply to the packed values
            before reducing (e.g., `~numpy.square`).

        Returns
        -------
        result : 1D `~numpy.ndarray`
            The per-source reduction (NaN for a completely masked
            source).
        """
        packed = self.packed
        if transform is not None:
            packed = transform(packed)
        return ufunc.reduceat(packed, self.offsets[:-1])


def _concatenate_aperture_sums(results):
    """
    Concatenate per-chunk ``batch_aperture_sums`` results along the
    source axis.

    Only the per-source fields are combined. The fields of the packed
    per-pixel output (``starts``, ``sum_values``, ``sum_fracs``,
    ``sum_errsq``, and ``sum_counts``), which hold no data unless the
    driver is called with ``emit_sum``, are not merged and are returned
    as `None`.

    Parameters
    ----------
    results : list of `~photutils.aperture._batch_results.BatchApertureSums`
        The per-chunk driver results, in source order.

    Returns
    -------
    result : `~photutils.aperture._batch_results.BatchApertureSums`
        The combined per-source results.
    """
    packed = ('starts', 'sum_values', 'sum_fracs', 'sum_errsq',
              'sum_counts')
    fields = {name: np.concatenate([getattr(result, name)
                                    for result in results])
              for name in BatchApertureSums._fields if name not in packed}
    return BatchApertureSums(**fields, **dict.fromkeys(packed))


def _concatenate_arrays(results):
    """
    Concatenate per-chunk tuples of per-source arrays, element by
    element, along the source axis.

    Parameters
    ----------
    results : list of tuple of `~numpy.ndarray`
        The per-chunk kernel outputs, in source order.

    Returns
    -------
    result : tuple of `~numpy.ndarray`
        The combined per-source arrays.
    """
    return tuple(np.concatenate(parts)
                 for parts in zip(*results, strict=True))


def _concatenate_segment_gathers(results):
    """
    Concatenate per-chunk ``batch_segment_gather`` results along the
    source axis.

    The packed buffers are concatenated and the per-source offsets
    (which have one more entry than the sources of a chunk) are
    rebased to the combined buffer.

    Parameters
    ----------
    results : list of tuple
        The per-chunk ``(packed, offsets, counts)`` outputs, in
        source order.

    Returns
    -------
    packed, offsets, counts : tuple of `~numpy.ndarray`
        The combined outputs.
    """
    packed = np.concatenate([result[0] for result in results])
    counts = np.concatenate([result[2] for result in results])
    offsets = np.empty(len(counts) + 1, dtype=np.intp)
    start = 0
    total = 0
    for _packed, chunk_offsets, chunk_counts in results:
        n_chunk = len(chunk_counts)
        offsets[start:start + n_chunk] = chunk_offsets[:-1] + total
        start += n_chunk
        total += chunk_offsets[-1]
    offsets[-1] = total
    return packed, offsets, counts


def _concatenate_flux_radius_args(results):
    """
    Concatenate per-chunk ``batch_flux_radius_prepare`` results along
    the source axis.

    The packed ``values`` buffers are concatenated and the per-source
    ``starts`` are rebased to the combined buffer.

    Parameters
    ----------
    results : list of `BatchFluxRadiusArgs`
        The per-chunk driver results, in source order.

    Returns
    -------
    result : `~photutils.segmentation._batch_results.BatchFluxRadiusArgs`
        The combined per-source inputs.
    """
    offsets = np.cumsum([0] + [len(result.values) for result in results])
    starts = np.concatenate([result.starts + offset for result, offset
                             in zip(results, offsets[:-1], strict=True)])
    scalars = ('use_exact', 'subpixels')
    fields = {name: np.concatenate([getattr(result, name)
                                    for result in results])
              for name in BatchFluxRadiusArgs._fields
              if name not in ('starts', *scalars)}
    return BatchFluxRadiusArgs(**fields, starts=starts,
                               **{name: getattr(results[0], name)
                                  for name in scalars})


def _batch_gini(values):
    """
    Compute the Gini coefficient of the segment pixel values of many
    sources.

    This is the vectorized form of `photutils.morphology.gini` applied
    to each source's unmasked (finite) absolute pixel values. The
    result is NaN for a source with no pixels, 0.0 for a single pixel
    or a zero mean, and otherwise the Lotz et al. (2004) sum over the
    sorted values.

    The values of each source are sorted with NumPy in a Python loop
    rather than with the compiled ``batch_gini`` kernel used by
    `~photutils.aperture.ApertureStats`. NumPy's vectorized sort
    beats the kernel's scalar introsort for sources of more than ~50
    pixels. The kernel is faster only for very small sources, where the
    per-source Python overhead of this loop dominates.

    Parameters
    ----------
    values : `_SegmentValues`
        The packed segment pixel values of the sources.

    Returns
    -------
    result : 1D `~numpy.ndarray`
        The Gini coefficient of each source.
    """
    packed = values.packed
    offsets = values.offsets
    counts = values.counts
    sizes = values.sizes
    starts = offsets[:-1]
    # Sort the absolute values within each source in place (a single
    # sort per source is much cheaper than one lexsort over all of the
    # values). The placeholder values of empty sources are harmless
    # because their results are set to NaN below.
    values = np.abs(np.nan_to_num(packed))
    for start, stop in zip(starts, offsets[1:], strict=True):
        values[start:stop].sort()
    # 1-based rank of each value within its source
    rank = np.arange(len(values)) - np.repeat(starts, sizes) + 1
    n_pixels = np.repeat(counts, sizes)
    kernel = (2.0 * rank - n_pixels - 1) * values

    # Ignore RuntimeWarning from the empty and single-pixel sources
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mean = np.add.reduceat(values, starts) / counts
        normalization = mean * counts * (counts - 1)
        result = np.add.reduceat(kernel, starts) / normalization
    result[normalization == 0.0] = 0.0
    result[counts == 1] = 0.0
    result[counts == 0] = np.nan
    return result


# Remove in 4.0
_DEPRECATED_ATTRIBUTES = {
    'add_extra_property': 'add_property',
    'apermask_method': 'aperture_mask_method',
    'background': 'background_cutout',
    'background_ma': 'background_cutout_masked',
    'convdata': 'conv_data_cutout',
    'convdata_ma': 'conv_data_cutout_masked',
    'covar_sigx2': 'covariance_xx',
    'covar_sigxy': 'covariance_xy',
    'covar_sigy2': 'covariance_yy',
    'cutout_maxval_index': 'cutout_max_value_index',
    'cutout_minval_index': 'cutout_min_value_index',
    'cxx': 'ellipse_cxx',
    'cxy': 'ellipse_cxy',
    'cyy': 'ellipse_cyy',
    'data': 'data_cutout',
    'data_ma': 'data_cutout_masked',
    'error': 'error_cutout',
    'error_ma': 'error_cutout_masked',
    'extra_properties': 'custom_properties',
    'fluxfrac_radius': 'flux_radius',
    'get_label': 'select_label',
    'get_labels': 'select_labels',
    'kron_fluxerr': 'kron_flux_err',
    'localbkg_width': 'local_bkg_width',
    'maxval_index': 'max_value_index',
    'maxval_xindex': 'max_value_xindex',
    'maxval_yindex': 'max_value_yindex',
    'minval_index': 'min_value_index',
    'minval_xindex': 'min_value_xindex',
    'minval_yindex': 'min_value_yindex',
    'nlabels': 'n_labels',
    'remove_extra_properties': 'remove_properties',
    'remove_extra_property': 'remove_property',
    'rename_extra_property': 'rename_property',
    'segment': 'segment_cutout',
    'segment_fluxerr': 'segment_flux_err',
    'segment_ma': 'segment_cutout_masked',
    'semimajor_sigma': 'semimajor_axis',
    'semiminor_sigma': 'semiminor_axis',
    'sky_centroid_dec_err': 'sky_centroid_lat_err',
    'sky_centroid_quad_dec_err': 'sky_centroid_quad_lat_err',
    'sky_centroid_quad_ra_err': 'sky_centroid_quad_lon_err',
    'sky_centroid_ra_err': 'sky_centroid_lon_err',
    'sky_centroid_win_dec_err': 'sky_centroid_win_lat_err',
    'sky_centroid_win_ra_err': 'sky_centroid_win_lon_err',
    'xcentroid': 'x_centroid',
    'xcentroid_quad': 'x_centroid_quad',
    'xcentroid_win': 'x_centroid_win',
    'ycentroid': 'y_centroid',
    'ycentroid_quad': 'y_centroid_quad',
    'ycentroid_win': 'y_centroid_win',
}

# The version in which each attribute name was deprecated
_DEPRECATED_SINCE = {
    **dict.fromkeys(_DEPRECATED_ATTRIBUTES, '3.0'),
    **dict.fromkeys(('sky_centroid_dec_err', 'sky_centroid_quad_dec_err',
                     'sky_centroid_quad_ra_err', 'sky_centroid_ra_err',
                     'sky_centroid_win_dec_err', 'sky_centroid_win_ra_err'),
                    '3.2'),
}

_DEPRECATED_META_KEYS = {
    'localbkg_width': 'local_bkg_width',
    'apermask_method': 'aperture_mask_method',
}

# Public nonunderscore attributes that must never be collapsed to a
# scalar for a single-source (scalar) catalog (see __getattribute__).
_SCALAR_EXCLUDE = frozenset({'isscalar', 'n_labels', 'labels', 'properties',
                             'custom_properties', 'default_columns',
                             'kron_params'})


def use_detcat(method):
    """
    Decorate a method so that it returns the value from the detection
    catalog, if one was input, instead of calculating it.

    Parameters
    ----------
    method : function
        The method to be decorated.

    Returns
    -------
    decorator : function
        The decorated method.
    """
    @functools.wraps(method)
    def _use_detcat(self, *args, **kwargs):
        if self._detection_catalog is None:
            return method(self, *args, **kwargs)

        return getattr(self._detection_catalog, method.__name__)

    return _use_detcat


def _update_flags_docstring(func):
    """
    Decorator to insert the segmentation flag descriptions into a
    docstring.

    The ``<flag_descriptions>`` placeholder in the function docstring is
    replaced with a bullet list generated from ``SEGMENTATION_FLAGS``.

    Parameters
    ----------
    func : function
        The function to decorate.

    Returns
    -------
    func : function
        The decorated function with an updated docstring.
    """
    return update_flag_docstring(func, SEGMENTATION_FLAGS, indent=None)


class SourceCatalog:
    """
    Class to create a catalog of photometry and morphological properties
    for sources defined by a segmentation image.

    Parameters
    ----------
    data : 2D `~numpy.ndarray`, `~numpy.ma.MaskedArray`, or \
            `~astropy.units.Quantity`
        The 2D array from which to calculate the source photometry and
        properties. If ``convolved_data`` is input, then a convolved
        version of ``data`` will be used instead of ``data`` to
        calculate the source centroid and morphological properties.
        Source photometry is always measured from ``data``. For
        accurate source properties and photometry, ``data`` should be
        background-subtracted. Nonfinite ``data`` values (NaN and inf)
        are automatically masked. If ``data`` is a
        `~numpy.ma.MaskedArray`, its mask is combined with the input
        ``mask``.

    segmentation_image : `~photutils.segmentation.SegmentationImage`
        A `~photutils.segmentation.SegmentationImage` object defining
        the sources.

    convolved_data : 2D `~numpy.ndarray`, `~numpy.ma.MaskedArray`, or \
            `~astropy.units.Quantity`, optional
        The 2D array used to calculate the source centroid and
        morphological properties. Typically, ``convolved_data``
        should be the input ``data`` array convolved by the
        same smoothing kernel that was applied to the detection
        image when deriving the source segments (e.g., see
        :func:`~photutils.segmentation.detect_sources`). If
        ``convolved_data`` is `None`, then the unconvolved ``data``
        will be used instead. ``convolved_data`` must have the same
        shape as the input ``data``. If ``data`` is a
        `~astropy.units.Quantity` array then ``convolved_data`` must
        be a `~astropy.units.Quantity` array (and vice versa) with
        identical units. Nonfinite ``convolved_data`` values (NaN and
        inf) are not automatically masked, unless they are at the same
        position of nonfinite values in the input ``data`` array. Such
        pixels can be masked using the ``mask`` keyword. A pixel with
        a nonfinite ``data`` value and a finite ``convolved_data``
        value (e.g., a NaN value that
        :func:`~astropy.convolution.convolve` interpolated over) is
        included in the isophotal centroid and morphological properties
        with its ``convolved_data`` value, unlike a pixel masked with
        the ``mask`` keyword. It does not contribute to the errors of
        the isophotal centroid. To exclude such pixels from these
        properties, include them in the input ``mask`` (e.g.,
        ``mask=~np.isfinite(data)``). A source whose ``data`` values
        are all nonfinite is completely masked, so these properties
        are NaN for it, also where its ``convolved_data`` values are
        finite. If ``convolved_data`` is a
        `~numpy.ma.MaskedArray`, its mask is combined with the input
        ``mask``.

    error : 2D `~numpy.ndarray` or `~astropy.units.Quantity`, optional
        The total error array corresponding to the input ``data``
        array. ``error`` is assumed to include *all* sources of
        error, including the Poisson error of the sources (see
        `~photutils.utils.calc_total_error`). ``error`` must have
        the same shape as the input ``data``. If ``data`` is a
        `~astropy.units.Quantity` array then ``error`` must be a
        `~astropy.units.Quantity` array (and vice versa) with identical
        units. Nonfinite ``error`` values (NaN and inf) are not
        automatically masked, unless they are at the same position of
        nonfinite values in the input ``data`` array. Such pixels can
        be masked using the ``mask`` keyword. See the Notes section
        below for details on the error propagation.

    mask : 2D `~numpy.ndarray` (bool), optional
        A boolean mask with the same shape as ``data`` where a `True`
        value indicates the corresponding element of ``data`` is masked.
        Masked data are excluded from all calculations. Nonfinite
        values (NaN and inf) in the input ``data`` are automatically
        masked.

    background : 2D `~numpy.ndarray` or `~astropy.units.Quantity`, optional
        The background level that was *previously* present in the
        input ``data``. ``background`` must be a 2D image with
        the same shape as the input ``data``. If ``data`` is a
        `~astropy.units.Quantity` array then ``background`` must
        be a `~astropy.units.Quantity` array (and vice versa) with
        identical units. Inputting the ``background`` merely allows
        for its properties to be measured within each source segment.
        The input ``background`` does *not* get subtracted from the
        input ``data``, which should already be background-subtracted.
        Nonfinite ``background`` values (NaN and inf) are not
        automatically masked, unless they are at the same position of
        nonfinite values in the input ``data`` array. Such pixels can
        be masked using the ``mask`` keyword.

    wcs : WCS object or `None`, optional
        A world coordinate system (WCS) transformation that
        supports the `astropy shared interface for WCS
        <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_ (e.g.,
        `astropy.wcs.WCS`, `gwcs.wcs.WCS`). The WCS must be a
        two-dimensional celestial WCS. If `None`, then all
        sky-based properties will be set to `None`. This keyword will be
        ignored if ``detection_catalog`` is input.

    local_bkg_width : int, optional
        The width of the rectangular annulus used to compute a
        local background around each source. If zero, then no local
        background subtraction is performed. The local background
        affects the ``min_value``, ``max_value``, ``segment_flux``,
        ``kron_flux``, and ``flux_radius`` properties. It is also used
        when calculating circular and Kron aperture photometry (i.e.,
        `circular_photometry` and `kron_photometry`). It is subtracted
        in the adaptive moments fit and its flux (e.g.,
        `covariance_adaptive` and `flux_adaptive`). It does not affect
        the isophotal moment-based morphological properties of the
        source.

    aperture_mask_method : {'correct', 'mask', 'none'}, optional
        The method used to handle neighboring sources when performing
        aperture photometry (e.g., circular apertures or elliptical Kron
        apertures). This parameter also affects the Kron radius, the
        windowed centroids, `flux_radius`, and the adaptive moments
        properties (e.g., `covariance_adaptive`). The options are:

        * 'correct': replace pixels assigned to neighboring sources
          with the pixels on the opposite side of the source center
          (equivalent to MASK_TYPE=CORRECT in SourceExtractor).

        * 'mask': mask pixels assigned to neighboring sources
          (equivalent to MASK_TYPE=BLANK in SourceExtractor).

        * 'none': do not mask any pixels (equivalent to MASK_TYPE=NONE
          in SourceExtractor).

        The `circular_photometry` and `kron_photometry` methods can
        use another method for a single call.

        This keyword will be ignored if ``detection_catalog`` is
        input. In that case, the ``aperture_mask_method`` set in the
        ``detection_catalog`` will be used.

    kron_params : 1D sequence of 2 or 3 floats, optional
        The parameters used to determine the Kron aperture.
        The first item is the scaling parameter of the unscaled Kron
        radius and the second item represents the minimum value for
        the unscaled Kron radius in pixels. The optional third item is
        the minimum circular radius in pixels. If ``kron_params[0]``
        * `kron_radius` * sqrt(`semimajor_axis` * `semiminor_axis`)
        is less than or equal to this radius, then the Kron aperture
        will be a circle with this minimum radius. This keyword will be
        ignored if ``detection_catalog`` is input.

    adaptive_max_iter : int, optional
        The maximum number of iterations of the adaptive moments fit
        (see `covariance_adaptive`). A fit that does not converge
        within this number of iterations has an `adaptive_status` of
        2. The default of 400 is the default ``max_mom2_iter`` of
        ``galsim.hsm.HSMParams``. The value must be no larger than
        ``2**31 - 1``. This keyword will be ignored if
        ``detection_catalog`` is input.

    adaptive_max_shift : float, optional
        The maximum distance in pixels, along either axis, that the
        center of the adaptive moments fit may move from its starting
        position (the isophotal `centroid`). A fit that exceeds it has
        an `adaptive_status` of 3. The default of 15 pixels is the
        default ``max_ashift`` of ``galsim.hsm.HSMParams``. A very
        large source may need a larger value. This keyword will be
        ignored if ``detection_catalog`` is input.

    adaptive_max_moment : float, optional
        The maximum absolute value of the second moments of the
        adaptive moments fit, in pixels squared. A fit that exceeds it
        has an `adaptive_status` of 4. The default of 8000 pixels
        squared is the default ``max_amoment`` of
        ``galsim.hsm.HSMParams``. It limits the standard deviation of
        the fitted Gaussian along the x and y axes to about 89 pixels,
        so a larger source needs a larger value. The value must be
        finite. This keyword will be ignored if ``detection_catalog``
        is input.

    detection_catalog : `SourceCatalog`, optional
        A `SourceCatalog` object for the detection image. The
        segmentation image used to create the detection catalog must be
        the same one input to ``segmentation_image``. If input, then
        the detection catalog source centroids and morphological/shape
        properties will be returned instead of calculating them from
        the input ``data``. The `gini` coefficient is not one of
        them. It describes the distribution of the pixel values, so
        it is measured from the input ``data``. The `area` is that
        of the detection catalog, while `segment_flux_area` is the
        unmasked area in the input ``data``. The detection catalog
        centroids and shape properties will also be used to perform
        aperture photometry (i.e., circular and Kron). If
        ``detection_catalog`` is input, then the input ``wcs``,
        ``aperture_mask_method``, ``kron_params``,
        ``adaptive_max_iter``, ``adaptive_max_shift``, and
        ``adaptive_max_moment`` keywords will be ignored. This
        keyword affects
        `circular_photometry` (including returned apertures), all Kron
        parameters (Kron radius, flux, flux errors, apertures, and
        custom `kron_photometry`), and `flux_radius`. The aperture
        fluxes and `flux_radius` are measured in the input ``data``
        using the detection catalog centroids and Kron apertures.
        `flux_radius` is the radius that encloses the given fraction
        of the Kron flux measured in the input ``data``, so it is not
        the ``flux_radius`` of the detection catalog. The windowed
        centroids are those of the detection catalog, which uses its
        own half-light radius to compute them. The adaptive moments
        properties are also those of the detection catalog, except for
        `flux_adaptive`, `flux_adaptive_err`, and
        `masked_fraction_adaptive`, which are measured in the input
        ``data`` using the detection catalog adaptive moments.

    n_threads : int, optional
        The number of threads to use for the compiled per-source
        measurements: the isophotal moments and their errors, the
        segment pixel statistics (e.g., `segment_flux`), the windowed
        and quadratic centroids, `perimeter`, the local background,
        the Kron radii and photometry, `circular_photometry`,
        `flux_radius`, and the adaptive moments, and thus every
        property derived from them. The default is 1 (no
        multithreading). When ``n_threads`` > 1, the sources are
        divided into chunks that are processed concurrently. The
        per-source results are independent, so they are identical to
        the single-threaded computation. The underlying kernels release
        the Python global interpreter lock (GIL), so multithreading can
        significantly speed up these measurements for many sources.

    progress_bar : bool, optional
        Whether to display a progress bar when calculating properties.

        .. deprecated:: 3.1
           This keyword argument is deprecated and will be removed in
           version 4.0. All property calculations are now computed for
           all sources at once in compiled code, so no progress bar is
           displayed and this keyword has no effect.

    Notes
    -----
    ``data`` should be background-subtracted for accurate source
    photometry and properties. The previously-subtracted background can
    be passed into this class to calculate properties of the background
    for each source.

    Note that this class does not convert input data in
    surface-brightness units to flux or counts. Conversion from
    surface-brightness units should be performed before using this
    class.

    `SourceExtractor`_'s centroid and morphological parameters are
    always calculated from a convolved, or filtered, "detection"
    image (``convolved_data``), i.e., the image used to define the
    segmentation image. The usual downside of the filtering is the
    sources will be made more circular than they actually are. If
    you wish to reproduce `SourceExtractor`_ centroid and morphology
    results, then input the ``convolved_data``. If ``convolved_data``
    is `None`, then the unfiltered ``data`` will be used for the source
    centroid and morphological parameters.

    Negative data values within the source segment are set to zero
    when calculating morphological properties based on image moments.
    Negative values could occur, for example, if the segmentation
    image was defined from a different image (e.g., different
    bandpass) or if the background was oversubtracted. However,
    `~photutils.segmentation.SourceCatalog.segment_flux` always
    includes the contribution of negative ``data`` values. Note that
    `~photutils.aperture.ApertureStats` does not set negative values to
    zero, because an aperture on background-subtracted data contains
    many negative sky pixels whose removal would bias the centroid and
    the shape properties.

    Most properties are computed for all sources at once in compiled
    code that reads the ``data``, ``error``, ``convolved_data``, and
    ``background`` arrays, the segmentation array, and a uint8 mask
    plane. C-contiguous, native byte-order image arrays that are all
    float32 or all float64 are read directly, as is a C-contiguous,
    native byte-order int32 or intp segmentation array, so no copies of
    them are made. Image arrays that are not all float32 or all float64
    (e.g., float32 ``data`` with a float64 ``error`` array, or integer
    arrays) are converted, where needed, to working copies in a common
    dtype, which is float64 unless every image array is a
    floating-point array of at most 4 bytes per value. A segmentation
    array with another integer dtype is converted to intp. Any working
    copies are built on first use and kept for the lifetime of the
    catalog (they are shared with sliced catalogs). All calculations
    are performed in float64 regardless of the input dtype, so
    float32 inputs give the same results as the same values input as
    float64 (to within floating-point rounding). If memory is a
    concern, input all of the image arrays as C-contiguous, native
    byte-order arrays with the same float32 or float64 dtype.
    Otherwise, call
    `~photutils.segmentation.SourceCatalog.release_cache` after
    calculating the desired properties to free the working copies.

    The input ``error`` array is assumed to include *all* sources
    of error, including the Poisson error of the sources.
    `~photutils.segmentation.SourceCatalog.segment_flux_err` is simply
    the quadrature sum of the pixel-wise total errors over the
    unmasked pixels within the source segment:

    .. math::

        \\Delta F = \\sqrt{\\sum_{i \\in S}
            \\sigma_{\\mathrm{tot}, i}^2}

    where :math:`\\Delta F` is
    `~photutils.segmentation.SourceCatalog.segment_flux_err`,
    :math:`S` are the unmasked pixels in the source segment, and
    :math:`\\sigma_{\\mathrm{tot}, i}` is the input ``error`` array.

    For the aperture-based fluxes (e.g.,
    `~photutils.segmentation.SourceCatalog.kron_flux` and
    `~photutils.segmentation.SourceCatalog.circular_photometry`), the
    flux is the sum of the pixel values weighted by their aperture
    overlap fractions. The flux error therefore weights each pixel
    variance by the squared overlap fraction: :math:`\\Delta F =
    \\sqrt{\\sum_{i \\in A} w_i^2 \\sigma_{\\mathrm{tot}, i}^2}`, where
    :math:`w_i` are the aperture overlap fractions and :math:`A` are the
    unmasked pixels within the aperture.

    Custom errors for source segments can be calculated using the
    `~photutils.segmentation.SourceCatalog.error_cutout_masked` and
    `~photutils.segmentation.SourceCatalog.background_cutout_masked`
    properties, which are 2D `~numpy.ma.MaskedArray` cutout versions of
    the input ``error`` and ``background`` arrays. The mask is `True`
    for pixels outside the source segment, masked pixels from the
    ``mask`` input, or any nonfinite ``data`` values (NaN and inf).

    **Scalar vs. Multisource Catalogs**

    A `SourceCatalog` can represent a single source or multiple
    sources. Most properties adapt their return type accordingly. For
    a multisource catalog, properties return arrays or lists (one
    element per source). For a single-source (scalar) catalog, the
    same properties return a scalar value or a single object. For
    example, `kron_aperture` returns a list of aperture objects for a
    multisource catalog, but a single aperture object for a scalar
    catalog. Similarly, `data_cutout` returns a list of 2D cutout arrays
    for a multisource catalog, but a single 2D array for a scalar
    catalog. A scalar catalog is created when a multisource catalog is
    indexed to select a single source.

    .. _SourceExtractor: https://sextractor.readthedocs.io/en/latest/
    """

    # Cached properties whose values cannot be sliced per source
    # (buffers packed across sources or tuples of per-source arrays).
    # __getitem__ drops them from the sliced catalog, which recomputes
    # them on demand.
    _recompute_on_slice = ('_flux_radius_optimizer_args',
                           '_local_background_batch')

    @deprecated_renamed_argument('segment_img', 'segmentation_image', '3.0',
                                 until='4.0')
    @deprecated_renamed_argument('localbkg_width', 'local_bkg_width',
                                 '3.0', until='4.0')
    @deprecated_renamed_argument('apermask_method', 'aperture_mask_method',
                                 '3.0', until='4.0')
    @deprecated_renamed_argument('detection_cat', 'detection_catalog', '3.0',
                                 until='4.0')
    @deprecated_renamed_argument('progress_bar', None, '3.1', until='4.0')
    def __init__(self, data, segmentation_image, *, convolved_data=None,
                 error=None, mask=None, background=None, wcs=None,
                 local_bkg_width=0, aperture_mask_method='correct',
                 kron_params=(2.5, 1.4, 0.0),
                 adaptive_max_iter=_ADAPTIVE_MAX_ITER,
                 adaptive_max_shift=_ADAPTIVE_MAX_SHIFT,
                 adaptive_max_moment=_ADAPTIVE_MAX_MOMENT,
                 detection_catalog=None, n_threads=1, progress_bar=False):

        # Remove in 4.0, and validate the wcs instead. The stack level
        # skips the frames of the five deprecated_renamed_argument
        # decorators.
        if wcs is not None:
            warn_invalid_wcs(wcs, stacklevel=8)

        data, mask = split_masked_array(data, mask)
        convolved_data, mask = split_masked_array(convolved_data, mask)

        inputs = (data, convolved_data, error, background)
        names = ('data', 'convolved_data', 'error', 'background')
        inputs, unit = process_quantities(inputs, names)
        (data, convolved_data, error, background) = inputs

        self._data_unit = unit
        self._data = self._validate_array(data, 'data', shape=False)
        self._convolved_data = self._validate_array(convolved_data,
                                                    'convolved_data')
        self._segmentation_image = self._validate_segmentation_image(
            segmentation_image)
        self._error = self._validate_array(error, 'error')
        self._mask = self._validate_array(mask, 'mask')
        self._background = self._validate_array(background, 'background')
        self.wcs = wcs
        self.local_bkg_width = self._validate_local_bkg_width(
            local_bkg_width)
        self.aperture_mask_method = self._validate_aperture_mask_method(
            aperture_mask_method)
        self.kron_params = self._validate_kron_params(kron_params)
        self.adaptive_max_iter = self._validate_adaptive_max_iter(
            adaptive_max_iter)
        self.adaptive_max_shift = self._validate_positive_number(
            adaptive_max_shift, 'adaptive_max_shift', finite=False)
        self.adaptive_max_moment = self._validate_positive_number(
            adaptive_max_moment, 'adaptive_max_moment', finite=True)
        self.progress_bar = progress_bar

        if (isinstance(n_threads, bool)
                or not isinstance(n_threads, (int, np.integer))
                or n_threads < 1):
            msg = 'n_threads must be a positive integer'
            raise ValueError(msg)
        self.n_threads = int(n_threads)

        # Needed for ordering and isscalar
        # NOTE: calculate slices before labels for performance.
        #       _labels is initially always a nonscalar array, but
        #       it can become a numpy scalar after indexing/slicing.
        self._slices = self._segmentation_image.slices
        self._labels = self._segmentation_image.labels

        if self._labels.shape == (0,):
            msg = 'segmentation_image must have at least one nonzero label'
            raise ValueError(msg)

        self._detection_catalog = self._validate_detection_catalog(
            detection_catalog)
        attrs = ('wcs', 'aperture_mask_method', 'kron_params',
                 'adaptive_max_iter', 'adaptive_max_shift',
                 'adaptive_max_moment')
        if self._detection_catalog is not None:
            for attr in attrs:
                setattr(self, attr, getattr(self._detection_catalog, attr))

        if convolved_data is None:
            self._convolved_data = self._data

        self._aperture_mask_kwargs = {
            'circ': {'method': 'exact'},
            'kron': {'method': 'exact'},
            'flux_radius': {'method': 'exact'},
            'cen_win': {'method': 'center'},
        }

        self.default_columns = list(_DEFAULT_COLUMNS)

        self._custom_properties = []
        self._flux_radius_cache = {}

        # The full-image arrays used by the batch Cython drivers, filled
        # lazily by _get_batch_arrays. The dict is shared by reference
        # with sliced catalogs (see __getitem__), so whichever catalog
        # builds the arrays first populates it for all of them.
        self._batch_arrays_cache = {}

        self.meta = _get_meta()
        self._update_meta()

    def _validate_segmentation_image(self, segmentation_image):
        if not isinstance(segmentation_image, SegmentationImage):
            msg = 'segmentation_image must be a SegmentationImage'
            raise TypeError(msg)
        if segmentation_image.shape != self._data.shape:
            msg = 'segmentation_image and data must have the same shape'
            raise ValueError(msg)
        return segmentation_image

    def _validate_array(self, array, name, *, shape=True):
        if name == 'mask' and array is np.ma.nomask:
            array = None
        if array is not None:
            # UFuncTypeError is raised when subtracting float
            # local_background from int data, so convert to float
            array = np.asanyarray(array)
            if array.ndim != 2:
                msg = f'{name} must be a 2D array'
                raise ValueError(msg)
            if shape and array.shape != self._data.shape:
                msg = f'data and {name} must have the same shape'
                raise ValueError(msg)
            if name == 'mask':
                # A nonboolean mask would be used as a fancy index
                array = array.astype(bool, copy=False)
        return array

    @staticmethod
    def _validate_local_bkg_width(local_bkg_width):
        if local_bkg_width < 0:
            msg = 'local_bkg_width must be >= 0'
            raise ValueError(msg)
        local_bkg_width_int = int(local_bkg_width)
        if local_bkg_width_int != local_bkg_width:
            msg = 'local_bkg_width must be an integer'
            raise ValueError(msg)
        return local_bkg_width_int

    @staticmethod
    def _validate_aperture_mask_method(aperture_mask_method):
        if aperture_mask_method not in ('none', 'mask', 'correct'):
            msg = 'Invalid aperture_mask_method value'
            raise ValueError(msg)
        return aperture_mask_method

    @staticmethod
    def _validate_kron_params(kron_params):
        if np.ndim(kron_params) != 1:
            msg = 'kron_params must be 1D'
            raise ValueError(msg)
        n_params = len(kron_params)
        if n_params not in (2, 3):
            msg = 'kron_params must have 2 or 3 elements'
            raise ValueError(msg)
        if kron_params[0] <= 0:
            msg = 'kron_params[0] must be > 0'
            raise ValueError(msg)
        if kron_params[1] <= 0:
            msg = 'kron_params[1] must be > 0'
            raise ValueError(msg)
        if n_params == 3 and kron_params[2] < 0:
            msg = 'kron_params[2] must be >= 0'
            raise ValueError(msg)
        return tuple(kron_params)

    @staticmethod
    def _validate_adaptive_max_iter(adaptive_max_iter):
        # The upper limit is the largest value of the C int that the
        # adaptive moments kernel takes
        if (isinstance(adaptive_max_iter, bool)
                or not isinstance(adaptive_max_iter, (int, np.integer))
                or not 1 <= adaptive_max_iter <= _ADAPTIVE_MAX_ITER_LIMIT):
            msg = ('adaptive_max_iter must be a positive integer no larger '
                   f'than {_ADAPTIVE_MAX_ITER_LIMIT}')
            raise ValueError(msg)
        return int(adaptive_max_iter)

    @staticmethod
    def _validate_positive_number(value, name, *, finite):
        """
        Validate a positive real number and return it as a float.

        Only a real number is valid, so a string, `None`, a bool, a
        complex number, and a `~astropy.units.Quantity` are rejected.

        Parameters
        ----------
        value : float
            The value to validate.

        name : str
            The name of the value, for the error message.

        finite : bool
            Whether the value must be finite. If `False`, positive
            infinity is valid.

        Returns
        -------
        result : float
            The validated value.
        """
        array = np.asarray(value)
        valid = (not isinstance(value, u.Quantity) and array.ndim == 0
                 and array.dtype.kind in 'fiu' and array > 0
                 and (np.isfinite(array) or not finite))
        if not valid:
            kind = 'finite positive' if finite else 'positive'
            msg = f'{name} must be a {kind} number'
            raise ValueError(msg)
        return float(array)

    def _validate_detection_catalog(self, detection_catalog):
        if detection_catalog is None:
            return None

        if not isinstance(detection_catalog, SourceCatalog):
            msg = 'detection_catalog must be a SourceCatalog instance'
            raise TypeError(msg)
        if not np.array_equal(detection_catalog._segmentation_image,
                              self._segmentation_image):
            msg = ('detection_catalog must have same segmentation_image '
                   'as the input segmentation_image')
            raise ValueError(msg)
        return detection_catalog

    def _update_meta(self):
        meta_values = {}
        attrs = ('local_bkg_width', 'aperture_mask_method', 'kron_params',
                 'adaptive_max_iter', 'adaptive_max_shift',
                 'adaptive_max_moment')
        for attr in attrs:
            meta_values[attr] = getattr(self, attr)

        if not get_future_column_names():
            for old_name, new_name in _DEPRECATED_META_KEYS.items():
                meta_values[old_name] = meta_values[new_name]

        self.meta.update(meta_values)

    def _set_semode(self):
        # SE emulation
        self._aperture_mask_kwargs = {
            'circ': {'method': 'subpixel', 'subpixels': 5},
            'kron': {'method': 'center'},
            'flux_radius': {'method': 'subpixel', 'subpixels': 5},
            'cen_win': {'method': 'subpixel', 'subpixels': 11},
        }

    @property
    def properties(self):
        """
        A list of built-in source properties.
        """
        cached_properties = [name for name in self._cached_properties
                             if not name.startswith('_')]
        cached_properties.remove('isscalar')
        cached_properties.remove('n_labels')
        cached_properties.extend(['label', 'labels', 'slices'])
        cached_properties.sort()
        return cached_properties

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # The cached-property names are found once, when the class is
        # created, so the class is never modified while other threads
        # may read it
        cls._cached_properties = get_cached_property_names(cls)

    @staticmethod
    def _index_object_list(lst, index):
        """
        Index a list of heterogeneous objects using numpy-style
        indexing.

        A numpy object array is used to support fancy and boolean
        indices on lists of tuples or other structured objects.

        A sentinel ``None`` is appended (and then removed) to prevent
        numpy from recursing into nested sequences (e.g., tuples of
        slices).

        Parameters
        ----------
        lst : list
            The list of objects to index.

        index : int, slice, list, or array
            The index to apply to the list.

        Returns
        -------
        result : list or object
            A list for array results or the element itself for scalar
            (integer) indices.
        """
        result = np.array([*lst, None], dtype=object)[:-1][index]
        if isinstance(result, np.ndarray):
            return result.tolist()
        return result

    def __getitem__(self, index):
        if self.isscalar:
            msg = (f'A scalar {self.__class__.__name__!r} object cannot '
                   'be indexed')
            raise TypeError(msg)

        newcls = object.__new__(self.__class__)

        # Attributes defined in __init__ that are copied directly to the
        # new class
        init_attr = ('_data', '_segmentation_image', '_error', '_mask',
                     '_background', 'wcs', '_data_unit', '_convolved_data',
                     'local_bkg_width', 'aperture_mask_method',
                     'kron_params', 'adaptive_max_iter',
                     'adaptive_max_shift', 'adaptive_max_moment',
                     'n_threads', 'progress_bar', '_batch_arrays_cache')
        for attr in init_attr:
            setattr(newcls, attr, getattr(self, attr))

        # Copy mutable containers so that mutating the sliced catalog
        # (e.g., via add_property) does not also mutate the parent
        # catalog (and vice versa).
        newcls.default_columns = self.default_columns.copy()
        newcls._custom_properties = self._custom_properties.copy()
        newcls.meta = self.meta.copy()
        newcls._aperture_mask_kwargs = {
            key: value.copy()
            for key, value in self._aperture_mask_kwargs.items()}

        # _labels determines ordering and isscalar
        attr = '_labels'
        setattr(newcls, attr, getattr(self, attr)[index])

        # Need to slice detection_catalog, if input
        attr = '_detection_catalog'
        if getattr(self, attr) is None:
            setattr(newcls, attr, None)
        else:
            setattr(newcls, attr, getattr(self, attr)[index])

        # _slices is always stored as a list (one tuple of slices per
        # source), even for a scalar catalog. The public ``slices``
        # property is collapsed by __getattribute__.
        attr = '_slices'
        value = self._index_object_list(getattr(self, attr), index)
        if newcls.isscalar:
            value = [value]
        setattr(newcls, attr, value)

        # Slice the flux_radius cache values. Like the other private
        # per-source attributes, the cached arrays keep a length-1
        # leading axis for a scalar catalog. The cache and the instance
        # dict below are copied in one step before they are iterated,
        # because another thread may add to them at the same time.
        cache_index = [index] if newcls.isscalar else index
        newcls._flux_radius_cache = {
            key: value[cache_index]
            for key, value in dict(self._flux_radius_cache).items()}

        # Evaluated cached-property objects and extra properties
        keys = (set(self.__dict__)
                & (set(self._cached_properties)
                   | set(self._custom_properties)))
        # The packed caches are recomputed by the sliced catalog on
        # demand (its flux_radius cache is sliced above).
        keys.difference_update(self._recompute_on_slice)
        for key in keys:
            value = self.__dict__[key]

            # Do not insert attributes that are always scalar (e.g.,
            # isscalar, n_labels), i.e., not an array/list for each
            # source
            if np.isscalar(value):
                continue

            try:
                # Keep private ('_'-prefixed) cached properties as length-1
                # iterables. Such properties are never collapsed by
                # __getattribute__ and internal code relies on them
                # always being iterable.
                if isinstance(value, _SegmentValues):
                    # Always a container of at least one source
                    val = value[index]
                elif newcls.isscalar and key.startswith('_'):
                    if isinstance(value, np.ndarray):
                        val = value[:, np.newaxis][index]
                    else:
                        val = [value[index]]
                else:
                    val = value[index]
            except TypeError:
                # Apply fancy indices (e.g., array/list or bool
                # mask) to lists
                val = self._index_object_list(value, index)

            newcls.__dict__[key] = val
        return newcls

    def __str__(self):
        cls_name = f'<{self.__class__.__module__}.{self.__class__.__name__}>'
        with np.printoptions(threshold=25, edgeitems=5):
            fmt = [f'Length: {self.n_labels}', f'labels: {self.labels}']
        return f'{cls_name}\n' + '\n'.join(fmt)

    def __repr__(self):
        return self.__str__()

    def __len__(self):
        if self.isscalar:
            msg = f'Scalar {self.__class__.__name__!r} object has no len()'
            raise TypeError(msg)
        return self.n_labels

    def __iter__(self):
        for item in range(len(self)):
            yield self.__getitem__(item)

    # Remove in 4.0
    def __getattr__(self, name):
        return deprecated_getattr(self, name, _DEPRECATED_ATTRIBUTES,
                                  since=_DEPRECATED_SINCE, until='4.0')

    def __getattribute__(self, name):
        # Centralized scalar collapse. For a scalar (single-source)
        # catalog, public properties that return a length-1
        # array/list/tuple (or a scalar SkyCoord) are returned as a
        # scalar value. Private ('_'-prefixed) attributes are always
        # returned unchanged so that internal code can rely on iterable
        # values.
        value = super().__getattribute__(name)
        if (not name.startswith('_')
                and name not in _SCALAR_EXCLUDE
                and isinstance(value, (np.ndarray, SkyCoord, list, tuple))
                and self.isscalar):
            try:
                if len(value) == 1:
                    return value[0]
            except TypeError:  # value has no len
                pass
        return value

    def _make_scalar(self, value):
        """
        Return a scalar value for a scalar catalog if ``value`` is a
        length-1 sequence, otherwise return ``value`` unchanged.

        This is the method-call analog of the scalar collapse performed
        for attribute access by `__getattribute__`. Most callers pass
        a sequence with one entry per source. The plotting methods pass
        only the patches of the apertures that are not `None`.
        """
        if self.isscalar and len(value) == 1:
            return value[0]
        return value

    def _array(self, name):
        """
        Return the per-source attribute ``name`` with a leading (source)
        axis, so that internal code can always index along the source
        axis without repeating ``if self.isscalar`` checks.

        For a nonscalar (multisource) catalog this simply returns the
        attribute unchanged. For a scalar (single-source) catalog the
        value is first read through the normal attribute access, which
        applies the scalar collapse performed by `__getattribute__`
        (e.g., ``moments`` becomes a ``(4, 4)`` array and ``centroid`` a
        length-2 array). A single leading length-1 axis is then restored
        (``ndarray`` values and NumPy scalars are returned as arrays,
        while other objects are wrapped in a length-1 list).

        Reading the collapsed value rather than the raw stored value
        is important. A per-source array can be stored either with
        its leading length-1 axis intact (when computed directly for
        a scalar catalog) or with that axis already removed (when a
        multisource value is cached and then sliced to a scalar). Going
        through the scalar collapse normalizes both cases to the same
        shape, so this method is robust regardless of how the value was
        produced.
        """
        value = getattr(self, name)
        if not self.isscalar:
            return value
        if isinstance(value, np.ndarray):
            return value[np.newaxis, ...]
        if isinstance(value, np.generic):
            return np.asarray(value)[np.newaxis]
        return [value]

    def _get_batch_arrays(self):
        """
        Return the cached C-contiguous full-image arrays used by the
        batch Cython drivers.

        The dict holds the ``data`` and ``error`` arrays in the common
        image dtype (float32 or float64, see `batch_image_dtype`), a
        uint8 ``mask`` plane (bit 1 = input mask, bit 2 = nonfinite
        data), and an int32 or intp ``segm`` array (see
        `batch_segmentation_image`). Inputs already in the required
        form are stored without a copy. The dict itself is created in
        ``__init__`` and shared by reference with sliced catalogs (see
        ``__getitem__``), so the arrays are built once no matter which
        of the parent or sliced catalogs first needs them.

        Returns
        -------
        result : dict
            A dict with keys ``'data'``, ``'error'``, ``'mask'``,
            ``'segm'``, and ``'dtype'`` (the common image dtype). The
            ``'error'`` value is `None` if no error array was input.
            The ``'convdata'`` and ``'background'`` keys are added
            lazily by ``_get_batch_convdata`` and
            ``_get_batch_background``.
        """
        arrays = self._batch_arrays_cache
        if 'data' not in arrays:
            # The kernels need all of the images in a common dtype.
            dtype = batch_image_dtype(self._data, self._error,
                                      self._convolved_data,
                                      self._background)
            data = np.ascontiguousarray(self._data, dtype=dtype)
            error = None
            if self._error is not None:
                error = np.ascontiguousarray(self._error, dtype=dtype)
            mask_plane = np.zeros(data.shape, dtype=np.uint8)
            if self._mask is not None:
                mask_plane[self._mask] |= 1
            mask_plane[~np.isfinite(data)] |= 2
            segm = batch_segmentation_image(self._segmentation_image.data)
            arrays.update(data=data, error=error, mask=mask_plane,
                          segm=segm, dtype=dtype)
        return arrays

    def _get_batch_convdata(self):
        """
        Return the cached C-contiguous convolved-data array, in the
        common image dtype, used by the batch moment kernels.
        """
        arrays = self._get_batch_arrays()
        if 'convdata' not in arrays:
            if self._convolved_data is self._data:
                arrays['convdata'] = arrays['data']
            else:
                arrays['convdata'] = np.ascontiguousarray(
                    self._convolved_data, dtype=arrays['dtype'])
        return arrays['convdata']

    def _get_batch_background(self):
        """
        Return the cached C-contiguous background array, in the common
        image dtype, used by the batch segment gather.
        """
        arrays = self._get_batch_arrays()
        if 'background' not in arrays:
            arrays['background'] = np.ascontiguousarray(
                self._background, dtype=arrays['dtype'])
        return arrays['background']

    def _batch_labels(self):
        """
        Return the source labels as the C-contiguous intp array used by
        the batch Cython drivers.
        """
        return np.ascontiguousarray(np.atleast_1d(self.labels), dtype=np.intp)

    @cached_property
    def _batch_bboxes(self):
        """
        The per-source segment bounding boxes as an ``(n_labels, 4)``
        intp array with columns ``(iymin, iymax, ixmin, ixmax)``, where
        the maxima are exclusive.

        A 2D array (rather than a tuple of arrays) so that the cached
        value is sliced along the source axis by ``__getitem__``.
        """
        bboxes = np.empty((len(self._slices), 4), dtype=np.intp)
        for i, (slc_y, slc_x) in enumerate(self._slices):
            bboxes[i] = (slc_y.start, slc_y.stop, slc_x.start, slc_x.stop)
        return bboxes

    def _get_batch_bboxes(self):
        """
        Return the per-source segment bounding boxes as
        ``(iymin, iymax, ixmin, ixmax)`` C-contiguous intp arrays.
        """
        return tuple(np.ascontiguousarray(col)
                     for col in self._batch_bboxes.T)

    def _batch_bbox_args(self):
        """
        The per-source labels and segment bounding boxes as the
        ``per_source`` dict of `_threaded_batch` for the kernels that
        walk each source's bounding box.
        """
        iymin, iymax, ixmin, ixmax = self._get_batch_bboxes()
        return {'labels': self._batch_labels(), 'bbox_iymin': iymin,
                'bbox_iymax': iymax, 'bbox_ixmin': ixmin,
                'bbox_ixmax': ixmax}

    def _threaded_batch(self, func, per_source, *, packed=None,
                        merge=np.concatenate, **fixed):
        """
        Call a per-source batch kernel over contiguous chunks of
        sources, concurrently when ``n_threads`` > 1.

        The kernel is called as ``func(**per_source, **packed,
        **fixed)``. When ``n_threads`` > 1, the sources are divided into
        ``min(n_threads, n_sources)`` contiguous ranges. Each worker
        receives the corresponding row slices of the ``per_source``
        arrays (row slices of C-contiguous arrays are themselves
        C-contiguous), the corresponding regions of the ``packed``
        buffers, and the ``fixed`` arguments (e.g., the full-image
        arrays and scalar options) unchanged, so the kernels run
        concurrently on disjoint sources. The per-chunk outputs are
        combined with ``merge``, so the result is identical to the
        single-chunk call.

        Parameters
        ----------
        func : callable
            The batch kernel. It must release the GIL.

        per_source : dict
            The per-source arrays (one row per source), keyed by the
            kernel keyword name. A `None` value is passed unchanged.

        packed : dict, optional
            Packed per-pixel buffers, keyed by the kernel keyword name.
            Each source occupies the region given by the ``'starts'``
            and ``'counts'`` entries of ``per_source``, which must then
            be present. The chunk ``starts`` are rebased to the chunk
            buffer region.

        merge : callable, optional
            The function that combines the list of per-chunk outputs.
            The default concatenates arrays along the source axis.

        **fixed
            The remaining kernel keyword arguments, passed unchanged to
            every chunk.

        Returns
        -------
        result : object
            The (merged) kernel output.
        """
        packed = {} if packed is None else packed
        n_src = next(len(arr) for arr in per_source.values()
                     if arr is not None)
        n_chunks = min(self.n_threads, n_src)
        if n_chunks <= 1:  # 0 for no sources
            return func(**per_source, **packed, **fixed)

        edges = np.arange(n_chunks + 1) * n_src // n_chunks
        if packed:
            starts = per_source['starts']
            counts = per_source['counts']
            buffer_ends = starts + counts

        def run_chunk(i0, i1):
            chunk = {key: None if arr is None else arr[i0:i1]
                     for key, arr in per_source.items()}
            if packed:
                # The chunk region spans from the first source start to
                # the last source end (a skipped source may have a zero
                # count).
                buf0 = starts[i0]
                buf1 = buffer_ends[i0:i1].max(initial=buf0)
                chunk['starts'] = chunk['starts'] - buf0
                chunk.update({key: buffer[buf0:buf1]
                              for key, buffer in packed.items()})
            return func(**chunk, **fixed)

        with ThreadPoolExecutor(max_workers=n_chunks) as executor:
            results = list(executor.map(run_chunk, edges[:-1], edges[1:]))
        return merge(results)

    @cached_property
    def isscalar(self):
        """
        Whether the instance is scalar (i.e., a single source selected
        by indexing a catalog).
        """
        return self._labels.shape == ()

    @staticmethod
    def _has_len(value):
        if isinstance(value, str):
            return False
        try:
            # NOTE: cannot just check for __len__ attribute, because
            # it could exist, but raise an Exception for scalar objects
            len(value)
        except TypeError:
            return False
        return True

    def copy(self):
        """
        Return a deep copy of this SourceCatalog.

        Returns
        -------
        result : `SourceCatalog`
            A deep copy of this object.
        """
        return deepcopy(self)

    def __deepcopy__(self, memo):
        # Other threads may add cached properties and cache entries
        # while the copy runs
        return deepcopy_instance(
            self, memo,
            cache_names=('_flux_radius_cache', '_batch_arrays_cache'))

    def release_cache(self):
        """
        Release the cached full-image working arrays.

        The compiled routines that calculate the source properties read
        the input ``data``, ``error``, ``background``, and
        ``convolved_data`` arrays and the segmentation image directly
        when they are C-contiguous with native byte order, the image
        arrays are all ``float32`` or all ``float64``, and the
        segmentation array is ``int32`` or `numpy.intp`. Otherwise,
        working copies are created the first time they are needed and
        are then cached for the lifetime of the catalog, so that they
        are shared by all of the source properties. A 1 byte per pixel
        mask array is always cached.

        Call this method after calculating the desired properties to
        free that memory. Source properties that were already calculated
        are unaffected. The working arrays are recreated on demand if
        another property is later requested.

        The cache is shared with catalogs created by slicing this
        catalog, so it is also released for them. A catalog input as the
        ``detection_catalog`` has its own cache, which is not released
        by this method.

        Notes
        -----
        No copies are needed, and only the mask array is cached, when
        the conditions above are met. The image arrays are
        converted to ``float64`` copies, which need 8 bytes per pixel
        each, when their dtypes differ from each other (e.g.,
        ``float32`` data with a ``float64`` error array) or when any of
        them has another dtype (e.g., an integer dtype). For example,
        a 4096 x 4096 ``float32`` image input with ``float64``
        ``error`` and ``float32`` ``convolved_data`` arrays caches
        about 285 MB. Big-endian arrays (e.g., data read from a FITS
        file) and ``float16`` arrays are converted to native copies of
        the common dtype, which need 4 bytes per pixel for ``float32``
        and 8 bytes per pixel for ``float64``.

        Calling this method is worthwhile when all of the following are
        true:

        * The image is large and working copies are needed (see above),
          so the cache is a significant amount of memory.

        * All of the desired properties have been calculated, e.g.,
          after calling
          `~photutils.segmentation.SourceCatalog.to_table` or after
          accessing the last property that is needed.

        * The catalog object stays alive while other memory-intensive
          work is performed. The cache is freed along with the catalog
          when the catalog is deleted or goes out of scope, so there
          is no need to call this method on a catalog that is about to
          be discarded.

        Avoid calling this method between property calculations.
        The working arrays are then recreated for the next property,
        which costs a full-image copy of each input and does not lower
        the peak memory.

        The simplest way to avoid the working copies is to input all
        of the image arrays as C-contiguous arrays with the same
        ``float32`` or ``float64`` dtype. The results do not depend on
        the input dtype (to within floating-point rounding), because
        all calculations are performed in ``float64``.

        Examples
        --------
        >>> from photutils.datasets import make_4gaussians_image
        >>> from photutils.segmentation import (SourceCatalog,
        ...                                     detect_sources)
        >>> data = make_4gaussians_image().astype('float32')
        >>> segment_img = detect_sources(data, 50.0, n_pixels=10)
        >>> cat = SourceCatalog(data, segment_img)
        >>> tbl = cat.to_table()
        >>> cat.release_cache()
        """
        self._batch_arrays_cache.clear()

    @property
    def custom_properties(self):
        """
        A list of the user-defined source properties.
        """
        return self._custom_properties

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def add_property(self, name, value, overwrite=False):
        """
        Add a user-defined property as a new attribute.

        For example, the property ``name`` can then be included in the
        `to_table` ``columns`` keyword list to output the results in the
        table.

        The complete list of user-defined properties is stored in the
        `custom_properties` attribute.

        Parameters
        ----------
        name : str
            The name of the property. The name must not conflict with
            any of the built-in property names or attributes.

        value : array_like or float
            The value to assign. It must have one element per source
            (the same length as the catalog), or be a scalar for a
            single-source (scalar) catalog.

        overwrite : bool, optional
            If `True`, overwrite an existing user-defined property
            ``name``. Built-in attributes can never be overwritten.

        Raises
        ------
        ValueError
            If ``name`` is a built-in attribute, if ``name`` already
            exists and ``overwrite`` is `False`, or if ``value`` does
            not have the same number of elements as the catalog.
        """
        # dir() includes all class-level attributes (properties, cached
        # properties, and methods), so built-in methods (e.g., to_table)
        # cannot be clobbered even with overwrite=True
        internal_attributes = ((set(self.__dict__.keys())
                                | set(dir(self.__class__)))
                               - set(self.custom_properties))
        if name in internal_attributes:
            msg = f'{name} cannot be set because it is a built-in attribute'
            raise ValueError(msg)

        if not overwrite:
            if hasattr(self, name):
                msg = (f'{name} already exists as an attribute. Set '
                       'overwrite=True to overwrite an existing attribute.')
                raise ValueError(msg)
            if name in self._custom_properties:
                msg = (f'{name} already exists in the custom_properties '
                       'attribute list.')
                raise ValueError(msg)

        property_error = False
        if self.isscalar:
            # This allows flux_radius to add len-1 array values for
            # scalar self
            if self._has_len(value) and len(value) == 1:
                value = value[0]

            if hasattr(value, 'isscalar'):
                # E.g., Quantity, SkyCoord, Time
                if not value.isscalar:
                    property_error = True
            elif not np.isscalar(value):
                property_error = True
        elif not self._has_len(value) or len(value) != self.n_labels:
            property_error = True
        if property_error:
            msg = ('value must have the same number of elements as the '
                   'catalog in order to add it as a property.')
            raise ValueError(msg)

        setattr(self, name, value)
        if name not in self._custom_properties:
            self._custom_properties.append(name)

    def remove_property(self, name):
        """
        Remove a user-defined property.

        The property must have been defined using `add_property`. The
        complete list of user-defined properties is stored in the
        `custom_properties` attribute.

        Parameters
        ----------
        name : str
            The name of the property to remove.
        """
        self.remove_properties(name)

    def remove_properties(self, names):
        """
        Remove user-defined properties.

        The properties must have been defined using `add_property`.
        The complete list of user-defined properties is stored in the
        `custom_properties` attribute.

        Parameters
        ----------
        names : list of str or str
            The names of the properties to remove.

        Raises
        ------
        ValueError
            If any name in ``names`` is not a user-defined property.
        """
        if isinstance(names, str):
            names = [names]

        # We copy the list here to prevent changing the list in place
        # during the for loop below, e.g., in case a user inputs
        # self.custom_properties to ``names``
        custom_properties = self._custom_properties.copy()

        for name in names:
            if name in custom_properties:
                delattr(self, name)
                custom_properties.remove(name)
            else:
                msg = f'{name} is not a defined property'
                raise ValueError(msg)
        self._custom_properties = custom_properties

    def rename_property(self, name, new_name):
        """
        Rename a user-defined property.

        The renamed property will remain at the same index in the
        `custom_properties` list.

        Parameters
        ----------
        name : str
            The old attribute name.

        new_name : str
            The new attribute name.

        Raises
        ------
        ValueError
            If ``name`` is not a user-defined property.
        """
        if name not in self._custom_properties:
            msg = f'{name} is not a defined property'
            raise ValueError(msg)

        self.add_property(new_name, getattr(self, name))
        idx = self.custom_properties.index(name)
        self.remove_property(name)
        # Preserve the order of self.custom_properties
        self.custom_properties.remove(new_name)
        self.custom_properties.insert(idx, new_name)

    @cached_property
    def _null_objects(self):
        """
        Return `None` values.

        For example, this is used for SkyCoord properties if ``wcs`` is
        `None`.
        """
        return np.array([None] * self.n_labels)

    @cached_property
    def _null_values(self):
        """
        Return np.nan values.

        For example, this is used for background properties if
        ``background`` is `None`.
        """
        values = np.empty(self.n_labels)
        values.fill(np.nan)
        return values

    @cached_property
    def _data_cutouts(self):
        """
        A list of data cutouts using the segmentation image slices.
        """
        return [self._data[slc] for slc in self._slices]

    @cached_property
    def _segmentation_image_cutouts(self):
        """
        A list of segmentation image cutouts using the segmentation
        image slices.
        """
        return [self._segmentation_image.data[slc]
                for slc in self._slices]

    @cached_property
    def _mask_cutouts(self):
        """
        A list of mask cutouts using the segmentation image slices.

        If the input ``mask`` is None then an array of `None` values is
        returned.
        """
        if self._mask is None:
            return self._null_objects
        return [self._mask[slc] for slc in self._slices]

    @cached_property
    def _error_cutouts(self):
        """
        A list of error cutouts using the segmentation image slices.

        If the input ``error`` is None then an array of `None` values
        is returned.
        """
        if self._error is None:
            return self._null_objects
        return [self._error[slc] for slc in self._slices]

    @cached_property
    def _convdata_cutouts(self):
        """
        A list of convolved data cutouts using the segmentation image
        slices.
        """
        return [self._convolved_data[slc] for slc in self._slices]

    @cached_property
    def _background_cutouts(self):
        """
        A list of background cutouts using the segmentation image
        slices.
        """
        if self._background is None:
            return self._null_objects
        return [self._background[slc] for slc in self._slices]

    @staticmethod
    def _make_cutout_data_mask(data_cutout, mask_cutout):
        """
        Make a cutout data mask, combining both the input ``mask`` and
        nonfinite ``data`` values.
        """
        data_mask = ~np.isfinite(data_cutout)
        if mask_cutout is not None:
            data_mask |= mask_cutout
        return data_mask

    @cached_property
    def _cutout_segment_masks(self):
        """
        Cutout boolean mask for source segment.

        The mask is `True` for all pixels (background and from other
        source segments) outside the source segment.
        """
        return [segm != label
                for label, segm
                in zip(self.labels,
                       self._segmentation_image_cutouts,
                       strict=True)]

    @cached_property
    def _cutout_total_masks(self):
        """
        Cutout boolean masks combining the segment mask, nonfinite
        ``data`` values, and the input ``mask`` array.

        Each mask is `True` for pixels outside the source segment, for
        nonfinite ``data`` values, and where the input ``mask`` is
        `True`. These masks are applied to the masked cutout
        properties.
        """
        return [segm_mask
                | self._make_cutout_data_mask(data_cutout, mask_cutout)
                for segm_mask, data_cutout, mask_cutout
                in zip(self._cutout_segment_masks, self._data_cutouts,
                       self._mask_cutouts, strict=True)]

    def _prepare_cutouts(self, arrays, *, units=True, masked=False,
                         dtype=None):
        """
        Prepare cutouts by applying optional units, masks, or dtype.
        """
        if units and masked:
            msg = 'Both units and masked cannot be True'
            raise ValueError(msg)

        if dtype is not None:
            cutouts = [cutout.astype(dtype, copy=True) for cutout in arrays]
        else:
            cutouts = arrays

        if units and self._data_unit is not None:
            cutouts = [(cutout << self._data_unit) for cutout in cutouts]
        if masked:
            return [np.ma.masked_array(cutout, mask=mask)
                    for cutout, mask in zip(cutouts, self._cutout_total_masks,
                                            strict=True)]

        return cutouts

    def select_label(self, label):
        """
        Return a new `SourceCatalog` object for the input ``label``
        only.

        Parameters
        ----------
        label : int
            The source label.

        Returns
        -------
        cat : `SourceCatalog`
            A new `SourceCatalog` object containing only the source with
            the input ``label``.

        Raises
        ------
        ValueError
            If ``label`` is not a label in this catalog.
        """
        return self.select_labels(label)

    def select_labels(self, labels):
        """
        Return a new `SourceCatalog` object for the input ``labels``
        only.

        Parameters
        ----------
        labels : int, list, tuple, or `~numpy.ndarray` of int
            The source label(s).

        Returns
        -------
        cat : `SourceCatalog`
            A new `SourceCatalog` object containing only the sources with
            the input ``labels``.

        Raises
        ------
        ValueError
            If any of the input ``labels`` is not a label in this
            catalog.
        """
        bad_labels = np.setdiff1d(labels, self.labels)
        if bad_labels.size > 0:
            bad_labels = [int(label) for label in bad_labels]
            label_str = 'label'
            conj_str = 'is'
            if len(bad_labels) > 1:
                label_str = 'labels'
                conj_str = 'are'
            msg = (f'{label_str} {bad_labels} {conj_str} invalid (not in '
                   'this catalog)')
            raise ValueError(msg)

        sorter = np.argsort(self.labels)
        indices = sorter[np.searchsorted(self.labels, labels, sorter=sorter)]
        return self[indices]

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def to_table(self, columns=None):
        """
        Create a `~astropy.table.QTable` of source properties.

        Parameters
        ----------
        columns : str, list of str, `None`, optional
            Names of columns, in order, to include in the output
            `~astropy.table.QTable`. The allowed column names are the
            names in the `properties` attribute, except for the 2D
            cutout image properties (e.g., ``data_cutout``), and any
            custom properties added using `add_property`. If
            ``columns`` is `None`, then a default list of scalar-valued
            properties (as defined by the ``default_columns`` attribute)
            will be used.

        Returns
        -------
        table : `~astropy.table.QTable`
            A table of source properties with one row per source.

        Raises
        ------
        ValueError
            If any name in ``columns`` is not a valid (or deprecated)
            column name.
        """
        if columns is None:
            table_columns = self.default_columns
        else:
            allowed_columns = (set(self.properties)
                               | set(self.custom_properties))
            # The deprecated inertia_tensor is not a cached property
            allowed_columns.add('inertia_tensor')
            # Remove 2D cutout images from the allowed columns
            allowed_columns = {col for col in allowed_columns
                               if '_cutout' not in col}

            deprecated_names = _DEPRECATED_ATTRIBUTES.copy()
            # These are not valid column names, but are deprecated
            # attributes that are still accessible in 3.x. They will be
            # removed in 4.0.
            invalid = ('add_extra_property', 'apermask_method', 'background',
                       'background_ma', 'convdata', 'convdata_ma', 'data',
                       'data_ma', 'error', 'error_ma', 'extra_properties',
                       'fluxfrac_radius', 'get_label', 'get_labels',
                       'localbkg_width', 'nlabels', 'remove_extra_properties',
                       'remove_extra_property', 'rename_extra_property',
                       'segment', 'segment_ma')
            for name in invalid:
                deprecated_names.pop(name)

            table_columns = validate_table_columns(
                columns, allowed_columns, deprecated_names=deprecated_names)

        # Replace with QTable() in 4.0
        tbl = create_empty_deprecated_qtable(
            _DEPRECATED_ATTRIBUTES, since=_DEPRECATED_SINCE, until='4.0')

        tbl.meta.update(self.meta)  # keep tbl.meta type
        for column in table_columns:
            values = getattr(self, column)

            # The dimensionless shape ratios are Quantity columns
            # until 4.0. A custom property that is an integer array
            # made from one (e.g., by argsort) is a plain column.
            if (isinstance(values, DeprecatedDimensionlessArray)
                    and values.dtype.kind == 'f'):
                values = u.Quantity(values)

            # Column assignment requires an object with a length
            if self.isscalar:
                values = (values,)

            # Use the canonical (nondeprecated) column name so that
            # assigning into ``tbl`` does not trigger a second,
            # redundant deprecation warning (the deprecated attribute
            # access above already warned once).
            canonical_column = _DEPRECATED_ATTRIBUTES.get(column, column)
            tbl[canonical_column] = values
        return tbl

    @cached_property
    def n_labels(self):
        """
        The number of source labels.
        """
        return len(self.labels)

    @property
    def label(self):
        """
        The source label number(s).

        This label number corresponds to the assigned pixel value in the
        `~photutils.segmentation.SegmentationImage`.

        Returns an array for multisource catalogs, or a scalar for a
        single-source catalog.
        """
        return self._labels

    @property
    def labels(self):
        """
        The source label number(s), always as an iterable
        `~numpy.ndarray`.

        This label number corresponds to the assigned pixel value in the
        `~photutils.segmentation.SegmentationImage`.
        """
        labels = self.label
        if self.isscalar:
            labels = np.array((labels,))
        return labels

    @property
    def slices(self):
        """
        A tuple of slice objects defining the minimal bounding box of
        the source.

        Returns a list for multisource catalogs, or a single tuple for
        a single-source catalog.
        """
        return self._slices

    @cached_property
    def segment_cutout(self):
        """
        A 2D `~numpy.ndarray` cutout of the segmentation image using the
        minimal bounding box of the source.

        Returns a list of arrays for multisource catalogs, or a single
        array for a single-source catalog.
        """
        return self._prepare_cutouts(
            self._segmentation_image_cutouts, units=False,
            masked=False)

    @cached_property
    def segment_cutout_masked(self):
        """
        A 2D `~numpy.ma.MaskedArray` cutout of the segmentation image
        using the minimal bounding box of the source.

        The mask is `True` for pixels outside the source segment
        (labeled region of interest), masked pixels from the ``mask``
        input, or any nonfinite ``data`` values (NaN and inf).

        Returns a list of arrays for multisource catalogs, or a single
        array for a single-source catalog.
        """
        return self._prepare_cutouts(
            self._segmentation_image_cutouts, units=False,
            masked=True)

    @cached_property
    def data_cutout(self):
        """
        A 2D `~numpy.ndarray` (or `~astropy.units.Quantity` if the input
        ``data`` has units) cutout from the data using the minimal
        bounding box of the source.

        Returns a list of arrays for multisource catalogs, or a single
        array for a single-source catalog.
        """
        return self._prepare_cutouts(self._data_cutouts, units=True,
                                     masked=False, dtype=float)

    @cached_property
    def data_cutout_masked(self):
        """
        A 2D `~numpy.ma.MaskedArray` cutout from the data using the
        minimal bounding box of the source.

        The mask is `True` for pixels outside the source segment
        (labeled region of interest), masked pixels from the ``mask``
        input, or any nonfinite ``data`` values (NaN and inf).

        The masked array does not have units, even if the input ``data``
        is a `~astropy.units.Quantity`.

        Returns a list of arrays for multisource catalogs, or a single
        array for a single-source catalog.
        """
        return self._prepare_cutouts(self._data_cutouts, units=False,
                                     masked=True, dtype=float)

    @cached_property
    def conv_data_cutout(self):
        """
        A 2D `~numpy.ndarray` (or `~astropy.units.Quantity` if the input
        ``data`` has units) cutout from the convolved data using the
        minimal bounding box of the source.

        Returns a list of arrays for multisource catalogs, or a single
        array for a single-source catalog.
        """
        return self._prepare_cutouts(self._convdata_cutouts, units=True,
                                     masked=False, dtype=float)

    @cached_property
    def conv_data_cutout_masked(self):
        """
        A 2D `~numpy.ma.MaskedArray` cutout from the convolved data
        using the minimal bounding box of the source.

        The mask is `True` for pixels outside the source segment
        (labeled region of interest), masked pixels from the ``mask``
        input, or any nonfinite ``data`` values (NaN and inf).

        The masked array does not have units, even if the input ``data``
        is a `~astropy.units.Quantity`.

        Returns a list of arrays for multisource catalogs, or a single
        array for a single-source catalog.
        """
        return self._prepare_cutouts(self._convdata_cutouts, units=False,
                                     masked=True, dtype=float)

    @cached_property
    def error_cutout(self):
        """
        A 2D `~numpy.ndarray` (or `~astropy.units.Quantity` if the input
        ``data`` has units) cutout from the error array using the
        minimal bounding box of the source.

        If ``error`` was not input, then `None` is returned for each
        source.

        Returns a list of arrays for multisource catalogs, or a single
        array for a single-source catalog.
        """
        if self._error is None:
            return [None] * self.n_labels
        return self._prepare_cutouts(self._error_cutouts, units=True,
                                     masked=False)

    @cached_property
    def error_cutout_masked(self):
        """
        A 2D `~numpy.ma.MaskedArray` cutout from the error array using
        the minimal bounding box of the source.

        The mask is `True` for pixels outside the source segment
        (labeled region of interest), masked pixels from the ``mask``
        input, or any nonfinite ``data`` values (NaN and inf).

        The masked array does not have units, even if the input ``data``
        is a `~astropy.units.Quantity`.

        If ``error`` was not input, then `None` is returned for each
        source.

        Returns a list of arrays for multisource catalogs, or a single
        array for a single-source catalog.
        """
        if self._error is None:
            return [None] * self.n_labels
        return self._prepare_cutouts(self._error_cutouts, units=False,
                                     masked=True)

    @cached_property
    def background_cutout(self):
        """
        A 2D `~numpy.ndarray` (or `~astropy.units.Quantity` if the input
        ``data`` has units) cutout from the background array using
        the minimal bounding box of the source.

        If ``background`` was not input, then `None` is returned for
        each source.

        Returns a list of arrays for multisource catalogs, or a single
        array for a single-source catalog.
        """
        if self._background is None:
            return [None] * self.n_labels
        return self._prepare_cutouts(self._background_cutouts, units=True,
                                     masked=False)

    @cached_property
    def background_cutout_masked(self):
        """
        A 2D `~numpy.ma.MaskedArray` cutout from the background array
        using the minimal bounding box of the source.

        The mask is `True` for pixels outside the source segment
        (labeled region of interest), masked pixels from the ``mask``
        input, or any nonfinite ``data`` values (NaN and inf).

        The masked array does not have units, even if the input ``data``
        is a `~astropy.units.Quantity`.

        If ``background`` was not input, then `None` is returned for
        each source.

        Returns a list of arrays for multisource catalogs, or a single
        array for a single-source catalog.
        """
        if self._background is None:
            return [None] * self.n_labels
        return self._prepare_cutouts(self._background_cutouts, units=False,
                                     masked=True)

    @cached_property
    def _segment_pixel_flags(self):
        """
        The bitwise OR of the pixel condition bits over each source
        segment, as a uint8 array.

        Bit 1 (value 1) is set if any segment pixel is input-masked,
        bit 2 (value 2) if any segment ``data`` value is nonfinite,
        and bit 3 (value 4) if any segment ``error`` value is
        nonfinite. The bits are evaluated on every segment pixel,
        including input-masked pixels.
        """
        arrays = self._get_batch_arrays()
        pixel_flags = arrays['mask'].copy()
        if arrays['error'] is not None:
            pixel_flags[~np.isfinite(arrays['error'])] |= 4

        # Gather the pixel flags of every segment pixel (the all-zero
        # mask excludes nothing) and reduce them per source. The flag
        # values are exact in float32, which halves the temporary image.
        packed, offsets, counts = self._threaded_batch(
            batch_segment_gather, self._batch_bbox_args(),
            merge=_concatenate_segment_gathers,
            values=pixel_flags.astype(np.float32),
            mask=np.zeros(pixel_flags.shape, dtype=np.uint8),
            segm=arrays['segm'])

        # A source without segment pixels holds a single NaN
        # placeholder, whose integer cast is undefined
        with np.errstate(invalid='ignore'):
            packed = packed.astype(np.uint8)
        segment_flags = np.bitwise_or.reduceat(packed, offsets[:-1])
        segment_flags[counts == 0] = 0
        return segment_flags

    @cached_property
    def _all_masked(self):
        """
        True if all pixels over the source segment are masked.
        """
        return self._data_values.counts == 0

    @cached_property
    @_update_flags_docstring
    def flags(self):
        # numpydoc ignore: RT01
        """
        The per-source bitwise quality flags.

        The flags combine deblending-provenance flags carried
        by the input segmentation image with measurement-time
        flags computed from this catalog's ``data``, ``convolved_data``,
        ``mask``, ``error``, and segmentation image. Use
        `~photutils.segmentation.decode_segmentation_flags` to decode
        the values.

        If a ``detection_catalog`` was input, the shape
        (``undefined_shape``, ``singular_covariance``) and Kron
        aperture geometry (``kron_undefined``, ``kron_minimum_radius``)
        flags derive from the detection catalog. The ``kron_undefined``
        flag is also set for a source that is completely masked in this
        catalog, whose Kron flux is NaN. The Kron photometry-loop flags
        (``kron_no_overlap``, ``kron_partial_overlap``,
        ``kron_masked_pixels``, ``kron_non_finite_data``,
        ``kron_non_finite_error``, ``kron_neighbor_pixels``,
        ``kron_uncorrected_pixels``), like the segment-level edge, mask,
        nonfinite, ``all_masked``, and ``local_bkg_too_few_pixels``
        flags, are evaluated on this catalog's own inputs.

        Accessing ``flags`` computes the moment, covariance, local
        background, and Kron-aperture properties if they have not
        already been computed (the results are cached and reused by
        those properties). The windowed and quadratic centroid
        fallbacks are reported by the `centroid_win_fallback` and
        `centroid_quad_fallback` properties instead of by flags, so
        that the flags do not require computing those centroids.

        The flags are:

        <flag_descriptions>
        """
        flags = np.zeros(len(self.labels), dtype=int)

        # Deblending provenance flags from the segmentation image
        flags_map = self._segmentation_image._flags_map
        if flags_map:
            flags |= np.array([flags_map.get(int(label), 0)
                               for label in self.labels])

        # Source segment touches an image boundary
        ny, nx = self._data.shape
        edge = np.array([(slc[0].start == 0 or slc[1].start == 0
                          or slc[0].stop == ny or slc[1].stop == nx)
                         for slc in self._slices])
        flags[edge] |= SEGMENTATION_FLAGS.EDGE_TOUCH

        # Input-masked, nonfinite data, and nonfinite error pixels
        # within the source segment
        pixel_flags = self._segment_pixel_flags
        flags[(pixel_flags & 1) > 0] |= SEGMENTATION_FLAGS.MASKED_PIXELS
        flags[(pixel_flags & 2) > 0] |= SEGMENTATION_FLAGS.NON_FINITE_DATA
        flags[(pixel_flags & 4) > 0] |= SEGMENTATION_FLAGS.NON_FINITE_ERROR

        # All pixels within the source segment are masked
        flags[self._all_masked] |= SEGMENTATION_FLAGS.ALL_MASKED

        # Too few usable local background annulus pixels, so the local
        # background is zero
        if self.local_bkg_width > 0:
            too_few = self._local_bkg_n_pixels < _LOCAL_BKG_MIN_PIXELS
            flags[too_few] |= SEGMENTATION_FLAGS.LOCAL_BKG_TOO_FEW_PIXELS

        # Nonpositive net flux (the zeroth image moment over the
        # source segment). The moment-derived shape properties are
        # undefined. Sources with no positive (convolved) data values
        # have a zero net flux, so they are also flagged here. The
        # ``~(m00 > 0)`` form also flags the fully masked sources, whose
        # moments are NaN.
        m00 = self._array('moments')[:, 0, 0]
        flags[~(m00 > 0)] |= SEGMENTATION_FLAGS.UNDEFINED_SHAPE

        # Covariance matrix that is not positive semidefinite. The
        # covariance-derived shape properties are NaN. This matches
        # the equivalent aperture flag. It is not expected here because
        # negative (convolved) data values are set to zero in the image
        # moments.
        invalid = is_invalid_covariance(
            self._raw_covariance, determinant=self._raw_covariance_det)
        flags[invalid] |= SEGMENTATION_FLAGS.UNDEFINED_SHAPE

        # Singular, nearly singular, or rank-1 degenerate source
        # covariance, evaluated on the raw (unregularized) covariance
        # matrix
        flags[self._singular_covariance_mask] |= (
            SEGMENTATION_FLAGS.SINGULAR_COVARIANCE)

        # Kron-aperture flags
        flags |= self._kron_flags

        # Minimum Kron radius or minimum circular radius applied.
        # _measured_kron_radius is the unscaled measured value, which
        # _calc_kron_radius clips to kron_params[1] and sets to zero
        # when the minimum circular aperture is used instead. A
        # measured value equal to the minimum is also flagged because
        # _measured_kron_radius returns exactly kron_params[1] when the
        # Kron numerator or denominator is not positive. NaN comparisons
        # are False, so sources with an undefined Kron radius are not
        # flagged here (they are flagged as kron_undefined instead). The
        # Kron radii are measured by the detection catalog, if input, so
        # its kron_params define the applied minimum.
        detcat = (self if self._detection_catalog is None
                  else self._detection_catalog)
        measured = self._measured_kron_radius
        kron_radius = self._array('kron_radius').value
        min_applied = ((measured <= detcat.kron_params[1])
                       | (kron_radius == 0))
        flags[min_applied] |= SEGMENTATION_FLAGS.KRON_MINIMUM_RADIUS

        return flags

    def decode_flags(self, *, return_bit_values=False):
        """
        Decode the source quality flags into individual components.

        This is a convenience method that calls
        `~photutils.segmentation.decode_segmentation_flags` with the
        `flags` property.

        Parameters
        ----------
        return_bit_values : bool, optional
            If `True`, return the decoded bit flags (integers) instead
            of the flag names (strings).

        Returns
        -------
        decoded : dict
            A dictionary mapping each source label to the list of its
            active flag names (or bit values). The entries follow the
            catalog order.

        See Also
        --------
        photutils.segmentation.decode_segmentation_flags

        Examples
        --------
        >>> import numpy as np
        >>> from astropy.modeling.models import Gaussian2D
        >>> from photutils.segmentation import SourceCatalog, detect_sources
        >>> yy, xx = np.mgrid[0:51, 0:51]
        >>> data = (Gaussian2D(100, 25, 25, 3, 3)(xx, yy)
        ...         + Gaussian2D(100, 2, 40, 3, 3)(xx, yy))
        >>> segm = detect_sources(data, 10, 5)
        >>> cat = SourceCatalog(data, segm)
        >>> for label, names in cat.decode_flags().items():
        ...     print(label, names)
        1 []
        2 ['edge_touch', 'kron_partial_overlap']
        """
        decoded = decode_segmentation_flags(
            self._array('flags'), return_bit_values=return_bit_values)
        return {int(label): flags
                for label, flags in zip(self.labels, decoded, strict=True)}

    def _segment_gather(self, array):
        """
        Pack the unmasked values of ``array`` within each source
        segment into one array (see ``batch_segment_gather``).

        Parameters
        ----------
        array : 2D `~numpy.ndarray`
            The C-contiguous full-image array (float32 or float64) to
            gather from.

        Returns
        -------
        packed : 1D `~numpy.ndarray`
            The packed values of all sources, in row-major pixel order,
            with a single NaN for a completely-masked source.

        offsets : 1D `~numpy.ndarray`
            The start offset of each source in ``packed`` (length
            ``n_labels + 1``).

        counts : 1D `~numpy.ndarray`
            The number of unmasked segment pixels of each source.
        """
        arrays = self._get_batch_arrays()
        return self._threaded_batch(
            batch_segment_gather, self._batch_bbox_args(),
            merge=_concatenate_segment_gathers,
            values=array, mask=arrays['mask'], segm=arrays['segm'])

    def _segment_values(self, array):
        """
        Get the unmasked values of ``array`` within each source segment
        as a packed `_SegmentValues` container.

        A single NaN is held for completely-masked sources.

        Parameters
        ----------
        array : 2D `~numpy.ndarray`
            The C-contiguous full-image array (float32 or float64) to
            gather from.

        Returns
        -------
        result : `_SegmentValues`
            The per-source values, in row-major pixel order.
        """
        return _SegmentValues(*self._segment_gather(array))

    @cached_property
    def _data_values(self):
        """
        The unmasked data values within each source segment, as a
        packed `_SegmentValues` container.

        A single NaN is held for completely-masked sources.
        """
        return self._segment_values(self._get_batch_arrays()['data'])

    @cached_property
    def _error_values(self):
        """
        The unmasked error values within each source segment, as a
        packed `_SegmentValues` container, or `None` if no error array
        was input.

        A single NaN is held for completely-masked sources.
        """
        if self._error is None:
            return None
        return self._segment_values(self._get_batch_arrays()['error'])

    @cached_property
    def _background_values(self):
        """
        The unmasked background values within each source segment, as
        a packed `_SegmentValues` container, or `None` if no background
        array was input.

        A single NaN is held for completely-masked sources.
        """
        if self._background is None:
            return None
        return self._segment_values(self._get_batch_background())

    @cached_property
    @use_detcat
    def moments(self):
        """
        Spatial moments up to 3rd order of the source.

        The moments are NaN for a completely masked source (a
        source with no unmasked finite ``data`` values). They are
        zero for a source that is not completely masked but has no
        positive finite ``convolved_data`` values in the pixels that
        are not masked by the input ``mask``.

        If ``detection_catalog`` is input, then its moments are
        returned, so a completely masked source is one that is
        completely masked in the detection catalog.
        """
        arrays = self._get_batch_arrays()
        moments = self._threaded_batch(
            batch_raw_moments, self._batch_bbox_args(),
            convdata=self._get_batch_convdata(), mask=arrays['mask'],
            segm=arrays['segm'])
        # A completely masked source has no measurement, so its moments
        # are NaN and not the sums over the pixels that the kernel used.
        # The sums are zero if no pixels are used, but they can be
        # nonzero for a source whose data are all nonfinite and whose
        # convolved data are finite.
        moments[self._all_masked] = np.nan
        return moments

    @cached_property
    @use_detcat
    def moments_central(self):
        """
        Central moments (translation invariant) of the source up to 3rd
        order.

        The moments are NaN for a completely masked source (a
        source with no unmasked finite ``data`` values). For a
        source that is not completely masked but has no positive
        finite ``convolved_data`` values in the pixels that are not
        masked by the input ``mask``, the zeroth moment is zero and
        the other moments are NaN.

        If ``detection_catalog`` is input, then its moments are
        returned, so a completely masked source is one that is
        completely masked in the detection catalog.
        """
        arrays = self._get_batch_arrays()
        cutout_centroid = self._array('cutout_centroid')
        per_source = self._batch_bbox_args()
        per_source['xcen'] = np.ascontiguousarray(cutout_centroid[:, 0])
        per_source['ycen'] = np.ascontiguousarray(cutout_centroid[:, 1])
        moments = self._threaded_batch(
            batch_central_moments, per_source,
            convdata=self._get_batch_convdata(), mask=arrays['mask'],
            segm=arrays['segm'])
        moments[self._all_masked] = np.nan
        return moments

    @cached_property
    @use_detcat
    def cutout_centroid(self):
        """
        The ``(x, y)`` coordinate, relative to the cutout data, of the
        centroid within the isophotal source segment.

        The centroid is computed as the center of mass of the unmasked
        pixels within the source segment.
        """
        return centroid_from_moments(self._array('moments'))

    @cached_property
    @use_detcat
    def centroid(self):
        """
        The ``(x, y)`` coordinate of the centroid within the isophotal
        source segment.

        The centroid is computed as the center of mass of the unmasked
        pixels within the source segment.
        """
        origin = np.transpose((self.bbox_xmin, self.bbox_ymin))
        return self.cutout_centroid + origin

    @cached_property
    @use_detcat
    def x_centroid(self):
        """
        The ``x`` coordinate of the `centroid` within the source
        segment.

        The centroid is computed as the center of mass of the unmasked
        pixels within the source segment.
        """
        return self._array('centroid')[:, 0]

    @cached_property
    @use_detcat
    def y_centroid(self):
        """
        The ``y`` coordinate of the `centroid` within the source
        segment.

        The centroid is computed as the center of mass of the unmasked
        pixels within the source segment.
        """
        return self._array('centroid')[:, 1]

    @cached_property
    @use_detcat
    def centroid_err_covariance(self):
        """
        The ``(2, 2)`` pixel error covariance matrix of the `centroid`
        position, ``[[var_x, cov_xy], [cov_xy, var_y]]``, in units of
        pixels squared.

        See `centroid_err` for the propagation details. The
        diagonal elements are the squares of `x_centroid_err` and
        `y_centroid_err`. The matrix is NaN where the errors cannot be
        computed (no ``error`` input or a nonpositive or nonfinite total
        flux).
        """
        if self._error is None:
            return np.full((self.n_labels, 2, 2), np.nan)

        arrays = self._get_batch_arrays()
        cutout_centroid = self._array('cutout_centroid')
        per_source = self._batch_bbox_args()
        per_source['xcen'] = np.ascontiguousarray(cutout_centroid[:, 0])
        per_source['ycen'] = np.ascontiguousarray(cutout_centroid[:, 1])

        # The accumulators are the summed pixel variance and its
        # dx**2, dy**2, and dx*dy weighted sums. The variance is zeroed
        # at masked pixels and at pixels that were excluded from the
        # moment data (e.g., nonfinite or negative convolved values),
        # so that pixels that do not contribute flux weight also do not
        # contribute error variance.
        acc = self._threaded_batch(
            batch_moment_err, per_source,
            error=arrays['error'], convdata=self._get_batch_convdata(),
            mask=arrays['mask'], segm=arrays['segm'])

        # The total flux is the zeroth raw moment of the moment data.
        total_flux = self._array('moments')[:, 0, 0]

        # Ignore divide-by-zero and invalid-value RuntimeWarnings for
        # sources with nonpositive or nonfinite total flux. Those
        # values are replaced by NaN below.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            # Propagate the error through the centroid formula.
            norm = 1.0 / total_flux**2
            err_var_x = acc[:, 1] * norm
            err_var_y = acc[:, 2] * norm
            err_cov_xy = acc[:, 3] * norm

            # The variance of a uniform distribution across a single
            # pixel (1/12) scaled by the summed pixel variance.
            err_sum_norm = acc[:, 0] * PIXEL_VARIANCE * norm

        cov = np.empty((len(err_var_x), 2, 2))
        cov[:, 0, 0] = err_var_x
        cov[:, 1, 1] = err_var_y
        cov[:, 0, 1] = err_cov_xy
        cov[:, 1, 0] = err_cov_xy
        # Singularity correction. The pixels that carry the error can
        # lie along a line or at a single point (e.g., an unresolved
        # source), which gives a nearly singular error covariance with
        # an error close to zero along one or both principal axes. The
        # error variance along each principal axis is raised to at
        # least ``err_sum_norm``. The principal axes are kept, and an
        # axis whose error variance already exceeds the floor is not
        # modified. The test is made on the error covariance itself, so
        # it needs no knowledge of the source shape.
        idx = np.flatnonzero(np.isfinite(cov).all(axis=(1, 2))
                             & np.isfinite(err_sum_norm))
        cov[idx] = floor_covariance_eigvals(cov[idx],
                                            minimum=err_sum_norm[idx])

        bad = ~np.isfinite(total_flux) | (total_flux <= 0)
        cov[bad] = np.nan
        return cov

    @cached_property
    @use_detcat
    def centroid_err_covariance_xy(self):
        """
        The covariance between the ``x`` and ``y`` errors of the
        `centroid` position, in units of pixels squared.

        This is the off-diagonal element of `centroid_err_covariance`.
        If ``error`` was not input, then the values are NaN.
        """
        return self._array('centroid_err_covariance')[:, 0, 1]

    def _sky_covariance(self, pix_cov, xycen):
        """
        Transport pixel error covariances to the local tangent plane.

        See ``pixel_to_sky_covariance`` in ``photutils.utils._moments``.

        Parameters
        ----------
        pix_cov : `~numpy.ndarray`
            The ``(N, 2, 2)`` pixel error covariance matrices.

        xycen : `~numpy.ndarray`
            The ``(N, 2)`` pixel ``(x, y)`` centroid positions at which
            to evaluate the WCS Jacobians.

        Returns
        -------
        sky_cov : `~astropy.units.Quantity`
            The ``(N, 2, 2)`` error covariance matrices in arcsec**2,
            with rows and columns ordered ``(lon, lat)``, the longitude
            and latitude directions of the celestial frame of the
            ``wcs``. Matrices are NaN where the position or covariance
            is not finite or where the position is outside the bounding
            box of a gwcs.
        """
        sky_cov = pixel_to_sky_covariance(self.wcs, pix_cov, xycen)
        return sky_cov << u.arcsec**2

    @cached_property
    @use_detcat
    def centroid_err(self):
        """
        The ``(x, y)`` 1-sigma errors on the `centroid` position.

        The errors are computed by propagating the input ``error`` array
        through the center-of-mass centroid formula. If ``error`` was
        not input, then the errors are NaN.

        If a ``detection_catalog`` was input, then the errors are those
        of the detection catalog, computed from its ``error`` array.

        For a centroid defined as :math:`x_c = \\sum f_i x_i / F`,
        the variance is:

        .. math::

            \\text{Var}(x_c) = \\frac{\\sum_i (x_i - x_c)^2
            \\sigma_i^2}{F^2}

        The error variance along each principal axis of the error
        covariance matrix is at least :math:`\\sum_i \\sigma_i^2 / (12
        F^2)`, the variance of a uniform distribution across a single
        pixel scaled by the summed pixel variance. This prevents an
        error close to zero along an axis where the pixels that carry
        the error span less than a pixel (e.g., an unresolved source).
        An error variance that already exceeds this value is unchanged.

        If ``convolved_data`` was input, the isophotal `centroid` is
        measured from the convolved data, but the errors are still
        propagated from the input ``error`` array as if the pixels of
        the convolved data were independent. The convolution reduces the
        noise and correlates neighboring pixels, so the errors are then
        overestimated, especially for segments that are not much larger
        than the kernel. SourceExtractor computes its isophotal position
        errors in the same way. The errors of the windowed centroid
        (`centroid_win_err`) are not affected, because the windowed
        centroid is always measured from ``data``.
        """
        cov = self._array('centroid_err_covariance')
        return np.sqrt(np.stack((cov[:, 0, 0], cov[:, 1, 1]), axis=1))

    @cached_property
    @use_detcat
    def x_centroid_err(self):
        """
        The 1-sigma error on the ``x`` coordinate of the `centroid`.

        See `centroid_err` for details. If ``error`` was not input, then
        the errors are NaN.
        """
        return self._array('centroid_err')[:, 0]

    @cached_property
    @use_detcat
    def y_centroid_err(self):
        """
        The 1-sigma error on the ``y`` coordinate of the `centroid`.

        See `centroid_err` for details. If ``error`` was not input, then
        the errors are NaN.
        """
        return self._array('centroid_err')[:, 1]

    def _normalize_centroid_win_err(self, err_sum, err_var_x, err_var_y,
                                    err_cov_xy, weighted_flux):
        """
        Normalize the windowed centroid position-error variances.

        Normalize by ``step_factor^2 / weighted_flux^2`` and add the
        pixel-size (1/12) variance correction. All inputs are arrays
        with one element per source. Sources with nonpositive or
        nonfinite ``weighted_flux`` have ``np.nan`` variances.

        No separate singularity correction is needed (compare
        `centroid_err_covariance`). The pixel-size correction is added
        to both variances of a positive semidefinite matrix, so the
        error variance along every principal axis is already at least
        that correction.

        Parameters
        ----------
        err_sum : `~numpy.ndarray`
            Sum of the weighted error variance over the aperture.

        err_var_x : `~numpy.ndarray`
            Weighted error variance in ``x``.

        err_var_y : `~numpy.ndarray`
            Weighted error variance in ``y``.

        err_cov_xy : `~numpy.ndarray`
            Weighted error covariance in ``xy``.

        weighted_flux : `~numpy.ndarray`
            Total weighted flux from the last iteration.

        Returns
        -------
        err_var_x : `~numpy.ndarray`
            Normalized error variance in ``x``.

        err_var_y : `~numpy.ndarray`
            Normalized error variance in ``y``.

        err_cov_xy : `~numpy.ndarray`
            Normalized error covariance in ``xy``. The pixel-size
            correction is not applied to the covariance.
        """
        step_factor = 2.0
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            norm = step_factor**2 / weighted_flux**2

            # Add the pixel-size variance correction (1/12).
            # The finite-pixel term is added per pixel.
            err_sum_norm = err_sum * PIXEL_VARIANCE * norm
            err_var_x = err_var_x * norm + err_sum_norm
            err_var_y = err_var_y * norm + err_sum_norm
            err_cov_xy = err_cov_xy * norm

            bad = ~np.isfinite(weighted_flux) | (weighted_flux <= 0)
            err_var_x[bad] = np.nan
            err_var_y[bad] = np.nan
            err_cov_xy[bad] = np.nan

        return err_var_x, err_var_y, err_cov_xy

    def _apply_centroid_win_fallback(self, xcen_win, ycen_win,
                                     win_weighted_flux,
                                     win_cen_mom_xx, win_cen_mom_yy,
                                     win_cen_mom_xy,
                                     win_err_var_x, win_err_var_y,
                                     win_err_cov_xy,
                                     nan_hl, x_centroid, y_centroid):
        """
        Apply the fallback conditions for the windowed centroid.

        Reset the centroid to the isophotal centroid when any of the
        following conditions hold:

        * The centroid diverged far from the isophotal centroid and lies
          outside the 1-sigma ellipse

        * The total weighted flux is nonpositive

        * The windowed 2nd-order moments are negative

        * The windowed covariance determinant is negative

        * The windowed centroid is not finite

        Fallback sources also use the isophotal centroid errors. Sources
        with NaN half-light radius keep NaN.

        Parameters
        ----------
        xcen_win : `~numpy.ndarray`
            Windowed x centroids.

        ycen_win : `~numpy.ndarray`
            Windowed y centroids.

        win_weighted_flux : `~numpy.ndarray`
            Weighted flux from each source.

        win_cen_mom_xx : `~numpy.ndarray`
            Windowed central 2nd-order moment xx.

        win_cen_mom_yy : `~numpy.ndarray`
            Windowed central 2nd-order moment yy.

        win_cen_mom_xy : `~numpy.ndarray`
            Windowed central 2nd-order moment xy.

        win_err_var_x : `~numpy.ndarray`
            Error variance in x.

        win_err_var_y : `~numpy.ndarray`
            Error variance in y.

        win_err_cov_xy : `~numpy.ndarray`
            Error covariance in xy.

        nan_hl : `~numpy.ndarray`
            Boolean mask indicating sources with NaN half-light radius.

        x_centroid : `~numpy.ndarray`
            The isophotal x centroids.

        y_centroid : `~numpy.ndarray`
            The isophotal y centroids.

        Returns
        -------
        result : `~numpy.ndarray`
            The windowed centroid coordinates, their error variances and
            covariance, and the fallback indicator as columns ``(x, y,
            var_x, var_y, cov_xy, fallback)``, shape ``(n_sources, 6)``.
            The ``fallback`` column is 1.0 for sources whose windowed
            centroid was reset to the isophotal centroid or is NaN
            (nonfinite half-light radius), and 0.0 otherwise.
        """
        dx = x_centroid - xcen_win
        dy = y_centroid - ycen_win
        cxx = self._array('ellipse_cxx').value
        cxy = self._array('ellipse_cxy').value
        cyy = self._array('ellipse_cyy').value

        reset = ((dx**2 > 1) & (dy**2 > 1)
                 & ((cxx * dx**2 + cxy * dx * dy + cyy * dy**2) > 1))
        reset |= win_weighted_flux <= 0.0
        reset |= (win_cen_mom_xx < 0.0) | (win_cen_mom_yy < 0.0)
        reset |= (win_cen_mom_xx * win_cen_mom_yy
                  - win_cen_mom_xy**2) < 0.0
        nan_cen = np.isnan(xcen_win) | np.isnan(ycen_win)
        reset |= nan_cen & ~nan_hl
        reset &= ~nan_hl
        if np.any(reset):
            xcen_win[reset] = x_centroid[reset]
            ycen_win[reset] = y_centroid[reset]
            # Fallback sources use the isophotal centroid, so also
            # use the isophotal centroid error covariance
            iso_cov = self._array('centroid_err_covariance')
            win_err_var_x[reset] = iso_cov[reset, 0, 0]
            win_err_var_y[reset] = iso_cov[reset, 1, 1]
            win_err_cov_xy[reset] = iso_cov[reset, 0, 1]

        fallback = (reset | nan_hl).astype(float)
        return np.transpose((xcen_win, ycen_win, win_err_var_x,
                             win_err_var_y, win_err_cov_xy, fallback))

    @cached_property
    @use_detcat
    def _centroid_win_results(self):
        """
        The "windowed" centroid coordinates, their error variances
        and covariance, and the fallback indicator as a 2D array with
        columns ``(x, y, var_x, var_y, cov_xy, fallback)`` and shape
        ``(n_labels, 6)``.

        The ``fallback`` column is 1.0 for sources whose windowed
        centroid was reset to the isophotal centroid or is NaN, and 0.0
        otherwise.

        This is the single computation behind `centroid_win`,
        `centroid_win_err`, and `centroid_win_fallback`. See
        `centroid_win` for the algorithm details.
        """
        # Use .copy() to avoid mutating the cached flux_radius value
        radius_hl = self.flux_radius(0.5).value.copy()
        if self.isscalar:
            radius_hl = np.array([radius_hl])

        # Track which sources have nonfinite half-light radii (e.g.,
        # due to NaN kron_radius). These sources cannot have a
        # meaningful windowed centroid.
        nan_hl = ~np.isfinite(radius_hl)

        # Apply a minimum half-light radius of 0.5 pixels for valid but
        # very small values.
        min_radius = 0.5
        small_mask = np.isfinite(radius_hl) & (radius_hl < min_radius)
        radius_hl[small_mask] = min_radius

        compute_err = self._error is not None

        # Centroids as iterable arrays regardless of scalar state
        x_centroid = np.atleast_1d(self.x_centroid).astype(float)
        y_centroid = np.atleast_1d(self.y_centroid).astype(float)

        sigma = 2.0 * radius_hl * gaussian_fwhm_to_sigma
        skip = (nan_hl | ~np.isfinite(x_centroid)
                | ~np.isfinite(y_centroid)).astype(np.uint8)
        arrays = self._get_batch_arrays()
        results = self._threaded_batch(
            batch_centroid_win,
            {'labels': self._batch_labels(), 'xcen0': x_centroid,
             'ycen0': y_centroid, 'sigma': sigma, 'skip': skip},
            data=arrays['data'], error=arrays['error'],
            mask=arrays['mask'], segm=arrays['segm'],
            seg_method=SEG_METHOD_CODES[self.aperture_mask_method],
            compute_err=int(compute_err),
            max_aper_size=max(self._data.size, 1_000_000))

        (xcen_win, ycen_win, win_weighted_flux,
         win_cen_mom_xx, win_cen_mom_yy, win_cen_mom_xy,
         win_err_sum, win_err_var_x, win_err_var_y,
         win_err_cov_xy) = results.T.copy()

        # Normalize error terms by step_factor^2 / weighted_flux^2
        if compute_err:
            (win_err_var_x, win_err_var_y,
             win_err_cov_xy) = self._normalize_centroid_win_err(
                win_err_sum, win_err_var_x, win_err_var_y,
                win_err_cov_xy, win_weighted_flux)

        return self._apply_centroid_win_fallback(
            xcen_win, ycen_win, win_weighted_flux,
            win_cen_mom_xx, win_cen_mom_yy, win_cen_mom_xy,
            win_err_var_x, win_err_var_y, win_err_cov_xy, nan_hl,
            x_centroid, y_centroid)

    @cached_property
    @use_detcat
    def centroid_win_fallback(self):
        """
        A boolean array that is `True` where the windowed centroid
        (`centroid_win`) fell back to the isophotal `centroid` or is
        NaN.

        See `centroid_win` for the fallback conditions.
        """
        return self._centroid_win_results[:, 5].astype(bool)

    @cached_property
    @use_detcat
    def centroid_win(self):
        """
        The ``(x, y)`` coordinate of the "windowed" centroid.

        The window centroid is computed using an iterative algorithm
        to derive a more accurate centroid. It is equivalent to
        `SourceExtractor`_'s XWIN_IMAGE and YWIN_IMAGE parameters.

        Notes
        -----
        During each iteration, the centroid is calculated using all
        pixels within a circular aperture of radius ``4 * sigma``
        centered on the current position, weighting pixel values with
        a 2D Gaussian with a standard deviation of ``sigma``. ``sigma``
        is the half-light radius (i.e., ``flux_radius(0.5)``) times
        (2.0 / 2.35). A minimum half-light radius of 0.5 pixels is
        used. Iteration stops when the change in centroid position
        falls below a predefined threshold or a maximum number of
        iterations is reached.

        The windowed centroid is reset to the isophotal `centroid`
        if any of the following conditions hold: the centroid diverged
        far from the isophotal centroid and lies outside the 1-sigma
        ellipse, the total weighted flux is nonpositive, the windowed
        2nd-order moments are negative, the windowed covariance
        determinant is negative, or the windowed centroid is not
        finite. If the half-light radius is not finite (e.g., due to a
        nonfinite Kron radius), then ``np.nan`` will be returned.
        """
        return self._centroid_win_results[:, 0:2].copy()

    @cached_property
    @use_detcat
    def x_centroid_win(self):
        """
        The ``x`` coordinate of the "windowed" centroid
        (`centroid_win`).

        The window centroid is computed using an iterative algorithm
        to derive a more accurate centroid.
        """
        return self._array('centroid_win')[:, 0]

    @cached_property
    @use_detcat
    def y_centroid_win(self):
        """
        The ``y`` coordinate of the "windowed" centroid
        (`centroid_win`).

        The window centroid is computed using an iterative algorithm
        to derive a more accurate centroid.
        """
        return self._array('centroid_win')[:, 1]

    @cached_property
    @use_detcat
    def centroid_win_err(self):
        """
        The ``(x, y)`` 1-sigma errors on the "windowed" centroid
        (`centroid_win`) position.

        The errors are computed by propagating the input ``error`` array
        through the Gaussian-weighted windowed centroid formula. If
        ``error`` was not input, then the errors are NaN.

        If a ``detection_catalog`` was input, then the errors are those
        of the detection catalog, computed from its ``error`` array.

        Sources where the windowed centroid fell back to the
        isophotal `centroid` have the isophotal centroid errors (see
        `centroid_err`). The errors are NaN where the half-light radius
        is not finite.
        """
        results = self._centroid_win_results
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.sqrt(results[:, 2:4])

    @cached_property
    @use_detcat
    def centroid_win_err_covariance(self):
        """
        The ``(2, 2)`` pixel error covariance matrix of the "windowed"
        centroid (`centroid_win`) position, ``[[var_x, cov_xy], [cov_xy,
        var_y]]``, in units of pixels squared.

        See `centroid_win_err` for the propagation details. The
        diagonal elements are the squares of `x_centroid_win_err` and
        `y_centroid_win_err`. Sources where the windowed centroid fell
        back to the isophotal `centroid` hold the isophotal covariance
        (see `centroid_err_covariance`). The matrix is NaN where the
        errors are unavailable.
        """
        results = self._centroid_win_results
        cov = np.empty((len(results), 2, 2))
        cov[:, 0, 0] = results[:, 2]
        cov[:, 1, 1] = results[:, 3]
        cov[:, 0, 1] = results[:, 4]
        cov[:, 1, 0] = results[:, 4]
        return cov

    @cached_property
    @use_detcat
    def centroid_win_err_covariance_xy(self):
        """
        The covariance between the ``x`` and ``y`` errors of the
        "windowed" centroid (`centroid_win`) position, in units of
        pixels squared.

        This is the off-diagonal element of
        `centroid_win_err_covariance`. If ``error`` was not input, then
        the values are NaN.
        """
        return self._array('centroid_win_err_covariance')[:, 0, 1]

    @cached_property
    @use_detcat
    def x_centroid_win_err(self):
        """
        The 1-sigma error on the ``x`` coordinate of the "windowed"
        centroid (`centroid_win`).

        See `centroid_win_err` for details. If ``error`` was not input,
        then the errors are NaN.
        """
        return self._array('centroid_win_err')[:, 0]

    @cached_property
    @use_detcat
    def y_centroid_win_err(self):
        """
        The 1-sigma error on the ``y`` coordinate of the "windowed"
        centroid (`centroid_win`).

        See `centroid_win_err` for details. If ``error`` was not input,
        then the errors are NaN.
        """
        return self._array('centroid_win_err')[:, 1]

    @cached_property
    @use_detcat
    def cutout_centroid_win(self):
        """
        The ``(x, y)`` coordinate, relative to the cutout data, of the
        "windowed" centroid.

        The window centroid is computed using an iterative algorithm to
        derive a more accurate centroid. See `centroid_win` for further
        details about the algorithm.
        """
        origin = np.transpose((self.bbox_xmin, self.bbox_ymin))
        return self.centroid_win - origin

    @cached_property
    @use_detcat
    def _adaptive_moments_batch(self):
        """
        The adaptive moments kernel output.

        A structured array of length ``n_labels`` with the fields
        ``'moments'``, the fit ``(x, y, mxx, myy, mxy, rho4)`` of each
        source, ``'status'``, the integer status code of each source,
        and ``'n_iter'``, the integer number of iterations of each
        source.

        This is the single computation behind the adaptive moments
        properties. See `covariance_adaptive` for the algorithm
        details.
        """
        x_centroid = np.ascontiguousarray(np.atleast_1d(self.x_centroid),
                                          dtype=np.float64)
        y_centroid = np.ascontiguousarray(np.atleast_1d(self.y_centroid),
                                          dtype=np.float64)

        # The starting circular sigma is the isophotal sigma, or 2
        # pixels where it is not finite and positive
        sigma0 = np.sqrt(np.atleast_1d(self.semimajor_axis.value)
                         * np.atleast_1d(self.semiminor_axis.value))
        invalid = ~np.isfinite(sigma0) | (sigma0 <= 0)
        sigma0[invalid] = 2.0

        skip = (~np.isfinite(x_centroid)
                | ~np.isfinite(y_centroid)).astype(np.uint8)
        local_bkg = np.ascontiguousarray(self._local_background,
                                         dtype=np.float64)
        arrays = self._get_batch_arrays()
        moments, status, n_iter = self._threaded_batch(
            batch_adaptive_moments,
            {'labels': self._batch_labels(), 'xcen0': x_centroid,
             'ycen0': y_centroid,
             'sigma0': np.ascontiguousarray(sigma0, dtype=np.float64),
             'local_bkg': local_bkg, 'skip': skip},
            merge=_concatenate_arrays,
            data=arrays['data'], mask=arrays['mask'], segm=arrays['segm'],
            seg_method=SEG_METHOD_CODES[self.aperture_mask_method],
            max_iter=self.adaptive_max_iter,
            max_shift=self.adaptive_max_shift,
            max_moment=self.adaptive_max_moment)
        result = np.empty(len(status), dtype=_ADAPTIVE_DTYPE)
        result['moments'] = moments
        result['status'] = status
        result['n_iter'] = n_iter
        return result

    @cached_property
    @use_detcat
    def _adaptive_moments_results(self):
        """
        The adaptive moments fit as a 2D array with columns ``(x, y,
        mxx, myy, mxy, rho4)`` and shape ``(n_labels, 6)``.

        The rows are NaN where the fit failed (see `adaptive_status`).
        """
        return self._adaptive_moments_batch['moments']

    @cached_property
    @use_detcat
    def adaptive_status(self):
        """
        The status code of the adaptive moments fit (see
        `covariance_adaptive`) as an integer array.

        The codes are:

        * 0: The fit converged.

        * 1: The fit converged, but the weight window of the final
          iteration extends past the image edge. The window is clipped
          at the edge, so the properties can be biased (for example,
          the centroid is pulled inward and the size is
          underestimated). The window extends to about 5.7 sigma, so
          the bias is small unless the edge also cuts the 3-sigma
          ellipse (see `masked_fraction_adaptive`).

        * 2: The fit did not converge within ``adaptive_max_iter``
          iterations (400 by default).

        * 3: The centroid drifted more than ``adaptive_max_shift``
          pixels (15 by default) from its starting position along
          either axis.

        * 4: A second moment exceeded ``adaptive_max_moment`` pixels
          squared (8000 by default).

        * 5: There were no usable pixels, or the weighted flux was not
          finite or not positive.

        * 6: The moments were not positive definite, were singular
          (the source is too small), or were NaN. The fit of an
          undersampled source, with a standard deviation smaller than
          about 0.8 pixels, can collapse to a singular matrix,
          depending on where its center lies within a pixel.

        * 7: The source was skipped because its starting centroid is
          not finite.

        The fit failed for the codes 2 through 7, and the other
        adaptive moments properties are then NaN, except for
        `n_iter_adaptive`. This status is not part of `flags`. The
        limits for the codes 2, 3, and 4 are set with the
        ``adaptive_max_iter``, ``adaptive_max_shift``, and
        ``adaptive_max_moment`` keywords of `SourceCatalog`. Their
        defaults are those of GalSim (see `covariance_adaptive`).
        """
        return self._adaptive_moments_batch['status'].copy()

    @cached_property
    @use_detcat
    def centroid_adaptive(self):
        """
        The ``(x, y)`` coordinate of the center of the adaptive
        moments weight function.

        See `covariance_adaptive` for details about the algorithm.
        """
        return self._adaptive_moments_results[:, 0:2].copy()

    @cached_property
    @use_detcat
    def x_centroid_adaptive(self):
        """
        The ``x`` coordinate of the adaptive moments centroid
        (`centroid_adaptive`).
        """
        return self._adaptive_moments_results[:, 0].copy()

    @cached_property
    @use_detcat
    def y_centroid_adaptive(self):
        """
        The ``y`` coordinate of the adaptive moments centroid
        (`centroid_adaptive`).
        """
        return self._adaptive_moments_results[:, 1].copy()

    @cached_property
    @use_detcat
    def centroid_adaptive_err(self):
        """
        The ``(x, y)`` 1-sigma errors on the adaptive moments centroid
        (`centroid_adaptive`) position.

        The errors are the linear propagation of the input ``error``
        array through the converged fit of the center and covariance
        of the weight function. For a symmetric source, the error
        covariance is ``4 * sum((W * error)**2 * d d^T) / sum(W * (I -
        local_bkg))**2``, where ``W`` is the weight function and ``d``
        is the offset of each pixel from `centroid_adaptive`. For other
        sources it also includes the coupling of the centroid to the
        fitted covariance. The pixel errors are assumed to be
        independent, and the error of the local background is not
        propagated. Unlike `centroid_win_err`, no pixel-size variance
        term is added.

        If ``error`` was not input, then the errors are NaN. The errors
        are also NaN where the fit failed (see `adaptive_status`) and
        where the ``error`` array is not finite at a pixel that
        contributes. If a ``detection_catalog`` was input, then the
        errors are those of the detection catalog, computed from its
        ``error`` array.
        """
        cov = self._array('centroid_adaptive_err_covariance')
        return np.sqrt(np.transpose((cov[:, 0, 0], cov[:, 1, 1])))

    @cached_property
    @use_detcat
    def centroid_adaptive_err_covariance(self):
        """
        The ``(2, 2)`` pixel error covariance matrix of the adaptive
        moments centroid (`centroid_adaptive`) position, ``[[var_x,
        cov_xy], [cov_xy, var_y]]``, in units of pixels squared.

        See `centroid_adaptive_err` for the propagation details. The
        diagonal elements are the squares of `x_centroid_adaptive_err`
        and `y_centroid_adaptive_err`. The matrix is NaN where the
        errors are unavailable (e.g., no ``error`` input or a failed
        fit).
        """
        return self._adaptive_error_results['param_cov'][:, :2, :2].copy()

    @cached_property
    @use_detcat
    def centroid_adaptive_err_covariance_xy(self):
        """
        The covariance between the ``x`` and ``y`` errors of the
        adaptive moments centroid (`centroid_adaptive`) position, in
        units of pixels squared.

        This is the off-diagonal element of
        `centroid_adaptive_err_covariance`. If ``error`` was not input,
        then the values are NaN.
        """
        return self._array('centroid_adaptive_err_covariance')[:, 0, 1]

    @cached_property
    @use_detcat
    def x_centroid_adaptive_err(self):
        """
        The 1-sigma error on the ``x`` coordinate of the adaptive
        moments centroid (`centroid_adaptive`).

        See `centroid_adaptive_err` for details. If ``error`` was not
        input, then the errors are NaN.
        """
        return self._array('centroid_adaptive_err')[:, 0]

    @cached_property
    @use_detcat
    def y_centroid_adaptive_err(self):
        """
        The 1-sigma error on the ``y`` coordinate of the adaptive
        moments centroid (`centroid_adaptive`).

        See `centroid_adaptive_err` for details. If ``error`` was not
        input, then the errors are NaN.
        """
        return self._array('centroid_adaptive_err')[:, 1]

    @cached_property
    @use_detcat
    def cutout_centroid_adaptive(self):
        """
        The ``(x, y)`` coordinate, relative to the cutout data, of the
        adaptive moments centroid (`centroid_adaptive`).
        """
        origin = np.transpose((self.bbox_xmin, self.bbox_ymin))
        return self.centroid_adaptive - origin

    @cached_property
    @use_detcat
    def sky_centroid_adaptive(self):
        """
        The sky coordinate of the adaptive moments centroid
        (`centroid_adaptive`), returned as a
        `~astropy.coordinates.SkyCoord` object.

        The output coordinate frame is the same as the input ``wcs``.
        The coordinate is NaN where the fit failed (see
        `adaptive_status`).

        `None` if ``wcs`` is not input.
        """
        if self.wcs is None:
            return self._null_objects
        return self.wcs.pixel_to_world(self.x_centroid_adaptive,
                                       self.y_centroid_adaptive)

    @cached_property
    @use_detcat
    def sky_centroid_adaptive_err(self):
        """
        The 1-sigma errors on the `sky_centroid_adaptive` position as a
        ``(lon, lat)`` `~astropy.units.Quantity` in arcsec.

        The pixel error covariance of the `centroid_adaptive` (see
        `centroid_adaptive_err`) is transported to the local tangent
        plane with the WCS Jacobian evaluated at each source position.
        The first column is the error along the longitude direction of
        the celestial frame of the ``wcs``, as a great-circle angle
        (i.e., including the cos(lat) factor), and the second column is
        the error along its latitude direction. For an equatorial frame
        (e.g., ICRS), these are the Right Ascension and Declination
        directions.

        `None` if ``wcs`` is not input. NaN where the pixel errors are
        unavailable (e.g., no ``error`` input or a failed fit) or where
        the centroid is outside the bounding box of a ``gwcs`` WCS.
        """
        if self.wcs is None:
            return self._null_objects
        cov = self._array('sky_centroid_adaptive_err_covariance')
        return np.sqrt(np.stack((cov[:, 0, 0], cov[:, 1, 1]), axis=1))

    @cached_property
    @use_detcat
    def sky_centroid_adaptive_lon_err(self):
        """
        The 1-sigma error on the `sky_centroid_adaptive` position along
        the longitude direction of the celestial frame of the ``wcs``,
        as a great-circle angle in arcsec (i.e., including the cos(lat)
        factor).

        For an equatorial frame (e.g., ICRS), this is the error along
        the Right Ascension direction.

        `None` if ``wcs`` is not input.
        """
        if self.wcs is None:
            return self._null_objects
        return self._array('sky_centroid_adaptive_err')[:, 0]

    @cached_property
    @use_detcat
    def sky_centroid_adaptive_lat_err(self):
        """
        The 1-sigma error on the `sky_centroid_adaptive` position along
        the latitude direction of the celestial frame of the ``wcs``, in
        arcsec.

        For an equatorial frame (e.g., ICRS), this is the error along
        the Declination direction.

        `None` if ``wcs`` is not input.
        """
        if self.wcs is None:
            return self._null_objects
        return self._array('sky_centroid_adaptive_err')[:, 1]

    @cached_property
    @use_detcat
    def sky_centroid_adaptive_err_covariance(self):
        """
        The ``(2, 2)`` error covariance matrix of the
        `sky_centroid_adaptive` position in the local tangent plane, in
        units of arcsec squared.

        The rows and columns are ordered ``(lon, lat)``, the longitude
        and latitude directions of the celestial frame of the ``wcs``
        (e.g., Right Ascension and Declination for an equatorial frame).
        The pixel `centroid_adaptive_err_covariance` is transported to
        the local tangent plane with the WCS Jacobian evaluated at each
        source position. The diagonal elements are the squares of
        `sky_centroid_adaptive_lon_err` and
        `sky_centroid_adaptive_lat_err`.

        `None` if ``wcs`` is not input. NaN where the pixel errors are
        unavailable (e.g., no ``error`` input) or where the centroid is
        outside the bounding box of a ``gwcs`` WCS.
        """
        if self.wcs is None:
            return self._null_objects
        pix_cov = self._array('centroid_adaptive_err_covariance')
        return self._sky_covariance(pix_cov, self._array('centroid_adaptive'))

    @cached_property
    @use_detcat
    def sky_centroid_adaptive_err_covariance_lon_lat(self):
        """
        The covariance between the longitude and latitude errors of the
        `sky_centroid_adaptive` position, in units of arcsec squared.

        This is the off-diagonal element of
        `sky_centroid_adaptive_err_covariance`. The longitude and
        latitude are those of the celestial frame of the ``wcs`` (e.g.,
        Right Ascension and Declination for an equatorial frame), and
        the longitude error is a great-circle angle (i.e., it includes
        the cos(lat) factor).

        `None` if ``wcs`` is not input. NaN where the pixel errors are
        unavailable (e.g., no ``error`` input) or where the centroid is
        outside the bounding box of a ``gwcs`` WCS.
        """
        if self.wcs is None:
            return self._null_objects
        return self._array('sky_centroid_adaptive_err_covariance')[:, 0, 1]

    @cached_property
    @use_detcat
    def _covariance_adaptive(self):
        """
        The ``(n_labels, 2, 2)`` adaptive moments covariance matrices
        without units.
        """
        results = self._adaptive_moments_results
        cov = np.empty((len(results), 2, 2))
        cov[:, 0, 0] = results[:, 2]
        cov[:, 1, 1] = results[:, 3]
        cov[:, 0, 1] = results[:, 4]
        cov[:, 1, 0] = results[:, 4]
        return cov

    @cached_property
    @use_detcat
    def covariance_adaptive(self):
        """
        The covariance matrix of the adaptive moments Gaussian weight
        function.

        The matrix is NaN where the fit failed (see `adaptive_status`).

        Notes
        -----
        The adaptive moments are measured with an iterative algorithm
        introduced by `Bernstein & Jarvis (2002, AJ 123, 583)
        <https://scixplorer.org/abs/2002AJ....123..583B/abstract>`_ and
        used by `Hirata & Seljak (2003, MNRAS 343, 459)
        <https://scixplorer.org/abs/2003MNRAS.343..459H/abstract>`_ and
        GalSim's ``FindAdaptiveMom``. The pixel values, minus the local
        background, are weighted by an elliptical Gaussian function
        with peak value 1. Its center and covariance are updated from
        the weighted first and second moments of the pixels until they
        stop changing. At convergence, the weight function is the
        best-fit elliptical Gaussian to the source.

        The fit starts at the isophotal `centroid`, with a circular
        weight function whose sigma is the geometric mean of the
        `semimajor_axis` and `semiminor_axis`. It uses the unconvolved
        ``data`` and masks the pixels that are masked or nonfinite. The
        ``aperture_mask_method`` keyword controls the treatment of
        neighboring sources. With ``'correct'``, the neighbor pixels
        are mirrored across the pixel nearest to the isophotal
        `centroid`. This mirror center stays fixed while the center of
        the weight function moves, because a mirror center that
        followed it could keep the fit from converging. The
        ``aperture_mask_method`` keyword handles only the pixels of
        other segments, so two blended sources in one segment are fit
        as a single source. Use a deblended segmentation image. The
        data are assumed to be background subtracted. If a
        ``detection_catalog`` was input, the fit is that of the
        detection catalog.

        The iteration, its step bound of 0.25, its convergence
        threshold of 1e-6, and its default limits of 400 iterations, a
        15 pixel centroid drift, and a second moment of 8000 pixels
        squared are those of the ``galsim.hsm.FindAdaptiveMom``
        function and the default ``galsim.hsm.HSMParams`` of GalSim
        (`Rowe et al. 2015, Astronomy and Computing, 10, 121
        <https://scixplorer.org/abs/2015A%26C....10..121R/abstract>`_).
        GalSim's HSM module, which implements this method, is described
        by Hirata & Seljak (2003) and `Mandelbaum et al. (2005, MNRAS
        361, 1287)
        <https://scixplorer.org/abs/2005MNRAS.361.1287M/abstract>`_.

        The three limits are set with the ``adaptive_max_iter``,
        ``adaptive_max_shift``, and ``adaptive_max_moment`` keywords of
        `SourceCatalog`. The drift and second moment limits are in
        pixels, so with their default values the fit of a very large
        source fails with an `adaptive_status` of 3 or 4. A source
        whose standard deviation along the x or y axis is larger than
        about 89 pixels always exceeds the default second moment limit.
        Increase the limits to fit such sources.

        A failed fit is reported as NaN and is not replaced with the
        isophotal values. See `adaptive_status` for the codes.

        The weight window is clipped at the image edge, and masked
        pixels do not contribute. The adaptive moments of sources near
        the image edge or near masked pixels are therefore biased. A
        converged fit whose weight window extends past the image edge
        has an `adaptive_status` of 1. The window extends to about 5.7
        sigma, where the weight is 1e-7, so the bias is small unless
        pixels within the 3-sigma ellipse are lost. For a Gaussian
        source, the size is underestimated by about 1 part in 10,000
        or less when the edge is 3 sigma from the center, by up to
        about 1 percent at 2 sigma, and by 5 to 10 percent at 1 sigma.
        The `masked_fraction_adaptive` property gives the fraction of
        the pixels within the 3-sigma ellipse that do not contribute to
        the fit.
        """
        return self._covariance_adaptive * u.pix**2

    @cached_property
    @use_detcat
    def sigma_adaptive(self):
        """
        The adaptive moments size, ``det(M)**0.25``, where ``M`` is
        the `covariance_adaptive` matrix.

        This is the geometric mean of `semimajor_axis_adaptive` and
        `semiminor_axis_adaptive`. The `fwhm` property instead uses the
        quadratic mean of the unweighted `semimajor_axis` and
        `semiminor_axis`. For an elongated Gaussian source, ``2.355 *
        sigma_adaptive`` is therefore smaller than `fwhm`, for example
        by a factor of 1.12 for an axis ratio of 0.5.

        This is GalSim's ``moments_sigma``. See `covariance_adaptive`
        for details about the algorithm.

        For a Gaussian source, this is the standard deviation of the
        source. For other profiles, it is the standard deviation of the
        Gaussian that best matches the core of the source, and it is
        not the FWHM divided by 2.355, the half-light radius divided by
        1.177, or the standard deviation of all the light. Converting
        it to a half-light radius as if the source were Gaussian
        underestimates the radius by a factor of about 1.12 for a
        Moffat profile with a beta of 3, 1.23 for an exponential
        profile, and 7.7 for a de Vaucouleurs profile, for sources that
        are not convolved with a PSF. For sources with the same
        profile, such as stars with a common PSF, the factor is the
        same for every source.
        """
        determinant = covariance_determinant(self._covariance_adaptive)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return determinant**0.25 * u.pix

    @cached_property
    @use_detcat
    def _covariance_eigvals_adaptive(self):
        """
        The ``(n_labels, 2)`` eigenvalues of the adaptive moments
        covariance matrix in decreasing order.
        """
        return eigvals_from_covariance(self._covariance_adaptive)

    @cached_property
    @use_detcat
    def semimajor_axis_adaptive(self):
        """
        The 1-sigma standard deviation along the semimajor axis of the
        adaptive moments Gaussian weight function.

        See `covariance_adaptive` for details about the algorithm.
        """
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.sqrt(self._covariance_eigvals_adaptive[:, 0]) * u.pix

    @cached_property
    @use_detcat
    def semiminor_axis_adaptive(self):
        """
        The 1-sigma standard deviation along the semiminor axis of the
        adaptive moments Gaussian weight function.

        See `covariance_adaptive` for details about the algorithm.
        """
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.sqrt(self._covariance_eigvals_adaptive[:, 1]) * u.pix

    @cached_property
    @use_detcat
    def orientation_adaptive(self):
        """
        The angle between the x-axis and the major axis of the
        adaptive moments Gaussian weight function.

        The angle increases in the counterclockwise direction and is
        in the range (-90, 90] degrees. See `covariance_adaptive` for
        details about the algorithm.
        """
        return orientation_from_covariance(self._covariance_adaptive) * u.deg

    @cached_property
    @use_detcat
    def sky_orientation_adaptive(self):
        """
        The position angle on the sky of the major axis of the adaptive
        moments Gaussian weight function.

        The pixel `covariance_adaptive` matrix is transported to the
        local tangent plane with the WCS Jacobian evaluated at each
        source `centroid_adaptive`, which accounts for the WCS
        rotation, parity, and any local distortion. The position angle
        is measured from North toward East (i.e., counterclockwise on
        the sky) in the celestial frame of the input ``wcs`` and is in
        the range (-90, 90] degrees. It is NaN where the fit failed
        (see `adaptive_status`) and where the `centroid_adaptive` is
        outside the bounding box of a ``gwcs`` WCS.

        `None` if ``wcs`` is not input.
        """
        if self.wcs is None:
            return self._null_objects
        sky_cov = pixel_to_sky_covariance(
            self.wcs, self._covariance_adaptive,
            self._array('centroid_adaptive'))
        return sky_orientation_from_covariance(sky_cov) * u.deg

    @cached_property
    @use_detcat
    def e1_adaptive(self):
        """
        The first component of the adaptive moments distortion,
        ``(Mxx - Myy) / (Mxx + Myy)``.

        ``Mxx`` and ``Myy`` are the variances along the x and y axes,
        and ``Mxy`` is the x-y covariance, of the adaptive moments
        Gaussian weight function. They are the ``[0, 0]``, ``[1, 1]``,
        and ``[0, 1]`` elements of `covariance_adaptive`.

        This is GalSim's ``observed_e1``. See `covariance_adaptive`
        for details about the algorithm.
        """
        results = self._adaptive_moments_results
        return (results[:, 2] - results[:, 3]) / (results[:, 2]
                                                  + results[:, 3])

    @cached_property
    @use_detcat
    def e2_adaptive(self):
        """
        The second component of the adaptive moments distortion,
        ``2 Mxy / (Mxx + Myy)``.

        ``Mxx`` and ``Myy`` are the variances along the x and y axes,
        and ``Mxy`` is the x-y covariance, of the adaptive moments
        Gaussian weight function. They are the ``[0, 0]``, ``[1, 1]``,
        and ``[0, 1]`` elements of `covariance_adaptive`.

        This is GalSim's ``observed_e2``. See `covariance_adaptive`
        for details about the algorithm.
        """
        results = self._adaptive_moments_results
        return 2.0 * results[:, 4] / (results[:, 2] + results[:, 3])

    @cached_property
    @use_detcat
    def rho4_adaptive(self):
        """
        The weighted radial fourth moment of the source, from the last
        iteration of the adaptive moments fit.

        It is 2 for a Gaussian source. See `covariance_adaptive` for
        details about the algorithm.
        """
        return self._adaptive_moments_results[:, 5].copy()

    def _adaptive_forced_args(self):
        """
        The per-source arguments of the forced adaptive moments kernels
        (see `_threaded_batch`).

        These are the labels, the center and covariance of the fit,
        and the center that the ``'correct'`` method mirrors the
        neighbor pixels across. The mirror center is the starting
        center of the fit (the isophotal `centroid`), so that the
        forced measurements replace the same pixels as the fit.
        """
        fit = self._adaptive_moments_results
        return {'labels': self._batch_labels(),
                'xcen': np.ascontiguousarray(fit[:, 0]),
                'ycen': np.ascontiguousarray(fit[:, 1]),
                'mxx': np.ascontiguousarray(fit[:, 2]),
                'myy': np.ascontiguousarray(fit[:, 3]),
                'mxy': np.ascontiguousarray(fit[:, 4]),
                'xmirror': np.ascontiguousarray(
                    np.atleast_1d(self.x_centroid), dtype=np.float64),
                'ymirror': np.ascontiguousarray(
                    np.atleast_1d(self.y_centroid), dtype=np.float64)}

    @cached_property
    def _adaptive_flux_results(self):
        """
        The forced adaptive moments flux and the sums for its errors
        as a 2D array with shape ``(n_labels, 32)``.

        The first two columns are the flux and its error with the
        weight function held fixed. The next 15 columns are the sums of
        ``W * (I - local_bkg)`` and the last 15 are the sums of ``(W *
        error)**2``, each times the monomials of the pixel offsets in
        ``ADAPTIVE_MONOMIALS`` (see ``photutils.utils._moments``).
        This is the single computation behind `flux_adaptive`,
        `flux_adaptive_err`, and the adaptive centroid errors (see
        `centroid_adaptive_err`). The sum columns are NaN if ``error``
        was not input.
        """
        arrays = self._get_batch_arrays()
        return self._threaded_batch(
            batch_adaptive_flux,
            {**self._adaptive_forced_args(),
             'local_bkg': np.ascontiguousarray(self._local_background,
                                               dtype=np.float64)},
            data=arrays['data'], error=arrays['error'],
            mask=arrays['mask'], segm=arrays['segm'],
            seg_method=SEG_METHOD_CODES[self.aperture_mask_method])

    @cached_property
    def _adaptive_error_results(self):
        """
        The errors of the adaptive moments fit, propagated from the
        ``error`` array (see ``adaptive_moments_errors`` in
        ``photutils.utils._moments``).

        A structured array of length ``n_labels`` with the fields
        ``'flux_var'``, the variance of `flux_adaptive`, and
        ``'param_cov'``, the ``(5, 5)`` covariance matrix of the fit
        parameters ``(x, y, mxx, mxy, myy)``. They are valid only for
        a catalog whose weight function was fit on its own data, i.e.,
        without a ``detection_catalog``.
        """
        results = self._adaptive_flux_results
        flux_var, param_cov = adaptive_moments_errors(
            results[:, 2:17], results[:, 17:32], self._covariance_adaptive)
        errors = np.empty(len(results), dtype=_ADAPTIVE_ERROR_DTYPE)
        errors['flux_var'] = flux_var
        errors['param_cov'] = param_cov
        return errors

    @cached_property
    def flux_adaptive(self):
        """
        The flux of the best-fit adaptive moments Gaussian, ``2 *
        sum(W * (I - local_bkg))``.

        This is a forced measurement. The weight function ``W`` is
        defined by the `centroid_adaptive` and `covariance_adaptive` of
        the fit (those of the detection catalog if a
        ``detection_catalog`` was input), and the pixel values ``I``
        and the local background are those of this catalog. It is
        local-background subtracted. See `covariance_adaptive` for
        details about the algorithm.

        The flux equals the total flux only for a Gaussian source. For
        other profiles it is less than the total flux. For example, it
        is about 87% of the total flux of a Moffat profile with a beta
        of 3, 81% of an exponential profile, and 20% of a de Vaucouleurs
        profile, for sources that are not convolved with a PSF. For
        sources with the same profile, such as stars with a common PSF,
        the ratio is the same for every source.

        The flux is NaN where the fit failed, where the segment of the
        source is completely masked in this catalog, and where no pixel
        of the weight window contributes. The weight window extends to
        about 5.7 sigma, where the weight falls to 1e-7, which is
        beyond the 3-sigma ellipse of `masked_fraction_adaptive`. A
        masked fraction of 1 therefore does not imply a NaN flux. Such
        a flux can be finite, but it is measured only from the wings of
        the weight function and is not meaningful.
        """
        flux = self._adaptive_flux_results[:, 0].copy()
        if self._data_unit is not None:
            flux <<= self._data_unit
        return flux

    @cached_property
    def flux_adaptive_err(self):
        """
        The 1-sigma error of the adaptive moments flux
        (`flux_adaptive`).

        The weight function ``W`` is fit on the same data, so its
        center and covariance also respond to the noise. The error is
        the linear propagation of the input ``error`` array through the
        whole fit, including the change of the flux with the fitted
        covariance. It is larger than the error with ``W`` held fixed,
        ``2 * sqrt(sum((W * error)**2))``, by a factor of about sqrt(2)
        for a Gaussian source and more for a source with extended
        wings. The pixel errors are assumed to be independent, and the
        error of the local background is not propagated.

        If a ``detection_catalog`` was input, then ``W`` comes from the
        fit of the detection catalog and is treated as fixed, as are
        its Kron apertures for `kron_flux_err`. The error is then ``2 *
        sqrt(sum((W * error)**2))`` with the ``error`` values of this
        catalog, and it does not include the noise of the detection
        image.

        If ``error`` was not input, then the errors are NaN. The error
        is also NaN where `flux_adaptive` is NaN and where the ``error``
        array is not finite at a pixel that contributes.
        """
        if self._detection_catalog is None:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                flux_err = np.sqrt(self._adaptive_error_results['flux_var'])
        else:
            flux_err = self._adaptive_flux_results[:, 1].copy()
        if self._data_unit is not None:
            flux_err <<= self._data_unit
        return flux_err

    @cached_property
    def masked_fraction_adaptive(self):
        """
        The fraction of the pixels within the 3-sigma ellipse of the
        adaptive moments Gaussian that do not contribute to the fit and
        to `flux_adaptive`.

        The 3-sigma ellipse holds the pixel centers with ``rho**2 <=
        9``, where ``rho**2 = (x - mu)^T M^-1 (x - mu)`` for the
        `centroid_adaptive` ``mu`` and the `covariance_adaptive` ``M``.
        The pixels that do not contribute are those that lie outside
        the image, are masked by the input ``mask``, have nonfinite
        data values, or belong to neighboring sources and are excluded
        by the ``aperture_mask_method``. With ``'correct'``, a neighbor
        pixel replaced by its mirrored value contributes. A nonzero
        value means the fit and `flux_adaptive` may be biased (see
        `covariance_adaptive`).

        Like `flux_adaptive`, this is a forced measurement. If a
        ``detection_catalog`` was input, the ellipse is that of the
        detection catalog fit, and the pixels that do not contribute
        are those of this catalog (its ``mask`` and its nonfinite data
        values, with the ``aperture_mask_method`` of the detection
        catalog). The fraction then describes the `flux_adaptive` of
        this catalog. Use the ``masked_fraction_adaptive`` of the
        detection catalog for the fit itself. The fraction is NaN where
        the fit failed (see `adaptive_status`).
        """
        arrays = self._get_batch_arrays()
        return self._threaded_batch(
            batch_adaptive_masked_fraction, self._adaptive_forced_args(),
            data=arrays['data'], mask=arrays['mask'], segm=arrays['segm'],
            seg_method=SEG_METHOD_CODES[self.aperture_mask_method])

    @cached_property
    @use_detcat
    def n_iter_adaptive(self):
        """
        The number of iterations of the adaptive moments fit as an
        integer array.

        A fit that did not converge (`adaptive_status` of 2) has
        ``adaptive_max_iter`` iterations (400 by default). A failed fit
        has the number of iterations completed before it failed, and a
        skipped fit (`adaptive_status` of 7) has 0. See
        `covariance_adaptive` for details about the algorithm.

        A fit that needs hundreds of iterations is sensitive to
        floating-point rounding. A tiny change in the data or in the
        starting position can change its number of iterations and, in
        rare cases, whether it converges. Treat such a fit with
        caution, even if its `adaptive_status` is 0.
        """
        return self._adaptive_moments_batch['n_iter'].copy()

    def _make_adaptive_apertures(self, scale):
        """
        Make the adaptive moments elliptical apertures for each source,
        always returned as a list.
        """
        scale = self._validate_positive_number(scale, 'scale', finite=True)

        # A failed fit has NaN parameters, so no sources are skipped
        xycen = self._array('centroid_adaptive')
        return self._make_elliptical_apertures(
            xcen=xycen[:, 0], ycen=xycen[:, 1],
            semimajor=self._array('semimajor_axis_adaptive').value,
            semiminor=self._array('semiminor_axis_adaptive').value,
            theta=self._array('orientation_adaptive').to_value(u.radian),
            scale=scale, min_circ_radius=0.0, skip=None)

    def make_adaptive_apertures(self, *, scale=1.0):
        """
        Make an elliptical aperture from the adaptive moments of each
        source.

        Each aperture is the ellipse of the best-fit adaptive moments
        Gaussian. It is centered at `centroid_adaptive`, its semimajor
        and semiminor axes are ``scale`` times `semimajor_axis_adaptive`
        and `semiminor_axis_adaptive`, and its orientation is
        `orientation_adaptive`. If a ``detection_catalog`` was input to
        `SourceCatalog`, then its adaptive moments will be used.

        Parameters
        ----------
        scale : float, optional
            The scale factor applied to the semimajor and semiminor
            axes, in units of the Gaussian standard deviation. The
            default of 1 gives the 1-sigma ellipse of the fitted
            Gaussian. A scale of ``sqrt(2 ln 2)`` (about 1.18) gives its
            half-maximum contour. Must be a finite positive number.

        Returns
        -------
        result : `~photutils.aperture.EllipticalAperture` or \
                 list of `~photutils.aperture.EllipticalAperture`
            The elliptical aperture for each source. The aperture will
            be `None` where the adaptive moments fit failed (see
            `adaptive_status`).
        """
        return self._make_scalar(self._make_adaptive_apertures(scale))

    def plot_adaptive_apertures(self, *, scale=1.0, ax=None, origin=(0, 0),
                                **kwargs):
        """
        Plot the adaptive moments elliptical aperture of each source on
        a matplotlib `~matplotlib.axes.Axes` instance.

        See `make_adaptive_apertures` for the definition of the
        apertures. An aperture is not plotted where the adaptive
        moments fit failed (see `adaptive_status`).

        Parameters
        ----------
        scale : float, optional
            The scale factor applied to the semimajor and semiminor
            axes, in units of the Gaussian standard deviation. Must be a
            finite positive number.

        ax : `matplotlib.axes.Axes` or `None`, optional
            The matplotlib axes on which to plot. If `None`, then the
            current `~matplotlib.axes.Axes` instance is used.

        origin : array_like, optional
            The ``(x, y)`` position of the origin of the displayed
            image.

        **kwargs : dict, optional
            Any keyword arguments accepted by
            `matplotlib.patches.Patch`.

        Returns
        -------
        patch : `~matplotlib.patches.Patch` or \
                list of `~matplotlib.patches.Patch`
            The matplotlib patch for each plotted aperture. The patches
            can be used, for example, when adding a plot legend.
        """
        patches = []
        for aperture in self._make_adaptive_apertures(scale):
            if aperture is not None:
                aperture.plot(ax=ax, origin=origin, **kwargs)
                patches.append(aperture._to_patch(origin=origin, **kwargs))
        return self._make_scalar(patches)

    @cached_property
    @use_detcat
    def _centroid_quad_results(self):
        """
        The quadratic centroid coordinates, relative to the cutout
        data, their error variances and covariance, and the fallback
        indicator as a 2D array with columns ``(x, y, var_x, var_y,
        cov_xy, fallback)`` and shape ``(n_labels, 6)``.

        The ``fallback`` column is 1.0 for sources whose centroid is not
        the maximum of a quadratic fit (the isophotal centroid or NaN),
        and 0.0 otherwise.

        This is the single computation behind `cutout_centroid_quad`,
        `centroid_quad`, `centroid_quad_err`, and
        `centroid_quad_fallback`. See `cutout_centroid_quad` for the
        algorithm details.
        """
        # Precompute the pseudo-inverse for the 3x3 relative coordinate
        # design matrix [1, x, y, xy, x^2, y^2]. This is constant for
        # all sources.
        xi = np.arange(3)
        x, y = np.meshgrid(xi, xi)
        x = x.ravel()
        y = y.ravel()
        coeff_matrix = np.empty((9, 6), dtype=float)
        coeff_matrix[:, 0] = 1
        coeff_matrix[:, 1] = x
        coeff_matrix[:, 2] = y
        coeff_matrix[:, 3] = x * y
        coeff_matrix[:, 4] = x * x
        coeff_matrix[:, 5] = y * y
        pinv = np.linalg.pinv(coeff_matrix)

        compute_err = self._error is not None

        # Gather the 3x3 box of data values around the peak pixel of
        # each masked (zero-filled) cutout.
        arrays = self._get_batch_arrays()
        iymin, iymax, ixmin, ixmax = self._get_batch_bboxes()
        status, peak, boxes, box_var, fitted = self._threaded_batch(
            batch_quad_boxes, self._batch_bbox_args(),
            merge=_concatenate_arrays,
            data=arrays['data'], error=arrays['error'],
            mask=arrays['mask'], segm=arrays['segm'],
            compute_err=int(compute_err))
        nx = ixmax - ixmin
        ny = iymax - iymin
        n_src = len(status)

        results = np.full((n_src, 6), np.nan)

        # Fit the quadratic to the 3x3 box. A source whose peak pixel
        # is at the edge of the cutout has no fit and stays NaN here.
        fit = status == 0
        xidx0 = peak[:, 0] - 1
        yidx0 = peak[:, 1] - 1
        # einsum (rather than a BLAS matmul) keeps the per-source
        # arithmetic independent of the number of sources, so a sliced
        # catalog reproduces the parent catalog values exactly.
        coeffs = np.einsum('ij,nj->ni', pinv, boxes)

        # Sources with masked pixels in the box are fit without those
        # pixels, using the pseudo-inverse of the design matrix with
        # the rows of the masked pixels set to zero. The fit needs a
        # design matrix of rank 6, which requires at least 6 pixels
        # that are not all in two rows or two columns of the box.
        partial_idx = np.flatnonzero(fit & ~np.all(fitted, axis=1))
        if partial_idx.size > 0:
            design = (coeff_matrix
                      * fitted[partial_idx, :, np.newaxis].astype(float))
            partial_pinv = np.linalg.pinv(design)
            coeffs[partial_idx] = np.einsum('nij,nj->ni', partial_pinv,
                                            boxes[partial_idx])
            deficient = np.linalg.matrix_rank(design) < 6
            fit[partial_idx[deficient]] = False

        c10 = coeffs[:, 1]
        c01 = coeffs[:, 2]
        c11 = coeffs[:, 3]
        c20 = coeffs[:, 4]
        c02 = coeffs[:, 5]
        det = 4.0 * c20 * c02 - c11 * c11
        fit &= ~((det <= 0) | (c20 > 0))
        # Ignore RuntimeWarning from the sources without a fit
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            # Maximum in relative coords, then convert to cutout coords
            xm_rel = (c01 * c11 - 2.0 * c02 * c10) / det
            ym_rel = (c10 * c11 - 2.0 * c20 * c01) / det
            xm = xm_rel + xidx0
            ym = ym_rel + yidx0
            fit &= ((xm > 0.0) & (xm < (nx - 1.0))
                    & (ym > 0.0) & (ym < (ny - 1.0)))
            results[fit, 0] = xm[fit]
            results[fit, 1] = ym[fit]

            if compute_err:
                # Propagate the pixel variances through the quadratic
                # peak solution. The fit coefficients are linear in the
                # pixel values (``c = pinv @ pixels``) and the peak
                # position is a rational function of the coefficients,
                # so the position variances follow from the delta
                # method. Masked pixels are not in the fit, so they do
                # not contribute variance.
                zeros = np.zeros(n_src)
                grad_x = np.column_stack(
                    [zeros,
                     -2.0 * c02 / det,
                     c11 / det,
                     (c01 + 2.0 * c11 * xm_rel) / det,
                     -4.0 * c02 * xm_rel / det,
                     (-2.0 * c10 - 4.0 * c20 * xm_rel) / det])
                grad_y = np.column_stack(
                    [zeros,
                     c11 / det,
                     -2.0 * c20 / det,
                     (c10 + 2.0 * c11 * ym_rel) / det,
                     (-2.0 * c01 - 4.0 * c02 * ym_rel) / det,
                     -4.0 * c20 * ym_rel / det])
                u_x = np.einsum('ni,ij->nj', grad_x, pinv)
                u_y = np.einsum('ni,ij->nj', grad_y, pinv)
                if partial_idx.size > 0:
                    u_x[partial_idx] = np.einsum(
                        'ni,nij->nj', grad_x[partial_idx], partial_pinv)
                    u_y[partial_idx] = np.einsum(
                        'ni,nij->nj', grad_y[partial_idx], partial_pinv)
                results[fit, 2] = np.sum(u_x**2 * box_var, axis=1)[fit]
                results[fit, 3] = np.sum(u_y**2 * box_var, axis=1)[fit]
                results[fit, 4] = np.sum(u_x * u_y * box_var, axis=1)[fit]

        # Use the segment barycenter if there is no fit result, either
        # because the fit failed or because the peak pixel is at the
        # edge of the cutout. Fallback sources use the isophotal
        # centroid, so also use the isophotal centroid error covariance.
        nan_mask = (np.isnan(results[:, 0]) | np.isnan(results[:, 1]))
        if np.any(nan_mask):
            cutout_centroid = self._array('cutout_centroid')
            results[nan_mask, 0:2] = cutout_centroid[nan_mask]
            iso_cov = self._array('centroid_err_covariance')
            results[nan_mask, 2] = iso_cov[nan_mask, 0, 0]
            results[nan_mask, 3] = iso_cov[nan_mask, 1, 1]
            results[nan_mask, 4] = iso_cov[nan_mask, 0, 1]

        results[:, 5] = ~fit
        return results

    @cached_property
    @use_detcat
    def cutout_centroid_quad(self):
        """
        The ``(x, y)`` centroid coordinate, relative to the cutout data,
        calculated by fitting a 2D quadratic polynomial to the 3x3 pixel
        box centered on the peak pixel of the source segment.

        Notes
        -----
        The fit follows `~photutils.centroids.centroid_quadratic` with
        ``fit_boxsize=3``, applied to the bounding-box cutout of the
        source. Pixels in the cutout that are outside the source
        segment, masked, or nonfinite are set to zero before the peak
        is located. Pixels of the 3x3 box that are masked (by the input
        ``mask``) or that have a nonfinite ``data`` value are left out
        of the fit. The other pixels of the box enter the fit with their
        ``data`` values, including pixels that are outside the source
        segment or that belong to a neighboring source.

        The isophotal centroid (`cutout_centroid`) is returned instead
        (NaN where the isophotal centroid is NaN) in these cases:

        * the bounding box of the source is smaller than 3 pixels along
          either axis

        * the peak pixel is at the edge of the bounding-box cutout (no
          fit is made)

        * the pixels left in the fit do not determine the quadratic
          polynomial, which requires at least 6 pixels that are not all
          in two rows or two columns of the box

        * the quadratic fit does not have a maximum

        * the quadratic fit maximum falls on or outside the outermost
          pixel centers of the bounding-box cutout

        * there are no unmasked pixels within the source segment

        In contrast, `~photutils.centroids.centroid_quadratic` emits a
        warning and returns the position of the maximum pixel when that
        pixel is at the edge of the data.

        The fit is always made on the unconvolved ``data``, even when
        ``convolved_data`` was input. The centroid of a source that is
        not centered on a pixel is biased, and the centroid is sensitive
        to the noise of the few pixels in the fit (see
        `~photutils.centroids.centroid_quadratic`). For the best
        precision on isolated sources, use the windowed centroid
        (`centroid_win`).

        Because the fit uses only the 3x3 box around the peak, the
        quadratic centroid is less affected by a close neighbor than
        the windowed centroid, so it can be the better choice for
        blended sources. Smoothing the data would spread the light of
        the neighbor into the fitting box and remove most of this
        advantage.
        """
        return self._centroid_quad_results[:, 0:2].copy()

    @cached_property
    @use_detcat
    def centroid_quad(self):
        """
        The ``(x, y)`` centroid coordinate, calculated by fitting a 2D
        quadratic polynomial to the 3x3 pixel box centered on the peak
        pixel of the source segment.

        Notes
        -----
        The fit follows `~photutils.centroids.centroid_quadratic` with
        ``fit_boxsize=3``, applied to the bounding-box cutout of the
        source. Pixels in the cutout that are outside the source
        segment, masked, or nonfinite are set to zero before the peak
        is located. Pixels of the 3x3 box that are masked (by the input
        ``mask``) or that have a nonfinite ``data`` value are left out
        of the fit. The other pixels of the box enter the fit with their
        ``data`` values, including pixels that are outside the source
        segment or that belong to a neighboring source.

        The isophotal `centroid` is returned instead (NaN where the
        isophotal centroid is NaN) in these cases:

        * the bounding box of the source is smaller than 3 pixels along
          either axis

        * the peak pixel is at the edge of the bounding-box cutout (no
          fit is made)

        * the pixels left in the fit do not determine the quadratic
          polynomial, which requires at least 6 pixels that are not all
          in two rows or two columns of the box

        * the quadratic fit does not have a maximum

        * the quadratic fit maximum falls on or outside the outermost
          pixel centers of the bounding-box cutout

        * there are no unmasked pixels within the source segment

        In contrast, `~photutils.centroids.centroid_quadratic` emits a
        warning and returns the position of the maximum pixel when that
        pixel is at the edge of the data.

        The `centroid_quad_fallback` property is `True` for sources
        without a quadratic-fit centroid.

        The fit is always made on the unconvolved ``data``, even when
        ``convolved_data`` was input. The centroid of a source that is
        not centered on a pixel is biased, and the centroid is sensitive
        to the noise of the few pixels in the fit (see
        `~photutils.centroids.centroid_quadratic`). For the best
        precision on isolated sources, use the windowed centroid
        (`centroid_win`).

        Because the fit uses only the 3x3 box around the peak, the
        quadratic centroid is less affected by a close neighbor than
        the windowed centroid, so it can be the better choice for
        blended sources. Smoothing the data would spread the light of
        the neighbor into the fitting box and remove most of this
        advantage.
        """
        origin = np.transpose((self.bbox_xmin, self.bbox_ymin))
        return self.cutout_centroid_quad + origin

    @cached_property
    @use_detcat
    def centroid_quad_fallback(self):
        """
        A boolean array that is `True` where the quadratic centroid
        (`centroid_quad`) is not the maximum of a quadratic fit.

        This is the case where the isophotal `centroid` is returned
        instead (e.g., the peak pixel is at the edge of the bounding-box
        cutout or the fit failed) or where the centroid is NaN. See
        `centroid_quad` for details.
        """
        return self._centroid_quad_results[:, 5].astype(bool)

    @cached_property
    @use_detcat
    def x_centroid_quad(self):
        """
        The ``x`` coordinate of the centroid (`centroid_quad`),
        calculated by fitting a 2D quadratic polynomial to the 3x3 pixel
        box centered on the peak pixel of the source segment.
        """
        return self._array('centroid_quad')[:, 0]

    @cached_property
    @use_detcat
    def y_centroid_quad(self):
        """
        The ``y`` coordinate of the centroid (`centroid_quad`),
        calculated by fitting a 2D quadratic polynomial to the 3x3 pixel
        box centered on the peak pixel of the source segment.
        """
        return self._array('centroid_quad')[:, 1]

    @cached_property
    @use_detcat
    def centroid_quad_err(self):
        """
        The ``(x, y)`` 1-sigma errors on the quadratic centroid
        (`centroid_quad`) position.

        The errors are computed by propagating the input ``error`` array
        through the least-squares quadratic fit and its peak solution
        using the delta method. If ``error`` was not input, then the
        errors are NaN.

        If a ``detection_catalog`` was input, then the errors are those
        of the detection catalog, computed from its ``error`` array.

        Sources where the quadratic centroid fell back to the
        isophotal `centroid` have the isophotal centroid errors (see
        `centroid_err`). These are the statistical errors of the
        isophotal centroid only. They do not include its offset from
        the true position, which can be much larger for a source that
        is truncated by the image edge or by a mask. Use
        `centroid_quad_fallback` to identify these sources.

        The delta method linearizes the peak solution at the fitted
        coefficients, whose curvature terms are noisy for faint peaks.
        """
        results = self._centroid_quad_results
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.sqrt(results[:, 2:4])

    @cached_property
    @use_detcat
    def centroid_quad_err_covariance(self):
        """
        The ``(2, 2)`` pixel error covariance matrix of the quadratic
        centroid (`centroid_quad`) position, ``[[var_x, cov_xy],
        [cov_xy, var_y]]``, in units of pixels squared.

        See `centroid_quad_err` for the propagation details. The
        diagonal elements are the squares of `x_centroid_quad_err` and
        `y_centroid_quad_err`. Sources where the quadratic centroid fell
        back to the isophotal `centroid` hold the isophotal covariance
        (see `centroid_err_covariance`). The matrix is NaN where the
        errors are unavailable.
        """
        results = self._centroid_quad_results
        cov = np.empty((len(results), 2, 2))
        cov[:, 0, 0] = results[:, 2]
        cov[:, 1, 1] = results[:, 3]
        cov[:, 0, 1] = results[:, 4]
        cov[:, 1, 0] = results[:, 4]
        return cov

    @cached_property
    @use_detcat
    def centroid_quad_err_covariance_xy(self):
        """
        The covariance between the ``x`` and ``y`` errors of the
        quadratic centroid (`centroid_quad`) position, in units of
        pixels squared.

        This is the off-diagonal element of
        `centroid_quad_err_covariance`. If ``error`` was not input,
        then the values are NaN.
        """
        return self._array('centroid_quad_err_covariance')[:, 0, 1]

    @cached_property
    @use_detcat
    def x_centroid_quad_err(self):
        """
        The 1-sigma error on the ``x`` coordinate of the quadratic
        centroid (`centroid_quad`).

        See `centroid_quad_err` for details. If ``error`` was not input,
        then the errors are NaN.
        """
        return self._array('centroid_quad_err')[:, 0]

    @cached_property
    @use_detcat
    def y_centroid_quad_err(self):
        """
        The 1-sigma error on the ``y`` coordinate of the quadratic
        centroid (`centroid_quad`).

        See `centroid_quad_err` for details. If ``error`` was not input,
        then the errors are NaN.
        """
        return self._array('centroid_quad_err')[:, 1]

    @cached_property
    @use_detcat
    def sky_centroid(self):
        """
        The sky coordinate of the `centroid` within the source segment,
        returned as a `~astropy.coordinates.SkyCoord` object.

        The output coordinate frame is the same as the input ``wcs``.

        `None` if ``wcs`` is not input.
        """
        if self.wcs is None:
            return self._null_objects
        return self.wcs.pixel_to_world(self.x_centroid, self.y_centroid)

    @cached_property
    @use_detcat
    def sky_centroid_err(self):
        """
        The 1-sigma errors on the `sky_centroid` position as a ``(lon,
        lat)`` `~astropy.units.Quantity` in arcsec.

        The pixel error covariance of the `centroid` is transported to
        the local tangent plane with the WCS Jacobian evaluated at each
        source position. The first column is the error along the
        longitude direction of the celestial frame of the ``wcs``, as a
        great-circle angle (i.e., including the cos(lat) factor), and
        the second column is the error along its latitude direction. For
        an equatorial frame (e.g., ICRS), these are the Right Ascension
        and Declination directions.

        `None` if ``wcs`` is not input. NaN where the pixel errors are
        unavailable (e.g., no ``error`` input) or where the centroid is
        outside the bounding box of a ``gwcs`` WCS.
        """
        if self.wcs is None:
            return self._null_objects
        cov = self._array('sky_centroid_err_covariance')
        return np.sqrt(np.stack((cov[:, 0, 0], cov[:, 1, 1]), axis=1))

    @cached_property
    @use_detcat
    def sky_centroid_lon_err(self):
        """
        The 1-sigma error on the `sky_centroid` position along the
        longitude direction of the celestial frame of the ``wcs``, as a
        great-circle angle in arcsec (i.e., including the cos(lat)
        factor).

        For an equatorial frame (e.g., ICRS), this is the error along
        the Right Ascension direction.

        `None` if ``wcs`` is not input.
        """
        if self.wcs is None:
            return self._null_objects
        return self._array('sky_centroid_err')[:, 0]

    @cached_property
    @use_detcat
    def sky_centroid_lat_err(self):
        """
        The 1-sigma error on the `sky_centroid` position along the
        latitude direction of the celestial frame of the ``wcs``, in
        arcsec.

        For an equatorial frame (e.g., ICRS), this is the error along
        the Declination direction.

        `None` if ``wcs`` is not input.
        """
        if self.wcs is None:
            return self._null_objects
        return self._array('sky_centroid_err')[:, 1]

    @cached_property
    @use_detcat
    def sky_centroid_err_covariance(self):
        """
        The ``(2, 2)`` error covariance matrix of the `sky_centroid`
        position in the local tangent plane, in units of arcsec squared.

        The rows and columns are ordered ``(lon, lat)``, the longitude
        and latitude directions of the celestial frame of the ``wcs``
        (e.g., Right Ascension and Declination for an equatorial frame).
        The pixel `centroid_err_covariance` is transported to the local
        tangent plane with the WCS Jacobian evaluated at each source
        position. The diagonal elements are the squares of
        `sky_centroid_lon_err` and `sky_centroid_lat_err`.

        `None` if ``wcs`` is not input. NaN where the pixel errors are
        unavailable (e.g., no ``error`` input) or where the centroid is
        outside the bounding box of a ``gwcs`` WCS.
        """
        if self.wcs is None:
            return self._null_objects
        pix_cov = self._array('centroid_err_covariance')
        return self._sky_covariance(pix_cov, self._array('centroid'))

    @cached_property
    @use_detcat
    def sky_centroid_err_covariance_lon_lat(self):
        """
        The covariance between the longitude and latitude errors of the
        `sky_centroid` position, in units of arcsec squared.

        This is the off-diagonal element of
        `sky_centroid_err_covariance`. The longitude and latitude
        are those of the celestial frame of the ``wcs`` (e.g., Right
        Ascension and Declination for an equatorial frame), and the
        longitude error is a great-circle angle (i.e., it includes the
        cos(lat) factor).

        `None` if ``wcs`` is not input. NaN where the pixel errors are
        unavailable (e.g., no ``error`` input) or where the centroid is
        outside the bounding box of a ``gwcs`` WCS.
        """
        if self.wcs is None:
            return self._null_objects
        return self._array('sky_centroid_err_covariance')[:, 0, 1]

    @cached_property
    @use_detcat
    def sky_centroid_icrs(self):
        """
        The sky coordinate in the International Celestial Reference
        System (ICRS) frame of the `centroid` within the source segment,
        returned as a `~astropy.coordinates.SkyCoord` object.

        `None` if ``wcs`` is not input.
        """
        if self.wcs is None:
            return self._null_objects
        return self.sky_centroid.icrs

    @cached_property
    @use_detcat
    def sky_centroid_win(self):
        """
        The sky coordinate of the "windowed" centroid (`centroid_win`)
        within the source segment, returned as a
        `~astropy.coordinates.SkyCoord` object.

        The output coordinate frame is the same as the input ``wcs``.

        `None` if ``wcs`` is not input.
        """
        if self.wcs is None:
            return self._null_objects
        return self.wcs.pixel_to_world(self.x_centroid_win,
                                       self.y_centroid_win)

    @cached_property
    @use_detcat
    def sky_centroid_win_err(self):
        """
        The 1-sigma errors on the `sky_centroid_win` position as a
        ``(lon, lat)`` `~astropy.units.Quantity` in arcsec.

        The pixel error covariance of the `centroid_win` is transported
        to the local tangent plane with the WCS Jacobian evaluated at
        each source position. The first column is the error along the
        longitude direction of the celestial frame of the ``wcs``, as a
        great-circle angle (i.e., including the cos(lat) factor), and
        the second column is the error along its latitude direction. For
        an equatorial frame (e.g., ICRS), these are the Right Ascension
        and Declination directions. Fallback sources use the isophotal
        centroid error covariance.

        `None` if ``wcs`` is not input. NaN where the pixel errors are
        unavailable (e.g., no ``error`` input) or where the centroid is
        outside the bounding box of a ``gwcs`` WCS.
        """
        if self.wcs is None:
            return self._null_objects
        cov = self._array('sky_centroid_win_err_covariance')
        return np.sqrt(np.stack((cov[:, 0, 0], cov[:, 1, 1]), axis=1))

    @cached_property
    @use_detcat
    def sky_centroid_win_lon_err(self):
        """
        The 1-sigma error on the `sky_centroid_win` position along the
        longitude direction of the celestial frame of the ``wcs``, as a
        great-circle angle in arcsec (i.e., including the cos(lat)
        factor).

        For an equatorial frame (e.g., ICRS), this is the error along
        the Right Ascension direction.

        `None` if ``wcs`` is not input.
        """
        if self.wcs is None:
            return self._null_objects
        return self._array('sky_centroid_win_err')[:, 0]

    @cached_property
    @use_detcat
    def sky_centroid_win_lat_err(self):
        """
        The 1-sigma error on the `sky_centroid_win` position along the
        latitude direction of the celestial frame of the ``wcs``, in
        arcsec.

        For an equatorial frame (e.g., ICRS), this is the error along
        the Declination direction.

        `None` if ``wcs`` is not input.
        """
        if self.wcs is None:
            return self._null_objects
        return self._array('sky_centroid_win_err')[:, 1]

    @cached_property
    @use_detcat
    def sky_centroid_win_err_covariance(self):
        """
        The ``(2, 2)`` error covariance matrix of the `sky_centroid_win`
        position in the local tangent plane, in units of arcsec squared.

        The rows and columns are ordered ``(lon, lat)``, the longitude
        and latitude directions of the celestial frame of the ``wcs``
        (e.g., Right Ascension and Declination for an equatorial frame).
        The pixel `centroid_win_err_covariance` is transported to the
        local tangent plane with the WCS Jacobian evaluated at each
        source position. The diagonal elements are the squares of
        `sky_centroid_win_lon_err` and `sky_centroid_win_lat_err`.

        `None` if ``wcs`` is not input. NaN where the pixel errors are
        unavailable (e.g., no ``error`` input) or where the centroid is
        outside the bounding box of a ``gwcs`` WCS.
        """
        if self.wcs is None:
            return self._null_objects
        pix_cov = self._array('centroid_win_err_covariance')
        return self._sky_covariance(pix_cov, self._array('centroid_win'))

    @cached_property
    @use_detcat
    def sky_centroid_win_err_covariance_lon_lat(self):
        """
        The covariance between the longitude and latitude errors of the
        `sky_centroid_win` position, in units of arcsec squared.

        This is the off-diagonal element of
        `sky_centroid_win_err_covariance`. The longitude and latitude
        are those of the celestial frame of the ``wcs`` (e.g., Right
        Ascension and Declination for an equatorial frame), and the
        longitude error is a great-circle angle (i.e., it includes the
        cos(lat) factor).

        `None` if ``wcs`` is not input. NaN where the pixel errors are
        unavailable (e.g., no ``error`` input) or where the centroid is
        outside the bounding box of a ``gwcs`` WCS.
        """
        if self.wcs is None:
            return self._null_objects
        return self._array('sky_centroid_win_err_covariance')[:, 0, 1]

    @cached_property
    @use_detcat
    def sky_centroid_quad(self):
        """
        The sky coordinate of the centroid (`centroid_quad`), calculated
        by fitting a 2D quadratic polynomial to the 3x3 pixel box
        centered on the peak pixel of the source segment, returned as a
        `~astropy.coordinates.SkyCoord` object.

        The output coordinate frame is the same as the input ``wcs``.

        `None` if ``wcs`` is not input.
        """
        if self.wcs is None:
            return self._null_objects
        return self.wcs.pixel_to_world(self.x_centroid_quad,
                                       self.y_centroid_quad)

    @cached_property
    @use_detcat
    def sky_centroid_quad_err(self):
        """
        The 1-sigma errors on the `sky_centroid_quad` position as a
        ``(lon, lat)`` `~astropy.units.Quantity` in arcsec.

        The pixel error covariance of the `centroid_quad` is transported
        to the local tangent plane with the WCS Jacobian evaluated at
        each source position. The first column is the error along the
        longitude direction of the celestial frame of the ``wcs``, as a
        great-circle angle (i.e., including the cos(lat) factor), and
        the second column is the error along its latitude direction. For
        an equatorial frame (e.g., ICRS), these are the Right Ascension
        and Declination directions. Sources where the quadratic centroid
        fell back to the isophotal `centroid` use the isophotal centroid
        error covariance.

        `None` if ``wcs`` is not input. NaN where the pixel errors are
        unavailable (e.g., no ``error`` input) or where the centroid is
        outside the bounding box of a ``gwcs`` WCS.
        """
        if self.wcs is None:
            return self._null_objects
        cov = self._array('sky_centroid_quad_err_covariance')
        return np.sqrt(np.stack((cov[:, 0, 0], cov[:, 1, 1]), axis=1))

    @cached_property
    @use_detcat
    def sky_centroid_quad_lon_err(self):
        """
        The 1-sigma error on the `sky_centroid_quad` position along the
        longitude direction of the celestial frame of the ``wcs``, as a
        great-circle angle in arcsec (i.e., including the cos(lat)
        factor).

        For an equatorial frame (e.g., ICRS), this is the error along
        the Right Ascension direction.

        `None` if ``wcs`` is not input.
        """
        if self.wcs is None:
            return self._null_objects
        return self._array('sky_centroid_quad_err')[:, 0]

    @cached_property
    @use_detcat
    def sky_centroid_quad_lat_err(self):
        """
        The 1-sigma error on the `sky_centroid_quad` position along the
        latitude direction of the celestial frame of the ``wcs``, in
        arcsec.

        For an equatorial frame (e.g., ICRS), this is the error along
        the Declination direction.

        `None` if ``wcs`` is not input.
        """
        if self.wcs is None:
            return self._null_objects
        return self._array('sky_centroid_quad_err')[:, 1]

    @cached_property
    @use_detcat
    def sky_centroid_quad_err_covariance(self):
        """
        The ``(2, 2)`` error covariance matrix of the
        `sky_centroid_quad` position in the local tangent plane, in
        units of arcsec squared.

        The rows and columns are ordered ``(lon, lat)``, the longitude
        and latitude directions of the celestial frame of the ``wcs``
        (e.g., Right Ascension and Declination for an equatorial frame).
        The pixel `centroid_quad_err_covariance` is transported to the
        local tangent plane with the WCS Jacobian evaluated at each
        source position. The diagonal elements are the squares of
        `sky_centroid_quad_lon_err` and `sky_centroid_quad_lat_err`.

        `None` if ``wcs`` is not input. NaN where the pixel errors are
        unavailable (e.g., no ``error`` input) or where the centroid is
        outside the bounding box of a ``gwcs`` WCS.
        """
        if self.wcs is None:
            return self._null_objects
        pix_cov = self._array('centroid_quad_err_covariance')
        return self._sky_covariance(pix_cov, self._array('centroid_quad'))

    @cached_property
    @use_detcat
    def sky_centroid_quad_err_covariance_lon_lat(self):
        """
        The covariance between the longitude and latitude errors of the
        `sky_centroid_quad` position, in units of arcsec squared.

        This is the off-diagonal element of
        `sky_centroid_quad_err_covariance`. The longitude and latitude
        are those of the celestial frame of the ``wcs`` (e.g., Right
        Ascension and Declination for an equatorial frame), and the
        longitude error is a great-circle angle (i.e., it includes the
        cos(lat) factor).

        `None` if ``wcs`` is not input. NaN where the pixel errors are
        unavailable (e.g., no ``error`` input) or where the centroid is
        outside the bounding box of a ``gwcs`` WCS.
        """
        if self.wcs is None:
            return self._null_objects
        return self._array('sky_centroid_quad_err_covariance')[:, 0, 1]

    @cached_property
    @use_detcat
    def _bbox(self):
        """
        The `~photutils.aperture.BoundingBox` of the minimal rectangular
        region containing the source segment, always as an iterable.
        """
        return [BoundingBox(ixmin=slc[1].start, ixmax=slc[1].stop,
                            iymin=slc[0].start, iymax=slc[0].stop)
                for slc in self._slices]

    @cached_property
    @use_detcat
    def bbox(self):
        """
        The `~photutils.aperture.BoundingBox` of the minimal rectangular
        region containing the source segment.

        Returns a list for multisource catalogs, or a single
        `~photutils.aperture.BoundingBox` for a single-source catalog.
        """
        return self._bbox

    @cached_property
    @use_detcat
    def bbox_xmin(self):
        """
        The minimum ``x`` pixel index within the minimal bounding box
        containing the source segment.
        """
        return np.array([slc[1].start for slc in self._slices])

    @cached_property
    @use_detcat
    def bbox_xmax(self):
        """
        The maximum ``x`` pixel index within the minimal bounding box
        containing the source segment.

        Note that this value is inclusive, unlike numpy slice indices.
        """
        return np.array([slc[1].stop - 1 for slc in self._slices])

    @cached_property
    @use_detcat
    def bbox_ymin(self):
        """
        The minimum ``y`` pixel index within the minimal bounding box
        containing the source segment.
        """
        return np.array([slc[0].start for slc in self._slices])

    @cached_property
    @use_detcat
    def bbox_ymax(self):
        """
        The maximum ``y`` pixel index within the minimal bounding box
        containing the source segment.

        Note that this value is inclusive, unlike numpy slice indices.
        """
        return np.array([slc[0].stop - 1 for slc in self._slices])

    @cached_property
    @use_detcat
    def _bbox_corner_ll(self):
        """
        Lower-left *outside* pixel corner location (not index).
        """
        return np.array([(bbox_.ixmin - 0.5, bbox_.iymin - 0.5)
                         for bbox_ in self._bbox])

    @cached_property
    @use_detcat
    def _bbox_corner_ul(self):
        """
        Upper-left *outside* pixel corner location (not index).
        """
        return np.array([(bbox_.ixmin - 0.5, bbox_.iymax - 0.5)
                         for bbox_ in self._bbox])

    @cached_property
    @use_detcat
    def _bbox_corner_lr(self):
        """
        Lower-right *outside* pixel corner location (not index).
        """
        return np.array([(bbox_.ixmax - 0.5, bbox_.iymin - 0.5)
                         for bbox_ in self._bbox])

    @cached_property
    @use_detcat
    def _bbox_corner_ur(self):
        """
        Upper-right *outside* pixel corner location (not index).
        """
        return np.array([(bbox_.ixmax - 0.5, bbox_.iymax - 0.5)
                         for bbox_ in self._bbox])

    @cached_property
    @use_detcat
    def sky_bbox_ll(self):
        """
        The sky coordinates of the lower-left corner vertex of the
        minimal bounding box of the source segment, returned as a
        `~astropy.coordinates.SkyCoord` object.

        The bounding box encloses all the source segment pixels in their
        entirety, thus the vertices are at the pixel *corners*, not
        their centers.

        `None` if ``wcs`` is not input.
        """
        if self.wcs is None:
            return self._null_objects
        return self.wcs.pixel_to_world(*np.transpose(self._bbox_corner_ll))

    @cached_property
    @use_detcat
    def sky_bbox_ul(self):
        """
        The sky coordinates of the upper-left corner vertex of the
        minimal bounding box of the source segment, returned as a
        `~astropy.coordinates.SkyCoord` object.

        The bounding box encloses all the source segment pixels in their
        entirety, thus the vertices are at the pixel *corners*, not
        their centers.

        `None` if ``wcs`` is not input.
        """
        if self.wcs is None:
            return self._null_objects
        return self.wcs.pixel_to_world(*np.transpose(self._bbox_corner_ul))

    @cached_property
    @use_detcat
    def sky_bbox_lr(self):
        """
        The sky coordinates of the lower-right corner vertex of the
        minimal bounding box of the source segment, returned as a
        `~astropy.coordinates.SkyCoord` object.

        The bounding box encloses all the source segment pixels in their
        entirety, thus the vertices are at the pixel *corners*, not
        their centers.

        `None` if ``wcs`` is not input.
        """
        if self.wcs is None:
            return self._null_objects
        return self.wcs.pixel_to_world(*np.transpose(self._bbox_corner_lr))

    @cached_property
    @use_detcat
    def sky_bbox_ur(self):
        """
        The sky coordinates of the upper-right corner vertex of the
        minimal bounding box of the source segment, returned as a
        `~astropy.coordinates.SkyCoord` object.

        The bounding box encloses all the source segment pixels in their
        entirety, thus the vertices are at the pixel *corners*, not
        their centers.

        `None` if ``wcs`` is not input.
        """
        if self.wcs is None:
            return self._null_objects
        return self.wcs.pixel_to_world(*np.transpose(self._bbox_corner_ur))

    @cached_property
    def min_value(self):
        """
        The minimum value of the unmasked ``data`` pixels within the
        source segment.

        The local background, if computed (``local_bkg_width`` > 0), is
        subtracted. The value is NaN for a completely masked source.
        """
        values = self._data_values.reduce(np.minimum)
        values -= self._local_background
        if self._data_unit is not None:
            values <<= self._data_unit
        return values

    @cached_property
    def max_value(self):
        """
        The maximum value of the unmasked ``data`` pixels within the
        source segment.

        The local background, if computed (``local_bkg_width`` > 0), is
        subtracted. The value is NaN for a completely masked source.
        """
        values = self._data_values.reduce(np.maximum)
        values -= self._local_background
        if self._data_unit is not None:
            values <<= self._data_unit
        return values

    @cached_property
    def _cutout_minmax_index(self):
        """
        The cutout-frame ``(y_min, x_min, y_max, x_max)`` positions of
        the first minimum and first maximum unmasked ``data`` value of
        each source, as an ``(n_labels, 4)`` intp array with -1 for a
        completely masked source (see ``batch_minmax_index``).
        """
        arrays = self._get_batch_arrays()
        return self._threaded_batch(
            batch_minmax_index, self._batch_bbox_args(),
            values=arrays['data'], mask=arrays['mask'],
            segm=arrays['segm'])

    def _extreme_value_index(self, columns, *, origin):
        """
        Return the ``(y, x)`` positions of an extreme ``data`` value of
        each source from ``_cutout_minmax_index``.

        Parameters
        ----------
        columns : slice
            The two columns of ``_cutout_minmax_index`` to return.

        origin : bool
            Whether to add the bounding-box origin, giving positions in
            the full data array instead of the cutout frame.

        Returns
        -------
        result : 2D `~numpy.ndarray`
            The ``(n_labels, 2)`` positions, as integers, or as floats
            with NaN rows for completely masked sources if there are
            any.
        """
        # Private cached arrays keep their leading source axis for
        # scalar catalogs, so they are read directly (not via _array)
        index = self._cutout_minmax_index[:, columns]
        if origin:
            index = index + self._batch_bboxes[:, [0, 2]]
        all_masked = self._all_masked
        if np.any(all_masked):
            index = index.astype(float)
            index[all_masked] = np.nan
        return index

    @cached_property
    def cutout_min_value_index(self):
        """
        The ``(y, x)`` coordinate, relative to the cutout data, of the
        minimum pixel value of the ``data`` within the source segment.

        If there are multiple occurrences of the minimum value, only the
        first occurrence is returned.

        The coordinates are integers. If any source in the catalog is
        completely masked, then the coordinates are returned as floats
        and are ``np.nan`` for that source. The coordinates of a sliced
        catalog are also floats if the property was computed for such a
        catalog before it was sliced.
        """
        return self._extreme_value_index(slice(0, 2), origin=False)

    @cached_property
    def cutout_max_value_index(self):
        """
        The ``(y, x)`` coordinate, relative to the cutout data, of the
        maximum pixel value of the ``data`` within the source segment.

        If there are multiple occurrences of the maximum value, only the
        first occurrence is returned.

        The coordinates are integers. If any source in the catalog is
        completely masked, then the coordinates are returned as floats
        and are ``np.nan`` for that source. The coordinates of a sliced
        catalog are also floats if the property was computed for such a
        catalog before it was sliced.
        """
        return self._extreme_value_index(slice(2, 4), origin=False)

    @cached_property
    def min_value_index(self):
        """
        The ``(y, x)`` coordinate of the minimum pixel value of the
        ``data`` within the source segment.

        If there are multiple occurrences of the minimum value, only the
        first occurrence is returned.

        The coordinates are integers. If any source in the catalog is
        completely masked, then the coordinates are returned as floats
        and are ``np.nan`` for that source. The coordinates of a sliced
        catalog are also floats if the property was computed for such a
        catalog before it was sliced.
        """
        return self._extreme_value_index(slice(0, 2), origin=True)

    @cached_property
    def max_value_index(self):
        """
        The ``(y, x)`` coordinate of the maximum pixel value of the
        ``data`` within the source segment.

        If there are multiple occurrences of the maximum value, only the
        first occurrence is returned.

        The coordinates are integers. If any source in the catalog is
        completely masked, then the coordinates are returned as floats
        and are ``np.nan`` for that source. The coordinates of a sliced
        catalog are also floats if the property was computed for such a
        catalog before it was sliced.
        """
        return self._extreme_value_index(slice(2, 4), origin=True)

    @cached_property
    def min_value_xindex(self):
        """
        The ``x`` coordinate of the minimum pixel value of the ``data``
        within the source segment.

        If there are multiple occurrences of the minimum value, only the
        first occurrence is returned.

        The coordinates are integers. If any source in the catalog is
        completely masked, then the coordinates are returned as floats
        and are ``np.nan`` for that source. The coordinates of a sliced
        catalog are also floats if this property or `min_value_index`
        was computed for such a catalog before it was sliced.
        """
        return self._array('min_value_index')[:, 1]

    @cached_property
    def min_value_yindex(self):
        """
        The ``y`` coordinate of the minimum pixel value of the ``data``
        within the source segment.

        If there are multiple occurrences of the minimum value, only the
        first occurrence is returned.

        The coordinates are integers. If any source in the catalog is
        completely masked, then the coordinates are returned as floats
        and are ``np.nan`` for that source. The coordinates of a sliced
        catalog are also floats if this property or `min_value_index`
        was computed for such a catalog before it was sliced.
        """
        return self._array('min_value_index')[:, 0]

    @cached_property
    def max_value_xindex(self):
        """
        The ``x`` coordinate of the maximum pixel value of the ``data``
        within the source segment.

        If there are multiple occurrences of the maximum value, only the
        first occurrence is returned.

        The coordinates are integers. If any source in the catalog is
        completely masked, then the coordinates are returned as floats
        and are ``np.nan`` for that source. The coordinates of a sliced
        catalog are also floats if this property or `max_value_index`
        was computed for such a catalog before it was sliced.
        """
        return self._array('max_value_index')[:, 1]

    @cached_property
    def max_value_yindex(self):
        """
        The ``y`` coordinate of the maximum pixel value of the ``data``
        within the source segment.

        If there are multiple occurrences of the maximum value, only the
        first occurrence is returned.

        The coordinates are integers. If any source in the catalog is
        completely masked, then the coordinates are returned as floats
        and are ``np.nan`` for that source. The coordinates of a sliced
        catalog are also floats if this property or `max_value_index`
        was computed for such a catalog before it was sliced.
        """
        return self._array('max_value_index')[:, 0]

    @cached_property
    def segment_flux(self):
        r"""
        The sum of the unmasked ``data`` values within the source
        segment.

        .. math::

            F = \sum_{i \in S} I_i

        where :math:`F` is ``segment_flux``, :math:`I_i` is the
        background-subtracted ``data``, and :math:`S` are the unmasked
        pixels in the source segment.

        Nonfinite pixel values (NaN and inf) are excluded
        (automatically masked).

        If ``local_bkg_width`` > 0, the local background times the
        number of unmasked pixels is also subtracted. The flux is NaN
        for a completely masked source. The area of the unmasked pixels
        is `segment_flux_area`.
        """
        values = self._data_values
        source_sum = values.reduce(np.add)
        # Subtract the local background over the number of unmasked
        # pixels actually included in the sum. The "area" property is
        # not used here because it is taken from the detection catalog
        # (if input), whose pixel count can differ when the data masks
        # differ.
        source_sum -= values.counts * self._local_background
        if self._data_unit is not None:
            source_sum <<= self._data_unit
        return source_sum

    @cached_property
    def segment_flux_err(self):
        r"""
        The uncertainty of `segment_flux`, propagated from the input
        ``error`` array.

        ``segment_flux_err`` is the quadrature sum of the total errors
        over the unmasked pixels within the source segment:

        .. math::

            \Delta F = \sqrt{\sum_{i \in S} \sigma_{\mathrm{tot}, i}^2}

        where :math:`\Delta F` is the `segment_flux_err`,
        :math:`\sigma_{\mathrm{tot}, i}` are the pixel-wise total errors
        (``error``), and :math:`S` are the unmasked pixels in the source
        segment.

        Pixel values that are masked in the input ``data``, including
        any nonfinite pixel values (NaN and inf) that are automatically
        masked, are also masked in the error array.

        If ``error`` was not input, then the errors are NaN.
        """
        if self._error is None:
            err = self._null_values
        else:
            err_sq = self._error_values.reduce(np.add, transform=np.square)
            err = np.sqrt(err_sq)

        if self._data_unit is not None:
            err <<= self._data_unit
        return err

    @cached_property
    def segment_flux_area(self):
        """
        The area of the unmasked pixels that are summed in
        `segment_flux`, in units of pixels**2.

        This is the number of pixels within the source segment that
        are not masked in this catalog, either by the input ``mask`` or
        because their ``data`` values are nonfinite (NaN and inf). The
        mean surface brightness of the source is ``segment_flux /
        segment_flux_area``.

        The area is NaN for a completely masked source.

        The area is always measured from the ``data`` and ``mask`` of
        this catalog, even if a ``detection_catalog`` was input. In
        that case, `area` is the unmasked area of the source in the
        detection catalog, which differs where the two catalogs have
        different masked pixels.
        """
        areas = self._data_values.counts.astype(float)
        areas[self._all_masked] = np.nan
        return areas << (u.pix**2)

    @cached_property
    def background_sum(self):
        """
        The sum of ``background`` values within the source segment.

        Pixel values that are masked in the input ``data``, including
        any nonfinite pixel values (NaN and inf) that are automatically
        masked, are also masked in the background array.

        If ``background`` was not input, then the values are NaN.
        """
        if self._background is None:
            bkg_sum = self._null_values
        else:
            bkg_sum = self._background_values.reduce(np.add)

        if self._data_unit is not None:
            bkg_sum <<= self._data_unit
        return bkg_sum

    @cached_property
    def background_mean(self):
        """
        The mean of ``background`` values within the source segment.

        Pixel values that are masked in the input ``data``, including
        any nonfinite pixel values (NaN and inf) that are automatically
        masked, are also masked in the background array.

        If ``background`` was not input, then the values are NaN.
        """
        if self._background is None:
            bkg_mean = self._null_values
        else:
            values = self._background_values
            # The placeholder slot of a completely masked source keeps
            # its (NaN) mean free of a division by zero
            bkg_mean = values.reduce(np.add) / values.sizes

        if self._data_unit is not None:
            bkg_mean <<= self._data_unit
        return bkg_mean

    @cached_property
    def background_centroid(self):
        """
        The value of the per-pixel ``background`` at the position of the
        isophotal (center-of-mass) `centroid`.

        If ``detection_catalog`` is input, then its `centroid` will be
        used.

        The background values at fractional position values are
        determined using bilinear interpolation.

        If ``background`` was not input, then the values are NaN. The
        value is also NaN where the `centroid` is not finite.
        """
        if self._background is None:
            bkg = self._null_values
        else:
            xcen = np.atleast_1d(self.x_centroid)
            ycen = np.atleast_1d(self.y_centroid)
            # scipy >= 2.0 raises an error for nonfinite coordinates
            mask = np.isfinite(xcen) & np.isfinite(ycen)
            bkg = np.full(xcen.shape, np.nan)
            bkg[mask] = map_coordinates(self._background,
                                        (ycen[mask], xcen[mask]),
                                        output=np.float64, order=1,
                                        mode='nearest')

        if self._data_unit is not None:
            bkg <<= self._data_unit
        return bkg

    @cached_property
    @use_detcat
    def segment_area(self):
        """
        The total area of the source segment in units of pixels**2.

        This area is simply the area of the source segment from the
        input ``segmentation_image``. It does not take into account
        any data masking (i.e., a ``mask`` input to `SourceCatalog` or
        invalid ``data`` values).
        """
        segm = self._segmentation_image
        areas = segm.areas[segm.get_indices(np.atleast_1d(self.labels))]
        return np.asarray(areas, dtype=int) << (u.pix**2)

    @cached_property
    @use_detcat
    def area(self):
        """
        The total unmasked area of the source in units of pixels**2.

        Note that the source area may be smaller than its `segment_area`
        if a mask is input to `SourceCatalog` or if the ``data`` within
        the segment contains invalid values (NaN and inf).

        The area is NaN for a completely masked source. If
        ``detection_catalog`` is input, then its area is returned,
        which reflects the mask and ``data`` of the detection catalog.
        Use `segment_flux_area` for the unmasked area in this catalog
        (e.g., to compute the mean surface brightness from
        `segment_flux`).
        """
        return self.segment_flux_area.copy()

    @cached_property
    @use_detcat
    def equivalent_radius(self):
        """
        The radius of a circle with the same `area` as the source
        segment.

        If ``detection_catalog`` is input, then its equivalent radius
        is returned, which reflects the mask and ``data`` of the
        detection catalog.
        """
        return np.sqrt(self.area / np.pi)

    @cached_property
    @use_detcat
    def perimeter(self):
        """
        The perimeter of the source segment, approximated as the total
        length of lines connecting the centers of the border pixels
        defined by a 4-pixel connectivity.

        If any masked pixels make holes within the source segment, then
        the perimeter around the inner hole (e.g., an annulus) will also
        contribute to the total perimeter.

        The perimeter is NaN for a completely masked source. If
        ``detection_catalog`` is input, then its perimeter is returned,
        which reflects the mask and ``data`` of the detection
        catalog.

        References
        ----------
        .. [1] K. Benkrid, D. Crookes, and A. Benkrid. "Design and FPGA
               Implementation of a Perimeter Estimator". Proceedings of
               the Irish Machine Vision and Image Processing Conference,
               pp. 51-57 (2000).
        """
        size = 34
        weights = np.zeros(size, dtype=float)
        weights[[5, 7, 15, 17, 25, 27]] = 1.0
        weights[[21, 33]] = np.sqrt(2.0)
        weights[[13, 23]] = (1 + np.sqrt(2.0)) / 2.0

        # Histogram of the convolved border-pixel patterns of each
        # source (see batch_perimeter). The weights are applied with
        # einsum so the per-source arithmetic is independent of the
        # number of sources.
        arrays = self._get_batch_arrays()
        hist = self._threaded_batch(
            batch_perimeter, self._batch_bbox_args(),
            mask=arrays['mask'], segm=arrays['segm'])
        perimeter = np.einsum('nk,k->n', hist.astype(float), weights)
        perimeter[self._all_masked] = np.nan
        return np.array(perimeter) * u.pix

    @property
    @deprecated('3.1', until='4.0', obj_type='attribute')
    def inertia_tensor(self):
        """
        The inertia tensor of the source for the rotation around its
        center of mass.

        .. deprecated:: 3.1
            The inertia tensor carries no information beyond the
            `covariance` matrix. Use the `covariance` matrix and the
            shape properties that are derived from it instead.

        The rows and columns of the ``(2, 2)`` tensor are ordered ``(y,
        x)``, the reverse of the `covariance` matrix. The diagonal
        elements are the moments of inertia about the y- and x-axes and
        the off-diagonal elements are the negative of the product of
        inertia. The tensor is not normalized by the total flux.
        """
        moments = self._array('moments_central')
        return inertia_tensor_from_moments(moments) * u.pix**2

    @cached_property
    def _singular_covariance_mask(self):
        """
        A boolean mask with a leading source axis that is `True` for
        sources whose raw covariance matrix is singular or nearly
        singular.

        A source is flagged when its minor-axis variance (the smaller
        eigenvalue of its raw, unregularized covariance matrix) is less
        than ``PIXEL_VARIANCE`` (``1 / 12``), the variance of a uniform
        distribution across a single pixel. This includes point-like
        sources and thin sources that are unresolved along only one
        axis. Sources with a NaN covariance are not flagged.

        These sources get the ``'singular_covariance'`` flag,
        and they are exactly the ones whose covariance is
        regularized. A source whose covariance is not positive
        semidefinite is not flagged here. Its covariance is NaN
        and it gets the ``'undefined_shape'`` flag instead.
        The flag matches the equivalent aperture flag (see
        `~photutils.aperture.decode_aperture_flags`).
        """
        return is_singular_covariance(self._raw_covariance,
                                      determinant=self._raw_covariance_det)

    @cached_property
    def _raw_covariance_det(self):
        """
        The determinant of the raw ``(N, 2, 2)`` covariance matrix.

        It is computed once and shared by `_covariance`,
        `_singular_covariance_mask`, and the invalid-covariance test in
        `flags`.
        """
        return covariance_determinant(self._raw_covariance)

    @cached_property
    def _raw_covariance(self):
        """
        The raw ``(N, 2, 2)`` covariance matrix of the 2D Gaussian
        function that has the same normalized second-order moments as
        the source, before any regularization.

        This unregularized matrix is shared by `_covariance` (which
        regularizes a copy), by ``_singular_covariance_mask`` (which
        tests it for singularity), and by the invalid-covariance test
        in `flags`. Callers that modify the matrix in place must
        operate on a copy so the cached value is not corrupted.
        """
        return covariance_from_moments(self._array('moments_central'))

    @cached_property
    @use_detcat
    def _covariance(self):
        """
        The covariance matrix of the 2D Gaussian function that has the
        same second-order moments as the source, always as an iterable.
        """
        return regularize_covariance(
            self._raw_covariance, determinant=self._raw_covariance_det)

    @cached_property
    @use_detcat
    def covariance(self):
        """
        The covariance matrix of the 2D Gaussian function that has the
        same second-order moments as the source.

        The variance along each principal axis is at least ``1/12``
        pixel**2 (to within floating-point rounding), the variance of a
        uniform distribution across a single pixel. For a source that
        is unresolved along an axis (e.g., a point-like or a very thin
        source), the variance along that axis is raised to ``1/12``
        while the orientation and the variance along a resolved axis
        are unchanged. A source that is unresolved along both axes is
        isotropic, with an orientation of zero. The covariance is NaN if
        the net flux of the source is not positive (e.g., a completely
        masked source or a source with no positive data values) or if
        the second-order moments are not positive semidefinite.
        """
        return self._covariance * (u.pix**2)

    @cached_property
    @use_detcat
    def covariance_eigvals(self):
        """
        The two eigenvalues of the `covariance` matrix in decreasing
        order.
        """
        return eigvals_from_covariance(self._covariance) * u.pix**2

    @cached_property
    @use_detcat
    def semimajor_axis(self):
        """
        The 1-sigma standard deviation along the semimajor axis of the
        2D Gaussian function that has the same second-order central
        moments as the source.
        """
        eigvals = self._array('covariance_eigvals')
        return np.sqrt(eigvals[:, 0])

    @cached_property
    @use_detcat
    def semiminor_axis(self):
        """
        The 1-sigma standard deviation along the semiminor axis of the
        2D Gaussian function that has the same second-order central
        moments as the source.
        """
        eigvals = self._array('covariance_eigvals')
        return np.sqrt(eigvals[:, 1])

    @cached_property
    @use_detcat
    def fwhm(self):
        r"""
        The circularized full width at half maximum (FWHM) of the 2D
        Gaussian function that has the same second-order central moments
        as the source.

        .. math::

           \mathrm{FWHM} & = 2 \sqrt{2 \ln(2)} \sqrt{0.5 (a^2 + b^2)}
           \\
                         & = 2 \sqrt{\ln(2) \ (a^2 + b^2)}

        where :math:`a` and :math:`b` are the 1-sigma lengths of the
        semimajor (`semimajor_axis`) and semiminor (`semiminor_axis`)
        axes, respectively. The FWHM is circularized with the quadratic
        mean of the two axes, not with their geometric mean, ``sqrt(a *
        b)``, which gives the circle with the same area as the ellipse.
        For an elongated source, it is therefore larger than the
        equal-area FWHM.

        This is the width of the source at half its peak value only for
        a Gaussian source whose segment contains nearly all of its
        light. The moments are computed from the pixels in the source
        segment, so the value depends on the detection threshold and
        the signal-to-noise ratio. The extended wings of a star-like
        profile increase it, and truncation at the segment edge
        decreases it. For example, it is larger than the true FWHM by
        a factor of about 1.6 for an untruncated Moffat profile with a
        beta of 3, and it is smaller by about 12% for a Gaussian source
        whose segment is cut at 10% of its peak value. To measure the
        FWHM of star-like sources, fit a PSF model to their cores
        instead, for example with `~photutils.psf.fit_fwhm`.
        """
        return 2.0 * np.sqrt(np.log(2.0) * (self.semimajor_axis**2
                                            + self.semiminor_axis**2))

    @cached_property
    @use_detcat
    def orientation(self):
        """
        The angle between the x-axis and the major axis of the 2D
        Gaussian function that has the same second-order moments as the
        source.

        The angle increases in the counterclockwise direction and is
        in the range (-90, 90] degrees.
        """
        return orientation_from_covariance(self._covariance) * u.deg

    @cached_property
    @use_detcat
    def sky_orientation(self):
        """
        The position angle on the sky of the major axis of the 2D
        Gaussian function that has the same second-order moments as the
        source.

        The pixel `covariance` matrix is transported to the local
        tangent plane with the WCS Jacobian evaluated at each source
        `centroid`, which accounts for the WCS rotation, parity, and
        any local distortion. The position angle is measured from
        North toward East (i.e., counterclockwise on the sky) in the
        celestial frame of the input ``wcs`` and is in the range (-90,
        90] degrees.

        `None` if ``wcs`` is not input. NaN where the `centroid` is
        outside the bounding box of a ``gwcs`` WCS.
        """
        if self.wcs is None:
            return self._null_objects
        sky_cov = pixel_to_sky_covariance(self.wcs, self._covariance,
                                          self._array('centroid'))
        return sky_orientation_from_covariance(sky_cov) * u.deg

    @cached_property
    @use_detcat
    def eccentricity(self):
        r"""
        The eccentricity of the 2D Gaussian function that has the same
        second-order moments as the source.

        The eccentricity is the fraction of the distance along the
        semimajor axis at which the focus lies.

        .. math::

            e = \sqrt{1 - \frac{b^2}{a^2}}

        where :math:`a` and :math:`b` are the lengths of the semimajor
        and semiminor axes, respectively.

        .. versionchanged:: 3.2
           The eccentricity is a plain `~numpy.ndarray`. It was a
           dimensionless `~astropy.units.Quantity`. The ``value`` and
           ``unit`` attributes and the ``to`` and ``to_value`` methods
           of the array are deprecated and will be removed in version
           4.0.
        """
        semimajor_var, semiminor_var = np.transpose(self.covariance_eigvals)
        ratio = np.sqrt(1.0 - (semiminor_var / semimajor_var))
        return DeprecatedDimensionlessArray(ratio, name='eccentricity',
                                            since='3.2', until='4.0')

    @cached_property
    @use_detcat
    def elongation(self):
        r"""
        The ratio of the lengths of the semimajor and semiminor axes.

        .. math::

            \mathrm{elongation} = \frac{a}{b}

        where :math:`a` and :math:`b` are the lengths of the semimajor
        and semiminor axes, respectively.

        .. versionchanged:: 3.2
           The elongation is a plain `~numpy.ndarray`. It was a
           dimensionless `~astropy.units.Quantity`. The ``value`` and
           ``unit`` attributes and the ``to`` and ``to_value`` methods
           of the array are deprecated and will be removed in version
           4.0.
        """
        ratio = self.semimajor_axis / self.semiminor_axis
        return DeprecatedDimensionlessArray(ratio, name='elongation',
                                            since='3.2', until='4.0')

    @cached_property
    @use_detcat
    def ellipticity(self):
        r"""
        1.0 minus the ratio of the lengths of the semiminor and
        semimajor axes.

        .. math::

            \mathrm{ellipticity} = \frac{a - b}{a} = 1 - \frac{b}{a}

        where :math:`a` and :math:`b` are the lengths of the semimajor
        and semiminor axes, respectively.

        .. versionchanged:: 3.2
           The ellipticity is a plain `~numpy.ndarray`. It was a
           dimensionless `~astropy.units.Quantity`. The ``value`` and
           ``unit`` attributes and the ``to`` and ``to_value`` methods
           of the array are deprecated and will be removed in version
           4.0.
        """
        ratio = 1.0 - (self.semiminor_axis / self.semimajor_axis)
        return DeprecatedDimensionlessArray(ratio, name='ellipticity',
                                            since='3.2', until='4.0')

    @cached_property
    @use_detcat
    def covariance_xx(self):
        r"""
        The ``(0, 0)`` element of the `covariance` matrix, representing
        :math:`\sigma_x^2`, in units of pixel**2.
        """
        return self._covariance[:, 0, 0] * u.pix**2

    @cached_property
    @use_detcat
    def covariance_yy(self):
        r"""
        The ``(1, 1)`` element of the `covariance` matrix, representing
        :math:`\sigma_y^2`, in units of pixel**2.
        """
        return self._covariance[:, 1, 1] * u.pix**2

    @cached_property
    @use_detcat
    def covariance_xy(self):
        r"""
        The ``(0, 1)`` and ``(1, 0)`` elements of the `covariance`
        matrix, representing :math:`\sigma_{xy}` (the covariance of
        ``x`` and ``y``), in units of pixel**2.
        """
        return self._covariance[:, 0, 1] * u.pix**2

    @cached_property
    @use_detcat
    def ellipse_cxx(self):
        r"""
        Coefficient for ``x**2`` in the generalized ellipse equation in
        units of pixel**(-2).

        The ellipse is defined as

        .. math::

            cxx (x - \bar{x})^2 + cxy (x - \bar{x}) (y - \bar{y}) +
            cyy (y - \bar{y})^2 = R^2

        where :math:`R` is a parameter which scales the ellipse (in
        units of the axes lengths).

        Generally, the isophotal limit of a source is well represented
        by :math:`R \approx 3`.
        """
        return ((np.cos(self.orientation) / self.semimajor_axis)**2
                + (np.sin(self.orientation) / self.semiminor_axis)**2)

    @cached_property
    @use_detcat
    def ellipse_cyy(self):
        r"""
        Coefficient for ``y**2`` in the generalized ellipse equation in
        units of pixel**(-2).

        The ellipse is defined as

        .. math::

            cxx (x - \bar{x})^2 + cxy (x - \bar{x}) (y - \bar{y}) +
            cyy (y - \bar{y})^2 = R^2

        where :math:`R` is a parameter which scales the ellipse (in
        units of the axes lengths).

        Generally, the isophotal limit of a source is well represented
        by :math:`R \approx 3`.
        """
        return ((np.sin(self.orientation) / self.semimajor_axis)**2
                + (np.cos(self.orientation) / self.semiminor_axis)**2)

    @cached_property
    @use_detcat
    def ellipse_cxy(self):
        r"""
        Coefficient for ``x * y`` in the generalized ellipse equation in
        units of pixel**(-2).

        The ellipse is defined as

        .. math::

            cxx (x - \bar{x})^2 + cxy (x - \bar{x}) (y - \bar{y}) +
            cyy (y - \bar{y})^2 = R^2

        where :math:`R` is a parameter which scales the ellipse (in
        units of the axes lengths).

        Generally, the isophotal limit of a source is well represented
        by :math:`R \approx 3`.
        """
        return (2.0 * np.cos(self.orientation) * np.sin(self.orientation)
                * ((1.0 / self.semimajor_axis**2)
                   - (1.0 / self.semiminor_axis**2)))

    @cached_property
    def gini(self):
        r"""
        The `Gini coefficient
        <https://en.wikipedia.org/wiki/Gini_coefficient>`_ of the
        source.

        The Gini coefficient of the distribution of absolute flux values
        is calculated using the prescription from `Lotz et al. 2004
        <https://ui.adsabs.harvard.edu/abs/2004AJ....128..163L/abstract>`_
        (Eq. 6) as:

        .. math::

            G = \frac{1}{\overline{|x|} \, n \, (n - 1)}
                \sum^{n}_{i} (2i - n - 1) \left | x_i \right |

        where the :math:`n` pixel values :math:`x_i` are sorted in order
        of increasing absolute value and :math:`\overline{|x|}` is the
        mean of their absolute values. If all pixel values are zero, the
        Gini coefficient is zero.

        Negative pixel values are used via their absolute value. Invalid
        values (NaN and inf) in the input are automatically excluded
        from the calculation. If only a single finite pixel remains
        after filtering, the Gini coefficient is 0.0. The Gini
        coefficient is NaN for a completely masked source.

        The Gini coefficient describes the distribution of the pixel
        values, so it is always measured from the ``data`` and ``mask``
        of this catalog, even if a ``detection_catalog`` was input.
        """
        return _batch_gini(self._data_values)

    @cached_property
    def _local_background_apertures(self):
        """
        The `~photutils.aperture.RectangularAnnulus` aperture used to
        estimate the local background.
        """
        if self.local_bkg_width == 0:
            return [None] * self.n_labels

        apertures = []
        for bbox_ in self._bbox:
            xpos = 0.5 * (bbox_.ixmin + bbox_.ixmax - 1)
            ypos = 0.5 * (bbox_.iymin + bbox_.iymax - 1)
            width_in = (bbox_.ixmax - bbox_.ixmin) * _LOCAL_BKG_SCALE
            width_out = width_in + 2 * self.local_bkg_width
            height_in = (bbox_.iymax - bbox_.iymin) * _LOCAL_BKG_SCALE
            height_out = height_in + 2 * self.local_bkg_width
            apertures.append(RectangularAnnulus((xpos, ypos), width_in,
                                                width_out, height_out,
                                                h_in=height_in, theta=0.0))
        return apertures

    @cached_property
    def local_background_aperture(self):
        """
        The `~photutils.aperture.RectangularAnnulus` aperture used to
        estimate the local background.

        `None` if ``local_bkg_width`` is zero.

        Returns a list of apertures for multisource catalogs, or a
        single aperture for a single-source catalog.
        """
        return self._local_background_apertures

    @cached_property
    def _local_background_batch(self):
        """
        The local background kernel output.

        A tuple of the local background value (per pixel) and the
        number of usable annulus pixels of each source. Both are zero
        if ``local_bkg_width`` is zero.
        """
        if self.local_bkg_width == 0:
            return (np.zeros(self.n_labels),
                    np.zeros(self.n_labels, dtype=np.intp))

        arrays = self._get_batch_arrays()
        iymin, iymax, ixmin, ixmax = self._get_batch_bboxes()
        per_source = {'bbox_iymin': iymin, 'bbox_iymax': iymax,
                      'bbox_ixmin': ixmin, 'bbox_ixmax': ixmax}
        return self._threaded_batch(
            batch_local_background, per_source,
            merge=_concatenate_arrays, data=arrays['data'],
            mask=arrays['mask'], segm=arrays['segm'],
            width=self.local_bkg_width, scale=_LOCAL_BKG_SCALE,
            sigma=3.0, maxiters=20, min_pixels=_LOCAL_BKG_MIN_PIXELS)

    @cached_property
    def _local_background(self):
        """
        The local background value (per pixel) of each source (see
        `local_background`).

        This property is always an `~numpy.ndarray` without units.
        """
        local_bkgs = self._local_background_batch[0].copy()
        local_bkgs[self._all_masked] = np.nan
        return local_bkgs

    @cached_property
    def _local_bkg_n_pixels(self):
        """
        The number of usable local background annulus pixels of each
        source.
        """
        return self._local_background_batch[1]

    @cached_property
    def local_background(self):
        """
        The local background value (per pixel) estimated using a
        rectangular annulus aperture around the source.

        Pixels are masked where the input ``mask`` is `True`, where the
        input ``data`` is nonfinite, and within any nonzero pixel
        label in the segmentation image.

        The value is the `~photutils.background.SExtractorBackground`
        estimate of the usable annulus pixel values with a
        ``SigmaClip(sigma=3.0, cenfunc='median', maxiters=20)`` sigma
        clip, matching it to within rounding. It is zero for a source
        with fewer than 10 usable annulus pixels, which sets the
        ``local_bkg_too_few_pixels`` flag (see `flags`). The sources
        are measured concurrently when ``n_threads`` > 1.

        The local background is zero if ``local_bkg_width`` is zero. It
        is NaN for a source that is completely masked (for any
        ``local_bkg_width``).
        """
        bkg = self._local_background
        if self._data_unit is not None:
            bkg <<= self._data_unit
        return bkg

    def _aperture_centers(self, centroid):
        """
        Return the ``(x, y)`` centers of the circular apertures for the
        given centroid choice.

        Parameters
        ----------
        centroid : {'isophotal', 'windowed', 'quadratic', 'adaptive'}
            The centroid on which the apertures are centered.

        Returns
        -------
        centers : 2D `~numpy.ndarray`
            The aperture centers as a new float array of shape
            ``(n_labels, 2)``, also for a scalar catalog. The isophotal
            `centroid` is used where the selected centroid is not
            finite. If a ``detection_catalog`` was input, the centroids
            are those of the detection catalog.
        """
        if (not isinstance(centroid, str)
                or centroid not in _APERTURE_CENTROIDS):
            msg = ("centroid must be 'isophotal', 'windowed', 'quadratic', "
                   "or 'adaptive'")
            raise ValueError(msg)

        centers = np.column_stack(
            (np.atleast_1d(self.x_centroid),
             np.atleast_1d(self.y_centroid))).astype(float)
        if centroid != 'isophotal':
            selected = self._array(_APERTURE_CENTROIDS[centroid])
            finite = np.all(np.isfinite(selected), axis=1)
            centers[finite] = selected[finite]
        return centers

    def _make_circular_apertures(self, radius, *, centroid='isophotal'):
        """
        Make a circular aperture for each source.

        The aperture for each source will be centered at the position
        selected by ``centroid``. If a ``detection_catalog`` was input
        to `SourceCatalog`, it will be used for the source centroids.

        Parameters
        ----------
        radius : float, 1D `~numpy.ndarray`
            The radius of the circle in pixels.

        centroid : {'isophotal', 'windowed', 'quadratic', 'adaptive'}, optional
            The centroid on which the apertures are centered (see
            ``_aperture_centers``).

        Returns
        -------
        result : list of `~photutils.aperture.CircularAperture`
            A list of `~photutils.aperture.CircularAperture` instances.
            The aperture will be `None` where the isophotal `centroid`
            position is not finite or where the source is completely
            masked. If a ``detection_catalog`` was input to
            `SourceCatalog`, the apertures are made by the detection
            catalog, so that they do not depend on the mask of this
            catalog.
        """
        if self._detection_catalog is not None:
            return self._detection_catalog._make_circular_apertures(
                radius, centroid=centroid)

        centers = self._aperture_centers(centroid)
        radius = np.broadcast_to(radius, len(centers))
        if np.any(radius <= 0):
            msg = 'radius must be > 0'
            raise ValueError(msg)

        apertures = []
        for ((xcen, ycen), radius_, all_masked) in zip(centers, radius,
                                                       self._all_masked,
                                                       strict=True):
            if all_masked or np.any(~np.isfinite((xcen, ycen, radius_))):
                apertures.append(None)
                continue

            apertures.append(CircularAperture((xcen, ycen), r=radius_))

        return apertures

    def make_circular_apertures(self, radius, *, centroid='isophotal'):
        """
        Make a circular aperture for each source.

        The aperture for each source will be centered at the position
        selected by the ``centroid`` keyword, by default its isophotal
        `centroid` position. If a ``detection_catalog`` was input to
        `SourceCatalog`, then its centroid values will be used.

        Parameters
        ----------
        radius : float or 1D `~numpy.ndarray`
            The radius of the circle in pixels, either a single value
            or one value per source.

        centroid : {'isophotal', 'windowed', 'quadratic', 'adaptive'}, optional
            The centroid on which the apertures are centered:

            * ``'isophotal'``: the isophotal `centroid` (default).

            * ``'windowed'``: the windowed centroid (`centroid_win`).
              It is usually more accurate than the isophotal
              centroid, in particular for small apertures on blended
              sources. Its first use also computes the Kron
              photometry, which the windowed centroid requires.

            * ``'quadratic'``: the quadratic centroid
              (`centroid_quad`). It is fit to the 3x3 pixel box
              centered on the peak pixel, so it does not suit
              extended sources.

            * ``'adaptive'``: the adaptive moments centroid
              (`centroid_adaptive`). Like the windowed centroid, it
              is usually more accurate than the isophotal centroid.
              Its first use also computes the adaptive moments fit.

            With ``aperture_mask_method='none'``, the windowed and
            adaptive centroids of a blended source can move onto a
            neighboring source.

            The isophotal centroid is used for a source whose
            selected centroid is not finite or fell back to the
            isophotal centroid (see `centroid_win_fallback`,
            `centroid_quad_fallback`, and `adaptive_status`). If a
            ``detection_catalog`` was input, the centroids are those
            of the detection catalog. The Kron aperture and
            `flux_radius` are always centered on the isophotal
            centroid.

        Returns
        -------
        result : `~photutils.aperture.CircularAperture` or \
                 list of `~photutils.aperture.CircularAperture`
            The circular aperture for each source. The aperture will be
            `None` where the isophotal `centroid` position is not finite
            or where the source is completely masked. If a
            ``detection_catalog`` was input to `SourceCatalog`, then
            these are the conditions of the detection catalog.
        """
        return self._make_scalar(
            self._make_circular_apertures(radius, centroid=centroid))

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def plot_circular_apertures(self, radius, ax=None, origin=(0, 0), *,
                                centroid='isophotal', **kwargs):
        """
        Plot circular apertures for each source on a matplotlib
        `~matplotlib.axes.Axes` instance.

        The aperture for each source will be centered at the position
        selected by the ``centroid`` keyword, by default its isophotal
        `centroid` position. If a ``detection_catalog`` was input to
        `SourceCatalog`, then its centroid values will be used.

        An aperture will not be plotted for sources where the isophotal
        `centroid` position is not finite or where the source is
        completely masked. If a ``detection_catalog`` was input to
        `SourceCatalog`, then these are the conditions of the detection
        catalog.

        Parameters
        ----------
        radius : float
            The radius of the circle in pixels.

        ax : `matplotlib.axes.Axes` or `None`, optional
            The matplotlib axes on which to plot. If `None`, then the
            current `~matplotlib.axes.Axes` instance is used.

        origin : array_like, optional
            The ``(x, y)`` position of the origin of the displayed
            image.

        centroid : {'isophotal', 'windowed', 'quadratic', 'adaptive'}, optional
            The centroid on which the apertures are centered:

            * ``'isophotal'``: the isophotal `centroid` (default).

            * ``'windowed'``: the windowed centroid (`centroid_win`).
              It is usually more accurate than the isophotal
              centroid, in particular for small apertures on blended
              sources. Its first use also computes the Kron
              photometry, which the windowed centroid requires.

            * ``'quadratic'``: the quadratic centroid
              (`centroid_quad`). It is fit to the 3x3 pixel box
              centered on the peak pixel, so it does not suit
              extended sources.

            * ``'adaptive'``: the adaptive moments centroid
              (`centroid_adaptive`). Like the windowed centroid, it
              is usually more accurate than the isophotal centroid.
              Its first use also computes the adaptive moments fit.

            With ``aperture_mask_method='none'``, the windowed and
            adaptive centroids of a blended source can move onto a
            neighboring source.

            The isophotal centroid is used for a source whose
            selected centroid is not finite or fell back to the
            isophotal centroid (see `centroid_win_fallback`,
            `centroid_quad_fallback`, and `adaptive_status`). If a
            ``detection_catalog`` was input, the centroids are those
            of the detection catalog. The Kron aperture and
            `flux_radius` are always centered on the isophotal
            centroid.

        **kwargs : dict, optional
            Any keyword arguments accepted by
            `matplotlib.patches.Patch`.

        Returns
        -------
        patch : `~matplotlib.patches.Patch` or \
                list of `~matplotlib.patches.Patch`
            The matplotlib patch for each plotted aperture. The patches
            can be used, for example, when adding a plot legend.
        """
        apertures = self._make_circular_apertures(radius, centroid=centroid)
        patches = []
        for aperture in apertures:
            if aperture is not None:
                aperture.plot(ax=ax, origin=origin, **kwargs)
                patches.append(aperture._to_patch(origin=origin, **kwargs))
        return self._make_scalar(patches)

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def circular_photometry(self, radius, name=None, overwrite=False, *,
                            centroid='isophotal',
                            aperture_mask_method=None):
        """
        Perform circular aperture photometry for each source.

        The circular aperture for each source will be centered at the
        position selected by the ``centroid`` keyword, by default its
        isophotal `centroid` position. If a ``detection_catalog`` was
        input to `SourceCatalog`, then its centroid values will be used.

        See the `SourceCatalog` ``aperture_mask_method`` keyword for
        options to mask neighboring sources.

        Parameters
        ----------
        radius : float
            The radius of the circle in pixels.

        name : str or `None`, optional
            The prefix name which will be used to define attribute
            names for the flux and flux error. The attribute names
            ``[name]_flux`` and ``[name]_flux_err`` will store the
            photometry results. For example, these names can then be
            included in the `to_table` ``columns`` keyword list to
            output the results in the table.

        overwrite : bool, optional
            If True, overwrite the attributes ``[name]_flux`` and
            ``[name]_flux_err`` if they exist.

        centroid : {'isophotal', 'windowed', 'quadratic', 'adaptive'}, optional
            The centroid on which the apertures are centered:

            * ``'isophotal'``: the isophotal `centroid` (default).

            * ``'windowed'``: the windowed centroid (`centroid_win`).
              It is usually more accurate than the isophotal
              centroid, in particular for small apertures on blended
              sources. Its first use also computes the Kron
              photometry, which the windowed centroid requires.

            * ``'quadratic'``: the quadratic centroid
              (`centroid_quad`). It is fit to the 3x3 pixel box
              centered on the peak pixel, so it does not suit
              extended sources.

            * ``'adaptive'``: the adaptive moments centroid
              (`centroid_adaptive`). Like the windowed centroid, it
              is usually more accurate than the isophotal centroid.
              Its first use also computes the adaptive moments fit.

            With ``aperture_mask_method='none'``, the windowed and
            adaptive centroids of a blended source can move onto a
            neighboring source.

            The isophotal centroid is used for a source whose
            selected centroid is not finite or fell back to the
            isophotal centroid (see `centroid_win_fallback`,
            `centroid_quad_fallback`, and `adaptive_status`). If a
            ``detection_catalog`` was input, the centroids are those
            of the detection catalog. The Kron aperture and
            `flux_radius` are always centered on the isophotal
            centroid.

        aperture_mask_method : {'correct', 'mask', 'none'} or `None`, \
                optional
            The method used to handle neighboring sources in this
            photometry (see the `SourceCatalog` ``aperture_mask_method``
            keyword for the options). If `None`, the catalog's
            ``aperture_mask_method`` is used. Only the pixels summed
            in the apertures are affected. The windowed and adaptive
            centroids are always those measured with the catalog's
            ``aperture_mask_method``.

        Returns
        -------
        flux, flux_err : float, `~numpy.ndarray`, or \
                         `~astropy.units.Quantity`
            The aperture fluxes and flux errors, in the units of the
            input ``data``. NaN will be returned where the isophotal
            `centroid` position is not finite or where the source is
            completely masked in this catalog. If ``error`` was not
            input, then the flux errors are NaN.
        """
        if radius <= 0:
            msg = 'radius must be > 0'
            raise ValueError(msg)

        if aperture_mask_method is not None:
            self._validate_aperture_mask_method(aperture_mask_method)

        flux, flux_err = self._calc_circular_photometry(
            radius, centroid=centroid,
            aperture_mask_method=aperture_mask_method)

        if self._data_unit is not None:
            flux <<= self._data_unit
            flux_err <<= self._data_unit

        if self.isscalar:
            flux = flux[0]
            flux_err = flux_err[0]

        if name is not None:
            flux_name = f'{name}_flux'
            flux_err_name = f'{name}_flux_err'
            self.add_property(flux_name, flux, overwrite=overwrite)
            self.add_property(flux_err_name, flux_err,
                              overwrite=overwrite)

        return flux, flux_err

    def _make_elliptical_apertures(self, *, xcen, ycen, semimajor,
                                   semiminor, theta, scale,
                                   min_circ_radius, skip):
        """
        Return a list of elliptical apertures from the scaled shape
        parameters of the sources.

        If the scaled axes of a source are zero (its ``scale`` is zero
        due to a minimum circular radius set in ``kron_params``) then
        a circular aperture with radius ``min_circ_radius`` will be
        returned for that source.

        Parameters
        ----------
        xcen, ycen : 1D `~numpy.ndarray`
            The ``x`` and ``y`` aperture centers in pixels.

        semimajor, semiminor : 1D `~numpy.ndarray`
            The unscaled semimajor and semiminor axes in pixels.

        theta : 1D `~numpy.ndarray`
            The orientation of the semimajor axis in radians.

        scale : float or `~numpy.ndarray`
            The scale factor to apply to the ellipse major and minor
            axes. A `~numpy.ndarray` input must be a 1D array of length
            ``n_labels``.

        min_circ_radius : float
            The radius in pixels of the circular aperture that is
            returned for a source whose scaled axes are zero. The scaled
            axes are zero only for a positive minimum circular radius,
            so a value of zero never makes an aperture.

        skip : 1D bool `~numpy.ndarray` or `None`
            `True` for the sources that get no aperture (e.g., the
            sources that are completely masked). If `None`, no sources
            are skipped.

        Returns
        -------
        result : list of `~photutils.aperture.PixelAperture`
            A list of `~photutils.aperture.EllipticalAperture` or
            `~photutils.aperture.CircularAperture` instances. The
            aperture will be `None` where the aperture center or scaled
            elliptical shape parameters are not finite or where
            ``skip`` is `True`.
        """
        xcen = np.atleast_1d(xcen)
        ycen = np.atleast_1d(ycen)
        major_size = np.atleast_1d(semimajor) * scale
        minor_size = np.atleast_1d(semiminor) * scale
        theta = np.atleast_1d(theta)
        if skip is None:
            skip = np.zeros(len(xcen), dtype=bool)

        aperture = []
        for values in zip(xcen, ycen, major_size, minor_size, theta,
                          skip, strict=True):
            if values[-1] or np.any(~np.isfinite(values[:-1])):
                aperture.append(None)
                continue

            # kron_radius = 0 -> scale = 0 -> major/minor_size = 0
            if values[2] == 0 and values[3] == 0:
                aperture.append(CircularAperture((values[0], values[1]),
                                                 r=min_circ_radius))
                continue

            (xcen_, ycen_, major_, minor_, theta_) = values[:-1]
            aperture.append(EllipticalAperture((xcen_, ycen_), major_, minor_,
                                               theta=theta_))

        return aperture

    @cached_property
    @use_detcat
    def _kron_radius_sums(self):
        """
        The numerator and denominator sums of the first-moment Kron
        radius, as an array of shape ``(n_labels, 2)``.

        The sums are NaN for sources with no measured Kron radius.
        """
        scale = 6.0
        xcen = np.ascontiguousarray(self._array('x_centroid'),
                                    dtype=np.float64)
        ycen = np.ascontiguousarray(self._array('y_centroid'),
                                    dtype=np.float64)
        semimajor = np.ascontiguousarray(
            self._array('semimajor_axis').value, dtype=np.float64)
        semiminor = np.ascontiguousarray(
            self._array('semiminor_axis').value, dtype=np.float64)
        theta = np.ascontiguousarray(
            self._array('orientation').to_value(u.radian),
            dtype=np.float64)
        cxx = np.ascontiguousarray(self._array('ellipse_cxx').value,
                                   dtype=np.float64)
        cxy = np.ascontiguousarray(self._array('ellipse_cxy').value,
                                   dtype=np.float64)
        cyy = np.ascontiguousarray(self._array('ellipse_cyy').value,
                                   dtype=np.float64)

        # Completely masked sources and sources with a nonfinite
        # centroid or shape have no measured Kron radius (NaN)
        skip = (self._all_masked | ~np.isfinite(xcen) | ~np.isfinite(ycen)
                | ~np.isfinite(semimajor * scale)
                | ~np.isfinite(semiminor * scale)
                | ~np.isfinite(theta)).astype(np.uint8)

        min_circ_radius = (self.kron_params[2]
                           if len(self.kron_params) == 3 else 0.0)

        arrays = self._get_batch_arrays()
        return self._threaded_batch(
            batch_kron_radius,
            {'labels': self._batch_labels(), 'xcen': xcen, 'ycen': ycen,
             'semimajor': semimajor, 'semiminor': semiminor,
             'theta': theta, 'cxx': cxx, 'cxy': cxy, 'cyy': cyy,
             'skip': skip},
            data=arrays['data'], mask=arrays['mask'], segm=arrays['segm'],
            seg_method=SEG_METHOD_CODES[self.aperture_mask_method],
            scale=scale, min_circ_radius=min_circ_radius,
            max_aper_size=max(self._data.size, 1_000_000))

    @cached_property
    @use_detcat
    def _measured_kron_radius(self):
        r"""
        The *unscaled* first-moment Kron radius, always as an array
        (without units).

        The returned value is the measured Kron radius without applying
        any minimum Kron or circular radius, except that it is the
        minimum Kron radius where the Kron numerator or denominator is
        not positive.
        """
        flux_numer, flux_denom = self._kron_radius_sums.T
        kron_min = self.kron_params[1]

        # Ignore RuntimeWarning from undefined (NaN) sums and from a
        # zero denominator
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            kron_radius = flux_numer / flux_denom
            # Set the Kron radius to the minimum Kron radius if the
            # numerator or denominator is not positive (NaN comparisons
            # are False, so undefined sources stay NaN).
            kron_radius[(flux_numer <= 0) | (flux_denom <= 0)] = kron_min

        return kron_radius

    def _calc_kron_radius(self, kron_params):
        """
        Calculate the *unscaled* first-moment Kron radius, applying any
        minimum Kron or circular radius to the measured Kron radius.

        Returned as a Quantity array with pixel units and one value per
        source, also for a scalar catalog.
        """
        kron_radius = self._measured_kron_radius.copy()

        # Set values exceeding the measurement aperture scale (6.0)
        # to NaN. Such values are unphysical (the Kron radius cannot
        # meaningfully exceed the aperture used to measure it) and are
        # caused by near-cancellation in the denominator of the Kron
        # formula due to outlier pixels or noise.
        max_kron_radius = 6.0
        kron_radius[kron_radius > max_kron_radius] = np.nan

        # Set minimum (unscaled) kron radius
        kron_radius[kron_radius < kron_params[1]] = kron_params[1]

        # Check for minimum circular radius
        if len(kron_params) == 3:
            semimajor_axis = self.semimajor_axis.value
            semiminor_axis = self.semiminor_axis.value
            circ_radius = (kron_params[0] * kron_radius
                           * np.sqrt(semimajor_axis * semiminor_axis))
            kron_radius[circ_radius <= kron_params[2]] = 0.0

        return kron_radius << u.pix

    @cached_property
    @use_detcat
    def kron_radius_measured(self):
        r"""
        The measured *unscaled* first-moment Kron radius.

        This is the first-moment Kron radius as measured from the data
        (see `kron_radius` for the definition), before any of the
        ``kron_params`` minimum values are applied. It is not multiplied
        by the ``kron_params[0]`` scaling parameter.

        The `kron_radius` property is the value used to define the
        Kron aperture. The two differ for sources that have the
        ``kron_minimum_radius`` flag set, where `kron_radius` is either
        the minimum unscaled Kron radius (``kron_params[1]``) or zero
        (if the minimum circular aperture is used). They also differ
        where the measured value exceeds 6.0 (the measurement aperture
        scale factor). The measured value is returned here, while
        `kron_radius` is ``np.nan``.

        If either the numerator or denominator of the first-moment Kron
        radius is less than or equal to 0, then the measured Kron radius
        is undefined and ``np.nan`` will be returned.

        If the source is completely masked, then ``np.nan`` will be
        returned.

        If a ``detection_catalog`` was input to `SourceCatalog`, then
        its ``kron_radius_measured`` will be returned.
        """
        kron_radius = self._measured_kron_radius.copy()
        flux_numer, flux_denom = self._kron_radius_sums.T
        kron_radius[(flux_numer <= 0) | (flux_denom <= 0)] = np.nan
        return kron_radius << u.pix

    @cached_property
    @use_detcat
    def kron_radius(self):
        r"""
        The *unscaled* first-moment Kron radius used to define the Kron
        aperture.

        The measured *unscaled* first-moment Kron radius is given by:

        .. math::

            r_k = \frac{\sum_{i \in A} \ r_i I_i}{\sum_{i \in A} I_i}

        where :math:`I_i` are the data values and the sum is over
        pixels in an elliptical aperture whose axes are defined by
        six times the semimajor (`semimajor_axis`) and semiminor
        axes (`semiminor_axis`) at the calculated `orientation` (all
        properties derived from the central image moments of the
        source). :math:`r_i` is the elliptical "radius" to the pixel
        given by:

        .. math::

            r_i^2 = cxx (x_i - \bar{x})^2 +
                cxy (x_i - \bar{x})(y_i - \bar{y}) +
                cyy (y_i - \bar{y})^2

        where :math:`\bar{x}` and :math:`\bar{y}` represent the source
        `centroid` and the coefficients are based on image moments
        (`ellipse_cxx`, `ellipse_cxy`, and `ellipse_cyy`).

        The `kron_radius` value is unscaled, meaning that it is not
        multiplied by the ``kron_params[0]`` scaling parameter. It is
        the measured value given above after the following adjustments
        are applied. The measured value without these adjustments is
        available in `kron_radius_measured`.

        * If the measured value is less than the minimum unscaled Kron
          radius (``kron_params[1]``), or if either the numerator or
          denominator above is less than or equal to 0, then
          `kron_radius` is set to the minimum unscaled Kron radius.

        * If ``kron_params[0]`` * `kron_radius` * sqrt(`semimajor_axis`
          * `semiminor_axis`) is less than or equal to the minimum
          circular radius (``kron_params[2]``), then `kron_radius` is
          set to zero and the Kron aperture will be a circle with this
          minimum radius.

        * If the measured value exceeds 6.0 (the measurement aperture
          scale factor), then `kron_radius` is set to ``np.nan``. Such
          values are unphysical, typically caused by near-cancellation
          in the denominator of the Kron formula due to outlier pixels
          or noise.

        Sources affected by either of the first two adjustments have the
        ``kron_minimum_radius`` flag set in `flags`.

        The Kron aperture is calculated for each source using its shape
        parameters, `kron_radius`, and the ``kron_params`` scaling and
        minimum values input into `SourceCatalog`. The Kron aperture is
        used to compute the Kron photometry.

        If the source is completely masked, then ``np.nan`` will be
        returned for both the Kron radius and Kron flux (the Kron
        aperture will be `None`).

        If a ``detection_catalog`` was input to `SourceCatalog`, then
        its ``kron_radius`` will be returned.

        See the `SourceCatalog` ``aperture_mask_method`` keyword for
        options to mask neighboring sources.
        """
        return self._calc_kron_radius(self.kron_params)

    def _make_kron_apertures(self, kron_params):
        """
        Make Kron apertures for each source, always returned as a list.

        If a ``detection_catalog`` was input to `SourceCatalog`, the
        apertures are made by the detection catalog, so that they do
        not depend on the mask of this catalog.
        """
        if self._detection_catalog is not None:
            return self._detection_catalog._make_kron_apertures(kron_params)

        # NOTE: if kron_radius = NaN, scale = NaN and kron_aperture = None
        kron_radius = self._calc_kron_radius(kron_params)
        scale = kron_radius.value * kron_params[0]
        min_circ_radius = kron_params[2] if len(kron_params) == 3 else 0.0
        return self._make_elliptical_apertures(
            xcen=self.x_centroid, ycen=self.y_centroid,
            semimajor=self.semimajor_axis.value,
            semiminor=self.semiminor_axis.value,
            theta=self.orientation.to_value(u.radian), scale=scale,
            min_circ_radius=min_circ_radius, skip=self._all_masked)

    @cached_property
    @use_detcat
    def kron_aperture(self):
        r"""
        The elliptical (or circular) Kron aperture.

        The Kron aperture is calculated for each source using its shape
        parameters, `kron_radius`, and the ``kron_params`` scaling and
        minimum values input into `SourceCatalog`. The Kron aperture is
        used to compute the Kron photometry.

        If ``kron_params[0]`` * `kron_radius` * sqrt(`semimajor_axis` *
        `semiminor_axis`) is less than or equal to the minimum circular
        radius (``kron_params[2]``), then the Kron aperture will be a
        circle with this minimum radius.

        The Kron aperture is always centered on the isophotal
        `centroid`, which is measured from the same pixels as its shape
        parameters.

        The aperture will be `None` where the source `centroid`
        position, elliptical shape parameters, or `kron_radius` are not
        finite or where the source is completely masked.

        If a ``detection_catalog`` was input to `SourceCatalog`, then
        its ``kron_aperture`` will be returned.

        Returns a list of apertures for multisource catalogs, or a
        single aperture for a single-source catalog.
        """
        return self._make_kron_apertures(self.kron_params)

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def make_kron_apertures(self, kron_params=None):
        """
        Make Kron apertures for each source.

        The aperture for each source will be centered at its
        isophotal `centroid` position. If a ``detection_catalog`` was
        input to `SourceCatalog`, then its `centroid` values will be
        used.

        Note that changing ``kron_params`` from the values
        input into `SourceCatalog` does not change the Kron
        apertures (`kron_aperture`) and photometry (`kron_flux` and
        `kron_flux_err`) in the source catalog. This method should
        be used only to explore alternative ``kron_params`` with a
        detection image.

        Parameters
        ----------
        kron_params : list of 2 or 3 floats or `None`, optional
            A list of parameters used to determine the Kron aperture.
            The first item is the scaling parameter of the unscaled
            Kron radius and the second item represents the minimum
            value for the unscaled Kron radius in pixels. The optional
            third item is the minimum circular radius in pixels. If
            ``kron_params[0]`` * `kron_radius` * sqrt(`semimajor_axis`
            * `semiminor_axis`) is less than or equal to this radius,
            then the Kron aperture will be a circle with this minimum
            radius. If `None`, then the ``kron_params`` input into
            `SourceCatalog` will be used (the apertures will be the same
            as those in `kron_aperture`).

        Returns
        -------
        result : `~photutils.aperture.PixelAperture` \
                 or list of `~photutils.aperture.PixelAperture`
            The Kron apertures for each source. Each aperture will
            either be a `~photutils.aperture.EllipticalAperture`,
            `~photutils.aperture.CircularAperture`, or `None`. The
            aperture will be `None` where the source `centroid`
            position, elliptical shape parameters, or `kron_radius` are
            not finite or where the source is completely masked. If a
            ``detection_catalog`` was input to `SourceCatalog`, then
            these are the conditions of the detection catalog.
        """
        if kron_params is None:
            return self.kron_aperture
        kron_params = self._validate_kron_params(kron_params)
        return self._make_scalar(self._make_kron_apertures(kron_params))

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def plot_kron_apertures(self, kron_params=None, ax=None, origin=(0, 0),
                            **kwargs):
        """
        Plot Kron apertures for each source on a matplotlib
        `~matplotlib.axes.Axes` instance.

        The aperture for each source will be centered at its
        isophotal `centroid` position. If a ``detection_catalog`` was
        input to `SourceCatalog`, then its `centroid` values will be
        used.

        An aperture will not be plotted for sources where the source
        `centroid` position, elliptical shape parameters, or
        `kron_radius` are not finite or where the source is completely
        masked. If a ``detection_catalog`` was input to `SourceCatalog`,
        then these are the conditions of the detection catalog.

        Note that changing ``kron_params`` from the values
        input into `SourceCatalog` does not change the Kron
        apertures (`kron_aperture`) and photometry (`kron_flux` and
        `kron_flux_err`) in the source catalog. This method should be
        used only to visualize/explore alternative ``kron_params`` with
        a detection image.

        Parameters
        ----------
        kron_params : list of 2 or 3 floats or `None`, optional
            A list of parameters used to determine the Kron aperture.
            The first item is the scaling parameter of the unscaled
            Kron radius and the second item represents the minimum
            value for the unscaled Kron radius in pixels. The optional
            third item is the minimum circular radius in pixels. If
            ``kron_params[0]`` * `kron_radius` * sqrt(`semimajor_axis`
            * `semiminor_axis`) is less than or equal to this radius,
            then the Kron aperture will be a circle with this minimum
            radius. If `None`, then the ``kron_params`` input into
            `SourceCatalog` will be used (the apertures will be the same
            as those in `kron_aperture`).

        ax : `matplotlib.axes.Axes` or `None`, optional
            The matplotlib axes on which to plot. If `None`, then the
            current `~matplotlib.axes.Axes` instance is used.

        origin : array_like, optional
            The ``(x, y)`` position of the origin of the displayed
            image.

        **kwargs : dict, optional
            Any keyword arguments accepted by
            `matplotlib.patches.Patch`.

        Returns
        -------
        patch : `~matplotlib.patches.Patch` or \
                list of `~matplotlib.patches.Patch`
            The matplotlib patch for each plotted aperture. The patches
            can be used, for example, when adding a plot legend.
        """
        if kron_params is None:
            apertures = self._array('kron_aperture')
        else:
            kron_params = self._validate_kron_params(kron_params)
            apertures = self._make_kron_apertures(kron_params)

        patches = []
        for aperture in apertures:
            if aperture is not None:
                aperture.plot(ax=ax, origin=origin, **kwargs)
                patches.append(aperture._to_patch(origin=origin, **kwargs))
        return self._make_scalar(patches)

    @staticmethod
    def _overlap_params(kwargs):
        """
        Translate aperture ``to_mask`` keyword arguments to the
        ``(use_exact, subpixels)`` overlap parameters of the batch
        drivers.

        Parameters
        ----------
        kwargs : dict
            The ``to_mask`` keyword arguments (``method`` and, for the
            subpixel method, ``subpixels``).

        Returns
        -------
        use_exact, subpixels : int
            The overlap parameters.
        """
        method = kwargs.get('method', 'exact')
        if method == 'exact':
            return 1, 1
        if method == 'center':
            return 0, 1
        return 0, kwargs.get('subpixels', 5)

    def _calc_circular_photometry(self, radius, *, centroid='isophotal',
                                  aperture_mask_method=None):
        """
        Calculate the flux and flux error (without units) in a circular
        aperture of the given radius centered on each source centroid.

        See the `SourceCatalog` ``aperture_mask_method`` keyword for
        options to mask neighboring sources.

        If ``detection_catalog`` is input, then its centroid values
        will be used.

        Parameters
        ----------
        radius : float
            The radius of the circle in pixels.

        centroid : {'isophotal', 'windowed', 'quadratic', 'adaptive'}, optional
            The centroid on which the apertures are centered (see
            ``_aperture_centers``).

        aperture_mask_method : {'correct', 'mask', 'none'} or `None`, \
                optional
            The method used to handle neighboring sources. If `None`,
            the catalog's ``aperture_mask_method`` is used.

        Returns
        -------
        flux, flux_err : 1D `~numpy.ndarray`
            The aperture flux and flux error arrays. NaN where the
            source is completely masked, its centroid is not finite, the
            aperture does not overlap the data or has no contributing
            pixels, or the aperture is unreasonably large.
        """
        xcen, ycen = self._aperture_centers(centroid).T
        n_src = len(xcen)
        flux = np.full(n_src, np.nan)
        flux_err = np.full(n_src, np.nan)

        # Exclude undefined apertures (completely masked sources and
        # nonfinite centroids) and apertures whose bounding box would
        # be unreasonably large (out-of-memory guard)
        max_size = max(self._data.size, 1_000_000)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            nx = (np.floor(xcen + radius + 1.5)
                  - np.floor(xcen - radius + 0.5))
            ny = (np.floor(ycen + radius + 1.5)
                  - np.floor(ycen - radius + 0.5))
            valid = (~self._all_masked & np.isfinite(xcen)
                     & np.isfinite(ycen) & np.isfinite(radius)
                     & (nx * ny <= max_size))
        idx = np.flatnonzero(valid)
        if idx.size == 0:
            return flux, flux_err

        if aperture_mask_method is None:
            aperture_mask_method = self.aperture_mask_method
        arrays = self._get_batch_arrays()
        seg_code = SEG_METHOD_CODES[aperture_mask_method]
        seg_arr = None
        seg_labels = None
        if seg_code != 0:
            seg_arr = arrays['segm']
            seg_labels = np.ascontiguousarray(
                np.atleast_1d(self.labels), dtype=np.intp)[idx]
        positions = np.ascontiguousarray(
            np.column_stack((xcen[idx], ycen[idx])))
        local_bkg = np.ascontiguousarray(self._local_background,
                                         dtype=np.float64)[idx]
        use_exact, subpixels = self._overlap_params(
            self._aperture_mask_kwargs['circ'])

        result = self._threaded_batch(
            batch_aperture_sums,
            {'positions': positions, 'labels': seg_labels,
             'local_bkg': local_bkg},
            merge=_concatenate_aperture_sums,
            data=arrays['data'], error=arrays['error'],
            mask=arrays['mask'], shape_code=SHAPE_CIRCLE,
            params=np.array([radius], dtype=np.float64), ext_x=radius,
            ext_y=radius, off_x=0.0, off_y=0.0, use_exact=use_exact,
            subpixels=subpixels, segmentation=seg_arr,
            seg_method=seg_code, emit_sum=0)
        sums = result.sums
        sum_vars = result.sum_vars
        overlap = result.overlap
        fcounts = result.flag_counts

        # A pixel is a member if it is inside the aperture and not
        # excluded by the input mask, nonfinite data, or the
        # segmentation masking. Under 'correct', uncorrectable neighbor
        # pixels stay members (with value zero).
        members = fcounts[:, FLAG_COL_VALID].copy()
        if seg_code == 4:
            members += fcounts[:, FLAG_COL_UNCORRECTED]
        good = overlap & (members > 0)
        flux[idx] = np.where(good, sums, np.nan)
        if self._error is not None:
            flux_err[idx] = np.where(good, np.sqrt(sum_vars), np.nan)

        return flux, flux_err

    def _kron_aperture_params(self, kron_params):
        """
        Return the Kron aperture geometry of each source as arrays.

        This is the array form of the apertures made by
        ``_make_kron_apertures`` (see `kron_aperture`), without
        constructing aperture objects.

        Parameters
        ----------
        kron_params : tuple
            The validated Kron parameters.

        Returns
        -------
        xcen, ycen : 1D `~numpy.ndarray`
            The aperture centers.

        major, minor : 1D `~numpy.ndarray`
            The semimajor and semiminor axes of the elliptical
            apertures (the scaled Kron radius times the isophotal
            axes).

        theta : 1D `~numpy.ndarray`
            The ellipse orientation in radians.

        circular : 1D `~numpy.ndarray` (bool)
            `True` where the aperture is instead the circle with the
            minimum circular radius ``kron_params[2]`` (i.e., where the
            Kron radius is zero).

        defined : 1D `~numpy.ndarray` (bool)
            `False` where the aperture is undefined (`None` in
            `kron_aperture`). The aperture is undefined where the
            source is completely masked or its centroid, elliptical
            shape parameters, or Kron radius are not finite.
        """
        # NOTE: if kron_radius = NaN, scale = NaN and the aperture is
        # undefined
        kron_radius = self._calc_kron_radius(kron_params)
        scale = kron_radius.value * kron_params[0]
        xcen = np.atleast_1d(self.x_centroid)
        ycen = np.atleast_1d(self.y_centroid)
        major = np.atleast_1d(self.semimajor_axis.value) * scale
        minor = np.atleast_1d(self.semiminor_axis.value) * scale
        theta = np.atleast_1d(self.orientation.to_value(u.radian))
        defined = (~self._all_masked & np.isfinite(xcen) & np.isfinite(ycen)
                   & np.isfinite(major) & np.isfinite(minor)
                   & np.isfinite(theta))
        # kron_radius = 0 -> scale = 0 -> major/minor = 0
        circular = defined & (major == 0) & (minor == 0)
        return xcen, ycen, major, minor, theta, circular, defined

    def _calc_kron_photometry(self, *, kron_params=None,
                              aperture_mask_method=None):
        """
        Calculate the flux and flux error in the Kron aperture (without
        units).

        See the `SourceCatalog` ``aperture_mask_method`` keyword for
        options to mask neighboring sources.

        If the Kron aperture is undefined (`None` in `kron_aperture`)
        or the source is completely masked in this catalog, then
        ``np.nan`` will be returned and the ``kron_undefined`` flag is
        set.

        If ``detection_catalog`` is input, then its `centroid` values
        will be used.

        Parameters
        ----------
        kron_params : tuple or `None`, optional
            The Kron parameters. If `None`, the apertures are those
            of `kron_aperture` (from the detection catalog, if input).

        aperture_mask_method : {'correct', 'mask', 'none'} or `None`, \
                optional
            The method used to handle neighboring sources in the
            photometry. If `None`, the catalog's
            ``aperture_mask_method`` is used. The Kron radius is always
            that of the catalog's ``aperture_mask_method``.

        Returns
        -------
        kron_flux, kron_flux_err, kron_flags : tuple of `~numpy.ndarray`
            The Kron flux, flux error, and bitwise quality flags (see
            `~photutils.segmentation.decode_segmentation_flags`).
        """
        if kron_params is None:
            # The geometry of the kron_aperture property, which is
            # taken from the detection catalog if input
            source = (self if self._detection_catalog is None
                      else self._detection_catalog)
            kron_params = source.kron_params
        else:
            source = self
            kron_params = self._validate_kron_params(kron_params)
        (xcen, ycen, major, minor, theta, circular,
         defined) = source._kron_aperture_params(kron_params)
        # A source that is completely masked in this catalog has no
        # Kron photometry, also where the detection catalog defines its
        # aperture
        defined = defined & ~self._all_masked

        n_src = len(xcen)
        flux = np.full(n_src, np.nan)
        flux_err = np.full(n_src, np.nan)
        kron_flags = np.zeros(n_src, dtype=int)
        kron_flags[~defined] = SEGMENTATION_FLAGS.KRON_UNDEFINED

        # Exclude apertures whose bounding box would be unreasonably
        # large (out-of-memory guard)
        max_size = max(self._data.size, 1_000_000)
        circ_radius = kron_params[2] if len(kron_params) == 3 else 0.0
        # Ignore RuntimeWarning from nonfinite values of undefined
        # apertures
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            cos_t = np.cos(theta)
            sin_t = np.sin(theta)
            x_ext = np.sqrt((major * cos_t) ** 2 + (minor * sin_t) ** 2)
            y_ext = np.sqrt((major * sin_t) ** 2 + (minor * cos_t) ** 2)
            x_ext = np.where(circular, circ_radius, x_ext)
            y_ext = np.where(circular, circ_radius, y_ext)
            nx = (np.floor(xcen + x_ext + 1.5)
                  - np.floor(xcen - x_ext + 0.5))
            ny = (np.floor(ycen + y_ext + 1.5)
                  - np.floor(ycen - y_ext + 0.5))
            oversized = defined & (nx * ny > max_size)
        kron_flags[oversized] = SEGMENTATION_FLAGS.KRON_UNDEFINED
        usable = defined & ~oversized

        # Group the apertures by shape for the batch driver
        circ_idx = np.flatnonzero(usable & circular)
        ell_idx = np.flatnonzero(usable & ~circular)
        circ_params = np.full((len(circ_idx), 1), circ_radius)
        ell_params = np.column_stack((major, minor, theta))[ell_idx]
        positions = np.column_stack((xcen, ycen)).astype(float)

        if aperture_mask_method is None:
            aperture_mask_method = self.aperture_mask_method
        arrays = self._get_batch_arrays()
        seg_code = SEG_METHOD_CODES[aperture_mask_method]
        seg_arr = arrays['segm'] if seg_code != 0 else None
        labels_arr = self._batch_labels()
        local_bkg = np.ascontiguousarray(self._local_background,
                                         dtype=np.float64)
        has_error = self._error is not None

        for idx, psrc, shape_code in (
                (circ_idx, circ_params, SHAPE_CIRCLE),
                (ell_idx, ell_params, SHAPE_ELLIPSE)):
            if idx.size == 0:
                continue
            psrc = np.ascontiguousarray(psrc, dtype=np.float64)
            pos = np.ascontiguousarray(positions[idx])
            seg_labels = labels_arr[idx] if seg_code != 0 else None
            result = self._threaded_batch(
                batch_aperture_sums,
                {'positions': pos, 'labels': seg_labels,
                 'local_bkg': local_bkg[idx], 'params_per_source': psrc},
                merge=_concatenate_aperture_sums,
                data=arrays['data'], error=arrays['error'],
                mask=arrays['mask'], shape_code=shape_code, params=None,
                ext_x=0.0, ext_y=0.0, off_x=0.0, off_y=0.0, use_exact=1,
                subpixels=1, segmentation=seg_arr, seg_method=seg_code,
                emit_sum=0)
            sums = result.sums
            sum_vars = result.sum_vars
            overlap = result.overlap
            fcounts = result.flag_counts
            weights_out = result.weights_out

            n_pix = fcounts[:, FLAG_COL_N_PIXELS]
            clipped = fcounts[:, FLAG_COL_BBOX_CLIPPED].astype(bool)
            weights_out = weights_out.astype(bool)
            # A pixel is a member if it is inside the aperture and not
            # excluded by the input mask, nonfinite data, or the
            # segmentation masking. Under 'correct', uncorrectable
            # neighbor pixels stay members (with value zero), so they
            # keep the flux at 0.0 rather than NaN.
            members = fcounts[:, FLAG_COL_VALID].copy()
            if seg_code == 4:
                members += fcounts[:, FLAG_COL_UNCORRECTED]
            good = overlap & (members > 0)
            flux[idx] = np.where(good, sums, np.nan)
            if has_error:
                flux_err[idx] = np.where(good, np.sqrt(sum_vars),
                                         np.nan)

            grp_flags = np.zeros(len(idx), dtype=int)
            no_ovl = ~overlap | (clipped & (n_pix == 0))
            grp_flags[no_ovl] |= SEGMENTATION_FLAGS.KRON_NO_OVERLAP
            grp_flags[(n_pix > 0) & weights_out] |= (
                SEGMENTATION_FLAGS.KRON_PARTIAL_OVERLAP)
            grp_flags[fcounts[:, FLAG_COL_MASKED] > 0] |= (
                SEGMENTATION_FLAGS.KRON_MASKED_PIXELS)
            grp_flags[fcounts[:, FLAG_COL_NONFINITE_DATA] > 0] |= (
                SEGMENTATION_FLAGS.KRON_NON_FINITE_DATA)
            grp_flags[fcounts[:, FLAG_COL_NONFINITE_ERROR] > 0] |= (
                SEGMENTATION_FLAGS.KRON_NON_FINITE_ERROR)
            seg_any = (fcounts[:, FLAG_COL_SEG]
                       + fcounts[:, FLAG_COL_SEG_MASKED]) > 0
            grp_flags[seg_any] |= (
                SEGMENTATION_FLAGS.KRON_NEIGHBOR_PIXELS)
            unc_any = (fcounts[:, FLAG_COL_UNCORRECTED]
                       + fcounts[:, FLAG_COL_UNCORRECTED_MASKED]) > 0
            grp_flags[unc_any] |= (
                SEGMENTATION_FLAGS.KRON_UNCORRECTED_PIXELS)
            kron_flags[idx] |= grp_flags

        return flux, flux_err, kron_flags

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def kron_photometry(self, kron_params, name=None, overwrite=False, *,
                        aperture_mask_method=None):
        """
        Perform photometry for each source using an elliptical Kron
        aperture.

        This method can be used to calculate the Kron photometry using
        alternate ``kron_params`` (e.g., different scalings of the Kron
        radius).

        The Kron apertures are always centered on the isophotal
        `centroid` (see `kron_aperture`).

        See the `SourceCatalog` ``aperture_mask_method`` keyword for
        options to mask neighboring sources.

        Parameters
        ----------
        kron_params : list of 2 or 3 floats
            A list of parameters used to determine the Kron aperture.
            The first item is the scaling parameter of the unscaled
            Kron radius and the second item represents the minimum
            value for the unscaled Kron radius in pixels. The optional
            third item is the minimum circular radius in pixels. If
            ``kron_params[0]`` * `kron_radius` * sqrt(`semimajor_axis`
            * `semiminor_axis`) is less than or equal to this radius,
            then the Kron aperture will be a circle with this minimum
            radius.

        name : str or `None`, optional
            The prefix name which will be used to define attribute
            names for the Kron flux and flux error. The attribute
            names ``[name]_flux`` and ``[name]_flux_err`` will store
            the photometry results. For example, these names can then
            be included in the `to_table` ``columns`` keyword list to
            output the results in the table.

        overwrite : bool, optional
            If True, overwrite the attributes ``[name]_flux`` and
            ``[name]_flux_err`` if they exist.

        aperture_mask_method : {'correct', 'mask', 'none'} or `None`, \
                optional
            The method used to handle neighboring sources in this
            photometry (see the `SourceCatalog` ``aperture_mask_method``
            keyword for the options). If `None`, the catalog's
            ``aperture_mask_method`` is used. Only the pixels summed in
            the Kron apertures are affected. The Kron apertures, and
            the Kron radius that sets their size, are always those
            measured with the catalog's ``aperture_mask_method``.
            For example, the difference between the ``'none'`` flux
            and `kron_flux` estimates the flux from neighboring
            sources within the same apertures.

        Returns
        -------
        flux, flux_err : float, `~numpy.ndarray`, or \
                         `~astropy.units.Quantity`
            The aperture fluxes and flux errors, in the units of the
            input ``data``. NaN will be returned where the aperture is
            `None` (e.g., where the source `centroid` position,
            elliptical shape parameters, or `kron_radius` are not
            finite or where the source is completely masked). NaN is
            also returned where the aperture contains no unmasked
            pixels within the data. If ``error`` was not input, then
            the flux errors are NaN.
        """
        if aperture_mask_method is not None:
            self._validate_aperture_mask_method(aperture_mask_method)

        kron_flux, kron_flux_err, _ = self._calc_kron_photometry(
            kron_params=kron_params,
            aperture_mask_method=aperture_mask_method)
        if self._data_unit is not None:
            kron_flux <<= self._data_unit
            kron_flux_err <<= self._data_unit

        if self.isscalar:
            kron_flux = kron_flux[0]
            kron_flux_err = kron_flux_err[0]

        if name is not None:
            flux_name = f'{name}_flux'
            flux_err_name = f'{name}_flux_err'
            self.add_property(flux_name, kron_flux, overwrite=overwrite)
            self.add_property(flux_err_name, kron_flux_err,
                              overwrite=overwrite)

        return kron_flux, kron_flux_err

    @cached_property
    def _kron_photometry(self):
        """
        The flux, flux error, and bitwise quality flags of the Kron
        aperture (without units) as a 2D array with columns ``(flux,
        flux_err, flags)`` and shape ``(n_labels, 3)``.

        The flags are stored as floats so that all three values can be
        kept in a single array that slices along the source axis. All of
        the flag bit values are exactly representable as floats.

        See the `SourceCatalog` ``aperture_mask_method`` keyword for
        options to mask neighboring sources.

        If the Kron aperture is `None`, then ``np.nan`` will be returned
        for the flux and flux error. This will occur where the source
        `centroid` position or elliptical shape parameters are not
        finite or where the source is completely masked.
        """
        return np.transpose(self._calc_kron_photometry(kron_params=None))

    @cached_property
    def _kron_flags(self):
        """
        The per-source bitwise quality flags from the Kron-aperture
        photometry.
        """
        return self._kron_photometry[:, 2].astype(int)

    @cached_property
    def kron_flux(self):
        """
        The flux in the Kron aperture.

        See the `SourceCatalog` ``aperture_mask_method`` keyword for
        options to mask neighboring sources.

        If the Kron aperture is `None`, then ``np.nan`` will be
        returned. This will occur where the source `centroid` position,
        elliptical shape parameters, or `kron_radius` are not finite or
        where the source is completely masked. NaN is also returned
        where the aperture contains no unmasked pixels within the data.
        """
        kron_flux = self._kron_photometry[:, 0]
        if self._data_unit is not None:
            kron_flux <<= self._data_unit
        return kron_flux

    @cached_property
    def kron_flux_err(self):
        """
        The flux error in the Kron aperture.

        See the `SourceCatalog` ``aperture_mask_method`` keyword for
        options to mask neighboring sources.

        If the Kron aperture is `None`, then ``np.nan`` will be
        returned. This will occur where the source `centroid` position,
        elliptical shape parameters, or `kron_radius` are not finite or
        where the source is completely masked. NaN is also returned
        where the aperture contains no unmasked pixels within the data.
        If ``error`` was not input, then the errors are NaN.

        The error is the quadrature sum of the input ``error`` values
        over the pixels in the Kron aperture, each weighted by its
        aperture overlap fraction, with the aperture treated as fixed.
        The aperture center, shape, and radius are themselves measured
        from the data, and the flux variation from that aperture
        uncertainty is not propagated. The error is therefore a lower
        bound. The missing contribution is negligible when the aperture
        extends into the sky background, where the source surface
        brightness at the aperture boundary is small.
        """
        kron_flux_err = self._kron_photometry[:, 1]
        if self._data_unit is not None:
            kron_flux_err <<= self._data_unit
        return kron_flux_err

    @cached_property
    @use_detcat
    def _max_circular_kron_radius(self):
        """
        The maximum circular Kron radius used as the upper limit of
        ``flux_radius``.
        """
        semimajor_sig = self._array('semimajor_axis').value
        kron_radius = self._array('kron_radius').value
        radius = semimajor_sig * kron_radius * self.kron_params[0]
        mask = radius == 0
        if np.any(mask):
            radius[mask] = self.kron_params[2]
        return radius

    @cached_property
    def _flux_radius_optimizer_args(self):
        """
        The prepared per-source inputs of the flux-radius
        root-find (see ``batch_flux_radius_prepare``), as a
        `~photutils.segmentation._batch_results.BatchFluxRadiusArgs`
        with one entry per source.

        The pixel values, mask, local background, and Kron flux are
        those of this catalog. If a ``detection_catalog`` was input,
        the centroids and the maximum radii are those of the detection
        catalog.

        A source that cannot have a solution has a zero pixel count.
        This cached property snapshots the current
        ``_aperture_mask_kwargs['flux_radius']`` settings. Changing
        them (e.g., via ``_set_semode``) after the first flux_radius
        call has no effect. The preparation is multithreaded when
        ``n_threads`` > 1.
        """
        kron_flux = np.ascontiguousarray(self._kron_photometry[:, 0],
                                         dtype=np.float64)  # unitless
        max_radius = np.ascontiguousarray(self._max_circular_kron_radius,
                                          dtype=np.float64)
        x_centroid = np.ascontiguousarray(np.atleast_1d(self.x_centroid),
                                          dtype=np.float64)
        y_centroid = np.ascontiguousarray(np.atleast_1d(self.y_centroid),
                                          dtype=np.float64)
        local_bkg = np.ascontiguousarray(self._local_background,
                                         dtype=np.float64)
        use_exact, subpixels = self._overlap_params(
            self._aperture_mask_kwargs['flux_radius'])

        # Sources with a nonfinite centroid, Kron flux, or maximum
        # radius, or a zero Kron flux, have no solution
        skip = (~np.isfinite(x_centroid) | ~np.isfinite(y_centroid)
                | ~np.isfinite(kron_flux) | ~np.isfinite(max_radius)
                | (kron_flux == 0)).astype(np.uint8)

        arrays = self._get_batch_arrays()
        return self._threaded_batch(
            batch_flux_radius_prepare,
            {'labels': self._batch_labels(), 'xcen': x_centroid,
             'ycen': y_centroid, 'local_bkg': local_bkg,
             'kronflux': kron_flux, 'max_radius': max_radius,
             'skip': skip},
            merge=_concatenate_flux_radius_args,
            data=arrays['data'], mask=arrays['mask'], segm=arrays['segm'],
            seg_method=SEG_METHOD_CODES[self.aperture_mask_method],
            use_exact=use_exact, subpixels=subpixels,
            max_aper_size=max(self._data.size, 1_000_000))

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def flux_radius(self, fraction, name=None, overwrite=False):
        """
        Calculate the circular radius that encloses the specified
        fraction of the Kron flux.

        To estimate the half-light radius, use ``fraction = 0.5``.

        The radius is measured in the ``data`` of this catalog, after
        subtracting its local background, in circular apertures centered
        on the isophotal `centroid` (also when `circular_photometry` is
        called with another ``centroid``). It encloses the given
        fraction of the `kron_flux` of this catalog. The largest radius
        that is searched is the semimajor axis of the Kron aperture (or
        its radius for a circular Kron aperture).

        If a ``detection_catalog`` was input to `SourceCatalog`, the
        radius is still measured in the ``data`` of this catalog, with
        its local background, as a fraction of its own `kron_flux`. Only
        the source `centroid` and the Kron aperture, which define the
        aperture centers and the largest radius, are taken from the
        detection catalog. The radius is therefore not the
        ``flux_radius`` of the detection catalog.

        Parameters
        ----------
        fraction : float
            The fraction of the Kron flux at which to find the circular
            radius.

        name : str or `None`, optional
            The attribute name which will be assigned to the value
            of the output array. For example, this name can then be
            included in the `to_table` ``columns`` keyword list to
            output the results in the table.

        overwrite : bool, optional
            If True, overwrite the attribute ``name`` if it exists.

        Returns
        -------
        radius : `~astropy.units.Quantity`
            The circular radius, in pixels, that encloses the specified
            fraction of the Kron flux. A scalar is returned for a
            single-source catalog. NaN is returned where no solution
            was found or where the Kron flux is zero or nonfinite.
        """
        if fraction <= 0 or fraction > 1:
            msg = 'fraction must be > 0 and <= 1'
            raise ValueError(msg)

        # Return cached result if available
        if fraction in self._flux_radius_cache:
            result = self._flux_radius_cache[fraction]
            if name is not None:
                self.add_property(name, result, overwrite=overwrite)
            return self._make_scalar(result)

        args = self._flux_radius_optimizer_args
        radius = self._threaded_batch(
            batch_flux_radius_solve,
            {'starts': args.starts, 'counts': args.counts, 'nx': args.nx,
             'ny': args.ny, 'grid_edges': args.grid_edges,
             'kronflux': args.kronflux, 'max_radius': args.max_radius},
            packed={'values': args.values},
            fraction=fraction, use_exact=args.use_exact,
            subpixels=args.subpixels)
        result = radius << u.pix
        self._flux_radius_cache[fraction] = result

        if name is not None:
            self.add_property(name, result, overwrite=overwrite)

        return self._make_scalar(result)

    def make_cutouts(self, shape, *, array=None, mode='partial',
                     fill_value=np.nan):
        """
        Make cutout arrays for each source.

        The cutout for each source will be centered at its
        `centroid` position. If a ``detection_catalog`` was input to
        `SourceCatalog`, then its `centroid` values will be used.

        Parameters
        ----------
        shape : 2-tuple
            The cutout shape along each axis in ``(ny, nx)`` order.

        array : `None` or 2D `~numpy.ndarray`, optional
            A 2D array with the same shape as the ``data`` array input
            to `~photutils.segmentation.SourceCatalog`. If `None` then
            the ``data`` array will be used. If any cutout arrays
            are not fully contained within the ``array`` array and
            ``mode='partial'`` with ``fill_value=np.nan``, then the
            input ``array`` must have a float data type.

        mode : {'partial', 'trim'}, optional
            The mode used for extracting the cutout array. In
            ``'partial'`` mode, positions in the cutout array that
            do not overlap with the large array will be filled with
            ``fill_value``. In ``'trim'`` mode, only the overlapping
            elements are returned, thus the resulting small array may be
            smaller than the requested ``shape``.

        fill_value : number, optional
            If ``mode='partial'``, the value to fill pixels in the
            extracted cutout array that do not overlap with the input
            ``array``. ``fill_value`` will be changed to have the same
            ``dtype`` as the ``array`` array, with one exception. If
            ``array`` has integer type and ``fill_value`` is ``np.nan``,
            then a `ValueError` will be raised.

        Returns
        -------
        cutouts : `~photutils.utils.CutoutImage` \
                  or list of `~photutils.utils.CutoutImage`
            The `~photutils.utils.CutoutImage` for each source. The
            cutout will be `None` where the source `centroid` position
            is not finite or where the source is completely masked. If
            a ``detection_catalog`` was input to `SourceCatalog`, then
            these are the conditions of the detection catalog.
        """
        if array is None:
            array = self._data
        elif array.shape != self._data.shape:
            msg = 'array must have the same shape as data'
            raise ValueError(msg)

        if mode not in ('partial', 'trim'):
            msg = "mode must be 'partial' or 'trim'"
            raise ValueError(msg)

        # The centroids are those of the detection catalog, if input, so
        # its mask defines the completely masked sources
        detcat = self._detection_catalog
        all_masked = (self if detcat is None else detcat)._all_masked

        cutouts = []
        for (xcen, ycen, all_masked_) in zip(np.atleast_1d(self.x_centroid),
                                             np.atleast_1d(self.y_centroid),
                                             all_masked, strict=True):

            if all_masked_ or np.any(~np.isfinite((xcen, ycen))):
                cutouts.append(None)
                continue

            cutouts.append(CutoutImage(array, (ycen, xcen), shape,
                                       mode=mode, fill_value=fill_value))

        return self._make_scalar(cutouts)


# Subclasses get their names from __init_subclass__
SourceCatalog._cached_properties = get_cached_property_names(SourceCatalog)


def __getattr__(name):
    # DEFAULT_COLUMNS is a deprecated public name for the 3.0 default
    # to_table() columns, which did not include the flags column.
    if name == 'DEFAULT_COLUMNS':
        msg = ('DEFAULT_COLUMNS was deprecated in version 3.1 and will be '
               'removed in version 4.0. Use the '
               'SourceCatalog.default_columns attribute instead.')
        warnings.warn(msg, PhotutilsDeprecationWarning, stacklevel=2)
        return ['label', 'x_centroid', 'y_centroid', 'sky_centroid',
                'bbox_xmin', 'bbox_xmax', 'bbox_ymin', 'bbox_ymax', 'area',
                'semimajor_axis', 'semiminor_axis', 'orientation',
                'eccentricity', 'min_value', 'max_value', 'segment_flux',
                'segment_flux_err', 'kron_flux', 'kron_flux_err']

    msg = f'module {__name__!r} has no attribute {name!r}'
    raise AttributeError(msg)
