# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for calculating properties of sources defined by an Aperture.
"""

import warnings
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
from functools import cached_property
from itertools import pairwise
from typing import NamedTuple

import astropy.units as u
import numpy as np
from astropy.nddata import NDData
from astropy.stats import (SigmaClip, biweight_location, biweight_midvariance,
                           mad_std)

from photutils.aperture import Aperture, SkyAperture, region_to_aperture
from photutils.aperture._batch_photometry import (FLAG_COL_BBOX_CLIPPED,
                                                  FLAG_COL_MASKED,
                                                  FLAG_COL_N_PIXELS,
                                                  FLAG_COL_NONFINITE_DATA,
                                                  FLAG_COL_NONFINITE_ERROR,
                                                  FLAG_COL_SEG,
                                                  FLAG_COL_UNCORRECTED,
                                                  FLAG_COL_VALID, N_FLAG_COLS,
                                                  batch_aperture_sums)
from photutils.aperture._batch_stats import (batch_aperture_gather,
                                             batch_biweight, batch_gini,
                                             batch_mad, batch_mean_var,
                                             batch_minmax, batch_moments,
                                             batch_order_stats,
                                             batch_sigma_clip_center,
                                             batch_sigma_clip_sum,
                                             batch_sort_values)
from photutils.aperture._common import (SCALAR_COLLAPSE_TYPES,
                                        batch_driver_inputs,
                                        collapse_scalar_value, is_sky_aperture,
                                        unpack_nddata, validate_mask_method)
from photutils.aperture._segmentation import (make_segmentation_exclusion,
                                              process_segmentation_inputs)
from photutils.aperture.core import (PixelAperture, _aperture_metadata,
                                     _update_method_subpixels_docstring)
from photutils.aperture.flags import (APERTURE_FLAGS, _counts_to_flag_bits,
                                      decode_aperture_flags)
from photutils.morphology import gini as gini_func
from photutils.utils._deprecation import (DeprecatedDimensionlessArray,
                                          create_empty_deprecated_qtable,
                                          deprecated, deprecated_getattr,
                                          deprecated_positional_kwargs)
from photutils.utils._misc import (_get_meta, deepcopy_instance,
                                   get_cached_property_names,
                                   split_masked_array)
from photutils.utils._moments import (centroid_from_moments,
                                      covariance_determinant,
                                      covariance_from_moments,
                                      eigvals_from_covariance, image_moments,
                                      inertia_tensor_from_moments,
                                      is_invalid_covariance,
                                      is_singular_covariance,
                                      orientation_from_covariance,
                                      pixel_to_sky_covariance,
                                      regularize_covariance,
                                      sky_orientation_from_covariance)
from photutils.utils._quantity_helpers import process_quantities
from photutils.utils._repr import make_repr, make_str
from photutils.utils._validation import (validate_array, validate_int,
                                         validate_mask, validate_sigma_clip,
                                         validate_table_columns)
from photutils.utils._wcs_helpers import ignore_invalid_wcs
from photutils.utils.exceptions import PhotutilsDeprecationWarning

__all__ = ['ApertureStats']

# Default table columns for the to_table() output
_DEFAULT_COLUMNS = ('id', 'x_centroid', 'y_centroid', 'sky_centroid',
                    'sum', 'sum_err', 'sum_aper_area', 'center_aper_area',
                    'min', 'max', 'mean', 'median', 'mode', 'std',
                    'mad_std', 'var', 'biweight_location',
                    'biweight_midvariance', 'fwhm', 'semimajor_axis',
                    'semiminor_axis', 'orientation', 'eccentricity',
                    'flags')


# Scale factor that converts the median absolute deviation to a robust
# estimate of the standard deviation (1 / scipy.stats.norm.ppf(0.75)).
# This must match ``astropy.stats.mad_std`` and the value in
# ``photutils.aperture._batch_stats``.
_MAD_STD_SCALE = 1.482602218505602

# The maximum total number of aperture bounding-box pixels whose packed
# pixel buffers are held in memory at once by the fast batch path. The
# packed buffers are sized by the bounding-box areas and need up to 40
# bytes per pixel (while sigma clipping), so this budget corresponds to
# about 40 MB. When the input apertures exceed this budget, the sources
# are processed in blocks and only the per-source results are kept (see
# `ApertureStats._block_edges`).
_BLOCK_MAX_PIXELS = 2**20

# The packed-buffer reduction kernels available to
# `ApertureStats._block_reduce`, as ``name: (kernel, buffers)``.
# The kernel operates on the packed ``'values'``, the per-source
# ``'sorted'`` values, or the ``'xy'`` values and cutout coordinates.
# The order satisfies ``_BLOCK_DEPENDENCIES``.
_BLOCK_REDUCTIONS = {
    'minmax': (batch_minmax, 'values'),
    'mean_var': (batch_mean_var, 'values'),
    'gini': (batch_gini, 'values'),
    'order_stats': (batch_order_stats, 'sorted'),
    'mad': (batch_mad, 'sorted'),
    'biweight': (batch_biweight, 'sorted'),
    'moments': (batch_moments, 'xy'),
    'moments_central': (batch_moments, 'xy'),
}

# The reductions whose per-source results are inputs to another
# reduction. The biweight kernel needs the median and MAD, and the
# central moments need the centroid from the raw moments.
_BLOCK_DEPENDENCIES = {
    'biweight': ('order_stats', 'mad'),
    'moments_central': ('moments',),
}

# The reductions needed by the `ApertureStats` properties, used by
# `ApertureStats.to_table` to calculate all of its columns in a single
# pass over the blocks. A property missing from this mapping is still
# calculated correctly, in its own pass.
_MOMENTS_COLUMNS = ('moments', 'cutout_centroid', 'centroid', 'x_centroid',
                    'y_centroid', 'sky_centroid', 'sky_centroid_icrs')
_MOMENTS_CENTRAL_COLUMNS = (
    'moments_central', 'covariance', 'covariance_eigvals', 'covariance_xx',
    'covariance_xy', 'covariance_yy', 'eccentricity', 'ellipse_cxx',
    'ellipse_cxy', 'ellipse_cyy', 'ellipticity', 'elongation', 'flags',
    'fwhm', 'inertia_tensor', 'orientation', 'sky_orientation',
    'semimajor_axis', 'semiminor_axis')
_BLOCK_COLUMN_REDUCTIONS = {
    'median': 'order_stats',
    'mode': 'order_stats',
    'mad_std': 'mad',
    'biweight_location': 'biweight',
    'biweight_midvariance': 'biweight',
    'gini': 'gini',
    **dict.fromkeys(_MOMENTS_COLUMNS, 'moments'),
    **dict.fromkeys(_MOMENTS_CENTRAL_COLUMNS, 'moments_central'),
}


# Remove in 4.0
_DEPRECATED_ATTRIBUTES: dict = {
    'covar_sigx2': 'covariance_xx',
    'covar_sigxy': 'covariance_xy',
    'covar_sigy2': 'covariance_yy',
    'cxx': 'ellipse_cxx',
    'cxy': 'ellipse_cxy',
    'cyy': 'ellipse_cyy',
    'data_sumcutout': 'data_sum_cutout',
    'error_sumcutout': 'error_sum_cutout',
    'get_id': 'select_id',
    'get_ids': 'select_ids',
    'semimajor_sigma': 'semimajor_axis',
    'semiminor_sigma': 'semiminor_axis',
    'xcentroid': 'x_centroid',
    'ycentroid': 'y_centroid',
}


class _BatchGather(NamedTuple):
    """
    Container for the fast Cython batch-driver results shared by
    `ApertureStats._fast_gather` and `ApertureStats._fast_sum`.

    Each instance populates only the fields relevant to its footprint,
    and the remaining fields are `None` or empty:

    * center-value gather (``_fast_gather``): ``values``, ``local_x``,
      ``local_y``, ``starts``, ``counts``, ``overlap``, and
      ``flag_counts``, plus ``sorted_values`` (the packed
      ascending-sorted surviving values) when sigma clipping is
      applied

    * ``sum_method`` gather (``_fast_sum``): ``sum_aper``, ``var_aper``,
      ``sum_area``, ``overlap``, and ``flag_counts``, plus ``starts``
      for an unmerged gather. The packed member buffers
      (``sum_values``, ``sum_fracs``, ``sum_errsq``, and
      ``sum_counts``) hold data only inside the driver call while
      sigma clipping is applied and are `None` or empty afterward
    """

    values: np.ndarray = None
    local_x: np.ndarray = None
    local_y: np.ndarray = None
    starts: np.ndarray = None
    counts: np.ndarray = None
    sum_aper: np.ndarray = None
    var_aper: np.ndarray = None
    sum_area: np.ndarray = None
    overlap: np.ndarray = None
    sum_values: np.ndarray = None
    sum_fracs: np.ndarray = None
    sum_errsq: np.ndarray = None
    sum_counts: np.ndarray = None
    flag_counts: np.ndarray = None
    sorted_values: np.ndarray = None


# Public attributes that are never collapsed to a scalar for a scalar
# instance because they describe the whole object rather than a single
# per-source value (see ``ApertureStats.__getattribute__``). Any new
# public attribute that is a list, tuple, ndarray, or SkyCoord but is
# not a per-source value must be added here, otherwise a length-1 value
# will be silently collapsed to its first element for a scalar instance.
_SCALAR_EXCLUDE = frozenset({'default_columns', 'isscalar', 'labels',
                             'n_positions', 'properties',
                             'segmentation_image'})


@_update_method_subpixels_docstring
class ApertureStats:
    # numpydoc ignore: PR01,PR02,PR04,PR07
    """
    Class to create a catalog of statistics for pixels within an
    aperture.

    Note that this class returns the statistics of the input
    ``data`` values within the aperture. It does not convert data
    in surface brightness units to flux or counts. Conversion from
    surface-brightness units should be performed before using this
    class.

    Parameters
    ----------
    data : 2D `~numpy.ndarray`, `~astropy.units.Quantity`, \
            `~astropy.nddata.NDData`
        The 2D array from which to calculate the source properties.
        For accurate source properties, ``data`` should be
        background-subtracted. Nonfinite ``data`` values (NaN and inf)
        are automatically masked. If ``data`` is a
        `~numpy.ma.MaskedArray` or an `~astropy.utils.masked.Masked`
        array, its mask is combined with the input ``mask``. If ``data``
        is an `~astropy.nddata.NDData` object, its ``mask``, ``wcs``,
        unit, and uncertainty are used. The ``error``, ``mask``, and
        ``wcs`` keywords are then ignored, and an
        `~astropy.utils.exceptions.AstropyUserWarning` is issued for
        each one that is input. The uncertainty is used as ``error``
        only if it is a `~astropy.nddata.StdDevUncertainty`. Any other
        uncertainty type is ignored. Like the ``wcs`` keyword, a ``wcs``
        attribute must be a two-dimensional celestial WCS. An invalid
        ``wcs`` attribute is deprecated and is ignored for a pixel
        aperture.

    aperture : `~photutils.aperture.Aperture` or supported `~regions.Region`
        The aperture or region to apply to the data. The aperture
        or region object may contain more than one position. If the
        input ``aperture`` is a `~photutils.aperture.SkyAperture` or
        `~regions.SkyRegion` object, then a WCS must be input using
        the ``wcs`` keyword. Region objects are converted to aperture
        objects.

    error : 2D `~numpy.ndarray` or `~astropy.units.Quantity`, optional
        The total error array corresponding to the input ``data``
        array. ``error`` is assumed to include *all* sources of
        error, including the Poisson error of the sources (see
        `~photutils.utils.calc_total_error`). ``error`` must have
        the same shape as the input ``data``. If ``data`` is a
        `~astropy.units.Quantity` array then ``error`` must be a
        `~astropy.units.Quantity` array (and vice versa) with identical
        units. Nonfinite ``error`` values (NaN and +/- inf) are not
        automatically masked, unless they are at the same position of
        nonfinite values in the input ``data`` array. Such pixels can
        be masked using the ``mask`` keyword.

    mask : 2D `~numpy.ndarray` (bool), optional
        A boolean mask with the same shape as ``data`` where a `True`
        value indicates the corresponding element of ``data`` is masked.
        Masked data are excluded from all calculations. Nonfinite
        values (NaN and inf) in the input ``data`` are automatically
        masked.

    wcs : WCS object or `None`, optional
        A world coordinate system (WCS) transformation that
        supports the `astropy shared interface for WCS
        <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_ (e.g.,
        `astropy.wcs.WCS`, `gwcs.wcs.WCS`). The WCS must be a
        two-dimensional celestial WCS. An invalid WCS is deprecated and
        is ignored for a pixel aperture. ``wcs`` is required if the
        input ``aperture`` is a `~photutils.aperture.SkyAperture` or
        `~regions.SkyRegion` object. If `None`, then all sky-based
        properties will be set to `None`.

    sigma_clip : `None` or `astropy.stats.SigmaClip` instance, optional
        A `~astropy.stats.SigmaClip` object that defines the sigma
        clipping parameters. If `None` then no sigma clipping will
        be performed.

    sum_method : {'exact', 'center', 'subpixel'}, optional
        The method used to determine the pixel weights (the fraction
        of the pixel area covered by the aperture). This method
        is used only for calculating the ``sum``, ``sum_err``,
        ``sum_aper_area``, ``data_sum_cutout``, and ``error_sum_cutout``
        properties. All other properties use the "center" aperture mask
        method. The following methods are available:

        <method_bullets>

    <subpixels_description>

    ddof : int, optional
        The delta degrees of freedom used when computing the ``var``
        and ``std`` properties. The divisor used in the calculation
        is ``N - ddof``, where ``N`` is the number of unmasked pixels
        within the aperture. The default is ``ddof=0``, which gives the
        population variance and standard deviation. Use ``ddof=1`` to
        obtain the sample (unbiased) variance and standard deviation.
        This keyword affects only the ``var`` and ``std`` properties.
        All other properties are unaffected, including the ``mean_err``
        and ``median_err`` standard errors, which are always computed
        using the sample standard deviation. Apertures with ``N <=
        ddof`` unmasked pixels have an undefined ``var`` and ``std`` and
        are set to NaN.

    local_bkg : float, `~numpy.ndarray`, `~astropy.units.Quantity`, or \
            `None`, optional
        The per-pixel local background values to subtract from the data
        before performing measurements. If input as an array, the order
        of ``local_bkg`` values corresponds to the order of the input
        ``aperture`` positions. ``local_bkg`` must have the same length
        as the input ``aperture`` or must be a scalar value, which
        will be broadcast to all apertures. If `None`, then no local
        background subtraction is performed. If the input ``data`` has
        units, then ``local_bkg`` must be a `~astropy.units.Quantity`
        with the same units. A `ValueError` is raised if ``local_bkg``
        contains any nonfinite values (NaN or inf).

    <segmentation_descriptions>

    n_threads : int, optional
        The number of threads to use to gather the aperture pixel
        values, compute the aperture sums, and reduce the per-source
        statistics (e.g., the sorts, order statistics, robust
        estimators, and moments). The default is 1 (no multithreading).
        When ``n_threads`` > 1, the aperture positions are divided
        into chunks and processed concurrently. The per-source
        results are independent, so they are identical to the
        single-threaded computation. The underlying kernels release
        the Python global interpreter lock (GIL), so multithreading
        can significantly speed up the statistics for many aperture
        positions. Multithreading is used only on the fast batch code
        path. Otherwise, the computation is serial.

    See Also
    --------
    photutils.aperture.AperturePhotometry : Aperture fluxes,
        uncertainties, unmasked overlap areas, and quality flags.
    photutils.segmentation.SourceCatalog : Photometry and
        morphological properties of sources defined by a
        segmentation image.

    Notes
    -----
    ``data`` should be background-subtracted for accurate source
    properties. In addition to global background subtraction, local
    background subtraction can be performed using the ``local_bkg``
    keyword values.

    `~regions.Region` objects are converted to `Aperture` objects using
    the :func:`region_to_aperture` function.

    The returned statistics are measured for the pixels within the
    input aperture at its input position. This class does not change
    the position of the input aperture. This class returns the centroid
    value of the pixels within the input aperture, but the input
    aperture is not recentered at the measured centroid position
    when making the measurements. If desired, you can create a new
    `Aperture` object using the measured centroid and then rerun
    `~photutils.aperture.ApertureStats`.

    All properties other than the sum-related ones described below are
    calculated using the "center" aperture-mask method, which assigns
    aperture weights of either 0 or 1, so the ``data`` pixel values
    are used directly and without weighting. This choice reflects a
    fundamental limitation because, unlike the mean or variance, order
    statistics (``min``, ``max``, ``median``) and robust estimators
    (``mad_std``, ``biweight_location``, ``biweight_midvariance``) have
    no standard, unambiguous definition for pixels with fractional
    (partial) aperture weights. Accordingly, these quantities cannot be
    rigorously computed from a weighted aperture footprint.

    The input ``sum_method`` and ``subpixels`` keywords are
    used to determine the aperture-mask method only for the
    sum-related properties: ``sum``, ``sum_err``, ``sum_aper_area``,
    ``data_sum_cutout``, and ``error_sum_cutout`` (also listed in the
    ``SUM_FOOTPRINT_PROPERTIES`` class attribute). All other properties,
    including ``mean``, ``median``, ``std``, and the morphological
    properties, always use the "center" aperture-mask method regardless
    of ``sum_method``. The default is ``sum_method='exact'``, which
    produces exact aperture-weighted photometry.

    The centroid and the morphological (shape) properties are calculated
    from image moments of the ``data`` values, including negative
    values. This differs from `~photutils.segmentation.SourceCatalog`,
    which sets negative values to zero for these properties. A source
    segment contains only pixels above the detection threshold, so
    its few negative values can safely be ignored. In contrast, the
    sky pixels within an aperture on background-subtracted data are
    negative about half of the time. Including them lets the positive
    and negative noise cancel on average, which keeps the centroid and
    the shape properties nearly unbiased. Setting them to zero would
    leave a positive noise pedestal across the aperture that pulls
    the centroid toward the aperture center and inflates the measured
    source size. The cost is that the image moments of a faint source
    can be too noisy to define a shape. If the net flux within the
    aperture is not positive, the ``'undefined_shape'`` flag is set.
    If the second-order moments are not positive semidefinite, the
    covariance-derived shape properties are NaN.

    The `flags` property reports quality conditions from both the
    "center"-method footprint and the ``sum_method`` footprint (see the
    `flags` docstring for the per-bit details).

    The calculated statistics are always float64, regardless of the
    input ``data`` dtype (`~astropy.units.Quantity` values with float64
    dtype if the input ``data`` has units). The compiled code reads
    C-contiguous ``data`` and ``error`` arrays directly, without a
    copy, when they are both float32 or both float64 (or when ``data``
    is float32 or float64 and no ``error`` is input). Otherwise they
    are converted to C-contiguous copies (float32 if every array is a
    floating-point array of at most 4 bytes per value, and float64
    otherwise), which are kept for the lifetime of the
    `ApertureStats` object. All calculations are performed in
    float64, so float32 inputs give the same results as the same values
    input as float64 (to within floating-point rounding).

    The pixel values within the apertures are gathered into temporary
    buffers. When the input contains many or large apertures, the
    sources are processed in blocks so that the size of these buffers
    does not grow with the number of sources. The results are identical.

    Examples
    --------
    >>> from astropy.table import QTable
    >>> from photutils.psf import GaussianPRF
    >>> from photutils.simulation import make_gaussian_noise, make_image
    >>> from photutils.aperture import CircularAperture, ApertureStats

    >>> sources = QTable({'x': [25, 90, 150, 160],
    ...                   'y': [40, 60, 25, 70],
    ...                   'flux': [5600, 50000, 8500, 12000],
    ...                   'x_fwhm': [12, 19, 7, 36],
    ...                   'y_fwhm': [6, 11, 7, 6],
    ...                   'theta': [20, 60, 0, 145]})
    >>> data = make_image((100, 200), GaussianPRF(), sources)
    >>> data += make_gaussian_noise(data.shape, sigma=5.0, rng=0)
    >>> aper = CircularAperture((150, 25), 8)
    >>> aperstats = ApertureStats(data, aper)
    >>> print(aperstats.x_centroid)
    149.98975895584113
    >>> print(aperstats.y_centroid)
    24.971992124354305
    >>> print(aperstats.centroid)
    [149.98975896  24.97199212]

    >>> print(aperstats.mean, aperstats.median)
    42.89561249056738 26.789736756640565

    >>> print(aperstats.std)
    39.60634506173324

    >>> print(aperstats.sum)
    8306.35752045137

    >>> print(aperstats.sum_aper_area)
    201.0619298297468 pix2

    >>> # More than one aperture position
    >>> aper2 = CircularAperture(((150, 25), (90, 60)), 10)
    >>> aperstats2 = ApertureStats(data, aper2)
    >>> print(aperstats2.x_centroid)
    [149.98204553  89.97798648]
    >>> print(aperstats2.sum)
    [ 8626.12477818 35039.2287265 ]
    """

    # Properties computed using the ``sum_method`` aperture-mask
    # footprint (set by the ``sum_method``/``subpixels`` keywords).
    # All other properties use the "center" aperture-mask method.
    SUM_FOOTPRINT_PROPERTIES = ('sum', 'sum_err', 'sum_aper_area',
                                'data_sum_cutout', 'error_sum_cutout')

    # Cached properties that are not per-source sliceable: the packed
    # gather buffers and their reductions. ``__getitem__`` drops these
    # from the sliced object, which recomputes them lazily from its
    # sliced inputs. Any new cached property backed by the packed batch
    # buffers must be added here, otherwise slicing will attempt to
    # index the packed buffer per source and fail or corrupt it.
    _NON_SLICEABLE_CACHES = frozenset({
        '_batch_inputs', '_fast_gather', '_fast_sum', '_sorted_values',
        '_order_stats', '_minmax', '_mean_var', '_mad', '_biweight',
        '_gini', '_fast_cutouts_center', '_block_edges',
        '_center_gather_meta'})

    def __init__(self, data, aperture, *, error=None, mask=None, wcs=None,
                 sigma_clip=None, sum_method='exact', subpixels=5, ddof=0,
                 local_bkg=None, segmentation_image=None, labels=None,
                 mask_method='none', n_threads=1):

        # Remove in 4.0, and validate the wcs instead. An invalid wcs
        # is ignored unless it is needed to convert a sky aperture.
        wcs_required = is_sky_aperture(aperture)
        if isinstance(data, NDData):
            # The wcs keyword is ignored for NDData input.
            ignore_invalid_wcs(wcs)
            data, error, mask, wcs = unpack_nddata(
                data, error, mask, wcs, wcs_required=wcs_required)
        else:
            wcs = ignore_invalid_wcs(wcs, required=wcs_required)

        data, mask = split_masked_array(data, mask)
        inputs = (data, error, local_bkg)
        names = ('data', 'error', 'local_bkg')
        inputs, unit = process_quantities(inputs, names)
        (data, error, local_bkg) = inputs

        self._data = validate_array(data, 'data')
        self._data_unit = unit
        self._validate_aperture(aperture)
        aperture_meta = _aperture_metadata(aperture)  # use input aperture

        # Convert region to aperture if necessary
        if not isinstance(aperture, Aperture):
            aperture = region_to_aperture(aperture)
        if isinstance(aperture, SkyAperture) and wcs is None:
            msg = 'A wcs is required when using a SkyAperture'
            raise ValueError(msg)
        self.aperture = aperture

        data_shape = self._data.shape
        self._error = validate_array(error, 'error', shape=data_shape)
        self._mask = validate_array(validate_mask(mask), 'mask',
                                    shape=data_shape)
        self._wcs = wcs

        self.sigma_clip = validate_sigma_clip(sigma_clip)

        # Validate the mask-method keywords here so that an invalid
        # value is reported at construction rather than at the first
        # access of a measured property, far from its cause.
        validate_mask_method(sum_method, subpixels,
                             method_name='sum_method')
        self.sum_method = sum_method
        self.subpixels = subpixels

        self.ddof = validate_int(ddof, 'ddof', minimum=0)
        self.n_threads = validate_int(n_threads, 'n_threads')
        self._block_max_pixels = _BLOCK_MAX_PIXELS
        # The per-source results calculated by `_block_reduce`, keyed by
        # reduction name. The dict is created here, not lazily, so that
        # threads calculating different properties concurrently share
        # the same dict (a lazily created dict could be replaced by a
        # second thread before the first stored its results in it).
        self._block_cache = {}

        self._local_bkg = np.zeros(self.n_positions)  # no local bkg
        if local_bkg is not None:
            local_bkg = validate_array(np.atleast_1d(local_bkg), 'local_bkg',
                                       ndim=1)

            n_local_bkg = len(local_bkg)
            if n_local_bkg not in (1, self.n_positions):
                msg = ('local_bkg must be scalar or have the same length '
                       'as the input aperture')
                raise ValueError(msg)
            local_bkg = np.broadcast_to(local_bkg, self.n_positions)

            if np.any(~np.isfinite(local_bkg)):
                msg = ('local_bkg must not contain any nonfinite '
                       '(e.g., inf or NaN) values')
                raise ValueError(msg)
            self._local_bkg = local_bkg  # always an iterable

        self._ids = np.arange(self.n_positions) + 1
        self.default_columns = list(_DEFAULT_COLUMNS)

        self.meta = _get_meta()
        self.meta.update(aperture_meta)

        # Validate the segmentation-masking inputs and resolve the
        # per-aperture source labels.
        self.segmentation_image = segmentation_image
        self.labels = labels
        self.mask_method = mask_method
        seg_positions = np.atleast_2d(self._pixel_aperture.positions)
        (self._segmentation,
         self._seg_labels) = process_segmentation_inputs(
            segmentation_image, labels, mask_method,
            seg_positions, self._data.shape)

    @staticmethod
    def _validate_aperture(aperture):
        try:
            # regions is an optional dependency
            from regions import Region
            aper_types = (Aperture, Region)
        except ImportError:
            aper_types = Aperture

        if not isinstance(aperture, aper_types):
            msg = 'aperture must be an Aperture or Region object'
            raise TypeError(msg)
        return aperture

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # The cached-property names are found once, when the class is
        # created, so the class is never modified while other threads
        # may read it
        cls._cached_properties = get_cached_property_names(cls)

    @property
    def properties(self):
        """
        A sorted list of the names of the built-in per-source
        properties.

        The ``id`` property is not included.
        """
        cached_properties = [name for name in self._cached_properties
                             if not name.startswith('_')]
        # isscalar and n_positions are scalar values for the whole
        # object, not per-source values, so they are not valid table
        # columns
        cached_properties.remove('isscalar')
        cached_properties.remove('n_positions')
        cached_properties.sort()
        return cached_properties

    def __getitem__(self, index):
        if self.isscalar:
            msg = (f'A scalar {self.__class__.__name__!r} object cannot '
                   'be indexed')
            raise TypeError(msg)

        newcls = object.__new__(self.__class__)

        # Attributes defined in __init__ that are copied directly to the
        # new class
        init_attr = ('_data', '_data_unit', '_error', '_mask', '_wcs',
                     'sigma_clip', 'sum_method', 'subpixels', 'ddof',
                     'n_threads', '_block_max_pixels', 'default_columns',
                     'meta', '_segmentation', 'segmentation_image',
                     'mask_method')
        for attr in init_attr:
            setattr(newcls, attr, getattr(self, attr))
        newcls._block_cache = {}

        # aperture determines isscalar (needed below)
        newcls.aperture = self.aperture[index]

        # Keep _ids as a 1D array so a scalar instance's id is always
        # backed by a length-1 iterable (see the id property).
        newcls._ids = np.atleast_1d(self._ids[index])

        # Slice the per-aperture segmentation labels. Both the input
        # ``labels`` and the resolved ``_seg_labels`` have one entry per
        # aperture, so the sliced object reports the labels of the
        # apertures it actually contains.
        if self.labels is None:
            newcls.labels = None
        else:
            newcls.labels = np.atleast_1d(self.labels)[index]
        if self._seg_labels is None:
            newcls._seg_labels = None
        else:
            newcls._seg_labels = np.atleast_1d(self._seg_labels[index])

        # Slice evaluated cached-property objects. The instance dict is
        # copied into the set in one step, not iterated through a keys
        # view, because another thread may add a cached property to it
        # at the same time.
        keys = set(self.__dict__) & set(self._cached_properties)
        keys.add('_local_bkg')  # iterable defined in __init__
        # The packed gather buffers and their reductions are not
        # per-source sliceable. The sliced object recomputes them
        # lazily from its sliced inputs.
        keys -= self._NON_SLICEABLE_CACHES
        for key in keys:
            value = self.__dict__[key]

            # Do not insert attributes that are always scalar (e.g.,
            # isscalar, n_positions), i.e., not an array/list for each
            # source
            if np.isscalar(value):
                continue

            try:
                # Keep most _<attrs> as length-1 iterables
                if (newcls.isscalar and key.startswith('_')
                        and key != '_pixel_aperture'):
                    if isinstance(value, np.ndarray):
                        val = value[:, np.newaxis][index]
                    else:
                        val = [value[index]]
                else:
                    val = value[index]
            except TypeError:
                # Apply fancy indices (e.g., array/list or bool mask) to
                # lists.
                # See https://numpy.org/doc/stable/release/1.20.0-notes.html
                # #arraylike-objects-which-do-not-define-len-and-getitem
                arr = np.empty(len(value), dtype=object)
                arr[:] = list(value)
                val = arr[index].tolist()

            newcls.__dict__[key] = val
        return newcls

    def __repr__(self):
        return make_repr(self, 'n_positions', brackets=True)

    def __str__(self):
        return make_str(self, 'n_positions')

    def __len__(self):
        if self.isscalar:
            msg = f'Scalar {self.__class__.__name__!r} object has no len()'
            raise TypeError(msg)
        return self.n_positions

    def __iter__(self):
        for item in range(len(self)):
            yield self.__getitem__(item)

    # Remove in 4.0
    def __getattr__(self, name):
        return deprecated_getattr(self, name, _DEPRECATED_ATTRIBUTES,
                                  since='3.0', until='4.0')

    def __getattribute__(self, name):
        # Collapse the leading position axis of the public per-source
        # output attributes to a scalar when a single scalar aperture
        # position is input (e.g., ``CircularAperture((10, 20), r=5)``).
        # The scalar conversion is applied centrally here instead of
        # being repeated on each individual property (see ``_array`` for
        # the array-preserving accessor used by the table-building and
        # flag-decoding machinery).
        value = super().__getattribute__(name)
        if (not name.startswith('_')
                and name not in _SCALAR_EXCLUDE
                and isinstance(value, SCALAR_COLLAPSE_TYPES)
                and self.isscalar):
            return collapse_scalar_value(value)
        return value

    def _array(self, name):
        """
        Return the per-source attribute ``name`` with a leading (source)
        axis, so that the table-building and flag-decoding machinery
        always operates on arrays regardless of whether the instance is
        scalar.

        For a nonscalar instance this returns the attribute unchanged.
        For a scalar instance the value is first read through the normal
        attribute access, which applies the scalar collapse performed by
        `__getattribute__` (e.g., ``moments`` becomes a ``(4, 4)`` array
        and ``centroid`` a length-2 array). A single leading length-1
        axis is then restored (``ndarray`` values are reshaped, while
        other objects are wrapped in a length-1 list).

        Reading the collapsed value rather than the raw stored value
        is important. A per-source value can be stored either with
        its leading length-1 axis intact (when computed directly
        for a scalar instance) or with that axis already removed
        (when a multisource value is cached and then sliced to a
        scalar via ``__getitem__``). Going through the scalar collapse
        normalizes both cases to the same shape, so this method is
        robust regardless of how the value was produced.
        """
        value = getattr(self, name)
        if not self.isscalar:
            return value
        if isinstance(value, np.ndarray):
            return value[np.newaxis, ...]
        return [value]

    @cached_property
    def isscalar(self):
        """
        Whether the instance is scalar (e.g., a single aperture
        position).
        """
        return self._pixel_aperture.isscalar

    def copy(self):
        """
        Return a deep copy of this object.

        Returns
        -------
        result : `ApertureStats`
            A deep copy of this object.
        """
        return deepcopy(self)

    def __deepcopy__(self, memo):
        # Other threads may add cached properties and block-reduction
        # results while the copy runs
        return deepcopy_instance(self, memo, cache_names=('_block_cache',))

    @cached_property
    def _null_object(self):
        """
        Return `None` values.
        """
        return np.array([None] * self.n_positions)

    @cached_property
    def _null_value(self):
        """
        Return np.nan values.
        """
        values = np.empty(self.n_positions)
        values.fill(np.nan)
        return values

    @property
    def id(self):
        """
        The aperture identification number(s).
        """
        return self._ids

    @property
    @deprecated('3.1', alternative="the 'id' attribute", until='4.0',
                obj_type='attribute')
    def ids(self):
        """
        The aperture identification number(s).
        """
        return self.id

    def select_id(self, id_num):
        """
        Return a new `ApertureStats` object for the input ID number
        only.

        Parameters
        ----------
        id_num : int
            The aperture ID number.

        Returns
        -------
        result : `ApertureStats`
            A new `ApertureStats` object containing only the source with
            the input ID number.

        Raises
        ------
        TypeError
            If this is a scalar `ApertureStats` object, which cannot be
            indexed.

        ValueError
            If the input ID number is not a valid source ID number.
        """
        return self.select_ids(id_num)

    def select_ids(self, id_nums):
        """
        Return a new `ApertureStats` object for the input ID numbers
        only.

        Parameters
        ----------
        id_nums : int, list, tuple, or `~numpy.ndarray` of int
            The aperture ID number(s).

        Returns
        -------
        result : `ApertureStats`
            A new `ApertureStats` object containing only the sources with
            the input ID numbers.

        Raises
        ------
        TypeError
            If this is a scalar `ApertureStats` object, which cannot be
            indexed.

        ValueError
            If any input ID number is not a valid source ID number.
        """
        if self.isscalar:
            msg = (f'A scalar {self.__class__.__name__!r} object cannot '
                   'be indexed')
            raise TypeError(msg)

        for id_num in np.atleast_1d(id_nums):
            if id_num not in self._array('id'):
                msg = f'{id_num} is not a valid source ID number'
                raise ValueError(msg)

        sorter = np.argsort(self.id)
        indices = sorter[np.searchsorted(self.id, id_nums, sorter=sorter)]
        return self[indices]

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def to_table(self, *, columns=None):
        """
        Create a `~astropy.table.QTable` of source properties.

        Parameters
        ----------
        columns : str, list of str, `None`, optional
            Names of columns, in order, to include in the output
            `~astropy.table.QTable`. The allowed column names are
            ``'id'`` and the names in the `properties` attribute,
            except for the 2D cutout properties (``data_cutout``,
            ``data_sum_cutout``, and ``error_sum_cutout``). If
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
            # id is not included in self.properties because it is not
            # a cached property
            allowed_columns = set(self.properties) | set(self.default_columns)
            # The deprecated inertia_tensor is not a cached property
            allowed_columns.add('inertia_tensor')
            # Remove 2D cutout images from the allowed columns
            allowed_columns = {col for col in allowed_columns
                               if '_cutout' not in col}

            deprecated_names = _DEPRECATED_ATTRIBUTES.copy()
            # These are not valid column names, but are deprecated
            # attributes that are still accessible in 3.x. They will be
            # removed in 4.0.
            invalid = ('data_sumcutout', 'error_sumcutout', 'get_id',
                       'get_ids')
            for name in invalid:
                deprecated_names.pop(name)

            table_columns = validate_table_columns(
                columns, allowed_columns, deprecated_names=deprecated_names)

        # Replace with QTable in 4.0
        tbl = create_empty_deprecated_qtable(
            _DEPRECATED_ATTRIBUTES, since='3.0', until='4.0')

        tbl.meta.update(self.meta)  # keep tbl.meta type

        if self._block_edges is not None:
            # Calculate the reductions needed by all of the columns in a
            # single pass over the blocks. Columns that do not use the
            # center gather (e.g., 'sum') do not start a pass.
            reductions = {_BLOCK_COLUMN_REDUCTIONS[column]
                          for column in table_columns
                          if column in _BLOCK_COLUMN_REDUCTIONS}
            if reductions:
                self._block_reduce(reductions)

        for column in table_columns:
            values = getattr(self, column)

            # The dimensionless shape ratios are Quantity columns
            # until 4.0
            if isinstance(values, DeprecatedDimensionlessArray):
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
    def n_positions(self):
        """
        The number of positions for the input aperture.
        """
        if self.isscalar:
            return 1
        return len(self._pixel_aperture)

    @property
    @deprecated('3.1', alternative="the 'n_positions' attribute",
                until='4.0', obj_type='attribute')
    def n_apertures(self):
        """
        The number of positions for the input aperture.
        """
        return self.n_positions

    @cached_property
    def _pixel_aperture(self):
        """
        The input aperture as a PixelAperture.
        """
        if isinstance(self.aperture, SkyAperture):
            return self.aperture.to_pixel(self._wcs)
        return self.aperture

    @cached_property
    def _batch_inputs(self):
        """
        The validated inputs for the fast Cython batch driver, or `None`.

        Returns an ``(inputs, local_bkg, clip_spec)`` tuple of the
        driver inputs shared by the center-value and ``sum_method``
        gathers (a `~photutils.aperture._common.BatchInputs`, see
        `_fast_gather` and `_fast_sum`), the contiguous local background
        values, and the fast sigma-clip specification (`None` when no
        clipping is performed).

        `None` is returned (and the mask-based code path is used) when
        the aperture or inputs are not supported by the batch driver,
        for example when an unsupported ``sigma_clip`` is used, the
        aperture does not opt in to the batch driver, or the data/mask
        dtypes are not supported. The set of supported inputs matches
        `~photutils.aperture.PixelAperture._batch_photometry`.
        """
        # A non-None sigma_clip is only supported when it maps to the
        # fast clipping kernel. Otherwise fall back to the mask path.
        clip_spec = self._fast_clip_spec()
        if self.sigma_clip is not None and clip_spec is None:
            return None

        # The overlap method of the inputs is the ``sum_method``. The
        # center-value gather always uses the "center" method.
        inputs = batch_driver_inputs(
            self._pixel_aperture, self._data, error=self._error,
            mask=self._mask, method=self.sum_method,
            subpixels=self.subpixels, segmentation=self._segmentation,
            labels=self._seg_labels, mask_method=self.mask_method)
        if inputs is None:
            return None

        local_bkg = np.ascontiguousarray(self._local_bkg, dtype=np.float64)
        return inputs, local_bkg, clip_spec

    @cached_property
    def _fast_gather(self):
        """
        The fast Cython "center"-method value gather, or `None`.

        When supported, this walks each aperture bounding box once and
        returns a packed buffer of the unmasked "center"-method pixel
        values (and their cutout coordinates). The higher-tier
        statistics (order statistics and image moments) are reduced
        lazily from this buffer. The ``sum_method`` aperture sum, error
        variance, and area are computed separately and lazily by
        `_fast_sum`, so they are not paid for unless requested.

        When a supported ``sigma_clip`` is set, the packed center buffer
        is sigma-clipped per source before being returned, so the
        downstream reductions operate on the clipped data transparently.

        `None` is returned (and the mask-based code path is used) when
        the fast batch driver is unavailable (see `_batch_inputs`).

        The result is a `_BatchGather` with the center-value fields
        (``values``, ``local_x``, ``local_y``, ``starts``, ``counts``),
        ``overlap``, and ``flag_counts`` populated. The ``sum_method``
        fields are `None`.

        When ``n_threads`` > 1, the positions are divided into chunks
        that are gathered (and sigma clipped) concurrently and then
        merged (see `_merge_center_gathers`).
        """
        if self._batch_inputs is None:
            return None
        return self._gather_center(slice(None))

    def _gather_center(self, index):
        """
        Gather (and sigma clip) the packed "center"-method buffers for
        the sources selected by the slice ``index``.

        See `_fast_gather` for the returned `_BatchGather`.
        """
        inputs, local_bkg, clip_spec = self._batch_inputs
        positions, local_bkg, labels_arr = self._index_sources(
            index, inputs.positions, local_bkg, inputs.labels)

        # The batch kernels always exclude nonfinite ``data`` values
        # (``mask_nonfinite=1``). This matches the mask-based path,
        # which masks nonfinite data before any segmentation
        # correction.
        def gather_chunk(pos, bkg, labels):
            (values, lx, ly, starts, counts, overlap,
             flag_counts) = batch_aperture_gather(
                inputs.data, inputs.mask, pos, inputs.shape_code,
                inputs.params, inputs.ext_x, inputs.ext_y, inputs.off_x,
                inputs.off_y, local_bkg=bkg,
                segmentation=inputs.segmentation, labels=labels,
                seg_method=inputs.seg_method, mask_nonfinite=1)
            gather = _BatchGather(values=values, local_x=lx, local_y=ly,
                                  starts=starts, counts=counts,
                                  overlap=overlap, flag_counts=flag_counts)

            if clip_spec is not None:
                gather = self._apply_center_clip(gather, clip_spec)
            return gather

        chunks = self._batch_chunks(positions, local_bkg, labels_arr)
        if chunks is None:
            return gather_chunk(positions, local_bkg, labels_arr)

        with ThreadPoolExecutor(max_workers=len(chunks[0])) as executor:
            gathers = list(executor.map(gather_chunk, *chunks))
        return self._merge_center_gathers(gathers)

    @cached_property
    def _fast_sum(self):
        """
        The fast Cython ``sum_method`` aperture gather, or `None`.

        When supported, this walks each aperture bounding box once and
        returns the ``sum_method`` aperture sum, error variance, and
        area. This is computed only when the ``sum``, ``sum_err``,
        ``sum_aper_area``, or ``flags`` properties are requested, so the
        more expensive exact/subpixel overlap fractions are not
        evaluated for the value-statistics-only use cases.

        When a supported ``sigma_clip`` is set, the packed ``sum_method``
        members are sigma-clipped per source and the aperture sum,
        variance, and area are recomputed over the survivors.

        `None` is returned (and the mask-based code path is used) when
        the fast batch driver is unavailable (see `_batch_inputs`).

        The result is a `_BatchGather` with the ``sum_aper``,
        ``var_aper``, ``sum_area``, ``starts``, ``overlap``, and
        ``flag_counts`` fields populated. The center-value fields are
        `None`.

        When ``n_threads`` > 1 or the sources are processed in more than
        one block (see `_block_edges`), the per-chunk results are merged
        and only the flat per-source outputs are kept (see
        `_merge_sum_gathers`), so ``starts`` is `None`.
        """
        if self._batch_inputs is None:
            return None
        edges = self._block_edges
        if len(edges) == 2:
            return self._gather_sum(slice(None))
        # Only the flat per-source outputs are kept from each block
        return self._merge_sum_gathers(
            [self._gather_sum(slice(i0, i1)) for i0, i1 in pairwise(edges)])

    def _gather_sum(self, index):
        """
        Gather (and sigma clip) the ``sum_method`` aperture sums for the
        sources selected by the slice ``index``.

        See `_fast_sum` for the returned `_BatchGather`.
        """
        inputs, local_bkg, clip_spec = self._batch_inputs
        positions, local_bkg, labels_arr = self._index_sources(
            index, inputs.positions, local_bkg, inputs.labels)

        emit_sum = 1 if clip_spec is not None else 0

        def sum_chunk(pos, bkg, labels):
            # The gather path derives its outside-weight flag elsewhere,
            # so the driver's per-source indicator is not used here.
            result = batch_aperture_sums(
                inputs.data, inputs.error, inputs.mask, pos,
                inputs.shape_code, inputs.params, inputs.ext_x,
                inputs.ext_y, inputs.off_x, inputs.off_y, inputs.use_exact,
                inputs.subpixels, segmentation=inputs.segmentation,
                labels=labels, seg_method=inputs.seg_method, local_bkg=bkg,
                emit_sum=emit_sum, mask_nonfinite=1)
            (sums, sum_var, area, overlap, starts, sum_values, sum_fracs,
             sum_errsq, scounts, flag_counts) = (
                result.sums, result.sum_vars, result.areas, result.overlap,
                result.starts, result.sum_values, result.sum_fracs,
                result.sum_errsq, result.sum_counts, result.flag_counts)
            gather = _BatchGather(starts=starts, sum_aper=sums,
                                  var_aper=sum_var, sum_area=area,
                                  overlap=overlap, sum_values=sum_values,
                                  sum_fracs=sum_fracs, sum_errsq=sum_errsq,
                                  sum_counts=scounts,
                                  flag_counts=flag_counts)

            if clip_spec is not None:
                gather = self._apply_sum_clip(gather, clip_spec)
            return gather

        chunks = self._batch_chunks(positions, local_bkg, labels_arr)
        if chunks is None:
            return sum_chunk(positions, local_bkg, labels_arr)

        with ThreadPoolExecutor(max_workers=len(chunks[0])) as executor:
            gathers = list(executor.map(sum_chunk, *chunks))
        return self._merge_sum_gathers(gathers)

    @staticmethod
    def _index_sources(index, positions, local_bkg, labels_arr):
        """
        Apply the slice ``index`` to the per-source batch-driver inputs.

        Row slices of the C-contiguous input arrays are themselves
        C-contiguous, so they can be passed directly to the Cython
        drivers.
        """
        if labels_arr is not None:
            labels_arr = labels_arr[index]
        return positions[index], local_bkg[index], labels_arr

    @cached_property
    def _block_edges(self):
        """
        The source-index edges of the blocks used to bound the memory of
        the fast batch path, or `None` when the fast batch driver is
        unavailable (see `_batch_inputs`).

        The packed gather buffers hold every pixel of every aperture,
        so their size grows with the number of sources. When the total
        aperture bounding-box area (clipped to the data) exceeds the
        ``_BLOCK_MAX_PIXELS`` budget, the sources are divided into
        consecutive blocks that each fit the budget (a single source
        larger than the budget gets its own block). The blocks are then
        gathered, reduced to per-source results, and discarded one at a
        time (see `_block_reduce`), so the packed buffers for all of the
        sources are never held at once.

        When all of the sources fit in a single block, the edges are
        ``[0, n_sources]`` and the packed buffers are gathered once and
        cached (see `_fast_gather`).
        """
        if self._batch_inputs is None:
            return None

        bounds = self._pixel_aperture._bbox_bounds
        ny, nx = self._data.shape
        width = np.minimum(bounds[:, 1], nx) - np.maximum(bounds[:, 0], 0)
        height = np.minimum(bounds[:, 3], ny) - np.maximum(bounds[:, 2], 0)
        n_pixels = np.cumsum(np.clip(width, 0, None).astype(np.intp)
                             * np.clip(height, 0, None))
        n_sources = len(n_pixels)

        edges = [0]
        while edges[-1] < n_sources:
            start = edges[-1]
            offset = n_pixels[start - 1] if start > 0 else 0
            end = np.searchsorted(n_pixels,
                                  offset + self._block_max_pixels,
                                  side='right')
            edges.append(max(int(end), start + 1))
        if n_sources == 0:
            edges.append(0)  # a single empty block
        return edges

    def _block_reduce(self, names):
        """
        Calculate the per-source reductions ``names`` of the
        packed center buffers, block by block, and store them in
        `_block_cache`.

        When there is more than one block (see `_block_edges`), the
        packed buffers of each block of sources are gathered (and
        sigma clipped), reduced, and then discarded, so the peak memory
        is set by the block size instead of by the number of sources.
        A later request for another reduction must then gather all
        of the blocks again, so each pass also calculates the
        inexpensive reductions that are commonly requested later.
        These are the mean and variance, and either the order
        statistics (when the sorted values are available) or the
        minimum and maximum.

        When there is a single block, the reductions are calculated
        from the cached `_fast_gather` and `_sorted_values` buffers, so
        only the requested reductions are calculated.

        Reductions that depend on other reductions (see
        ``_BLOCK_DEPENDENCIES``) are calculated from the values of the
        same block. The pixel counts, overlap, and flag counts are
        always kept.

        Parameters
        ----------
        names : iterable of str
            Keys of ``_BLOCK_REDUCTIONS``. The ``'meta'`` result, the
            ``(counts, overlap, flag_counts)`` tuple, is always
            calculated.
        """
        cache = self._block_cache
        edges = self._block_edges
        single_block = len(edges) == 2
        names = set(names)
        if not single_block:
            names.add('mean_var')
        for key in _BLOCK_REDUCTIONS:  # in dependency order
            if key in names:
                names.update(_BLOCK_DEPENDENCIES.get(key, ()))

        # Sigma clipping returns the sorted surviving values.
        clipped = self._batch_inputs[-1] is not None
        # The cache is tested by key, never iterated, because another
        # thread may add results to it at the same time.
        need_sorted = any(_BLOCK_REDUCTIONS[key][1] == 'sorted'
                          for key in names if key not in cache)
        if not single_block:
            names.add('order_stats' if clipped or need_sorted else 'minmax')
        names = [key for key in _BLOCK_REDUCTIONS
                 if key in names and key not in cache]

        parts = {key: [] for key in names}
        meta_parts = []
        for i0, i1 in pairwise(edges):
            if single_block:
                gather = self._fast_gather
                sorted_values = (self._sorted_values[0] if need_sorted
                                 else None)
            else:
                gather = self._gather_center(slice(i0, i1))
                sorted_values = gather.sorted_values
                if sorted_values is None and need_sorted:
                    sorted_values = self._threaded_reduction(
                        batch_sort_values, (gather.values,),
                        gather.starts, gather.counts)
            starts, counts = gather.starts, gather.counts
            meta_parts.append((counts, gather.overlap, gather.flag_counts))

            buffers = {
                'values': (gather.values,),
                'sorted': (sorted_values,),
                'xy': (gather.values, gather.local_x, gather.local_y)}

            block = {}
            index = slice(i0, i1)

            for key in names:
                func, kind = _BLOCK_REDUCTIONS[key]
                per_source = ()
                if key == 'biweight':
                    per_source = (
                        self._block_dependency(block, 'order_stats', index)[2],
                        self._block_dependency(block, 'mad', index))
                elif key == 'moments':
                    zeros = np.zeros(i1 - i0)
                    per_source = (zeros, zeros)
                elif key == 'moments_central':
                    # No-overlap sources have NaN moments and centroids
                    # (see the moments property)
                    moments = self._block_dependency(block, 'moments',
                                                     index).copy()
                    moments[~np.asarray(gather.overlap, dtype=bool)] = np.nan
                    centroid = centroid_from_moments(moments)
                    per_source = (np.ascontiguousarray(centroid[:, 0]),
                                  np.ascontiguousarray(centroid[:, 1]))
                block[key] = self._threaded_reduction(
                    func, buffers[kind], starts, counts,
                    per_source=per_source)
                parts[key].append(block[key])

            # Free this block's packed buffers before gathering the next
            del gather, sorted_values, buffers

        parts['meta'] = meta_parts
        for key, results in parts.items():
            if single_block:
                cache[key] = results[0]
            elif isinstance(results[0], tuple):
                cache[key] = tuple(np.concatenate(arrays)
                                   for arrays in zip(*results, strict=True))
            else:
                cache[key] = np.concatenate(results)

    def _block_dependency(self, block, key, index):
        """
        Return the per-source reduction ``key`` for the block of sources
        selected by the slice ``index``.

        A dependency is either calculated in the current pass, and then
        found in ``block``, or was cached for all of the sources by an
        earlier pass (see `_block_cache`).
        """
        if key in block:
            return block[key]
        value = self._block_cache[key]
        if isinstance(value, tuple):
            return tuple(arr[index] for arr in value)
        return value[index]

    def _block_result(self, name):
        """
        Return the per-source reduction ``name`` (a key of
        ``_BLOCK_REDUCTIONS`` or ``'meta'``), calculating it block by
        block if needed (see `_block_reduce`).
        """
        cache = self._block_cache
        if name not in cache:
            self._block_reduce(() if name == 'meta' else (name,))
        return cache[name]

    @cached_property
    def _center_gather_meta(self):
        """
        The per-source ``(counts, overlap, flag_counts)`` arrays of the
        center-value gather, or `None` when the fast path is
        unavailable.
        """
        if self._batch_inputs is None:
            return None
        return self._block_result('meta')

    def _batch_chunks(self, positions, local_bkg, labels_arr):
        """
        Split the per-source batch-driver inputs into per-thread chunks,
        or return `None` for a single-chunk (serial) computation.

        The number of chunks is ``min(n_threads, n_sources)``. Row
        slices of the C-contiguous input arrays are themselves
        C-contiguous, so the chunks can be passed directly to the Cython
        drivers.

        Returns
        -------
        chunks : tuple of list or `None`
            A ``(positions, local_bkg, labels)`` tuple of per-chunk
            lists, or `None` when only one chunk would be used.
        """
        n_chunks = min(self.n_threads, positions.shape[0])
        if n_chunks <= 1:  # 0 for empty positions
            return None
        pos_chunks = np.array_split(positions, n_chunks)
        bkg_chunks = np.array_split(local_bkg, n_chunks)
        if labels_arr is None:
            labels_chunks = [None] * n_chunks
        else:
            labels_chunks = np.array_split(labels_arr, n_chunks)
        return pos_chunks, bkg_chunks, labels_chunks

    @staticmethod
    def _merge_center_gathers(gathers):
        """
        Merge per-chunk center-value gathers into a single
        `_BatchGather` equivalent to a single-chunk gather.

        The packed buffers (``values``, ``local_x``, ``local_y``, and
        ``sorted_values`` when sigma clipping is applied) and the
        per-source arrays are concatenated. The per-source ``starts``
        are offset by the cumulative packed-buffer length of the
        preceding chunks.
        """
        starts = []
        offset = 0
        for gather in gathers:
            starts.append(gather.starts + offset)
            offset += gather.values.shape[0]

        sorted_values = None
        if gathers[0].sorted_values is not None:
            sorted_values = np.concatenate(
                [gather.sorted_values for gather in gathers])

        return _BatchGather(
            values=np.concatenate([g.values for g in gathers]),
            local_x=np.concatenate([g.local_x for g in gathers]),
            local_y=np.concatenate([g.local_y for g in gathers]),
            starts=np.concatenate(starts),
            counts=np.concatenate([g.counts for g in gathers]),
            overlap=np.concatenate([g.overlap for g in gathers]),
            flag_counts=np.concatenate([g.flag_counts for g in gathers]),
            sorted_values=sorted_values)

    @staticmethod
    def _merge_sum_gathers(gathers):
        """
        Merge per-chunk ``sum_method`` gathers into a single
        `_BatchGather`.

        Only the flat per-source outputs are kept. The packed member
        buffers and their ``starts`` are dropped (`None`). They are
        consumed within each chunk (by the sigma clipping) and no
        downstream consumer reads them from the merged result.
        """
        return _BatchGather(
            sum_aper=np.concatenate([g.sum_aper for g in gathers]),
            var_aper=np.concatenate([g.var_aper for g in gathers]),
            sum_area=np.concatenate([g.sum_area for g in gathers]),
            overlap=np.concatenate([g.overlap for g in gathers]),
            flag_counts=np.concatenate([g.flag_counts for g in gathers]))

    def _threaded_reduction(self, func, buffers, starts, counts, *,
                            per_source=()):
        """
        Run a per-source packed-buffer reduction, dividing the sources
        into chunks that are processed concurrently.

        The kernel is called as ``func(*buffers, starts, counts,
        *per_source)``. When ``n_threads`` > 1, the sources are
        divided into contiguous ranges. Each worker receives the
        corresponding packed-buffer regions (with the ``starts``
        rebased to the region) and per-source array slices, so the
        kernels run concurrently on disjoint data. The per-chunk
        outputs are concatenated, making the result identical to the
        single-chunk call. A kernel returning a packed buffer (e.g.,
        ``batch_sort_values``) also concatenates correctly because the
        chunk regions partition the buffer in order.

        Parameters
        ----------
        func : callable
            The reduction kernel.

        buffers : tuple of `~numpy.ndarray`
            The packed per-pixel buffers (equal lengths), passed as
            the leading kernel arguments.

        starts, counts : `~numpy.ndarray`
            The per-source start offsets into the buffers and the
            per-source pixel counts.

        per_source : tuple of `~numpy.ndarray`, optional
            Additional per-source arrays, passed as the trailing
            kernel arguments.

        Returns
        -------
        result : `~numpy.ndarray` or tuple of `~numpy.ndarray`
            The kernel output(s), concatenated over the chunks.
        """
        n_src = len(counts)
        n_chunks = min(self.n_threads, n_src)
        if n_chunks <= 1:  # 0 for empty positions
            return func(*buffers, starts, counts, *per_source)

        buffer_len = len(buffers[0])
        src_edges = np.arange(n_chunks + 1) * n_src // n_chunks

        def reduce_chunk(i0, i1):
            buf0 = starts[i0]
            buf1 = starts[i1] if i1 < n_src else buffer_len
            chunk_buffers = [buffer[buf0:buf1] for buffer in buffers]
            return func(*chunk_buffers, starts[i0:i1] - buf0,
                        counts[i0:i1],
                        *[arr[i0:i1] for arr in per_source])

        with ThreadPoolExecutor(max_workers=n_chunks) as executor:
            results = list(executor.map(reduce_chunk, src_edges[:-1],
                                        src_edges[1:]))

        if isinstance(results[0], tuple):
            return tuple(np.concatenate(parts)
                         for parts in zip(*results, strict=True))
        return np.concatenate(results)

    def _fast_clip_spec(self):
        """
        The fast sigma-clip parameters, or `None`.

        Returns ``(sigma_lower, sigma_upper, maxiters, cenfunc_code,
        stdfunc_code)`` when ``sigma_clip`` is a `SigmaClip` instance
        supported by the fast clipping kernel, and `None` otherwise (in
        which case the mask-based path is used). The fast path supports
        the string ``cenfunc`` values 'median'/'mean'/'biweight', the
        string ``stdfunc`` values 'std'/'mad_std'/'biweight', and no
        spatial growing.
        """
        sc = self.sigma_clip
        if sc is None or not isinstance(sc, SigmaClip):
            return None
        if not (isinstance(sc.cenfunc, str)
                and sc.cenfunc in ('median', 'mean', 'biweight')):
            return None
        if not (isinstance(sc.stdfunc, str)
                and sc.stdfunc in ('std', 'mad_std', 'biweight')):
            return None
        if sc.grow:  # False or 0 is supported but spatial growing is not
            return None
        maxiters = sc.maxiters
        if maxiters is None or maxiters == np.inf:
            maxiters = -1
        else:
            maxiters = int(maxiters)
        cenfunc_code = {'median': 0, 'mean': 1, 'biweight': 2}[sc.cenfunc]
        stdfunc_code = {'std': 0, 'mad_std': 1, 'biweight': 2}[sc.stdfunc]
        return (float(sc.sigma_lower), float(sc.sigma_upper), maxiters,
                cenfunc_code, stdfunc_code)

    def _apply_center_clip(self, gather, clip_spec):
        """
        Sigma-clip the packed center buffer and return a `_BatchGather`
        whose center buffer reflects the per-source clipped data.
        """
        sigma_lower, sigma_upper, maxiters, cenfunc, stdfunc = clip_spec

        (cvalues, clx, cly, cstarts, ccounts,
         csorted) = batch_sigma_clip_center(
            gather.values, gather.local_x, gather.local_y, gather.starts,
            gather.counts, sigma_lower, sigma_upper, maxiters, cenfunc,
            stdfunc)

        return gather._replace(values=cvalues, local_x=clx, local_y=cly,
                               starts=cstarts, counts=ccounts,
                               sorted_values=csorted)

    def _apply_sum_clip(self, gather, clip_spec):
        """
        Sigma-clip the packed ``sum_method`` member buffers and return
        a `_BatchGather` whose aperture sum, variance, and area reflect
        the per-source clipped data. The packed member buffers are
        dropped (set to `None`) so their memory can be reclaimed.
        """
        sigma_lower, sigma_upper, maxiters, cenfunc, stdfunc = clip_spec

        has_error = 1 if self._error is not None else 0
        (csum, cvar, carea) = batch_sigma_clip_sum(
            gather.sum_values, gather.sum_fracs, gather.sum_errsq,
            gather.starts, gather.sum_counts, sigma_lower, sigma_upper,
            maxiters, cenfunc, stdfunc, has_error)

        return gather._replace(sum_aper=csum, var_aper=cvar, sum_area=carea,
                               sum_values=None, sum_fracs=None,
                               sum_errsq=None, sum_counts=None)

    @cached_property
    def _sorted_values(self):
        """
        The ``(sorted_values, starts, counts)`` tuple of the packed
        per-source ascending-sorted center pixel values.

        Each source's packed pixel values (see `_fast_gather`) are
        sorted once. This is used only when the fast batch path is
        available (see `_block_reduce`). The sorted buffer is cached
        and shared by the ``median``, ``mad_std``, and the biweight
        estimators (and by ``min`` and ``max`` when sigma clipping is
        applied), so the per-source sort is performed only once. When
        sigma clipping is applied, the sorted surviving values produced
        by the clipping kernel are reused directly (the clipping already
        sorts each source's values to compute the clip bounds).

        When ``n_threads`` > 1, the per-source sorts run concurrently
        (see `_threaded_reduction`).
        """
        gather = self._fast_gather
        values, starts, counts = gather.values, gather.starts, gather.counts
        if gather.sorted_values is not None:
            return (gather.sorted_values, starts, counts)
        sorted_values = self._threaded_reduction(
            batch_sort_values, (values,), starts, counts)
        return (sorted_values, starts, counts)

    @cached_property
    def _order_stats(self):
        """
        The per-source ``(min, max, median)`` arrays, or `None`.

        Reduced from the cached sorted buffer (see `_sorted_values`).
        `None` when the fast path is unavailable.
        """
        if self._batch_inputs is None:
            return None
        return self._block_result('order_stats')

    @cached_property
    def _minmax(self):
        """
        The per-source ``(min, max)`` arrays, or `None`.

        Reduced directly from the packed center buffer, so that ``min``
        and ``max`` do not pay for the per-source sort. When sigma
        clipping is applied, the clipping kernel's sorted surviving
        values define the extremes, so the order statistics are used
        instead. `None` when the fast path is unavailable.
        """
        if self._batch_inputs is None:
            return None
        if self._batch_inputs[-1] is not None:  # sigma clipped
            vmin, vmax, _ = self._order_stats
            return vmin, vmax
        return self._block_result('minmax')

    @cached_property
    def _mean_var(self):
        """
        The per-source ``(mean, var)`` arrays, or `None`.

        The population (``ddof=0``) variance is returned. Computed
        directly from the packed center buffer (no sort required).
        `None` when the fast path is unavailable.
        """
        if self._batch_inputs is None:
            return None
        return self._block_result('mean_var')

    @cached_property
    def _mad(self):
        """
        The per-source unscaled median absolute deviation, or `None`.

        Reduced from the cached sorted buffer (see `_sorted_values`).
        `None` when the fast path is unavailable.
        """
        if self._batch_inputs is None:
            return None
        return self._block_result('mad')

    @cached_property
    def _biweight(self):
        """
        The per-source ``(biweight_location, biweight_midvariance)``
        arrays, or `None`.

        Reduced from the cached sorted buffer, reusing the median
        (`_order_stats`) and the unscaled MAD (`_mad`). `None` when the
        fast path is unavailable.
        """
        if self._batch_inputs is None:
            return None
        return self._block_result('biweight')

    @cached_property
    def _gini(self):
        """
        The per-source Gini coefficient, or `None`.

        Computed from the packed center buffer (the absolute values are
        sorted internally). `None` when the fast path is unavailable.
        """
        if self._batch_inputs is None:
            return None
        return self._block_result('gini')

    def _finalize_value_stat(self, fast_result, stat_func, *,
                             square_unit=False, apply_unit=True):
        """
        Return a per-source value statistic, using the fast Cython
        reduction when available and otherwise the mask-based per-source
        code path.

        Parameters
        ----------
        fast_result : `~numpy.ndarray` or `None`
            The per-source statistic from the fast reduction, or `None`
            to use the mask-based fallback.

        stat_func : callable
            The fallback callable applied to each source's 1D array of
            unmasked pixel values when the fast path is unavailable.

        square_unit : bool, optional
            Whether the statistic has squared data units (e.g., variance).

        apply_unit : bool, optional
            Whether to apply the data unit at all (`False` for
            dimensionless statistics such as the Gini coefficient).
        """
        if fast_result is not None:
            result = fast_result.copy()
        else:
            result = np.array([stat_func(arr)
                               for arr in self._data_values_center])
        if apply_unit:
            unit = self._data_unit
            if unit is not None:
                if square_unit:
                    unit = unit**2
                result <<= unit
        return result

    @cached_property
    def _aperture_masks_center(self):
        """
        The aperture masks (`ApertureMask`) generated with the 'center'
        method, always as an iterable.
        """
        aperture_masks = self._pixel_aperture.to_mask(method='center')
        if self.isscalar:
            aperture_masks = (aperture_masks,)
        return aperture_masks

    @cached_property
    def _aperture_masks(self):
        """
        The aperture masks (`ApertureMask`) generated with the
        ``sum_method`` method, always as an iterable.
        """
        aperture_masks = self._pixel_aperture.to_mask(method=self.sum_method,
                                                      subpixels=self.subpixels)
        if self.isscalar:
            aperture_masks = (aperture_masks,)
        return aperture_masks

    @cached_property
    def _overlap_slices(self):
        """
        The aperture mask overlap slices with the data, always as an
        iterable.

        The overlap slices are the same for all aperture mask methods.
        """
        overlap_slices = []
        for apermask in self._aperture_masks_center:
            (slc_large, slc_small) = apermask.get_overlap_slices(
                self._data.shape)
            overlap_slices.append((slc_large, slc_small))
        return overlap_slices

    @cached_property
    def _data_cutouts(self):
        """
        The local-background-subtracted unmasked data cutouts using the
        aperture bounding box, always as an iterable.
        """
        cutouts = []
        for (slices, local_bkg) in zip(self._overlap_slices,
                                       self._local_bkg, strict=True):
            if slices[0] is None:
                cutout = None  # no aperture overlap with the data
            else:
                # Copy is needed to preserve input data because masks are
                # applied to these cutouts later
                cutout = (self._data[slices[0]].astype(float, copy=True)
                          - local_bkg)
            cutouts.append(cutout)
        return cutouts

    def _make_aperture_cutouts(self, aperture_masks, *, count_clipped=True):
        """
        Make aperture-weighted cutouts for the data and variance, and
        cutouts for the total mask and aperture mask weights.

        Parameters
        ----------
        aperture_masks : list of `ApertureMask`
            A list of `ApertureMask` objects.

        count_clipped : bool, optional
            Whether to count the number of sigma-clipped pixels per
            source. Only `_footprint_flag_inputs` for the "center"
            footprint uses this count, so it is skipped (left at 0)
            for the ``sum_method`` footprint to avoid the wasted
            computation.

        Returns
        -------
        result : list of tuple
            One ``(data, variance, mask, weight, overlap, flag_counts,
            n_clipped)`` tuple for each source (aperture position).
            The first four are the cutout arrays (the variance is
            `None` if ``error`` is not input). They are followed by
            the overlap indicator, the per-source flag counts, and the
            number of sigma-clipped pixels (always 0 when
            ``count_clipped`` is `False`). The flag counts are indexed
            by the ``FLAG_COL_*`` constants in
            `photutils.aperture._batch_photometry`. Only the columns
            read by the quality flags are filled, and those columns
            have the same meaning as in the batch drivers.
        """
        # Use a local copy of the SigmaClip instance because, in astropy
        # versions before 8.1, SigmaClip stores internal state on the
        # instance during calls. This method is reachable from two
        # different cached properties (the center- and sum-footprint
        # cutouts), which do not share a lock, so calling a shared
        # instance from multiple threads could silently corrupt the
        # results. The copy can be removed when astropy >= 8.1 is
        # required.
        sigma_clip = copy(self.sigma_clip)

        data_cutouts = []
        variance_cutouts = []
        mask_cutouts = []
        weight_cutouts = []
        overlaps = []
        flag_counts = []
        n_clipped = []

        positions = np.atleast_2d(self._pixel_aperture.positions)

        for idx, (data_cutout, apermask, slices) in enumerate(
                zip(self._data_cutouts, aperture_masks,
                    self._overlap_slices, strict=True)):

            fc_row = np.zeros(N_FLAG_COLS, dtype=np.intp)
            n_clipped_ = 0

            slc_large, slc_small = slices
            if slc_large is None:  # aperture does not overlap the data
                overlap = False
                data_cutout = np.array([np.nan])
                variance_cutout = np.array([np.nan])
                mask_cutout = np.array([False])
                weight_cutout = np.array([np.nan])
            else:
                # Create a mask of nonfinite ``data`` values combined
                # with the input ``mask`` array
                nonfinite_mask = ~np.isfinite(data_cutout)
                if self._mask is not None:
                    user_mask = self._mask[slc_large]
                    data_mask = nonfinite_mask | user_mask
                else:
                    user_mask = None
                    data_mask = nonfinite_mask

                # The variance is calculated in float64, as it is in
                # the compiled code
                error_cutout = (None if self._error is None
                                else self._error[slc_large].astype(float))

                # Apply segmentation-based masking and/or symmetric
                # neighbor correction
                exclude = None
                affected = None
                if (self._segmentation is not None
                        and self.mask_method != 'none'):
                    segm_cutout = self._segmentation[slc_large]
                    cutout_xycen = (positions[idx, 0] - slc_large[1].start,
                                    positions[idx, 1] - slc_large[0].start)
                    (data_cutout, error_cutout, exclude,
                     affected) = make_segmentation_exclusion(
                        self.mask_method, segm_cutout,
                        self._seg_labels[idx], data=data_cutout,
                        error=error_cutout, base_mask=data_mask,
                        cutout_xycen=cutout_xycen)
                    pre_seg_mask = data_mask
                    data_mask = data_mask | exclude

                overlap = True
                aperweight_cutout = apermask.data[slc_small]
                weight_cutout = aperweight_cutout * ~data_mask

                # Per-source pixel counts for the quality flags,
                # matching the batch-driver semantics (computed before
                # any sigma clipping)
                weighted = aperweight_cutout > 0
                fc_row[FLAG_COL_N_PIXELS] = np.count_nonzero(weighted)
                fc_row[FLAG_COL_BBOX_CLIPPED] = (
                    aperweight_cutout.shape != apermask.data.shape)
                if user_mask is not None:
                    fc_row[FLAG_COL_MASKED] = np.count_nonzero(
                        weighted & user_mask)
                    fc_row[FLAG_COL_NONFINITE_DATA] = np.count_nonzero(
                        weighted & nonfinite_mask & ~user_mask)
                else:
                    fc_row[FLAG_COL_NONFINITE_DATA] = np.count_nonzero(
                        weighted & nonfinite_mask)
                if affected is not None:
                    pre_valid = weighted & ~pre_seg_mask
                    fc_row[FLAG_COL_SEG] = np.count_nonzero(
                        affected & pre_valid)
                    if self.mask_method == 'correct':
                        # In 'correct' mode, the excluded pixels are
                        # exactly the uncorrectable neighbor pixels
                        fc_row[FLAG_COL_UNCORRECTED] = np.count_nonzero(
                            exclude & pre_valid)
                fc_row[FLAG_COL_VALID] = np.count_nonzero(
                    weighted & ~data_mask)
                if error_cutout is not None:
                    fc_row[FLAG_COL_NONFINITE_ERROR] = np.any(
                        ~np.isfinite(error_cutout) & weighted & ~data_mask)

                # Apply the aperture mask. For "exact" and "subpixel"
                # this is an expanded boolean mask using the aperture
                # mask zero values
                mask_cutout = (aperweight_cutout == 0) | data_mask

                data_cutout = data_cutout.copy()
                if sigma_clip is None:
                    # data_cutout will have zeros where mask_cutout is True
                    data_cutout *= ~mask_cutout
                else:
                    # To input a mask, SigmaClip needs a MaskedArray
                    data_cutout_ma = np.ma.masked_array(data_cutout,
                                                        mask=mask_cutout)
                    data_sigclip = sigma_clip(data_cutout_ma)

                    # Define a mask of only the sigma-clipped pixels
                    sigclip_mask = data_sigclip.mask & ~mask_cutout
                    if count_clipped:
                        n_clipped_ = np.count_nonzero(sigclip_mask)
                    weight_cutout *= ~sigclip_mask

                    mask_cutout = data_sigclip.mask
                    data_cutout = data_sigclip.filled(0.0)

                # Need to apply the aperture weights
                data_cutout *= aperweight_cutout

                if self._error is None:
                    variance_cutout = None
                else:
                    # Apply the exact weights and total mask.
                    # error_cutout will have zeros where mask_cutout is True
                    variance = error_cutout**2
                    variance_cutout = (variance * aperweight_cutout**2
                                       * ~mask_cutout)

            data_cutouts.append(data_cutout)
            variance_cutouts.append(variance_cutout)
            mask_cutouts.append(mask_cutout)
            weight_cutouts.append(weight_cutout)
            overlaps.append(overlap)
            flag_counts.append(fc_row)
            n_clipped.append(n_clipped_)

        # Use zip (instead of np.transpose) because these may contain
        # arrays that have different shapes
        return list(zip(data_cutouts, variance_cutouts, mask_cutouts,
                        weight_cutouts, overlaps, flag_counts, n_clipped,
                        strict=True))

    @cached_property
    def _aperture_cutouts_center(self):
        """
        Aperture-weighted cutouts for the data, variance, total mask,
        and aperture weights using the "center" aperture mask method.
        """
        return self._make_aperture_cutouts(self._aperture_masks_center)

    @cached_property
    def _aperture_cutouts(self):
        """
        Aperture-weighted cutouts for the data, variance, total mask,
        and aperture weights using the input ``sum_method`` aperture
        mask method.
        """
        # The sigma-clipped pixel count is not tracked for this
        # footprint. Only the "center" footprint's flags use it (see
        # `_footprint_flag_inputs`), so counting it here would be wasted
        # computation.
        return self._make_aperture_cutouts(self._aperture_masks,
                                           count_clipped=False)

    @cached_property
    def _mask_cutout_center(self):
        """
        Boolean mask cutouts representing the total mask.

        The total mask is a combination of the input ``mask``,
        nonfinite ``data`` values, the cutout aperture mask using the
        "center" method, and the sigma-clip mask.
        """
        fast = self._fast_cutouts_center
        if fast is not None:
            return fast[2]
        return list(zip(*self._aperture_cutouts_center, strict=True))[2]

    @cached_property
    def _mask_cutout(self):
        """
        Boolean mask cutouts representing the total mask.

        The total mask is a combination of the input ``mask``,
        nonfinite ``data`` values, the cutout aperture mask using the
        ``sum_method`` method, and the sigma-clip mask.
        """
        return list(zip(*self._aperture_cutouts, strict=True))[2]

    @cached_property
    def _fast_cutouts_center(self):
        """
        The center-method cutout arrays reconstructed from the packed
        gather buffers, or `None`.

        Returns a ``(data, variance, mask, weight)`` tuple of
        per-source cutout lists identical to the mask-based
        `_aperture_cutouts_center` values. The packed buffer holds
        exactly the surviving pixels (unmasked, finite, inside the
        center-method aperture, segmentation-kept, and sigma-clip
        surviving) together with their cutout coordinates, so the total
        mask is `True` for every pixel absent from the buffer, and the
        weight cutout is zero there. The data and variance cutouts are
        also zero there, except that they are NaN at nonfinite
        ``data`` pixels (without sigma clipping) and at nonfinite
        ``error`` pixels, matching the mask-based arrays. Sources whose
        bounding box does not overlap the data get the same single-NaN
        sentinel arrays as the mask-based path.

        `None` is returned (and the mask-based path is used) when
        the fast gather is unavailable or when segmentation neighbor
        correction is applied, since ``mask_method='correct'`` replaces
        neighbor-pixel data *and error* values with their mirrored
        values, and the mirrored error values are not recoverable from
        the packed buffers.
        """
        gather = self._fast_gather
        if gather is None or (self._segmentation is not None
                              and self.mask_method == 'correct'):
            return None

        # The kernel's per-source cutout origin is the bounding box
        # clipped to the data, using the same integer bounds as
        # ``PixelAperture._bbox_bounds`` (upper bounds exclusive).
        bounds = self._pixel_aperture._bbox_bounds
        ny, nx = self._data.shape
        x0 = np.maximum(bounds[:, 0], 0)
        x1 = np.minimum(bounds[:, 1], nx)
        y0 = np.maximum(bounds[:, 2], 0)
        y1 = np.minimum(bounds[:, 3], ny)
        overlaps = ((bounds[:, 0] < nx) & (bounds[:, 1] > 0)
                    & (bounds[:, 2] < ny) & (bounds[:, 3] > 0))

        error = self._error
        starts, counts = gather.starts, gather.counts
        values = gather.values
        local_x, local_y = gather.local_x, gather.local_y

        data_cutouts = []
        variance_cutouts = []
        mask_cutouts = []
        weight_cutouts = []
        for idx, overlap in enumerate(overlaps):
            if not overlap:
                # Match the mask-based no-overlap sentinels
                data_cutouts.append(np.array([np.nan]))
                variance_cutouts.append(np.array([np.nan]))
                mask_cutouts.append(np.array([False]))
                weight_cutouts.append(np.array([np.nan]))
                continue

            shape = (y1[idx] - y0[idx], x1[idx] - x0[idx])
            slc = (slice(y0[idx], y1[idx]), slice(x0[idx], x1[idx]))
            i0 = starts[idx]
            i1 = i0 + counts[idx]
            lx = local_x[i0:i1]
            ly = local_y[i0:i1]

            data_cutout = np.zeros(shape)
            data_cutout[ly, lx] = values[i0:i1]
            if self.sigma_clip is None:
                # The mask-based path multiplies the data by the
                # boolean masks, so nonfinite pixels are NaN in the
                # cutout data instead of zero. (With sigma clipping
                # it instead fills every masked pixel with zero.)
                data_cutout[~np.isfinite(self._data[slc])] = np.nan

            mask_cutout = np.ones(shape, dtype=bool)
            mask_cutout[ly, lx] = False
            weight_cutout = np.zeros(shape)
            weight_cutout[ly, lx] = 1.0
            if error is None:
                variance_cutout = None
            else:
                # Multiplying the full variance cutout by the weights
                # replicates the mask-based arithmetic exactly,
                # including NaN for masked nonfinite error values. The
                # center-method weights are 0 or 1, so squaring them is
                # not needed.
                variance_cutout = (error[slc].astype(float) ** 2
                                   * weight_cutout)

            data_cutouts.append(data_cutout)
            variance_cutouts.append(variance_cutout)
            mask_cutouts.append(mask_cutout)
            weight_cutouts.append(weight_cutout)

        return (data_cutouts, variance_cutouts, mask_cutouts,
                weight_cutouts)

    def _make_masked_array_center(self, array):
        """
        Return a list of cutout masked arrays using the
        ``_mask_cutout_center`` mask.

        Units are not applied.
        """
        return [np.ma.masked_array(arr, mask=mask)
                for arr, mask in zip(array, self._mask_cutout_center,
                                     strict=True)]

    def _make_masked_array(self, array):
        """
        Return a list of cutout masked arrays using the
        ``_mask_cutout`` mask.

        Units are not applied.
        """
        return [np.ma.masked_array(arr, mask=mask)
                for arr, mask in zip(array, self._mask_cutout, strict=True)]

    @cached_property
    def data_cutout(self):
        """
        A 2D aperture-weighted cutout from the data using the aperture
        mask with the "center" method as a `~numpy.ma.MaskedArray`.

        The ``local_bkg`` value is subtracted from the cutout data
        values. If ``mask_method='correct'``, the corrected neighbor
        pixels hold their mirrored values.

        The cutout does not have units due to current limitations of
        masked quantity arrays.

        The mask is `True` for pixels from the input ``mask``,
        nonfinite ``data`` values (NaN and inf), pixels excluded by
        the segmentation masking (``mask_method``), sigma-clipped pixels
        within the aperture, and pixels where the aperture mask has zero
        weight.

        For more than one aperture position, a list with one cutout
        for each position is returned. If the aperture does not overlap
        the data, the cutout is a one-element array containing NaN.
        """
        fast = self._fast_cutouts_center
        if fast is not None:
            return self._make_masked_array_center(fast[0])
        return self._make_masked_array_center(
            list(zip(*self._aperture_cutouts_center, strict=True))[0])

    @cached_property
    def data_sum_cutout(self):
        """
        A 2D aperture-weighted cutout from the data using the aperture
        mask with the input ``sum_method`` method as a
        `~numpy.ma.MaskedArray`.

        The ``local_bkg`` value is subtracted from the data values
        before the aperture weights are applied. If
        ``mask_method='correct'``, the corrected neighbor pixels hold
        their mirrored values.

        The cutout does not have units due to current limitations of
        masked quantity arrays.

        The mask is `True` for pixels from the input ``mask``,
        nonfinite ``data`` values (NaN and inf), pixels excluded by
        the segmentation masking (``mask_method``), sigma-clipped pixels
        within the aperture, and pixels where the aperture mask has zero
        weight.

        For more than one aperture position, a list with one cutout
        for each position is returned. If the aperture does not overlap
        the data, the cutout is a one-element array containing NaN.
        """
        return self._make_masked_array(list(zip(*self._aperture_cutouts,
                                                strict=True))[0])

    @cached_property
    def _variance_cutout_center(self):
        """
        A 2D variance cutout weighted by the squared aperture mask
        weights, using the aperture mask with the "center" method, as a
        `~numpy.ma.MaskedArray`.

        The cutout does not have units due to current limitations of
        masked quantity arrays.

        The mask is `True` for pixels from the input ``mask``,
        nonfinite ``data`` values (NaN and inf), sigma-clipped pixels
        within the aperture, and pixels where the aperture mask has zero
        weight.
        """
        if self._error is None:
            return self._null_object
        fast = self._fast_cutouts_center
        if fast is not None:
            return self._make_masked_array_center(fast[1])
        return self._make_masked_array_center(
            list(zip(*self._aperture_cutouts_center, strict=True))[1])

    @cached_property
    def _variance_cutout(self):
        """
        A 2D variance cutout weighted by the squared aperture mask
        weights, using the aperture mask with the input ``sum_method``
        method, as a `~numpy.ma.MaskedArray`.

        The cutout does not have units due to current limitations of
        masked quantity arrays.

        The mask is `True` for pixels from the input ``mask``,
        nonfinite ``data`` values (NaN and inf), sigma-clipped pixels
        within the aperture, and pixels where the aperture mask has zero
        weight.
        """
        if self._error is None:
            return self._null_object
        return self._make_masked_array(list(zip(*self._aperture_cutouts,
                                                strict=True))[1])

    @cached_property
    def error_sum_cutout(self):
        """
        A 2D aperture-weighted error cutout using the aperture mask with
        the input ``sum_method`` method as a `~numpy.ma.MaskedArray`.

        The cutout values are the pixel errors multiplied by the
        aperture mask weights, so the quadrature sum of the unmasked
        cutout values equals `sum_err`. If ``mask_method='correct'``,
        the corrected neighbor pixels hold their mirrored error values.

        The cutout does not have units due to current limitations of
        masked quantity arrays.

        The mask is `True` for pixels from the input ``mask``,
        nonfinite ``data`` values (NaN and inf), pixels excluded by
        the segmentation masking (``mask_method``), sigma-clipped pixels
        within the aperture, and pixels where the aperture mask has zero
        weight.

        For more than one aperture position, a list with one cutout
        for each position is returned. If the aperture does not overlap
        the data, the cutout is a one-element array containing NaN.

        `None` if ``error`` is not input (a list of `None` values for
        more than one aperture position).
        """
        if self._error is None:
            return [None] * self.n_positions
        return [np.sqrt(var) for var in self._variance_cutout]

    @cached_property
    def _weight_cutout_center(self):
        """
        A 2D `~numpy.ma.MaskedArray` cutout from the aperture mask
        weights array using the aperture bounding box.

        The aperture mask weights are for the "center" method.

        The mask is `True` for pixels outside the aperture mask, pixels
        from the input ``mask``, nonfinite ``data`` values (NaN and
        inf), and sigma-clipped pixels.
        """
        fast = self._fast_cutouts_center
        if fast is not None:
            return self._make_masked_array_center(fast[3])
        return self._make_masked_array_center(
            list(zip(*self._aperture_cutouts_center, strict=True))[3])

    @cached_property
    def _weight_cutout(self):
        """
        A 2D `~numpy.ma.MaskedArray` cutout from the aperture mask
        weights array using the aperture bounding box.

        The aperture mask weights are for the ``sum_method`` method.

        The mask is `True` for pixels outside the aperture mask, pixels
        from the input ``mask``, nonfinite ``data`` values (NaN and
        inf), and sigma-clipped pixels.
        """
        return self._make_masked_array(list(zip(*self._aperture_cutouts,
                                                strict=True))[3])

    @cached_property
    def _moment_data_cutout(self):
        """
        A list of 2D `~numpy.ndarray` cutouts from the data.

        Masked pixels are set to zero in these arrays (zeros do not
        contribute to the image moments). The aperture mask weights are
        for the "center" method.

        These arrays are used to derive moment-based properties.
        """
        data = deepcopy(self._array('data_cutout'))

        cutouts = []
        for arr in data:
            if arr.size == 1 and np.isnan(arr[0]):  # no aperture overlap
                arr_ = np.empty((2, 2))
                arr_.fill(np.nan)
            else:
                arr_ = arr.data
                arr_[arr.mask] = 0.0
            cutouts.append(arr_)

        return cutouts

    @cached_property
    def _all_masked(self):
        """
        True if all pixels within the aperture are masked.
        """
        return np.array([np.all(mask) for mask in self._mask_cutout_center])

    def _footprint_flag_inputs(self, footprint):
        """
        The per-source flag inputs for the given aperture footprint.

        Parameters
        ----------
        footprint : {'center', 'sum'}
            The aperture footprint: the "center" mask method used by the
            value statistics, or the ``sum_method`` mask method used by
            the sum properties.

        Returns
        -------
        flag_counts : `~numpy.ndarray`
            The per-source flag counts (see the ``FLAG_COL_*``
            constants in `photutils.aperture._batch_photometry`).

        overlap : `~numpy.ndarray` (bool)
            Whether the aperture bounding box overlaps the data.

        n_kept : `~numpy.ndarray` or `None`
            For the center footprint, the per-source number of valid
            pixels remaining after sigma clipping, or `None` for the sum
            footprint.
        """
        if footprint == 'center':
            meta = self._center_gather_meta
            if meta is not None:
                counts, overlap, flag_counts = meta
                return flag_counts, np.asarray(overlap), np.asarray(counts)
            cutouts = self._aperture_cutouts_center
        else:
            gather = self._fast_sum
            if gather is not None:
                return gather.flag_counts, np.asarray(gather.overlap), None
            cutouts = self._aperture_cutouts

        flag_counts = np.array([cut[5] for cut in cutouts])
        overlap = np.array([cut[4] for cut in cutouts])
        n_kept = None
        if footprint == 'center':
            n_clipped = np.array([cut[6] for cut in cutouts])
            n_kept = flag_counts[:, FLAG_COL_VALID] - n_clipped
        return flag_counts, overlap, n_kept

    def _footprint_flags(self, footprint):
        """
        The per-source flag bits for the given aperture footprint.

        The bounding-box-clipped candidate sources are resolved to the
        precise outside-weight test (see
        `PixelAperture._resolve_outside_weights`).
        """
        flag_counts, overlap, _ = self._footprint_flag_inputs(footprint)
        if footprint == 'center':
            method, subpixels = 'center', 1
        else:
            method, subpixels = self.sum_method, self.subpixels
        candidates = flag_counts[:, FLAG_COL_BBOX_CLIPPED].astype(bool)
        w_out = self._pixel_aperture._resolve_outside_weights(
            self._data.shape, method=method, subpixels=subpixels,
            candidates=candidates)
        return _counts_to_flag_bits(flag_counts, overlap, w_out)

    @cached_property
    def _base_flags(self):
        """
        The count-based value-statistics flag bits (1D int array).

        These are the "center"-method footprint bits plus the sigma-clip
        and ``ddof`` bits. The `flags` property combines them with the
        ``sum_method`` footprint bits and the ``undefined_shape``,
        ``singular_covariance``, and ``centroid_outside_bbox`` bits.
        """
        # The gather kernel and the center-method cutouts do not
        # evaluate error values, so the non-finite-error bit is stripped
        # here. `flags` picks it up from the sum footprint, the only
        # footprint where error values are evaluated.
        flags = (self._footprint_flags('center')
                 & ~APERTURE_FLAGS.NON_FINITE_ERROR)

        flag_counts, _, n_kept = self._footprint_flag_inputs('center')
        n_valid = flag_counts[:, FLAG_COL_VALID]
        if self.sigma_clip is not None:
            n_clipped = n_valid - n_kept
            flags[n_clipped > 0] |= APERTURE_FLAGS.SIGMA_CLIPPED
            flags[(n_valid > 0)
                  & (n_kept == 0)] |= APERTURE_FLAGS.ALL_CLIPPED

        # The standard errors are undefined for a single valid pixel
        # and the variance needs more than ddof valid pixels
        w_in = flag_counts[:, FLAG_COL_N_PIXELS]
        too_few = n_kept == 1
        if self.ddof > 0:
            too_few |= n_kept <= self.ddof
        flags[(w_in > 0) & too_few] |= APERTURE_FLAGS.TOO_FEW_PIXELS

        return flags

    @cached_property
    def _undefined_shape_mask(self):
        """
        Boolean mask (1D) marking sources whose net flux is not
        positive or whose covariance matrix is not positive
        semidefinite.

        The net flux is the zeroth image moment of the unmasked
        "center"-method pixels. When it is zero or negative, the
        centroid and the covariance-derived shape properties are
        undefined or unreliable. A source with a positive net flux
        can still have second-order moments that are not positive
        semidefinite (e.g., from negative pixel values), which
        do not describe a shape. Its covariance-derived shape
        properties are NaN. A fully masked source is also flagged,
        which matches the equivalent
        `~photutils.segmentation.SourceCatalog` flag. Sources with no
        overlap and fully sigma-clipped sources are not flagged here.
        They are already reported by the overlap and clipping bits.
        """
        m00 = self._array('moments')[:, 0, 0]
        # NaN where a source has no valid pixels
        n_pixels = self._center_n_pixels
        non_positive = (np.isfinite(m00) & (m00 <= 0)
                        & np.isfinite(n_pixels))

        # The same definition as the ``'all_masked'`` flag on the
        # "center"-method footprint
        flag_counts, _, _ = self._footprint_flag_inputs('center')
        all_masked = ((flag_counts[:, FLAG_COL_N_PIXELS] > 0)
                      & (flag_counts[:, FLAG_COL_VALID] == 0))

        invalid = is_invalid_covariance(
            self._raw_covariance, determinant=self._raw_covariance_det)
        return non_positive | all_masked | invalid

    @cached_property
    def _singular_covariance_mask(self):
        """
        Boolean mask (1D) marking sources with a singular or nearly
        singular covariance matrix.

        A source is flagged when the minor-axis variance (the smaller
        eigenvalue of its normalized second-moment covariance
        matrix) falls below ``PIXEL_VARIANCE`` (``1/12``, defined in
        ``photutils.utils._moments``). This flags both unresolved,
        nearly point-like sources, where the covariance determinant
        drops below ``PIXEL_VARIANCE**2``, and rank-1 degenerate
        sources, where one axis is unresolved while the other is
        extended (which the determinant alone would miss). Sources
        with undefined moments (no overlap or fully masked) have a NaN
        determinant and are not flagged here. They are already reported
        by the overlap and masking bits.

        These sources get the ``'singular_covariance'`` flag, and they
        are exactly the ones whose covariance is regularized. A source
        whose covariance is not positive semidefinite is not flagged
        here. Its covariance is NaN and it gets the
        ``'undefined_shape'`` flag instead.
        """
        return is_singular_covariance(self._raw_covariance,
                                      determinant=self._raw_covariance_det)

    @cached_property
    def _centroid_outside_bbox_mask(self):
        """
        Boolean mask (1D) marking sources whose centroid lies outside
        the aperture bounding box.

        The image moments include negative pixel values, so the
        centroid is not bounded by the aperture when the net flux
        is small compared to the noise. Sources with a NaN centroid
        are not flagged here. They are already reported by the
        ``'undefined_shape'`` and overlap bits. An infinite centroid
        (a zero net flux with a nonzero first moment) is flagged.
        """
        centroid = self._array('centroid')
        # The inclusive integer pixel bounds span half a pixel beyond
        # the first and last pixel centers.
        xmin, xmax, ymin, ymax = np.transpose(self._bbox_bounds)
        # A NaN centroid compares false
        with np.errstate(invalid='ignore'):
            return ((centroid[:, 0] < xmin - 0.5)
                    | (centroid[:, 0] > xmax + 0.5)
                    | (centroid[:, 1] < ymin - 0.5)
                    | (centroid[:, 1] > ymax + 0.5))

    @cached_property
    @_update_method_subpixels_docstring
    def flags(self):
        # numpydoc ignore: RT01
        """
        The bitwise quality flags.

        The footprint-based flags (e.g., ``'masked_pixels'``,
        ``'non_finite_data'``, and the overlap flags) are evaluated
        on the union of the "center"-method footprint used by the
        value statistics and the ``sum_method`` footprint used by the
        sum properties. The ``'no_overlap'`` flag is set only if neither
        footprint overlaps the data. The ``'non_finite_error'`` flag
        is evaluated on the ``sum_method`` footprint. The
        ``'sigma_clipped'``, ``'all_clipped'``, and ``'too_few_pixels'``
        flags are evaluated on the value-statistics footprint. The
        ``'too_few_pixels'`` flag is set when the aperture has a single
        valid pixel (after any sigma clipping), for which ``mean_err``
        and ``median_err`` are undefined, or when ``ddof`` is greater
        than zero and the number of valid pixels is not larger than
        ``ddof``. The ``'undefined_shape'``,
        ``'singular_covariance'``, and ``'centroid_outside_bbox'`` flags
        are always evaluated. Accessing ``flags`` computes the moment
        and covariance properties if they have not already been computed
        (the results are cached and shared with the corresponding shape
        properties).

        See `~photutils.aperture.decode_aperture_flags` for decoding
        flag values. The flags are:

        <flag_descriptions>
        """
        # The | allocates a new array, so the in-place |= below never
        # mutates the cached `_base_flags`
        base_flags = self._base_flags
        sum_flags = self._footprint_flags('sum')
        flags = base_flags | sum_flags
        # The aperture overlaps the data if either footprint does
        no_overlap = APERTURE_FLAGS.NO_OVERLAP
        flags &= ~no_overlap | (base_flags & sum_flags)
        flags[self._undefined_shape_mask] |= (
            APERTURE_FLAGS.UNDEFINED_SHAPE)
        flags[self._singular_covariance_mask] |= (
            APERTURE_FLAGS.SINGULAR_COVARIANCE)
        flags[self._centroid_outside_bbox_mask] |= (
            APERTURE_FLAGS.CENTROID_OUTSIDE_BBOX)
        return flags

    def decode_flags(self, *, return_bit_values=False):
        """
        Decode the source quality flags into individual components.

        This is a convenience method that calls
        `~photutils.aperture.decode_aperture_flags` with the `flags`
        property.

        Parameters
        ----------
        return_bit_values : bool, optional
            If `True`, return the decoded bit flags (integers) instead
            of the flag names (strings).

        Returns
        -------
        decoded : dict
            A dictionary mapping each aperture position `id` to the list
            of its active flag names (or bit values). The entries follow
            the position order.

        See Also
        --------
        photutils.aperture.decode_aperture_flags

        Examples
        --------
        >>> import numpy as np
        >>> from photutils.aperture import ApertureStats, CircularAperture
        >>> data = np.ones((25, 25))
        >>> mask = np.zeros(data.shape, dtype=bool)
        >>> mask[12, 12] = True
        >>> aper = CircularAperture([(12.0, 12.0), (0.0, 12.0)], r=3.0)
        >>> aperstats = ApertureStats(data, aper, mask=mask)
        >>> for source_id, names in aperstats.decode_flags().items():
        ...     print(source_id, names)
        1 ['masked_pixels']
        2 ['partial_overlap']
        """
        decoded = decode_aperture_flags(self._array('flags'),
                                        return_bit_values=return_bit_values)
        return {int(id_): flags
                for id_, flags in zip(self._array('id'), decoded,
                                      strict=True)}

    def _get_values(self, array):
        """
        Get a list of 1D arrays (one for each source) of unmasked
        aperture-weighted values from the input array.

        An array with a single NaN is returned for completely-masked
        sources.
        """
        if self.isscalar:
            array = (array,)
        return [arr.compressed() if len(arr.compressed()) > 0
                else np.array([np.nan]) for arr in array]

    @cached_property
    def _data_values_center(self):
        """
        A list of 1D arrays (one for each source) of unmasked
        aperture-weighted data values using the "center" method.

        An array with a single NaN is returned for completely-masked
        sources.
        """
        return self._get_values(self.data_cutout)

    @cached_property
    def moments(self):
        """
        Spatial moments up to 3rd order of the source.

        The result is a ``(4, 4)`` array for each aperture position,
        where element ``[i, j]`` is the sum of ``y**i * x**j`` times
        the pixel values. The coordinates are relative to the origin
        of the cutout (see `cutout_centroid`). The moments are NaN if
        no unmasked pixels remain in the aperture (e.g., if the
        aperture does not overlap the data or if all of its pixels are
        masked).
        """
        if self._center_gather_meta is not None:
            mom = self._block_result('moments').copy()
        else:
            mom = np.array([image_moments(arr, order=3)
                            for arr in self._moment_data_cutout])

        # A source with no unmasked pixels has no measurement, so its
        # moments are NaN and not the zero sums over no pixels
        mom[np.isnan(self._center_n_pixels)] = np.nan
        return mom

    @cached_property
    def moments_central(self):
        """
        Central moments (translation invariant) of the source up to 3rd
        order.

        The result is a ``(4, 4)`` array for each aperture position,
        where element ``[i, j]`` is the sum of
        ``(y - yc)**i * (x - xc)**j`` times the pixel values and
        ``(xc, yc)`` is the centroid (see `cutout_centroid`). The
        moments are NaN if no unmasked pixels remain in the aperture
        (e.g., if the aperture does not overlap the data or if all of
        its pixels are masked). If the unmasked pixels have a zero
        net flux, the centroid is undefined, so the zeroth moment is
        zero and the other moments are NaN.
        """
        if self._center_gather_meta is not None:
            mom = self._block_result('moments_central').copy()
        else:
            cutout_centroid = self._array('cutout_centroid')
            mom = np.array([image_moments(arr, center=(xcen_, ycen_),
                                          order=3)
                            for arr, xcen_, ycen_ in
                            zip(self._moment_data_cutout,
                                cutout_centroid[:, 0],
                                cutout_centroid[:, 1], strict=True)])

        mom[np.isnan(self._center_n_pixels)] = np.nan
        return mom

    @cached_property
    def cutout_centroid(self):
        """
        The ``(x, y)`` coordinate, relative to the cutout data, of the
        centroid within the aperture.

        The centroid is computed as the center of mass of the unmasked
        pixels within the aperture.
        """
        return centroid_from_moments(self._array('moments'))

    @cached_property
    def centroid(self):
        """
        The ``(x, y)`` coordinate of the centroid.

        The centroid is computed as the center of mass of the unmasked
        pixels within the aperture.
        """
        # The cutout is the bounding box clipped to the data, so its
        # origin is never negative.
        origin = np.transpose((np.maximum(self.bbox_xmin, 0),
                               np.maximum(self.bbox_ymin, 0)))
        return self.cutout_centroid + origin

    @cached_property
    def x_centroid(self):
        """
        The ``x`` coordinate of the centroid.

        The centroid is computed as the center of mass of the unmasked
        pixels within the aperture.
        """
        return np.transpose(self._array('centroid'))[0]

    @cached_property
    def y_centroid(self):
        """
        The ``y`` coordinate of the centroid.

        The centroid is computed as the center of mass of the unmasked
        pixels within the aperture.
        """
        return np.transpose(self._array('centroid'))[1]

    @cached_property
    def sky_centroid(self):
        """
        The sky coordinate of the centroid of the unmasked pixels within
        the aperture, returned as a `~astropy.coordinates.SkyCoord`
        object.

        The output coordinate frame is the same as the input ``wcs``.

        `None` if ``wcs`` is not input (an array of `None` values for
        more than one aperture position).
        """
        if self._wcs is None:
            return self._null_object
        return self._wcs.pixel_to_world(self.x_centroid, self.y_centroid)

    @cached_property
    def sky_centroid_icrs(self):
        """
        The sky coordinate in the International Celestial Reference
        System (ICRS) frame of the centroid of the unmasked pixels
        within the aperture, returned as a
        `~astropy.coordinates.SkyCoord` object.

        `None` if ``wcs`` is not input (an array of `None` values for
        more than one aperture position).
        """
        if self._wcs is None:
            return self._null_object
        return self.sky_centroid.icrs

    @cached_property
    def _bbox(self):
        """
        The `~photutils.aperture.BoundingBox` of the aperture, always as
        an iterable.
        """
        apertures = self._pixel_aperture
        if self.isscalar:
            apertures = (apertures,)
        return [aperture.bbox for aperture in apertures]

    @cached_property
    def bbox(self):
        """
        The `~photutils.aperture.BoundingBox` of the aperture.

        Note that the aperture bounding box is calculated using the
        exact size of the aperture, so it may be slightly larger than
        the region of nonzero weights in the aperture mask calculated
        using the "center" method.
        """
        return self._bbox

    @cached_property
    def _bbox_bounds(self):
        """
        The bounding box x and y minimum and maximum (inclusive)
        bounds, as an ``(n_positions, 4)`` array.

        When the aperture uses the default ``bbox`` implementation,
        the bounds are taken from the aperture's vectorized integer
        bounds, so no per-position `~photutils.aperture.BoundingBox`
        objects are created. An aperture subclass that overrides
        ``bbox`` falls back to reading the per-position objects.
        """
        aper = self._pixel_aperture
        if type(aper).bbox is PixelAperture.bbox:
            # Convert the exclusive upper bounds to inclusive
            return aper._bbox_bounds - [0, 1, 0, 1]

        bbox = self._array('bbox')
        # The reshape preserves the (n_positions, 4) shape when there
        # are zero positions
        return np.array([(bbox_.ixmin, bbox_.ixmax - 1,
                          bbox_.iymin, bbox_.iymax - 1)
                         for bbox_ in bbox], dtype=int).reshape(-1, 4)

    @cached_property
    def bbox_xmin(self):
        """
        The minimum ``x``-pixel index of the bounding box.
        """
        return np.transpose(self._bbox_bounds)[0]

    @cached_property
    def bbox_xmax(self):
        """
        The maximum ``x``-pixel index of the bounding box.

        Note that this value is inclusive, unlike numpy slice indices.
        """
        return np.transpose(self._bbox_bounds)[1]

    @cached_property
    def bbox_ymin(self):
        """
        The minimum ``y``-pixel index of the bounding box.
        """
        return np.transpose(self._bbox_bounds)[2]

    @cached_property
    def bbox_ymax(self):
        """
        The maximum ``y``-pixel index of the bounding box.

        Note that this value is inclusive, unlike numpy slice indices.
        """
        return np.transpose(self._bbox_bounds)[3]

    @cached_property
    def _center_n_pixels(self):
        """
        The number of unmasked pixels within each aperture using the
        "center" mask method.

        The result is a `~numpy.ndarray` of per-source pixel counts.
        Sources with no unmasked pixels are set to NaN.
        """
        meta = self._center_gather_meta
        if meta is not None:
            counts = meta[0]
            n_pixels = counts.astype(float)
            n_pixels[counts == 0] = np.nan
            return n_pixels
        n_pixels = np.array([np.sum(weight.filled(0.0))
                             for weight in self._weight_cutout_center])
        n_pixels[self._all_masked] = np.nan
        return n_pixels

    @cached_property
    def _sem(self):
        """
        The standard error of the mean for each aperture.

        The result is a `~numpy.ndarray` (without data units). It is
        computed as ``s / sqrt(N)``, where ``s`` is the sample (``N -
        1``) standard deviation and ``N`` is the number of unmasked
        pixels within the aperture. Sources with fewer than two unmasked
        pixels are set to NaN.
        """
        stats = self._mean_var
        if stats is not None:
            var = stats[1]
        else:
            var = np.array([np.var(values)
                            for values in self._data_values_center])
        n_pixels = self._center_n_pixels
        sem = np.full(self.n_positions, np.nan)
        mask = n_pixels >= 2
        # var is the population (ddof=0) variance, so var / (N - 1)
        # equals the squared standard error of the mean.
        sem[mask] = np.sqrt(var[mask] / (n_pixels[mask] - 1.0))
        return sem

    @cached_property
    def center_aper_area(self):
        """
        The total area of the unmasked pixels within the aperture using
        the "center" aperture mask method.
        """
        return self._center_n_pixels * (u.pix**2)

    @cached_property
    def sum_aper_area(self):
        """
        The total area of the unmasked pixels within the aperture using
        the input ``sum_method`` aperture mask method.
        """
        gather = self._fast_sum
        if gather is not None:
            area, overlap = gather.sum_area.copy(), gather.overlap
            area[overlap & (area == 0)] = np.nan
            return area << (u.pix**2)
        areas = np.array([np.sum(weight.filled(0.0))
                          for weight in self._weight_cutout])
        # NaN only when no sum-method pixel survives. The center-method
        # ``_all_masked`` flag must not be used here. When ``sum_method``
        # is not "center", unmasked boundary pixels can carry a nonzero
        # fractional area even if every center-method pixel is masked
        # (and their values then also contribute to ``sum``).
        areas[areas == 0] = np.nan
        return areas << (u.pix**2)

    @cached_property
    def sum(self):
        r"""
        The sum of the unmasked ``data`` values within the aperture,
        weighted by the aperture overlap fractions.

        .. math::

            F = \sum_{i \in A} w_i I_i

        where :math:`F` is ``sum``, :math:`w_i` are the aperture
        overlap fractions (1 for pixels entirely within the aperture),
        :math:`I_i` is the background-subtracted ``data``, and
        :math:`A` are the unmasked pixels in the aperture.

        Nonfinite pixel values (NaN and inf) are excluded
        (automatically masked). If ``sigma_clip`` is input, the
        sigma-clipped pixels are also excluded.
        """
        gather = self._fast_sum
        if gather is not None:
            result = gather.sum_aper.copy()
            area = gather.sum_area
            overlap = gather.overlap
            # No sum-method survivors -> NaN (matches the mask-based
            # path, which returns NaN for an all-masked aperture).
            result[overlap & (area == 0)] = np.nan
            if self._data_unit is not None:
                result <<= self._data_unit
            return result

        if self.sum_method == 'center':
            return self._finalize_value_stat(None, np.sum)

        data_values = self._get_values(self.data_sum_cutout)
        result = np.array([np.sum(arr) for arr in data_values])
        if self._data_unit is not None:
            result <<= self._data_unit
        return result

    @cached_property
    def sum_err(self):
        r"""
        The uncertainty of `sum`, propagated from the input ``error``
        array.

        Because `sum` is the sum of the pixel values weighted by their
        aperture overlap fractions, ``sum_err`` is the quadrature
        sum of the total errors over the unmasked pixels within the
        aperture, with each pixel variance weighted by the squared
        overlap fraction:

        .. math::

            \Delta F = \sqrt{\sum_{i \in A} w_i^2
                \sigma_{\mathrm{tot}, i}^2}

        where :math:`\Delta F` is the `sum_err`, :math:`w_i` are the
        aperture overlap fractions (1 for pixels entirely within the
        aperture), :math:`\sigma_{\mathrm{tot}, i}` are the pixel-wise
        total errors (``error``), and :math:`A` are the unmasked pixels
        in the aperture.

        Pixel values that are masked in the input ``data``, including
        any nonfinite pixel values (NaN and inf) that are automatically
        masked, are also masked in the error array.

        NaN if ``error`` is not input.
        """
        if self._error is None:
            err = self._null_value

        else:
            gather = self._fast_sum
            if gather is not None:
                variance = gather.var_aper.copy()
                area = gather.sum_area
                overlap = gather.overlap
                variance[overlap & (area == 0)] = np.nan
                err = np.sqrt(variance)
            else:
                if self.sum_method == 'center':
                    variance = self._variance_cutout_center
                else:
                    variance = self._variance_cutout

                var_values = [arr.compressed() if len(arr.compressed()) > 0
                              else np.array([np.nan]) for arr in variance]
                err = np.sqrt([np.sum(arr) for arr in var_values])

        if self._data_unit is not None:
            err <<= self._data_unit
        return err

    @cached_property
    def min(self):
        """
        The minimum of the unmasked pixel values within the aperture.
        """
        fast = None if self._minmax is None else self._minmax[0]
        return self._finalize_value_stat(fast, np.min)

    @cached_property
    def max(self):
        """
        The maximum of the unmasked pixel values within the aperture.
        """
        fast = None if self._minmax is None else self._minmax[1]
        return self._finalize_value_stat(fast, np.max)

    @cached_property
    def mean(self):
        """
        The mean of the unmasked pixel values within the aperture.
        """
        fast = None if self._mean_var is None else self._mean_var[0]
        return self._finalize_value_stat(fast, np.mean)

    @cached_property
    def mean_err(self):
        r"""
        The standard error of the `mean`.

        ``mean_err`` is the standard deviation of the sampling
        distribution of the mean:

        .. math::

            \sigma_{\bar{x}} = \frac{s}{\sqrt{N}}

        where :math:`s` is the sample standard deviation (computed with
        ``N - 1`` in the denominator) and :math:`N` is the number of
        unmasked pixels within the aperture (`center_aper_area`).

        Because :math:`s` is the spread of the pixel values within the
        aperture, ``mean_err`` is the noise uncertainty of the `mean`
        only when the pixel values differ by noise alone (e.g., on
        a flat background). A source or other structure within the
        aperture also adds to :math:`s`, which makes ``mean_err``
        larger than the noise uncertainty of the `mean`. When
        ``sum_method='center'`` and ``sigma_clip`` is not input, the
        noise uncertainty of the `mean` propagated from the ``error``
        array is `sum_err` divided by the number of unmasked pixels
        (`center_aper_area`).

        Apertures with fewer than two unmasked pixels have an undefined
        standard error and are set to NaN.
        """
        result = self._sem.copy()
        if self._data_unit is not None:
            result <<= self._data_unit
        return result

    @cached_property
    def median(self):
        """
        The median of the unmasked pixel values within the aperture.
        """
        fast = None if self._order_stats is None else self._order_stats[2]
        return self._finalize_value_stat(fast, np.median)

    @cached_property
    def median_err(self):
        r"""
        The standard error of the `median`.

        ``median_err`` is the large-sample approximation of the standard
        error of the median:

        .. math::

            \sigma_{\mathrm{med}} \approx \sqrt{\frac{\pi}{2}}
                \ \frac{s}{\sqrt{N}}

        where :math:`s` is the sample standard deviation (computed with
        ``N - 1`` in the denominator) and :math:`N` is the number of
        unmasked pixels within the aperture (`center_aper_area`).

        As with `mean_err`, :math:`s` is the spread of the pixel values
        within the aperture, so ``median_err`` is the noise uncertainty
        of the `median` only when the pixel values differ by noise alone
        (e.g., on a flat background). A source or other structure within
        the aperture adds to :math:`s`, which makes ``median_err``
        larger than the noise uncertainty of the `median`.

        This approximation assumes that the pixel values are
        approximately normally distributed. Apertures with fewer than
        two unmasked pixels have an undefined standard error and are set
        to NaN.
        """
        result = np.sqrt(np.pi / 2.0) * self._sem
        if self._data_unit is not None:
            result <<= self._data_unit
        return result

    @cached_property
    def mode(self):
        """
        The mode of the unmasked pixel values within the aperture.

        The mode is estimated as ``(3 * median) - (2 * mean)``.
        """
        return 3.0 * self.median - 2.0 * self.mean

    @cached_property
    def _variance(self):
        """
        The variance of the unmasked pixel values within each aperture
        as a plain `~numpy.ndarray` (without data units).

        The population (``ddof=0``) variance is computed using the fast
        Cython reduction when available and otherwise the mask-based
        per-source code path. When ``self.ddof`` is nonzero, the result
        is rescaled by ``N / (N - ddof)``, where ``N`` is the number of
        unmasked pixels within the aperture. Apertures with ``N <=
        ddof`` unmasked pixels are set to NaN.
        """
        fast = None if self._mean_var is None else self._mean_var[1]
        var = self._finalize_value_stat(fast, np.var, apply_unit=False)
        if self.ddof == 0:
            return var
        n_pixels = self._center_n_pixels
        result = np.full(self.n_positions, np.nan)
        mask = n_pixels > self.ddof
        result[mask] = (var[mask] * n_pixels[mask]
                        / (n_pixels[mask] - self.ddof))
        return result

    @cached_property
    def std(self):
        """
        The standard deviation of the unmasked pixel values within the
        aperture.

        The divisor used in the calculation is ``N - ddof``, where ``N``
        is the number of unmasked pixels within the aperture and ``ddof``
        is the value of the ``ddof`` keyword (default 0).
        """
        result = np.sqrt(self._variance)
        if self._data_unit is not None:
            result <<= self._data_unit
        return result

    @cached_property
    def mad_std(self):
        r"""
        The standard deviation of the unmasked pixel values within the
        aperture, calculated using the `median absolute deviation (MAD)
        <https://en.wikipedia.org/wiki/Median_absolute_deviation>`_.

        The standard deviation estimator is given by:

        .. math::

            \sigma \approx \frac{\textrm{MAD}}{\Phi^{-1}(3/4)}
                \approx 1.4826 \ \textrm{MAD}

        where :math:`\Phi^{-1}(P)` is the normal inverse cumulative
        distribution function evaluated at probability :math:`P = 3/4`.
        """
        fast = None if self._mad is None else self._mad * _MAD_STD_SCALE
        return self._finalize_value_stat(fast, mad_std)

    @cached_property
    def var(self):
        """
        The variance of the unmasked pixel values within the aperture.

        The divisor used in the calculation is ``N - ddof``, where ``N``
        is the number of unmasked pixels within the aperture and ``ddof``
        is the value of the ``ddof`` keyword (default 0).
        """
        result = self._variance.copy()
        if self._data_unit is not None:
            result <<= self._data_unit**2
        return result

    @cached_property
    def biweight_location(self):
        """
        The biweight location of the unmasked pixel values within the
        aperture.

        The tuning constant is fixed at ``c=6``, the default value
        used by `astropy.stats.biweight_location`.
        """
        fast = None if self._biweight is None else self._biweight[0]
        return self._finalize_value_stat(fast, biweight_location)

    @cached_property
    def biweight_midvariance(self):
        """
        The biweight midvariance of the unmasked pixel values within the
        aperture.

        The tuning constant is fixed at ``c=9``, the default value
        used by `astropy.stats.biweight_midvariance`.

        The biweight midvariance is not an unbiased estimate of the
        variance of normally distributed data. For a large number of
        pixels that are not sigma clipped, it is 1.8% larger than the
        variance. With sigma clipping at 3 standard deviations, it is
        within 0.3% of the variance for a few hundred pixels or more.
        """
        fast = None if self._biweight is None else self._biweight[1]
        return self._finalize_value_stat(fast, biweight_midvariance,
                                         square_unit=True)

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
    def _raw_covariance_det(self):
        """
        The determinant of the raw ``(N, 2, 2)`` covariance matrix.

        It is computed once and shared by `_covariance`,
        `_singular_covariance_mask`, and `_undefined_shape_mask`.
        """
        return covariance_determinant(self._raw_covariance)

    @cached_property
    def _raw_covariance(self):
        """
        The raw ``(N, 2, 2)`` covariance matrix of the 2D Gaussian
        function that has the same normalized second-order moments as
        the source, before any regularization.

        This unregularized matrix is shared by `_covariance` (which
        regularizes a copy) and by `_singular_covariance_mask` and
        `_undefined_shape_mask` (which test it for singularity and
        validity). Callers that modify the matrix in place must operate
        on a copy so the cached value is not corrupted.
        """
        return covariance_from_moments(self._array('moments_central'))

    @cached_property
    def _covariance(self):
        """
        The covariance matrix of the 2D Gaussian function that has the
        same second-order moments as the source, always as an iterable.
        """
        return regularize_covariance(
            self._raw_covariance, determinant=self._raw_covariance_det)

    @cached_property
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
        the second-order moments are not positive semidefinite.
        """
        return self._covariance * (u.pix**2)

    @cached_property
    def covariance_eigvals(self):
        """
        The two eigenvalues of the `covariance` matrix in decreasing
        order.
        """
        return eigvals_from_covariance(self._covariance) * u.pix**2

    @cached_property
    def semimajor_axis(self):
        """
        The 1-sigma standard deviation along the semimajor axis of the
        2D Gaussian function that has the same second-order central
        moments as the source.
        """
        eigvals = self._array('covariance_eigvals')
        return np.sqrt(eigvals[:, 0])

    @cached_property
    def semiminor_axis(self):
        """
        The 1-sigma standard deviation along the semiminor axis of the
        2D Gaussian function that has the same second-order central
        moments as the source.
        """
        eigvals = self._array('covariance_eigvals')
        return np.sqrt(eigvals[:, 1])

    @cached_property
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
        a Gaussian source in an aperture that contains nearly all of its
        light. The moments are computed from the pixels in the aperture,
        so the value depends on the aperture size. The extended wings of
        a star-like profile and any residual background increase it, and
        truncation at the aperture edge decreases it. For example, for a
        Moffat profile with a beta of 3, it is larger than the true FWHM
        by a factor of about 1.35 in a circular aperture with a radius
        of twice the FWHM. For a Gaussian source, it is smaller by about
        11% in a circular aperture with a radius equal to the FWHM, and
        larger by about 20% on a residual background of 1% of its peak
        value in a circular aperture with a radius of twice the FWHM. To
        measure the FWHM of star-like sources, fit a PSF model to their
        cores instead, for example with `~photutils.psf.fit_fwhm`.
        """
        return 2.0 * np.sqrt(np.log(2.0) * (self.semimajor_axis**2
                                            + self.semiminor_axis**2))

    @cached_property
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
    def sky_orientation(self):
        """
        The position angle on the sky of the major axis of the 2D
        Gaussian function that has the same second-order moments as the
        source.

        The pixel `covariance` matrix is transported to the local
        tangent plane with the WCS Jacobian evaluated at each source
        `centroid`, which accounts for the WCS rotation, parity,
        and any local distortion. The position angle is measured
        from North toward East (i.e., counterclockwise on the sky)
        in the celestial frame of the input ``wcs`` and is in the
        range (-90, 90] degrees. This is the same convention as
        the ``theta`` parameter of the sky-based apertures (e.g.,
        `~photutils.aperture.SkyEllipticalAperture`).

        `None` if ``wcs`` is not input (an array of `None` values for
        more than one aperture position). NaN where the `centroid` is
        outside the bounding box of a ``gwcs`` WCS.
        """
        if self._wcs is None:
            return self._null_object
        sky_cov = pixel_to_sky_covariance(self._wcs, self._covariance,
                                          self._array('centroid'))
        return sky_orientation_from_covariance(sky_cov) * u.deg

    @cached_property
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
    def ellipticity(self):
        r"""
        1.0 minus the ratio of the lengths of the semiminor and
        semimajor axes (or 1.0 divided by the `elongation`, subtracted
        from 1.0).

        .. math::

            \mathrm{ellipticity} = \frac{a - b}{a} = 1 - \frac{b}{a}
                                 = 1 - \frac{1}{\mathrm{elongation}}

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
    def covariance_xx(self):
        r"""
        The ``(0, 0)`` element of the `covariance` matrix, representing
        :math:`\sigma_x^2`, in units of pixel**2.
        """
        return self._covariance[:, 0, 0] * u.pix**2

    @cached_property
    def covariance_yy(self):
        r"""
        The ``(1, 1)`` element of the `covariance` matrix, representing
        :math:`\sigma_y^2`, in units of pixel**2.
        """
        return self._covariance[:, 1, 1] * u.pix**2

    @cached_property
    def covariance_xy(self):
        r"""
        The ``(0, 1)`` and ``(1, 0)`` elements of the `covariance`
        matrix, representing :math:`\sigma_{xy}` (the covariance of
        ``x`` and ``y``), in units of pixel**2.
        """
        return self._covariance[:, 0, 1] * u.pix**2

    @cached_property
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

        The isophotal limit of a source is well represented by :math:`R
        \approx 3`.
        """
        return ((np.cos(self.orientation) / self.semimajor_axis)**2
                + (np.sin(self.orientation) / self.semiminor_axis)**2)

    @cached_property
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

        The isophotal limit of a source is well represented by
        :math:`R \approx 3`.
        """
        return ((np.sin(self.orientation) / self.semimajor_axis)**2
                + (np.cos(self.orientation) / self.semiminor_axis)**2)

    @cached_property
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

        The isophotal limit of a source is well represented by :math:`R
        \approx 3`.
        """
        return (2.0 * np.cos(self.orientation) * np.sin(self.orientation)
                * ((1.0 / self.semimajor_axis**2)
                   - (1.0 / self.semiminor_axis**2)))

    @cached_property
    def gini(self):
        r"""
        The `Gini coefficient
        <https://en.wikipedia.org/wiki/Gini_coefficient>`_ of the
        unmasked pixel values within the aperture.

        The Gini coefficient of the distribution of absolute flux values
        is calculated using the prescription from `Lotz et al. 2004
        <https://ui.adsabs.harvard.edu/abs/2004AJ....128..163L/abstract>`_
        (Eq. 6) as:

        .. math::

            G = \frac{1}{\overline{|x|} \, n \, (n - 1)}
                \sum_{i=1}^{n} (2i - n - 1) \left | x_i \right |

        where the :math:`n` pixel values :math:`x_i` are sorted in order
        of increasing absolute value and :math:`\overline{|x|}` is the
        mean of their absolute values. If all pixel values are zero, the
        Gini coefficient is zero.

        Negative pixel values are used via their absolute value. Invalid
        values (NaN and inf) in the input are automatically excluded
        from the calculation. If only a single finite pixel remains
        after filtering, the Gini coefficient is 0.0. If no unmasked
        pixels remain, the Gini coefficient is NaN.
        """
        # Mask the nonfinite values (e.g., the NaN of a completely
        # masked source) so that gini does not warn about them
        return self._finalize_value_stat(
            self._gini, lambda arr: gini_func(arr, mask=~np.isfinite(arr)),
            apply_unit=False)


# Subclasses get their names from __init_subclass__
ApertureStats._cached_properties = get_cached_property_names(ApertureStats)


def __getattr__(name):
    # DEFAULT_COLUMNS is a deprecated public name for the 3.0 default
    # to_table() columns, which did not include the flags column.
    if name == 'DEFAULT_COLUMNS':
        msg = ('DEFAULT_COLUMNS was deprecated in version 3.1 and will be '
               'removed in version 4.0. Use the '
               'ApertureStats.default_columns attribute instead.')
        warnings.warn(msg, PhotutilsDeprecationWarning, stacklevel=2)
        return ['id', 'x_centroid', 'y_centroid', 'sky_centroid', 'sum',
                'sum_err', 'sum_aper_area', 'center_aper_area', 'min', 'max',
                'mean', 'median', 'mode', 'std', 'mad_std', 'var',
                'biweight_location', 'biweight_midvariance', 'fwhm',
                'semimajor_axis', 'semiminor_axis', 'orientation',
                'eccentricity']

    msg = f'module {__name__!r} has no attribute {name!r}'
    raise AttributeError(msg)
