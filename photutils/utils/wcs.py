# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for computing the on-sky area of image pixels and the sky
covariance of pixel positions from a WCS.
"""

import warnings

import astropy.units as u
import numpy as np
from astropy.utils.exceptions import AstropyUserWarning
from astropy.utils.masked import Masked

from photutils.utils._moments import PSD_RTOL, is_invalid_xy_covariance
from photutils.utils._moments import (
    pixel_to_sky_covariance as transport_covariance)
from photutils.utils._validation import validate_positive_int
from photutils.utils._wcs_helpers import (compute_pixel_to_sky_jacobians,
                                          validate_wcs)

__all__ = ['compute_pixel_area_map', 'compute_pixel_areas',
           'pixel_to_sky_covariance']


def compute_pixel_areas(wcs, x, y):
    """
    Compute the on-sky area of the pixels at the given positions.

    The area of a pixel is the area of the parallelogram spanned by
    its two edge vectors on the sky, which is the absolute determinant
    of the local forward WCS Jacobian ``d(sky_arcsec)/d(pixel)``. The
    Jacobian is evaluated by central finite differences half a pixel
    either side of each position, so the area is exact for a locally
    quadratic distortion in the small-angle limit. The finite pixel
    size adds a relative error of order ``h**2`` for a pixel that
    subtends an angle ``h`` in radians. The size of the error depends
    on the projection. It is below 1e-6 at 0.1 deg per pixel and
    negligible for imaging data. The area is well defined at
    the celestial poles and across the longitude wraparound.

    Parameters
    ----------
    wcs : WCS object
        A world coordinate system (WCS) transformation that
        supports the `astropy shared interface for WCS
        <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_ (e.g.,
        `astropy.wcs.WCS`, `gwcs.wcs.WCS`). The WCS must be a
        two-dimensional celestial WCS.

    x, y : float or array_like
        The pixel coordinates. Both must have the same shape.

    Returns
    -------
    areas : float or `~numpy.ndarray`
        The pixel areas in arcsec\\ :sup:`2`, with the same shape as
        ``x`` and ``y``. A float is returned for scalar input. The area
        is NaN for a nonfinite position or a position where the WCS is
        undefined (e.g., outside the valid region of the projection).

    See Also
    --------
    compute_pixel_area_map

    Notes
    -----
    The pixel area of a distorted image typically varies by a few
    percent across the field. Multiplying a surface brightness image
    (e.g., in MJy/sr) by a single nominal pixel area therefore leaves
    a position-dependent error in the resulting fluxes. This function
    gives the area of each pixel from the WCS instead.

    Examples
    --------
    >>> import numpy as np
    >>> from photutils.datasets import make_wcs
    >>> from photutils.utils import compute_pixel_areas
    >>> wcs = make_wcs((100, 100))
    >>> areas = compute_pixel_areas(wcs, [10.0, 50.0], [20.0, 50.0])
    >>> print(np.round(areas, 6))  # arcsec**2
    [0.01 0.01]
    """
    validate_wcs(wcs, high_level=False)

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        msg = 'x and y must have the same shape'
        raise ValueError(msg)

    jacobians = compute_pixel_to_sky_jacobians(wcs, x, y)

    # The explicit 2x2 determinant is much faster than np.linalg.det on
    # a stack of small matrices and propagates NaN without raising a
    # warning.
    areas = np.abs(jacobians[:, 0, 0] * jacobians[:, 1, 1]
                   - jacobians[:, 0, 1] * jacobians[:, 1, 0])

    # An infinite position gives coincident offset points and thus a
    # zero area. Report NaN for any nonfinite position instead.
    finite = (np.isfinite(x) & np.isfinite(y)).ravel()
    areas = np.where(finite, areas, np.nan).reshape(x.shape)
    if areas.ndim == 0:
        return float(areas)
    return areas


def _is_positive_int(value):
    """
    Return whether ``value`` is a positive integer (and not a bool).
    """
    return (isinstance(value, (int, np.integer))
            and not isinstance(value, (bool, np.bool_)) and value > 0)


def _compute_areas_at_every_pixel(wcs, ny, nx):
    """
    Evaluate `compute_pixel_areas` directly at every pixel of an image
    with the given ``(ny, nx)`` shape.

    The image is evaluated in blocks of rows so that the temporary
    arrays of the Jacobian computation, which take about 500 bytes per
    pixel at their peak, stay bounded for large images. The result is
    identical to a single evaluation of the whole image.
    """
    max_block_pixels = 2**18
    n_rows = max(1, max_block_pixels // nx)
    areas = np.empty((ny, nx))
    x = np.arange(nx, dtype=float)
    for y0 in range(0, ny, n_rows):
        y1 = min(y0 + n_rows, ny)
        xx, yy = np.meshgrid(x, np.arange(y0, y1, dtype=float))
        areas[y0:y1] = compute_pixel_areas(wcs, xx, yy)
    return areas


def compute_pixel_area_map(wcs, shape, *, interpolate=True, step=None):
    """
    Compute the on-sky area of every pixel in an image.

    By default, the areas are computed with `compute_pixel_areas` on
    a coarse grid of positions and then interpolated onto the full
    image grid with a bicubic spline. Distortions vary smoothly on
    scales far larger than the grid spacing, so the interpolation error
    is negligible compared with the variation in area that the map
    captures. Set ``interpolate=False`` to instead evaluate the area
    directly at every pixel.

    Parameters
    ----------
    wcs : WCS object
        A world coordinate system (WCS) transformation that
        supports the `astropy shared interface for WCS
        <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_ (e.g.,
        `astropy.wcs.WCS`, `gwcs.wcs.WCS`). The WCS must be a
        two-dimensional celestial WCS.

    shape : 2-tuple of int
        The ``(ny, nx)`` shape of the image.

    interpolate : bool, optional
        Whether to interpolate the areas from a coarse grid. If
        `False`, the area is evaluated directly at every pixel with
        `compute_pixel_areas`. That is exact but slower (a few seconds
        for a 4096 x 4096 image). For any image more than a few dozen
        pixels on a side, interpolation is faster than direct evaluation
        at every step of 2 or more (about 3 times at a step of 2 and
        more than 10 times at a step of 4), so a small step is not a
        reason to disable it. Set ``interpolate=False`` only when the
        exact per-pixel areas are wanted.

    step : int or None, optional
        The spacing in pixels of the coarse grid on which the areas are
        evaluated. The grid extends two steps before the first pixel
        and at least one step beyond the last pixel, so the
        interpolation never extrapolates and the spline is well defined
        for any image shape. Steps from about 32 to 128 give equivalent
        results. Smaller steps only add runtime and larger steps lose
        accuracy on strongly distorted or very wide fields. The largest
        allowed step is ``min(shape) // 8`` (and at least 1), so that
        the coarse grid always has at least eight intervals across the
        image. If `None`, the step is 64 or the largest allowed step,
        whichever is smaller. A larger step than allowed is reduced to
        the largest allowed step with a warning. A step of 1 samples
        every pixel, so the area is then evaluated directly at every
        pixel without interpolation, as if ``interpolate`` were `False`.
        ``step`` must be `None` if ``interpolate`` is `False`.

    Returns
    -------
    areas : `~numpy.ndarray`
        The 2D array of pixel areas in arcsec\\ :sup:`2`, with the same
        shape as the image. The area is NaN for pixels where the WCS is
        undefined (e.g., outside the valid region of the projection).

    See Also
    --------
    compute_pixel_areas

    Notes
    -----
    If any node of the padded coarse grid lies outside the valid region
    of the projection, which can happen for an all-sky map even when
    every image pixel is valid, the areas are instead evaluated directly
    at every pixel with `compute_pixel_areas`, as if ``interpolate``
    were `False`.

    Examples
    --------
    >>> import numpy as np
    >>> from photutils.datasets import make_wcs
    >>> from photutils.utils import compute_pixel_area_map
    >>> shape = (100, 100)
    >>> wcs = make_wcs(shape)
    >>> areas = compute_pixel_area_map(wcs, shape)
    >>> areas.shape
    (100, 100)
    >>> print(np.round(areas[50, 50], 6))  # arcsec**2
    0.01
    """
    validate_wcs(wcs, high_level=False)

    msg = 'shape must be two positive integers'
    try:
        ny, nx = shape
    except (TypeError, ValueError):
        raise ValueError(msg) from None
    if not (_is_positive_int(ny) and _is_positive_int(nx)):
        raise ValueError(msg)

    if not isinstance(interpolate, (bool, np.bool_)):
        msg = f'interpolate must be a boolean, got {interpolate!r}'
        raise TypeError(msg)
    if not interpolate:
        if step is not None:
            msg = 'step must be None when interpolate=False'
            raise ValueError(msg)
        return _compute_areas_at_every_pixel(wcs, ny, nx)

    # Ensure the image spans at least eight grid intervals so that large
    # steps on smaller images do not leave the spline with too few
    # knots.
    max_step = max(1, min(ny, nx) // 8)
    if step is None:
        step = min(64, max_step)
    else:
        step = validate_positive_int(step, 'step')
        if step > max_step:
            if max_step == 1:
                msg = (f'step={step} was reduced to 1, so the area is '
                       'evaluated directly at every pixel')
            else:
                msg = (f'step={step} was reduced to {max_step} so that '
                       'the coarse grid has at least eight intervals '
                       'across the image')
            warnings.warn(msg, AstropyUserWarning)
            step = max_step

    # A step of 1 samples every pixel, so evaluate the areas directly
    # instead of interpolating them from themselves. This check comes
    # after the step is validated and capped so that a capped step still
    # warns before taking the direct path.
    if step == 1:
        return _compute_areas_at_every_pixel(wcs, ny, nx)

    # Coarse grid padded by two steps beyond each edge. This gives the
    # spline at least five knots per axis and keeps the interpolation
    # inside the sampled region for every pixel.
    grid_y = np.arange(-2 * step, ny + 2 * step, step, dtype=float)
    grid_x = np.arange(-2 * step, nx + 2 * step, step, dtype=float)
    xx, yy = np.meshgrid(grid_x, grid_y)
    coarse = compute_pixel_areas(wcs, xx, yy)

    # A NaN anywhere on the coarse grid would make the spline NaN at
    # every pixel. That happens when a node lies outside the valid
    # region of the projection, which the padding can do even when every
    # image pixel is valid (e.g., an all-sky map). Evaluate the areas
    # directly at every pixel in that case.
    if not np.all(np.isfinite(coarse)):
        return _compute_areas_at_every_pixel(wcs, ny, nx)

    # scipy.interpolate is slow to import, so it is imported only when needed
    from scipy.interpolate import RectBivariateSpline

    spline = RectBivariateSpline(grid_y, grid_x, coarse)
    return spline(np.arange(ny, dtype=float), np.arange(nx, dtype=float))


def _as_pixel_array(value, name, unit):
    """
    Return an input as a float array in pixel units.

    An input with units (e.g., a `~astropy.units.Quantity` or a table
    column) is converted to ``unit``. The masked values of a
    `~numpy.ma.MaskedArray` or an `~astropy.utils.masked.Masked` input
    are replaced with NaN.
    """
    value_unit = getattr(value, 'unit', None)
    if isinstance(value, u.Quantity):
        value = value.value

    mask = None
    if isinstance(value, Masked):
        mask = value.mask
        value = value.unmasked
    elif np.ma.isMaskedArray(value):
        mask = np.ma.getmaskarray(value)
        value = value.data

    array = np.asarray(value)
    if array.dtype.kind not in 'biuf':
        msg = f'{name} must be numeric'
        raise TypeError(msg)
    array = array.astype(float, copy=False)
    if mask is not None:
        array = np.where(mask, np.nan, array)

    if value_unit is not None:
        try:
            array = array * u.Unit(value_unit).to(unit)
        except u.UnitConversionError:
            msg = f'{name} must be in units of {unit}'
            raise ValueError(msg) from None
    return array


def pixel_to_sky_covariance(wcs, x, y, covariance):
    """
    Convert pixel position covariance matrices to sky position
    covariance matrices.

    The pixel covariance matrix of each position is transported to the
    plane tangent to the sky at that position with the local forward WCS
    Jacobian ``F`` (``sky_covariance = F covariance F^T``). The
    Jacobian is evaluated by central finite differences half a pixel
    on either side of each position (see `compute_pixel_areas`), so
    the result follows the distortion across the field and is well
    defined at the celestial poles and across the longitude wraparound.
    The finite differences ignore the bounding box of a gwcs that is
    input directly or through a high-level wrapper, so the matrices are
    defined for positions within half a pixel of the bounding-box edge.

    The propagation is linear, so it assumes that the errors are small
    compared with the scale over which the WCS distortion changes.

    Parameters
    ----------
    wcs : WCS object
        A world coordinate system (WCS) transformation that
        supports the `astropy shared interface for WCS
        <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_ (e.g.,
        `astropy.wcs.WCS`, `gwcs.wcs.WCS`). The WCS must be a
        two-dimensional celestial WCS.

    x, y : float, array_like, or `~astropy.units.Quantity`
        The pixel coordinates. Both must have the same shape. An input
        with units (e.g., a `~astropy.units.Quantity` or a table column)
        must be in pixel units.

    covariance : array_like or `~astropy.units.Quantity`
        The covariance matrices of the ``x`` and ``y`` pixel coordinates
        in pixel\\ :sup:`2`, with rows and columns ordered ``(x, y)``.
        The shape must be the shape of ``x`` and ``y`` followed by
        ``(2, 2)``, or be broadcastable to it (e.g., a single
        ``(2, 2)`` matrix is used for every position). Each matrix must
        be symmetric and positive semidefinite to within the rounding
        of its data type. An input with units must be in
        pixel\\ :sup:`2` units.

    Returns
    -------
    sky_covariance : `~astropy.units.Quantity`
        The covariance matrices of the sky positions in
        arcsec\\ :sup:`2`, with the shape of ``x`` and ``y`` followed
        by ``(2, 2)``. The rows and columns are ordered ``(lon, lat)``,
        the longitude and latitude directions of the celestial frame of
        the ``wcs``. For an equatorial frame (e.g., ICRS), they are the
        Right Ascension and Declination directions. The longitude
        offsets are great-circle angles (i.e., they include the cos(lat)
        factor). The square roots of the diagonal elements are the
        1-sigma errors along the longitude and latitude directions.
        A matrix is NaN where the position or any element of its
        pixel matrix is NaN or masked, where the position or a
        variance is infinite, where the position is outside the
        bounding box of a gwcs, or where the WCS is undefined (e.g.,
        outside the valid region of the projection). A pixel matrix
        at a position that is not finite or is masked, or with a NaN
        or masked element or an infinite variance, is not validated.

    Raises
    ------
    TypeError
        If ``wcs`` does not support the astropy shared interface for
        WCS, or if an input is not numeric.

    ValueError
        If ``wcs`` does not have exactly two pixel dimensions and two
        world axes or does not have exactly one celestial longitude
        axis and one celestial latitude axis, if a ``covariance``
        matrix is not symmetric or not positive semidefinite (e.g.,
        it has an infinite off-diagonal element and finite variances),
        if the shapes of the inputs are inconsistent, or if an input
        with units is not in pixel units.

    See Also
    --------
    compute_pixel_areas

    Examples
    --------
    Convert the covariance matrix of a position with errors of 0.1 and
    0.2 pixels along ``x`` and ``y`` and a correlation of 0.5:

    >>> import numpy as np
    >>> from photutils.datasets import make_wcs
    >>> from photutils.utils import pixel_to_sky_covariance
    >>> wcs = make_wcs((100, 100))  # 0.1 arcsec pixels
    >>> x_err = 0.1
    >>> y_err = 0.2
    >>> xy_cov = 0.5 * x_err * y_err
    >>> covariance = np.array([[x_err**2, xy_cov], [xy_cov, y_err**2]])
    >>> sky_cov = pixel_to_sky_covariance(wcs, 50.0, 50.0, covariance)
    >>> sky_cov  # doctest: +FLOAT_CMP
    <Quantity [[0.0002384, 0.0001799],
               [0.0001799, 0.0002616]] arcsec2>

    The errors along the longitude and latitude directions are the
    square roots of the diagonal elements:

    >>> np.sqrt(np.diagonal(sky_cov))  # doctest: +FLOAT_CMP
    <Quantity [0.01544012, 0.01617413] arcsec>
    """
    # The WCS is checked first so that an invalid WCS raises an error
    # even when no position is finite.
    validate_wcs(wcs, high_level=False)

    x = _as_pixel_array(x, 'x', u.pix)
    y = _as_pixel_array(y, 'y', u.pix)
    if x.shape != y.shape:
        msg = 'x and y must have the same shape'
        raise ValueError(msg)

    # The tolerances of the symmetry and positive semidefinite tests
    # follow the precision of the input matrices. A matrix computed in
    # single precision is symmetric only to single precision. Half
    # precision is too coarse to validate, so the tolerances are not
    # relaxed beyond single precision.
    rtol = PSD_RTOL
    dtype = getattr(covariance, 'dtype', None)
    if dtype is None:
        dtype = np.asarray(covariance).dtype
    if np.issubdtype(dtype, np.floating):
        eps = min(np.finfo(dtype).eps, np.finfo(np.float32).eps)
        rtol *= max(eps / np.finfo(float).eps, 1.0)

    covariance = _as_pixel_array(covariance, 'covariance', u.pix**2)
    shape = (*x.shape, 2, 2)
    msg = ('covariance must be broadcastable to the shape of x and y '
           'followed by (2, 2)')
    if covariance.shape[-2:] != (2, 2):
        raise ValueError(msg)
    try:
        covariance = np.broadcast_to(covariance, shape).reshape(-1, 2, 2)
    except ValueError:
        raise ValueError(msg) from None

    xycen = np.column_stack((x.ravel(), y.ravel()))
    var_x = covariance[:, 0, 0]
    var_y = covariance[:, 1, 1]
    cov_xy = covariance[:, 0, 1]
    cov_yx = covariance[:, 1, 0]

    # A matrix at a position that is not finite, or with a variance
    # that is not finite or a NaN element, gives a NaN matrix below
    # and is not validated.
    validated = (np.all(np.isfinite(xycen), axis=1)
                 & np.isfinite(var_x) & np.isfinite(var_y)
                 & ~np.isnan(cov_xy) & ~np.isnan(cov_yx))

    # Ignore floating-point errors from infinite off-diagonal elements
    with np.errstate(over='ignore', invalid='ignore'):
        tolerance = rtol * (np.abs(var_x) + np.abs(var_y))
        if np.any(validated & (np.abs(cov_xy - cov_yx) > tolerance)):
            msg = 'covariance must be symmetric'
            raise ValueError(msg)

        invalid = ((var_x < 0) | (var_y < 0)
                   | is_invalid_xy_covariance(np.sqrt(np.abs(var_x)),
                                              np.sqrt(np.abs(var_y)),
                                              cov_xy, rtol=rtol))
    if np.any(validated & invalid):
        msg = 'covariance must be positive semidefinite'
        raise ValueError(msg)

    sky_covariance = transport_covariance(wcs, covariance, xycen)

    # A matrix on the boundary of validity (a correlation of +1 or -1)
    # can give a variance that is slightly negative from rounding. The
    # clip keeps NaN variances. The off-diagonal elements are averaged
    # so that the matrices are exactly symmetric.
    for i in (0, 1):
        sky_covariance[:, i, i] = np.maximum(sky_covariance[:, i, i], 0.0)
    off_diagonal = 0.5 * (sky_covariance[:, 0, 1] + sky_covariance[:, 1, 0])
    sky_covariance[:, 0, 1] = off_diagonal
    sky_covariance[:, 1, 0] = off_diagonal

    return sky_covariance.reshape(shape) << u.arcsec**2
