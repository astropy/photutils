# Licensed under a 3-clause BSD style license - see LICENSE.rst
# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
# cython: freethreading_compatible=True
"""
Batch Cython drivers for `~photutils.segmentation.SourceCatalog`
per-source computations.

Each driver accumulates per-pixel contributions directly into
per-source outputs without generating per-source cutouts or making
per-source Python calls. The per-pixel segmentation masking (mask or
mirror-correct) uses the same helper as the aperture batch drivers, so
the two packages share the same masking semantics.

The moment kernels accumulate the raw and central spatial moments (and
the raw centroid error sums) over each source's segment bounding box,
using cutout-frame coordinates, so that the moment-based properties
never need per-source cutout arrays. The segment gather packs the
unmasked segment pixel values of all sources into a single array for
the pixel-statistics properties (e.g., ``segment_flux``).

The fractional-flux radius solver additionally runs its bracketed
root-find entirely in C, using the ``brentq`` implementation exported
by ``scipy.optimize.cython_optimize``, so that no Python call is made
per root-finder iteration. Its prepared per-source inputs (the cleaned
cutouts) are packed into one buffer, so the preparation and the solve
run their per-source computations without the GIL.

The source loops run without the GIL and use no global mutable state,
so this module is safe to use from multiple threads, including on
free-threaded Python builds.

The image arrays are declared with fused types, so the drivers read
C-contiguous float32 or float64 images and int32 or intp segmentation
images directly, without the caller making full-image copies. All of
the floating-point images passed in one call must have the same dtype.
Each pixel value is converted to double as it is read, which is exact,
and all arithmetic is performed in double precision, so the results
agree to within rounding for either input dtype.
"""

import numpy as np

from scipy.optimize.cython_optimize cimport brentq, zeros_full_output

from photutils.segmentation._batch_results import BatchFluxRadiusArgs

from photutils.aperture._batch_overlap cimport (_circle_pixel_frac,
                                                _seg_pixel_contributes, real_t,
                                                seg_t)

__all__ = ['batch_adaptive_flux', 'batch_adaptive_masked_fraction',
           'batch_adaptive_moments',
           'batch_central_moments', 'batch_centroid_win',
           'batch_flux_radius_prepare', 'batch_flux_radius_solve',
           'batch_kron_radius', 'batch_local_background',
           'batch_minmax_index', 'batch_moment_err', 'batch_perimeter',
           'batch_quad_boxes', 'batch_raw_moments', 'batch_segment_gather']


cdef extern from "math.h" nogil:
    double exp(double x)
    double log(double x)
    double sqrt(double x)
    double sin(double x)
    double cos(double x)
    double atan2(double y, double x)
    double floor(double x)
    double ceil(double x)
    double fmax(double x, double y)
    double fmin(double x, double y)
    double fabs(double x)
    bint isfinite(double x)
    bint isnan(double x)
    double NAN
    double INFINITY


# The parameters of the adaptive-moments fit, which are the defaults of
# ``galsim.hsm.HSMParams``. The weight is truncated where it falls
# below one tenth of the convergence threshold. The iteration, centroid
# drift, and second moment limits are arguments of
# batch_adaptive_moments.
cdef double _ADAPTIVE_CONV_THRESHOLD = 1.0e-6
cdef double _ADAPTIVE_RHO2_MAX = -2.0 * log(
    _ADAPTIVE_CONV_THRESHOLD / 10.0)
cdef double _ADAPTIVE_BOUND_CORRECT = 0.25
cdef double _ADAPTIVE_MIN_MOMENT = 1.0e-8
# The rho**2 limit of the 3-sigma ellipse used for the masked fraction
cdef double _ADAPTIVE_MASKED_RHO2 = 9.0


cdef int _check_length(Py_ssize_t n, Py_ssize_t n_src,
                       str name) except -1:
    """
    Validate the length of a per-source input array.

    This is kept out of the drivers so that their error handling stays
    out of the per-pixel loops. The drivers compile with
    ``boundscheck=False``, so a short per-source array would otherwise
    read out of bounds.

    Parameters
    ----------
    n : Py_ssize_t
        The length of the per-source array.

    n_src : Py_ssize_t
        The number of sources (the length of ``labels``).

    name : str
        The name of the per-source array, used in the error message.

    Returns
    -------
    result : int
        Zero. A `ValueError` is raised if the length is invalid.
    """
    if n != n_src:
        msg = f'{name} must have the same length as labels'
        raise ValueError(msg)
    return 0


cdef int _check_shape(Py_ssize_t ny, Py_ssize_t nx, Py_ssize_t ny_ref,
                      Py_ssize_t nx_ref, str name,
                      str ref_name) except -1:
    """
    Validate the shape of a 2D image-sized input array.

    This is kept out of the drivers so that their error handling stays
    out of the per-pixel loops. The drivers compile with
    ``boundscheck=False``, so a smaller array would otherwise read out
    of bounds.

    Parameters
    ----------
    ny, nx : Py_ssize_t
        The shape of the array being checked.

    ny_ref, nx_ref : Py_ssize_t
        The shape of the reference array.

    name : str
        The name of the array being checked, used in the error
        message.

    ref_name : str
        The name of the reference array, used in the error message.

    Returns
    -------
    result : int
        Zero. A `ValueError` is raised if the shape is invalid.
    """
    if ny != ny_ref or nx != nx_ref:
        msg = f'{name} must have the same shape as {ref_name}'
        raise ValueError(msg)
    return 0


cdef void _centroid_win_source(const real_t *data, const real_t *error,
                               const unsigned char *mask,
                               const seg_t *segm,
                               Py_ssize_t nx_data, Py_ssize_t ny_data,
                               Py_ssize_t label, double xcen0,
                               double ycen0, double sigma,
                               int seg_method, bint compute_err,
                               Py_ssize_t max_aper_size,
                               double *out) noexcept nogil:
    """
    Compute the raw windowed-centroid quantities for a single source.

    The centroid is an iterative Gaussian-weighted centroid within a
    binary circular window of radius ``4 * sigma``, with masked pixels
    contributing zero and neighbor-source pixels excluded or
    mirror-corrected per ``seg_method``. Writes the 10 output columns
    ``(xcen, ycen, weighted_flux, cen_mom_xx, cen_mom_yy, cen_mom_xy,
    err_sum, err_var_x, err_var_y, err_cov_xy)`` into ``out``.
    """
    cdef double inv_2sigma2 = -1.0 / (2.0 * sigma * sigma)
    cdef double radius = 4.0 * sigma
    cdef double radius_sq = radius * radius
    # The half size truncates (radius + 1.5) toward zero like int()
    cdef Py_ssize_t bbox_halfsize = <Py_ssize_t>(radius + 1.5)
    cdef Py_ssize_t full_n = 2 * bbox_halfsize + 1

    out[0] = NAN
    out[1] = NAN
    out[2] = 0.0
    out[3] = 0.0
    out[4] = 0.0
    out[5] = 0.0
    out[6] = NAN
    out[7] = NAN
    out[8] = NAN
    out[9] = NAN
    if full_n * full_n > max_aper_size:
        return

    cdef double xcen = xcen0
    cdef double ycen = ycen0
    cdef double dcen = 1.0
    cdef double weighted_flux = 0.0
    cdef double dx_mom = 0.0
    cdef double dy_mom = 0.0
    cdef Py_ssize_t iter_ = 0
    cdef Py_ssize_t ixmin, ixmax, iymin, iymax, x0, x1, y0, y1
    cdef Py_ssize_t ccx, ccy, ix, iy, six, siy
    cdef double dx, dy, rr2, w, v, e, wv, wsq
    cdef double sumw, sumwx, sumwy
    # State of the last completed accumulation, for the final
    # moment/error pass (the window may go empty on a later iteration,
    # in which case the last nonempty window is reused)
    cdef bint have_window = False
    cdef double xc_last = 0.0, yc_last = 0.0
    cdef double dxm_last = 0.0, dym_last = 0.0
    cdef Py_ssize_t lx0 = 0, lx1 = 0, ly0 = 0, ly1 = 0
    cdef Py_ssize_t lccx = 0, lccy = 0
    cdef double sxx, syy, sxy, esum, evx, evy, ecxy

    while iter_ < 16 and dcen > 0.0001:
        # The window origin truncates (xcen + 0.5) toward zero, as
        # Python's int() does, including for negative centers
        ixmin = <Py_ssize_t>(xcen + 0.5) - bbox_halfsize
        ixmax = ixmin + full_n
        iymin = <Py_ssize_t>(ycen + 0.5) - bbox_halfsize
        iymax = iymin + full_n
        x0 = ixmin if ixmin > 0 else 0
        x1 = ixmax if ixmax < nx_data else nx_data
        y0 = iymin if iymin > 0 else 0
        y1 = iymax if iymax < ny_data else ny_data
        if y0 >= y1 or x0 >= x1:
            xcen = NAN
            ycen = NAN
            break
        ccx = <Py_ssize_t>(xcen + 0.5)
        ccy = <Py_ssize_t>(ycen + 0.5)

        sumw = 0.0
        sumwx = 0.0
        sumwy = 0.0
        for iy in range(y0, y1):
            for ix in range(x0, x1):
                dx = ix - xcen
                dy = iy - ycen
                rr2 = dx * dx + dy * dy
                if rr2 > radius_sq:
                    continue
                if mask[iy * nx_data + ix] != 0:
                    continue
                six = ix
                siy = iy
                if (seg_method != 0
                        and not _seg_pixel_contributes(
                            segm, mask, nx_data, seg_method, label,
                            ix, iy, x0, x1, y0, y1, ccx, ccy,
                            &six, &siy)):
                    continue
                v = data[siy * nx_data + six]
                w = exp(rr2 * inv_2sigma2)
                wv = v * w
                sumw += wv
                sumwx += wv * dx
                sumwy += wv * dy

        weighted_flux = sumw
        # 0/0 yields NaN (cdivision), matching the suppressed NumPy
        # RuntimeWarning path. A NaN dcen ends the loop
        dx_mom = sumwx / sumw
        dy_mom = sumwy / sumw
        dcen = sqrt(dx_mom * dx_mom + dy_mom * dy_mom)

        have_window = True
        xc_last = xcen
        yc_last = ycen
        dxm_last = dx_mom
        dym_last = dy_mom
        lx0 = x0
        lx1 = x1
        ly0 = y0
        ly1 = y1
        lccx = ccx
        lccy = ccy

        xcen += dx_mom * 2.0
        ycen += dy_mom * 2.0
        iter_ += 1

    out[0] = xcen
    out[1] = ycen
    out[2] = weighted_flux
    if not (isfinite(weighted_flux) and weighted_flux > 0
            and have_window):
        return

    # Final pass over the last completed window using the pre-update
    # center, computing the windowed central 2nd-order moments and
    # raw error sums.
    sxx = 0.0
    syy = 0.0
    sxy = 0.0
    esum = 0.0
    evx = 0.0
    evy = 0.0
    ecxy = 0.0
    for iy in range(ly0, ly1):
        for ix in range(lx0, lx1):
            dx = ix - xc_last
            dy = iy - yc_last
            rr2 = dx * dx + dy * dy
            if rr2 > radius_sq:
                continue
            if mask[iy * nx_data + ix] != 0:
                continue
            six = ix
            siy = iy
            if (seg_method != 0
                    and not _seg_pixel_contributes(
                        segm, mask, nx_data, seg_method, label,
                        ix, iy, lx0, lx1, ly0, ly1, lccx, lccy,
                        &six, &siy)):
                continue
            v = data[siy * nx_data + six]
            w = exp(rr2 * inv_2sigma2)
            wv = v * w
            sxx += wv * dx * dx
            syy += wv * dy * dy
            sxy += wv * dx * dy
            if compute_err:
                e = error[siy * nx_data + six]
                wsq = w * w
                esum += wsq * e * e
                evx += wsq * e * e * dx * dx
                evy += wsq * e * e * dy * dy
                ecxy += wsq * e * e * dx * dy

    out[3] = sxx / weighted_flux - dxm_last * dxm_last
    out[4] = syy / weighted_flux - dym_last * dym_last
    out[5] = sxy / weighted_flux - dxm_last * dym_last
    if compute_err:
        out[6] = esum
        out[7] = evx
        out[8] = evy
        out[9] = ecxy


def batch_centroid_win(const real_t[:, ::1] data, *,
                       const real_t[:, ::1] error,
                       const unsigned char[:, ::1] mask,
                       const seg_t[:, ::1] segm,
                       const Py_ssize_t[::1] labels,
                       const double[::1] xcen0,
                       const double[::1] ycen0,
                       const double[::1] sigma,
                       const unsigned char[::1] skip,
                       int seg_method, int compute_err,
                       Py_ssize_t max_aper_size):
    """
    Compute windowed-centroid quantities for many sources in one call.

    For each source, an iterative Gaussian-weighted centroid is computed
    within a binary circular window of radius ``4 * sigma`` centered
    on the current centroid estimate. The final windowed second-order
    moments and raw error sums are computed over the last nonempty
    window. The pixel sums are accumulated sequentially rather than
    pairwise.

    Parameters
    ----------
    data : 2D ndarray of float32 or float64 (C-contiguous)
        The data array.

    error : 2D ndarray of float32 or float64 (C-contiguous) or `None`
        The pixel-wise 1-sigma errors. Must have the same shape as
        ``data``. Required (not `None`) if ``compute_err`` is nonzero.

    mask : 2D ndarray of uint8 (C-contiguous)
        A mask array where nonzero values indicate masked (excluded)
        pixels. Must have the same shape as ``data``. Bit 1 (value 1)
        marks input-masked pixels and bit 2 (value 2) marks nonfinite
        data pixels folded into the mask by the caller. Any nonzero
        value excludes the pixel and prevents it from being used as a
        mirror pixel.

    segm : 2D ndarray of int32 or intp (C-contiguous)
        The segmentation array where background pixels are zero and
        sources have positive integer labels. Must have the same shape
        as ``data``.

    labels : 1D ndarray of intp (C-contiguous)
        The source label for each source, with shape ``(n_sources,)``.

    xcen0, ycen0 : 1D ndarray of float64 (C-contiguous)
        The initial (isophotal) centroids for each source, with shape
        ``(n_sources,)``.

    sigma : 1D ndarray of float64 (C-contiguous)
        The Gaussian weighting sigma for each source, with shape
        ``(n_sources,)``.

    skip : 1D ndarray of uint8 (C-contiguous)
        Nonzero for sources that cannot have a meaningful windowed
        centroid (e.g., a nonfinite half-light radius or a nonfinite
        initial centroid), with shape ``(n_sources,)``.

    seg_method : int
        The segmentation masking method:

        * 0: disables masking

        * 1: excludes neighbor-source pixels
          (``(seg > 0) & (seg != label)``)

        * 4: replaces neighbor-source pixels with the values mirrored
          across the (rounded) window center (the symmetric
          ``'correct'`` method). A neighbor pixel whose mirror falls
          outside the clipped window, is itself a neighbor, or is
          masked is excluded instead of replaced.

    compute_err : int
        If nonzero, also accumulate the raw (unnormalized) weighted
        error sums.

    max_aper_size : Py_ssize_t
        The maximum number of pixels in the (unclipped) window. Sources
        with a larger window are skipped (out-of-memory guard).

    Returns
    -------
    result : 2D ndarray of float64
        The raw per-source results with shape ``(n_sources, 10)`` and
        columns ``(xcen, ycen, weighted_flux, cen_mom_xx, cen_mom_yy,
        cen_mom_xy, err_sum, err_var_x, err_var_y, err_cov_xy)``. The
        error columns are NaN unless ``compute_err`` is nonzero.
        Skipped sources (including those rejected by ``max_aper_size``)
        get the row ``(nan, nan, 0, 0, 0, 0, nan, nan, nan, nan)``.

    Raises
    ------
    ValueError
        If ``compute_err`` is nonzero and ``error`` is `None`, if a
        per-source array does not have the same length as ``labels``,
        or if a 2D array does not have the same shape as ``data``.
    """
    cdef Py_ssize_t n_src = labels.shape[0]
    cdef Py_ssize_t ny_data = data.shape[0]
    cdef Py_ssize_t nx_data = data.shape[1]
    cdef bint has_error = error is not None

    if compute_err and not has_error:
        msg = 'error must be provided when compute_err is set'
        raise ValueError(msg)

    _check_length(xcen0.shape[0], n_src, 'xcen0')
    _check_length(ycen0.shape[0], n_src, 'ycen0')
    _check_length(sigma.shape[0], n_src, 'sigma')
    _check_length(skip.shape[0], n_src, 'skip')
    _check_shape(mask.shape[0], mask.shape[1], ny_data, nx_data,
                 'mask', 'data')
    _check_shape(segm.shape[0], segm.shape[1], ny_data, nx_data,
                 'segm', 'data')
    if has_error:
        _check_shape(error.shape[0], error.shape[1], ny_data, nx_data,
                     'error', 'data')

    results_arr = np.empty((n_src, 10))
    cdef double[:, ::1] results = results_arr
    cdef const real_t *err_ptr = NULL
    if has_error:
        err_ptr = &error[0, 0]

    cdef Py_ssize_t i
    with nogil:
        for i in range(n_src):
            if skip[i]:
                results[i, 0] = NAN
                results[i, 1] = NAN
                results[i, 2] = 0.0
                results[i, 3] = 0.0
                results[i, 4] = 0.0
                results[i, 5] = 0.0
                results[i, 6] = NAN
                results[i, 7] = NAN
                results[i, 8] = NAN
                results[i, 9] = NAN
                continue
            _centroid_win_source(&data[0, 0], err_ptr, &mask[0, 0],
                                 &segm[0, 0], nx_data, ny_data,
                                 labels[i], xcen0[i], ycen0[i],
                                 sigma[i], seg_method, compute_err,
                                 max_aper_size, &results[i, 0])
    return results_arr


cdef struct _EllipseWindow:
    # The center column, the rho**2 limit, and the inverse covariance
    # terms of the row quadratic
    double x0
    double rho2_max
    double minv_xx
    double two_minv_xy
    double minv_yy
    double inv_2a
    # The bounding box of the window, not clipped to the image, with
    # exclusive upper limits
    double rx0
    double rx1
    double ry0
    double ry1


cdef inline bint _ellipse_window(double x0, double y0, double mxx,
                                 double mxy, double myy, double rho2_max,
                                 _EllipseWindow *win) noexcept nogil:
    """
    Set up the window of the pixel centers with ``rho**2 <= rho2_max``,
    where ``rho**2 = (x - mu)^T M^-1 (x - mu)``, with center ``mu =
    (x0, y0)`` and covariance ``M``.

    The window is not clipped to the image. Its rows are ``win.ry0`` to
    ``win.ry1`` (exclusive), and `_ellipse_row_span` gives the columns
    of each row. Every function that visits or counts the window pixels
    takes them from these two functions, so they all use the same
    pixels.

    Returns
    -------
    valid : bint
        `False` if ``M`` is not positive definite or is NaN. The window
        is then not set.
    """
    cdef double det = mxx * myy - mxy * mxy
    cdef double hx, hy

    # The negated test is also true for NaN moments
    if not (det > 0.0 and mxx > 0.0 and myy > 0.0):
        return False

    win.x0 = x0
    win.rho2_max = rho2_max
    win.minv_xx = myy / det
    win.two_minv_xy = -2.0 * mxy / det
    win.minv_yy = mxx / det
    win.inv_2a = 0.5 / win.minv_xx
    hx = sqrt(rho2_max * mxx)
    hy = sqrt(rho2_max * myy)
    win.rx0 = ceil(x0 - hx)
    win.rx1 = floor(x0 + hx) + 1.0
    win.ry0 = ceil(y0 - hy)
    win.ry1 = floor(y0 + hy) + 1.0
    return True


cdef inline bint _ellipse_row_span(const _EllipseWindow *win, double ddy,
                                   double *bq, double *minv_yy_ddy2,
                                   double *fxa,
                                   double *fxb) noexcept nogil:
    """
    Find the columns of one row of an ellipse window (see
    `_ellipse_window`).

    The row is at the offset ``ddy`` from the window center. Its
    columns are the integer solutions of the quadratic ``rho**2 <=
    rho2_max`` in the column offset ``ddx``, where ``rho**2 =
    minv_yy_ddy2 + bq * ddx + minv_xx * ddx**2``. The row terms ``bq``
    and ``minv_yy_ddy2`` are written for the caller that evaluates
    ``rho**2``. The first and last columns are written to ``fxa`` and
    ``fxb`` as whole-number doubles. They are not clipped to the image.

    Returns
    -------
    nonempty : bint
        `False` if the row holds no pixel center. The columns are then
        not valid.
    """
    cdef double disc, sqrt_disc

    bq[0] = win.two_minv_xy * ddy
    minv_yy_ddy2[0] = win.minv_yy * ddy * ddy
    disc = (bq[0] * bq[0]
            - 4.0 * win.minv_xx * (minv_yy_ddy2[0] - win.rho2_max))
    if disc < 0.0:
        return False
    sqrt_disc = sqrt(disc)
    fxa[0] = fmax(win.rx0,
                  ceil(win.inv_2a * (-bq[0] - sqrt_disc) + win.x0))
    fxb[0] = fmin(win.rx1 - 1.0,
                  floor(win.inv_2a * (-bq[0] + sqrt_disc) + win.x0))
    return fxa[0] <= fxb[0]


cdef inline Py_ssize_t _adaptive_mirror_center(double center,
                                               Py_ssize_t n) noexcept nogil:
    """
    Round a starting center of the fit to the pixel that the symmetric
    ``'correct'`` method mirrors the neighbor-source pixels across.

    The center is clipped to ``[-1, n]``, where ``n`` is the image
    size along the axis, so that the cast is always in range. No pixel
    has a mirror pixel on the image for a center outside this range,
    so the clipping does not change which pixels are replaced. The
    value ``center + 0.5`` is rounded down, so that a center below
    -0.5 rounds to a pixel off the image. For a center on the image,
    this equals the truncation toward zero in ``_centroid_win_source``.
    """
    return <Py_ssize_t>floor(fmax(-1.0, fmin(<double>n, center)) + 0.5)


cdef Py_ssize_t _adaptive_accumulate(const real_t *data,
                                     const real_t *error,
                                     const unsigned char *mask,
                                     const seg_t *segm,
                                     Py_ssize_t nx_data,
                                     Py_ssize_t ny_data,
                                     Py_ssize_t label, int seg_method,
                                     double local_bkg, double x0,
                                     double y0, double mxx, double mxy,
                                     double myy, double rho2_max,
                                     Py_ssize_t ccx, Py_ssize_t ccy,
                                     double *sums, double *var_sum,
                                     bint *clipped) noexcept nogil:
    """
    Accumulate the elliptical Gaussian-weighted sums of one source.

    The weight is ``exp(-rho**2 / 2)``, where ``rho**2 = (x - mu)^T
    M^-1 (x - mu)``, with center ``mu = (x0, y0)`` and covariance
    ``M``. The window holds the pixels with ``rho**2 <= rho2_max``,
    found row by row from the quadratic ``rho**2 = rho2_max`` (see
    `_ellipse_window`) and clipped to the image. Masked pixels do not
    contribute, and neighbor-source pixels are excluded or
    mirror-corrected per ``seg_method``. Each pixel value has
    ``local_bkg`` subtracted.

    A neighbor-source pixel is mirrored across the pixel ``(ccx,
    ccy)``, which is the rounded starting center of the fit (see
    `_adaptive_mirror_center`) and not the current center ``mu``. A
    mirror center that followed ``mu`` would move by a whole pixel
    whenever ``mu`` crossed a half-pixel boundary. The sums would then
    jump, and a fit whose solution lies near such a boundary would
    oscillate across it without converging. The mirror pixel may lie
    anywhere in the bounding box of the fit window (``rho**2 <=
    _ADAPTIVE_RHO2_MAX``), clipped to the image, whatever ``rho2_max``
    is. A smaller window therefore visits a subset of the pixels of
    the fit, with the same outcome for each pixel.

    Writes ``(A, Bx, By, Cxx, Cxy, Cyy, rho4w)`` into ``sums``. These
    are the sums of ``W * I`` times ``1``, ``dx``, ``dy``, ``dx * dx``,
    ``dx * dy``, ``dy * dy``, and ``rho**4``, where ``dx`` and ``dy``
    are the pixel offsets from ``mu``. If ``M`` is not positive
    definite, all of the sums are NaN.

    If ``error`` is not NULL, the sum of ``(W * error)**2`` over the
    contributing pixels is written to ``var_sum``, which must then not
    be NULL. A mirror-corrected pixel uses the error of its mirror
    pixel. The sum is NaN if ``M`` is not positive definite.

    If ``clipped`` is not NULL, it is set to whether the window
    bounding box extends past the image edge.

    The center must be finite, and the moments must be small enough
    that ``x0`` and ``y0`` plus the window half-widths fit in a
    ``Py_ssize_t``. Both drivers of the fit guarantee this through the
    centroid drift and second moment limits.

    Returns
    -------
    n_pixels : Py_ssize_t
        The number of contributing pixels.
    """
    cdef Py_ssize_t k
    cdef _EllipseWindow win

    for k in range(7):
        sums[k] = 0.0
    if error != NULL:
        var_sum[0] = 0.0
    if clipped != NULL:
        clipped[0] = False
    if not _ellipse_window(x0, y0, mxx, mxy, myy, rho2_max, &win):
        for k in range(7):
            sums[k] = NAN
        if error != NULL:
            var_sum[0] = NAN
        return 0

    # The rows and columns are clipped to the image in floating point
    # before the casts, so that the casts are always in range
    if clipped != NULL:
        clipped[0] = (win.rx0 < 0.0 or win.rx1 > nx_data or win.ry0 < 0.0
                      or win.ry1 > ny_data)
    cdef double fy0 = fmax(0.0, win.ry0)
    cdef double fy1 = fmin(<double>ny_data, win.ry1)
    # The negated test also rejects an empty window
    if not (fmax(0.0, win.rx0) < fmin(<double>nx_data, win.rx1)
            and fy0 < fy1):
        return 0
    cdef Py_ssize_t iy0 = <Py_ssize_t>fy0
    cdef Py_ssize_t iy1 = <Py_ssize_t>fy1
    # The mirror limits are the bounding box of the fit window, clipped
    # to the image
    cdef double hx = sqrt(_ADAPTIVE_RHO2_MAX * mxx)
    cdef double hy = sqrt(_ADAPTIVE_RHO2_MAX * myy)
    cdef Py_ssize_t mx0 = <Py_ssize_t>fmax(0.0, ceil(x0 - hx))
    cdef Py_ssize_t mx1 = <Py_ssize_t>fmin(<double>nx_data,
                                           floor(x0 + hx) + 1.0)
    cdef Py_ssize_t my0 = <Py_ssize_t>fmax(0.0, ceil(y0 - hy))
    cdef Py_ssize_t my1 = <Py_ssize_t>fmin(<double>ny_data,
                                           floor(y0 + hy) + 1.0)

    cdef Py_ssize_t n_pixels = 0
    cdef Py_ssize_t ix, iy, six, siy
    cdef double ddx, ddy, bq, fxa, fxb
    cdef double minv_yy_ddy2, rho2, weight, wv, wv_dx, wv_dy, werr
    cdef double a_sum = 0.0, bx = 0.0, by = 0.0
    cdef double cxx = 0.0, cxy = 0.0, cyy = 0.0, rho4w = 0.0
    cdef double var = 0.0

    for iy in range(iy0, iy1):
        ddy = iy - y0
        if not _ellipse_row_span(&win, ddy, &bq, &minv_yy_ddy2, &fxa,
                                 &fxb):
            continue
        fxa = fmax(0.0, fxa)
        fxb = fmin(nx_data - 1.0, fxb)
        if fxa > fxb:
            continue
        for ix in range(<Py_ssize_t>fxa, <Py_ssize_t>fxb + 1):
            if mask[iy * nx_data + ix] != 0:
                continue
            six = ix
            siy = iy
            if (seg_method != 0
                    and not _seg_pixel_contributes(
                        segm, mask, nx_data, seg_method, label,
                        ix, iy, mx0, mx1, my0, my1, ccx, ccy,
                        &six, &siy)):
                continue
            ddx = ix - x0
            rho2 = minv_yy_ddy2 + bq * ddx + win.minv_xx * ddx * ddx
            weight = exp(-0.5 * rho2)
            wv = weight * (data[siy * nx_data + six] - local_bkg)
            wv_dx = wv * ddx
            wv_dy = wv * ddy
            a_sum += wv
            bx += wv_dx
            by += wv_dy
            cxx += wv_dx * ddx
            cxy += wv_dx * ddy
            cyy += wv_dy * ddy
            rho4w += wv * rho2 * rho2
            if error != NULL:
                werr = weight * error[siy * nx_data + six]
                var += werr * werr
            n_pixels += 1

    sums[0] = a_sum
    sums[1] = bx
    sums[2] = by
    sums[3] = cxx
    sums[4] = cxy
    sums[5] = cyy
    sums[6] = rho4w
    if error != NULL:
        var_sum[0] = var
    return n_pixels


cdef Py_ssize_t _adaptive_error_sums(const real_t *data,
                                     const real_t *error,
                                     const unsigned char *mask,
                                     const seg_t *segm,
                                     Py_ssize_t nx_data,
                                     Py_ssize_t ny_data,
                                     Py_ssize_t label, int seg_method,
                                     double local_bkg, double x0,
                                     double y0, double mxx, double mxy,
                                     double myy, Py_ssize_t ccx,
                                     Py_ssize_t ccy, double *wi_sums,
                                     double *ew_sums) noexcept nogil:
    """
    Accumulate the sums for the errors of the adaptive moments fit of
    one source.

    The pixels, weights, masking, neighbor handling, and local
    background subtraction are those of `_adaptive_accumulate` with
    ``rho2_max = _ADAPTIVE_RHO2_MAX``. Writes the sums of ``W * I`` and
    of ``(W * error)**2`` times the 15 monomials ``dx**p * dy**q`` with
    ``p + q <= 4`` into ``wi_sums`` and ``ew_sums``, in the order
    ``1, dx, dy, dx**2, dx*dy, dy**2, dx**3, dx**2*dy, dx*dy**2, dy**3,
    dx**4, dx**3*dy, dx**2*dy**2, dx*dy**3, dy**4``, where ``dx`` and
    ``dy`` are the pixel offsets from ``(x0, y0)``. The first element
    of ``wi_sums`` equals the first sum of `_adaptive_accumulate`. The
    sums are NaN if ``M`` is not positive definite.

    This is a separate function, rather than an option of
    `_adaptive_accumulate`, because any change to the inner loop of
    `_adaptive_accumulate` can slow the fit, even when the new work is
    skipped at run time.

    Returns
    -------
    n_pixels : Py_ssize_t
        The number of contributing pixels.
    """
    cdef Py_ssize_t k
    cdef _EllipseWindow win

    for k in range(15):
        wi_sums[k] = 0.0
        ew_sums[k] = 0.0
    if not _ellipse_window(x0, y0, mxx, mxy, myy, _ADAPTIVE_RHO2_MAX,
                           &win):
        for k in range(15):
            wi_sums[k] = NAN
            ew_sums[k] = NAN
        return 0

    # The window and the mirror limits are those of _adaptive_accumulate
    cdef double fy0 = fmax(0.0, win.ry0)
    cdef double fy1 = fmin(<double>ny_data, win.ry1)
    if not (fmax(0.0, win.rx0) < fmin(<double>nx_data, win.rx1)
            and fy0 < fy1):
        return 0
    cdef Py_ssize_t iy0 = <Py_ssize_t>fy0
    cdef Py_ssize_t iy1 = <Py_ssize_t>fy1
    cdef double hx = sqrt(_ADAPTIVE_RHO2_MAX * mxx)
    cdef double hy = sqrt(_ADAPTIVE_RHO2_MAX * myy)
    cdef Py_ssize_t mx0 = <Py_ssize_t>fmax(0.0, ceil(x0 - hx))
    cdef Py_ssize_t mx1 = <Py_ssize_t>fmin(<double>nx_data,
                                           floor(x0 + hx) + 1.0)
    cdef Py_ssize_t my0 = <Py_ssize_t>fmax(0.0, ceil(y0 - hy))
    cdef Py_ssize_t my1 = <Py_ssize_t>fmin(<double>ny_data,
                                           floor(y0 + hy) + 1.0)

    cdef Py_ssize_t n_pixels = 0
    cdef Py_ssize_t ix, iy, six, siy
    cdef double ddx, ddy, bq, fxa, fxb, minv_yy_ddy2, rho2, weight
    cdef double wv, werr2
    cdef double mono[15]

    for iy in range(iy0, iy1):
        ddy = iy - y0
        if not _ellipse_row_span(&win, ddy, &bq, &minv_yy_ddy2, &fxa,
                                 &fxb):
            continue
        fxa = fmax(0.0, fxa)
        fxb = fmin(nx_data - 1.0, fxb)
        if fxa > fxb:
            continue
        for ix in range(<Py_ssize_t>fxa, <Py_ssize_t>fxb + 1):
            if mask[iy * nx_data + ix] != 0:
                continue
            six = ix
            siy = iy
            if (seg_method != 0
                    and not _seg_pixel_contributes(
                        segm, mask, nx_data, seg_method, label,
                        ix, iy, mx0, mx1, my0, my1, ccx, ccy,
                        &six, &siy)):
                continue
            ddx = ix - x0
            rho2 = minv_yy_ddy2 + bq * ddx + win.minv_xx * ddx * ddx
            weight = exp(-0.5 * rho2)
            wv = weight * (data[siy * nx_data + six] - local_bkg)
            werr2 = weight * error[siy * nx_data + six]
            werr2 *= werr2
            mono[0] = 1.0
            mono[1] = ddx
            mono[2] = ddy
            mono[3] = ddx * ddx
            mono[4] = ddx * ddy
            mono[5] = ddy * ddy
            mono[6] = mono[3] * ddx
            mono[7] = mono[3] * ddy
            mono[8] = mono[4] * ddy
            mono[9] = mono[5] * ddy
            mono[10] = mono[3] * mono[3]
            mono[11] = mono[3] * mono[4]
            mono[12] = mono[3] * mono[5]
            mono[13] = mono[4] * mono[5]
            mono[14] = mono[5] * mono[5]
            for k in range(15):
                wi_sums[k] += wv * mono[k]
                ew_sums[k] += werr2 * mono[k]
            n_pixels += 1
    return n_pixels


cdef double _ellipse_pixel_count(double x0, double y0, double mxx,
                                 double mxy, double myy,
                                 double rho2_max) noexcept nogil:
    """
    Count the pixel centers with ``rho**2 <= rho2_max`` for the
    elliptical Gaussian with center ``(x0, y0)`` and covariance ``M``,
    without clipping to the image.

    The rows and the columns of each row come from `_ellipse_window`
    and `_ellipse_row_span`, as in ``_adaptive_accumulate``, so the
    pixels that it visits are the pixels counted here that lie on the
    image. Zero is returned if ``M`` is not positive definite.

    The rows are not clipped to the image, so the run time grows with
    the square root of ``myy``. The moments must therefore be bounded,
    as those of a fit are by the second moment limit.
    """
    cdef _EllipseWindow win
    cdef double ry, bq, minv_yy_ddy2, fxa, fxb
    cdef double n_pixels = 0.0

    if not _ellipse_window(x0, y0, mxx, mxy, myy, rho2_max, &win):
        return 0.0

    ry = win.ry0
    while ry < win.ry1:
        if _ellipse_row_span(&win, ry - y0, &bq, &minv_yy_ddy2, &fxa,
                             &fxb):
            n_pixels += fxb - fxa + 1.0
        ry += 1.0
    return n_pixels


cdef inline double _clip_adaptive_step(double step) noexcept nogil:
    """
    Clip a normalized adaptive-moments step to the range
    ``[-_ADAPTIVE_BOUND_CORRECT, _ADAPTIVE_BOUND_CORRECT]``.

    A NaN step is returned unchanged.
    """
    if step > _ADAPTIVE_BOUND_CORRECT:
        return _ADAPTIVE_BOUND_CORRECT
    if step < -_ADAPTIVE_BOUND_CORRECT:
        return -_ADAPTIVE_BOUND_CORRECT
    return step


cdef int _adaptive_moments_source(const real_t *data,
                                  const unsigned char *mask,
                                  const seg_t *segm,
                                  Py_ssize_t nx_data, Py_ssize_t ny_data,
                                  Py_ssize_t label, int seg_method,
                                  double local_bkg, double xcen0,
                                  double ycen0, double sigma0,
                                  int max_iter, double max_shift,
                                  double max_moment, double *out,
                                  Py_ssize_t *n_iter_out) noexcept nogil:
    """
    Fit the adaptive (elliptical Gaussian-weighted) moments of a single
    source.

    The iteration (see `batch_adaptive_moments`) starts from the center
    ``(xcen0, ycen0)`` and the circular covariance ``sigma0**2``. The
    symmetric ``'correct'`` method mirrors the neighbor-source pixels
    across the rounded starting center in every iteration. Writes the
    6 output columns ``(x, y, mxx, myy, mxy, rho4)`` into ``out`` and
    the number of iterations completed into ``n_iter_out``. The
    columns are NaN unless the status is 0 (converged) or 1 (converged
    with a window that extends past the image edge).

    Returns
    -------
    status : int
        The status code of the fit (see `batch_adaptive_moments`).
    """
    cdef double x = xcen0
    cdef double y = ycen0
    cdef double mxx = sigma0 * sigma0
    cdef double myy = mxx
    cdef double mxy = 0.0
    cdef double rho4 = NAN
    cdef double sums[7]
    cdef double amp, two_psi, semi_a2, semi_b2, shiftscale, det
    cdef double shiftscale0 = 0.0
    cdef double dx, dy, dxx, dxy, dyy, conv
    cdef Py_ssize_t n_pixels
    cdef bint clipped = False
    cdef int n_iter = 0
    cdef int status
    # The mirror center of the 'correct' method stays at the starting
    # center for the whole fit (see _adaptive_accumulate)
    cdef Py_ssize_t ccx = _adaptive_mirror_center(xcen0, nx_data)
    cdef Py_ssize_t ccy = _adaptive_mirror_center(ycen0, ny_data)

    while True:
        # Steps 1 and 2. A covariance that is not positive definite is
        # rejected before accumulating.
        det = mxx * myy - mxy * mxy
        if not (det > 0.0 and mxx > 0.0 and myy > 0.0):
            status = 6
            break
        n_pixels = _adaptive_accumulate(
            data, NULL, mask, segm, nx_data, ny_data, label, seg_method,
            local_bkg, x, y, mxx, mxy, myy, _ADAPTIVE_RHO2_MAX, ccx, ccy,
            sums, NULL, &clipped)

        # Step 3. The negated test is also true for a NaN amplitude.
        amp = sums[0]
        if n_pixels == 0 or not (isfinite(amp) and amp > 0.0):
            status = 5
            break

        # Step 4. The minor-axis variance of the weight
        two_psi = atan2(2.0 * mxy, mxx - myy)
        semi_a2 = (0.5 * ((mxx + myy) + (mxx - myy) * cos(two_psi))
                   + mxy * sin(two_psi))
        semi_b2 = mxx + myy - semi_a2
        if semi_b2 <= 0.0:
            status = 6
            break
        shiftscale = sqrt(semi_b2)
        if n_iter == 0:
            shiftscale0 = shiftscale

        # Step 5
        dx = _clip_adaptive_step(2.0 * sums[1] / (amp * shiftscale))
        dy = _clip_adaptive_step(2.0 * sums[2] / (amp * shiftscale))
        dxx = _clip_adaptive_step(
            4.0 * (sums[3] / amp - 0.5 * mxx) / semi_b2)
        dxy = _clip_adaptive_step(
            4.0 * (sums[4] / amp - 0.5 * mxy) / semi_b2)
        dyy = _clip_adaptive_step(
            4.0 * (sums[5] / amp - 0.5 * myy) / semi_b2)

        # Step 6. fmax ignores a NaN step, but a NaN step makes the
        # updated parameters NaN, which the step 8 check reports as
        # status 6.
        conv = fmax(fmax(fabs(dx), fabs(dy)),
                    fmax(fmax(fabs(dxx), fabs(dxy)), fabs(dyy)))
        if shiftscale < shiftscale0:
            conv *= shiftscale0 / shiftscale

        # Step 7. The fourth moment comes from this (pre-update)
        # accumulation.
        x += dx * shiftscale
        y += dy * shiftscale
        mxx += dxx * semi_b2
        mxy += dxy * semi_b2
        myy += dyy * semi_b2
        rho4 = sums[6] / amp

        # Step 8
        if (fabs(mxx) > max_moment or fabs(mxy) > max_moment
                or fabs(myy) > max_moment):
            status = 4
            break
        if (fabs(x - xcen0) > max_shift
                or fabs(y - ycen0) > max_shift):
            status = 3
            break
        det = mxx * myy - mxy * mxy
        if (fabs(mxx) < _ADAPTIVE_MIN_MOMENT
                or fabs(myy) < _ADAPTIVE_MIN_MOMENT
                or det < _ADAPTIVE_MIN_MOMENT
                or isnan(conv) or isnan(x) or isnan(y) or isnan(mxx)
                or isnan(mxy) or isnan(myy)):
            status = 6
            break

        # Steps 9 and 10. A converged fit whose final window extends
        # past the image edge has status 1.
        n_iter += 1
        if conv <= _ADAPTIVE_CONV_THRESHOLD:
            status = 1 if clipped else 0
            break
        if n_iter >= max_iter:
            status = 2
            break

    if status == 0 or status == 1:
        out[0] = x
        out[1] = y
        out[2] = mxx
        out[3] = myy
        out[4] = mxy
        out[5] = rho4
    else:
        out[0] = NAN
        out[1] = NAN
        out[2] = NAN
        out[3] = NAN
        out[4] = NAN
        out[5] = NAN
    n_iter_out[0] = n_iter
    return status


def batch_adaptive_moments(const real_t[:, ::1] data, *,
                           const unsigned char[:, ::1] mask,
                           const seg_t[:, ::1] segm,
                           const Py_ssize_t[::1] labels,
                           const double[::1] xcen0,
                           const double[::1] ycen0,
                           const double[::1] sigma0,
                           const double[::1] local_bkg,
                           const unsigned char[::1] skip,
                           int seg_method, int max_iter,
                           double max_shift, double max_moment):
    """
    Compute adaptive (elliptical Gaussian-weighted) moments for many
    sources in one call.

    For each source, the center ``mu`` and covariance ``M`` of an
    elliptical Gaussian weight ``exp(-rho**2 / 2)``, with ``rho**2 =
    (x - mu)^T M^-1 (x - mu)``, are iterated until the weight matches
    the source. The iteration is that of ``galsim.hsm.FindAdaptiveMom``,
    including its step bounds, convergence factor, and window cutoff,
    so a converged fit agrees with GalSim to within the convergence
    tolerance of 1e-6. The weight is truncated at ``rho**2 = -2
    ln(1e-7)`` (about 32.2) and the window is clipped to the image. A
    converged source whose final window extends past the image edge
    has status 1.

    The failure checks are the same, except that a fit whose weighted
    flux is not positive stops at once with status 5, where GalSim
    continues the iteration. The pixel sums are accumulated in the same
    pixel order, but the pixel offsets and ``rho**2`` are computed with
    a different order of operations, so the sums differ by rounding. A
    fit that needs hundreds of iterations is sensitive to this
    rounding, so its number of iterations, and in rare cases whether
    it converges, can differ.

    Parameters
    ----------
    data : 2D ndarray of float32 or float64 (C-contiguous)
        The data array.

    mask : 2D ndarray of uint8 (C-contiguous)
        A mask array where nonzero values indicate masked (excluded)
        pixels. Must have the same shape as ``data``. Any nonzero value
        excludes the pixel and prevents it from being used as a mirror
        pixel.

    segm : 2D ndarray of int32 or intp (C-contiguous)
        The segmentation array where background pixels are zero and
        sources have positive integer labels. Must have the same shape
        as ``data``.

    labels : 1D ndarray of intp (C-contiguous)
        The source label for each source, with shape ``(n_sources,)``.

    xcen0, ycen0 : 1D ndarray of float64 (C-contiguous)
        The starting centers for each source, with shape
        ``(n_sources,)``. A source with a nonfinite starting center is
        skipped. The rounded starting center is also the mirror center
        of ``seg_method`` 4.

    sigma0 : 1D ndarray of float64 (C-contiguous)
        The starting circular weight sigma for each source, with shape
        ``(n_sources,)``. The starting covariance is ``sigma0**2``
        times the identity matrix.

    local_bkg : 1D ndarray of float64 (C-contiguous)
        The local background for each source, with shape
        ``(n_sources,)``. It is subtracted from every pixel value.

    skip : 1D ndarray of uint8 (C-contiguous)
        Nonzero for sources to skip, with shape ``(n_sources,)``.

    seg_method : int
        The segmentation masking method:

        * 0: disables masking

        * 1: excludes neighbor-source pixels
          (``(seg > 0) & (seg != label)``)

        * 4: replaces neighbor-source pixels with the values mirrored
          across the (rounded) starting center ``(xcen0, ycen0)`` (the
          symmetric ``'correct'`` method). The mirror center does not
          follow the center of the weight, so that the fit cannot
          oscillate between two mirror centers. A neighbor pixel whose
          mirror falls outside the clipped window bounding box, is
          itself a neighbor, or is masked is excluded instead of
          replaced.

    max_iter : int
        The maximum number of iterations.

    max_shift : float
        The maximum total drift of the center from the starting center
        along either axis, in pixels.

    max_moment : float
        The maximum absolute value of a second moment, in pixels**2.
        It must be finite, because it bounds the size of the weight
        window.

    Returns
    -------
    moments : 2D ndarray of float64
        The per-source results with shape ``(n_sources, 6)`` and columns
        ``(x, y, mxx, myy, mxy, rho4)``. The row is NaN unless the
        status is 0 or 1.

    status : 1D ndarray of intp
        The status code of each fit, with shape ``(n_sources,)``. The
        codes are:

        * 0: converged

        * 1: converged, but the window bounding box of the final
          iteration extends past the image edge, so the results may be
          biased

        * 2: not converged within ``max_iter`` iterations

        * 3: a total centroid drift from the starting center larger
          than ``max_shift`` pixels

        * 4: a second moment larger than ``max_moment`` pixels**2

        * 5: no usable pixels, or a nonfinite or nonpositive weighted
          flux

        * 6: a covariance that is not positive definite, is singular
          (the source is too small), or is NaN

        * 7: skipped (``skip`` set or a nonfinite starting center)

    n_iter : 1D ndarray of intp
        The number of iterations completed by each fit, with shape
        ``(n_sources,)``. It is ``max_iter`` for status 2 and 0 for
        skipped sources.

    Raises
    ------
    ValueError
        If a per-source array does not have the same length as
        ``labels``, or if a 2D array does not have the same shape as
        ``data``.
    """
    cdef Py_ssize_t n_src = labels.shape[0]
    cdef Py_ssize_t ny_data = data.shape[0]
    cdef Py_ssize_t nx_data = data.shape[1]

    _check_length(xcen0.shape[0], n_src, 'xcen0')
    _check_length(ycen0.shape[0], n_src, 'ycen0')
    _check_length(sigma0.shape[0], n_src, 'sigma0')
    _check_length(local_bkg.shape[0], n_src, 'local_bkg')
    _check_length(skip.shape[0], n_src, 'skip')
    _check_shape(mask.shape[0], mask.shape[1], ny_data, nx_data,
                 'mask', 'data')
    _check_shape(segm.shape[0], segm.shape[1], ny_data, nx_data,
                 'segm', 'data')

    results_arr = np.empty((n_src, 6))
    status_arr = np.empty(n_src, dtype=np.intp)
    n_iter_arr = np.empty(n_src, dtype=np.intp)
    cdef double[:, ::1] results = results_arr
    cdef Py_ssize_t[::1] status = status_arr
    cdef Py_ssize_t[::1] n_iter = n_iter_arr

    cdef Py_ssize_t i, k
    with nogil:
        for i in range(n_src):
            if (skip[i] or not isfinite(xcen0[i])
                    or not isfinite(ycen0[i])):
                for k in range(6):
                    results[i, k] = NAN
                status[i] = 7
                n_iter[i] = 0
                continue
            status[i] = _adaptive_moments_source(
                &data[0, 0], &mask[0, 0], &segm[0, 0], nx_data, ny_data,
                labels[i], seg_method, local_bkg[i], xcen0[i], ycen0[i],
                sigma0[i], max_iter, max_shift, max_moment,
                &results[i, 0], &n_iter[i])
    return results_arr, status_arr, n_iter_arr


def batch_adaptive_flux(const real_t[:, ::1] data, *,
                        const real_t[:, ::1] error,
                        const unsigned char[:, ::1] mask,
                        const seg_t[:, ::1] segm,
                        const Py_ssize_t[::1] labels,
                        const double[::1] xcen,
                        const double[::1] ycen,
                        const double[::1] mxx,
                        const double[::1] myy,
                        const double[::1] mxy,
                        const double[::1] xmirror,
                        const double[::1] ymirror,
                        const double[::1] local_bkg,
                        int seg_method):
    """
    Compute forced adaptive fluxes, and the sums for their errors, for
    many sources in one call.

    For each source, the pixels are weighted by the fixed elliptical
    Gaussian ``W = exp(-rho**2 / 2)``, with ``rho**2 = (x - mu)^T M^-1
    (x - mu)``, center ``mu = (xcen, ycen)``, and covariance ``M``, and
    the flux is twice the weighted sum. This is the flux of the
    best-fit elliptical Gaussian when ``mu`` and ``M`` are the adaptive
    moments of the source (see `batch_adaptive_moments`). The window,
    masking, neighbor handling, and local background subtraction are
    those of one `batch_adaptive_moments` iteration when ``xmirror``
    and ``ymirror`` are the starting centers of the fit.

    If ``error`` is input, the flux error with the weight held fixed,
    ``2 * sqrt(sum((W * error)**2))``, is returned, along with the sums
    of ``W * I`` and ``(W * error)**2`` times the 15 monomials of the
    pixel offsets from ``mu`` up to the fourth order (see
    `_adaptive_error_sums`). When ``mu`` and ``M`` are the fit to the
    same data, the sums determine the flux error and the centroid
    error covariance by linear propagation through the fit (see
    ``adaptive_moments_errors`` in ``photutils.utils._moments``).

    Parameters
    ----------
    data : 2D ndarray of float32 or float64 (C-contiguous)
        The data array.

    error : 2D ndarray (C-contiguous) or `None`
        The 1-sigma error array with the same dtype and shape as
        ``data``. If `None`, the error sums are NaN.

    mask : 2D ndarray of uint8 (C-contiguous)
        A mask array where nonzero values indicate masked (excluded)
        pixels. Must have the same shape as ``data``.

    segm : 2D ndarray of int32 or intp (C-contiguous)
        The segmentation array where background pixels are zero and
        sources have positive integer labels. Must have the same shape
        as ``data``.

    labels : 1D ndarray of intp (C-contiguous)
        The source label for each source, with shape ``(n_sources,)``.

    xcen, ycen : 1D ndarray of float64 (C-contiguous)
        The weight centers for each source, with shape
        ``(n_sources,)``.

    mxx, myy, mxy : 1D ndarray of float64 (C-contiguous)
        The weight covariance elements for each source, with shape
        ``(n_sources,)``.

    xmirror, ymirror : 1D ndarray of float64 (C-contiguous)
        The centers that ``seg_method`` 4 mirrors the neighbor-source
        pixels across for each source, with shape ``(n_sources,)``.
        They are rounded to a pixel. Use the starting centers of the
        fit (``xcen0`` and ``ycen0`` of `batch_adaptive_moments`), so
        that the same pixels are replaced as in the fit.

    local_bkg : 1D ndarray of float64 (C-contiguous)
        The local background for each source, with shape
        ``(n_sources,)``. It is subtracted from every pixel value.

    seg_method : int
        The segmentation masking method (see
        `batch_adaptive_moments`).

    Returns
    -------
    result : 2D ndarray of float64
        The forced flux, its error with the weight held fixed, and the
        error sums for each source, with shape ``(n_sources, 32)``. The
        first two columns are ``(flux, flux_err)``, the next 15 are the
        ``W * I`` sums, and the last 15 are the ``(W * error)**2``
        sums, with the monomials in the order of
        `_adaptive_error_sums`. The row is NaN where any per-source
        input is not finite, where the covariance is not positive
        definite, or where no pixel contributes. The flux is not
        required to be positive. The error columns are NaN if
        ``error`` is `None`.

    Raises
    ------
    ValueError
        If a per-source array does not have the same length as
        ``labels``, or if a 2D array does not have the same shape as
        ``data``.
    """
    cdef Py_ssize_t n_src = labels.shape[0]
    cdef Py_ssize_t ny_data = data.shape[0]
    cdef Py_ssize_t nx_data = data.shape[1]
    cdef bint has_error = error is not None

    _check_length(xcen.shape[0], n_src, 'xcen')
    _check_length(ycen.shape[0], n_src, 'ycen')
    _check_length(mxx.shape[0], n_src, 'mxx')
    _check_length(myy.shape[0], n_src, 'myy')
    _check_length(mxy.shape[0], n_src, 'mxy')
    _check_length(xmirror.shape[0], n_src, 'xmirror')
    _check_length(ymirror.shape[0], n_src, 'ymirror')
    _check_length(local_bkg.shape[0], n_src, 'local_bkg')
    _check_shape(mask.shape[0], mask.shape[1], ny_data, nx_data,
                 'mask', 'data')
    _check_shape(segm.shape[0], segm.shape[1], ny_data, nx_data,
                 'segm', 'data')
    if has_error:
        _check_shape(error.shape[0], error.shape[1], ny_data, nx_data,
                     'error', 'data')

    flux_arr = np.empty((n_src, 32))
    cdef double[:, ::1] flux = flux_arr
    cdef const real_t *err_ptr = NULL
    if has_error:
        err_ptr = &error[0, 0]
    cdef double sums[7]
    cdef double wi_sums[15]
    cdef double ew_sums[15]
    cdef double var_sum = NAN
    cdef Py_ssize_t n_pixels, ccx, ccy

    cdef Py_ssize_t i, k
    with nogil:
        for i in range(n_src):
            for k in range(32):
                flux[i, k] = NAN
            if not (isfinite(xcen[i]) and isfinite(ycen[i])
                    and isfinite(mxx[i]) and isfinite(myy[i])
                    and isfinite(mxy[i]) and isfinite(xmirror[i])
                    and isfinite(ymirror[i]) and isfinite(local_bkg[i])):
                continue
            ccx = _adaptive_mirror_center(xmirror[i], nx_data)
            ccy = _adaptive_mirror_center(ymirror[i], ny_data)
            n_pixels = _adaptive_accumulate(
                &data[0, 0], err_ptr, &mask[0, 0], &segm[0, 0], nx_data,
                ny_data, labels[i], seg_method, local_bkg[i], xcen[i],
                ycen[i], mxx[i], mxy[i], myy[i], _ADAPTIVE_RHO2_MAX, ccx,
                ccy, sums, &var_sum, NULL)
            # A flux summed over no pixels is undefined, not zero
            if n_pixels == 0:
                continue
            flux[i, 0] = 2.0 * sums[0]
            if has_error:
                flux[i, 1] = 2.0 * sqrt(var_sum)
                _adaptive_error_sums(
                    &data[0, 0], err_ptr, &mask[0, 0], &segm[0, 0],
                    nx_data, ny_data, labels[i], seg_method,
                    local_bkg[i], xcen[i], ycen[i], mxx[i], mxy[i],
                    myy[i], ccx, ccy, wi_sums, ew_sums)
                for k in range(15):
                    flux[i, 2 + k] = wi_sums[k]
                    flux[i, 17 + k] = ew_sums[k]
    return flux_arr


def batch_adaptive_masked_fraction(const real_t[:, ::1] data, *,
                                   const unsigned char[:, ::1] mask,
                                   const seg_t[:, ::1] segm,
                                   const Py_ssize_t[::1] labels,
                                   const double[::1] xcen,
                                   const double[::1] ycen,
                                   const double[::1] mxx,
                                   const double[::1] myy,
                                   const double[::1] mxy,
                                   const double[::1] xmirror,
                                   const double[::1] ymirror,
                                   int seg_method):
    """
    Compute the fraction of unusable pixels within the 3-sigma ellipse
    of the adaptive moments Gaussian for many sources in one call.

    For each source, the pixel centers with ``rho**2 <= 9``, with
    ``rho**2 = (x - mu)^T M^-1 (x - mu)``, center ``mu = (xcen,
    ycen)``, and covariance ``M``, are counted with and without
    clipping to the image. The unusable pixels are those outside the
    image, those that are nonzero in ``mask``, and the neighbor-source
    pixels that ``seg_method`` excludes. With the symmetric
    ``'correct'`` method, a neighbor pixel replaced by its mirrored
    value is usable. Its mirror pixel may lie outside the ellipse, as
    in the fit and the flux.

    Parameters
    ----------
    data : 2D ndarray of float32 or float64 (C-contiguous)
        The data array. Only its shape and the mirrored-pixel lookup
        are used.

    mask : 2D ndarray of uint8 (C-contiguous)
        A mask array where nonzero values indicate masked (unusable)
        pixels. Must have the same shape as ``data``.

    segm : 2D ndarray of int32 or intp (C-contiguous)
        The segmentation array where background pixels are zero and
        sources have positive integer labels. Must have the same shape
        as ``data``.

    labels : 1D ndarray of intp (C-contiguous)
        The source label for each source, with shape ``(n_sources,)``.

    xcen, ycen : 1D ndarray of float64 (C-contiguous)
        The ellipse centers for each source, with shape
        ``(n_sources,)``.

    mxx, myy, mxy : 1D ndarray of float64 (C-contiguous)
        The covariance elements for each source, with shape
        ``(n_sources,)``.

    xmirror, ymirror : 1D ndarray of float64 (C-contiguous)
        The centers that ``seg_method`` 4 mirrors the neighbor-source
        pixels across for each source, with shape ``(n_sources,)``.
        They are rounded to a pixel. Use the starting centers of the
        fit (``xcen0`` and ``ycen0`` of `batch_adaptive_moments`), so
        that the same pixels are replaced as in the fit.

    seg_method : int
        The segmentation masking method (see
        `batch_adaptive_moments`).

    Returns
    -------
    result : 1D ndarray of float64
        The fraction of unusable pixels for each source, with shape
        ``(n_sources,)``. It is NaN where any per-source input is not
        finite, where the covariance is not positive definite, or where
        the ellipse holds no pixel center (an ellipse much smaller than
        a pixel that lies between the pixel centers).

    Raises
    ------
    ValueError
        If a per-source array does not have the same length as
        ``labels``, or if a 2D array does not have the same shape as
        ``data``.
    """
    cdef Py_ssize_t n_src = labels.shape[0]
    cdef Py_ssize_t ny_data = data.shape[0]
    cdef Py_ssize_t nx_data = data.shape[1]

    _check_length(xcen.shape[0], n_src, 'xcen')
    _check_length(ycen.shape[0], n_src, 'ycen')
    _check_length(mxx.shape[0], n_src, 'mxx')
    _check_length(myy.shape[0], n_src, 'myy')
    _check_length(mxy.shape[0], n_src, 'mxy')
    _check_length(xmirror.shape[0], n_src, 'xmirror')
    _check_length(ymirror.shape[0], n_src, 'ymirror')
    _check_shape(mask.shape[0], mask.shape[1], ny_data, nx_data,
                 'mask', 'data')
    _check_shape(segm.shape[0], segm.shape[1], ny_data, nx_data,
                 'segm', 'data')

    fraction_arr = np.empty(n_src)
    cdef double[::1] fraction = fraction_arr
    cdef double sums[7]
    cdef double n_total
    cdef Py_ssize_t n_used

    cdef Py_ssize_t i
    with nogil:
        for i in range(n_src):
            fraction[i] = NAN
            if not (isfinite(xcen[i]) and isfinite(ycen[i])
                    and isfinite(mxx[i]) and isfinite(myy[i])
                    and isfinite(mxy[i]) and isfinite(xmirror[i])
                    and isfinite(ymirror[i])):
                continue
            n_total = _ellipse_pixel_count(xcen[i], ycen[i], mxx[i],
                                           mxy[i], myy[i],
                                           _ADAPTIVE_MASKED_RHO2)
            if n_total <= 0.0:
                continue
            n_used = _adaptive_accumulate(
                &data[0, 0], NULL, &mask[0, 0], &segm[0, 0], nx_data,
                ny_data, labels[i], seg_method, 0.0, xcen[i], ycen[i],
                mxx[i], mxy[i], myy[i], _ADAPTIVE_MASKED_RHO2,
                _adaptive_mirror_center(xmirror[i], nx_data),
                _adaptive_mirror_center(ymirror[i], ny_data), sums, NULL,
                NULL)
            fraction[i] = 1.0 - n_used / n_total
    return fraction_arr


cdef void _kron_radius_source(const real_t *data,
                              const unsigned char *mask,
                              const seg_t *segm,
                              Py_ssize_t nx_data, Py_ssize_t ny_data,
                              Py_ssize_t label, double xc, double yc,
                              double a, double b, double theta,
                              double cxx, double cxy, double cyy,
                              int seg_method, double scale,
                              double min_circ_radius,
                              Py_ssize_t max_aper_size,
                              double *out) noexcept nogil:
    """
    Accumulate the Kron radius numerator and denominator for a single
    source.

    The numerator and denominator are the sums of ``data * r`` and
    ``data`` over the pixels whose centers fall inside the ellipse of
    elliptical radius ``scale`` (or the circle of radius
    ``min_circ_radius`` when both axes are zero), excluding masked
    pixels and handling neighbor-source pixels per ``seg_method``.
    Writes ``(numerator, denominator)`` into ``out``, or NaN for an
    undefined measurement (no minimum circular radius for a degenerate
    ellipse, an unreasonably large bounding box, or no overlap with
    the data).
    """
    out[0] = NAN
    out[1] = NAN

    cdef bint use_circular = (a == 0 and b == 0)
    cdef double half_w, half_h, cos_theta, sin_theta
    if use_circular:
        if min_circ_radius <= 0:
            return
        half_w = min_circ_radius
        half_h = min_circ_radius
    else:
        cos_theta = cos(theta)
        sin_theta = sin(theta)
        half_w = sqrt(a * a * cos_theta * cos_theta
                      + b * b * sin_theta * sin_theta)
        half_h = sqrt(a * a * sin_theta * sin_theta
                      + b * b * cos_theta * cos_theta)

    # The bounding box is kept as integral doubles until it is
    # clipped, to avoid integer overflow for apertures far outside
    # the image
    cdef double ixmin_d = floor(xc - half_w + 0.5)
    cdef double ixmax_d = floor(xc + half_w + 0.5) + 1.0
    cdef double iymin_d = floor(yc - half_h + 0.5)
    cdef double iymax_d = floor(yc + half_h + 0.5) + 1.0
    if (ixmax_d - ixmin_d) * (iymax_d - iymin_d) > max_aper_size:
        return

    # Clip to the data
    cdef double x0_d = ixmin_d if ixmin_d > 0.0 else 0.0
    cdef double x1_d = ixmax_d if ixmax_d < nx_data else nx_data
    cdef double y0_d = iymin_d if iymin_d > 0.0 else 0.0
    cdef double y1_d = iymax_d if iymax_d < ny_data else ny_data
    if x0_d >= x1_d or y0_d >= y1_d:
        return
    cdef Py_ssize_t x0 = <Py_ssize_t>x0_d
    cdef Py_ssize_t x1 = <Py_ssize_t>x1_d
    cdef Py_ssize_t y0 = <Py_ssize_t>y0_d
    cdef Py_ssize_t y1 = <Py_ssize_t>y1_d

    # The cutout-frame center offsets and the mirror center of the
    # 'correct' method (the cutout center + 0.5, truncated toward
    # zero as Python's int() does)
    cdef double xoff = xc - <double>x0
    cdef double yoff = yc - <double>y0
    cdef Py_ssize_t ccx = <Py_ssize_t>(xoff + 0.5) + x0
    cdef Py_ssize_t ccy = <Py_ssize_t>(yoff + 0.5) + y0
    cdef double r_circ2 = min_circ_radius * min_circ_radius

    cdef double numerator = 0.0
    cdef double denominator = 0.0
    cdef Py_ssize_t ix, iy, six, siy
    cdef double xx, yy, rr_sq, rr, v
    for iy in range(y0, y1):
        yy = <double>(iy - y0) - yoff
        for ix in range(x0, x1):
            xx = <double>(ix - x0) - xoff
            rr_sq = cxx * xx * xx + cxy * xx * yy + cyy * yy * yy
            rr = sqrt(fmax(rr_sq, 0.0))
            if use_circular:
                if xx * xx + yy * yy > r_circ2:
                    continue
            elif rr > scale:
                continue
            if mask[iy * nx_data + ix] != 0:
                continue
            six = ix
            siy = iy
            if (seg_method != 0
                    and not _seg_pixel_contributes(
                        segm, mask, nx_data, seg_method, label,
                        ix, iy, x0, x1, y0, y1, ccx, ccy,
                        &six, &siy)):
                continue
            v = data[siy * nx_data + six]
            numerator += v * rr
            denominator += v

    out[0] = numerator
    out[1] = denominator


def batch_kron_radius(const real_t[:, ::1] data, *,
                      const unsigned char[:, ::1] mask,
                      const seg_t[:, ::1] segm,
                      const Py_ssize_t[::1] labels,
                      const double[::1] xcen,
                      const double[::1] ycen,
                      const double[::1] semimajor,
                      const double[::1] semiminor,
                      const double[::1] theta,
                      const double[::1] cxx,
                      const double[::1] cxy,
                      const double[::1] cyy,
                      const unsigned char[::1] skip,
                      int seg_method, double scale,
                      double min_circ_radius,
                      Py_ssize_t max_aper_size):
    """
    Compute the Kron radius numerator and denominator for many sources
    in one call.

    For each source, the sums of ``data * r`` and ``data`` are
    accumulated over the pixels whose centers fall inside the ellipse
    of elliptical radius ``scale`` (in units of the isophotal
    ellipse), where ``r`` is the elliptical radius of each pixel, or
    inside the circle of radius ``min_circ_radius`` for a source whose
    elliptical axes are both zero. The sums are accumulated
    sequentially rather than pairwise. The caller forms the Kron
    radius from the two sums.

    Parameters
    ----------
    data : 2D ndarray of float32 or float64 (C-contiguous)
        The data array.

    mask : 2D ndarray of uint8 (C-contiguous)
        A mask array where nonzero values indicate masked (excluded)
        pixels. Must have the same shape as ``data``. Bit 1 (value 1)
        marks input-masked pixels and bit 2 (value 2) marks nonfinite
        data pixels folded into the mask by the caller. Any nonzero
        value excludes the pixel and prevents it from being used as a
        mirror pixel.

    segm : 2D ndarray of int32 or intp (C-contiguous)
        The segmentation array where background pixels are zero and
        sources have positive integer labels. Must have the same shape
        as ``data``.

    labels : 1D ndarray of intp (C-contiguous)
        The source label for each source, with shape ``(n_sources,)``.

    xcen, ycen : 1D ndarray of float64 (C-contiguous)
        The source centroids, with shape ``(n_sources,)``.

    semimajor, semiminor : 1D ndarray of float64 (C-contiguous)
        The isophotal semimajor and semiminor axes (1-sigma), with
        shape ``(n_sources,)``. They are multiplied by ``scale`` to
        form the measurement ellipse.

    theta : 1D ndarray of float64 (C-contiguous)
        The ellipse orientation in radians, with shape
        ``(n_sources,)``.

    cxx, cxy, cyy : 1D ndarray of float64 (C-contiguous)
        The isophotal ellipse coefficients, with shape
        ``(n_sources,)``.

    skip : 1D ndarray of uint8 (C-contiguous)
        Nonzero for sources that cannot have a measured Kron radius
        (e.g., a completely masked source or a nonfinite centroid or
        shape), with shape ``(n_sources,)``.

    seg_method : int
        The segmentation masking method:

        * 0: disables masking

        * 1: excludes neighbor-source pixels
          (``(seg > 0) & (seg != label)``)

        * 4: replaces neighbor-source pixels with the values mirrored
          across the (rounded) aperture center (the symmetric
          ``'correct'`` method). A neighbor pixel whose mirror falls
          outside the clipped bounding box, is itself a neighbor,
          or is masked contributes zero instead.

    scale : float
        The elliptical radius of the measurement ellipse, in units of
        the isophotal ellipse.

    min_circ_radius : float
        The radius of the measurement circle for sources whose
        elliptical axes are both zero. Such sources are undefined if
        it is not positive.

    max_aper_size : Py_ssize_t
        The maximum number of pixels in the (unclipped) bounding box.
        Sources with a larger bounding box are undefined
        (out-of-memory guard).

    Returns
    -------
    result : 2D ndarray of float64
        The per-source sums with shape ``(n_sources, 2)`` and columns
        ``(numerator, denominator)``. Skipped and undefined sources
        (including those rejected by ``max_aper_size`` and those whose
        bounding box does not overlap the data) get the row
        ``(nan, nan)``.

    Raises
    ------
    ValueError
        If a per-source array does not have the same length as
        ``labels``, or if a 2D array does not have the same shape as
        ``data``.
    """
    cdef Py_ssize_t n_src = labels.shape[0]
    cdef Py_ssize_t ny_data = data.shape[0]
    cdef Py_ssize_t nx_data = data.shape[1]

    _check_length(xcen.shape[0], n_src, 'xcen')
    _check_length(ycen.shape[0], n_src, 'ycen')
    _check_length(semimajor.shape[0], n_src, 'semimajor')
    _check_length(semiminor.shape[0], n_src, 'semiminor')
    _check_length(theta.shape[0], n_src, 'theta')
    _check_length(cxx.shape[0], n_src, 'cxx')
    _check_length(cxy.shape[0], n_src, 'cxy')
    _check_length(cyy.shape[0], n_src, 'cyy')
    _check_length(skip.shape[0], n_src, 'skip')
    _check_shape(mask.shape[0], mask.shape[1], ny_data, nx_data,
                 'mask', 'data')
    _check_shape(segm.shape[0], segm.shape[1], ny_data, nx_data,
                 'segm', 'data')

    results_arr = np.empty((n_src, 2))
    cdef double[:, ::1] results = results_arr

    cdef Py_ssize_t i
    with nogil:
        for i in range(n_src):
            if skip[i]:
                results[i, 0] = NAN
                results[i, 1] = NAN
                continue
            _kron_radius_source(&data[0, 0], &mask[0, 0], &segm[0, 0],
                                nx_data, ny_data, labels[i], xcen[i],
                                ycen[i], semimajor[i] * scale,
                                semiminor[i] * scale, theta[i], cxx[i],
                                cxy[i], cyy[i], seg_method, scale,
                                min_circ_radius, max_aper_size,
                                &results[i, 0])
    return results_arr


cdef void _flux_radius_cutout(const real_t *data,
                              const unsigned char *mask,
                              const seg_t *segm,
                              Py_ssize_t nx_data, Py_ssize_t label,
                              Py_ssize_t x0, Py_ssize_t x1,
                              Py_ssize_t y0, Py_ssize_t y1,
                              Py_ssize_t ccx, Py_ssize_t ccy,
                              double local_bkg, int seg_method,
                              double *out) noexcept nogil:
    """
    Fill the cleaned, background-subtracted cutout of a single source
    for the flux-radius root-find.

    Pixels with a nonzero ``mask`` value are zero, neighbor-source
    pixels are zeroed or mirror-corrected per ``seg_method`` (an
    uncorrectable neighbor pixel is zero), and every other pixel is
    ``data - local_bkg``. Nonfinite pixels are zero only where the
    caller has folded them into ``mask``.
    Writes the ``(y1 - y0, x1 - x0)`` cutout in row-major order into
    ``out``.
    """
    cdef Py_ssize_t ix, iy, six, siy
    cdef Py_ssize_t nx = x1 - x0
    cdef double value
    for iy in range(y0, y1):
        for ix in range(x0, x1):
            value = 0.0
            if mask[iy * nx_data + ix] == 0:
                six = ix
                siy = iy
                if (seg_method == 0
                        or _seg_pixel_contributes(
                            segm, mask, nx_data, seg_method, label,
                            ix, iy, x0, x1, y0, y1, ccx, ccy,
                            &six, &siy)):
                    value = data[siy * nx_data + six] - local_bkg
            out[(iy - y0) * nx + (ix - x0)] = value


def batch_flux_radius_prepare(const real_t[:, ::1] data, *,
                              const unsigned char[:, ::1] mask,
                              const seg_t[:, ::1] segm,
                              const Py_ssize_t[::1] labels,
                              const double[::1] xcen,
                              const double[::1] ycen,
                              const double[::1] local_bkg,
                              const double[::1] kronflux,
                              const double[::1] max_radius,
                              const unsigned char[::1] skip,
                              int seg_method, int use_exact,
                              int subpixels, Py_ssize_t max_aper_size):
    """
    Prepare the per-source inputs of the flux-radius root-find for
    many sources in one call.

    For each source, the cutout of the data within the bounding box
    of the circle of radius ``max_radius`` (clipped to the data) is
    cleaned and background-subtracted (see ``_flux_radius_cutout``)
    and the `~photutils.geometry.circular_overlap_grid` grid
    parameters of that cutout, relative to the source centroid, are
    computed. The cutouts of all sources are packed into one buffer,
    and the source loops run without the GIL.

    Parameters
    ----------
    data : 2D ndarray of float32 or float64 (C-contiguous)
        The data array.

    mask : 2D ndarray of uint8 (C-contiguous)
        A mask array where nonzero values indicate masked (zeroed)
        pixels. Must have the same shape as ``data``. Bit 1 (value 1)
        marks input-masked pixels and bit 2 (value 2) marks nonfinite
        data pixels folded into the mask by the caller. Any nonzero
        value zeroes the pixel and prevents it from being used as a
        mirror pixel.

    segm : 2D ndarray of int32 or intp (C-contiguous)
        The segmentation array where background pixels are zero and
        sources have positive integer labels. Must have the same shape
        as ``data``.

    labels : 1D ndarray of intp (C-contiguous)
        The source label for each source, with shape ``(n_sources,)``.

    xcen, ycen : 1D ndarray of float64 (C-contiguous)
        The source centroids, with shape ``(n_sources,)``.

    local_bkg : 1D ndarray of float64 (C-contiguous)
        The per-source local background to subtract from each pixel
        value, with shape ``(n_sources,)``.

    kronflux : 1D ndarray of float64 (C-contiguous)
        The Kron flux of each source, with shape ``(n_sources,)``.

    max_radius : 1D ndarray of float64 (C-contiguous)
        The maximum circular radius of each source (the initial upper
        bracket of the root-find), with shape ``(n_sources,)``.

    skip : 1D ndarray of uint8 (C-contiguous)
        Nonzero for sources that cannot have a solution (e.g., a
        nonfinite centroid, Kron flux, or maximum radius, or a zero
        Kron flux), with shape ``(n_sources,)``.

    seg_method : int
        The segmentation masking method:

        * 0: disables masking

        * 1: zeroes neighbor-source pixels
          (``(seg > 0) & (seg != label)``)

        * 4: replaces neighbor-source pixels with the values mirrored
          across the (rounded) cutout center (the symmetric
          ``'correct'`` method). A neighbor pixel whose mirror falls
          outside the clipped cutout, is itself a neighbor, or is
          masked is zeroed instead.

    use_exact : int
        Whether the root-find computes exact overlap fractions (1) or
        uses subpixel sampling (0).

    subpixels : int
        The number of subpixels in each dimension when ``use_exact``
        is 0.

    max_aper_size : Py_ssize_t
        The maximum number of pixels in the (unclipped) bounding box.
        Sources with a larger bounding box are skipped (out-of-memory
        guard).

    Returns
    -------
    args : `~photutils.segmentation._batch_results.BatchFluxRadiusArgs`
        The prepared per-source inputs consumed by
        ``batch_flux_radius_solve``. The cleaned cutouts are packed
        into the ``values`` buffer, located by the per-source
        ``starts`` and ``counts``. A skipped source (including those
        rejected by ``max_aper_size`` and those whose bounding box
        does not overlap the data) has a zero count. The
        ``grid_edges`` are the ``(xmin, xmax, ymin, ymax)`` cutout
        grid edges relative to the source centroid, and ``kronflux``
        and ``max_radius`` are copies of the inputs.

    Raises
    ------
    ValueError
        If a per-source array does not have the same length as
        ``labels``, or if a 2D array does not have the same shape as
        ``data``.
    """
    cdef Py_ssize_t n_src = labels.shape[0]
    cdef Py_ssize_t ny_data = data.shape[0]
    cdef Py_ssize_t nx_data = data.shape[1]
    _check_length(xcen.shape[0], n_src, 'xcen')
    _check_length(ycen.shape[0], n_src, 'ycen')
    _check_length(local_bkg.shape[0], n_src, 'local_bkg')
    _check_length(kronflux.shape[0], n_src, 'kronflux')
    _check_length(max_radius.shape[0], n_src, 'max_radius')
    _check_length(skip.shape[0], n_src, 'skip')
    _check_shape(mask.shape[0], mask.shape[1], ny_data, nx_data,
                 'mask', 'data')
    _check_shape(segm.shape[0], segm.shape[1], ny_data, nx_data,
                 'segm', 'data')

    # The clipped cutout bounding box (x0, x1, y0, y1) and the mirror
    # center (ccx, ccy) of each source
    bbox_arr = np.zeros((n_src, 6), dtype=np.intp)
    counts_arr = np.zeros(n_src, dtype=np.intp)
    starts_arr = np.zeros(n_src, dtype=np.intp)
    nx_arr = np.zeros(n_src, dtype=np.intp)
    ny_arr = np.zeros(n_src, dtype=np.intp)
    grid_edges_arr = np.zeros((n_src, 4))
    cdef Py_ssize_t[:, ::1] bbox = bbox_arr
    cdef Py_ssize_t[::1] counts = counts_arr
    cdef Py_ssize_t[::1] starts = starts_arr
    cdef Py_ssize_t[::1] nx_out = nx_arr
    cdef Py_ssize_t[::1] ny_out = ny_arr
    cdef double[:, ::1] grid_edges = grid_edges_arr

    cdef Py_ssize_t i, x0, x1, y0, y1, nx, ny, total = 0
    cdef double xc, yc, rmax, ixmin_d, ixmax_d, iymin_d, iymax_d
    cdef double x0_d, x1_d, y0_d, y1_d, cutout_xcen, cutout_ycen
    with nogil:
        for i in range(n_src):
            if skip[i]:
                continue
            xc = xcen[i]
            yc = ycen[i]
            rmax = max_radius[i]

            # The bounding box of the maximum-radius circle, kept as
            # integral doubles until it is clipped to avoid integer
            # overflow for sources far outside the image
            ixmin_d = floor(xc - rmax + 0.5)
            ixmax_d = ceil(xc + rmax + 0.5)
            iymin_d = floor(yc - rmax + 0.5)
            iymax_d = ceil(yc + rmax + 0.5)
            if (iymax_d - iymin_d) * (ixmax_d - ixmin_d) > max_aper_size:
                continue

            # Clip to the data
            x0_d = ixmin_d if ixmin_d > 0.0 else 0.0
            x1_d = ixmax_d if ixmax_d < nx_data else nx_data
            y0_d = iymin_d if iymin_d > 0.0 else 0.0
            y1_d = iymax_d if iymax_d < ny_data else ny_data
            if y0_d >= y1_d or x0_d >= x1_d:
                continue

            x0 = <Py_ssize_t>x0_d
            x1 = <Py_ssize_t>x1_d
            y0 = <Py_ssize_t>y0_d
            y1 = <Py_ssize_t>y1_d
            nx = x1 - x0
            ny = y1 - y0

            # The cutout-frame centroid and the mirror center of the
            # 'correct' method (the cutout centroid + 0.5, truncated
            # toward zero as Python's int() does)
            cutout_xcen = xc - <double>x0
            cutout_ycen = yc - <double>y0
            bbox[i, 0] = x0
            bbox[i, 1] = x1
            bbox[i, 2] = y0
            bbox[i, 3] = y1
            bbox[i, 4] = <Py_ssize_t>(cutout_xcen + 0.5) + x0
            bbox[i, 5] = <Py_ssize_t>(cutout_ycen + 0.5) + y0
            nx_out[i] = nx
            ny_out[i] = ny
            counts[i] = nx * ny
            grid_edges[i, 0] = -0.5 - cutout_xcen
            grid_edges[i, 1] = (<double>nx - 0.5) - cutout_xcen
            grid_edges[i, 2] = -0.5 - cutout_ycen
            grid_edges[i, 3] = (<double>ny - 0.5) - cutout_ycen

        for i in range(n_src):
            starts[i] = total
            total += counts[i]

    values_arr = np.empty(total)
    cdef double[::1] values = values_arr
    with nogil:
        for i in range(n_src):
            if counts[i] == 0:
                continue
            _flux_radius_cutout(&data[0, 0], &mask[0, 0], &segm[0, 0],
                                nx_data, labels[i], bbox[i, 0], bbox[i, 1],
                                bbox[i, 2], bbox[i, 3], bbox[i, 4],
                                bbox[i, 5], local_bkg[i], seg_method,
                                &values[starts[i]])

    return BatchFluxRadiusArgs(
        values=values_arr, starts=starts_arr, counts=counts_arr,
        nx=nx_arr, ny=ny_arr, grid_edges=grid_edges_arr,
        kronflux=np.array(kronflux, dtype=np.float64),
        max_radius=np.array(max_radius, dtype=np.float64),
        use_exact=use_exact, subpixels=subpixels)


ctypedef struct _FluxRadiusArgs:
    const double *data
    Py_ssize_t nx
    Py_ssize_t ny
    double xmin_e
    double ymin_e
    double dx
    double dy
    double pixel_radius
    int use_exact
    int subpixels
    double normflux
    # Radial binning of the cutout pixels (see ``_bin_flux_radius_pixels``)
    double bin_width
    Py_ssize_t n_bins
    const Py_ssize_t *order
    const Py_ssize_t *bin_starts
    const double *bin_cumsum


cdef void _bin_flux_radius_pixels(_FluxRadiusArgs *p, Py_ssize_t *order,
                                  Py_ssize_t *bin_of,
                                  Py_ssize_t *bin_starts,
                                  double *bin_cumsum,
                                  Py_ssize_t *work) noexcept nogil:
    """
    Bin the cutout pixels of a source by the distance of their centers
    from the source centroid (a counting sort), and accumulate the
    prefix sums of the data over the bins.

    This lets ``_flux_radius_objective`` add the fully-enclosed pixels
    of a circle in one step and evaluate the overlap fraction only for
    the pixels in the bins that straddle the circle boundary, instead
    of classifying every cutout pixel on every root-finder iteration.

    Parameters
    ----------
    p : _FluxRadiusArgs *
        The per-source arguments. On input the grid and data members
        are set. On output the ``order``, ``bin_starts``, and
        ``bin_cumsum`` members point at the filled arrays.

    order : Py_ssize_t *
        Output of length ``nx * ny``: the flat pixel indices grouped by
        increasing distance bin.

    bin_of : Py_ssize_t *
        Scratch of length ``nx * ny`` (the bin of each pixel).

    bin_starts : Py_ssize_t *
        Output of length ``n_bins + 1``: the start of each bin in
        ``order``.

    bin_cumsum : double *
        Output of length ``n_bins + 1``: ``bin_cumsum[b]`` is the sum of
        the data over the pixels in the bins before ``b``.

    work : Py_ssize_t *
        Scratch of length ``n_bins`` (the per-bin fill positions).
    """
    cdef Py_ssize_t n_pix = p.nx * p.ny
    cdef Py_ssize_t ix, iy, k, b, n_bins = p.n_bins
    cdef double pxcen, pycen, d
    cdef double inv_width = 1.0 / p.bin_width

    for b in range(n_bins + 1):
        bin_starts[b] = 0
    # The bin of each pixel and the pixel count of each bin
    k = 0
    for iy in range(p.ny):
        pycen = p.ymin_e + iy * p.dy + 0.5 * p.dy
        for ix in range(p.nx):
            pxcen = p.xmin_e + ix * p.dx + 0.5 * p.dx
            d = sqrt(pxcen * pxcen + pycen * pycen)
            b = <Py_ssize_t>(d * inv_width)
            if b >= n_bins:
                b = n_bins - 1
            bin_of[k] = b
            bin_starts[b + 1] += 1
            k += 1
    # Convert the counts to start offsets, then place the pixels
    # (row-major within each bin)
    for b in range(n_bins):
        bin_starts[b + 1] += bin_starts[b]
        work[b] = bin_starts[b]
    for k in range(n_pix):
        b = bin_of[k]
        order[work[b]] = k
        work[b] += 1
    # Prefix sums of the data over the bins
    bin_cumsum[0] = 0.0
    for b in range(n_bins):
        bin_cumsum[b + 1] = bin_cumsum[b]
        for k in range(bin_starts[b], bin_starts[b + 1]):
            bin_cumsum[b + 1] += p.data[order[k]]
    p.order = order
    p.bin_starts = bin_starts
    p.bin_cumsum = bin_cumsum


cdef double _flux_radius_objective(double r,
                                   void *args) noexcept nogil:
    """
    Fraction-of-flux residual ``1 - flux(r) / normflux`` for the
    brentq root-find.

    The flux is ``sum(data * overlap)`` with the same per-pixel
    overlap arithmetic as ``circular_overlap_grid`` (grid edges
    relative to the source centroid). The pixels are visited through
    the radial bins of ``_bin_flux_radius_pixels``. Bins whose pixels
    all lie within ``r - pixel_radius`` of the centroid are fully
    enclosed (overlap fraction exactly 1, as in the interior fast path
    of ``circle_frac_from_d2``) and are added from the prefix sums.
    Bins beyond ``r + pixel_radius`` have zero overlap. The pixels of
    the remaining bins are evaluated individually.
    """
    cdef _FluxRadiusArgs *p = <_FluxRadiusArgs *>args
    cdef Py_ssize_t b, b_lo, b_hi, k, idx
    cdef double flux, pymin, pxmin, frac
    cdef double r_inner = r - p.pixel_radius
    cdef double r_outer = r + p.pixel_radius

    # Bins entirely inside: every pixel has d < (b + 1) * width, so
    # d < r_inner when (b + 1) * width <= r_inner
    b_lo = 0
    if r_inner > 0.0:
        b_lo = <Py_ssize_t>(r_inner / p.bin_width)
        if b_lo > p.n_bins:
            b_lo = p.n_bins
    # Bins entirely outside: every pixel has d >= b * width, so
    # d >= r_outer when b * width >= r_outer
    b_hi = <Py_ssize_t>(r_outer / p.bin_width) + 1
    if b_hi > p.n_bins:
        b_hi = p.n_bins

    flux = p.bin_cumsum[b_lo]
    for b in range(b_lo, b_hi):
        for k in range(p.bin_starts[b], p.bin_starts[b + 1]):
            idx = p.order[k]
            pymin = p.ymin_e + (idx // p.nx) * p.dy
            pxmin = p.xmin_e + (idx % p.nx) * p.dx
            frac = _circle_pixel_frac(pxmin, pymin, p.dx, p.dy,
                                      p.pixel_radius, r, p.use_exact,
                                      p.subpixels)
            if frac > 0.0:
                flux += p.data[idx] * frac
    return 1.0 - flux / p.normflux


def batch_flux_radius_solve(const double[::1] values, *,
                            const Py_ssize_t[::1] starts,
                            const Py_ssize_t[::1] counts,
                            const Py_ssize_t[::1] nx,
                            const Py_ssize_t[::1] ny,
                            const double[:, ::1] grid_edges,
                            const double[::1] kronflux,
                            const double[::1] max_radius,
                            double fraction, int use_exact, int subpixels):
    """
    Solve the fractional-flux radius for many prepared sources in one
    call.

    For each source, the circular radius enclosing ``fraction`` of the
    Kron flux is the root of ``1 - flux(r) / (kronflux * fraction)``,
    found by a bracketed Brent root-find over ``[0.1, max_radius]``.
    The root-find uses the SciPy ``brentq`` C routine with the
    `scipy.optimize.root_scalar` default tolerances (``xtol`` = 2e-12
    pixels). The cutout pixels are binned once per source by their
    distance from the centroid, so that each root-finder evaluation
    adds the fully enclosed pixels from prefix sums and evaluates the
    overlap only for the pixels near the circle boundary (see
    ``_flux_radius_objective``). The enclosed flux is therefore
    summed in distance-binned order rather than raster order, so the
    root is reproducible across summation orders only to within
    ``xtol``, not to rounding.

    A bracket whose endpoints have the same sign has no (or multiple)
    solutions. The maximum radius is then reduced by 10% of its
    original value and the root-find is retried, until either a root
    is found or the maximum radius drops to the minimum radius (0.1),
    in which case NaN is returned.

    The source loop runs without the GIL, and the scratch buffers are
    local to the call, so disjoint source ranges can be solved
    concurrently.

    Parameters
    ----------
    values : 1D ndarray of float64 (C-contiguous)
        The packed cleaned cutout values of all sources, each in
        row-major order (see ``batch_flux_radius_prepare``).

    starts, counts : 1D ndarray of intp (C-contiguous)
        The start offset of each source in ``values`` and its number
        of cutout pixels, with shape ``(n_sources,)``. A source with a
        zero count has no solution (NaN is returned).

    nx, ny : 1D ndarray of intp (C-contiguous)
        The cutout width and height of each source, with shape
        ``(n_sources,)``.

    grid_edges : 2D ndarray of float64 (C-contiguous)
        The ``(n_sources, 4)`` cutout grid edges ``(xmin, xmax, ymin,
        ymax)`` of `~photutils.geometry.circular_overlap_grid`,
        relative to the source centroid.

    kronflux : 1D ndarray of float64 (C-contiguous)
        The Kron flux of each source, with shape ``(n_sources,)``.

    max_radius : 1D ndarray of float64 (C-contiguous)
        The initial upper bracket radius of each source, with shape
        ``(n_sources,)``.

    fraction : float
        The fraction of the Kron flux at which to find the circular
        radius.

    use_exact : int
        Whether to compute exact overlap fractions (1) or use subpixel
        sampling (0).

    subpixels : int
        The number of subpixels in each dimension when ``use_exact``
        is 0.

    Returns
    -------
    radius : 1D `~numpy.ndarray`
        The circular radius enclosing the specified fraction of the
        Kron flux for each source, with shape ``(n_sources,)``. NaN is
        returned for sources with a zero count and where no solution
        was found.

    Raises
    ------
    ValueError
        If a per-source array does not have the same length as
        ``counts``, if ``grid_edges`` does not have 4 columns, or if a
        source's ``starts`` and ``counts`` region extends beyond the
        ``values`` buffer.
    """
    cdef Py_ssize_t n_src = counts.shape[0]
    for name, length in (('starts', starts.shape[0]), ('nx', nx.shape[0]),
                         ('ny', ny.shape[0]),
                         ('grid_edges', grid_edges.shape[0]),
                         ('kronflux', kronflux.shape[0]),
                         ('max_radius', max_radius.shape[0])):
        if length != n_src:
            msg = f'{name} must have the same length as counts'
            raise ValueError(msg)
    if grid_edges.shape[1] != 4:
        msg = 'grid_edges must have 4 columns'
        raise ValueError(msg)

    # The source loops below index the packed buffer without bounds
    # checks, so reject a region that does not fit in it.
    cdef Py_ssize_t n_values = values.shape[0]
    cdef Py_ssize_t i
    for i in range(n_src):
        if counts[i] < 0 or starts[i] < 0 or starts[i] + counts[i] > n_values:
            msg = ('the starts and counts regions must lie within the '
                   'values buffer')
            raise ValueError(msg)

    radius_arr = np.full(n_src, np.nan)
    cdef double[::1] radius = radius_arr
    cdef _FluxRadiusArgs p
    cdef zeros_full_output full_output
    cdef double xmin_e, xmax_e, ymin_e, ymax_e, max_extent
    cdef double dx, dy, pixel_radius, bin_width, rmax, delta, result
    cdef bint found
    cdef Py_ssize_t n_bins, max_pix = 0, max_bins = 0

    # Size the scratch buffers of the radial binning for the largest
    # cutout and bin count (local to this call, so the function is
    # thread-safe). The bin count uses the same arithmetic as the
    # source loop below.
    with nogil:
        for i in range(n_src):
            if counts[i] == 0:
                continue
            if counts[i] > max_pix:
                max_pix = counts[i]
            xmin_e = grid_edges[i, 0]
            xmax_e = grid_edges[i, 1]
            ymin_e = grid_edges[i, 2]
            ymax_e = grid_edges[i, 3]
            dx = (xmax_e - xmin_e) / nx[i]
            dy = (ymax_e - ymin_e) / ny[i]
            pixel_radius = 0.5 * sqrt(dx * dx + dy * dy)
            bin_width = 0.5 * pixel_radius
            max_extent = sqrt(fmax(xmin_e * xmin_e, xmax_e * xmax_e)
                              + fmax(ymin_e * ymin_e, ymax_e * ymax_e))
            n_bins = <Py_ssize_t>(max_extent / bin_width) + 1
            if n_bins > max_bins:
                max_bins = n_bins

    order_arr = np.empty(max(max_pix, 1), dtype=np.intp)
    bin_of_arr = np.empty(max(max_pix, 1), dtype=np.intp)
    bin_starts_arr = np.empty(max_bins + 1, dtype=np.intp)
    bin_cumsum_arr = np.empty(max_bins + 1, dtype=np.float64)
    work_arr = np.empty(max(max_bins, 1), dtype=np.intp)
    cdef Py_ssize_t[::1] order = order_arr
    cdef Py_ssize_t[::1] bin_of = bin_of_arr
    cdef Py_ssize_t[::1] bin_starts = bin_starts_arr
    cdef double[::1] bin_cumsum = bin_cumsum_arr
    cdef Py_ssize_t[::1] work = work_arr

    p.use_exact = use_exact
    p.subpixels = subpixels
    with nogil:
        for i in range(n_src):
            if counts[i] == 0:
                continue
            p.data = &values[starts[i]]
            p.xmin_e = grid_edges[i, 0]
            xmax_e = grid_edges[i, 1]
            p.ymin_e = grid_edges[i, 2]
            ymax_e = grid_edges[i, 3]
            p.nx = nx[i]
            p.ny = ny[i]

            # The pixel size and pixel radius are derived from the grid
            # extent exactly as in ``circular_overlap_grid``
            p.dx = (xmax_e - p.xmin_e) / p.nx
            p.dy = (ymax_e - p.ymin_e) / p.ny
            p.pixel_radius = 0.5 * sqrt(p.dx * p.dx + p.dy * p.dy)
            p.normflux = kronflux[i] * fraction
            rmax = max_radius[i]

            # Radial bins of a quarter pixel diagonal out to the
            # farthest cutout corner. The boundary band of a circle
            # then spans the pixel diagonal plus two bins
            p.bin_width = 0.5 * p.pixel_radius
            max_extent = sqrt(fmax(p.xmin_e * p.xmin_e, xmax_e * xmax_e)
                              + fmax(p.ymin_e * p.ymin_e, ymax_e * ymax_e))
            p.n_bins = <Py_ssize_t>(max_extent / p.bin_width) + 1
            _bin_flux_radius_pixels(&p, &order[0], &bin_of[0],
                                    &bin_starts[0], &bin_cumsum[0],
                                    &work[0])

            found = False
            result = NAN
            delta = 0.1 * rmax
            while rmax > 0.1 and not found:
                # xtol, rtol (4 * float64 eps), and maxiter are the
                # root_scalar(method='brentq') defaults, so the same
                # underlying C algorithm follows the identical
                # iteration sequence
                result = brentq(_flux_radius_objective, 0.1, rmax, &p,
                                2e-12, 8.881784197001252e-16, 100,
                                &full_output)
                if full_output.error_num == -1:
                    # Sign error (same-sign bracket): shrink and
                    # retry, matching the ValueError path of
                    # root_scalar
                    rmax -= delta
                else:
                    # Success or nonconvergence: root_scalar does
                    # not raise on nonconvergence, so accept the
                    # root either way
                    found = True
            if not found:
                result = NAN
            radius[i] = result
    return radius_arr


cdef inline bint _is_source_pixel(const unsigned char *mask,
                                  const seg_t *segm,
                                  Py_ssize_t nx_data, Py_ssize_t label,
                                  Py_ssize_t ix, Py_ssize_t iy,
                                  Py_ssize_t x0, Py_ssize_t x1,
                                  Py_ssize_t y0, Py_ssize_t y1) noexcept nogil:
    """
    Whether a pixel is an unmasked pixel of the source segment, with
    pixels outside the bounding box treated as background.
    """
    if ix < x0 or ix >= x1 or iy < y0 or iy >= y1:
        return False
    return (segm[iy * nx_data + ix] == label
            and mask[iy * nx_data + ix] == 0)


cdef inline bint _is_border_pixel(const unsigned char *mask,
                                  const seg_t *segm,
                                  Py_ssize_t nx_data, Py_ssize_t label,
                                  Py_ssize_t ix, Py_ssize_t iy,
                                  Py_ssize_t x0, Py_ssize_t x1,
                                  Py_ssize_t y0, Py_ssize_t y1) noexcept nogil:
    """
    Whether a pixel is a source pixel with at least one 4-connected
    neighbor that is not a source pixel (i.e., a source pixel removed
    by a binary erosion with a cross footprint).
    """
    if not _is_source_pixel(mask, segm, nx_data, label, ix, iy, x0, x1,
                            y0, y1):
        return False
    return not (_is_source_pixel(mask, segm, nx_data, label, ix - 1, iy,
                                 x0, x1, y0, y1)
                and _is_source_pixel(mask, segm, nx_data, label, ix + 1,
                                     iy, x0, x1, y0, y1)
                and _is_source_pixel(mask, segm, nx_data, label, ix,
                                     iy - 1, x0, x1, y0, y1)
                and _is_source_pixel(mask, segm, nx_data, label, ix,
                                     iy + 1, x0, x1, y0, y1))


def batch_perimeter(const unsigned char[:, ::1] mask, *,
                    const seg_t[:, ::1] segm,
                    const Py_ssize_t[::1] labels,
                    const Py_ssize_t[::1] bbox_iymin,
                    const Py_ssize_t[::1] bbox_iymax,
                    const Py_ssize_t[::1] bbox_ixmin,
                    const Py_ssize_t[::1] bbox_ixmax):
    """
    Compute the border-pixel pattern histograms of the perimeter
    estimator for many sources in one call.

    For each source, the unmasked segment pixels form a binary image
    (zero outside the segment bounding box). Its border pixels are
    the source pixels removed by a binary erosion with a 4-connected
    cross footprint, and the border image is convolved with the
    ``[[10, 2, 10], [2, 1, 2], [10, 2, 10]]`` kernel at every
    bounding-box pixel. The histogram of the convolved values below 34
    is returned. The caller applies the perimeter weights of the
    estimator of Benkrid et al. (2000) to it.

    Parameters
    ----------
    mask : 2D ndarray of uint8 (C-contiguous)
        A mask array where nonzero values indicate masked (excluded)
        pixels. Bit 1 (value 1) marks input-masked pixels and bit 2
        (value 2) marks nonfinite data pixels folded into the mask by
        the caller.

    segm : 2D ndarray of int32 or intp (C-contiguous)
        The segmentation array where background pixels are zero and
        sources have positive integer labels. Must have the same shape
        as ``mask``.

    labels : 1D ndarray of intp (C-contiguous)
        The source label for each source, with shape ``(n_sources,)``.

    bbox_iymin, bbox_iymax, bbox_ixmin, bbox_ixmax : 1D ndarray of intp
        The segment bounding box of each source, as C-contiguous
        arrays with shape ``(n_sources,)``. The maxima are exclusive
        (slice ``stop`` values).

    Returns
    -------
    hist : 2D ndarray of intp
        The histogram of the convolved border values of each source,
        with shape ``(n_sources, 34)``.

    Raises
    ------
    ValueError
        If a per-source array does not have the same length as
        ``labels``, or if ``segm`` does not have the same shape as
        ``mask``.
    """
    cdef Py_ssize_t n_src = labels.shape[0]
    cdef Py_ssize_t ny_data = mask.shape[0]
    cdef Py_ssize_t nx_data = mask.shape[1]

    _check_length(bbox_iymin.shape[0], n_src, 'bbox_iymin')
    _check_length(bbox_iymax.shape[0], n_src, 'bbox_iymax')
    _check_length(bbox_ixmin.shape[0], n_src, 'bbox_ixmin')
    _check_length(bbox_ixmax.shape[0], n_src, 'bbox_ixmax')
    _check_shape(segm.shape[0], segm.shape[1], ny_data, nx_data,
                 'segm', 'mask')

    hist_arr = np.zeros((n_src, 34), dtype=np.intp)
    cdef Py_ssize_t[:, ::1] hist = hist_arr
    cdef const unsigned char *mask_ptr = &mask[0, 0]
    cdef const seg_t *segm_ptr = &segm[0, 0]
    cdef Py_ssize_t i, ix, iy, y0, y1, x0, x1, lbl, value
    cdef Py_ssize_t dx, dy, weight

    with nogil:
        for i in range(n_src):
            lbl = labels[i]
            y0 = bbox_iymin[i]
            y1 = bbox_iymax[i]
            x0 = bbox_ixmin[i]
            x1 = bbox_ixmax[i]
            for iy in range(y0, y1):
                for ix in range(x0, x1):
                    value = 0
                    for dy in range(-1, 2):
                        for dx in range(-1, 2):
                            if dx == 0 and dy == 0:
                                weight = 1
                            elif dx == 0 or dy == 0:
                                weight = 2
                            else:
                                weight = 10
                            if _is_border_pixel(mask_ptr, segm_ptr,
                                                nx_data, lbl, ix + dx,
                                                iy + dy, x0, x1, y0, y1):
                                value += weight
                    if value < 34:
                        hist[i, value] += 1
    return hist_arr


def batch_quad_boxes(const real_t[:, ::1] data, *,
                     const real_t[:, ::1] error,
                     const unsigned char[:, ::1] mask,
                     const seg_t[:, ::1] segm,
                     const Py_ssize_t[::1] labels,
                     const Py_ssize_t[::1] bbox_iymin,
                     const Py_ssize_t[::1] bbox_iymax,
                     const Py_ssize_t[::1] bbox_ixmin,
                     const Py_ssize_t[::1] bbox_ixmax,
                     int compute_err):
    """
    Gather the 3x3 peak-pixel boxes of the quadratic centroid fit for
    many sources in one call.

    For each source, the data within its segment bounding box is
    treated as a cutout whose pixels outside the source segment,
    input-masked, or nonfinite are zero, and the first (row-major)
    maximum of that cutout is the peak pixel. The 3x3 box centered on
    the peak is returned together with the pixel variances of the box
    and the box pixels that enter the fit. A masked box pixel
    (input-masked or nonfinite data, inside or outside of the source
    segment) is left out of the fit. An unmasked box pixel outside of
    the source segment, including a pixel of a neighboring source,
    enters the fit with its data value and variance.

    Parameters
    ----------
    data : 2D ndarray of float32 or float64 (C-contiguous)
        The data array.

    error : 2D ndarray of float32 or float64 (C-contiguous) or `None`
        The pixel-wise 1-sigma errors. Must have the same shape as
        ``data``. Required (not `None`) if ``compute_err`` is nonzero.

    mask : 2D ndarray of uint8 (C-contiguous)
        A mask array where nonzero values indicate masked pixels,
        which cannot be the peak pixel and are left out of the fit.
        Must have the same shape as ``data``. Bit 1 (value 1)
        marks input-masked pixels and bit 2 (value 2) marks nonfinite
        data pixels folded into the mask by the caller.

    segm : 2D ndarray of int32 or intp (C-contiguous)
        The segmentation array where background pixels are zero and
        sources have positive integer labels. Must have the same shape
        as ``data``.

    labels : 1D ndarray of intp (C-contiguous)
        The source label for each source, with shape ``(n_sources,)``.

    bbox_iymin, bbox_iymax, bbox_ixmin, bbox_ixmax : 1D ndarray of intp
        The segment bounding box of each source, as C-contiguous
        arrays with shape ``(n_sources,)``. The maxima are exclusive
        (slice ``stop`` values).

    compute_err : int
        If nonzero, also gather the pixel variances of the boxes.

    Returns
    -------
    status : 1D ndarray of intp
        The per-source status: 0 if the 3x3 box was gathered, 1 if the
        cutout is smaller than 3x3, 2 if every cutout pixel is masked,
        and 3 if the peak pixel lies on the cutout edge (so no box
        fits). Only status 0 rows have valid boxes.

    peak : 2D ndarray of intp
        The cutout-frame ``(x, y)`` index of the peak pixel, with shape
        ``(n_sources, 2)``. Valid for status 0 and 3 and ``(-1, -1)``
        otherwise.

    boxes : 2D ndarray of float64
        The data values of the 3x3 box around the peak in row-major
        order, with shape ``(n_sources, 9)``. Zero for the box pixels
        that are masked and for statuses other than 0.

    box_var : 2D ndarray of float64
        The pixel variances of the box, zero for masked pixels, with
        shape ``(n_sources, 9)``. All zero unless ``compute_err`` is
        nonzero.

    fitted : 2D ndarray of uint8
        Whether each box pixel enters the fit, with shape
        ``(n_sources, 9)``. Zero for the masked pixels of the box and
        one otherwise. All one for statuses other than 0.

    Raises
    ------
    ValueError
        If ``compute_err`` is nonzero and ``error`` is `None`, if a
        per-source array does not have the same length as ``labels``,
        or if a 2D array does not have the same shape as ``data``.
    """
    cdef Py_ssize_t n_src = labels.shape[0]
    cdef Py_ssize_t ny_data = data.shape[0]
    cdef Py_ssize_t nx_data = data.shape[1]
    cdef bint has_error = error is not None

    if compute_err and not has_error:
        msg = 'error must be provided when compute_err is set'
        raise ValueError(msg)

    _check_length(bbox_iymin.shape[0], n_src, 'bbox_iymin')
    _check_length(bbox_iymax.shape[0], n_src, 'bbox_iymax')
    _check_length(bbox_ixmin.shape[0], n_src, 'bbox_ixmin')
    _check_length(bbox_ixmax.shape[0], n_src, 'bbox_ixmax')
    _check_shape(mask.shape[0], mask.shape[1], ny_data, nx_data,
                 'mask', 'data')
    _check_shape(segm.shape[0], segm.shape[1], ny_data, nx_data,
                 'segm', 'data')
    if has_error:
        _check_shape(error.shape[0], error.shape[1], ny_data, nx_data,
                     'error', 'data')

    status_arr = np.zeros(n_src, dtype=np.intp)
    peak_arr = np.full((n_src, 2), -1, dtype=np.intp)
    boxes_arr = np.zeros((n_src, 9))
    box_var_arr = np.zeros((n_src, 9))
    fitted_arr = np.ones((n_src, 9), dtype=np.uint8)
    cdef Py_ssize_t[::1] status = status_arr
    cdef Py_ssize_t[:, ::1] peak = peak_arr
    cdef double[:, ::1] boxes = boxes_arr
    cdef double[:, ::1] box_var = box_var_arr
    cdef unsigned char[:, ::1] fitted = fitted_arr
    cdef const real_t *err_ptr = NULL
    if has_error:
        err_ptr = &error[0, 0]

    cdef Py_ssize_t i, ix, iy, y0, y1, x0, x1, lbl, k
    cdef Py_ssize_t xpeak, ypeak, bx, by
    cdef double v, vmax, e
    cdef bint found
    with nogil:
        for i in range(n_src):
            lbl = labels[i]
            y0 = bbox_iymin[i]
            y1 = bbox_iymax[i]
            x0 = bbox_ixmin[i]
            x1 = bbox_ixmax[i]
            if y1 - y0 < 3 or x1 - x0 < 3:
                status[i] = 1
                continue

            # First (row-major) maximum of the zero-filled cutout
            found = False
            vmax = 0.0
            xpeak = 0
            ypeak = 0
            for iy in range(y0, y1):
                for ix in range(x0, x1):
                    if segm[iy, ix] != lbl or mask[iy, ix] != 0:
                        v = 0.0
                    else:
                        v = data[iy, ix]
                        found = True
                    if (iy == y0 and ix == x0) or v > vmax:
                        vmax = v
                        xpeak = ix
                        ypeak = iy
            if not found:
                status[i] = 2
                continue

            peak[i, 0] = xpeak - x0
            peak[i, 1] = ypeak - y0
            if (xpeak == x0 or xpeak == x1 - 1 or ypeak == y0
                    or ypeak == y1 - 1):
                status[i] = 3
                continue

            k = 0
            for by in range(ypeak - 1, ypeak + 2):
                for bx in range(xpeak - 1, xpeak + 2):
                    if mask[by, bx] != 0:
                        fitted[i, k] = 0
                    else:
                        boxes[i, k] = data[by, bx]
                        if compute_err:
                            e = err_ptr[by * nx_data + bx]
                            box_var[i, k] = e * e
                    k += 1
    return status_arr, peak_arr, boxes_arr, box_var_arr, fitted_arr


def batch_segment_gather(const real_t[:, ::1] values, *,
                         const unsigned char[:, ::1] mask,
                         const seg_t[:, ::1] segm,
                         const Py_ssize_t[::1] labels,
                         const Py_ssize_t[::1] bbox_iymin,
                         const Py_ssize_t[::1] bbox_iymax,
                         const Py_ssize_t[::1] bbox_ixmin,
                         const Py_ssize_t[::1] bbox_ixmax):
    """
    Pack the unmasked segment pixel values of many sources into one
    array.

    For each source, the values of the pixels within its segment
    bounding box that belong to the source segment and are unmasked
    are copied, in row-major order, into a packed array. A source
    with no such pixels contributes a single NaN.

    Parameters
    ----------
    values : 2D ndarray of float32 or float64 (C-contiguous)
        The array to gather from (e.g., the data, error, or background
        array).

    mask : 2D ndarray of uint8 (C-contiguous)
        A mask array where nonzero values indicate masked (excluded)
        pixels. Must have the same shape as ``values``. Bit 1 (value
        1) marks input-masked pixels and bit 2 (value 2) marks
        nonfinite data pixels folded into the mask by the caller.

    segm : 2D ndarray of int32 or intp (C-contiguous)
        The segmentation array where background pixels are zero and
        sources have positive integer labels. Must have the same shape
        as ``values``.

    labels : 1D ndarray of intp (C-contiguous)
        The source label for each source, with shape ``(n_sources,)``.

    bbox_iymin, bbox_iymax, bbox_ixmin, bbox_ixmax : 1D ndarray of intp
        The segment bounding box of each source, as C-contiguous
        arrays with shape ``(n_sources,)``. The maxima are exclusive
        (slice ``stop`` values).

    Returns
    -------
    packed : 1D ndarray of float64
        The packed pixel values of all sources.

    offsets : 1D ndarray of intp
        The start offset of each source in ``packed``, with shape
        ``(n_sources + 1,)``. The values of source ``i`` are
        ``packed[offsets[i]:offsets[i + 1]]``.

    counts : 1D ndarray of intp
        The number of unmasked segment pixels of each source, with
        shape ``(n_sources,)``. A source with a zero count occupies a
        single NaN in ``packed``.

    Raises
    ------
    ValueError
        If a per-source array does not have the same length as
        ``labels``, or if a 2D array does not have the same shape as
        ``values``.
    """
    cdef Py_ssize_t n_src = labels.shape[0]
    cdef Py_ssize_t ny_data = values.shape[0]
    cdef Py_ssize_t nx_data = values.shape[1]

    _check_length(bbox_iymin.shape[0], n_src, 'bbox_iymin')
    _check_length(bbox_iymax.shape[0], n_src, 'bbox_iymax')
    _check_length(bbox_ixmin.shape[0], n_src, 'bbox_ixmin')
    _check_length(bbox_ixmax.shape[0], n_src, 'bbox_ixmax')
    _check_shape(mask.shape[0], mask.shape[1], ny_data, nx_data,
                 'mask', 'values')
    _check_shape(segm.shape[0], segm.shape[1], ny_data, nx_data,
                 'segm', 'values')

    offsets_arr = np.zeros(n_src + 1, dtype=np.intp)
    counts_arr = np.zeros(n_src, dtype=np.intp)
    cdef Py_ssize_t[::1] offsets = offsets_arr
    cdef Py_ssize_t[::1] counts = counts_arr
    cdef Py_ssize_t i, ix, iy, y0, y1, x0, x1, lbl, n, pos

    # First pass: count the contributing pixels of each source
    with nogil:
        for i in range(n_src):
            lbl = labels[i]
            y0 = bbox_iymin[i]
            y1 = bbox_iymax[i]
            x0 = bbox_ixmin[i]
            x1 = bbox_ixmax[i]
            n = 0
            for iy in range(y0, y1):
                for ix in range(x0, x1):
                    if segm[iy, ix] == lbl and mask[iy, ix] == 0:
                        n += 1
            counts[i] = n
            offsets[i + 1] = offsets[i] + (n if n > 0 else 1)

    packed_arr = np.empty(offsets[n_src])
    cdef double[::1] packed = packed_arr

    # Second pass: copy the values
    with nogil:
        for i in range(n_src):
            lbl = labels[i]
            y0 = bbox_iymin[i]
            y1 = bbox_iymax[i]
            x0 = bbox_ixmin[i]
            x1 = bbox_ixmax[i]
            pos = offsets[i]
            if counts[i] == 0:
                packed[pos] = NAN
                continue
            for iy in range(y0, y1):
                for ix in range(x0, x1):
                    if segm[iy, ix] == lbl and mask[iy, ix] == 0:
                        packed[pos] = values[iy, ix]
                        pos += 1
    return packed_arr, offsets_arr, counts_arr


def batch_minmax_index(const real_t[:, ::1] values, *,
                       const unsigned char[:, ::1] mask,
                       const seg_t[:, ::1] segm,
                       const Py_ssize_t[::1] labels,
                       const Py_ssize_t[::1] bbox_iymin,
                       const Py_ssize_t[::1] bbox_iymax,
                       const Py_ssize_t[::1] bbox_ixmin,
                       const Py_ssize_t[::1] bbox_ixmax):
    """
    Find the positions of the minimum and maximum unmasked segment
    pixel values of many sources in one call.

    For each source, the unmasked pixels of its segment within its
    bounding box are scanned in row-major order and the cutout-frame
    ``(y, x)`` positions of the first minimum and the first maximum
    value are returned, matching the tie-breaking of ``numpy.argmin``
    and ``numpy.argmax``.

    Parameters
    ----------
    values : 2D ndarray of float32 or float64 (C-contiguous)
        The array to scan (e.g., the data array). Its unmasked segment
        values are assumed finite.

    mask : 2D ndarray of uint8 (C-contiguous)
        A mask array where nonzero values indicate masked (excluded)
        pixels. Must have the same shape as ``values``. Bit 1 (value
        1) marks input-masked pixels and bit 2 (value 2) marks
        nonfinite data pixels folded into the mask by the caller.

    segm : 2D ndarray of int32 or intp (C-contiguous)
        The segmentation array where background pixels are zero and
        sources have positive integer labels. Must have the same shape
        as ``values``.

    labels : 1D ndarray of intp (C-contiguous)
        The source label for each source, with shape ``(n_sources,)``.

    bbox_iymin, bbox_iymax, bbox_ixmin, bbox_ixmax : 1D ndarray of intp
        The segment bounding box of each source, as C-contiguous
        arrays with shape ``(n_sources,)``. The maxima are exclusive
        (slice ``stop`` values).

    Returns
    -------
    index : 2D ndarray of intp
        The cutout-frame positions with shape ``(n_sources, 4)`` and
        columns ``(y_min, x_min, y_max, x_max)`` of the first minimum
        and the first maximum value of each source. All four columns
        are -1 for a source with no unmasked segment pixels.

    Raises
    ------
    ValueError
        If a per-source array does not have the same length as
        ``labels``, or if a 2D array does not have the same shape as
        ``values``.
    """
    cdef Py_ssize_t n_src = labels.shape[0]
    cdef Py_ssize_t ny_data = values.shape[0]
    cdef Py_ssize_t nx_data = values.shape[1]

    _check_length(bbox_iymin.shape[0], n_src, 'bbox_iymin')
    _check_length(bbox_iymax.shape[0], n_src, 'bbox_iymax')
    _check_length(bbox_ixmin.shape[0], n_src, 'bbox_ixmin')
    _check_length(bbox_ixmax.shape[0], n_src, 'bbox_ixmax')
    _check_shape(mask.shape[0], mask.shape[1], ny_data, nx_data,
                 'mask', 'values')
    _check_shape(segm.shape[0], segm.shape[1], ny_data, nx_data,
                 'segm', 'values')

    index_arr = np.full((n_src, 4), -1, dtype=np.intp)
    cdef Py_ssize_t[:, ::1] index = index_arr
    cdef Py_ssize_t i, ix, iy, y0, y1, x0, x1, lbl
    cdef Py_ssize_t ymin_idx, xmin_idx, ymax_idx, xmax_idx
    cdef double v, vmin, vmax
    cdef bint found

    with nogil:
        for i in range(n_src):
            lbl = labels[i]
            y0 = bbox_iymin[i]
            y1 = bbox_iymax[i]
            x0 = bbox_ixmin[i]
            x1 = bbox_ixmax[i]
            found = False
            vmin = 0.0
            vmax = 0.0
            ymin_idx = xmin_idx = ymax_idx = xmax_idx = -1
            for iy in range(y0, y1):
                for ix in range(x0, x1):
                    if segm[iy, ix] != lbl or mask[iy, ix] != 0:
                        continue
                    v = values[iy, ix]
                    # Strict comparisons keep the first occurrence of
                    # a repeated extreme, as numpy.argmin/argmax do
                    if not found or v < vmin:
                        vmin = v
                        ymin_idx = iy - y0
                        xmin_idx = ix - x0
                    if not found or v > vmax:
                        vmax = v
                        ymax_idx = iy - y0
                        xmax_idx = ix - x0
                    found = True
            index[i, 0] = ymin_idx
            index[i, 1] = xmin_idx
            index[i, 2] = ymax_idx
            index[i, 3] = xmax_idx
    return index_arr


def batch_raw_moments(const real_t[:, ::1] convdata, *,
                      const unsigned char[:, ::1] mask,
                      const seg_t[:, ::1] segm,
                      const Py_ssize_t[::1] labels,
                      const Py_ssize_t[::1] bbox_iymin,
                      const Py_ssize_t[::1] bbox_iymax,
                      const Py_ssize_t[::1] bbox_ixmin,
                      const Py_ssize_t[::1] bbox_ixmax):
    """
    Compute the raw spatial moments for many sources in one call.

    The moments are computed up to 3rd order along each axis over the
    segment bounding box of each source, using coordinates relative
    to the bounding-box origin (i.e., the cutout frame). Pixels
    outside the source segment, input-masked pixels, nonfinite
    values, and negative values contribute zero.

    Parameters
    ----------
    convdata : 2D ndarray of float32 or float64 (C-contiguous)
        The convolved data array (or the data array itself if no
        convolved data was input).

    mask : 2D ndarray of uint8 (C-contiguous)
        A mask array where bit 1 (value 1) marks input-masked pixels
        and bit 2 (value 2) marks nonfinite data pixels folded into
        the mask by the caller. Only bit 1 excludes a pixel here.
        Nonfinite convolved values are excluded by their own test.
        Must have the same shape as ``convdata``.

    segm : 2D ndarray of int32 or intp (C-contiguous)
        The segmentation array where background pixels are zero and
        sources have positive integer labels. Must have the same
        shape as ``convdata``.

    labels : 1D ndarray of intp (C-contiguous)
        The source label for each source, with shape
        ``(n_sources,)``.

    bbox_iymin, bbox_iymax, bbox_ixmin, bbox_ixmax : 1D ndarray of intp
        The segment bounding box of each source, as C-contiguous
        arrays with shape ``(n_sources,)``. The maxima are exclusive
        (slice ``stop`` values).

    Returns
    -------
    result : 3D `~numpy.ndarray`
        The raw moments with shape ``(n_sources, 4, 4)``. The element
        ``[i, p, q]`` is the sum of ``v * cy**p * cx**q`` over the
        included pixels of source ``i``, where ``v`` is the convolved
        data value and ``(cx, cy)`` are the cutout-frame pixel
        coordinates.

    Raises
    ------
    ValueError
        If a per-source array does not have the same length as
        ``labels``, or if a 2D array does not have the same shape as
        ``convdata``.
    """
    cdef Py_ssize_t n_src = labels.shape[0]
    cdef Py_ssize_t ny_data = convdata.shape[0]
    cdef Py_ssize_t nx_data = convdata.shape[1]

    _check_length(bbox_iymin.shape[0], n_src, 'bbox_iymin')
    _check_length(bbox_iymax.shape[0], n_src, 'bbox_iymax')
    _check_length(bbox_ixmin.shape[0], n_src, 'bbox_ixmin')
    _check_length(bbox_ixmax.shape[0], n_src, 'bbox_ixmax')
    _check_shape(mask.shape[0], mask.shape[1], ny_data, nx_data,
                 'mask', 'convdata')
    _check_shape(segm.shape[0], segm.shape[1], ny_data, nx_data,
                 'segm', 'convdata')

    result_arr = np.zeros((n_src, 4, 4))
    cdef double[:, :, ::1] result = result_arr
    cdef Py_ssize_t i, ix, iy, p, q, y0, y1, x0, x1, lbl
    cdef double v, cx, cy
    cdef double xpow[4]
    cdef double ypow[4]

    with nogil:
        for i in range(n_src):
            lbl = labels[i]
            y0 = bbox_iymin[i]
            y1 = bbox_iymax[i]
            x0 = bbox_ixmin[i]
            x1 = bbox_ixmax[i]
            for iy in range(y0, y1):
                cy = <double>(iy - y0)
                ypow[0] = 1.0
                ypow[1] = cy
                ypow[2] = cy * cy
                ypow[3] = cy * cy * cy
                for ix in range(x0, x1):
                    if segm[iy, ix] != lbl:
                        continue
                    if mask[iy, ix] & 1:
                        continue
                    v = convdata[iy, ix]
                    if not isfinite(v) or v < 0.0:
                        continue
                    cx = <double>(ix - x0)
                    xpow[0] = 1.0
                    xpow[1] = cx
                    xpow[2] = cx * cx
                    xpow[3] = cx * cx * cx
                    for p in range(4):
                        for q in range(4):
                            result[i, p, q] += (v * ypow[p]
                                                * xpow[q])
    return result_arr


def batch_central_moments(const real_t[:, ::1] convdata, *,
                          const unsigned char[:, ::1] mask,
                          const seg_t[:, ::1] segm,
                          const Py_ssize_t[::1] labels,
                          const Py_ssize_t[::1] bbox_iymin,
                          const Py_ssize_t[::1] bbox_iymax,
                          const Py_ssize_t[::1] bbox_ixmin,
                          const Py_ssize_t[::1] bbox_ixmax,
                          const double[::1] xcen,
                          const double[::1] ycen):
    """
    Compute the central spatial moments for many sources in one call.

    These are the translation-invariant moments up to 3rd order along
    each axis, i.e., the raw moments of ``batch_raw_moments`` computed
    with coordinates measured from the given cutout-frame centroid.
    The pixel-inclusion rules are identical to those of
    ``batch_raw_moments``.

    Parameters
    ----------
    convdata : 2D ndarray of float32 or float64 (C-contiguous)
        The convolved data array (or the data array itself if no
        convolved data was input).

    mask : 2D ndarray of uint8 (C-contiguous)
        A mask array where bit 1 (value 1) marks input-masked pixels
        and bit 2 (value 2) marks nonfinite data pixels folded into
        the mask by the caller. Only bit 1 excludes a pixel here.
        Nonfinite convolved values are excluded by their own test.
        Must have the same shape as ``convdata``.

    segm : 2D ndarray of int32 or intp (C-contiguous)
        The segmentation array where background pixels are zero and
        sources have positive integer labels. Must have the same
        shape as ``convdata``.

    labels : 1D ndarray of intp (C-contiguous)
        The source label for each source, with shape
        ``(n_sources,)``.

    bbox_iymin, bbox_iymax, bbox_ixmin, bbox_ixmax : 1D ndarray of intp
        The segment bounding box of each source, as C-contiguous
        arrays with shape ``(n_sources,)``. The maxima are exclusive
        (slice ``stop`` values).

    xcen, ycen : 1D ndarray of float64 (C-contiguous)
        The cutout-frame centroid of each source, with shape
        ``(n_sources,)``.

    Returns
    -------
    result : 3D `~numpy.ndarray`
        The central moments with shape ``(n_sources, 4, 4)``. The
        element ``[i, p, q]`` is the sum of ``v * dy**p * dx**q``
        over the included pixels of source ``i``, where ``v`` is the
        convolved data value and ``(dx, dy)`` are the cutout-frame
        pixel coordinates relative to the source centroid. If a
        source centroid is not finite, every element except
        ``[i, 0, 0]``, which is the plain sum of the included values,
        is NaN.

    Raises
    ------
    ValueError
        If a per-source array does not have the same length as
        ``labels``, or if a 2D array does not have the same shape as
        ``convdata``.
    """
    cdef Py_ssize_t n_src = labels.shape[0]
    cdef Py_ssize_t ny_data = convdata.shape[0]
    cdef Py_ssize_t nx_data = convdata.shape[1]

    _check_length(bbox_iymin.shape[0], n_src, 'bbox_iymin')
    _check_length(bbox_iymax.shape[0], n_src, 'bbox_iymax')
    _check_length(bbox_ixmin.shape[0], n_src, 'bbox_ixmin')
    _check_length(bbox_ixmax.shape[0], n_src, 'bbox_ixmax')
    _check_length(xcen.shape[0], n_src, 'xcen')
    _check_length(ycen.shape[0], n_src, 'ycen')
    _check_shape(mask.shape[0], mask.shape[1], ny_data, nx_data,
                 'mask', 'convdata')
    _check_shape(segm.shape[0], segm.shape[1], ny_data, nx_data,
                 'segm', 'convdata')

    result_arr = np.zeros((n_src, 4, 4))
    cdef double[:, :, ::1] result = result_arr
    cdef Py_ssize_t i, ix, iy, p, q, y0, y1, x0, x1, lbl
    cdef double v, cx, cy
    cdef double xpow[4]
    cdef double ypow[4]

    with nogil:
        for i in range(n_src):
            lbl = labels[i]
            y0 = bbox_iymin[i]
            y1 = bbox_iymax[i]
            x0 = bbox_ixmin[i]
            x1 = bbox_ixmax[i]
            for iy in range(y0, y1):
                cy = <double>(iy - y0) - ycen[i]
                ypow[0] = 1.0
                ypow[1] = cy
                ypow[2] = cy * cy
                ypow[3] = cy * cy * cy
                for ix in range(x0, x1):
                    if segm[iy, ix] != lbl:
                        continue
                    if mask[iy, ix] & 1:
                        continue
                    v = convdata[iy, ix]
                    if not isfinite(v) or v < 0.0:
                        continue
                    cx = <double>(ix - x0) - xcen[i]
                    xpow[0] = 1.0
                    xpow[1] = cx
                    xpow[2] = cx * cx
                    xpow[3] = cx * cx * cx
                    for p in range(4):
                        for q in range(4):
                            result[i, p, q] += (v * ypow[p]
                                                * xpow[q])

            if not (isfinite(xcen[i]) and isfinite(ycen[i])):
                # A nonfinite centroid poisons every coordinate
                # power, so all elements except [0, 0] (the plain
                # flux sum) are NaN. The sums above are NaN only where
                # a source has at least one included pixel, so set
                # them explicitly.
                for p in range(4):
                    for q in range(4):
                        if p != 0 or q != 0:
                            result[i, p, q] = NAN
    return result_arr


def batch_moment_err(const real_t[:, ::1] error, *,
                     const real_t[:, ::1] convdata,
                     const unsigned char[:, ::1] mask,
                     const seg_t[:, ::1] segm,
                     const Py_ssize_t[::1] labels,
                     const Py_ssize_t[::1] bbox_iymin,
                     const Py_ssize_t[::1] bbox_iymax,
                     const Py_ssize_t[::1] bbox_ixmin,
                     const Py_ssize_t[::1] bbox_ixmax,
                     const double[::1] xcen,
                     const double[::1] ycen):
    """
    Compute the raw centroid error sums for many sources in one call.

    These are the unnormalized sums that the isophotal centroid error
    covariance is built from. A pixel contributes its error variance
    only if it is inside the source segment, is unmasked (neither
    input-masked nor nonfinite data), and contributes nonzero flux
    weight to the moments (a finite, strictly positive convolved
    value). Every other pixel contributes zero error variance.

    Parameters
    ----------
    error : 2D ndarray of float32 or float64 (C-contiguous)
        The pixel-wise 1-sigma errors. Must have the same shape as
        ``convdata``.

    convdata : 2D ndarray of float32 or float64 (C-contiguous)
        The convolved data array (or the data array itself if no
        convolved data was input).

    mask : 2D ndarray of uint8 (C-contiguous)
        A mask array where bit 1 (value 1) marks input-masked pixels
        and bit 2 (value 2) marks nonfinite data pixels folded into
        the mask by the caller. Any nonzero value excludes the pixel.
        Must have the same shape as ``convdata``.

    segm : 2D ndarray of int32 or intp (C-contiguous)
        The segmentation array where background pixels are zero and
        sources have positive integer labels. Must have the same
        shape as ``convdata``.

    labels : 1D ndarray of intp (C-contiguous)
        The source label for each source, with shape
        ``(n_sources,)``.

    bbox_iymin, bbox_iymax, bbox_ixmin, bbox_ixmax : 1D ndarray of intp
        The segment bounding box of each source, as C-contiguous
        arrays with shape ``(n_sources,)``. The maxima are exclusive
        (slice ``stop`` values).

    xcen, ycen : 1D ndarray of float64 (C-contiguous)
        The cutout-frame centroid of each source, with shape
        ``(n_sources,)``.

    Returns
    -------
    result : 2D `~numpy.ndarray`
        The raw error sums with shape ``(n_sources, 4)`` and columns
        ``(sum_e2, sum_e2_dx2, sum_e2_dy2, sum_e2_dxdy)``, where
        ``e2`` is the pixel error variance and ``(dx, dy)`` are the
        cutout-frame pixel coordinates relative to the source
        centroid.

    Raises
    ------
    ValueError
        If a per-source array does not have the same length as
        ``labels``, or if a 2D array does not have the same shape as
        ``error``.
    """
    cdef Py_ssize_t n_src = labels.shape[0]
    cdef Py_ssize_t ny_data = error.shape[0]
    cdef Py_ssize_t nx_data = error.shape[1]

    _check_length(bbox_iymin.shape[0], n_src, 'bbox_iymin')
    _check_length(bbox_iymax.shape[0], n_src, 'bbox_iymax')
    _check_length(bbox_ixmin.shape[0], n_src, 'bbox_ixmin')
    _check_length(bbox_ixmax.shape[0], n_src, 'bbox_ixmax')
    _check_length(xcen.shape[0], n_src, 'xcen')
    _check_length(ycen.shape[0], n_src, 'ycen')
    _check_shape(convdata.shape[0], convdata.shape[1], ny_data,
                 nx_data, 'convdata', 'error')
    _check_shape(mask.shape[0], mask.shape[1], ny_data, nx_data,
                 'mask', 'error')
    _check_shape(segm.shape[0], segm.shape[1], ny_data, nx_data,
                 'segm', 'error')

    result_arr = np.zeros((n_src, 4))
    cdef double[:, ::1] result = result_arr
    cdef Py_ssize_t i, ix, iy, y0, y1, x0, x1, lbl
    cdef double v, e, e2, dx, dy

    with nogil:
        for i in range(n_src):
            lbl = labels[i]
            y0 = bbox_iymin[i]
            y1 = bbox_iymax[i]
            x0 = bbox_ixmin[i]
            x1 = bbox_ixmax[i]
            for iy in range(y0, y1):
                dy = <double>(iy - y0) - ycen[i]
                for ix in range(x0, x1):
                    if segm[iy, ix] != lbl:
                        continue
                    if mask[iy, ix] != 0:
                        continue
                    v = convdata[iy, ix]
                    if not isfinite(v) or v <= 0.0:
                        continue
                    dx = <double>(ix - x0) - xcen[i]
                    e = error[iy, ix]
                    e2 = e * e
                    result[i, 0] += e2
                    result[i, 1] += e2 * dx * dx
                    result[i, 2] += e2 * dy * dy
                    result[i, 3] += e2 * dx * dy
    return result_arr


cdef inline void _swap_doubles(double *a, Py_ssize_t i,
                               Py_ssize_t j) noexcept nogil:
    cdef double tmp = a[i]
    a[i] = a[j]
    a[j] = tmp


cdef double _select_kth(double *a, Py_ssize_t n,
                        Py_ssize_t k) noexcept nogil:
    """
    Return the k-th smallest value (0-based) of ``a[0:n]`` by
    selection.

    The array is partially reordered in place so that on return
    every value in ``a[0:k]`` is <= ``a[k]`` and every value in
    ``a[k+1:n]`` is >= ``a[k]``.

    This is quickselect with a median-of-three pivot and a three-way
    partition: each round moves the values below the pivot to the
    front of the current window and the values equal to the pivot
    behind them, then keeps only the part that holds rank ``k``, so
    the expected cost is linear in ``n`` and repeated values do not
    degrade it. The partition passes swap unconditionally and advance
    their store index by the comparison result, so they contain no
    data-dependent branch, which matters for the unordered pixel
    values these windows hold.

    Parameters
    ----------
    a : double *
        The values, as ``a[0:n]``. Reordered on return.

    n : Py_ssize_t
        The number of values.

    k : Py_ssize_t
        The rank to select, with ``0 <= k < n``.
    """
    cdef Py_ssize_t lo = 0, hi = n - 1, i, j, mid, n_below, n_equal
    cdef double pivot, x

    while lo < hi:
        # Median-of-three pivot, moved to a[hi] for the partition
        mid = lo + (hi - lo) // 2
        if a[mid] < a[lo]:
            _swap_doubles(a, mid, lo)
        if a[hi] < a[lo]:
            _swap_doubles(a, hi, lo)
        if a[hi] < a[mid]:
            _swap_doubles(a, hi, mid)
        _swap_doubles(a, mid, hi)
        pivot = a[hi]

        # Move the values below the pivot to a[lo:i]
        i = lo
        for j in range(lo, hi):
            x = a[j]
            a[j] = a[i]
            a[i] = x
            i += x < pivot
        n_below = i - lo
        if k < lo + n_below:
            hi = lo + n_below - 1
            continue

        # Move the values equal to the pivot to a[i:i+n_equal]. The
        # pivot itself is counted from a[hi].
        lo = i
        for j in range(lo, hi):
            x = a[j]
            a[j] = a[i]
            a[i] = x
            i += x <= pivot
        _swap_doubles(a, i, hi)
        n_equal = i - lo + 1
        if k < lo + n_equal:
            return pivot
        lo = lo + n_equal

    return a[lo]


cdef double _median_select(double *a, Py_ssize_t n) noexcept nogil:
    """
    Return the median of ``a[0:n]`` by selection, reordering ``a``.

    For an even count the median is the mean of the two middle
    values, as for `numpy.median`.

    Parameters
    ----------
    a : double *
        The values, as ``a[0:n]``, with ``n >= 1``. Reordered on
        return.

    n : Py_ssize_t
        The number of values.
    """
    cdef Py_ssize_t k = n // 2, i
    cdef double upper, lower

    upper = _select_kth(a, n, k)
    if n % 2 == 1:
        return upper

    # The lower middle value is the largest of the values below rank
    # k, which the selection left in a[0:k]
    lower = a[0]
    for i in range(1, k):
        if a[i] > lower:
            lower = a[i]
    return 0.5 * (lower + upper)


cdef inline void _local_background_bbox(Py_ssize_t iymin, Py_ssize_t iymax,
                                        Py_ssize_t ixmin, Py_ssize_t ixmax,
                                        Py_ssize_t width, double scale,
                                        Py_ssize_t nx_data,
                                        Py_ssize_t ny_data,
                                        Py_ssize_t *y0, Py_ssize_t *y1,
                                        Py_ssize_t *x0,
                                        Py_ssize_t *x1) noexcept nogil:
    """
    Compute the image-clipped bounding box of the local background
    annulus of one source.

    The annulus is the rectangular annulus centered on the segment
    bounding box, with an inner rectangle ``scale`` times the bounding
    box size and an outer rectangle ``width`` pixels larger on every
    side. The bounding box follows the pixel-index arithmetic of
    `~photutils.aperture.BoundingBox.from_float` (upper bounds
    exclusive), clipped to the image.

    Parameters
    ----------
    iymin, iymax, ixmin, ixmax : Py_ssize_t
        The segment bounding box (maxima exclusive).

    width : Py_ssize_t
        The annulus width in pixels.

    scale : double
        The inner rectangle size relative to the segment bounding box.

    nx_data, ny_data : Py_ssize_t
        The image shape.

    y0, y1, x0, x1 : Py_ssize_t *
        Output. The clipped annulus bounding box (maxima exclusive).
    """
    cdef double xpos = 0.5 * (ixmin + ixmax - 1)
    cdef double ypos = 0.5 * (iymin + iymax - 1)
    cdef double half_w_out = 0.5 * ((ixmax - ixmin) * scale + 2 * width)
    cdef double half_h_out = 0.5 * ((iymax - iymin) * scale + 2 * width)

    x0[0] = <Py_ssize_t>floor(xpos - half_w_out + 0.5)
    x1[0] = <Py_ssize_t>ceil(xpos + half_w_out + 0.5)
    y0[0] = <Py_ssize_t>floor(ypos - half_h_out + 0.5)
    y1[0] = <Py_ssize_t>ceil(ypos + half_h_out + 0.5)
    if x0[0] < 0:
        x0[0] = 0
    if y0[0] < 0:
        y0[0] = 0
    if x1[0] > nx_data:
        x1[0] = nx_data
    if y1[0] > ny_data:
        y1[0] = ny_data


cdef double _local_background_source(const real_t *data,
                                     const unsigned char *mask,
                                     const seg_t *segm,
                                     Py_ssize_t nx_data, Py_ssize_t ny_data,
                                     Py_ssize_t iymin, Py_ssize_t iymax,
                                     Py_ssize_t ixmin, Py_ssize_t ixmax,
                                     Py_ssize_t width, double scale,
                                     double sigma, Py_ssize_t maxiters,
                                     Py_ssize_t min_pixels, double *values,
                                     double *kept, double *work,
                                     Py_ssize_t *n_usable) noexcept nogil:
    """
    Compute the local background of one source.

    The usable pixels are the pixels whose centers lie within the local
    background annulus (see ``_local_background_bbox``), excluding
    masked pixels and pixels within any source segment. Their values
    are sigma-clipped about the median with the standard deviation as
    the scale, following `astropy.stats.SigmaClip`. Each iteration
    computes the bounds ``median +/- sigma * std`` of the values kept
    so far and drops the values outside them, until an iteration drops
    nothing or ``maxiters`` iterations have run. The survivors are the
    usable values within the bounds of the final iteration, as for the
    astropy C implementation and its masked output. A value dropped in
    an earlier iteration is therefore included again when the final
    bounds admit it, which happens when the median moves by more than
    the standard deviation shrinks (typically for integer-valued data).
    An iteration that drops every value ends the clipping with its
    bounds as the final bounds, in the same way as when it is the last
    allowed iteration. The SExtractor background mode of the survivors
    is returned (see `~photutils.background.SExtractorBackground`).

    Parameters
    ----------
    data : const real_t *
        The C-contiguous image data.

    mask : const unsigned char *
        The image mask plane, nonzero for masked pixels.

    segm : const seg_t *
        The segmentation image.

    nx_data, ny_data : Py_ssize_t
        The image shape.

    iymin, iymax, ixmin, ixmax : Py_ssize_t
        The segment bounding box (maxima exclusive).

    width : Py_ssize_t
        The annulus width in pixels.

    scale : double
        The inner rectangle size relative to the segment bounding box.

    sigma : double
        The clipping limit in units of the standard deviation.

    maxiters : Py_ssize_t
        The maximum number of clipping iterations (at least 1).

    min_pixels : Py_ssize_t
        The minimum number of usable pixels. Zero is returned for
        fewer pixels.

    values, kept, work : double *
        Scratch buffers of at least the annulus bounding-box area, for
        the usable values, the values kept by the clipping, and the
        median selection.

    n_usable : Py_ssize_t *
        Output for the number of usable annulus pixels.

    Returns
    -------
    result : double
        The local background value. Zero is returned for fewer than
        ``min_pixels`` usable pixels. NaN is returned for no usable
        pixels, or when no usable value lies within the final bounds.
        The latter needs an iteration that drops every value, and so
        a ``sigma`` below 1, because the two middle values always lie
        within one standard deviation of the median.
    """
    cdef double xpos = 0.5 * (ixmin + ixmax - 1)
    cdef double ypos = 0.5 * (iymin + iymax - 1)
    cdef double half_w_in = 0.5 * ((ixmax - ixmin) * scale)
    cdef double half_h_in = 0.5 * ((iymax - iymin) * scale)
    cdef double half_w_out = 0.5 * ((ixmax - ixmin) * scale + 2 * width)
    cdef double half_h_out = 0.5 * ((iymax - iymin) * scale + 2 * width)
    cdef Py_ssize_t y0, y1, x0, x1, ix, iy, pos, i, j, n, n_kept
    cdef Py_ssize_t iteration, nchanged
    cdef double dx, dy, v, total, center, mean, delta, ss, std, lower
    cdef double upper, lo_tight, hi_tight, median, result

    _local_background_bbox(iymin, iymax, ixmin, ixmax, width, scale,
                           nx_data, ny_data, &y0, &y1, &x0, &x1)

    # Gather the usable annulus pixel values in row-major order,
    # accumulating their sum. A pixel center is inside a rectangle when
    # it is strictly within both half-extents, as for the 'center'
    # aperture mask method.
    n = 0
    total = 0.0
    for iy in range(y0, y1):
        dy = fabs(iy - ypos)
        if dy >= half_h_out:
            continue
        for ix in range(x0, x1):
            dx = fabs(ix - xpos)
            if dx >= half_w_out:
                continue
            if dx < half_w_in and dy < half_h_in:
                continue
            pos = iy * nx_data + ix
            if mask[pos] != 0 or segm[pos] != 0:
                continue
            v = data[pos]
            values[n] = v
            total += v
            n += 1

    n_usable[0] = n
    if n < min_pixels:
        return 0.0
    if n == 0:
        return NAN

    # Sigma clip. Each iteration centers on the median of the kept
    # values and drops the values outside center +/- sigma * std,
    # keeping the survivors in their pixel order (and summing them for
    # the next iteration's mean), until no value is dropped or maxiters
    # is reached. The median is selected from a copy, so that the sums
    # run in pixel order. The tightest bounds of all iterations are
    # tracked to detect whether the final bounds widened.
    for i in range(n):
        kept[i] = values[i]
    n_kept = n
    nchanged = 1
    iteration = 0
    lo_tight = -INFINITY
    hi_tight = INFINITY
    while nchanged != 0 and iteration < maxiters:
        iteration += 1
        for i in range(n_kept):
            work[i] = kept[i]
        center = _median_select(work, n_kept)

        mean = total / n_kept
        ss = 0.0
        for i in range(n_kept):
            delta = kept[i] - mean
            ss += delta * delta
        std = sqrt(ss / n_kept)

        lower = center - std * sigma
        upper = center + std * sigma
        lo_tight = fmax(lo_tight, lower)
        hi_tight = fmin(hi_tight, upper)
        j = 0
        total = 0.0
        for i in range(n_kept):
            v = kept[i]
            if not (v < lower) and not (v > upper):
                kept[j] = v
                total += v
                j += 1
        nchanged = n_kept - j
        n_kept = j
        if n_kept == 0:
            # Every value was dropped, so the empty set has no bounds
            # of its own and the bounds of this iteration are final.
            break

    if nchanged == 0 and lower == lo_tight and upper == hi_tight:
        # The last iteration dropped nothing and its bounds are the
        # tightest of all iterations, so the values within them are
        # exactly the kept values, whose statistics were just computed.
        median = center
    else:
        # Either the clipping stopped with values still being dropped
        # (at maxiters or with every value dropped), or the final bounds
        # are wider on a side than an earlier iteration's, so the values
        # within the final bounds are gathered again from all of the
        # usable values.
        j = 0
        total = 0.0
        for i in range(n):
            v = values[i]
            if not (v < lower) and not (v > upper):
                kept[j] = v
                total += v
                j += 1
        n_kept = j
        if n_kept == 0:
            return NAN
        for i in range(n_kept):
            work[i] = kept[i]
        median = _median_select(work, n_kept)
        mean = total / n_kept
        ss = 0.0
        for i in range(n_kept):
            delta = kept[i] - mean
            ss += delta * delta
        std = sqrt(ss / n_kept)

    # SExtractor background mode of the survivors: the mean for a zero
    # standard deviation, the median when the mean is offset from the
    # median by at least 0.3 standard deviations, and otherwise
    # 2.5 * median - 1.5 * mean
    result = (2.5 * median) - (1.5 * mean)
    if std == 0.0:
        result = mean
    elif fabs(mean - median) / std >= 0.3:
        result = median
    return result


def batch_local_background(const real_t[:, ::1] data, *,
                           const unsigned char[:, ::1] mask,
                           const seg_t[:, ::1] segm,
                           const Py_ssize_t[::1] bbox_iymin,
                           const Py_ssize_t[::1] bbox_iymax,
                           const Py_ssize_t[::1] bbox_ixmin,
                           const Py_ssize_t[::1] bbox_ixmax,
                           Py_ssize_t width, double scale, double sigma,
                           Py_ssize_t maxiters, Py_ssize_t min_pixels):
    """
    Compute the local background of many sources from rectangular
    annuli around their segment bounding boxes.

    For each source, the pixels whose centers lie within a
    rectangular annulus centered on the segment bounding box are
    gathered, excluding masked pixels and pixels within any source
    segment. The inner rectangle is ``scale`` times the bounding box
    size and the outer rectangle is ``width`` pixels larger on every
    side, matching a `~photutils.aperture.RectangularAnnulus` with the
    'center' mask method. The values are sigma-clipped about their
    median, following `astropy.stats.SigmaClip` with the standard
    deviation as the scale, and the SExtractor background mode of the
    surviving values (see `~photutils.background.SExtractorBackground`)
    is returned.

    The clipping follows the astropy C implementation (and the masked
    output of `astropy.stats.SigmaClip`): the surviving values are the
    values within the bounds of the final clipping iteration, so a
    value clipped in an earlier iteration is included again when the
    final bounds admit it. The median of each clipping iteration is
    found by selection rather than by sorting the values.

    Parameters
    ----------
    data : 2D ndarray of float32 or float64 (C-contiguous)
        The image data.

    mask : 2D ndarray of uint8 (C-contiguous)
        A mask array where nonzero values indicate masked (excluded)
        pixels. Must have the same shape as ``data``.

    segm : 2D ndarray of int32 or intp (C-contiguous)
        The segmentation array where background pixels are zero and
        sources have positive integer labels. Must have the same shape
        as ``data``. Every nonzero pixel is excluded.

    bbox_iymin, bbox_iymax, bbox_ixmin, bbox_ixmax : 1D ndarray of intp
        The segment bounding box of each source, as C-contiguous
        arrays with shape ``(n_sources,)``. The maxima are exclusive
        (slice ``stop`` values).

    width : int
        The annulus width in pixels.

    scale : float
        The inner rectangle size relative to the segment bounding box.

    sigma : float
        The clipping limit in units of the standard deviation.

    maxiters : int
        The maximum number of clipping iterations. Must be at least 1.

    min_pixels : int
        The minimum number of usable annulus pixels. Sources with
        fewer pixels have a zero local background.

    Returns
    -------
    result : 1D ndarray of float64
        The local background of each source, with shape
        ``(n_sources,)``. A source with fewer than ``min_pixels``
        usable annulus pixels has a zero local background. A source
        with no usable annulus pixels (when ``min_pixels`` is 0), or
        with no usable value within the final clipping bounds
        (possible only for ``sigma`` below 1), has a NaN local
        background.

    n_pixels : 1D ndarray of intp
        The number of usable annulus pixels of each source, with shape
        ``(n_sources,)``.

    Raises
    ------
    ValueError
        If a per-source array does not have the same length as
        ``bbox_iymin``, if a 2D array does not have the same shape as
        ``data``, or if ``maxiters`` is less than 1.
    """
    cdef Py_ssize_t n_src = bbox_iymin.shape[0]
    cdef Py_ssize_t ny_data = data.shape[0]
    cdef Py_ssize_t nx_data = data.shape[1]

    for name, arr in (('bbox_iymax', bbox_iymax), ('bbox_ixmin', bbox_ixmin),
                      ('bbox_ixmax', bbox_ixmax)):
        if arr.shape[0] != n_src:
            msg = f'{name} must have the same length as bbox_iymin'
            raise ValueError(msg)
    _check_shape(mask.shape[0], mask.shape[1], ny_data, nx_data,
                 'mask', 'data')
    _check_shape(segm.shape[0], segm.shape[1], ny_data, nx_data,
                 'segm', 'data')
    if maxiters < 1:
        msg = 'maxiters must be at least 1'
        raise ValueError(msg)

    result_arr = np.empty(n_src, dtype=np.float64)
    n_pixels_arr = np.empty(n_src, dtype=np.intp)
    cdef double[::1] result = result_arr
    cdef Py_ssize_t[::1] n_pixels = n_pixels_arr
    if n_src == 0:
        return result_arr, n_pixels_arr

    # Scratch buffers sized to an upper bound on the annulus bounding
    # box area, capped at the image area. An outer rectangle side is
    # scale times the segment bounding box side plus the annulus width
    # on each side, and rounding its edges outward to pixel indices
    # adds less than one pixel on each side (see
    # ``_local_background_bbox``).
    cdef Py_ssize_t max_h = np.max(np.subtract(bbox_iymax, bbox_iymin))
    cdef Py_ssize_t max_w = np.max(np.subtract(bbox_ixmax, bbox_ixmin))
    cdef Py_ssize_t max_area = ((<Py_ssize_t>(max_h * scale) + 2 * width + 2)
                                * (<Py_ssize_t>(max_w * scale) + 2 * width
                                   + 2))
    if max_area > ny_data * nx_data:
        max_area = ny_data * nx_data
    cdef Py_ssize_t i
    values_arr = np.empty(max_area, dtype=np.float64)
    kept_arr = np.empty(max_area, dtype=np.float64)
    work_arr = np.empty(max_area, dtype=np.float64)
    cdef double[::1] values = values_arr
    cdef double[::1] kept = kept_arr
    cdef double[::1] work = work_arr

    with nogil:
        for i in range(n_src):
            result[i] = _local_background_source(
                &data[0, 0], &mask[0, 0], &segm[0, 0], nx_data, ny_data,
                bbox_iymin[i], bbox_iymax[i], bbox_ixmin[i], bbox_ixmax[i],
                width, scale, sigma, maxiters, min_pixels, &values[0],
                &kept[0], &work[0], &n_pixels[i])
    return result_arr, n_pixels_arr
