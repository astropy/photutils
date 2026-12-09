# Licensed under a 3-clause BSD style license - see LICENSE.rst
# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
# cython: freethreading_compatible=True
"""
The per-shape code of the batch aperture photometry driver.

``batch_aperture_sums`` processes each source in two phases. A fill
function from this module writes the overlap fractions of a block of
the source's pixels into a buffer, and a shape-independent loop in the
driver then applies the mask, segmentation, and accumulation steps to
the buffer. This module also sets up the aperture shape parameters for
the driver.

All per-shape code of the driver lives here, in its own extension
module, so that it never shares a C function with the driver's
per-pixel accumulation loop. That loop has many live values and is
short of registers, and when the shape code was inline in it, any
change to one shape (including adding a new one) changed the
compiler's register allocation and branch layout for the whole loop,
which made unrelated shapes slower. The driver reaches the fill
functions through a function pointer, which the compiler cannot
inline, so adding a shape here does not change the driver's per-pixel
loop. The driver keeps the ``_ShapeSpec`` struct on its stack, so a
shape that needs a new struct field still changes the driver's stack
frame slightly.

Each fill function calls its pixel-overlap helper from
``_batch_overlap.pxd`` at a single site, so the helper is inlined into
the fill function's loop.

The fill functions run without the GIL and use no global mutable
state, so they are safe to call from multiple threads, including on
free-threaded Python builds.
"""

import numpy as np

from photutils.aperture._batch_overlap cimport (
    _CIRCLE, _CIRCULAR_ANNULUS, _ELLIPSE, _ELLIPTICAL_ANNULUS, _PILL,
    _PILL_ANNULUS, _POLYGON, _RECTANGLE, _RECTANGULAR_ANNULUS,
    _circle_pixel_frac, _circular_annulus_pixel_frac, _ellipse_pixel_frac,
    _elliptical_annulus_pixel_frac, _pill_annulus_pixel_frac, _pill_pixel_frac,
    _polygon_pixel_frac, _rect_pixel_frac, _rectangular_annulus_pixel_frac)
from photutils.geometry._pill_overlap cimport pill_annulus_params
from photutils.geometry._polygon_overlap cimport (convex_edge_normals,
                                                  polygon_work_partition,
                                                  polygon_work_size)
from photutils.geometry.rectangle_overlap cimport rect_vertices

__all__ = []


cdef extern from "math.h" nogil:
    double sin(double x)
    double cos(double x)
    double fabs(double x)


cdef int check_n_params(int shape_code,
                        const double[::1] params) except -1:
    """
    Check the number of aperture shape parameters.

    Both batch drivers call this function before they read the
    parameters. The polygon is not checked here, because its number of
    parameters depends on its number of vertices, and an unknown shape
    code is not checked either. The parameter setup of each driver
    validates both.

    Parameters
    ----------
    shape_code : int
        The aperture shape code.

    params : const double[::1]
        The aperture shape parameters.

    Returns
    -------
    result : int
        Zero. A `ValueError` is raised if ``params`` does not have the
        number of values of the shape.
    """
    cdef Py_ssize_t n_params
    if shape_code == _CIRCLE:
        n_params = 1
    elif shape_code == _CIRCULAR_ANNULUS:
        n_params = 2
    elif shape_code in (_ELLIPSE, _RECTANGLE, _PILL):
        n_params = 3
    elif shape_code == _PILL_ANNULUS:
        n_params = 4
    elif shape_code in (_ELLIPTICAL_ANNULUS, _RECTANGULAR_ANNULUS):
        n_params = 5
    else:
        return 0

    if params.shape[0] != n_params:
        msg = (f'shape_code {shape_code} params must have {n_params} '
               f'values, got {params.shape[0]}')
        raise ValueError(msg)
    return 0


cdef object init_shape_spec(_ShapeSpec *sp, _ShapeScratch *scratch,
                            int shape_code, const double[::1] params,
                            int use_exact, int subpixels):
    """
    Set up the aperture shape parameters of one ``batch_aperture_sums``
    call.

    Parameters
    ----------
    sp : _ShapeSpec *
        Output. The shape parameters and scratch buffer pointers. The
        parameters a shape does not use are zero, except
        ``cos_theta``, which is one.

    scratch : _ShapeScratch *
        The fixed-size scratch buffers, which must outlive ``sp``.

    shape_code : int
        The aperture shape code.

    params : const double[::1]
        The aperture shape parameters (see ``batch_aperture_sums``),
        or `None` if the caller sets the per-source circle or ellipse
        parameters itself, in which case the shape code, overlap
        method, and buffer pointers are set and the shape parameters
        keep their default values.

    use_exact : int
        Whether to compute exact overlap fractions (1) or use subpixel
        sampling (0).

    subpixels : int
        The number of subpixels in each dimension when ``use_exact`` is
        0.

    Returns
    -------
    poly_work : 1D `~numpy.ndarray` or `None`
        The polygon working buffer, which ``sp`` points into, or `None`
        for the other shapes. The caller must keep it alive while
        ``sp`` is in use. A `ValueError` is raised if the shape code
        is invalid or ``params`` has the wrong number of values for
        the shape.
    """
    cdef double theta
    cdef int n_poly, poly_buf_size
    cdef Py_ssize_t pk
    cdef double[::1] work
    poly_work = None

    # A shape code without a fill function would otherwise reach the
    # driver's per-pixel loop.
    if get_fill_func(shape_code) is NULL:
        msg = f'Invalid shape_code: {shape_code}'
        raise ValueError(msg)

    sp.shape_code = shape_code
    sp.use_exact = use_exact
    sp.subpixels = subpixels
    sp.r_in = 0.0
    sp.r_out = 0.0
    sp.rx_in = 0.0
    sp.ry_in = 0.0
    sp.rx_out = 0.0
    sp.ry_out = 0.0
    sp.cos_theta = 1.0
    sp.sin_theta = 0.0
    sp.half_width_in = 0.0
    sp.half_height_in = 0.0
    sp.half_width_out = 0.0
    sp.half_height_out = 0.0
    sp.bbox_dx_in = 0.0
    sp.bbox_dy_in = 0.0
    sp.bbox_dx_out = 0.0
    sp.bbox_dy_out = 0.0
    sp.half_straight = 0.0
    sp.radius = 0.0
    sp.radius_in = 0.0
    sp.poly_x_in = scratch.poly_x_in
    sp.poly_y_in = scratch.poly_y_in
    sp.poly_x_out = scratch.poly_x_out
    sp.poly_y_out = scratch.poly_y_out
    sp.buf_a_x = scratch.buf_a_x
    sp.buf_a_y = scratch.buf_a_y
    sp.buf_b_x = scratch.buf_b_x
    sp.buf_b_y = scratch.buf_b_y
    sp.poly_x = NULL
    sp.poly_y = NULL
    sp.n_poly = 0
    sp.poly_buf_size = 0
    sp.is_poly_convex = 0
    sp.pedge_nx = NULL
    sp.pedge_ny = NULL
    sp.pedge_c = NULL
    sp.pbuf_a_x = NULL
    sp.pbuf_a_y = NULL
    sp.pbuf_b_x = NULL
    sp.pbuf_b_y = NULL

    if params is None:
        return poly_work

    check_n_params(shape_code, params)
    if shape_code == _CIRCLE:
        sp.r_out = params[0]
    elif shape_code == _CIRCULAR_ANNULUS:
        sp.r_in = params[0]
        sp.r_out = params[1]
    elif shape_code == _ELLIPSE:
        sp.rx_out = params[0]
        sp.ry_out = params[1]
        theta = params[2]
        sp.cos_theta = cos(theta)
        sp.sin_theta = sin(theta)
    elif shape_code == _ELLIPTICAL_ANNULUS:
        sp.rx_in = params[0]
        sp.ry_in = params[1]
        sp.rx_out = params[2]
        sp.ry_out = params[3]
        theta = params[4]
        sp.cos_theta = cos(theta)
        sp.sin_theta = sin(theta)
    elif shape_code == _RECTANGLE or shape_code == _RECTANGULAR_ANNULUS:
        if shape_code == _RECTANGLE:
            sp.half_width_out = 0.5 * params[0]
            sp.half_height_out = 0.5 * params[1]
            theta = params[2]
        else:
            sp.half_width_in = 0.5 * params[0]
            sp.half_height_in = 0.5 * params[1]
            sp.half_width_out = 0.5 * params[2]
            sp.half_height_out = 0.5 * params[3]
            theta = params[4]

        sp.cos_theta = cos(theta)
        sp.sin_theta = sin(theta)
        rect_vertices(sp.half_width_out, sp.half_height_out, sp.cos_theta,
                      sp.sin_theta, sp.poly_x_out, sp.poly_y_out)
        sp.bbox_dx_out = (sp.half_width_out * fabs(sp.cos_theta)
                          + sp.half_height_out * fabs(sp.sin_theta))
        sp.bbox_dy_out = (sp.half_width_out * fabs(sp.sin_theta)
                          + sp.half_height_out * fabs(sp.cos_theta))
        if shape_code == _RECTANGULAR_ANNULUS:
            rect_vertices(sp.half_width_in, sp.half_height_in,
                          sp.cos_theta, sp.sin_theta, sp.poly_x_in,
                          sp.poly_y_in)
            sp.bbox_dx_in = (sp.half_width_in * fabs(sp.cos_theta)
                             + sp.half_height_in * fabs(sp.sin_theta))
            sp.bbox_dy_in = (sp.half_width_in * fabs(sp.sin_theta)
                             + sp.half_height_in * fabs(sp.cos_theta))
    elif shape_code == _PILL:
        sp.half_straight = 0.5 * (params[0] - params[1])
        sp.radius = 0.5 * params[1]
        theta = params[2]
        sp.cos_theta = cos(theta)
        sp.sin_theta = sin(theta)
    elif shape_code == _PILL_ANNULUS:
        # The values come from the function that
        # ``pill_annulus_overlap_grid`` uses for the mask-based code
        # path, so a pixel center on a pill boundary gets the same
        # result in both code paths.
        pill_annulus_params(params[0], params[1], params[2],
                            &sp.half_straight, &sp.radius_in, &sp.radius)
        theta = params[3]
        sp.cos_theta = cos(theta)
        sp.sin_theta = sin(theta)
    elif shape_code == _POLYGON:
        # The params hold the flattened counterclockwise vertex offsets
        # (x0, y0, x1, y1, ...).
        n_poly = params.shape[0] // 2
        if n_poly < 3 or 2 * n_poly != params.shape[0]:
            msg = ('polygon params must be the flattened (x, y) offsets '
                   'of at least 3 vertices')
            raise ValueError(msg)

        # Single numpy block whose sizing and layout are shared with
        # ``polygon_overlap_grid`` via
        # ``polygon_work_size``/``polygon_work_partition``.
        poly_work = np.empty(polygon_work_size(n_poly, &poly_buf_size),
                             dtype=np.float64)
        work = poly_work
        polygon_work_partition(&work[0], n_poly, poly_buf_size,
                               &sp.poly_x, &sp.poly_y, &sp.pbuf_a_x,
                               &sp.pbuf_a_y, &sp.pbuf_b_x, &sp.pbuf_b_y,
                               &sp.pedge_nx, &sp.pedge_ny, &sp.pedge_c)
        for pk in range(n_poly):
            sp.poly_x[pk] = params[2 * pk]
            sp.poly_y[pk] = params[2 * pk + 1]
        sp.n_poly = n_poly
        sp.poly_buf_size = poly_buf_size

        # One-time convexity test. Convex polygons use an
        # interior/exterior fast path in ``_polygon_pixel_frac``.
        sp.is_poly_convex = convex_edge_normals(
            sp.poly_x, sp.poly_y, n_poly, sp.pedge_nx, sp.pedge_ny,
            sp.pedge_c)
    else:
        msg = f'Invalid shape_code: {shape_code}'
        raise ValueError(msg)

    return poly_work


# The fill functions below share one signature (``fill_func_t``). Each
# writes the overlap fractions of the pixels ``ix0 <= ix < ix1`` and
# ``iy0 <= iy < iy1`` of a source to ``fracs`` in row-major order,
# using the source pixel grid computed by ``_source_grid_setup`` and
# the same per-pixel arithmetic as the mask-based code path.

cdef void fill_circle(const _ShapeSpec *sp, double gxmin, double gymin,
                      double dx, double dy, double pixel_radius,
                      double norm, Py_ssize_t ixmin, Py_ssize_t iymin,
                      Py_ssize_t ix0, Py_ssize_t ix1, Py_ssize_t iy0,
                      Py_ssize_t iy1, double *fracs) noexcept nogil:
    """
    Fill the overlap fractions of a block of pixels for a circle.
    """
    cdef double r_out = sp.r_out
    cdef int use_exact = sp.use_exact
    cdef int subpixels = sp.subpixels
    cdef Py_ssize_t ix, iy, n = 0
    cdef double pxmin, pymin
    for iy in range(iy0, iy1):
        pymin = gymin + (iy - iymin) * dy
        for ix in range(ix0, ix1):
            pxmin = gxmin + (ix - ixmin) * dx
            fracs[n] = _circle_pixel_frac(pxmin, pymin, dx, dy,
                                          pixel_radius, r_out, use_exact,
                                          subpixels)
            n += 1


cdef void fill_circular_annulus(const _ShapeSpec *sp, double gxmin,
                                double gymin, double dx, double dy,
                                double pixel_radius, double norm,
                                Py_ssize_t ixmin, Py_ssize_t iymin,
                                Py_ssize_t ix0, Py_ssize_t ix1,
                                Py_ssize_t iy0, Py_ssize_t iy1,
                                double *fracs) noexcept nogil:
    """
    Fill the overlap fractions of a block of pixels for a circular
    annulus.
    """
    cdef double r_in = sp.r_in
    cdef double r_out = sp.r_out
    cdef int use_exact = sp.use_exact
    cdef int subpixels = sp.subpixels
    cdef Py_ssize_t ix, iy, n = 0
    cdef double pxmin, pymin
    for iy in range(iy0, iy1):
        pymin = gymin + (iy - iymin) * dy
        for ix in range(ix0, ix1):
            pxmin = gxmin + (ix - ixmin) * dx
            fracs[n] = _circular_annulus_pixel_frac(
                pxmin, pymin, dx, dy, pixel_radius, r_in, r_out, use_exact,
                subpixels)
            n += 1


cdef void fill_ellipse(const _ShapeSpec *sp, double gxmin, double gymin,
                       double dx, double dy, double pixel_radius,
                       double norm, Py_ssize_t ixmin, Py_ssize_t iymin,
                       Py_ssize_t ix0, Py_ssize_t ix1, Py_ssize_t iy0,
                       Py_ssize_t iy1, double *fracs) noexcept nogil:
    """
    Fill the overlap fractions of a block of pixels for an ellipse.
    """
    cdef double rx_out = sp.rx_out
    cdef double ry_out = sp.ry_out
    cdef double cos_theta = sp.cos_theta
    cdef double sin_theta = sp.sin_theta
    cdef int use_exact = sp.use_exact
    cdef int subpixels = sp.subpixels
    cdef Py_ssize_t ix, iy, n = 0
    cdef double pxmin, pymin
    for iy in range(iy0, iy1):
        pymin = gymin + (iy - iymin) * dy
        for ix in range(ix0, ix1):
            pxmin = gxmin + (ix - ixmin) * dx
            fracs[n] = _ellipse_pixel_frac(
                pxmin, pymin, dx, dy, norm, rx_out, ry_out, cos_theta,
                sin_theta, use_exact, subpixels)
            n += 1


cdef void fill_elliptical_annulus(const _ShapeSpec *sp, double gxmin,
                                  double gymin, double dx, double dy,
                                  double pixel_radius, double norm,
                                  Py_ssize_t ixmin, Py_ssize_t iymin,
                                  Py_ssize_t ix0, Py_ssize_t ix1,
                                  Py_ssize_t iy0, Py_ssize_t iy1,
                                  double *fracs) noexcept nogil:
    """
    Fill the overlap fractions of a block of pixels for an elliptical
    annulus.
    """
    cdef double rx_in = sp.rx_in
    cdef double ry_in = sp.ry_in
    cdef double rx_out = sp.rx_out
    cdef double ry_out = sp.ry_out
    cdef double cos_theta = sp.cos_theta
    cdef double sin_theta = sp.sin_theta
    cdef int use_exact = sp.use_exact
    cdef int subpixels = sp.subpixels
    cdef Py_ssize_t ix, iy, n = 0
    cdef double pxmin, pymin
    for iy in range(iy0, iy1):
        pymin = gymin + (iy - iymin) * dy
        for ix in range(ix0, ix1):
            pxmin = gxmin + (ix - ixmin) * dx
            fracs[n] = _elliptical_annulus_pixel_frac(
                pxmin, pymin, dx, dy, norm, rx_in, ry_in, rx_out, ry_out,
                cos_theta, sin_theta, use_exact, subpixels)
            n += 1


cdef void fill_rectangle(const _ShapeSpec *sp, double gxmin, double gymin,
                         double dx, double dy, double pixel_radius,
                         double norm, Py_ssize_t ixmin, Py_ssize_t iymin,
                         Py_ssize_t ix0, Py_ssize_t ix1, Py_ssize_t iy0,
                         Py_ssize_t iy1, double *fracs) noexcept nogil:
    """
    Fill the overlap fractions of a block of pixels for a rectangle.
    """
    cdef double half_width_out = sp.half_width_out
    cdef double half_height_out = sp.half_height_out
    cdef double cos_theta = sp.cos_theta
    cdef double sin_theta = sp.sin_theta
    cdef double bbox_dx_out = sp.bbox_dx_out
    cdef double bbox_dy_out = sp.bbox_dy_out
    cdef double *poly_x_out = sp.poly_x_out
    cdef double *poly_y_out = sp.poly_y_out
    cdef double *buf_a_x = sp.buf_a_x
    cdef double *buf_a_y = sp.buf_a_y
    cdef double *buf_b_x = sp.buf_b_x
    cdef double *buf_b_y = sp.buf_b_y
    cdef int use_exact = sp.use_exact
    cdef int subpixels = sp.subpixels
    cdef Py_ssize_t ix, iy, n = 0
    cdef double pxmin, pymin
    for iy in range(iy0, iy1):
        pymin = gymin + (iy - iymin) * dy
        for ix in range(ix0, ix1):
            pxmin = gxmin + (ix - ixmin) * dx
            fracs[n] = _rect_pixel_frac(
                pxmin, pymin, dx, dy, pixel_radius, half_width_out,
                half_height_out, cos_theta, sin_theta, bbox_dx_out,
                bbox_dy_out, poly_x_out, poly_y_out, buf_a_x, buf_a_y,
                buf_b_x, buf_b_y, use_exact, subpixels)
            n += 1


cdef void fill_rectangular_annulus(const _ShapeSpec *sp, double gxmin,
                                   double gymin, double dx, double dy,
                                   double pixel_radius, double norm,
                                   Py_ssize_t ixmin, Py_ssize_t iymin,
                                   Py_ssize_t ix0, Py_ssize_t ix1,
                                   Py_ssize_t iy0, Py_ssize_t iy1,
                                   double *fracs) noexcept nogil:
    """
    Fill the overlap fractions of a block of pixels for a rectangular
    annulus.
    """
    cdef double half_width_in = sp.half_width_in
    cdef double half_height_in = sp.half_height_in
    cdef double half_width_out = sp.half_width_out
    cdef double half_height_out = sp.half_height_out
    cdef double cos_theta = sp.cos_theta
    cdef double sin_theta = sp.sin_theta
    cdef double bbox_dx_in = sp.bbox_dx_in
    cdef double bbox_dy_in = sp.bbox_dy_in
    cdef double bbox_dx_out = sp.bbox_dx_out
    cdef double bbox_dy_out = sp.bbox_dy_out
    cdef double *poly_x_in = sp.poly_x_in
    cdef double *poly_y_in = sp.poly_y_in
    cdef double *poly_x_out = sp.poly_x_out
    cdef double *poly_y_out = sp.poly_y_out
    cdef double *buf_a_x = sp.buf_a_x
    cdef double *buf_a_y = sp.buf_a_y
    cdef double *buf_b_x = sp.buf_b_x
    cdef double *buf_b_y = sp.buf_b_y
    cdef int use_exact = sp.use_exact
    cdef int subpixels = sp.subpixels
    cdef Py_ssize_t ix, iy, n = 0
    cdef double pxmin, pymin
    for iy in range(iy0, iy1):
        pymin = gymin + (iy - iymin) * dy
        for ix in range(ix0, ix1):
            pxmin = gxmin + (ix - ixmin) * dx
            fracs[n] = _rectangular_annulus_pixel_frac(
                pxmin, pymin, dx, dy, pixel_radius, half_width_in,
                half_height_in, half_width_out, half_height_out, cos_theta,
                sin_theta, bbox_dx_in, bbox_dy_in, bbox_dx_out, bbox_dy_out,
                poly_x_in, poly_y_in, poly_x_out, poly_y_out, buf_a_x,
                buf_a_y, buf_b_x, buf_b_y, use_exact, subpixels)
            n += 1


cdef void fill_pill(const _ShapeSpec *sp, double gxmin, double gymin,
                    double dx, double dy, double pixel_radius, double norm,
                    Py_ssize_t ixmin, Py_ssize_t iymin, Py_ssize_t ix0,
                    Py_ssize_t ix1, Py_ssize_t iy0, Py_ssize_t iy1,
                    double *fracs) noexcept nogil:
    """
    Fill the overlap fractions of a block of pixels for a pill.
    """
    cdef double half_straight = sp.half_straight
    cdef double radius = sp.radius
    cdef double cos_theta = sp.cos_theta
    cdef double sin_theta = sp.sin_theta
    cdef int use_exact = sp.use_exact
    cdef int subpixels = sp.subpixels
    cdef Py_ssize_t ix, iy, n = 0
    cdef double pxmin, pymin
    for iy in range(iy0, iy1):
        pymin = gymin + (iy - iymin) * dy
        for ix in range(ix0, ix1):
            pxmin = gxmin + (ix - ixmin) * dx
            fracs[n] = _pill_pixel_frac(
                pxmin, pymin, dx, dy, pixel_radius, half_straight, radius,
                cos_theta, sin_theta, use_exact, subpixels)
            n += 1


cdef void fill_pill_annulus(const _ShapeSpec *sp, double gxmin,
                            double gymin, double dx, double dy,
                            double pixel_radius, double norm,
                            Py_ssize_t ixmin, Py_ssize_t iymin,
                            Py_ssize_t ix0, Py_ssize_t ix1, Py_ssize_t iy0,
                            Py_ssize_t iy1, double *fracs) noexcept nogil:
    """
    Fill the overlap fractions of a block of pixels for a pill annulus.
    """
    cdef double half_straight = sp.half_straight
    cdef double radius_in = sp.radius_in
    cdef double radius = sp.radius
    cdef double cos_theta = sp.cos_theta
    cdef double sin_theta = sp.sin_theta
    cdef int use_exact = sp.use_exact
    cdef int subpixels = sp.subpixels
    cdef Py_ssize_t ix, iy, n = 0
    cdef double pxmin, pymin
    for iy in range(iy0, iy1):
        pymin = gymin + (iy - iymin) * dy
        for ix in range(ix0, ix1):
            pxmin = gxmin + (ix - ixmin) * dx
            fracs[n] = _pill_annulus_pixel_frac(
                pxmin, pymin, dx, dy, pixel_radius, half_straight,
                radius_in, radius, cos_theta, sin_theta, use_exact,
                subpixels)
            n += 1


cdef void fill_polygon(const _ShapeSpec *sp, double gxmin, double gymin,
                       double dx, double dy, double pixel_radius,
                       double norm, Py_ssize_t ixmin, Py_ssize_t iymin,
                       Py_ssize_t ix0, Py_ssize_t ix1, Py_ssize_t iy0,
                       Py_ssize_t iy1, double *fracs) noexcept nogil:
    """
    Fill the overlap fractions of a block of pixels for a polygon.
    """
    cdef double *poly_x = sp.poly_x
    cdef double *poly_y = sp.poly_y
    cdef int n_poly = sp.n_poly
    cdef double *pedge_nx = sp.pedge_nx
    cdef double *pedge_ny = sp.pedge_ny
    cdef double *pedge_c = sp.pedge_c
    cdef int is_poly_convex = sp.is_poly_convex
    cdef double *pbuf_a_x = sp.pbuf_a_x
    cdef double *pbuf_a_y = sp.pbuf_a_y
    cdef double *pbuf_b_x = sp.pbuf_b_x
    cdef double *pbuf_b_y = sp.pbuf_b_y
    cdef int poly_buf_size = sp.poly_buf_size
    cdef int use_exact = sp.use_exact
    cdef int subpixels = sp.subpixels
    cdef Py_ssize_t ix, iy, n = 0
    cdef double pxmin, pymin
    for iy in range(iy0, iy1):
        pymin = gymin + (iy - iymin) * dy
        for ix in range(ix0, ix1):
            pxmin = gxmin + (ix - ixmin) * dx
            fracs[n] = _polygon_pixel_frac(
                pxmin, pymin, dx, dy, pixel_radius, poly_x, poly_y, n_poly,
                pedge_nx, pedge_ny, pedge_c, is_poly_convex, pbuf_a_x,
                pbuf_a_y, pbuf_b_x, pbuf_b_y, poly_buf_size, use_exact,
                subpixels)
            n += 1


cdef fill_func_t get_fill_func(int shape_code) noexcept nogil:
    """
    Return the fill function of an aperture shape code.

    Parameters
    ----------
    shape_code : int
        The aperture shape code.

    Returns
    -------
    fill : fill_func_t
        The fill function of the shape, or NULL for an unknown shape
        code.
    """
    if shape_code == _CIRCLE:
        return fill_circle
    if shape_code == _CIRCULAR_ANNULUS:
        return fill_circular_annulus
    if shape_code == _ELLIPSE:
        return fill_ellipse
    if shape_code == _ELLIPTICAL_ANNULUS:
        return fill_elliptical_annulus
    if shape_code == _RECTANGLE:
        return fill_rectangle
    if shape_code == _RECTANGULAR_ANNULUS:
        return fill_rectangular_annulus
    if shape_code == _PILL:
        return fill_pill
    if shape_code == _PILL_ANNULUS:
        return fill_pill_annulus
    if shape_code == _POLYGON:
        return fill_polygon
    return NULL
