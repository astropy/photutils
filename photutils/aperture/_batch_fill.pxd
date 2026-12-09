# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Declarations of the per-shape code of the batch aperture photometry
driver (see ``_batch_fill.pyx``).
"""

from photutils.aperture._batch_outside cimport _ShapeSpec


# The number of overlap fractions in the buffer that a fill function
# writes. The driver keeps the buffer on its stack.
cdef enum:
    FILL_CAP = 2048


ctypedef struct _ShapeScratch:
    # The fixed-size vertex and clipping buffers of the rectangular
    # shapes. A batch_aperture_sums call keeps this struct on its stack,
    # and the pointer members of its _ShapeSpec reference these arrays.
    double poly_x_in[4]
    double poly_y_in[4]
    double poly_x_out[4]
    double poly_y_out[4]
    double buf_a_x[32]
    double buf_a_y[32]
    double buf_b_x[32]
    double buf_b_y[32]


ctypedef void (*fill_func_t)(const _ShapeSpec *sp, double gxmin,
                             double gymin, double dx, double dy,
                             double pixel_radius, double norm,
                             Py_ssize_t ixmin, Py_ssize_t iymin,
                             Py_ssize_t ix0, Py_ssize_t ix1,
                             Py_ssize_t iy0, Py_ssize_t iy1,
                             double *fracs) noexcept nogil


cdef int check_n_params(int shape_code,
                        const double[::1] params) except -1

cdef object init_shape_spec(_ShapeSpec *sp, _ShapeScratch *scratch,
                            int shape_code, const double[::1] params,
                            int use_exact, int subpixels)

cdef fill_func_t get_fill_func(int shape_code) noexcept nogil
