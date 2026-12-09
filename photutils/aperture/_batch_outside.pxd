# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Declarations of the outside-weight scan of the batch aperture
photometry driver (see ``_batch_outside.pyx``).
"""

from photutils.aperture._batch_fill cimport _ShapeSpec


cdef bint outside_weight(const _ShapeSpec *sp, bint inside_any,
                         double gxmin, double gymin, double dx, double dy,
                         double pixel_radius, double norm,
                         Py_ssize_t ixmin, Py_ssize_t iymin,
                         Py_ssize_t ixmax_full, Py_ssize_t iymax_full,
                         Py_ssize_t ix0, Py_ssize_t ix1, Py_ssize_t iy0,
                         Py_ssize_t iy1) noexcept nogil
