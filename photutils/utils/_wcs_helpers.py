# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Private helpers for the validation of WCS inputs, local WCS Jacobians,
isotropic and principal-axis pixel scales, and ellipse conversions
between the pixel and sky frames.
"""

import os
import sys
import warnings

import astropy.units as u
import astropy.utils.decorators as astropy_decorators
import numpy as np
from astropy.coordinates import (Angle, BaseCoordinateFrame,
                                 frame_transform_graph)
from astropy.wcs.wcsapi import high_level_objects_to_values

from photutils.utils.exceptions import PhotutilsDeprecationWarning


def get_low_level_wcs(wcs):
    """
    Return the low-level WCS behind a high-level WCS object.

    Objects that implement the astropy high-level WCS interface
    expose their low-level counterpart as ``low_level_wcs`` (for
    `astropy.wcs.WCS` and `gwcs.wcs.WCS` that is the object itself). An
    object without the attribute is used as is.

    Parameters
    ----------
    wcs : WCS object
        A high-level or low-level WCS object.

    Returns
    -------
    low_level_wcs : WCS object
        The low-level WCS object.
    """
    return getattr(wcs, 'low_level_wcs', wcs)


def is_gwcs(wcs):
    """
    Return True if the low-level WCS is a `gwcs.wcs.WCS` object.

    Only a gwcs object has a bounding box to bypass. A gwcs instance can
    exist only if its defining module has been imported, so a missing
    ``sys.modules`` entry means there is no gwcs object to detect. The
    check never imports gwcs itself.

    Parameters
    ----------
    wcs : WCS object
        A low-level WCS object.

    Returns
    -------
    result : bool
        Whether ``wcs`` is a `gwcs.wcs.WCS` object.
    """
    # The HAS_GWCS optional dependency flag is deliberately not used.
    # Resolving it imports gwcs whenever it is installed, which costs
    # tens of milliseconds on the first call even for a workflow that
    # only ever uses astropy FITS WCS objects. The function-level
    # imports also cost about 1 us per call. Looking up sys.modules
    # costs about 100 ns and imports nothing.
    gwcs_wcs = sys.modules.get('gwcs.wcs')
    gwcs_cls = getattr(gwcs_wcs, 'WCS', None)
    return gwcs_cls is not None and isinstance(wcs, gwcs_cls)


def to_radians(values, unit):
    """
    Convert world coordinate values from the given unit to radians.

    Parameters
    ----------
    values : array_like
        The world coordinate values.

    unit : str
        The unit of ``values``.

    Returns
    -------
    result : `~numpy.ndarray`
        The values in radians.
    """
    if unit == 'deg':
        return np.deg2rad(values)
    return np.asarray(values, dtype=float) * u.Unit(unit).to(u.rad)


def frame_rotation(wcs, skycoord):
    """
    Return the rotation from the frame of a sky coordinate to the
    celestial frame of a WCS.

    The rotation is the position angle, measured in the WCS frame
    at ``skycoord``, of the North direction of the ``skycoord``
    frame. Adding it to a position angle measured in the ``skycoord``
    frame gives the position angle in the WCS frame, which is the
    frame of the local Jacobian. It is zero when the two frames are
    equivalent or when the WCS does not define a celestial frame.

    Parameters
    ----------
    wcs : WCS object
        A world coordinate system (WCS) transformation that
        supports the `astropy shared interface for WCS
        <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_ (e.g.,
        `astropy.wcs.WCS`, `gwcs.wcs.WCS`).

    skycoord : `~astropy.coordinates.SkyCoord`
        The sky coordinate.

    Returns
    -------
    rotation : float
        The rotation angle in radians.
    """
    low_level_wcs = get_low_level_wcs(wcs)
    key = next(comp[0] for comp in low_level_wcs.world_axis_object_components
               if comp[1] == 0)
    frame = low_level_wcs.world_axis_object_classes[key][2].get('frame')

    # A gwcs celestial frame is often given by name (e.g., 'icrs').
    # Resolve a name or a class to a frame instance with default
    # attributes so that it can be compared with the skycoord frame.
    if isinstance(frame, str):
        frame = frame_transform_graph.lookup_name(frame) or frame
    if isinstance(frame, type):
        frame = frame()

    if frame is None or (isinstance(frame, BaseCoordinateFrame)
                         and skycoord.is_equivalent_frame(frame)):
        return 0.0

    center = skycoord.transform_to(frame)
    north = skycoord.directional_offset_by(0.0, 1 * u.arcsec)
    return center.position_angle(north.transform_to(frame)).to_value(u.rad)


def get_celestial_axis_indices(wcs, *, name='wcs'):
    """
    Get the indices of the celestial longitude and latitude world axes
    of a WCS.

    The second element of each ``world_axis_object_components`` entry
    is the index of the axis within the sky coordinate, 0 for the
    longitude and 1 for the latitude, whatever the axis order of the
    WCS.

    Parameters
    ----------
    wcs : WCS object
        A world coordinate system (WCS) transformation that
        supports the `astropy shared interface for WCS
        <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_ (e.g.,
        `astropy.wcs.WCS`, `gwcs.wcs.WCS`).

    name : str, optional
        The name of the WCS input used in the error message.

    Returns
    -------
    lon_idx, lat_idx : int
        The indices of the longitude and latitude world axes.

    Raises
    ------
    ValueError
        If the WCS does not have exactly one celestial longitude axis
        and one celestial latitude axis, or if it is a gwcs object
        without an output coordinate frame.
    """
    low_level_wcs = get_low_level_wcs(wcs)
    msg = (f'{name} must have exactly one celestial longitude axis and '
           'one celestial latitude axis')

    # A gwcs object whose output coordinate frame is missing or is
    # given only by name has an output_frame of None (gwcs 1.0.3 and
    # earlier) and cannot describe its world axes. In later versions,
    # such a frame is an EmptyFrame, whose world axes all have the
    # component index 0, so the check below rejects it.
    if is_gwcs(low_level_wcs) and low_level_wcs.output_frame is None:
        raise ValueError(msg)

    component_indices = [comp[1] for comp
                         in low_level_wcs.world_axis_object_components]
    if component_indices.count(0) != 1 or component_indices.count(1) != 1:
        raise ValueError(msg)
    return component_indices.index(0), component_indices.index(1)


def validate_wcs(wcs, *, high_level=True, name='wcs'):
    """
    Validate that an input is a two-dimensional celestial WCS.

    The check reads only the axis descriptions of the WCS and evaluates
    no transform, so it is cheap enough to run on every call of a
    function that takes a WCS.

    Parameters
    ----------
    wcs : object
        The input to validate.

    high_level : bool, optional
        Whether ``wcs`` must support the high-level interface (e.g.,
        ``pixel_to_world``). If `False`, an object that supports only
        the low-level interface (e.g.,
        `~astropy.wcs.wcsapi.SlicedLowLevelWCS`) is also valid.

    name : str, optional
        The name of the WCS input used in the error messages.

    Raises
    ------
    TypeError
        If ``wcs`` does not support the astropy shared interface for
        WCS, or if it supports only the low-level interface and
        ``high_level`` is `True`.

    ValueError
        If ``wcs`` does not have exactly two pixel dimensions and two
        world axes, or does not have exactly one celestial longitude
        axis and one celestial latitude axis.
    """
    low_level_wcs = get_low_level_wcs(wcs)
    if not hasattr(low_level_wcs, 'pixel_n_dim'):
        msg = (f'{name} must be a WCS object that supports the astropy '
               'shared interface for WCS')
        raise TypeError(msg)
    if high_level and not hasattr(wcs, 'pixel_to_world'):
        msg = (f'{name} must support the high-level WCS interface (e.g., '
               'pixel_to_world). A WCS object that supports only the '
               'low-level interface can be wrapped with '
               'astropy.wcs.wcsapi.HighLevelWCSWrapper.')
        raise TypeError(msg)

    if low_level_wcs.pixel_n_dim != 2:
        msg = (f'{name} must have exactly two pixel dimensions, but it '
               f'has {low_level_wcs.pixel_n_dim}')
        raise ValueError(msg)
    if low_level_wcs.world_n_dim != 2:
        msg = (f'{name} must have exactly two world axes, but it has '
               f'{low_level_wcs.world_n_dim}')
        raise ValueError(msg)
    get_celestial_axis_indices(low_level_wcs, name=name)


# Remove in 4.0
def get_user_stacklevel():
    """
    Get the warning stack level of the first caller outside photutils.

    The frames of the photutils package, except those of its test
    modules, and of the astropy decorators that photutils uses are
    skipped. A warning is then attributed to the user code that called
    photutils, whatever the depth of the internal calls and decorators.

    Returns
    -------
    stacklevel : int
        The stack level to pass to `warnings.warn` from the function
        that calls this one.
    """
    package_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    package_prefix = package_dir + os.sep
    tests_dir = f'{os.sep}tests{os.sep}'
    decorators_file = astropy_decorators.__file__
    stacklevel = 1
    frame = sys._getframe(1)
    while frame is not None:
        filename = frame.f_code.co_filename
        if filename != decorators_file and (
                not filename.startswith(package_prefix)
                or tests_dir in filename[len(package_dir):]):
            break
        frame = frame.f_back
        stacklevel += 1
    return stacklevel


# Remove in 4.0
def ignore_invalid_wcs(wcs, *, required=False, high_level=True, name='wcs'):
    """
    Validate a WCS input whose invalid values are deprecated.

    Before version 3.2, an invalid WCS was accepted by some tools as
    long as it was not used. Such an input is checked as in
    `validate_wcs`, but an invalid input that is not required emits a
    deprecation warning and is ignored instead of raising an error.

    Parameters
    ----------
    wcs : object or `None`
        The input to validate.

    required : bool, optional
        Whether ``wcs`` is needed for the results (e.g., to convert a
        sky aperture to pixels). If `True`, an invalid input raises an
        error as in `validate_wcs`.

    high_level : bool, optional
        Whether ``wcs`` must support the high-level interface (e.g.,
        ``pixel_to_world``).

    name : str, optional
        The name of the WCS input used in the error and warning
        messages.

    Returns
    -------
    wcs : object or `None`
        The input ``wcs``, or `None` if it is invalid and not required.

    Warns
    -----
    PhotutilsDeprecationWarning
        If ``wcs`` is not a two-dimensional celestial WCS and is not
        required.
    """
    if wcs is None:
        return None
    if required:
        validate_wcs(wcs, high_level=high_level, name=name)
        return wcs

    try:
        validate_wcs(wcs, high_level=high_level, name=name)
    except (TypeError, ValueError) as exc:
        msg = (f'{str(exc).rstrip(".")}. An invalid {name} input was '
               'deprecated in version 3.2 and will raise a '
               f'{type(exc).__name__} in version 4.0. The {name} is '
               'ignored. Use a two-dimensional celestial WCS or None '
               'instead.')
        warnings.warn(msg, PhotutilsDeprecationWarning,
                      stacklevel=get_user_stacklevel())
        return None
    return wcs


def pixel_to_world_radians(wcs, x, y):
    """
    Convert pixel coordinates to world longitude and latitude in
    radians, ignoring any gwcs bounding box.

    The finite differences in `compute_pixel_to_sky_jacobians` step
    half a pixel beyond the source position. For a source in the
    outermost pixel of the array those steps fall outside a gwcs
    bounding box, where gwcs returns NaN. The forward transform
    is well defined there, so it is evaluated with the bounding
    box disabled. The bypass applies only to a gwcs object passed
    directly or through a high-level wrapper. A gwcs behind an astropy
    `~astropy.wcs.wcsapi.SlicedLowLevelWCS` is evaluated through the
    slice, which keeps the bounding box, so its edge pixels can give
    NaN.

    The low-level WCS interface is used because it returns plain arrays.
    The high-level interface builds a `~astropy.coordinates.SkyCoord`,
    which costs far more than the transform itself for a handful of
    positions. The longitude and latitude outputs are identified by
    their component index in ``world_axis_object_components``, so a WCS
    whose latitude axis comes first (e.g., ``CTYPE1 = 'DEC--TAN'``) is
    handled correctly.

    Parameters
    ----------
    wcs : WCS object
        A world coordinate system (WCS) transformation that
        supports the `astropy shared interface for WCS
        <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_ (e.g.,
        `astropy.wcs.WCS`, `gwcs.wcs.WCS`).

    x, y : `~numpy.ndarray`
        The pixel coordinates.

    Returns
    -------
    lon, lat : `~numpy.ndarray`
        The world longitude and latitude in radians.
    """
    low_level_wcs = get_low_level_wcs(wcs)

    # The check comes before the transform so that an invalid WCS is
    # rejected without evaluating it.
    lon_idx, lat_idx = get_celestial_axis_indices(low_level_wcs)
    units = low_level_wcs.world_axis_units

    if is_gwcs(low_level_wcs):
        world = low_level_wcs(x, y, with_bounding_box=False)
    else:
        world = low_level_wcs.pixel_to_world_values(x, y)
    return (to_radians(world[lon_idx], units[lon_idx]),
            to_radians(world[lat_idx], units[lat_idx]))


def world_to_pixel(wcs, skycoord):
    """
    Convert a sky coordinate to pixel coordinates, ignoring any gwcs
    bounding box.

    See `pixel_to_world_radians` for why the bounding box is bypassed.
    The forward transform is well defined outside the box, so a source
    just beyond the array edge inverts to a finite pixel position
    instead of NaN.

    Parameters
    ----------
    wcs : WCS object
        A world coordinate system (WCS) transformation that
        supports the `astropy shared interface for WCS
        <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_ (e.g.,
        `astropy.wcs.WCS`, `gwcs.wcs.WCS`).

    skycoord : `~astropy.coordinates.SkyCoord`
        The sky coordinate(s).

    Returns
    -------
    x, y : float or `~numpy.ndarray`
        The pixel coordinates.
    """
    low_level_wcs = get_low_level_wcs(wcs)
    if is_gwcs(low_level_wcs):
        values = high_level_objects_to_values(skycoord,
                                              low_level_wcs=low_level_wcs)
        return low_level_wcs.invert(*values, with_bounding_box=False)
    return wcs.world_to_pixel(skycoord)


def check_jacobian_defined(jacobian, pixcoord):
    """
    Raise a ValueError if a Jacobian is not finite.

    A nonfinite Jacobian means the WCS is undefined at the position,
    for example outside the valid region of an all-sky projection.
    The per-region helpers raise here so that the caller gets a clear
    message instead of a NaN scale or a failed decomposition later.

    Parameters
    ----------
    jacobian : `~numpy.ndarray`
        The 2x2 Jacobian to check.

    pixcoord : tuple of float
        The ``(x, y)`` pixel position, used in the error message.
    """
    if not np.all(np.isfinite(jacobian)):
        x, y = pixcoord
        msg = (f'The WCS is undefined at pixel position ({x}, {y}), '
               'e.g., outside the valid region of the projection')
        raise ValueError(msg)


def sky_to_pixel_jacobian(wcs, skycoord, *, pixcoord=None):
    """
    Compute the pixel center and the local Jacobian for a sky-to-pixel
    conversion.

    The pixel position of ``skycoord`` is found by inverting
    the WCS unless it is given. The forward Jacobian ``F =
    d(sky_arcsec)/ d(pixel)`` is then evaluated there with
    `compute_pixel_to_sky_jacobians`, by central differences half a
    pixel either side of the position, and inverted to give ``J = F^{-1}
    = d(pixel)/d(sky_arcsec)``.

    Parameters
    ----------
    wcs : WCS object
        A world coordinate system (WCS) transformation that
        supports the `astropy shared interface for WCS
        <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_ (e.g.,
        `astropy.wcs.WCS`, `gwcs.wcs.WCS`).

    skycoord : `~astropy.coordinates.SkyCoord`
        The sky coordinate of the region center.

    pixcoord : tuple of float, optional
        The ``(x, y)`` pixel position of ``skycoord``, if already known.
        When given, the WCS is not inverted to find it and ``skycoord``
        is used only to name the position in an error message (it may be
        `None`).

    Returns
    -------
    center : tuple of float
        The ``(x, y)`` pixel center position.

    jacobian : 2x2 `~numpy.ndarray`
        The Jacobian matrix ``d(pixel)/d(sky_arcsec)``.
    """
    if pixcoord is None:
        x0, y0 = world_to_pixel(wcs, skycoord)
    else:
        x0, y0 = pixcoord
    if not (np.isfinite(x0) and np.isfinite(y0)):
        # Callers often invert the WCS themselves and pass the position
        # along with the sky coordinate, so name the sky coordinate
        # whenever it is available.
        if skycoord is None:
            msg = f'The pixel position ({x0}, {y0}) is not finite'
        else:
            coord = ' '.join(np.atleast_1d(skycoord.to_string()))
            msg = (f'The sky coordinate ({coord} {skycoord.frame.name}) '
                   'has no pixel position under the WCS, e.g., it lies '
                   'outside the valid region of the projection')
        raise ValueError(msg)
    center = (float(x0), float(y0))
    forward = compute_pixel_to_sky_jacobians(wcs, x0, y0)[0]
    check_jacobian_defined(forward, center)

    # The explicit 2x2 inverse is much faster than np.linalg.inv on a
    # single small matrix.
    det = forward[0, 0] * forward[1, 1] - forward[0, 1] * forward[1, 0]
    if det == 0:
        msg = f'The WCS Jacobian is singular at pixel position {center}'
        raise ValueError(msg)
    inverse = np.array([[forward[1, 1], -forward[0, 1]],
                        [-forward[1, 0], forward[0, 0]]]) / det
    return center, inverse


def svd_ellipse_from_composite(m_comp, *, sky_angle=False,
                               input_circular=False):
    """
    Extract ellipse widths, heights, and angles from composite matrices
    using SVD.

    Given 2x2 matrices ``m_comp`` whose columns represent the mapped
    semiaxis vectors of ellipses, perform SVD and return the full
    widths, heights, and rotation angles, preserving the width/height
    assignment of the input ellipses.

    Parameters
    ----------
    m_comp : `~numpy.ndarray`
        The composite matrices, with shape ``(..., 2, 2)``, whose SVD
        gives the output ellipse axes. The first column is the mapped
        width semiaxis and the second the mapped height semiaxis.

    sky_angle : bool, optional
        If True, the composite matrix columns are tangent-plane (``xi``
        = East, ``eta`` = North) vectors, so the returned angle is a sky
        position angle (PA) measured from North toward East. If False
        (the default), the columns are pixel (``x``, ``y``) vectors
        and the returned angle is measured counterclockwise from the
        positive x-axis.

    input_circular : bool or array_like of bool, optional
        Whether each input ellipse is known to be circular (width ==
        height), in which case the SVD's principal axis is meaningless
        and the rotation angle is taken directly from the mapped width
        semiaxis. Broadcast against the leading shape of ``m_comp``.
        Default is False.

    Returns
    -------
    out_width : `~numpy.ndarray`
        The full widths of the output ellipses, with shape ``(...)``.

    out_height : `~numpy.ndarray`
        The full heights of the output ellipses, with shape ``(...)``.

    angle : `~astropy.coordinates.Angle`
        The rotation angles of the width axes, wrapped to [0, 360)
        degrees, with shape ``(...)``.
    """
    u_mat, s_vals, _vt = np.linalg.svd(m_comp)

    # SVD returns singular values in descending order, so s_vals[0]
    # corresponds to the major axis. Determine whether the major axis
    # corresponds to the width or height by checking alignment with the
    # mapped width semiaxis.
    width_col = m_comp[..., :, 0]
    dot_major = np.abs(np.einsum('...i,...i->...', u_mat[..., :, 0],
                                 width_col))
    dot_minor = np.abs(np.einsum('...i,...i->...', u_mat[..., :, 1],
                                 width_col))
    # A strict comparison keeps a zero-length width column, whose dot
    # products are both zero, from being taken as the major axis.
    major_is_width = dot_major > dot_minor

    out_width = 2 * np.where(major_is_width, s_vals[..., 0], s_vals[..., 1])
    out_height = 2 * np.where(major_is_width, s_vals[..., 1], s_vals[..., 0])
    angle_col = np.where(major_is_width[..., np.newaxis], u_mat[..., :, 0],
                         u_mat[..., :, 1])

    # Fix SVD sign ambiguity. Ensure the angle direction aligns with the
    # mapped width semiaxis.
    flip = np.einsum('...i,...i->...', angle_col, width_col) < 0
    angle_col = np.where(flip[..., np.newaxis], -angle_col, angle_col)

    # When the input ellipse is circular (width == height), the SVD's
    # principal direction has no physical meaning. Any rotation of a
    # circle yields an identical shape, so the SVD picks an arbitrary
    # principal axis derived from the Jacobian. To preserve the input
    # rotation angle, fall back to the mapped width semiaxis direction
    # (which carries the input theta through the Jacobian).
    width_norm = np.linalg.norm(width_col, axis=-1)
    use_width = (np.broadcast_to(input_circular, width_norm.shape)
                 & (width_norm > 0))
    safe_norm = np.where(width_norm > 0, width_norm, 1.0)
    angle_col = np.where(use_width[..., np.newaxis],
                         width_col / safe_norm[..., np.newaxis], angle_col)

    if sky_angle:
        # Sky position angle (PA) measured from North (eta/Dec) toward
        # East. The composite-matrix columns are tangent-plane vectors
        # with components (xi=East, eta=North), so the PA is simply
        # arctan2(xi, eta). The local Jacobian (or its inverse) used to
        # build the composite matrix already encodes the WCS parity, so
        # no additional parity correction is needed here.
        angle_rad = np.arctan2(angle_col[..., 0], angle_col[..., 1])
    else:
        # Pixel angle: measured from +x toward +y
        angle_rad = np.arctan2(angle_col[..., 1], angle_col[..., 0])
    angle = Angle(np.rad2deg(angle_rad) * u.deg).wrap_at(360 * u.deg)

    return out_width, out_height, angle


def geometric_mean_singular_values(matrices):
    """
    Return the geometric mean of the two singular values of 2x2
    matrices.

    The product of the singular values is the absolute determinant,
    so the geometric mean is its square root and needs no singular
    value decomposition. A circle scaled by it has the same area as the
    ellipse that the matrix maps the unit circle to, and the geometric
    means of a matrix and its inverse multiply to exactly one.

    Parameters
    ----------
    matrices : `~numpy.ndarray`
        An array of shape ``(..., 2, 2)``.

    Returns
    -------
    result : `~numpy.ndarray`
        The geometric mean singular value of each matrix, with shape
        ``(...)``.
    """
    # The explicit 2x2 determinant is much faster than np.linalg.det on
    # a stack of small matrices and propagates NaN without raising a
    # warning.
    det = (matrices[..., 0, 0] * matrices[..., 1, 1]
           - matrices[..., 0, 1] * matrices[..., 1, 0])
    return np.sqrt(np.abs(det))


def compute_pixel_to_sky_jacobians(wcs, x, y):
    """
    Compute local forward WCS Jacobians for an array of pixel positions
    using central finite differences.

    Each 2x2 Jacobian ``F`` maps pixel-coordinate offsets to
    tangent-plane offsets in arcsec::

        [d_xi, d_eta]^T ~ F @ [dx, dy]^T

    where ``xi`` is the offset along East (the Right Ascension
    direction, as a great-circle angle) and ``eta`` is the offset along
    North (the Declination direction). Each derivative is the central
    difference between the sky positions half a pixel either side of the
    center, so it is unbiased where the distortion has curvature. The
    sky positions are handled as unit vectors and the differences are
    projected onto the local East and North directions, so the formula
    is well-defined at the celestial poles and across the longitude
    wraparound (RA = 0 / 360). The differences use the chord between
    the offset unit vectors rather than the arc, which lowers each
    element by a relative ``h**2 / 24`` for a pixel that subtends an
    angle ``h`` in radians. That is 1e-7 at 0.1 deg per pixel and 1e-5
    at 1 deg per pixel. The truncation error of the half-pixel stencil
    is of the same order and depends on the projection (``h**2 / 12``
    for a TAN projection at the tangent point). All five positions per
    pixel are evaluated in a single low-level WCS call, which returns
    plain arrays instead of a `~astropy.coordinates.SkyCoord`.

    Parameters
    ----------
    wcs : WCS object
        A world coordinate system (WCS) transformation that
        supports the `astropy shared interface for WCS
        <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_ (e.g.,
        `astropy.wcs.WCS`, `gwcs.wcs.WCS`).

    x, y : float or array_like
        The pixel coordinates. Arrays are flattened, so the Jacobians
        are returned in the flattened order.

    Returns
    -------
    jacobians : `~numpy.ndarray`
        The (N, 2, 2) array of forward Jacobians in arcsec / pixel, with
        rows ``(xi, eta)`` and columns ``(x, y)``.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.size != y.size:
        msg = 'x and y must have the same size'
        raise ValueError(msg)
    n = x.size

    # Evaluate the pixel centers and the four edge points half a pixel
    # either side of each center in a single WCS call. The blocks are
    # ordered center, -x, +x, -y, +y.
    xx = np.concatenate((x, x - 0.5, x + 0.5, x, x))
    yy = np.concatenate((y, y, y, y - 0.5, y + 0.5))
    lon, lat = pixel_to_world_radians(wcs, xx, yy)

    # Unit vectors pointing at the four edge positions. The center block
    # is needed only through its longitude and latitude below.
    cos_lat = np.cos(lat)
    edge_lon = lon[n:]
    edge_cos_lat = cos_lat[n:]
    xyz = np.stack((edge_cos_lat * np.cos(edge_lon),
                    edge_cos_lat * np.sin(edge_lon),
                    np.sin(lat[n:])), axis=-1).reshape(4, n, 3)

    # Local East (+longitude) and North (+latitude) unit vectors at the
    # centers. The closed forms stay defined at the poles, where they
    # follow the nominal longitude of the center.
    lon0 = lon[:n]
    lat0 = lat[:n]
    sin_lon0 = np.sin(lon0)
    cos_lon0 = np.cos(lon0)
    sin_lat0 = np.sin(lat0)
    east = np.stack((-sin_lon0, cos_lon0, np.zeros(n)), axis=-1)
    north = np.stack((-sin_lat0 * cos_lon0, -sin_lat0 * sin_lon0,
                      cos_lat[:n]), axis=-1)

    # The central difference of the edge unit vectors, projected onto
    # East and North, gives the tangent-plane (xi, eta) displacement per
    # pixel in radians. This formulation has no longitude subtraction
    # and no division by cos(lat), so it is wrap-safe and pole-safe.
    # The edge blocks are ordered -x, +x, -y, +y.
    arcsec_per_rad = 3600.0 * np.degrees(1)
    jacobians = np.empty((n, 2, 2))
    for col, (lo, hi) in enumerate(((0, 1), (2, 3))):
        step = xyz[hi] - xyz[lo]
        jacobians[:, 0, col] = np.einsum('ij,ij->i', step, east)
        jacobians[:, 1, col] = np.einsum('ij,ij->i', step, north)
    return jacobians * arcsec_per_rad


def sky_to_pixel_mean_scale(wcs, skycoord, *, pixcoord=None):
    """
    Compute the pixel center and isotropic (mean) scale factor for a
    sky-to-pixel conversion.

    This function is used for circular regions (circles and circle
    annuli) where a single isotropic scale factor is needed to
    preserve the circular shape. The scale factor is the geometric
    mean of the two singular values of the local Jacobian ``J =
    d(pixel)/d(sky_arcsec)``, which are the maximum and minimum stretch
    factors of the mapping. The geometric mean is the square root of the
    absolute determinant, so a circle scaled by it has the same area as
    the ellipse that the mapping produces, and a conversion to pixels
    followed by the conversion back to the sky returns the original
    radius to within rounding.

    For a WCS without distortion or skew and with equal pixel scales
    in x and y, the two singular values are equal at the tangent point
    and the scale is exact. For distorted WCS, nonsquare pixels, or
    positions far from the tangent point, the two singular values differ
    and the geometric mean is the area-preserving compromise.

    Parameters
    ----------
    wcs : WCS object
        A world coordinate system (WCS) transformation that
        supports the `astropy shared interface for WCS
        <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_ (e.g.,
        `astropy.wcs.WCS`, `gwcs.wcs.WCS`).

    skycoord : `~astropy.coordinates.SkyCoord`
        The sky coordinate of the region center.

    pixcoord : tuple of float, optional
        The ``(x, y)`` pixel position of ``skycoord``, if already known.
        When given, the WCS is not inverted to find it and ``skycoord``
        is used only to name the position in an error message (it may be
        `None`).

    Returns
    -------
    center : tuple of float
        The ``(x, y)`` pixel center position.

    mean_scale : float
        The mean scale factor (pixels per arcsec).
    """
    center, jacobian = sky_to_pixel_jacobian(wcs, skycoord,
                                             pixcoord=pixcoord)
    return center, float(geometric_mean_singular_values(jacobian))


def pixel_to_sky_mean_scale(wcs, pixcoord):
    """
    Compute the isotropic (mean) scale factor for a pixel-to-sky
    conversion.

    This is the inverse of `sky_to_pixel_mean_scale`. It is used for
    circular pixel regions (circles and circle annuli) where a single
    isotropic scale factor is needed to preserve the circular shape. The
    scale factor is the geometric mean of the two singular values of the
    local forward Jacobian ``F = d(sky_arcsec)/d(pixel)``, which are
    the maximum and minimum angular extents per pixel. It is the exact
    inverse of the sky-to-pixel scale at the same position.

    Parameters
    ----------
    wcs : WCS object
        A world coordinate system (WCS) transformation that
        supports the `astropy shared interface for WCS
        <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_ (e.g.,
        `astropy.wcs.WCS`, `gwcs.wcs.WCS`).

    pixcoord : tuple of float
        The ``(x, y)`` pixel coordinate of the region center.

    Returns
    -------
    mean_scale : float
        The mean scale factor (arcsec per pixel).
    """
    jacobian = compute_pixel_to_sky_jacobians(wcs, pixcoord[0],
                                              pixcoord[1])[0]
    check_jacobian_defined(jacobian, pixcoord)
    return float(geometric_mean_singular_values(jacobian))


def pixel_shape_to_sky_svd(wcs, pixcoord, width, height, pixel_angle_rad):
    """
    Convert a pixel ellipse to a sky ellipse using SVD.

    This builds the composite matrix ``M_sky = F @ M_pix`` where
    ``M_pix`` encodes the pixel ellipse semiaxes and rotation, and ``F
    = d(sky_arcsec)/d(pixel)`` is the local forward Jacobian. The SVD of
    ``M_sky`` gives the exact sky ellipse semiaxes and orientation.

    This handles WCS shear correctly. The sky image of a pixel ellipse
    is always an ellipse, and SVD extracts its true principal axes,
    regardless of whether the Jacobian's mapped width and height
    directions are orthogonal.

    Parameters
    ----------
    wcs : WCS object
        A world coordinate system (WCS) transformation that
        supports the `astropy shared interface for WCS
        <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_ (e.g.,
        `astropy.wcs.WCS`, `gwcs.wcs.WCS`).

    pixcoord : tuple of float
        The ``(x, y)`` pixel coordinate of the ellipse center.

    width : float or array_like
        The full width of the pixel ellipse (before rotation) in pixels.
        Arrays convert several concentric ellipses with the same center
        and rotation, such as the two shapes of an annulus, in a single
        WCS evaluation.

    height : float or array_like
        The full height of the pixel ellipse (before rotation) in
        pixels. Broadcast against ``width``.

    pixel_angle_rad : float
        The pixel rotation angle in radians. This is the angle of the
        ellipse's width axis measured counterclockwise from the positive
        x-axis.

    Returns
    -------
    sky_width : float or `~numpy.ndarray`
        The full width of the sky ellipse in arcsec, with the broadcast
        shape of ``width`` and ``height``.

    sky_height : float or `~numpy.ndarray`
        The full height of the sky ellipse in arcsec, with the broadcast
        shape of ``width`` and ``height``.

    sky_angle : `~astropy.coordinates.Angle`
        The sky position angle (PA) of the width axis, measured
        counterclockwise from North (the latitude/Dec axis), wrapped
        to [0, 360) degrees, with the broadcast shape of ``width`` and
        ``height``.
    """
    forward = compute_pixel_to_sky_jacobians(wcs, pixcoord[0],
                                             pixcoord[1])[0]
    check_jacobian_defined(forward, pixcoord)

    # Build M_pix: columns are pixel semiaxis vectors, one matrix per
    # broadcast width and height.
    width = np.asarray(width, dtype=float)
    height = np.asarray(height, dtype=float)
    shape = np.broadcast_shapes(width.shape, height.shape)
    cos_a = np.cos(pixel_angle_rad)
    sin_a = np.sin(pixel_angle_rad)
    half_w = np.broadcast_to(0.5 * width, shape)
    half_h = np.broadcast_to(0.5 * height, shape)
    m_pix = np.empty((*shape, 2, 2))
    m_pix[..., 0, 0] = half_w * cos_a
    m_pix[..., 0, 1] = -half_h * sin_a
    m_pix[..., 1, 0] = half_w * sin_a
    m_pix[..., 1, 1] = half_h * cos_a

    # M_sky = F @ M_pix: columns are sky semiaxis vectors.
    m_sky = forward @ m_pix

    sky_width, sky_height, sky_angle = svd_ellipse_from_composite(
        m_sky, sky_angle=True,
        input_circular=np.isclose(width, height))

    if not shape:
        return float(sky_width), float(sky_height), sky_angle
    return sky_width, sky_height, sky_angle


def sky_shape_to_pixel_svd(wcs, skycoord, width_arcsec, height_arcsec,
                           sky_angle_rad, *, pixcoord=None):
    """
    Convert a sky ellipse to a pixel ellipse using SVD.

    This builds the composite matrix ``M_pix = J @ M_sky`` where
    ``M_sky`` encodes the sky ellipse semiaxes and rotation, and ``J``
    is the local Jacobian. The SVD of ``M_pix`` gives the exact pixel
    ellipse semiaxes and orientation.

    This handles WCS shear correctly. The pixel image of a sky ellipse
    is always an ellipse, and SVD extracts its true principal axes,
    regardless of whether the Jacobian's mapped width and height
    directions are orthogonal.

    Parameters
    ----------
    wcs : WCS object
        A world coordinate system (WCS) transformation that
        supports the `astropy shared interface for WCS
        <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_ (e.g.,
        `astropy.wcs.WCS`, `gwcs.wcs.WCS`).

    skycoord : `~astropy.coordinates.SkyCoord`
        The sky coordinate of the ellipse center.

    width_arcsec : float or array_like
        The full width of the sky ellipse in arcsec. Arrays convert
        several concentric ellipses with the same center and rotation,
        such as the two shapes of an annulus, in a single WCS
        evaluation.

    height_arcsec : float or array_like
        The full height of the sky ellipse in arcsec. Broadcast against
        ``width_arcsec``.

    sky_angle_rad : float
        The sky rotation angle in radians as a position angle (PA).
        This is the angle of the ellipse's width axis measured
        counterclockwise from North (the latitude/Dec axis) of the
        ``skycoord`` frame, which may differ from the WCS celestial
        frame.

    pixcoord : tuple of float, optional
        The ``(x, y)`` pixel position of ``skycoord``, if already known.
        When given, the WCS is not inverted to find it. ``skycoord`` is
        then used only to name the position in an error message and to
        find the rotation between its frame and the WCS frame. It may be
        `None`, in which case ``sky_angle_rad`` is taken to be measured
        in the WCS frame.

    Returns
    -------
    center : tuple of float
        The ``(x, y)`` pixel center position.

    pixel_width : float or `~numpy.ndarray`
        The full width of the pixel ellipse in pixels, with the
        broadcast shape of ``width_arcsec`` and ``height_arcsec``.

    pixel_height : float or `~numpy.ndarray`
        The full height of the pixel ellipse in pixels, with the
        broadcast shape of ``width_arcsec`` and ``height_arcsec``.

    pixel_angle : `~astropy.coordinates.Angle`
        The pixel rotation angle of the width axis, measured
        counterclockwise from the positive x-axis, wrapped to [0, 360)
        degrees, with the broadcast shape of ``width_arcsec`` and
        ``height_arcsec``.
    """
    center, jacobian = sky_to_pixel_jacobian(wcs, skycoord,
                                             pixcoord=pixcoord)

    # The Jacobian is defined in the WCS celestial frame, so rotate the
    # position angle from the skycoord frame into that frame.
    if skycoord is not None:
        sky_angle_rad = sky_angle_rad + frame_rotation(wcs, skycoord)

    # Build M_sky: columns are sky semiaxis vectors in tangent-plane
    # coordinates (xi=East, eta=North). The width axis is at the given
    # PA from North (toward East), so its tangent-plane components are
    # (sin(PA), cos(PA)). The height axis is perpendicular, at PA+90.
    # The local Jacobian already encodes the WCS parity, so no manual
    # parity factor is applied here.
    width_arcsec = np.asarray(width_arcsec, dtype=float)
    height_arcsec = np.asarray(height_arcsec, dtype=float)
    shape = np.broadcast_shapes(width_arcsec.shape, height_arcsec.shape)
    cos_pa = np.cos(sky_angle_rad)
    sin_pa = np.sin(sky_angle_rad)
    half_w = np.broadcast_to(0.5 * width_arcsec, shape)
    half_h = np.broadcast_to(0.5 * height_arcsec, shape)
    m_sky = np.empty((*shape, 2, 2))
    m_sky[..., 0, 0] = half_w * sin_pa
    m_sky[..., 0, 1] = half_h * cos_pa
    m_sky[..., 1, 0] = half_w * cos_pa
    m_sky[..., 1, 1] = -half_h * sin_pa

    # M_pix = J @ M_sky: columns are pixel semiaxis vectors
    m_pix = jacobian @ m_sky

    pixel_width, pixel_height, pixel_angle = svd_ellipse_from_composite(
        m_pix, input_circular=np.isclose(width_arcsec, height_arcsec))

    if not shape:
        return center, float(pixel_width), float(pixel_height), pixel_angle
    return center, pixel_width, pixel_height, pixel_angle


def sky_to_pixel_svd_scales(wcs, skycoord, *, pixcoord=None):
    """
    Compute the pixel center, principal-axis scale factors, and pixel
    angle for a sky-to-pixel conversion using SVD of the local Jacobian.

    Uses the singular value decomposition (SVD) of the local Jacobian
    ``J = d(pixel)/d(sky_arcsec)`` to find the natural principal axes
    of the WCS transformation at the given sky position. The singular
    values give the scale factors along the major and minor axes of the
    ellipse that a unit circle in sky space maps to in pixel space. The
    left singular vectors give the directions of those axes in pixel
    coordinates.

    This is the appropriate method for converting a circular sky region
    to a pixel ellipse, as the resulting ellipse accurately represents
    the true shape of the WCS mapping (i.e., the image of the sky circle
    under the local linear mapping).

    Parameters
    ----------
    wcs : WCS object
        A world coordinate system (WCS) transformation that
        supports the `astropy shared interface for WCS
        <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_ (e.g.,
        `astropy.wcs.WCS`, `gwcs.wcs.WCS`).

    skycoord : `~astropy.coordinates.SkyCoord`
        The sky coordinate of the region center.

    pixcoord : tuple of float, optional
        The ``(x, y)`` pixel position of ``skycoord``, if already known.
        When given, the WCS is not inverted to find it and ``skycoord``
        is used only to name the position in an error message (it may be
        `None`).

    Returns
    -------
    center : tuple of float
        The ``(x, y)`` pixel center position.

    scale_major : float
        The scale factor along the major (maximum-stretch) axis
        (pixels per arcsec).

    scale_minor : float
        The scale factor along the minor (minimum-stretch) axis
        (pixels per arcsec).

    pixel_angle : `~astropy.coordinates.Angle`
        The pixel rotation angle of the major axis, measured
        counterclockwise from the positive x-axis, wrapped to
        [0, 360) degrees. The axis direction is defined only modulo 180
        degrees.
    """
    center, jacobian = sky_to_pixel_jacobian(wcs, skycoord,
                                             pixcoord=pixcoord)
    u_mat, s_vals, _vt = np.linalg.svd(jacobian)

    # Pixel angle of the major axis: direction of u_mat[:, 0] in pixel
    # space. No parity correction is needed because pixel space has no
    # axis reflection.
    pixel_angle = Angle(
        np.rad2deg(np.arctan2(u_mat[1, 0], u_mat[0, 0])) * u.deg,
    ).wrap_at(360 * u.deg)

    return center, s_vals[0], s_vals[1], pixel_angle


def pixel_to_sky_svd_scales(wcs, pixcoord):
    """
    Compute the principal-axis scale factors and sky angle for a
    pixel-to-sky conversion using SVD of the forward Jacobian.

    Uses the singular value decomposition (SVD) of the local forward
    Jacobian ``F = d(sky_arcsec)/d(pixel)`` to find the natural
    principal axes of the WCS transformation at the given pixel
    position. The singular values give the scale factors along the major
    and minor axes of the ellipse that a unit circle in pixel space maps
    to in sky space. The left singular vectors give the directions of
    those axes in tangent-plane coordinates.

    This is the appropriate method for converting a circular pixel
    region to a sky ellipse, as the resulting ellipse accurately
    represents the true shape of the WCS mapping (i.e., the image of
    the pixel circle under the local linear mapping).

    Parameters
    ----------
    wcs : WCS object
        A world coordinate system (WCS) transformation that
        supports the `astropy shared interface for WCS
        <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_ (e.g.,
        `astropy.wcs.WCS`, `gwcs.wcs.WCS`).

    pixcoord : tuple of float
        The ``(x, y)`` pixel coordinate of the region center.

    Returns
    -------
    scale_major : float
        The scale factor along the major (maximum-stretch) axis
        (arcsec per pixel).

    scale_minor : float
        The scale factor along the minor (minimum-stretch) axis
        (arcsec per pixel).

    sky_angle : `~astropy.coordinates.Angle`
        The sky position angle (PA) of the major axis, measured
        counterclockwise from North (the latitude/Dec axis), wrapped to
        [0, 360) degrees. The axis direction is defined only modulo 180
        degrees.
    """
    forward = compute_pixel_to_sky_jacobians(wcs, pixcoord[0],
                                             pixcoord[1])[0]
    check_jacobian_defined(forward, pixcoord)
    u_mat, s_vals, _vt = np.linalg.svd(forward)

    # Sky position angle (PA) of the major axis, measured from
    # North (eta/Dec) toward East (xi/RA). The columns of u_mat are
    # tangent-plane vectors with components (xi=East, eta=North), so the
    # PA is arctan2(xi, eta). The forward Jacobian already encodes the
    # WCS parity, so no manual parity correction is needed here.
    sky_angle = Angle(
        np.rad2deg(np.arctan2(u_mat[0, 0], u_mat[1, 0])) * u.deg,
    ).wrap_at(360 * u.deg)

    return s_vals[0], s_vals[1], sky_angle
