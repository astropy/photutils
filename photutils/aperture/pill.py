# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Pill-shaped apertures in both pixel and sky coordinates.
"""

import math
from functools import cached_property

import astropy.units as u
import numpy as np
from astropy.coordinates import Angle

from photutils.aperture._batch_photometry import SHAPE_PILL, SHAPE_PILL_ANNULUS
from photutils.aperture.attributes import (PixelPositions, PositiveScalar,
                                           PositiveScalarAngle, ScalarAngle,
                                           ScalarAngleOrValue,
                                           SkyCoordPositions)
from photutils.aperture.core import (PixelAperture, SkyAperture,
                                     _enable_batch_photometry,
                                     _RotatableApertureMixin,
                                     _update_method_subpixels_docstring)
from photutils.geometry._pill_overlap import (pill_annulus_overlap_grid,
                                              pill_overlap_grid)
from photutils.utils._wcs_helpers import (pixel_shape_to_sky_svd,
                                          sky_shape_to_pixel_svd, validate_wcs)

__all__ = ['PillAnnulus', 'PillAperture', 'SkyPillAnnulus',
           'SkyPillAperture']


def _pill_outline(half_straight, radius):
    """
    Return the outline of a pill in the pill frame.

    The outline is the right cap, the top side, the left cap, and the
    bottom side. The long axis lies along the x-axis and the pill is
    centered on the origin.

    Parameters
    ----------
    half_straight : float
        Half the length of the straight section between the cap
        centers.

    radius : float
        The radius of the semicircular caps.

    Returns
    -------
    vertices : `~numpy.ndarray`
        The path vertices, with shape ``(N, 2)``.

    codes : `~numpy.ndarray`
        The matplotlib path codes, with shape ``(N,)``.
    """
    # matplotlib is an optional dependency
    from matplotlib.path import Path

    right = Path.arc(-90.0, 90.0)
    left = Path.arc(90.0, 270.0)
    vertices = np.concatenate((right.vertices * radius
                               + [half_straight, 0.0],
                               left.vertices * radius
                               + [-half_straight, 0.0],
                               [[0.0, 0.0]]))
    codes = np.concatenate((right.codes, left.codes, [Path.CLOSEPOLY]))
    # The second arc starts with a straight side, not a new subpath.
    codes[len(right.codes)] = Path.LINETO
    return vertices, codes


def _rotation_matrix(theta_rad):
    """
    Return the matrix that rotates row-vector vertices counterclockwise
    by ``theta_rad``.

    Parameters
    ----------
    theta_rad : float
        The rotation angle in radians.

    Returns
    -------
    rotation : 2D `~numpy.ndarray`
        The ``(2, 2)`` rotation matrix to right-multiply vertices by.
    """
    cos_theta = math.cos(theta_rad)
    sin_theta = math.sin(theta_rad)
    return np.array([[cos_theta, sin_theta],
                     [-sin_theta, cos_theta]])


@_enable_batch_photometry
class PillAperture(_RotatableApertureMixin, PixelAperture):
    """
    A pill-shaped aperture defined in pixel coordinates.

    A pill is a rectangle with a semicircular cap on each end. It is
    the region within a fixed distance of a line segment. The aperture
    has a single fixed size/shape, but it can have multiple positions
    (see the ``positions`` input).

    Parameters
    ----------
    positions : array_like
        The pixel coordinates of the aperture center(s) in one of the
        following formats:

        * single ``(x, y)`` pair as a tuple, list, or `~numpy.ndarray`
        * tuple, list, or `~numpy.ndarray` of ``(x, y)`` pairs

    length : float
        The full length of the pill in pixels, measured from tip to tip
        and including both semicircular ends. For ``theta=0`` the long
        axis is along the x-axis. It must be greater than or equal to
        ``width``.

    width : float
        The full width of the pill in pixels, which is also the diameter
        of the semicircular ends. For ``theta=0`` the width is along the
        y-axis.

    theta : float or `~astropy.units.Quantity`, optional
        The rotation angle of the long axis as an angular quantity
        (`~astropy.units.Quantity` or `~astropy.coordinates.Angle`) or
        value in radians (as a float) from the positive x-axis. The
        rotation angle increases counterclockwise.

    Raises
    ------
    ValueError : `ValueError`
        If either ``length`` or ``width`` is not positive, or if
        ``length`` is less than ``width``.

    See Also
    --------
    PillAnnulus, SkyPillAperture, SkyPillAnnulus

    Examples
    --------
    >>> from astropy.coordinates import Angle
    >>> from photutils.aperture import PillAperture

    >>> theta = Angle(80, 'deg')
    >>> aper = PillAperture([10.0, 20.0], 8.0, 3.0)
    >>> aper = PillAperture((10.0, 20.0), 8.0, 3.0, theta=theta)

    >>> pos1 = (10.0, 20.0)  # (x, y)
    >>> pos2 = (30.0, 40.0)
    >>> pos3 = (50.0, 60.0)
    >>> aper = PillAperture([pos1, pos2, pos3], 8.0, 3.0)
    >>> aper = PillAperture((pos1, pos2, pos3), 8.0, 3.0, theta=theta)

    The following plot shows the ``length``, ``width``, and
    ``theta`` of a pill aperture:

    .. plot::

        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib.patches import Arc
        from photutils.aperture import PillAperture

        theta = 30.0  # degrees
        aperture = PillAperture((10, 9), length=14, width=6,
                                theta=np.deg2rad(theta))

        # Unit vectors along and across the long axis
        center = np.array((10, 9))
        angle = np.deg2rad(theta)
        along = np.array((np.cos(angle), np.sin(angle)))
        across = np.array((-along[1], along[0]))

        fig, ax = plt.subplots()
        aperture.plot(ax=ax, edgecolor='C0', facecolor='0.92',
                      fill=True, lw=2)
        arrow = {'arrowstyle': '<->'}
        ax.annotate('', xy=center - 7 * along, xytext=center + 7 * along,
                    arrowprops=arrow)
        ax.annotate('', xy=center - 3 * across, xytext=center + 3 * across,
                    arrowprops=arrow)
        text = {'rotation': theta, 'rotation_mode': 'anchor',
                'ha': 'center', 'va': 'center'}
        ax.text(*(center - 3.5 * along - 0.8 * across), 'length', **text)
        ax.text(*(center + 1.6 * across + 1.2 * along), 'width', **text)

        # Mark the rotation angle from the positive x-axis
        ax.plot((10, 20), (9, 9), color='gray', ls='--')
        axis_end = center + 10 * along
        ax.plot((center[0], axis_end[0]), (center[1], axis_end[1]),
                color='gray', ls='--')
        ax.add_patch(Arc(center, 18, 18, theta2=theta, color='gray'))
        ax.text(19.6, 11.3, 'theta')

        ax.set_xlim(0, 23)
        ax.set_ylim(2, 16)
        ax.set_aspect('equal')
    """

    _params = ('positions', 'length', 'width', 'theta')
    _ordered_pairs_inclusive = (('width', 'length'),)
    positions = PixelPositions('The center pixel position(s).')
    length = PositiveScalar('The full length in pixels, tip to tip.')
    width = PositiveScalar('The full width in pixels.')
    theta = ScalarAngleOrValue('The counterclockwise rotation angle as an '
                               'angular Quantity or a value in radians from '
                               'the positive x-axis.')

    def __init__(self, positions, length, width, *, theta=0.0):
        self.positions = positions
        self.length = length
        self.width = width
        self.theta = theta

    @cached_property
    def _xy_extents(self):
        """
        The half-width and half-height of the bounding box of the
        pill.
        """
        half_straight = 0.5 * (self.length - self.width)
        radius = 0.5 * self.width
        theta_rad = self._theta_rad
        return (half_straight * abs(math.cos(theta_rad)) + radius,
                half_straight * abs(math.sin(theta_rad)) + radius)

    def _batch_shape_params(self):
        return SHAPE_PILL, (self.length, self.width, self._theta_rad)

    @cached_property
    def area(self):
        """
        The exact geometric area of the aperture shape.
        """
        radius = 0.5 * self.width
        return (self.length - self.width) * self.width + np.pi * radius**2

    def _to_patch(self, *, origin=(0, 0), **kwargs):
        """
        Return a `~matplotlib.patches.Patch` for the aperture.

        Parameters
        ----------
        origin : array_like, optional
            The ``(x, y)`` pixel position of the ``(0, 0)`` pixel of the
            displayed image. The aperture positions are shifted by
            ``-origin``.

        **kwargs : dict, optional
            Any keyword arguments accepted by
            `matplotlib.patches.Patch`.

        Returns
        -------
        patch : `~matplotlib.patches.Patch` or list of \
                `~matplotlib.patches.Patch`
            A patch for the aperture. If the aperture is scalar then a
            single `~matplotlib.patches.Patch` is returned, otherwise a
            list of `~matplotlib.patches.Patch` is returned.
        """
        # matplotlib is an optional dependency
        import matplotlib.patches as mpatches
        from matplotlib.path import Path

        xy_positions, patch_kwargs = self._define_patch_params(origin=origin,
                                                               **kwargs)

        vertices, codes = _pill_outline(0.5 * (self.length - self.width),
                                        0.5 * self.width)
        vertices = vertices @ _rotation_matrix(self._theta_rad)

        patches = [mpatches.PathPatch(Path(vertices + xy_position, codes),
                                      **patch_kwargs)
                   for xy_position in xy_positions]

        if self.isscalar:
            return patches[0]

        return patches

    @_update_method_subpixels_docstring
    def _compute_overlap(self, edges, nx, ny, use_exact, subpixels):
        """
        Compute the overlap of the aperture on the pixel grid.

        <compute_overlap_docs>
        """
        return pill_overlap_grid(edges[0], edges[1], edges[2], edges[3],
                                 nx, ny, self.length, self.width,
                                 self._theta_rad, use_exact, subpixels)

    def to_sky(self, wcs):
        """
        Convert the aperture to a `SkyPillAperture` object defined in
        celestial coordinates.

        Parameters
        ----------
        wcs : WCS object
            A world coordinate system (WCS) transformation that
            supports the `astropy shared interface for WCS
            <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_
            (e.g., `astropy.wcs.WCS`, `gwcs.wcs.WCS`). The WCS must be a
            two-dimensional celestial WCS.

        Returns
        -------
        aperture : `SkyPillAperture` object
            A `SkyPillAperture` object.

        See Also
        --------
        SkyPillAperture.to_pixel

        Notes
        -----
        The aperture shape parameters are converted using the local WCS
        properties (pixel scale, rotation angle) evaluated at the first
        aperture position. Because aperture objects require scalar shape
        parameters, only a single reference position is used for the
        conversion. For apertures with multiple positions used with a
        WCS that has spatially-varying distortions, this may produce
        inaccurate results for positions far from the first position.

        The converted length is raised to the converted width when the
        WCS would make it smaller. This can happen when the length is
        equal or close to the width and the WCS has unequal pixel
        scales or shear. The round trip between pixel and sky
        apertures is then not preserved.
        """
        validate_wcs(wcs)

        xpos, ypos = np.transpose(self.positions)
        positions = wcs.pixel_to_world(xpos, ypos)

        first_pos = np.atleast_2d(self.positions)[0]
        pixcoord = (float(first_pos[0]), float(first_pos[1]))
        sky_length, sky_width, sky_angle = pixel_shape_to_sky_svd(
            wcs, pixcoord, self.length, self.width, self._theta_rad)

        length = Angle(max(sky_length, sky_width), 'arcsec')
        width = Angle(sky_width, 'arcsec')
        return SkyPillAperture(positions=positions, length=length,
                               width=width, theta=sky_angle)


class _PillAnnulusMixin:
    """
    Mixin that provides the derived outer width of a constant-thickness
    pill annulus.

    The annulus is the region between an inner pill and an outer pill
    that share the same straight section and are offset by a constant
    thickness. The outer width is ``width_in + (length_out -
    length_in)``.
    """

    @property
    def width_out(self):
        """
        The full width of the outer pill, which is the diameter of its
        semicircular ends.
        """
        return self.width_in + (self.length_out - self.length_in)


@_enable_batch_photometry
class PillAnnulus(_PillAnnulusMixin, _RotatableApertureMixin, PixelAperture):
    """
    A pill-shaped annulus aperture defined in pixel coordinates.

    The annulus is the region between an inner pill and a larger outer
    pill. Both pills share the same center, orientation, and straight
    section, so the annulus has a constant thickness of ``(length_out -
    length_in) / 2``. The outer width is derived as ``width_in +
    (length_out - length_in)``. The aperture has a single fixed
    size/shape, but it can have multiple positions (see the
    ``positions`` input).

    Parameters
    ----------
    positions : array_like
        The pixel coordinates of the aperture center(s) in one of the
        following formats:

        * single ``(x, y)`` pair as a tuple, list, or `~numpy.ndarray`
        * tuple, list, or `~numpy.ndarray` of ``(x, y)`` pairs

    length_in : float
        The full length of the inner pill in pixels, measured from tip
        to tip. For ``theta=0`` the long axis is along the x-axis. It
        must be greater than or equal to ``width_in``.

    length_out : float
        The full length of the outer pill in pixels, measured from tip
        to tip. It must be greater than ``length_in``.

    width_in : float
        The full width of the inner pill in pixels, which is also the
        diameter of its semicircular ends. For ``theta=0`` the width is
        along the y-axis.

    theta : float or `~astropy.units.Quantity`, optional
        The rotation angle of the long axis as an angular quantity
        (`~astropy.units.Quantity` or `~astropy.coordinates.Angle`) or
        value in radians (as a float) from the positive x-axis. The
        rotation angle increases counterclockwise.

    Raises
    ------
    ValueError : `ValueError`
        If any of ``length_in``, ``length_out``, or ``width_in`` is not
        positive, if ``length_in`` is not less than ``length_out``, or
        if ``length_in`` is less than ``width_in``.

    See Also
    --------
    PillAperture, SkyPillAperture, SkyPillAnnulus

    Examples
    --------
    >>> from astropy.coordinates import Angle
    >>> from photutils.aperture import PillAnnulus

    >>> theta = Angle(80, 'deg')
    >>> aper = PillAnnulus([10.0, 20.0], 8.0, 12.0, 2.0)
    >>> aper = PillAnnulus((10.0, 20.0), 8.0, 12.0, 2.0, theta=theta)

    >>> pos1 = (10.0, 20.0)  # (x, y)
    >>> pos2 = (30.0, 40.0)
    >>> pos3 = (50.0, 60.0)
    >>> aper = PillAnnulus([pos1, pos2, pos3], 8.0, 12.0, 2.0)
    >>> aper = PillAnnulus((pos1, pos2, pos3), 8.0, 12.0, 2.0,
    ...                    theta=theta)

    The following plot shows the ``length_in``, ``width_in``,
    ``length_out``, and ``theta`` of a pill annulus:

    .. plot::

        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib.patches import Arc
        from photutils.aperture import PillAnnulus

        theta = 30.0  # degrees
        annulus = PillAnnulus((14, 12), length_in=16, length_out=22,
                              width_in=8, theta=np.deg2rad(theta))

        # Unit vectors along and across the long axis
        center = np.array((14, 12))
        angle = np.deg2rad(theta)
        along = np.array((np.cos(angle), np.sin(angle)))
        across = np.array((-along[1], along[0]))

        fig, ax = plt.subplots()
        annulus.plot(ax=ax, edgecolor='C0', facecolor='0.92',
                     fill=True, lw=2)
        arrow = {'arrowstyle': '<->'}
        ax.annotate('', xy=center - 8 * along, xytext=center + 8 * along,
                    arrowprops=arrow)
        ax.annotate('', xy=center - 4 * across, xytext=center + 4 * across,
                    arrowprops=arrow)
        offset = center - 8.5 * across
        ax.annotate('', xy=offset - 11 * along, xytext=offset + 11 * along,
                    arrowprops=arrow)
        text = {'rotation': theta, 'rotation_mode': 'anchor',
                'ha': 'center', 'va': 'center'}
        ax.text(*(center - 4.0 * along - 0.8 * across), 'length_in', **text)
        ax.text(*(center + 2.3 * across + 2.6 * along), 'width_in', **text)
        ax.text(*(offset - 0.8 * across), 'length_out', **text)

        # Mark the rotation angle from the positive x-axis
        ax.plot((14, 28), (12, 12), color='gray', ls='--')
        axis_end = center + 14 * along
        ax.plot((center[0], axis_end[0]), (center[1], axis_end[1]),
                color='gray', ls='--')
        ax.add_patch(Arc(center, 26, 26, theta2=theta, color='gray'))
        ax.text(27.3, 15.3, 'theta')

        ax.set_xlim(0, 31)
        ax.set_ylim(-2, 26)
        ax.set_aspect('equal')
    """

    _params = ('positions', 'length_in', 'length_out', 'width_in', 'theta')
    _ordered_pairs = (('length_in', 'length_out'),)
    _ordered_pairs_inclusive = (('width_in', 'length_in'),)
    positions = PixelPositions('The center pixel position(s).')
    length_in = PositiveScalar('The inner full length in pixels, tip to '
                               'tip.')
    length_out = PositiveScalar('The outer full length in pixels, tip to '
                                'tip.')
    width_in = PositiveScalar('The inner full width in pixels.')
    theta = ScalarAngleOrValue('The counterclockwise rotation angle as an '
                               'angular Quantity or a value in radians from '
                               'the positive x-axis.')

    def __init__(self, positions, length_in, length_out, width_in, *,
                 theta=0.0):
        self.positions = positions
        self.length_in = length_in
        self.length_out = length_out
        self.width_in = width_in
        self.theta = theta

    @cached_property
    def _xy_extents(self):
        """
        The half-width and half-height of the bounding box of the outer
        pill.
        """
        half_straight = 0.5 * (self.length_out - self.width_out)
        radius = 0.5 * self.width_out
        theta_rad = self._theta_rad
        return (half_straight * abs(math.cos(theta_rad)) + radius,
                half_straight * abs(math.sin(theta_rad)) + radius)

    def _batch_shape_params(self):
        return SHAPE_PILL_ANNULUS, (self.length_in, self.width_in,
                                    self.width_out, self._theta_rad)

    @cached_property
    def area(self):
        """
        The exact geometric area of the aperture shape.
        """
        straight = self.length_out - self.width_out
        thickness = 0.5 * (self.length_out - self.length_in)
        radius_out = 0.5 * self.width_out
        radius_in = 0.5 * self.width_in
        return (2.0 * straight * thickness
                + np.pi * (radius_out**2 - radius_in**2))

    def _to_patch(self, *, origin=(0, 0), **kwargs):
        """
        Return a `~matplotlib.patches.Patch` for the aperture.

        Parameters
        ----------
        origin : array_like, optional
            The ``(x, y)`` pixel position of the ``(0, 0)`` pixel of the
            displayed image. The aperture positions are shifted by
            ``-origin``.

        **kwargs : dict, optional
            Any keyword arguments accepted by
            `matplotlib.patches.Patch`.

        Returns
        -------
        patch : `~matplotlib.patches.Patch` or list of \
                `~matplotlib.patches.Patch`
            A patch for the aperture. If the aperture is scalar then a
            single `~matplotlib.patches.Patch` is returned, otherwise a
            list of `~matplotlib.patches.Patch` is returned.
        """
        # matplotlib is an optional dependency
        import matplotlib.patches as mpatches
        from matplotlib.path import Path

        xy_positions, patch_kwargs = self._define_patch_params(origin=origin,
                                                               **kwargs)

        half_straight = 0.5 * (self.length_out - self.width_out)
        rotation = _rotation_matrix(self._theta_rad)
        vertices_in, codes_in = _pill_outline(half_straight,
                                              0.5 * self.width_in)
        vertices_out, codes_out = _pill_outline(half_straight,
                                                0.5 * self.width_out)
        vertices_in = vertices_in @ rotation
        vertices_out = vertices_out @ rotation

        patches = []
        for xy_position in xy_positions:
            patch_inner = mpatches.PathPatch(
                Path(vertices_in + xy_position, codes_in))
            patch_outer = mpatches.PathPatch(
                Path(vertices_out + xy_position, codes_out))
            path = self._make_annulus_path(patch_inner, patch_outer)
            patches.append(mpatches.PathPatch(path, **patch_kwargs))

        if self.isscalar:
            return patches[0]

        return patches

    @_update_method_subpixels_docstring
    def _compute_overlap(self, edges, nx, ny, use_exact, subpixels):
        """
        Compute the overlap of the aperture on the pixel grid.

        <compute_overlap_docs>
        """
        return pill_annulus_overlap_grid(edges[0], edges[1], edges[2],
                                         edges[3], nx, ny, self.length_in,
                                         self.width_in, self.width_out,
                                         self._theta_rad, use_exact,
                                         subpixels)

    def to_sky(self, wcs):
        """
        Convert the aperture to a `SkyPillAnnulus` object defined in
        celestial coordinates.

        Parameters
        ----------
        wcs : WCS object
            A world coordinate system (WCS) transformation that
            supports the `astropy shared interface for WCS
            <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_
            (e.g., `astropy.wcs.WCS`, `gwcs.wcs.WCS`). The WCS must be a
            two-dimensional celestial WCS.

        Returns
        -------
        aperture : `SkyPillAnnulus` object
            A `SkyPillAnnulus` object.

        See Also
        --------
        SkyPillAnnulus.to_pixel

        Notes
        -----
        The aperture shape parameters are converted using the local WCS
        properties (pixel scale, rotation angle) evaluated at the first
        aperture position. Because aperture objects require scalar shape
        parameters, only a single reference position is used for the
        conversion. For apertures with multiple positions used with a
        WCS that has spatially-varying distortions, this may produce
        inaccurate results for positions far from the first position.

        The inner pill is converted like a pill aperture. The
        thickness is scaled by the ratio of the converted inner width
        to the inner width, which is the scale across the long axis.
        The inverse conversion then recovers the outer length.

        The converted inner length is raised to the converted inner
        width when the WCS would make it smaller. This can happen when
        the length is equal or close to the width and the WCS has
        unequal pixel scales or shear. The round trip between pixel and
        sky apertures is then not preserved.
        """
        validate_wcs(wcs)

        xpos, ypos = np.transpose(self.positions)
        positions = wcs.pixel_to_world(xpos, ypos)

        first_pos = np.atleast_2d(self.positions)[0]
        pixcoord = (float(first_pos[0]), float(first_pos[1]))
        sky_length, sky_width, sky_angle = pixel_shape_to_sky_svd(
            wcs, pixcoord, self.length_in, self.width_in,
            self._theta_rad)

        length_in = max(sky_length, sky_width)
        scale = sky_width / self.width_in
        length_out = length_in + (self.length_out - self.length_in) * scale
        return SkyPillAnnulus(positions=positions,
                              length_in=Angle(length_in, 'arcsec'),
                              length_out=Angle(length_out, 'arcsec'),
                              width_in=Angle(sky_width, 'arcsec'),
                              theta=sky_angle)


class SkyPillAperture(_RotatableApertureMixin, SkyAperture):
    """
    A pill-shaped aperture defined in sky coordinates.

    A pill is a rectangle with a semicircular cap on each end. It is
    the region within a fixed distance of a line segment. The aperture
    has a single fixed size/shape, but it can have multiple positions
    (see the ``positions`` input).

    Parameters
    ----------
    positions : `~astropy.coordinates.SkyCoord`
        The celestial coordinates of the aperture center(s). This can be
        either scalar coordinates or an array of coordinates.

    length : scalar `~astropy.units.Quantity`
        The full length of the pill in angular units, measured from tip
        to tip and including both semicircular ends. For ``theta=0``
        the long axis is along the North-South axis. It must be greater
        than or equal to ``width``.

    width : scalar `~astropy.units.Quantity`
        The full width of the pill in angular units, which is also the
        diameter of the semicircular ends. For ``theta=0`` the width is
        along the East-West axis.

    theta : scalar `~astropy.units.Quantity`, optional
        The position angle (in angular units) of the pill "long axis",
        measured from North (PA=0) toward East. This is counterclockwise
        on an image displayed with North up and East to the left. North
        and East are the directions of increasing latitude and longitude
        in the coordinate frame of ``positions`` (e.g., ICRS or
        Galactic). When the aperture is converted to pixels with a WCS
        whose celestial frame differs from that frame, the angle is
        converted to the equivalent angle in the WCS frame, so the
        aperture keeps the same orientation on the sky.

    Raises
    ------
    TypeError : `TypeError`
        If either ``length`` or ``width`` is not a
        `~astropy.units.Quantity`.

    ValueError : `ValueError`
        If either ``length`` or ``width`` is not positive, or if
        ``length`` is less than ``width``.

    See Also
    --------
    PillAperture, PillAnnulus, SkyPillAnnulus

    Examples
    --------
    >>> from astropy.coordinates import SkyCoord
    >>> import astropy.units as u
    >>> from photutils.aperture import SkyPillAperture
    >>> positions = SkyCoord(ra=[10.0, 20.0], dec=[30.0, 40.0], unit='deg')
    >>> aper = SkyPillAperture(positions, 1.0*u.arcsec, 0.5*u.arcsec)

    The following plot shows the ``length``, ``width``, and
    ``theta`` of a sky pill aperture. The position angle ``theta`` is
    measured from North toward East:

    .. plot::

        import astropy.units as u
        import matplotlib.pyplot as plt
        import numpy as np
        from astropy.coordinates import SkyCoord
        from astropy.wcs import WCS
        from matplotlib.patches import Arc
        from photutils.aperture import SkyPillAperture

        # Create a simple WCS with North up, East to the left, and
        # 0.1 arcsec pixels
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        wcs.wcs.crval = [150.0, 2.0]
        wcs.wcs.crpix = [23.5, 23.5]
        wcs.wcs.cdelt = [-0.1 / 3600, 0.1 / 3600]

        position = SkyCoord(150.0, 2.0, unit='deg')
        theta = 30.0  # degrees
        aperture = SkyPillAperture(position, length=2.8 * u.arcsec,
                                   width=1.0 * u.arcsec, theta=theta * u.deg)

        fig = plt.figure(figsize=(5, 5), layout='constrained')
        ax = fig.add_subplot(projection=wcs, aspect='equal')
        ax.set_xlim(-0.5, 45.5)
        ax.set_ylim(-0.5, 45.5)
        ax.set_xlabel('Right Ascension')
        ax.set_ylabel('Declination')
        ax.coords[0].set_ticks(number=3)
        ax.coords.grid(color='gray', ls=':')
        aperture.to_pixel(wcs).plot(ax=ax, edgecolor='C0', facecolor='0.92',
                                    fill=True, lw=2)

        # Unit vectors (in pixels) along and across the long axis, which
        # points theta East of North
        center = np.array((22.5, 22.5))
        angle = np.deg2rad(theta)
        along = np.array((-np.sin(angle), np.cos(angle)))
        across = np.array((-along[1], along[0]))

        arrow = {'arrowstyle': '<->'}
        ax.annotate('', xy=center - 14 * along, xytext=center + 14 * along,
                    arrowprops=arrow)
        ax.annotate('', xy=center - 5 * across, xytext=center + 5 * across,
                    arrowprops=arrow)
        text = {'rotation': theta - 90, 'rotation_mode': 'anchor',
                'ha': 'center', 'va': 'center'}
        ax.text(*(center - 7 * along + 2 * across), 'length', **text)
        ax.text(*(center - 2.6 * across - 4 * along), 'width', **text)

        # Mark the position angle from North
        ax.plot((22.5, 22.5), (22.5, 42), color='gray', ls='--')
        axis_end = center + 19 * along
        ax.plot((center[0], axis_end[0]), (center[1], axis_end[1]),
                color='gray', ls='--')
        ax.add_patch(Arc(center, 34, 34, theta1=90, theta2=90 + theta,
                         color='gray'))
        ax.text(22.5, 43, 'North', ha='center')
        ax.text(18.5, 41, 'theta', ha='center')
    """

    _params = ('positions', 'length', 'width', 'theta')
    _ordered_pairs_inclusive = (('width', 'length'),)
    positions = SkyCoordPositions('The center position(s) in sky coordinates.')
    length = PositiveScalarAngle('The full length in angular units, tip to '
                                 'tip.')
    width = PositiveScalarAngle('The full width in angular units.')
    theta = ScalarAngle('The position angle (in angular units) of the '
                        'pill long axis.')

    def __init__(self, positions, length, width, *, theta=0.0 * u.deg):
        self.positions = positions
        self.length = length
        self.width = width
        self.theta = theta

    def to_pixel(self, wcs):
        """
        Convert the aperture to a `PillAperture` object defined in
        pixel coordinates.

        Parameters
        ----------
        wcs : WCS object
            A world coordinate system (WCS) transformation that
            supports the `astropy shared interface for WCS
            <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_
            (e.g., `astropy.wcs.WCS`, `gwcs.wcs.WCS`). The WCS must be a
            two-dimensional celestial WCS.

        Returns
        -------
        aperture : `PillAperture` object
            A `PillAperture` object.

        See Also
        --------
        PillAperture.to_sky

        Notes
        -----
        The aperture shape parameters are converted using the local WCS
        properties (pixel scale, rotation angle) evaluated at the first
        aperture position. Because aperture objects require scalar shape
        parameters, only a single reference position is used for the
        conversion. For apertures with multiple positions used with a
        WCS that has spatially-varying distortions, this may produce
        inaccurate results for positions far from the first position.

        The converted length is raised to the converted width when the
        WCS would make it smaller. This can happen when the length is
        equal or close to the width and the WCS has unequal pixel
        scales or shear. The round trip between pixel and sky
        apertures is then not preserved.
        """
        validate_wcs(wcs)

        xpos, ypos = wcs.world_to_pixel(self.positions)
        positions = np.transpose((xpos, ypos))

        skypos = self.positions if self.isscalar else self.positions[0]
        first_pixcoord = tuple(np.atleast_2d(positions)[0])
        _, pix_length, pix_width, pix_angle = sky_shape_to_pixel_svd(
            wcs, skypos,
            self.length.to_value(u.arcsec),
            self.width.to_value(u.arcsec),
            self._theta_rad, pixcoord=first_pixcoord)

        return PillAperture(positions=positions,
                            length=max(pix_length, pix_width),
                            width=pix_width, theta=pix_angle)


class SkyPillAnnulus(_PillAnnulusMixin, _RotatableApertureMixin,
                     SkyAperture):
    """
    A pill-shaped annulus aperture defined in sky coordinates.

    The annulus is the region between an inner pill and a larger outer
    pill. Both pills share the same center, orientation, and straight
    section, so the annulus has a constant thickness of ``(length_out -
    length_in) / 2``. The outer width is derived as ``width_in +
    (length_out - length_in)``. The aperture has a single fixed
    size/shape, but it can have multiple positions (see the
    ``positions`` input).

    Parameters
    ----------
    positions : `~astropy.coordinates.SkyCoord`
        The celestial coordinates of the aperture center(s). This can be
        either scalar coordinates or an array of coordinates.

    length_in : scalar `~astropy.units.Quantity`
        The full length of the inner pill in angular units, measured
        from tip to tip. For ``theta=0`` the long axis is along the
        North-South axis. It must be greater than or equal to
        ``width_in``.

    length_out : scalar `~astropy.units.Quantity`
        The full length of the outer pill in angular units, measured
        from tip to tip. It must be greater than ``length_in``.

    width_in : scalar `~astropy.units.Quantity`
        The full width of the inner pill in angular units, which is
        also the diameter of its semicircular ends. For ``theta=0`` the
        width is along the East-West axis.

    theta : scalar `~astropy.units.Quantity`, optional
        The position angle (in angular units) of the pill "long axis",
        measured from North (PA=0) toward East. This is counterclockwise
        on an image displayed with North up and East to the left. North
        and East are the directions of increasing latitude and longitude
        in the coordinate frame of ``positions`` (e.g., ICRS or
        Galactic). When the aperture is converted to pixels with a WCS
        whose celestial frame differs from that frame, the angle is
        converted to the equivalent angle in the WCS frame, so the
        aperture keeps the same orientation on the sky.

    Raises
    ------
    TypeError : `TypeError`
        If any of ``length_in``, ``length_out``, or ``width_in`` is
        not a `~astropy.units.Quantity`.

    ValueError : `ValueError`
        If any of ``length_in``, ``length_out``, or ``width_in`` is not
        positive, if ``length_in`` is not less than ``length_out``, or
        if ``length_in`` is less than ``width_in``.

    See Also
    --------
    PillAperture, PillAnnulus, SkyPillAperture

    Examples
    --------
    >>> from astropy.coordinates import SkyCoord
    >>> import astropy.units as u
    >>> from photutils.aperture import SkyPillAnnulus
    >>> positions = SkyCoord(ra=[10.0, 20.0], dec=[30.0, 40.0], unit='deg')
    >>> aper = SkyPillAnnulus(positions, 0.8*u.arcsec, 1.2*u.arcsec,
    ...                       0.2*u.arcsec)

    The following plot shows the ``length_in``, ``width_in``,
    ``length_out``, and ``theta`` of a sky pill annulus. The position
    angle ``theta`` is measured from North toward East:

    .. plot::

        import astropy.units as u
        import matplotlib.pyplot as plt
        import numpy as np
        from astropy.coordinates import SkyCoord
        from astropy.wcs import WCS
        from matplotlib.patches import Arc
        from photutils.aperture import SkyPillAnnulus

        # Create a simple WCS with North up, East to the left, and
        # 0.1 arcsec pixels
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        wcs.wcs.crval = [150.0, 2.0]
        wcs.wcs.crpix = [23.5, 23.5]
        wcs.wcs.cdelt = [-0.1 / 3600, 0.1 / 3600]

        position = SkyCoord(150.0, 2.0, unit='deg')
        theta = 30.0  # degrees
        annulus = SkyPillAnnulus(position, length_in=2.6 * u.arcsec,
                                 length_out=3.4 * u.arcsec,
                                 width_in=1.2 * u.arcsec, theta=theta * u.deg)

        fig = plt.figure(figsize=(5, 5), layout='constrained')
        ax = fig.add_subplot(projection=wcs, aspect='equal')
        ax.set_xlim(-0.5, 45.5)
        ax.set_ylim(-0.5, 45.5)
        ax.set_xlabel('Right Ascension')
        ax.set_ylabel('Declination')
        ax.coords[0].set_ticks(number=3)
        ax.coords.grid(color='gray', ls=':')
        annulus.to_pixel(wcs).plot(ax=ax, edgecolor='C0', facecolor='0.92',
                                   fill=True, lw=2)

        # Unit vectors (in pixels) along and across the long axis, which
        # points theta East of North
        center = np.array((22.5, 22.5))
        angle = np.deg2rad(theta)
        along = np.array((-np.sin(angle), np.cos(angle)))
        across = np.array((-along[1], along[0]))

        arrow = {'arrowstyle': '<->'}
        ax.annotate('', xy=center - 13 * along, xytext=center + 13 * along,
                    arrowprops=arrow)
        ax.annotate('', xy=center - 6 * across, xytext=center + 6 * across,
                    arrowprops=arrow)
        offset = center + 11.5 * across
        ax.annotate('', xy=offset - 17 * along, xytext=offset + 17 * along,
                    arrowprops=arrow)
        text = {'rotation': theta - 90, 'rotation_mode': 'anchor',
                'ha': 'center', 'va': 'center'}
        ax.text(*(center - 6.5 * along + 2 * across), 'length_in', **text)
        ax.text(*(center - 3 * across - 4.5 * along), 'width_in', **text)
        ax.text(*(offset + 2 * across), 'length_out', **text)

        # Mark the position angle from North
        ax.plot((22.5, 22.5), (22.5, 43), color='gray', ls='--')
        axis_end = center + 20.5 * along
        ax.plot((center[0], axis_end[0]), (center[1], axis_end[1]),
                color='gray', ls='--')
        ax.add_patch(Arc(center, 37, 37, theta1=90, theta2=90 + theta,
                         color='gray'))
        ax.text(22.5, 44, 'North', ha='center')
        ax.text(17.3, 42, 'theta', ha='center')
    """

    _params = ('positions', 'length_in', 'length_out', 'width_in', 'theta')
    _ordered_pairs = (('length_in', 'length_out'),)
    _ordered_pairs_inclusive = (('width_in', 'length_in'),)
    positions = SkyCoordPositions('The center position(s) in sky coordinates.')
    length_in = PositiveScalarAngle('The inner full length in angular '
                                    'units, tip to tip.')
    length_out = PositiveScalarAngle('The outer full length in angular '
                                     'units, tip to tip.')
    width_in = PositiveScalarAngle('The inner full width in angular '
                                   'units.')
    theta = ScalarAngle('The position angle (in angular units) of the '
                        'pill long axis.')

    def __init__(self, positions, length_in, length_out, width_in, *,
                 theta=0.0 * u.deg):
        self.positions = positions
        self.length_in = length_in
        self.length_out = length_out
        self.width_in = width_in
        self.theta = theta

    def to_pixel(self, wcs):
        """
        Convert the aperture to a `PillAnnulus` object defined in
        pixel coordinates.

        Parameters
        ----------
        wcs : WCS object
            A world coordinate system (WCS) transformation that
            supports the `astropy shared interface for WCS
            <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_
            (e.g., `astropy.wcs.WCS`, `gwcs.wcs.WCS`). The WCS must be a
            two-dimensional celestial WCS.

        Returns
        -------
        aperture : `PillAnnulus` object
            A `PillAnnulus` object.

        See Also
        --------
        PillAnnulus.to_sky

        Notes
        -----
        The aperture shape parameters are converted using the local WCS
        properties (pixel scale, rotation angle) evaluated at the first
        aperture position. Because aperture objects require scalar shape
        parameters, only a single reference position is used for the
        conversion. For apertures with multiple positions used with a
        WCS that has spatially-varying distortions, this may produce
        inaccurate results for positions far from the first position.

        The inner pill is converted like a pill aperture. The
        thickness is scaled by the ratio of the converted inner width
        to the inner width, which is the scale across the long axis.
        The inverse conversion then recovers the outer length.

        The converted inner length is raised to the converted inner
        width when the WCS would make it smaller. This can happen when
        the length is equal or close to the width and the WCS has
        unequal pixel scales or shear. The round trip between pixel and
        sky apertures is then not preserved.
        """
        validate_wcs(wcs)

        xpos, ypos = wcs.world_to_pixel(self.positions)
        positions = np.transpose((xpos, ypos))

        skypos = self.positions if self.isscalar else self.positions[0]
        first_pixcoord = tuple(np.atleast_2d(positions)[0])
        width_in = self.width_in.to_value(u.arcsec)
        _, pix_length, pix_width, pix_angle = sky_shape_to_pixel_svd(
            wcs, skypos, self.length_in.to_value(u.arcsec), width_in,
            self._theta_rad, pixcoord=first_pixcoord)

        length_in = max(pix_length, pix_width)
        scale = pix_width / width_in
        length_diff = (self.length_out - self.length_in).to_value(u.arcsec)
        return PillAnnulus(positions=positions, length_in=length_in,
                           length_out=length_in + length_diff * scale,
                           width_in=pix_width, theta=pix_angle)
