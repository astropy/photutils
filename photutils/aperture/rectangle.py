# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Rectangular and rectangular-annulus apertures in both pixel and sky
coordinates.
"""

import math
from functools import cached_property

import astropy.units as u
import numpy as np
from astropy.coordinates import Angle

from photutils.aperture._batch_photometry import (SHAPE_RECTANGLE,
                                                  SHAPE_RECTANGULAR_ANNULUS)
from photutils.aperture.attributes import (PixelPositions, PositiveScalar,
                                           PositiveScalarAngle, ScalarAngle,
                                           ScalarAngleOrValue,
                                           SkyCoordPositions)
from photutils.aperture.core import (PixelAperture, SkyAperture,
                                     _enable_batch_photometry,
                                     _RotatableApertureMixin,
                                     _update_method_subpixels_docstring)
from photutils.aperture.mask import ApertureMask
from photutils.aperture.polygon import PolygonAperture, SkyPolygonAperture
from photutils.geometry import rectangular_overlap_grid
from photutils.utils._deprecation import (deprecated,
                                          deprecated_positional_kwargs)
from photutils.utils._wcs_helpers import (pixel_shape_to_sky_svd,
                                          sky_shape_to_pixel_svd, validate_wcs)

__all__ = [
    'RectangularAnnulus',
    'RectangularAperture',
    'RectangularMaskMixin',
    'SkyRectangularAnnulus',
    'SkyRectangularAperture',
]


def _rectangular_polygon_offsets(half_x, half_y, theta):
    """
    Compute the four corner offsets of a rectangle with half-extents
    ``half_x`` and ``half_y`` along the unrotated first and second
    coordinate axes, rotated by ``theta`` (in radians).

    The corners are ordered counterclockwise in the unrotated frame.

    Parameters
    ----------
    half_x : float
        Half of the rectangle width along the unrotated first coordinate
        axis.

    half_y : float
        Half of the rectangle height along the unrotated second
        coordinate axis.

    theta : float
        The rotation angle in radians from the unrotated first
        coordinate axis.

    Returns
    -------
    offsets : 2D `~numpy.ndarray`
        The four corner offsets of the rectangle, shape (4, 2).
    """
    corners = np.array([[-half_x, -half_y], [half_x, -half_y],
                        [half_x, half_y], [-half_x, half_y]])
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    rot_mat = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
    return corners @ rot_mat.T


@deprecated('3.0', until='4.0')
class RectangularMaskMixin:  # pragma: no cover
    """
    Mixin class to create masks for rectangular or rectangular-annulus
    aperture objects.
    """

    @_update_method_subpixels_docstring
    def to_mask(self, method='exact', subpixels=5):
        """
        Return a mask for the aperture.

        Parameters
        ----------
        <method_subpixels_descriptions>

        Returns
        -------
        mask : `~photutils.aperture.ApertureMask` or list of \
                `~photutils.aperture.ApertureMask`
            A mask for the aperture. If the aperture is scalar then
            a single `~photutils.aperture.ApertureMask` is returned,
            otherwise a list of `~photutils.aperture.ApertureMask` is
            returned.
        """
        use_exact, subpixels = self._translate_mask_method(method, subpixels)

        if hasattr(self, 'w'):
            w = self.w
            h = self.h
        elif hasattr(self, 'w_out'):  # annulus
            w = self.w_out
            h = self.h_out
        else:
            msg = 'Cannot determine the aperture width and height'
            raise ValueError(msg)

        masks = []
        for bbox, edges in zip(self._bbox, self._centered_edges, strict=True):
            ny, nx = bbox.shape
            mask = rectangular_overlap_grid(edges[0], edges[1], edges[2],
                                            edges[3], nx, ny, w, h,
                                            self._theta_rad, use_exact,
                                            subpixels)

            # Subtract the inner rectangle for an annulus
            if hasattr(self, 'w_in'):
                mask -= rectangular_overlap_grid(edges[0], edges[1], edges[2],
                                                 edges[3], nx, ny, self.w_in,
                                                 self.h_in, self._theta_rad,
                                                 use_exact, subpixels)

            masks.append(ApertureMask(mask, bbox))

        if self.isscalar:
            return masks[0]

        return masks

    @staticmethod
    def _calc_extents(width, height, theta_rad):
        """
        Calculate half of the bounding box extents of a rectangle.
        """
        return _calc_rectangle_extents(width, height, theta_rad)

    @staticmethod
    def _lower_left_positions(positions, width, height, theta_rad):
        """
        Calculate lower-left positions from the input center positions.

        Used for creating a `~matplotlib.patches.Rectangle` patch for
        the aperture.
        """
        return _calc_lower_left_positions(positions, width, height, theta_rad)


def _calc_rectangle_extents(width, height, theta_rad):
    """
    Calculate half of the bounding box extents of a rectangle.
    """
    half_width = width / 2.0
    half_height = height / 2.0
    sin_theta = math.sin(theta_rad)
    cos_theta = math.cos(theta_rad)
    x_extent1 = abs((half_width * cos_theta) - (half_height * sin_theta))
    x_extent2 = abs((half_width * cos_theta) + (half_height * sin_theta))
    y_extent1 = abs((half_width * sin_theta) + (half_height * cos_theta))
    y_extent2 = abs((half_width * sin_theta) - (half_height * cos_theta))
    x_extent = max(x_extent1, x_extent2)
    y_extent = max(y_extent1, y_extent2)

    return x_extent, y_extent


def _calc_lower_left_positions(positions, width, height, theta_rad):
    """
    Calculate lower-left positions from the input center positions.

    Used for creating a `~matplotlib.patches.Rectangle` patch for the
    aperture.
    """
    half_width = width / 2.0
    half_height = height / 2.0
    sin_theta = math.sin(theta_rad)
    cos_theta = math.cos(theta_rad)
    xshift = (half_height * sin_theta) - (half_width * cos_theta)
    yshift = -(half_height * cos_theta) - (half_width * sin_theta)

    return np.atleast_2d(positions) + np.array([xshift, yshift])


@_enable_batch_photometry
class RectangularAperture(_RotatableApertureMixin, PixelAperture):
    """
    A rectangular aperture defined in pixel coordinates.

    The aperture has a single fixed size/shape, but it can have multiple
    positions (see the ``positions`` input).

    Parameters
    ----------
    positions : array_like
        The pixel coordinates of the aperture center(s) in one of the
        following formats:

        * single ``(x, y)`` pair as a tuple, list, or `~numpy.ndarray`
        * tuple, list, or `~numpy.ndarray` of ``(x, y)`` pairs

    w : float
        The full width of the rectangle in pixels. For ``theta=0`` the
        width side is along the x-axis.

    h : float
        The full height of the rectangle in pixels. For ``theta=0`` the
        height side is along the y-axis.

    theta : float or `~astropy.units.Quantity`, optional
        The rotation angle as an angular quantity
        (`~astropy.units.Quantity` or `~astropy.coordinates.Angle`) or
        value in radians (as a float) from the positive x-axis. The
        rotation angle increases counterclockwise.

    Raises
    ------
    ValueError : `ValueError`
        If either width (``w``) or height (``h``) is not positive.

    See Also
    --------
    RectangularAnnulus, SkyRectangularAperture, SkyRectangularAnnulus

    Examples
    --------
    >>> from astropy.coordinates import Angle
    >>> from photutils.aperture import RectangularAperture

    >>> theta = Angle(80, 'deg')
    >>> aper = RectangularAperture([10.0, 20.0], 5.0, 3.0)
    >>> aper = RectangularAperture((10.0, 20.0), 5.0, 3.0, theta=theta)

    >>> pos1 = (10.0, 20.0)  # (x, y)
    >>> pos2 = (30.0, 40.0)
    >>> pos3 = (50.0, 60.0)
    >>> aper = RectangularAperture([pos1, pos2, pos3], 5.0, 3.0)
    >>> aper = RectangularAperture((pos1, pos2, pos3), 5.0, 3.0, theta=theta)
    """

    _params = ('positions', 'w', 'h', 'theta')
    positions = PixelPositions('The center pixel position(s).')
    w = PositiveScalar('The full width in pixels.')
    h = PositiveScalar('The full height in pixels.')
    theta = ScalarAngleOrValue('The counterclockwise rotation angle as an '
                               'angular Quantity or a value in radians from '
                               'the positive x-axis.')

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def __init__(self, positions, w, h, theta=0.0):
        self.positions = positions
        self.w = w
        self.h = h
        self.theta = theta

    @cached_property
    def _xy_extents(self):
        """
        The half-width and half-height of the bounding box of the
        rectangle.
        """
        return _calc_rectangle_extents(self.w, self.h, self._theta_rad)

    def _batch_shape_params(self):
        return SHAPE_RECTANGLE, (self.w, self.h, self._theta_rad)

    @cached_property
    def area(self):
        """
        The exact geometric area of the aperture shape.
        """
        return self.w * self.h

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

        xy_positions, patch_kwargs = self._define_patch_params(origin=origin,
                                                               **kwargs)
        xy_positions = _calc_lower_left_positions(xy_positions, self.w,
                                                  self.h, self._theta_rad)

        angle = self.theta.to_value(u.deg)
        patches = [mpatches.Rectangle(xy_position, self.w, self.h,
                                      angle=angle, **patch_kwargs)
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
        return rectangular_overlap_grid(edges[0], edges[1], edges[2],
                                        edges[3], nx, ny, self.w,
                                        self.h, self._theta_rad,
                                        use_exact, subpixels)

    def to_sky(self, wcs):
        """
        Convert the aperture to a `SkyRectangularAperture` object
        defined in celestial coordinates.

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
        aperture : `SkyRectangularAperture` object
            A `SkyRectangularAperture` object.

        See Also
        --------
        SkyRectangularAperture.to_pixel

        Notes
        -----
        The aperture shape parameters are converted using the local WCS
        properties (pixel scale, rotation angle) evaluated at the first
        aperture position. Because aperture objects require scalar shape
        parameters, only a single reference position is used for the
        conversion. For apertures with multiple positions used with a
        WCS that has spatially-varying distortions, this may produce
        inaccurate results for positions far from the first position.
        """
        validate_wcs(wcs)

        xpos, ypos = np.transpose(self.positions)
        positions = wcs.pixel_to_world(xpos, ypos)

        first_pos = np.atleast_2d(self.positions)[0]
        pixcoord = (float(first_pos[0]), float(first_pos[1]))
        sky_w, sky_h, sky_angle = pixel_shape_to_sky_svd(
            wcs, pixcoord, self.w, self.h, self._theta_rad)

        width = Angle(sky_w, 'arcsec')
        height = Angle(sky_h, 'arcsec')
        return SkyRectangularAperture(positions=positions, w=width, h=height,
                                      theta=sky_angle)

    def to_polygon(self):
        """
        Return a `~photutils.aperture.PolygonAperture` with the four
        corners of this rectangle as its vertices.

        Returns
        -------
        aperture : `~photutils.aperture.PolygonAperture`
            A polygon aperture exactly equivalent to the rectangle.
        """
        offsets = _rectangular_polygon_offsets(
            0.5 * self.w, 0.5 * self.h, self.theta.to_value(u.radian))
        return PolygonAperture._from_simple_offsets(self.positions, offsets)


@_enable_batch_photometry
class RectangularAnnulus(_RotatableApertureMixin, PixelAperture):
    r"""
    A rectangular annulus aperture defined in pixel coordinates.

    The aperture has a single fixed size/shape, but it can have multiple
    positions (see the ``positions`` input).

    Parameters
    ----------
    positions : array_like
        The pixel coordinates of the aperture center(s) in one of the
        following formats:

        * single ``(x, y)`` pair as a tuple, list, or `~numpy.ndarray`
        * tuple, list, or `~numpy.ndarray` of ``(x, y)`` pairs

    w_in : float
        The inner full width of the rectangular annulus in pixels. For
        ``theta=0`` the width side is along the x-axis.

    w_out : float
        The outer full width of the rectangular annulus in pixels. For
        ``theta=0`` the width side is along the x-axis.

    h_out : float
        The outer full height of the rectangular annulus in pixels.

    h_in : float or `None`, optional
        The inner full height of the rectangular annulus in pixels. If
        `None`, then the inner full height is calculated as:

        .. math::

            h_{in} = h_{out} \left(\frac{w_{in}}{w_{out}}\right)

        For ``theta=0`` the height side is along the y-axis.

    theta : float or `~astropy.units.Quantity`, optional
        The rotation angle as an angular quantity
        (`~astropy.units.Quantity` or `~astropy.coordinates.Angle`) or
        value in radians (as a float) from the positive x-axis. The
        rotation angle increases counterclockwise.

    Raises
    ------
    ValueError : `ValueError`
        If the inner width (``w_in``) is not less than the outer width
        (``w_out``), or if the inner height (``h_in``), when given, is
        not less than the outer height (``h_out``).

    ValueError : `ValueError`
        If any of the widths or heights (``w_in``, ``w_out``, ``h_in``,
        or ``h_out``) is not positive.

    See Also
    --------
    RectangularAperture, SkyRectangularAperture, SkyRectangularAnnulus

    Examples
    --------
    >>> from astropy.coordinates import Angle
    >>> from photutils.aperture import RectangularAnnulus

    >>> theta = Angle(80, 'deg')
    >>> aper = RectangularAnnulus([10.0, 20.0], 3.0, 8.0, 5.0)
    >>> aper = RectangularAnnulus((10.0, 20.0), 3.0, 8.0, 5.0, theta=theta)

    >>> pos1 = (10.0, 20.0)  # (x, y)
    >>> pos2 = (30.0, 40.0)
    >>> pos3 = (50.0, 60.0)
    >>> aper = RectangularAnnulus([pos1, pos2, pos3], 3.0, 8.0, 5.0)
    >>> aper = RectangularAnnulus((pos1, pos2, pos3), 3.0, 8.0, 5.0,
    ...                           theta=theta)
    """

    _params = ('positions', 'w_in', 'w_out', 'h_in', 'h_out', 'theta')
    _ordered_pairs = (('w_in', 'w_out'), ('h_in', 'h_out'))
    positions = PixelPositions('The center pixel position(s).')
    w_in = PositiveScalar('The inner full width in pixels.')
    w_out = PositiveScalar('The outer full width in pixels.')
    h_in = PositiveScalar('The inner full height in pixels.')
    h_out = PositiveScalar('The outer full height in pixels.')
    theta = ScalarAngleOrValue('The counterclockwise rotation angle as an '
                               'angular Quantity or a value in radians from '
                               'the positive x-axis.')

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def __init__(self, positions, w_in, w_out, h_out, h_in=None, theta=0.0):
        self.positions = positions
        self.w_in = w_in
        self.w_out = w_out
        self.h_out = h_out

        if h_in is None:
            h_in = self.w_in * self.h_out / self.w_out
        self.h_in = h_in

        self.theta = theta

    @cached_property
    def _xy_extents(self):
        """
        The half-width and half-height of the bounding box of the outer
        rectangle.
        """
        return _calc_rectangle_extents(self.w_out, self.h_out, self._theta_rad)

    def _batch_shape_params(self):
        return SHAPE_RECTANGULAR_ANNULUS, (self.w_in, self.h_in, self.w_out,
                                           self.h_out, self._theta_rad)

    @cached_property
    def area(self):
        """
        The exact geometric area of the aperture shape.
        """
        return self.w_out * self.h_out - self.w_in * self.h_in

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

        xy_positions, patch_kwargs = self._define_patch_params(origin=origin,
                                                               **kwargs)
        inner_xy_positions = _calc_lower_left_positions(xy_positions,
                                                        self.w_in,
                                                        self.h_in,
                                                        self._theta_rad)
        outer_xy_positions = _calc_lower_left_positions(xy_positions,
                                                        self.w_out,
                                                        self.h_out,
                                                        self._theta_rad)

        patches = []
        angle = self.theta.to_value(u.deg)
        for xy_in, xy_out in zip(inner_xy_positions, outer_xy_positions,
                                 strict=True):
            patch_inner = mpatches.Rectangle(xy_in, self.w_in, self.h_in,
                                             angle=angle)
            patch_outer = mpatches.Rectangle(xy_out, self.w_out, self.h_out,
                                             angle=angle)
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
        overlap = rectangular_overlap_grid(edges[0], edges[1], edges[2],
                                           edges[3], nx, ny, self.w_out,
                                           self.h_out, self._theta_rad,
                                           use_exact, subpixels)
        overlap -= rectangular_overlap_grid(edges[0], edges[1], edges[2],
                                            edges[3], nx, ny, self.w_in,
                                            self.h_in, self._theta_rad,
                                            use_exact, subpixels)
        # Clip tiny negative values arising from floating-point noise in
        # the subtraction.
        np.maximum(overlap, 0.0, out=overlap)
        return overlap

    def to_sky(self, wcs):
        """
        Convert the aperture to a `SkyRectangularAnnulus` object defined
        in celestial coordinates.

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
        aperture : `SkyRectangularAnnulus` object
            A `SkyRectangularAnnulus` object.

        See Also
        --------
        SkyRectangularAnnulus.to_pixel

        Notes
        -----
        The aperture shape parameters are converted using the local WCS
        properties (pixel scale, rotation angle) evaluated at the first
        aperture position. Because aperture objects require scalar shape
        parameters, only a single reference position is used for the
        conversion. For apertures with multiple positions used with a
        WCS that has spatially-varying distortions, this may produce
        inaccurate results for positions far from the first position.

        Only the outer rectangle is converted with the WCS. The inner
        sides are the converted outer sides scaled by the input ratios
        ``w_in / w_out`` and ``h_in / h_out``, so the inner sides always
        remain smaller than the outer sides and the inner shape is
        recovered exactly by the inverse conversion. The annulus has a
        single rotation angle, which is that of the converted outer
        rectangle. If the WCS is sheared and the inner aspect ratio
        differs from the outer one, the inner rectangle of the returned
        annulus is an approximation of the converted inner rectangle,
        which would have a different orientation.
        """
        validate_wcs(wcs)

        xpos, ypos = np.transpose(self.positions)
        positions = wcs.pixel_to_world(xpos, ypos)

        first_pos = np.atleast_2d(self.positions)[0]
        pixcoord = (float(first_pos[0]), float(first_pos[1]))
        # Convert the outer rectangle. The inner sides keep their input
        # ratios to the outer sides, which keeps the annulus valid for
        # any WCS.
        sky_w, sky_h, sky_angle = pixel_shape_to_sky_svd(
            wcs, pixcoord, self.w_out, self.h_out, self._theta_rad)

        w_out = Angle(sky_w, 'arcsec')
        h_out = Angle(sky_h, 'arcsec')
        w_in = w_out * (self.w_in / self.w_out)
        h_in = h_out * (self.h_in / self.h_out)
        return SkyRectangularAnnulus(positions=positions, w_in=w_in,
                                     w_out=w_out, h_out=h_out,
                                     h_in=h_in, theta=sky_angle)


class SkyRectangularAperture(_RotatableApertureMixin, SkyAperture):
    """
    A rectangular aperture defined in sky coordinates.

    The aperture has a single fixed size/shape, but it can have multiple
    positions (see the ``positions`` input).

    Parameters
    ----------
    positions : `~astropy.coordinates.SkyCoord`
        The celestial coordinates of the aperture center(s). This can be
        either scalar coordinates or an array of coordinates.

    w : scalar `~astropy.units.Quantity`
        The full width of the rectangle in angular units. For
        ``theta=0`` the width side is along the North-South axis.

    h : scalar `~astropy.units.Quantity`
        The full height of the rectangle in angular units. For
        ``theta=0`` the height side is along the East-West axis.

    theta : scalar `~astropy.units.Quantity`, optional
        The position angle (in angular units) of the rectangle "width"
        side, measured from North (PA=0) toward East. This is
        counterclockwise on an image displayed with North up and East to
        the left. North and East are the directions of increasing
        latitude and longitude in the coordinate frame of ``positions``
        (e.g., ICRS or Galactic). When the aperture is converted to
        pixels with a WCS whose celestial frame differs from that frame,
        the angle is converted to the equivalent angle in the WCS frame,
        so the aperture keeps the same orientation on the sky.

    Raises
    ------
    TypeError : `TypeError`
        If either width (``w``) or height (``h``) is not a
        `~astropy.units.Quantity`.

    ValueError : `ValueError`
        If either width (``w``) or height (``h``) is not positive.

    See Also
    --------
    RectangularAperture, RectangularAnnulus, SkyRectangularAnnulus

    Examples
    --------
    >>> from astropy.coordinates import SkyCoord
    >>> import astropy.units as u
    >>> from photutils.aperture import SkyRectangularAperture
    >>> positions = SkyCoord(ra=[10.0, 20.0], dec=[30.0, 40.0], unit='deg')
    >>> aper = SkyRectangularAperture(positions, 1.0*u.arcsec, 0.5*u.arcsec)
    """

    _params = ('positions', 'w', 'h', 'theta')
    positions = SkyCoordPositions('The center position(s) in sky coordinates.')
    w = PositiveScalarAngle('The full width in angular units.')
    h = PositiveScalarAngle('The full height in angular units.')
    theta = ScalarAngle('The position angle (in angular units) of the '
                        'rectangle "width" side.')

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def __init__(self, positions, w, h, theta=0.0 * u.deg):
        self.positions = positions
        self.w = w
        self.h = h
        self.theta = theta

    def to_pixel(self, wcs):
        """
        Convert the aperture to a `RectangularAperture` object defined
        in pixel coordinates.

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
        aperture : `RectangularAperture` object
            A `RectangularAperture` object.

        See Also
        --------
        RectangularAperture.to_sky

        Notes
        -----
        The aperture shape parameters are converted using the local WCS
        properties (pixel scale, rotation angle) evaluated at the first
        aperture position. Because aperture objects require scalar shape
        parameters, only a single reference position is used for the
        conversion. For apertures with multiple positions used with a
        WCS that has spatially-varying distortions, this may produce
        inaccurate results for positions far from the first position.
        """
        validate_wcs(wcs)

        xpos, ypos = wcs.world_to_pixel(self.positions)
        positions = np.transpose((xpos, ypos))

        skypos = self.positions if self.isscalar else self.positions[0]
        first_pixcoord = tuple(np.atleast_2d(positions)[0])
        _, pix_w, pix_h, pix_angle = sky_shape_to_pixel_svd(
            wcs, skypos,
            self.w.to_value(u.arcsec),
            self.h.to_value(u.arcsec),
            self._theta_rad, pixcoord=first_pixcoord)

        return RectangularAperture(positions=positions, w=pix_w, h=pix_h,
                                   theta=pix_angle)

    def to_polygon(self):
        """
        Return a `~photutils.aperture.SkyPolygonAperture` with the four
        corners of this rectangle as its vertices.

        Returns
        -------
        aperture : `~photutils.aperture.SkyPolygonAperture`
            A sky polygon aperture exactly equivalent to the rectangle.
        """
        unit = self.w.unit
        # At theta=0, the width (w) is along +lat (North) and the height
        # (h) is along +lon, so the unrotated first axis uses the
        # half-height and the second axis uses the half-width. A
        # counterclockwise rotation in the (lon, lat) plane moves North
        # toward West, so the sign of the position angle is flipped.
        offsets = _rectangular_polygon_offsets(
            0.5 * self.h.to_value(unit), 0.5 * self.w.to_value(unit),
            -self.theta.to_value(u.radian)) * unit
        return SkyPolygonAperture._from_simple_offsets(self.positions, offsets)


class SkyRectangularAnnulus(_RotatableApertureMixin, SkyAperture):
    r"""
    A rectangular annulus aperture defined in sky coordinates.

    The aperture has a single fixed size/shape, but it can have multiple
    positions (see the ``positions`` input).

    Parameters
    ----------
    positions : `~astropy.coordinates.SkyCoord`
        The celestial coordinates of the aperture center(s). This can be
        either scalar coordinates or an array of coordinates.

    w_in : scalar `~astropy.units.Quantity`
        The inner full width of the rectangular annulus in angular
        units. For ``theta=0`` the width side is along the North-South
        axis.

    w_out : scalar `~astropy.units.Quantity`
        The outer full width of the rectangular annulus in angular
        units. For ``theta=0`` the width side is along the North-South
        axis.

    h_out : scalar `~astropy.units.Quantity`
        The outer full height of the rectangular annulus in angular
        units.

    h_in : scalar `~astropy.units.Quantity` or `None`, optional
        The inner full height of the rectangular annulus in angular
        units. If `None`, then the inner full height is calculated as:

        .. math::

            h_{in} = h_{out} \left(\frac{w_{in}}{w_{out}}\right)

        For ``theta=0`` the height side is along the East-West axis.

    theta : scalar `~astropy.units.Quantity`, optional
        The position angle (in angular units) of the rectangle "width"
        side, measured from North (PA=0) toward East. This is
        counterclockwise on an image displayed with North up and East to
        the left. North and East are the directions of increasing
        latitude and longitude in the coordinate frame of ``positions``
        (e.g., ICRS or Galactic). When the aperture is converted to
        pixels with a WCS whose celestial frame differs from that frame,
        the angle is converted to the equivalent angle in the WCS frame,
        so the aperture keeps the same orientation on the sky.

    Raises
    ------
    TypeError : `TypeError`
        If any of the widths or heights (``w_in``, ``w_out``, ``h_in``,
        or ``h_out``) is not a `~astropy.units.Quantity`.

    ValueError : `ValueError`
        If the inner width (``w_in``) is not less than the outer width
        (``w_out``), or if the inner height (``h_in``), when given, is
        not less than the outer height (``h_out``).

    ValueError : `ValueError`
        If any of the widths or heights (``w_in``, ``w_out``, ``h_in``,
        or ``h_out``) is not positive.

    See Also
    --------
    RectangularAperture, RectangularAnnulus, SkyRectangularAperture

    Examples
    --------
    >>> from astropy.coordinates import SkyCoord
    >>> import astropy.units as u
    >>> from photutils.aperture import SkyRectangularAnnulus
    >>> positions = SkyCoord(ra=[10.0, 20.0], dec=[30.0, 40.0], unit='deg')
    >>> aper = SkyRectangularAnnulus(positions, 3.0*u.arcsec, 8.0*u.arcsec,
    ...                              5.0*u.arcsec)
    """

    _params = ('positions', 'w_in', 'w_out', 'h_in', 'h_out', 'theta')
    _ordered_pairs = (('w_in', 'w_out'), ('h_in', 'h_out'))
    positions = SkyCoordPositions('The center position(s) in sky coordinates.')
    w_in = PositiveScalarAngle('The inner full width in angular units.')
    w_out = PositiveScalarAngle('The outer full width in angular units.')
    h_in = PositiveScalarAngle('The inner full height in angular units.')
    h_out = PositiveScalarAngle('The outer full height in angular units.')
    theta = ScalarAngle('The position angle (in angular units) of the '
                        'rectangle "width" side.')

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def __init__(self, positions, w_in, w_out, h_out, h_in=None,
                 theta=0.0 * u.deg):
        self.positions = positions
        self.w_in = w_in
        self.w_out = w_out
        self.h_out = h_out

        if h_in is None:
            h_in = self.w_in * self.h_out / self.w_out
        self.h_in = h_in

        self.theta = theta

    def to_pixel(self, wcs):
        """
        Convert the aperture to a `RectangularAnnulus` object defined in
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
        aperture : `RectangularAnnulus` object
            A `RectangularAnnulus` object.

        See Also
        --------
        RectangularAnnulus.to_sky

        Notes
        -----
        The aperture shape parameters are converted using the local WCS
        properties (pixel scale, rotation angle) evaluated at the first
        aperture position. Because aperture objects require scalar shape
        parameters, only a single reference position is used for the
        conversion. For apertures with multiple positions used with a
        WCS that has spatially-varying distortions, this may produce
        inaccurate results for positions far from the first position.

        Only the outer rectangle is converted with the WCS. The inner
        sides are the converted outer sides scaled by the input ratios
        ``w_in / w_out`` and ``h_in / h_out``, so the inner sides always
        remain smaller than the outer sides and the inner shape is
        recovered exactly by the inverse conversion. The annulus has a
        single rotation angle, which is that of the converted outer
        rectangle. If the WCS is sheared and the inner aspect ratio
        differs from the outer one, the inner rectangle of the returned
        annulus is an approximation of the converted inner rectangle,
        which would have a different orientation.
        """
        validate_wcs(wcs)

        xpos, ypos = wcs.world_to_pixel(self.positions)
        positions = np.transpose((xpos, ypos))

        skypos = self.positions if self.isscalar else self.positions[0]
        first_pixcoord = tuple(np.atleast_2d(positions)[0])
        # Convert the outer rectangle. The inner sides keep their input
        # ratios to the outer sides, which keeps the annulus valid for
        # any WCS.
        w_out_arcsec = self.w_out.to_value(u.arcsec)
        h_out_arcsec = self.h_out.to_value(u.arcsec)
        _, w_out, h_out, pix_angle = sky_shape_to_pixel_svd(
            wcs, skypos, w_out_arcsec, h_out_arcsec, self._theta_rad,
            pixcoord=first_pixcoord)

        w_in = w_out * (self.w_in.to_value(u.arcsec) / w_out_arcsec)
        h_in = h_out * (self.h_in.to_value(u.arcsec) / h_out_arcsec)
        return RectangularAnnulus(positions=positions, w_in=w_in,
                                  w_out=w_out, h_out=h_out,
                                  h_in=h_in, theta=pix_angle)
