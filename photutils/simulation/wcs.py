# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for making example WCS objects.
"""

import astropy.units as u
import numpy as np
from astropy import coordinates as coord
from astropy.coordinates import Galactic, SkyCoord
from astropy.modeling import models
from astropy.wcs import WCS

from photutils.utils._validation import as_pair, validate_number

__all__ = ['make_gwcs', 'make_wcs']

__doctest_requires__ = {'make_gwcs': ['gwcs']}


def make_wcs(shape, *, sky_center=None, pixel_scale=0.1 * u.arcsec,
             position_angle=0 * u.deg):
    """
    Create a simple celestial `~astropy.wcs.WCS` object in either the
    ICRS or Galactic coordinate frame.

    Parameters
    ----------
    shape : 2-tuple of int or int
        The (ny, nx) shape of the 2D array to be used with the output
        `~astropy.wcs.WCS` object. If a single integer is provided, it is
        used for both dimensions.

    sky_center : `~astropy.coordinates.SkyCoord` or `None`, optional
        The sky position of the reference pixel at the center of the
        image. If its frame is Galactic, the output WCS is in the
        Galactic frame. Otherwise, the position is converted to ICRS and
        the output WCS is in the ICRS frame. If `None`, the reference
        position is (RA, Dec) = (0, 0) degrees in the ICRS frame.

    pixel_scale : `~astropy.units.Quantity`, optional
        The pixel scale, as a positive angle (e.g., ``0.1 * u.arcsec``)
        or angle per pixel (e.g., ``0.1 * u.arcsec / u.pix``).

    position_angle : `~astropy.units.Quantity`, optional
        The position angle of the image +y axis, measured from north
        through east. For a position angle of 0 degrees, north is along
        +y and east is along -x. North and east are the directions of
        increasing latitude and longitude in the frame of the output
        WCS, e.g., of Galactic latitude and longitude for a Galactic
        WCS.

    Returns
    -------
    wcs : `astropy.wcs.WCS` object
        The world coordinate system (WCS) transformation. Its
        ``array_shape`` is ``shape``.

    Raises
    ------
    TypeError
        If ``shape`` is not an integer or a pair of integers, if
        ``sky_center`` is not a `~astropy.coordinates.SkyCoord`, if
        ``pixel_scale`` is not an angle or angle per pixel
        `~astropy.units.Quantity`, or if ``position_angle`` is not an
        angle `~astropy.units.Quantity`.

    ValueError
        If ``shape`` does not have one or two elements, if a ``shape``
        value is smaller than 1, if ``sky_center`` is not a scalar, if
        ``pixel_scale`` or ``position_angle`` is not a finite scalar, or
        if ``pixel_scale`` is not positive.

    See Also
    --------
    make_gwcs

    Notes
    -----
    The `make_gwcs` function returns an equivalent WCS transformation to
    this one, but as a `gwcs.wcs.WCS` object.

    Examples
    --------
    >>> from photutils.simulation import make_wcs
    >>> shape = (100, 100)
    >>> wcs = make_wcs(shape)
    >>> print(wcs.wcs.crpix)
    [50.5 50.5]
    >>> print(wcs.wcs.crval)
    [0. 0.]
    >>> skycoord = wcs.pixel_to_world(42, 57)
    >>> print(skycoord)
    <SkyCoord (ICRS): (ra, dec) in deg
        (0.00020833, 0.00020833)>
    """
    shape = tuple(int(n) for n in as_pair('shape', shape, minimum=1))
    crval, cd_matrix, galactic = _celestial_parameters(sky_center, pixel_scale,
                                                       position_angle)

    wcs = WCS(naxis=2)
    wcs.pixel_shape = shape[::-1]  # (nx, ny)
    # The image center as 1-indexed (x, y)
    wcs.wcs.crpix = [(shape[1] + 1) / 2, (shape[0] + 1) / 2]
    wcs.wcs.crval = crval
    wcs.wcs.cunit = ['deg', 'deg']
    wcs.wcs.cd = cd_matrix
    # The FITS default is 0 for a reference position at the north pole,
    # which would rotate the image by 180 degrees
    wcs.wcs.lonpole = 180.0
    if not galactic:
        wcs.wcs.radesys = 'ICRS'
        wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    else:
        wcs.wcs.ctype = ['GLON-TAN', 'GLAT-TAN']

    return wcs


def make_gwcs(shape, *, sky_center=None, pixel_scale=0.1 * u.arcsec,
              position_angle=0 * u.deg):
    """
    Create a simple celestial gWCS object in either the ICRS or Galactic
    coordinate frame.

    This function requires the `gwcs
    <https://github.com/spacetelescope/gwcs>`_ package.

    Parameters
    ----------
    shape : 2-tuple of int or int
        The (ny, nx) shape of the 2D array to be used with the output
        `~gwcs.wcs.WCS` object. If a single integer is provided, it is
        used for both dimensions.

    sky_center : `~astropy.coordinates.SkyCoord` or `None`, optional
        The sky position of the reference pixel at the center of the
        image. If its frame is Galactic, the output WCS is in the
        Galactic frame. Otherwise, the position is converted to ICRS and
        the output WCS is in the ICRS frame. If `None`, the reference
        position is (RA, Dec) = (0, 0) degrees in the ICRS frame.

    pixel_scale : `~astropy.units.Quantity`, optional
        The pixel scale, as a positive angle (e.g., ``0.1 * u.arcsec``)
        or angle per pixel (e.g., ``0.1 * u.arcsec / u.pix``).

    position_angle : `~astropy.units.Quantity`, optional
        The position angle of the image +y axis, measured from north
        through east. For a position angle of 0 degrees, north is along
        +y and east is along -x. North and east are the directions of
        increasing latitude and longitude in the frame of the output
        WCS, e.g., of Galactic latitude and longitude for a Galactic
        WCS.

    Returns
    -------
    wcs : `gwcs.wcs.WCS` object
        The generalized world coordinate system (WCS) transformation.
        Its ``array_shape`` is ``shape``. It has no bounding box, so
        positions outside of the image are also transformed, as for
        `make_wcs`.

    Raises
    ------
    TypeError
        If ``shape`` is not an integer or a pair of integers, if
        ``sky_center`` is not a `~astropy.coordinates.SkyCoord`, if
        ``pixel_scale`` is not an angle or angle per pixel
        `~astropy.units.Quantity`, or if ``position_angle`` is not an
        angle `~astropy.units.Quantity`.

    ValueError
        If ``shape`` does not have one or two elements, if a ``shape``
        value is smaller than 1, if ``sky_center`` is not a scalar, if
        ``pixel_scale`` or ``position_angle`` is not a finite scalar, or
        if ``pixel_scale`` is not positive.

    See Also
    --------
    make_wcs

    Notes
    -----
    The `make_wcs` function returns an equivalent WCS transformation to
    this one, but as an `astropy.wcs.WCS` object.

    Examples
    --------
    >>> from photutils.simulation import make_gwcs
    >>> shape = (100, 100)
    >>> gwcs = make_gwcs(shape)
    >>> print(gwcs)
      From      Transform
    -------- ----------------
    detector linear_transform
        icrs             None
    >>> skycoord = gwcs.pixel_to_world(42, 57)
    >>> print(skycoord)
    <SkyCoord (ICRS): (ra, dec) in deg
        (0.00020833, 0.00020833)>
    """
    shape = tuple(int(n) for n in as_pair('shape', shape, minimum=1))
    crval, cd_matrix, galactic = _celestial_parameters(sky_center, pixel_scale,
                                                       position_angle)

    # gwcs is an optional dependency
    from gwcs import coordinate_frames as cf
    from gwcs import wcs as gwcs_wcs

    # The image center is at 0-indexed ((nx - 1) / 2, (ny - 1) / 2)
    shift_by_crpix = (models.Shift(-(shape[1] - 1) / 2)
                      & models.Shift(-(shape[0] - 1) / 2))

    rotation = models.AffineTransformation2D(cd_matrix, translation=[0, 0])
    rotation.inverse = models.AffineTransformation2D(
        np.linalg.inv(cd_matrix), translation=[0, 0])

    tan = models.Pix2Sky_TAN()
    celestial_rotation = models.RotateNative2Celestial(*crval, 180.0)

    det2sky = shift_by_crpix | rotation | tan | celestial_rotation
    det2sky.name = 'linear_transform'

    detector_frame = cf.Frame2D(name='detector', axes_names=('x', 'y'),
                                unit=(u.pix, u.pix))

    if galactic:
        sky_frame = cf.CelestialFrame(reference_frame=coord.Galactic(),
                                      name='galactic', unit=(u.deg, u.deg))
    else:
        sky_frame = cf.CelestialFrame(reference_frame=coord.ICRS(),
                                      name='icrs', unit=(u.deg, u.deg))

    pipeline = [(detector_frame, det2sky), (sky_frame, None)]
    wcs = gwcs_wcs.WCS(pipeline)
    wcs.pixel_shape = shape[::-1]  # (nx, ny)

    return wcs


def _celestial_parameters(sky_center, pixel_scale, position_angle):
    """
    Validate the sky keywords of `make_wcs` and `make_gwcs` and return
    the reference position, the CD matrix, and the output frame.

    Parameters
    ----------
    sky_center, pixel_scale, position_angle
        See `make_wcs`.

    Returns
    -------
    crval : list of float
        The reference position in degrees in the frame of the output
        WCS.

    cd_matrix : 2x2 `~numpy.ndarray`
        The CD matrix in degrees per pixel.

    galactic : bool
        Whether the output WCS is in the Galactic frame.

    Raises
    ------
    TypeError
        If ``sky_center`` is not a `~astropy.coordinates.SkyCoord`, if
        ``pixel_scale`` is not an angle or angle per pixel
        `~astropy.units.Quantity`, or if ``position_angle`` is not an
        angle `~astropy.units.Quantity`.

    ValueError
        If ``sky_center`` is not a scalar, if ``pixel_scale`` or
        ``position_angle`` is not a finite scalar, or if ``pixel_scale``
        is not positive.
    """
    galactic = False
    if sky_center is None:
        crval = [0.0, 0.0]
    else:
        if not isinstance(sky_center, SkyCoord):
            msg = 'sky_center must be a SkyCoord object'
            raise TypeError(msg)
        if not sky_center.isscalar:
            msg = 'sky_center must be a scalar SkyCoord'
            raise ValueError(msg)
        if isinstance(sky_center.frame, Galactic):
            galactic = True
            crval = [sky_center.l.deg, sky_center.b.deg]
        else:
            frame_coord = sky_center.icrs
            crval = [frame_coord.ra.deg, frame_coord.dec.deg]

    # A pixel scale in angle per pixel (e.g., arcsec / pix) is the angle
    # of one pixel
    if (isinstance(pixel_scale, u.Quantity)
            and pixel_scale.unit.is_equivalent(u.deg / u.pix)):
        pixel_scale = pixel_scale * u.pix
    elif (not isinstance(pixel_scale, u.Quantity)
          or pixel_scale.unit.physical_type != 'angle'):
        msg = 'pixel_scale must be an angle or angle per pixel Quantity'
        raise TypeError(msg)
    scale = validate_number(_angle_in_degrees(pixel_scale, 'pixel_scale'),
                            'pixel_scale')

    # The rotation angle of the CD matrix is the position angle of the
    # +y axis
    rho = np.deg2rad(_angle_in_degrees(position_angle, 'position_angle'))
    cd_matrix = np.array([[-scale * np.cos(rho), scale * np.sin(rho)],
                          [scale * np.sin(rho), scale * np.cos(rho)]])

    return crval, cd_matrix, galactic


def _angle_in_degrees(value, name):
    """
    Return the value in degrees of a scalar angle
    `~astropy.units.Quantity`.

    Parameters
    ----------
    value : `~astropy.units.Quantity`
        The angle.

    name : str
        The parameter name, used in error messages.

    Returns
    -------
    result : float
        The angle in degrees.

    Raises
    ------
    TypeError
        If ``value`` is not an angle `~astropy.units.Quantity`.

    ValueError
        If ``value`` is not a finite scalar.
    """
    if (not isinstance(value, u.Quantity)
            or value.unit.physical_type != 'angle'):
        msg = f'{name} must be an angle Quantity'
        raise TypeError(msg)
    if not value.isscalar or not np.isfinite(value):
        msg = f'{name} must be a finite scalar'
        raise ValueError(msg)
    return float(value.to_value(u.deg))
