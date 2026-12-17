# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the wcs module.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from numpy.testing import assert_allclose

from photutils.simulation import make_gwcs, make_wcs
from photutils.utils._optional_deps import HAS_GWCS

GALACTIC_COORD = SkyCoord(30.0, -40.0, unit='deg', frame='galactic')


def test_make_wcs():
    """
    Test the basic functionality of make_wcs.
    """
    shape = (100, 200)
    wcs = make_wcs(shape)

    assert wcs.pixel_shape == (200, 100)  # (nx, ny)
    assert wcs.array_shape == shape
    assert wcs.wcs.radesys == 'ICRS'
    assert wcs.wcs.ctype[0] == 'RA---TAN'
    assert wcs.wcs.ctype[1] == 'DEC--TAN'

    wcs = make_wcs(shape, sky_center=GALACTIC_COORD)
    assert wcs.wcs.ctype[0] == 'GLON-TAN'
    assert wcs.wcs.ctype[1] == 'GLAT-TAN'


@pytest.mark.skipif(not HAS_GWCS, reason='gwcs is required')
def test_make_gwcs():
    """
    Test the basic functionality of make_gwcs.
    """
    shape = (100, 200)

    wcs = make_gwcs(shape)
    assert wcs.pixel_n_dim == 2
    assert wcs.pixel_shape == (200, 100)  # (nx, ny)
    assert wcs.array_shape == shape
    assert wcs.bounding_box is None
    assert wcs.available_frames == ['detector', 'icrs']
    assert wcs.output_frame.name == 'icrs'
    assert wcs.output_frame.axes_names == ('lon', 'lat')

    wcs = make_gwcs(shape, sky_center=GALACTIC_COORD)
    assert wcs.pixel_n_dim == 2
    assert wcs.available_frames == ['detector', 'galactic']
    assert wcs.output_frame.name == 'galactic'
    assert wcs.output_frame.axes_names == ('lon', 'lat')


@pytest.mark.skipif(not HAS_GWCS, reason='gwcs is required')
@pytest.mark.parametrize('sky_center', [None, GALACTIC_COORD])
def test_make_wcs_compare(sky_center):
    """
    Test that make_wcs and make_gwcs return equivalent WCS
    transformations.

    The image is large so that the corners are far enough from the
    reference pixel to distinguish between projections.
    """
    shape = (4000, 6000)
    wcs = make_wcs(shape, sky_center=sky_center)
    gwcs_obj = make_gwcs(shape, sky_center=sky_center)
    xpos = (0, 5999, 0, 5999, 3000)
    ypos = (0, 0, 3999, 3999, 2000)
    sc1 = wcs.pixel_to_world(xpos, ypos)
    sc2 = gwcs_obj.pixel_to_world(xpos, ypos)

    assert_allclose(sc1.separation(sc2).arcsec, 0, atol=1e-6)


@pytest.mark.skipif(not HAS_GWCS, reason='gwcs is required')
@pytest.mark.parametrize('frame', ['icrs', 'galactic'])
@pytest.mark.parametrize('position_angle', [0.0, 135.0])
def test_make_wcs_compare_keywords(frame, position_angle):
    """
    Test that make_wcs and make_gwcs return equivalent WCS
    transformations with the sky_center, pixel_scale, and position_angle
    keywords.
    """
    shape = (4000, 6000)
    kwargs = {'sky_center': SkyCoord(150.0, 2.0, unit='deg', frame=frame),
              'pixel_scale': 0.05 * u.arcsec,
              'position_angle': position_angle * u.deg}
    wcs = make_wcs(shape, **kwargs)
    gwcs_obj = make_gwcs(shape, **kwargs)
    xpos = (0, 5999, 0, 5999, 3000)
    ypos = (0, 0, 3999, 3999, 2000)
    sc1 = wcs.pixel_to_world(xpos, ypos)
    sc2 = gwcs_obj.pixel_to_world(xpos, ypos)

    assert_allclose(sc1.separation(sc2).arcsec, 0, atol=1e-6)


def test_make_gwcs_inputs():
    """
    Test that make_gwcs validates its sky_center, pixel_scale, and
    position_angle inputs.

    The inputs are validated before gwcs is imported, so this test does
    not require gwcs.
    """
    match = 'sky_center must be a SkyCoord object'
    with pytest.raises(TypeError, match=match):
        make_gwcs((100, 100), sky_center=(10.0, 20.0))
    match = 'pixel_scale must be a finite positive number'
    with pytest.raises(ValueError, match=match):
        make_gwcs((100, 100), pixel_scale=-0.1 * u.arcsec)
    match = 'position_angle must be an angle Quantity'
    with pytest.raises(TypeError, match=match):
        make_gwcs((100, 100), position_angle=30.0)


def test_make_wcs_default_orientation():
    """
    Test that the default WCS has a 0.1 arcsec pixel scale, north along
    +y, east along -x, and a reference position at (RA, Dec) = (0, 0).
    """
    wcs = make_wcs((100, 100))
    scale = 0.1 / 3600.0
    assert_allclose(wcs.wcs.cd, [[-scale, 0.0], [0.0, scale]], atol=1e-20)
    assert_allclose(wcs.wcs.crval, [0.0, 0.0])


@pytest.mark.parametrize('func', [make_wcs, make_gwcs])
def test_make_wcs_pixel_scale_per_pixel(func):
    """
    Test that a pixel scale in angle per pixel gives the same WCS as the
    angle of one pixel.
    """
    if func is make_gwcs and not HAS_GWCS:
        pytest.skip('gwcs is required')
    wcs1 = func((50, 60), pixel_scale=0.2 * u.arcsec,
                position_angle=30 * u.deg)
    wcs2 = func((50, 60), pixel_scale=0.2 * u.arcsec / u.pix,
                position_angle=30 * u.deg)
    wcs3 = func((50, 60), pixel_scale=0.2 / 3600 * u.deg / u.pixel,
                position_angle=30 * u.deg)
    for wcs in (wcs2, wcs3):
        sep = wcs1.pixel_to_world(3, 7).separation(wcs.pixel_to_world(3, 7))
        assert sep.to_value(u.arcsec) < 1e-9


@pytest.mark.parametrize('pa', [0.0, 30.0, 90.0, 135.0, -45.0])
def test_make_wcs_position_angle_pixel_scale(pa):
    """
    Test that ``position_angle`` is the position angle of the +y axis,
    that east is 90 degrees counterclockwise from north, and that the
    pixel scale is ``pixel_scale``.
    """
    wcs = make_wcs((101, 101), pixel_scale=0.2 * u.arcsec,
                   position_angle=pa * u.deg)
    center = wcs.pixel_to_world(50, 50)
    up = wcs.pixel_to_world(50, 51)
    right = wcs.pixel_to_world(51, 50)

    def angle_offset(angle, expected):
        # Wrap the difference to [-180, 180) degrees
        return (angle.to_value(u.deg) - expected + 180.0) % 360.0 - 180.0

    assert_allclose(angle_offset(center.position_angle(up), pa), 0.0,
                    atol=1e-6)
    assert_allclose(angle_offset(center.position_angle(right), pa - 90.0),
                    0.0, atol=1e-6)
    assert_allclose(center.separation(up).to_value(u.arcsec), 0.2,
                    rtol=1e-6)


def test_make_wcs_sky_center():
    """
    Test that sky_center sets the reference position and the frame of the
    output WCS.
    """
    sky_center = SkyCoord(10.0, 20.0, unit='deg')
    wcs = make_wcs((100, 100), sky_center=sky_center)
    assert wcs.wcs.radesys == 'ICRS'
    assert_allclose(wcs.wcs.crval, [10.0, 20.0])

    # A Galactic position gives a Galactic WCS
    wcs = make_wcs((100, 100), sky_center=GALACTIC_COORD)
    assert wcs.wcs.ctype[0] == 'GLON-TAN'
    assert_allclose(wcs.wcs.crval, [30.0, -40.0])

    # A position in any other frame is converted to ICRS
    sky_center = SkyCoord(10.0, 20.0, unit='deg', frame='fk5')
    wcs = make_wcs((100, 100), sky_center=sky_center)
    assert wcs.wcs.radesys == 'ICRS'
    assert_allclose(wcs.wcs.crval, [sky_center.icrs.ra.deg,
                                    sky_center.icrs.dec.deg])
    center = wcs.pixel_to_world(49.5, 49.5)
    assert_allclose(center.separation(sky_center).arcsec, 0.0, atol=1e-6)


@pytest.mark.parametrize('func', [
    make_wcs,
    pytest.param(make_gwcs, marks=pytest.mark.skipif(
        not HAS_GWCS, reason='gwcs is required'))])
@pytest.mark.parametrize('shape', [(100, 100), (101, 101), (60, 81)])
def test_sky_center_at_image_center(func, shape):
    """
    Test that sky_center is at the center of the image for even and odd
    shapes.
    """
    sky_center = SkyCoord(10.0, 20.0, unit='deg')
    xpos, ypos = func(shape, sky_center=sky_center).world_to_pixel(sky_center)
    assert_allclose((xpos, ypos), ((shape[1] - 1) / 2, (shape[0] - 1) / 2),
                    atol=1e-6)


@pytest.mark.parametrize('func', [
    make_wcs,
    pytest.param(make_gwcs, marks=pytest.mark.skipif(
        not HAS_GWCS, reason='gwcs is required'))])
@pytest.mark.parametrize('frame', ['icrs', 'galactic'])
@pytest.mark.parametrize('dec', [-90.0, 89.9, 90.0])
def test_position_angle_at_pole(func, frame, dec):
    """
    Test that position_angle is the position angle of the +y axis for a
    reference position at or near a celestial pole.
    """
    sky_center = SkyCoord(30.0, dec, unit='deg', frame=frame)
    wcs = func((101, 101), sky_center=sky_center, position_angle=20 * u.deg)
    angle = sky_center.position_angle(wcs.pixel_to_world(50, 70))
    assert_allclose(angle.to_value(u.deg), 20.0, atol=1e-6)


def test_make_wcs_inputs():
    """
    Test that invalid sky_center, pixel_scale, and position_angle inputs
    raise errors.
    """
    match = 'sky_center must be a SkyCoord object'
    with pytest.raises(TypeError, match=match):
        make_wcs((100, 100), sky_center=(10.0, 20.0))
    match = 'sky_center must be a scalar SkyCoord'
    with pytest.raises(ValueError, match=match):
        make_wcs((100, 100), sky_center=SkyCoord([1, 2], [3, 4], unit='deg'))
    for name, kind in (('pixel_scale', 'an angle or angle per pixel'),
                       ('position_angle', 'an angle')):
        match = f'{name} must be {kind} Quantity'
        with pytest.raises(TypeError, match=match):
            make_wcs((100, 100), **{name: 0.1})
        with pytest.raises(TypeError, match=match):
            make_wcs((100, 100), **{name: 0.1 * u.m})
        match = f'{name} must be a finite scalar'
        with pytest.raises(ValueError, match=match):
            make_wcs((100, 100), **{name: np.nan * u.deg})
        with pytest.raises(ValueError, match=match):
            make_wcs((100, 100), **{name: [1.0, 2.0] * u.deg})
    match = 'pixel_scale must be an angle or angle per pixel Quantity'
    with pytest.raises(TypeError, match=match):
        make_wcs((100, 100), pixel_scale=0.1 * u.arcsec / u.m)
    match = 'pixel_scale must be a finite positive number'
    with pytest.raises(ValueError, match=match):
        make_wcs((100, 100), pixel_scale=-0.1 * u.arcsec)
