# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the ellipse module.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import Angle, SkyCoord
from astropy.tests.helper import assert_quantity_allclose
from numpy.testing import assert_allclose

from photutils.aperture import (PolygonAperture, SkyPolygonAperture,
                                aperture_photometry)
from photutils.aperture.ellipse import (EllipticalAnnulus, EllipticalAperture,
                                        SkyEllipticalAnnulus,
                                        SkyEllipticalAperture)
from photutils.aperture.tests.test_aperture_common import (
    BaseTestAnnulusMutation, BaseTestAperture, BaseTestRotatedPixelAperture)

POSITIONS = [(10, 20), (30, 40), (50, 60), (70, 80)]
RA, DEC = np.transpose(POSITIONS)
SKYCOORD = SkyCoord(ra=RA, dec=DEC, unit='deg')
UNIT = u.arcsec
RADII = (0.0, -1.0, -np.inf)


class TestEllipticalAperture(BaseTestRotatedPixelAperture):
    aperture = EllipticalAperture(POSITIONS, a=10.0, b=5.0, theta=np.pi / 2.0)
    copy_param = 'a'
    copy_value = 20.0

    @staticmethod
    @pytest.mark.parametrize('radius', RADII)
    def test_invalid_params(radius):
        match = "'a' must be a positive scalar"
        with pytest.raises(ValueError, match=match):
            EllipticalAperture(POSITIONS, a=radius, b=5.0, theta=np.pi / 2.0)

        match = "'b' must be a positive scalar"
        with pytest.raises(ValueError, match=match):
            EllipticalAperture(POSITIONS, a=10.0, b=radius, theta=np.pi / 2.0)


@pytest.mark.parametrize(('position', 'a', 'b', 'theta'), [
    ((10.5, 10), 1, 0.5, 0),
    ((10.5, 10), 2, 0.5, 0),
    ((10, 10.5), 0.5, 0.5, 0),
    ((10, 10), 0.5, 0.5, np.pi / 4),
    ((10.5, 10.5), 1, 1, np.pi / 2),
    ((10, 10), 1.5, 0.5, np.pi / 2),
    ((10.5, 10.5), 3, 2, 0),
    ((10.3, 10.1), 1, 0.5, 0.3),
])
def test_exact_mask_degenerate(position, a, b, theta):
    """
    Test the exact mask when pixel edges are tangent to the ellipse or
    pixel corners lie exactly on it.
    """
    aper = EllipticalAperture(position, a, b, theta=theta)
    mask = aper.to_mask(method='exact').data
    assert_allclose(mask.sum(), np.pi * a * b, rtol=1e-10)
    assert mask.min() >= 0.0
    assert mask.max() <= 1.0 + 1e-12

    data = np.ones((21, 21))
    phot = aperture_photometry(data, aper, method='exact')
    assert_allclose(phot['aperture_sum'][0], np.pi * a * b, rtol=1e-10)


def test_exact_mask_degenerate_annulus():
    """
    Test the exact annulus mask when pixel edges are tangent to both
    ellipses.
    """
    aper = EllipticalAnnulus((10.5, 10), 1, 2, 1, theta=0)
    mask = aper.to_mask(method='exact').data
    assert_allclose(mask.sum(), 1.5 * np.pi, rtol=1e-10)
    assert mask.min() >= 0.0
    assert mask.max() <= 1.0 + 1e-12


class TestEllipticalAnnulus(BaseTestAnnulusMutation,
                            BaseTestRotatedPixelAperture):
    aperture = EllipticalAnnulus(POSITIONS, a_in=10.0, a_out=20.0, b_out=17.0,
                                 theta=np.pi / 3)
    copy_param = 'a_in'
    copy_value = 2.0

    @staticmethod
    @pytest.mark.parametrize('radius', RADII)
    def test_invalid_params(radius):
        match = "'a_in' must be a positive scalar"
        with pytest.raises(ValueError, match=match):
            EllipticalAnnulus(POSITIONS, a_in=radius, a_out=20.0, b_out=17.0,
                              theta=np.pi / 3)

        match = "'a_out' must be a positive scalar"
        with pytest.raises(ValueError, match=match):
            EllipticalAnnulus(POSITIONS, a_in=10.0, a_out=radius, b_out=17.0,
                              theta=np.pi / 3)

        match = "'b_out' must be a positive scalar"
        with pytest.raises(ValueError, match=match):
            EllipticalAnnulus(POSITIONS, a_in=10.0, a_out=20.0, b_out=radius,
                              theta=np.pi / 3)

        match = "'b_in' must be a positive scalar"
        with pytest.raises(ValueError, match=match):
            EllipticalAnnulus(POSITIONS, a_in=10.0, a_out=20.0, b_out=17.0,
                              b_in=radius, theta=np.pi / 3)

    def test_b_in_greater_than_b_out(self):
        """
        Test that a ValueError is raised when b_in >= b_out.
        """
        match = "'b_out' must be greater than 'b_in'"
        with pytest.raises(ValueError, match=match):
            EllipticalAnnulus(POSITIONS, a_in=10.0, a_out=20.0, b_out=5.0,
                              b_in=8.0, theta=np.pi / 3)

    def test_a_in_greater_than_a_out(self):
        """
        Test that a ValueError is raised when a_in >= a_out.
        """
        match = "'a_out' must be greater than 'a_in'"
        with pytest.raises(ValueError, match=match):
            EllipticalAnnulus(POSITIONS, a_in=10.0, a_out=8.0, b_out=5.0,
                              theta=np.pi / 3)


class TestSkyEllipticalAperture(BaseTestAperture):
    aperture = SkyEllipticalAperture(SKYCOORD, a=10.0 * UNIT, b=5.0 * UNIT,
                                     theta=30 * u.deg)
    copy_param = 'a'
    copy_value = 2.0 * UNIT

    @staticmethod
    @pytest.mark.parametrize('radius', RADII)
    def test_invalid_params(radius):
        match = "'a' must be greater than zero"
        with pytest.raises(ValueError, match=match):
            SkyEllipticalAperture(SKYCOORD, a=radius * UNIT, b=5.0 * UNIT,
                                  theta=30 * u.deg)

        match = "'b' must be greater than zero"
        with pytest.raises(ValueError, match=match):
            SkyEllipticalAperture(SKYCOORD, a=10.0 * UNIT, b=radius * UNIT,
                                  theta=30 * u.deg)


class TestSkyEllipticalAnnulus(BaseTestAnnulusMutation, BaseTestAperture):
    aperture = SkyEllipticalAnnulus(SKYCOORD, a_in=10.0 * UNIT,
                                    a_out=20.0 * UNIT, b_out=17.0 * UNIT,
                                    theta=60 * u.deg)
    copy_param = 'a_in'
    copy_value = 2.0 * UNIT

    @staticmethod
    @pytest.mark.parametrize('radius', RADII)
    def test_invalid_params(radius):
        match = "'a_in' must be greater than zero"
        with pytest.raises(ValueError, match=match):
            SkyEllipticalAnnulus(SKYCOORD, a_in=radius * UNIT,
                                 a_out=20.0 * UNIT, b_out=17.0 * UNIT,
                                 theta=60 * u.deg)

        match = "'a_out' must be greater than zero"
        with pytest.raises(ValueError, match=match):
            SkyEllipticalAnnulus(SKYCOORD, a_in=10.0 * UNIT,
                                 a_out=radius * UNIT, b_out=17.0 * UNIT,
                                 theta=60 * u.deg)

        match = "'b_out' must be greater than zero"
        with pytest.raises(ValueError, match=match):
            SkyEllipticalAnnulus(SKYCOORD, a_in=10.0 * UNIT, a_out=20.0 * UNIT,
                                 b_out=radius * UNIT, theta=60 * u.deg)

        match = "'b_in' must be greater than zero"
        with pytest.raises(ValueError, match=match):
            SkyEllipticalAnnulus(SKYCOORD, a_in=10.0 * UNIT, a_out=20.0 * UNIT,
                                 b_out=17.0 * UNIT, b_in=radius * UNIT,
                                 theta=60 * u.deg)

    def test_b_in_greater_than_b_out(self):
        """
        Test that a ValueError is raised when b_in >= b_out.
        """
        match = "'b_out' must be greater than 'b_in'"
        with pytest.raises(ValueError, match=match):
            SkyEllipticalAnnulus(SKYCOORD, a_in=10.0 * UNIT, a_out=20.0 * UNIT,
                                 b_out=5.0 * UNIT, b_in=8.0 * UNIT,
                                 theta=60 * u.deg)

    def test_a_in_greater_than_a_out(self):
        """
        Test that a ValueError is raised when a_in >= a_out.
        """
        match = "'a_out' must be greater than 'a_in'"
        with pytest.raises(ValueError, match=match):
            SkyEllipticalAnnulus(SKYCOORD, a_in=10.0 * UNIT, a_out=8.0 * UNIT,
                                 b_out=5.0 * UNIT, theta=60 * u.deg)


class TestThetaQuantity:
    """
    Tests for a theta input as an angular Quantity.
    """

    def test_aperture(self):
        aper1 = EllipticalAperture(POSITIONS, a=10.0, b=5.0, theta=np.pi / 2.0)
        theta = u.Quantity(90 * u.deg)
        aper2 = EllipticalAperture(POSITIONS, a=10.0, b=5.0, theta=theta)
        theta = Angle(90 * u.deg)
        aper3 = EllipticalAperture(POSITIONS, a=10.0, b=5.0, theta=theta)

        assert_quantity_allclose(aper1.theta, aper2.theta)
        assert_quantity_allclose(aper1.theta, aper3.theta)

    def test_annulus(self):
        aper1 = EllipticalAnnulus(POSITIONS, a_in=10.0, a_out=20.0, b_out=17.0,
                                  theta=np.pi / 3)
        theta = u.Quantity(60 * u.deg)
        aper2 = EllipticalAnnulus(POSITIONS, a_in=10.0, a_out=20.0, b_out=17.0,
                                  theta=theta)
        theta = Angle(60 * u.deg)
        aper3 = EllipticalAnnulus(POSITIONS, a_in=10.0, a_out=20.0, b_out=17.0,
                                  theta=theta)

        assert_quantity_allclose(aper1.theta, aper2.theta)
        assert_quantity_allclose(aper1.theta, aper3.theta)


class TestToPolygon:
    """
    Tests for converting elliptical apertures to polygon apertures.
    """

    def test_pixel(self):
        aper = EllipticalAperture((10.0, 20.0), a=5.0, b=3.0, theta=np.pi / 4)
        poly = aper.to_polygon(n_vertices=200)
        assert isinstance(poly, PolygonAperture)
        assert poly.n_vertices == 200
        assert abs(poly.area - aper.area) / aper.area < 1e-3

    def test_pixel_multi_position(self):
        aper = EllipticalAperture([(10.0, 20.0), (30.0, 40.0)],
                                  a=4.0, b=2.0, theta=0.5)
        poly = aper.to_polygon(n_vertices=50)
        assert poly.vertices.shape == (2, 50, 2)

    def test_pixel_invalid_n_vertices(self):
        aper = EllipticalAperture((0.0, 0.0), a=1.0, b=1.0)
        match = 'n_vertices must be an integer >= 3'
        with pytest.raises(ValueError, match=match):
            aper.to_polygon(n_vertices=2)

    def test_sky(self):
        pos = SkyCoord(ra=10.0, dec=30.0, unit='deg')
        aper = SkyEllipticalAperture(pos, a=5.0 * u.arcsec, b=3.0 * u.arcsec,
                                     theta=30 * u.deg)
        poly = aper.to_polygon(n_vertices=200)
        assert isinstance(poly, SkyPolygonAperture)
        assert poly.n_vertices == 200
        assert poly.vertices.shape == (200,)
        # The maximum and minimum vertex distances equal the semimajor and
        # semiminor axes, respectively.
        radii = np.hypot(*poly.vertex_offsets.to_value(u.arcsec).T)
        assert_allclose(radii.max(), 5.0)
        assert_allclose(radii.min(), 3.0)

    def test_sky_multi_position(self):
        pos = SkyCoord(ra=[10.0, 20.0], dec=[30.0, 40.0], unit='deg')
        aper = SkyEllipticalAperture(pos, a=4.0 * u.arcsec, b=2.0 * u.arcsec,
                                     theta=0.5 * u.rad)
        poly = aper.to_polygon(n_vertices=50)
        assert poly.vertices.shape == (2, 50)

    def test_sky_invalid_n_vertices(self):
        pos = SkyCoord(ra=0.0, dec=0.0, unit='deg')
        aper = SkyEllipticalAperture(pos, a=1.0 * u.arcsec, b=1.0 * u.arcsec)
        match = 'n_vertices must be an integer >= 3'
        with pytest.raises(ValueError, match=match):
            aper.to_polygon(n_vertices=2)

    @pytest.mark.parametrize('theta_deg', [0.0, 30.0, 45.0, 90.0, 137.0])
    def test_sky_wcs_round_trip(self, theta_deg, tan_wcs):
        """
        Test that converting a SkyEllipticalAperture to a polygon and then
        to pixels is equivalent to converting to pixels and then to a
        polygon.
        """
        pos = SkyCoord(ra=10.0, dec=30.0, unit='deg')
        aper = SkyEllipticalAperture(pos, a=5.0 * u.arcsec, b=3.0 * u.arcsec,
                                     theta=theta_deg * u.deg)
        poly_from_sky = aper.to_polygon(n_vertices=200).to_pixel(tan_wcs)
        poly_from_pix = aper.to_pixel(tan_wcs).to_polygon(n_vertices=200)
        assert_allclose(poly_from_sky.area, poly_from_pix.area, rtol=1e-6)
        assert_allclose(poly_from_sky._xy_extents, poly_from_pix._xy_extents,
                        rtol=1e-6)

    @pytest.mark.parametrize('theta_deg', [0.0, 30.0, 45.0, 90.0, 137.0])
    def test_sky_polygon_orientation(self, theta_deg, tan_wcs):
        """
        Test that the sky polygon covers the same pixels as the sky
        ellipse, which requires the same rotation sense.
        """
        pos = SkyCoord(ra=10.0, dec=30.0, unit='deg')
        aper = SkyEllipticalAperture(pos, a=50.0 * u.arcsec,
                                     b=20.0 * u.arcsec,
                                     theta=theta_deg * u.deg)
        shape = (101, 101)
        mask_aper = aper.to_pixel(tan_wcs).to_mask(method='exact')
        mask_poly = aper.to_polygon(n_vertices=400).to_pixel(
            tan_wcs).to_mask(method='exact')
        assert_allclose(mask_poly.to_image(shape), mask_aper.to_image(shape),
                        atol=2e-3)

    @pytest.mark.parametrize('theta_deg', [0.0, 30.0, 45.0, 90.0, 137.0])
    def test_pixel_to_sky_round_trip(self, theta_deg, tan_wcs):
        """
        Test that converting an EllipticalAperture to a polygon and then to
        sky is equivalent to converting to sky and then to a polygon.
        """
        # The bounding-box orientation can differ at the ~1e-5 level because
        # the sky shape parameters from ``to_sky`` are derived from a local
        # linear (SVD) approximation, while the polygon ``to_sky`` maps
        # each vertex exactly, so only rotation-invariant quantities are
        # compared.
        aper = EllipticalAperture((50.0, 50.0), a=5.0, b=3.0,
                                  theta=np.deg2rad(theta_deg))
        sky_from_poly = aper.to_polygon(n_vertices=200).to_sky(tan_wcs)
        sky_from_aper = aper.to_sky(tan_wcs).to_polygon(n_vertices=200)
        assert_allclose(sky_from_poly.positions.ra.deg,
                        sky_from_aper.positions.ra.deg)
        assert_allclose(sky_from_poly.positions.dec.deg,
                        sky_from_aper.positions.dec.deg)
        assert_allclose(sky_from_poly.perimeter.to_value(u.arcsec),
                        sky_from_aper.perimeter.to_value(u.arcsec), rtol=1e-6)
        assert_allclose(sky_from_poly.to_pixel(tan_wcs).area,
                        sky_from_aper.to_pixel(tan_wcs).area, rtol=1e-6)
