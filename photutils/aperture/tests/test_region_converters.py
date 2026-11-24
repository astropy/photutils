# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the converters module.
"""

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import Angle, SkyCoord
from astropy.tests.helper import assert_quantity_allclose
from astropy.wcs import WCS
from numpy.testing import assert_allclose

from photutils.aperture import (CircularAnnulus, CircularAperture,
                                EllipticalAnnulus, EllipticalAperture,
                                PillAnnulus, PillAperture, PolygonAperture,
                                RectangularAnnulus, RectangularAperture,
                                SkyCircularAnnulus, SkyCircularAperture,
                                SkyEllipticalAnnulus, SkyEllipticalAperture,
                                SkyPolygonAperture, SkyRectangularAnnulus,
                                SkyRectangularAperture)
from photutils.aperture.region_converters import (_scalar_aperture_to_region,
                                                  _shapely_polygon_to_region,
                                                  aperture_to_region,
                                                  region_to_aperture)
from photutils.utils._optional_deps import HAS_REGIONS, HAS_SHAPELY


@pytest.fixture
def image_2d_wcs():
    return WCS(
        {
            'CTYPE1': 'RA---TAN',
            'CUNIT1': 'deg',
            'CDELT1': -0.0002777777778,
            'CRPIX1': 1,
            'CRVAL1': 337.5202808,
            'CTYPE2': 'DEC--TAN',
            'CUNIT2': 'deg',
            'CDELT2': 0.0002777777778,
            'CRPIX2': 1,
            'CRVAL2': -20.833333059999998,
        },
    )


def compare_region_shapes(reg1, reg2):
    # regions is an optional dependency
    from regions import PixCoord

    assert reg1.__class__ == reg2.__class__
    for param in reg1._params:
        par1 = getattr(reg1, param)
        par2 = getattr(reg2, param)
        if isinstance(par1, PixCoord):
            assert_allclose(par1.xy, par2.xy)
        elif isinstance(par1, SkyCoord):
            assert par1 == par2
        elif isinstance(par1, u.Quantity):
            assert_quantity_allclose(par1, par2)
        else:
            assert_allclose(par1, par2)


class TestRegionApertureRoundTrip:
    """
    Round-trip conversions between regions and apertures for each
    supported shape.
    """

    @pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
    def test_circle(self, image_2d_wcs):
        # regions is an optional dependency
        from regions import CirclePixelRegion, PixCoord

        region_shape = CirclePixelRegion(center=PixCoord(x=42, y=43),
                                         radius=4.2)
        aperture = region_to_aperture(region_shape)
        assert isinstance(aperture, CircularAperture)
        assert_allclose(aperture.positions, region_shape.center.xy)
        assert_allclose(aperture.r, region_shape.radius)

        region_sky = region_shape.to_sky(image_2d_wcs)
        aperture_sky = region_to_aperture(region_sky)
        assert isinstance(aperture_sky, SkyCircularAperture)
        assert aperture_sky.positions == region_sky.center  # SkyCoord
        assert_quantity_allclose(aperture_sky.r, region_sky.radius)

        # Check that nonscalar center and radius raise ValueError
        match = 'must be a scalar PixCoord'
        with pytest.raises(ValueError, match=match):
            CirclePixelRegion(center=PixCoord(x=[0, 42], y=[1, 43]),
                              radius=4.2)
        match = 'must be a strictly positive scalar'
        with pytest.raises(ValueError, match=match):
            CirclePixelRegion(center=PixCoord(x=42, y=43), radius=[1, 4.2])

    @pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
    def test_ellipse(self, image_2d_wcs):
        # regions is an optional dependency
        from regions import EllipsePixelRegion, PixCoord

        region_shape = EllipsePixelRegion(
            center=PixCoord(x=42, y=43), width=16, height=10,
            angle=Angle(30, 'deg'),
        )
        aperture = region_to_aperture(region_shape)
        assert isinstance(aperture, EllipticalAperture)
        assert_allclose(aperture.positions, region_shape.center.xy)
        assert_allclose(aperture.a * 2, region_shape.width)
        assert_allclose(aperture.b * 2, region_shape.height)
        assert_quantity_allclose(aperture.theta, region_shape.angle)

        region_sky = region_shape.to_sky(image_2d_wcs)
        aperture_sky = region_to_aperture(region_sky)
        assert isinstance(aperture_sky, SkyEllipticalAperture)
        assert aperture_sky.positions == region_sky.center  # SkyCoord
        assert_quantity_allclose(aperture_sky.a * 2, region_sky.width)
        assert_quantity_allclose(aperture_sky.b * 2, region_sky.height)
        assert_quantity_allclose(aperture_sky.theta + (90 * u.deg),
                                 region_sky.angle)

        # Check that nonscalar center, width, height, and angle raise
        # ValueError
        match = 'must be a scalar PixCoord'
        with pytest.raises(ValueError, match=match):
            EllipsePixelRegion(
                center=PixCoord(x=[0, 42], y=[1, 43]),
                width=16,
                height=10,
                angle=Angle(30, 'deg'),
            )
        match = 'must be a strictly positive scalar'
        with pytest.raises(ValueError, match=match):
            EllipsePixelRegion(
                center=PixCoord(x=42, y=43),
                width=[1, 16],
                height=10,
                angle=Angle(30, 'deg'),
            )
        with pytest.raises(ValueError, match=match):
            EllipsePixelRegion(
                center=PixCoord(x=42, y=43),
                width=16,
                height=[1, 10],
                angle=Angle(30, 'deg'),
            )
        match = "'angle' must be a scalar"
        with pytest.raises(ValueError, match=match):
            EllipsePixelRegion(
                center=PixCoord(x=42, y=43),
                width=16,
                height=10,
                angle=Angle([0, 30], 'deg'),
            )

    @pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
    def test_rectangle(self, image_2d_wcs):
        # regions is an optional dependency
        from regions import PixCoord, RectanglePixelRegion

        region_shape = RectanglePixelRegion(
            center=PixCoord(x=42, y=43), width=16, height=10,
            angle=Angle(30, 'deg'),
        )
        aperture = region_to_aperture(region_shape)
        assert isinstance(aperture, RectangularAperture)
        assert_allclose(aperture.positions, region_shape.center.xy)
        assert_allclose(aperture.w, region_shape.width)
        assert_allclose(aperture.h, region_shape.height)
        assert_quantity_allclose(aperture.theta, region_shape.angle)

        region_sky = region_shape.to_sky(image_2d_wcs)
        aperture_sky = region_to_aperture(region_sky)
        assert isinstance(aperture_sky, SkyRectangularAperture)
        assert aperture_sky.positions == region_sky.center  # SkyCoord
        assert_quantity_allclose(aperture_sky.w, region_sky.width)
        assert_quantity_allclose(aperture_sky.h, region_sky.height)
        assert_quantity_allclose(aperture_sky.theta + (90 * u.deg),
                                 region_sky.angle)

        # Check that nonscalar center, width, height, and angle raise
        # ValueError
        match = 'must be a scalar PixCoord'
        with pytest.raises(ValueError, match=match):
            RectanglePixelRegion(
                center=PixCoord(x=[0, 42], y=[1, 43]),
                width=16,
                height=10,
                angle=Angle(30, 'deg'),
            )

        match = 'must be a strictly positive scalar'
        with pytest.raises(ValueError, match=match):
            RectanglePixelRegion(
                center=PixCoord(x=42, y=43),
                width=[1, 16],
                height=10,
                angle=Angle(30, 'deg'),
            )
        with pytest.raises(ValueError, match=match):
            RectanglePixelRegion(
                center=PixCoord(x=42, y=43),
                width=16,
                height=[1, 10],
                angle=Angle(30, 'deg'),
            )
        match = 'must be a scalar'
        with pytest.raises(ValueError, match=match):
            RectanglePixelRegion(
                center=PixCoord(x=42, y=43),
                width=16,
                height=10,
                angle=Angle([0, 30], 'deg'),
            )

    @pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
    def test_circle_annulus(self, image_2d_wcs):
        # regions is an optional dependency
        from regions import CircleAnnulusPixelRegion, PixCoord

        region_shape = CircleAnnulusPixelRegion(
            center=PixCoord(x=42, y=43), inner_radius=5, outer_radius=8,
        )
        aperture = region_to_aperture(region_shape)
        assert isinstance(aperture, CircularAnnulus)
        assert_allclose(aperture.positions, region_shape.center.xy)
        assert_allclose(aperture.r_in, region_shape.inner_radius)
        assert_allclose(aperture.r_out, region_shape.outer_radius)

        region_sky = region_shape.to_sky(image_2d_wcs)
        aperture_sky = region_to_aperture(region_sky)
        assert isinstance(aperture_sky, SkyCircularAnnulus)
        assert aperture_sky.positions == region_sky.center  # SkyCoord
        assert_quantity_allclose(aperture_sky.r_in, region_sky.inner_radius)
        assert_quantity_allclose(aperture_sky.r_out, region_sky.outer_radius)

        # Check that nonscalar center, inner_radius, and outer_radius raise
        # ValueError
        match = 'must be a scalar PixCoord'
        with pytest.raises(ValueError, match=match):
            CircleAnnulusPixelRegion(
                center=PixCoord(x=[0, 42], y=[1, 43]), inner_radius=5,
                outer_radius=8,
            )
        match = 'must be a strictly positive scalar'
        with pytest.raises(ValueError, match=match):
            CircleAnnulusPixelRegion(
                center=PixCoord(x=42, y=43), inner_radius=[1, 5],
                outer_radius=8,
            )
        with pytest.raises(ValueError, match=match):
            CircleAnnulusPixelRegion(
                center=PixCoord(x=42, y=43), inner_radius=5,
                outer_radius=[8, 10],
            )

    @pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
    def test_ellipse_annulus(self, image_2d_wcs):
        # regions is an optional dependency
        from regions import EllipseAnnulusPixelRegion, PixCoord

        region_shape = EllipseAnnulusPixelRegion(
            center=PixCoord(x=42, y=43),
            inner_width=5.5,
            inner_height=3.5,
            outer_width=8.5,
            outer_height=6.5,
            angle=Angle(30, 'deg'),
        )
        aperture = region_to_aperture(region_shape)
        assert isinstance(aperture, EllipticalAnnulus)
        assert_allclose(aperture.positions, region_shape.center.xy)
        assert_allclose(aperture.a_in * 2, region_shape.inner_width)
        assert_allclose(aperture.a_out * 2, region_shape.outer_width)
        assert_allclose(aperture.b_in * 2, region_shape.inner_height)
        assert_allclose(aperture.b_out * 2, region_shape.outer_height)
        assert_quantity_allclose(aperture.theta, region_shape.angle)

        region_sky = region_shape.to_sky(image_2d_wcs)
        aperture_sky = region_to_aperture(region_sky)
        assert isinstance(aperture_sky, SkyEllipticalAnnulus)
        assert aperture_sky.positions == region_sky.center  # SkyCoord
        assert_quantity_allclose(aperture_sky.a_in * 2, region_sky.inner_width)
        assert_quantity_allclose(aperture_sky.a_out * 2,
                                 region_sky.outer_width)
        assert_quantity_allclose(aperture_sky.b_in * 2,
                                 region_sky.inner_height)
        assert_quantity_allclose(aperture_sky.b_out * 2,
                                 region_sky.outer_height)
        assert_quantity_allclose(aperture_sky.theta + (90 * u.deg),
                                 region_sky.angle)

        # Check that nonscalar center, inner_width, inner_height,
        # outer_width, outer_height, and angle raise ValueError
        match = 'must be a scalar PixCoord'
        with pytest.raises(ValueError, match=match):
            EllipseAnnulusPixelRegion(
                center=PixCoord(x=[0, 42], y=[1, 43]),
                inner_width=5.5,
                inner_height=3.5,
                outer_width=8.5,
                outer_height=6.5,
                angle=Angle(30, 'deg'),
            )
        match = 'must be a strictly positive scalar'
        with pytest.raises(ValueError, match=match):
            EllipseAnnulusPixelRegion(
                center=PixCoord(x=42, y=43),
                inner_width=[1, 5.5],
                inner_height=3.5,
                outer_width=8.5,
                outer_height=6.5,
                angle=Angle(30, 'deg'),
            )
        with pytest.raises(ValueError, match=match):
            EllipseAnnulusPixelRegion(
                center=PixCoord(x=42, y=43),
                inner_width=5.5,
                inner_height=[1, 3.5],
                outer_width=8.5,
                outer_height=6.5,
                angle=Angle(30, 'deg'),
            )
        match = 'must be a strictly positive scalar'
        with pytest.raises(ValueError, match=match):
            EllipseAnnulusPixelRegion(
                center=PixCoord(x=42, y=43),
                inner_width=5.5,
                inner_height=3.5,
                outer_width=[8.5, 10],
                outer_height=6.5,
                angle=Angle(30, 'deg'),
            )
        with pytest.raises(ValueError, match=match):
            EllipseAnnulusPixelRegion(
                center=PixCoord(x=42, y=43),
                inner_width=5.5,
                inner_height=3.5,
                outer_width=8.5,
                outer_height=[6.5, 10],
                angle=Angle(30, 'deg'),
            )
        match = "'angle' must be a scalar"
        with pytest.raises(ValueError, match=match):
            EllipseAnnulusPixelRegion(
                center=PixCoord(x=42, y=43),
                inner_width=5.5,
                inner_height=3.5,
                outer_width=8.5,
                outer_height=6.5,
                angle=Angle([0, 30], 'deg'),
            )

    @pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
    def test_rectangle_annulus(self, image_2d_wcs):
        # regions is an optional dependency
        from regions import PixCoord, RectangleAnnulusPixelRegion

        region_shape = RectangleAnnulusPixelRegion(
            center=PixCoord(x=42, y=43),
            inner_width=5.5,
            inner_height=3.5,
            outer_width=8.5,
            outer_height=6.5,
            angle=Angle(30, 'deg'),
        )
        aperture = region_to_aperture(region_shape)
        assert isinstance(aperture, RectangularAnnulus)
        assert_allclose(aperture.positions, region_shape.center.xy)
        assert_allclose(aperture.w_in, region_shape.inner_width)
        assert_allclose(aperture.w_out, region_shape.outer_width)
        assert_allclose(aperture.h_in, region_shape.inner_height)
        assert_allclose(aperture.h_out, region_shape.outer_height)
        assert_quantity_allclose(aperture.theta, region_shape.angle)

        region_sky = region_shape.to_sky(image_2d_wcs)
        aperture_sky = region_to_aperture(region_sky)
        assert isinstance(aperture_sky, SkyRectangularAnnulus)
        assert aperture_sky.positions == region_sky.center  # SkyCoord
        assert_quantity_allclose(aperture_sky.w_in, region_sky.inner_width)
        assert_quantity_allclose(aperture_sky.w_out, region_sky.outer_width)
        assert_quantity_allclose(aperture_sky.h_in, region_sky.inner_height)
        assert_quantity_allclose(aperture_sky.h_out, region_sky.outer_height)
        assert_quantity_allclose(aperture_sky.theta + (90 * u.deg),
                                 region_sky.angle)

        # Check that nonscalar center, inner_width, inner_height,
        # outer_width, outer_height, and angle raise ValueError
        match = 'must be a scalar PixCoord'
        with pytest.raises(ValueError, match=match):
            RectangleAnnulusPixelRegion(
                center=PixCoord(x=[0, 42], y=[1, 43]),
                inner_width=5.5,
                inner_height=3.5,
                outer_width=8.5,
                outer_height=6.5,
                angle=Angle(30, 'deg'),
            )

        match = 'must be a strictly positive scalar'
        with pytest.raises(ValueError, match=match):
            RectangleAnnulusPixelRegion(
                center=PixCoord(x=42, y=43),
                inner_width=[1, 5.5],
                inner_height=3.5,
                outer_width=8.5,
                outer_height=6.5,
                angle=Angle(30, 'deg'),
            )
        with pytest.raises(ValueError, match=match):
            RectangleAnnulusPixelRegion(
                center=PixCoord(x=42, y=43),
                inner_width=5.5,
                inner_height=[1, 3.5],
                outer_width=8.5,
                outer_height=6.5,
                angle=Angle(30, 'deg'),
            )
        match = 'must be a strictly positive scalar'
        with pytest.raises(ValueError, match=match):
            RectangleAnnulusPixelRegion(
                center=PixCoord(x=42, y=43),
                inner_width=5.5,
                inner_height=3.5,
                outer_width=[8.5, 10],
                outer_height=6.5,
                angle=Angle(30, 'deg'),
            )
        with pytest.raises(ValueError, match=match):
            RectangleAnnulusPixelRegion(
                center=PixCoord(x=42, y=43),
                inner_width=5.5,
                inner_height=3.5,
                outer_width=8.5,
                outer_height=[6.5, 10],
                angle=Angle(30, 'deg'),
            )
        match = "'angle' must be a scalar"
        with pytest.raises(ValueError, match=match):
            RectangleAnnulusPixelRegion(
                center=PixCoord(x=42, y=43),
                inner_width=5.5,
                inner_height=3.5,
                outer_width=8.5,
                outer_height=6.5,
                angle=Angle([0, 30], 'deg'),
            )

    @pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
    def test_polygon(self, image_2d_wcs):
        # regions is an optional dependency
        from regions import PixCoord, PolygonPixelRegion

        # Counterclockwise simple (non-self-intersecting) quadrilateral.
        x = [42, 50, 47, 40]
        y = [43, 45, 52, 50]
        region_shape = PolygonPixelRegion(vertices=PixCoord(x=x, y=y))
        aperture = region_to_aperture(region_shape)
        assert isinstance(aperture, PolygonAperture)
        ref_vertices = np.column_stack((region_shape.vertices.x,
                                        region_shape.vertices.y))
        assert_allclose(aperture.vertices, ref_vertices)

        region_sky = region_shape.to_sky(image_2d_wcs)
        aperture_sky = region_to_aperture(region_sky)
        assert isinstance(aperture_sky, SkyPolygonAperture)
        # The inverted RA axis flips the polygon orientation, so the
        # counterclockwise normalization reverses the vertex order. Compare
        # the vertices independently of their ordering.
        ap_verts = np.column_stack((aperture_sky.vertices.ra.deg,
                                    aperture_sky.vertices.dec.deg))
        reg_verts = np.column_stack((region_sky.vertices.ra.deg,
                                     region_sky.vertices.dec.deg))
        ap_sorted = ap_verts[np.lexsort((ap_verts[:, 1], ap_verts[:, 0]))]
        reg_sorted = reg_verts[np.lexsort((reg_verts[:, 1], reg_verts[:, 0]))]
        assert_allclose(ap_sorted, reg_sorted, atol=1e-9)


class TestApertureToRegion:
    """
    Tests for the aperture_to_region function.
    """

    @pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
    def test_aperture_to_region(self):
        # regions is an optional dependency
        from regions import Region, Regions

        xypos = [(10, 20), (30, 40), (50, 60), (70, 80)]
        ra, dec = np.transpose(xypos)
        skycoord = SkyCoord(ra=ra, dec=dec, unit='deg')
        unit = u.arcsec

        # A square polygon centered on each position (zero-centroid offsets
        # so the pixel round-trip is exact).
        poly_offsets = np.array([(-5.0, -5.0), (5.0, -5.0),
                                 (5.0, 5.0), (-5.0, 5.0)])
        theta = np.linspace(0.0, 2 * np.pi, 5, endpoint=False)
        sky_poly_offsets = np.column_stack([3.0 * np.cos(theta),
                                            3.0 * np.sin(theta)]) * unit

        apertures = [CircularAperture(xypos, r=3.0),
                     CircularAnnulus(xypos, r_in=3.0, r_out=7.0),
                     SkyCircularAperture(skycoord, r=3.0 * unit),
                     SkyCircularAnnulus(skycoord, r_in=3.0 * unit,
                                        r_out=7.0 * unit),
                     EllipticalAperture(xypos, a=10.0, b=5.0,
                                        theta=np.pi / 2.0),
                     EllipticalAnnulus(xypos, a_in=10.0, a_out=20.0,
                                       b_out=17.0, theta=np.pi / 3),
                     SkyEllipticalAperture(skycoord, a=10.0 * unit,
                                           b=5.0 * unit, theta=30 * u.deg),
                     SkyEllipticalAnnulus(skycoord, a_in=10.0 * unit,
                                          a_out=20.0 * unit, b_out=17.0 * unit,
                                          theta=60 * u.deg),
                     RectangularAperture(xypos, w=10.0, h=5.0,
                                         theta=np.pi / 2.0),
                     RectangularAnnulus(xypos, w_in=10.0, w_out=20.0, h_out=17,
                                        theta=np.pi / 3),
                     SkyRectangularAperture(skycoord, w=10.0 * unit,
                                            h=5.0 * unit,
                                            theta=30 * u.deg),
                     SkyRectangularAnnulus(skycoord, w_in=10.0 * unit,
                                           w_out=20.0 * unit,
                                           h_out=17.0 * unit,
                                           theta=60 * u.deg),
                     PolygonAperture(xypos, poly_offsets),
                     SkyPolygonAperture(skycoord, sky_poly_offsets),
                     ]

        for aperture in apertures:
            region0 = aperture_to_region(aperture[0])
            region = aperture_to_region(aperture)

            assert isinstance(region0, Region)
            assert isinstance(region, Regions)
            assert len(region) == len(aperture)

            aper0 = region_to_aperture(region0)
            if isinstance(aperture, SkyPolygonAperture):
                # The sky polygon round-trip recomputes the centroid from
                # the vertices, so positions and offsets match only to
                # within floating-point tolerance.
                assert isinstance(aper0, SkyPolygonAperture)
                sep = aper0.positions.separation(aperture[0].positions)
                assert_quantity_allclose(sep, 0 * u.deg, atol=1e-9 * u.arcsec)
                assert_quantity_allclose(aper0.vertex_offsets,
                                         aperture[0].vertex_offsets,
                                         atol=1e-9 * u.arcsec)
            else:
                assert aper0 == aperture[0]

    @pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
    def test_unknown_type(self):
        """
        Test that _scalar_aperture_to_region raises TypeError for an
        aperture type that is not one of the 12 supported classes.
        """

        class _FakeAperture:
            """
            Minimal fake scalar aperture that passes the scalar check but
            has no matching isinstance branch.
            """

            isscalar = True

        match = 'Cannot convert input aperture to a Region object'
        with pytest.raises(TypeError, match=match):
            _scalar_aperture_to_region(_FakeAperture())

    @pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
    def test_pill_unsupported(self):
        """
        Test that a pill aperture has no regions equivalent.
        """
        aperture = PillAperture((10, 20), length=6.0, width=3.0)
        match = 'Cannot convert input aperture to a Region object'
        with pytest.raises(TypeError, match=match):
            aperture_to_region(aperture)

    @pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
    def test_pill_annulus_unsupported(self):
        """
        Test that a pill annulus has no regions equivalent.
        """
        aperture = PillAnnulus((10, 20), length_in=6.0, length_out=8.0,
                               width_out=5.0)
        match = 'Cannot convert input aperture to a Region object'
        with pytest.raises(TypeError, match=match):
            aperture_to_region(aperture)


class TestShapelyConversions:
    """
    Tests for converting Shapely polygons to regions.
    """

    @pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
    @pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
    def test_polygon_to_region(self):
        # regions and shapely are optional dependencies
        from regions import PixCoord, PolygonPixelRegion
        from shapely import Polygon

        ref_region = PolygonPixelRegion(vertices=PixCoord(x=[1, 3, 2, 1],
                                                          y=[1, 1, 4, 2]))

        polygon = Polygon([(1, 1), (3, 1), (2, 4), (1, 2)])
        region = _shapely_polygon_to_region(polygon)
        assert region == ref_region

        match = 'Input must be a Polygon or MultiPolygon object'
        with pytest.raises(TypeError, match=match):
            _shapely_polygon_to_region('foo')

    @pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
    @pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
    def test_multipolygon_to_region(self):
        """
        Test that _shapely_polygon_to_region handles MultiPolygon inputs by
        returning a Regions object containing one PolygonPixelRegion per
        polygon.
        """
        # regions and shapely are optional dependencies
        from regions import Regions
        from shapely import MultiPolygon, Polygon

        poly1 = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        poly2 = Polygon([(2, 2), (3, 2), (3, 3), (2, 3)])
        multi = MultiPolygon([poly1, poly2])
        result = _shapely_polygon_to_region(multi)
        assert isinstance(result, Regions)
        assert len(result) == 2


class TestInvalidInputs:
    """
    Tests for the converter input validation.
    """

    @pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
    def test_invalid_inputs(self):
        # regions is an optional dependency
        from regions import CirclePixelRegion, PixCoord

        aperture = CircularAperture((10, 12), r=4.2)
        region = CirclePixelRegion(center=PixCoord(x=10, y=12), radius=4.2)

        match = 'Input region must be a Region object'
        with pytest.raises(TypeError, match=match):
            region_to_aperture(aperture)

        match = 'Input aperture must be an Aperture object'
        with pytest.raises(TypeError, match=match):
            aperture_to_region(region)

        aperture = CircularAperture(((10, 12), (21, 7)), r=4.2)
        match = r'Only scalar .* apertures are supported'
        with pytest.raises(ValueError, match=match):
            _scalar_aperture_to_region(aperture)
