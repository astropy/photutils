# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the photometry module.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.nddata import NDData, StdDevUncertainty
from astropy.utils.exceptions import AstropyUserWarning
from numpy.testing import assert_allclose, assert_array_less, assert_equal

from photutils.aperture.circle import (CircularAnnulus, CircularAperture,
                                       SkyCircularAnnulus, SkyCircularAperture)
from photutils.aperture.ellipse import (EllipticalAnnulus, EllipticalAperture,
                                        SkyEllipticalAnnulus,
                                        SkyEllipticalAperture)
from photutils.aperture.photometry import aperture_photometry
from photutils.aperture.polygon import PolygonAperture
from photutils.aperture.rectangle import (RectangularAnnulus,
                                          RectangularAperture,
                                          SkyRectangularAnnulus,
                                          SkyRectangularAperture)
from photutils.aperture.tests.conftest import NoBatchCircularAperture
from photutils.simulation import make_wcs
from photutils.utils._optional_deps import HAS_MATPLOTLIB, HAS_REGIONS
from photutils.utils.exceptions import PhotutilsDeprecationWarning
from photutils.utils.tests.wcs_test_helpers import (INVALID_NDDATA_WCS_PARAMS,
                                                    INVALID_WCS_PARAMS)

APERTURE_CL = [CircularAperture,
               CircularAnnulus,
               EllipticalAperture,
               EllipticalAnnulus,
               RectangularAperture,
               RectangularAnnulus]

TEST_APERTURES = list(zip(APERTURE_CL,
                          ({'r': 3.0},
                           {'r_in': 3.0, 'r_out': 5.0},
                           {'a': 3.0, 'b': 5.0, 'theta': 1.0},
                           {'a_in': 3.0, 'a_out': 5.0, 'b_out': 4.0,
                            'b_in': 12.0 / 5.0, 'theta': 1.0},
                           {'w': 5, 'h': 8, 'theta': np.pi / 4},
                           {'w_in': 8, 'w_out': 12, 'h_out': 8,
                            'h_in': 16.0 / 3.0, 'theta': np.pi / 8}),
                          strict=True))

# The aperture position(s) used by the shape-specific photometry tests
POSITION = (20.0, 20.0)
POSITIONS = ((20.0, 20.0), (25.0, 25.0))


def expected_sum_err(aperture, error, *, method='exact', subpixels=5,
                     mask=None):
    """
    Compute the expected flux error ``sqrt(sum(w**2 * sigma**2))`` from
    the aperture mask, where ``w`` is the pixel overlap fraction.

    Pixels masked by ``mask`` do not contribute. A scalar is returned
    for a scalar aperture, otherwise an array.
    """
    apermasks = aperture.to_mask(method=method, subpixels=subpixels)
    if aperture.isscalar:
        apermasks = [apermasks]
    errors = []
    for apermask in apermasks:
        slc_large, slc_small = apermask.get_overlap_slices(error.shape)
        weights = apermask.data[slc_small].copy()
        if mask is not None:
            weights[mask[slc_large]] = 0.0
        errors.append(np.sqrt(np.sum(weights**2 * error[slc_large] ** 2)))
    if aperture.isscalar:
        return errors[0]
    return np.array(errors)


@pytest.fixture(name='ones_data')
def fixture_ones_data():
    """
    A 40x40 image of ones.

    A fresh array is returned for each test, so it may be modified.
    """
    return np.ones((40, 40), dtype=float)


def _shape_aperture_specs():
    """
    Build the ``(aperture, area)`` pairs used by the shape-specific
    photometry tests, where ``area`` is the analytic aperture area.
    """
    r = 10.0
    r_in, r_out = 8.0, 10.0
    a, b = 10.0, 5.0
    a_in, a_out, b_out = 5.0, 8.0, 5.0
    b_in = a_in * b_out / a_out
    w, h = 8.0, 5.0
    w_in, w_out, h_out = 8.0, 12.0, 8.0
    h_in = w_in * h_out / w_out
    polygon = PolygonAperture.from_regular_polygon(POSITION, 5, 6.0,
                                                   theta=30 * u.deg)
    return [
        pytest.param(CircularAperture(POSITION, r),
                     np.pi * r**2, id='circle'),
        pytest.param(CircularAperture(POSITIONS, r),
                     np.full(len(POSITIONS), np.pi * r**2),
                     id='circle-array'),
        pytest.param(CircularAnnulus(POSITION, r_in, r_out),
                     np.pi * (r_out**2 - r_in**2), id='circular-annulus'),
        pytest.param(CircularAnnulus(POSITIONS, r_in, r_out),
                     np.full(len(POSITIONS), np.pi * (r_out**2 - r_in**2)),
                     id='circular-annulus-array'),
        pytest.param(EllipticalAperture(POSITION, a, b, theta=-np.pi / 4.0),
                     np.pi * a * b, id='ellipse'),
        pytest.param(EllipticalAnnulus(POSITION, a_in, a_out, b_out,
                                       theta=-np.pi / 4.0),
                     np.pi * (a_out * b_out - a_in * b_in),
                     id='elliptical-annulus'),
        pytest.param(RectangularAperture(POSITION, w, h, theta=np.pi / 4.0),
                     w * h, id='rectangle'),
        pytest.param(RectangularAnnulus(POSITION, w_in, w_out, h_out,
                                        theta=np.pi / 8.0),
                     w_out * h_out - w_in * h_in, id='rectangular-annulus'),
        pytest.param(polygon, polygon.area, id='polygon'),
    ]


class TestShapePhotometry:
    """
    Shape-specific photometry tests on an image of ones, comparing the
    center, subpixel, and exact methods against the analytic aperture
    area.
    """

    @staticmethod
    def _check_photometry(data, aperture, area, *, mask=None, n_masked=0):
        """
        Compare the center, subpixel, and exact photometry of ``data``
        (an image of ones) against the analytic ``area``, of which
        ``n_masked`` unit pixels are masked by ``mask``.
        """
        error = np.ones(data.shape, dtype=float)
        true_flux = area - n_masked

        table1 = aperture_photometry(data, aperture, method='center',
                                     mask=mask, error=error)
        table2 = aperture_photometry(data, aperture, method='subpixel',
                                     subpixels=12, mask=mask, error=error)
        table3 = aperture_photometry(data, aperture, method='exact',
                                     mask=mask, error=error)

        if not isinstance(aperture, (RectangularAperture,
                                     RectangularAnnulus)):
            assert_allclose(table3['aperture_sum'], true_flux)
            assert_allclose(table2['aperture_sum'], table3['aperture_sum'],
                            atol=0.1)
        assert np.all(table1['aperture_sum'] < table3['aperture_sum'])

        for table, method, subpixels in ((table1, 'center', 5),
                                         (table2, 'subpixel', 12),
                                         (table3, 'exact', 5)):
            expected = expected_sum_err(aperture, error, method=method,
                                        subpixels=subpixels, mask=mask)
            assert_allclose(table['aperture_sum_err'], expected)

        # The partial boundary pixels contribute their variance weighted
        # by the squared overlap fraction, so the exact-method error is
        # strictly smaller than the sqrt of the aperture area.
        assert np.all(table3['aperture_sum_err']
                      < np.sqrt(area - n_masked))

    @pytest.mark.parametrize(('aperture', 'area'), _shape_aperture_specs())
    def test_array_error(self, ones_data, aperture, area):
        self._check_photometry(ones_data, aperture, area)

    def test_masked_pixel(self, ones_data):
        """
        A masked pixel at the aperture center reduces the flux and the
        error accordingly.
        """
        r = 10.0
        aperture = CircularAperture(POSITION, r)
        mask = np.zeros(ones_data.shape, dtype=bool)
        mask[20, 20] = True
        self._check_photometry(ones_data, aperture, np.pi * r**2,
                               mask=mask, n_masked=1)


class TestInputNDData:
    """
    Tests for photometry with `~astropy.nddata.NDData` input.
    """

    radius = 3
    position = ((20, 20), (30, 30))
    true_flux = np.pi * radius * radius
    fluxunit = u.adu

    @pytest.fixture(name='input_data')
    def fixture_input_data(self, ones_data):
        """
        An image of ones as an `~astropy.nddata.NDData` object with
        units.
        """
        return NDData(ones_data, unit=self.fluxunit)

    def test_basic_circular_aperture_photometry(self, input_data):
        aperture = CircularAperture(self.position, self.radius)
        table = aperture_photometry(input_data, aperture, method='exact')

        assert_allclose(table['aperture_sum'].value, self.true_flux)
        assert table['aperture_sum'].unit == self.fluxunit

        assert np.all(table['x_center'].value
                      == np.transpose(self.position)[0])
        assert np.all(table['y_center'].value
                      == np.transpose(self.position)[1])


TEST_ELLIPSE_EXACT_APERTURES = [(3.469906, 3.923861394, 3.0),
                                (0.3834415188257778, 0.3834415188257778, 0.3)]


@pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
class BaseTestRegionPhotometry:
    """
    Tests that a region gives the same photometry as its equivalent
    aperture.

    Each subclass defines a ``region_aperture`` fixture returning the
    equivalent ``(region, aperture)`` pair. The ``regions`` package is
    imported within the fixture so that the module can be collected
    without it installed.
    """

    def test_region_matches_aperture(self, ones_data, region_aperture):
        region, aperture = region_aperture
        error = np.ones(ones_data.shape, dtype=float)
        region_tables = [
            aperture_photometry(ones_data, region, method='center',
                                error=error),
            aperture_photometry(ones_data, region,
                                method='subpixel', subpixels=12,
                                error=error),
            aperture_photometry(ones_data, region, method='exact',
                                error=error),
        ]
        aperture_tables = [
            aperture_photometry(ones_data, aperture, method='center',
                                error=error),
            aperture_photometry(ones_data, aperture,
                                method='subpixel', subpixels=12,
                                error=error),
            aperture_photometry(ones_data, aperture, method='exact',
                                error=error),
        ]

        for reg_table, ap_table in zip(region_tables, aperture_tables,
                                       strict=True):
            assert_allclose(reg_table['aperture_sum'],
                            ap_table['aperture_sum'])
            assert_allclose(reg_table['aperture_sum_err'],
                            ap_table['aperture_sum_err'])


@pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
class TestCircleRegionPhotometry(BaseTestRegionPhotometry):
    @pytest.fixture(name='region_aperture')
    def fixture_region_aperture(self):
        """
        A circular region and the equivalent aperture.
        """
        # regions is an optional dependency
        from regions import CirclePixelRegion, PixCoord

        r = 10.0
        region = CirclePixelRegion(PixCoord(*POSITION), r)
        aperture = CircularAperture(POSITION, r)
        return region, aperture


@pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
class TestCircleAnnulusRegionPhotometry(BaseTestRegionPhotometry):
    @pytest.fixture(name='region_aperture')
    def fixture_region_aperture(self):
        """
        A circular annulus region and the equivalent aperture.
        """
        # regions is an optional dependency
        from regions import CircleAnnulusPixelRegion, PixCoord

        r_in = 8.0
        r_out = 10.0
        region = CircleAnnulusPixelRegion(PixCoord(*POSITION), r_in, r_out)
        aperture = CircularAnnulus(POSITION, r_in, r_out)
        return region, aperture


@pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
class TestEllipseRegionPhotometry(BaseTestRegionPhotometry):
    @pytest.fixture(name='region_aperture')
    def fixture_region_aperture(self):
        """
        An elliptical region and the equivalent aperture.
        """
        # regions is an optional dependency
        from regions import EllipsePixelRegion, PixCoord

        a = 10.0
        b = 5.0
        theta = (-np.pi / 4.0) * u.rad
        region = EllipsePixelRegion(PixCoord(*POSITION), a * 2, b * 2, theta)
        aperture = EllipticalAperture(POSITION, a, b, theta=theta)
        return region, aperture


@pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
class TestEllipseAnnulusRegionPhotometry(BaseTestRegionPhotometry):
    @pytest.fixture(name='region_aperture')
    def fixture_region_aperture(self):
        """
        An elliptical annulus region and the equivalent aperture.
        """
        # regions is an optional dependency
        from regions import EllipseAnnulusPixelRegion, PixCoord

        a_in = 5.0
        a_out = 8.0
        b_in = 3.0
        b_out = 5.0
        theta = (-np.pi / 4.0) * u.rad
        region = EllipseAnnulusPixelRegion(PixCoord(*POSITION),
                                           a_in * 2, a_out * 2,
                                           b_in * 2, b_out * 2, theta)
        aperture = EllipticalAnnulus(POSITION, a_in, a_out, b_out,
                                     b_in=b_in, theta=theta)
        return region, aperture


@pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
class TestRectangleRegionPhotometry(BaseTestRegionPhotometry):
    @pytest.fixture(name='region_aperture')
    def fixture_region_aperture(self):
        """
        A rectangular region and the equivalent aperture.
        """
        # regions is an optional dependency
        from regions import PixCoord, RectanglePixelRegion

        w = 8.0
        h = 5.0
        theta = (np.pi / 4.0) * u.rad
        region = RectanglePixelRegion(PixCoord(*POSITION), w, h, theta)
        aperture = RectangularAperture(POSITION, w, h, theta=theta)
        return region, aperture


@pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
class TestRectangleAnnulusRegionPhotometry(BaseTestRegionPhotometry):
    @pytest.fixture(name='region_aperture')
    def fixture_region_aperture(self):
        """
        A rectangular annulus region and the equivalent aperture.
        """
        # regions is an optional dependency
        from regions import PixCoord, RectangleAnnulusPixelRegion

        w_in = 8.0
        w_out = 12.0
        h_out = 8.0
        h_in = w_in * h_out / w_out
        theta = (np.pi / 8.0) * u.rad
        region = RectangleAnnulusPixelRegion(PixCoord(*POSITION), w_in, w_out,
                                             h_in, h_out, theta)
        aperture = RectangularAnnulus(POSITION, w_in, w_out, h_out,
                                      h_in=h_in, theta=theta)
        return region, aperture


class TestArrayBounds:
    """
    Tests for apertures inside, outside, and straddling the data.
    """

    @pytest.mark.parametrize(('aperture_class', 'params'), TEST_APERTURES)
    def test_outside_array(self, aperture_class, params):
        data = np.ones((10, 10), dtype=float)
        aperture = aperture_class((-60, 60), **params)
        fluxtable = aperture_photometry(data, aperture)
        # Aperture is fully outside array
        assert np.isnan(fluxtable['aperture_sum'])

    @pytest.mark.parametrize(('aperture_class', 'params'), TEST_APERTURES)
    def test_inside_array_simple(self, aperture_class, params):
        data = np.ones((40, 40), dtype=float)
        aperture = aperture_class((20.0, 20.0), **params)
        table1 = aperture_photometry(data, aperture, method='center',
                                     subpixels=10)
        table2 = aperture_photometry(data, aperture, method='subpixel',
                                     subpixels=10)
        table3 = aperture_photometry(data, aperture, method='exact',
                                     subpixels=10)
        true_flux = aperture.area
        assert table1['aperture_sum'] < table3['aperture_sum']

        if not isinstance(aperture, (RectangularAperture, RectangularAnnulus)):
            assert_allclose(table3['aperture_sum'], true_flux)
            assert_allclose(table2['aperture_sum'], table3['aperture_sum'],
                            atol=0.1)

    def test_pixel_positions(self):
        """
        A scalar position yields a (2,) positions array, while a list
        containing one position yields a (1, 2) array.
        """
        pos1 = (10, 20)
        pos2 = [(10, 20)]
        r = 3
        ap1 = CircularAperture(pos1, r)
        ap2 = CircularAperture(pos2, r)
        assert ap1.positions.shape == (2,)
        assert ap2.positions.shape == (1, 2)
        assert_allclose(ap1.positions, ap2.positions[0])

    def test_partial_overlap(self):
        data = np.ones((20, 20))
        error = np.ones((20, 20))
        xypos = [(10, 10), (0, 0), (0, 19), (19, 0), (19, 19)]
        r = 5.0
        aper = CircularAperture(xypos, r=r)
        tbl = aperture_photometry(data, aper, error=error)
        assert_allclose(tbl['aperture_sum'][0], np.pi * r**2)
        assert_array_less(tbl['aperture_sum'][1:], np.pi * r**2)

        unit = u.MJy / u.sr
        tbl = aperture_photometry(data * unit, aper, error=error * unit)
        assert_allclose(tbl['aperture_sum'][0].value, np.pi * r**2)
        assert_array_less(tbl['aperture_sum'][1:].value, np.pi * r**2)
        assert_array_less(tbl['aperture_sum_err'][1:].value, np.pi * r**2)
        assert tbl['aperture_sum'].unit == unit
        assert tbl['aperture_sum_err'].unit == unit

    def test_scalar_aperture(self):
        """
        Regression test to check that a length-1 aperture list appends a
        "_0" to the column names to be consistent with list inputs.
        """
        data = np.ones((20, 20), dtype=float)

        ap = CircularAperture((10, 10), r=3.0)
        colnames1 = aperture_photometry(data, ap, error=data).colnames
        assert (colnames1 == ['id', 'x_center', 'y_center', 'aperture_sum',
                              'aperture_sum_err'])

        colnames2 = aperture_photometry(data, [ap], error=data).colnames
        assert (colnames2 == ['id', 'x_center', 'y_center', 'aperture_sum_0',
                              'aperture_sum_err_0'])

        colnames3 = aperture_photometry(data, [ap, ap], error=data).colnames
        assert (colnames3 == ['id', 'x_center', 'y_center', 'aperture_sum_0',
                              'aperture_sum_err_0', 'aperture_sum_1',
                              'aperture_sum_err_1'])

    def test_nan_in_bbox(self):
        """
        Regression test that nonfinite data values outside the aperture
        mask but within the bounding box do not affect the photometry.
        """
        data1 = np.ones((101, 101))
        data2 = data1.copy()
        data1[33, 33] = np.nan
        data1[67, 67] = np.inf
        data1[33, 67] = -np.inf
        data1[22, 22] = np.nan
        data1[22, 23] = np.inf
        error = data1.copy()

        aper1 = CircularAperture((50, 50), r=20.0)
        aper2 = CircularAperture((5, 5), r=20.0)

        tbl1 = aperture_photometry(data1, aper1, error=error)
        tbl2 = aperture_photometry(data2, aper1, error=error)
        assert_allclose(tbl1['aperture_sum'], tbl2['aperture_sum'])
        assert_allclose(tbl1['aperture_sum_err'], tbl2['aperture_sum_err'])

        tbl3 = aperture_photometry(data1, aper2, error=error)
        tbl4 = aperture_photometry(data2, aper2, error=error)
        assert_allclose(tbl3['aperture_sum'], tbl4['aperture_sum'])
        assert_allclose(tbl3['aperture_sum_err'], tbl4['aperture_sum_err'])


class TestPlots:
    """
    Tests for plotting apertures.
    """

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    @pytest.mark.parametrize(('aperture_class', 'params'), TEST_APERTURES)
    def test_plots(self, aperture_class, params):
        # matplotlib is an optional dependency
        import matplotlib.pyplot as plt

        aperture = aperture_class((20.0, 20.0), **params)
        try:
            patches = aperture.plot()
            assert len(patches) == 1
        finally:
            plt.close('all')


class TestWcsInput:
    """
    Tests for photometry with a WCS and sky apertures.
    """

    def test_input_wcs(self, data):
        wcs = make_wcs(data.shape, position_angle=60 * u.deg)

        # Hard wired positions in make_4gaussian_image
        xypos = np.transpose(([160.0, 25.0, 150.0, 90.0],
                              [70.0, 40.0, 25.0, 60.0]))
        aper = CircularAperture(xypos, 3.0)
        aper3 = [CircularAperture((160.0, 70.0), r) for r in (3, 4, 5)]

        phot1 = aperture_photometry(data, aper[0], wcs=wcs)
        phot2 = aperture_photometry(data, aper, wcs=wcs)
        phot3 = aperture_photometry(data, aper3, wcs=wcs)

        assert 'sky_center' in phot1.colnames
        assert 'sky_center' in phot2.colnames
        assert 'sky_center' in phot3.colnames

    @pytest.mark.parametrize(('bad_wcs', 'error', 'match'),
                             INVALID_WCS_PARAMS, indirect=['bad_wcs'])
    def test_invalid_wcs(self, data, bad_wcs, error, match):
        """
        Test that an invalid wcs keyword is rejected, except for NDData
        input, where it is deprecated and ignored.
        """
        aper = CircularAperture((160.0, 70.0), 3.0)
        with pytest.raises(error, match=match):
            aperture_photometry(data, aper, wcs=bad_wcs)
        wcs = make_wcs(data.shape, position_angle=60 * u.deg)
        sky_aper = aper.to_sky(wcs)
        with pytest.raises(error, match=match):
            aperture_photometry(data, sky_aper, wcs=bad_wcs)

        # The wcs keyword is ignored for NDData input
        nddata = NDData(data, wcs=wcs)
        ignored_match = "The 'wcs' keyword is ignored"
        for aperture in (aper, sky_aper):
            expected = aperture_photometry(nddata, aperture)
            with (pytest.warns(PhotutilsDeprecationWarning, match=match),
                  pytest.warns(AstropyUserWarning, match=ignored_match)):
                tbl = aperture_photometry(nddata, aperture, wcs=bad_wcs)
            assert tbl.colnames == expected.colnames
            assert_allclose(tbl['aperture_sum'], expected['aperture_sum'])

    @pytest.mark.parametrize(('bad_wcs', 'error', 'match'),
                             INVALID_NDDATA_WCS_PARAMS, indirect=['bad_wcs'])
    def test_nddata_invalid_wcs(self, data, bad_wcs, error, match):
        """
        Test that an invalid NDData WCS is rejected for both pixel and
        sky apertures.
        """
        nddata = NDData(data, wcs=bad_wcs)
        aper = CircularAperture((160.0, 70.0), 3.0)
        with pytest.raises(error, match=match):
            aperture_photometry(nddata, aper)

        sky_aper = aper.to_sky(make_wcs(data.shape, position_angle=60 * u.deg))
        with pytest.raises(error, match=match):
            aperture_photometry(nddata, sky_aper)

    def test_wcs_based(self, data):
        wcs = make_wcs(data.shape, position_angle=60 * u.deg)

        # Hard wired positions in make_4gaussian_image
        pos_orig_pixel = u.Quantity(([160.0, 25.0, 150.0, 90.0],
                                     [70.0, 40.0, 25.0, 60.0]), unit=u.pixel)

        pos_skycoord = wcs.pixel_to_world(pos_orig_pixel[0], pos_orig_pixel[1])
        pos_skycoord_s = pos_skycoord[2]

        photometry_skycoord_circ = aperture_photometry(
            data, SkyCircularAperture(pos_skycoord, 3 * u.arcsec), wcs=wcs)
        photometry_skycoord_circ_2 = aperture_photometry(
            data, SkyCircularAperture(pos_skycoord, 2 * u.arcsec), wcs=wcs)
        photometry_skycoord_circ_s = aperture_photometry(
            data, SkyCircularAperture(pos_skycoord_s, 3 * u.arcsec), wcs=wcs)

        assert_allclose(photometry_skycoord_circ['aperture_sum'][2],
                        photometry_skycoord_circ_s['aperture_sum'])

        photometry_skycoord_circ_ann = aperture_photometry(
            data, SkyCircularAnnulus(pos_skycoord, 2 * u.arcsec, 3 * u.arcsec),
            wcs=wcs)
        photometry_skycoord_circ_ann_s = aperture_photometry(
            data, SkyCircularAnnulus(pos_skycoord_s, 2 * u.arcsec,
                                     3 * u.arcsec),
            wcs=wcs)

        assert_allclose(photometry_skycoord_circ_ann['aperture_sum'][2],
                        photometry_skycoord_circ_ann_s['aperture_sum'])

        assert_allclose(photometry_skycoord_circ_ann['aperture_sum'],
                        photometry_skycoord_circ['aperture_sum']
                        - photometry_skycoord_circ_2['aperture_sum'])

        photometry_skycoord_ell = aperture_photometry(
            data, SkyEllipticalAperture(pos_skycoord, 3 * u.arcsec,
                                        3.0001 * u.arcsec,
                                        theta=45 * u.arcsec),
            wcs=wcs)
        photometry_skycoord_ell_2 = aperture_photometry(
            data, SkyEllipticalAperture(pos_skycoord, 2 * u.arcsec,
                                        2.0001 * u.arcsec,
                                        theta=45 * u.arcsec),
            wcs=wcs)
        photometry_skycoord_ell_s = aperture_photometry(
            data, SkyEllipticalAperture(pos_skycoord_s, 3 * u.arcsec,
                                        3.0001 * u.arcsec,
                                        theta=45 * u.arcsec),
            wcs=wcs)
        photometry_skycoord_ell_ann = aperture_photometry(
            data, SkyEllipticalAnnulus(pos_skycoord, 2 * u.arcsec,
                                       3 * u.arcsec,
                                       3.0001 * u.arcsec, theta=45 * u.arcsec),
            wcs=wcs)
        photometry_skycoord_ell_ann_s = aperture_photometry(
            data, SkyEllipticalAnnulus(pos_skycoord_s, 2 * u.arcsec,
                                       3 * u.arcsec,
                                       3.0001 * u.arcsec, theta=45 * u.arcsec),
            wcs=wcs)

        assert_allclose(photometry_skycoord_ell['aperture_sum'][2],
                        photometry_skycoord_ell_s['aperture_sum'])

        assert_allclose(photometry_skycoord_ell_ann['aperture_sum'][2],
                        photometry_skycoord_ell_ann_s['aperture_sum'])

        assert_allclose(photometry_skycoord_ell['aperture_sum'],
                        photometry_skycoord_circ['aperture_sum'], rtol=5e-3)

        assert_allclose(photometry_skycoord_ell_ann['aperture_sum'],
                        photometry_skycoord_ell['aperture_sum']
                        - photometry_skycoord_ell_2['aperture_sum'], rtol=1e-4)

        photometry_skycoord_rec = aperture_photometry(
            data, SkyRectangularAperture(pos_skycoord,
                                         6 * u.arcsec, 6 * u.arcsec,
                                         theta=0 * u.arcsec),
            method='subpixel', subpixels=20, wcs=wcs)
        photometry_skycoord_rec_4 = aperture_photometry(
            data, SkyRectangularAperture(pos_skycoord,
                                         4 * u.arcsec, 4 * u.arcsec,
                                         theta=0 * u.arcsec),
            method='subpixel', subpixels=20, wcs=wcs)
        photometry_skycoord_rec_s = aperture_photometry(
            data, SkyRectangularAperture(pos_skycoord_s,
                                         6 * u.arcsec, 6 * u.arcsec,
                                         theta=0 * u.arcsec),
            method='subpixel', subpixels=20, wcs=wcs)
        photometry_skycoord_rec_ann = aperture_photometry(
            data, SkyRectangularAnnulus(pos_skycoord, 4 * u.arcsec,
                                        6 * u.arcsec,
                                        6 * u.arcsec, theta=0 * u.arcsec),
            method='subpixel', subpixels=20, wcs=wcs)
        photometry_skycoord_rec_ann_s = aperture_photometry(
            data, SkyRectangularAnnulus(pos_skycoord_s, 4 * u.arcsec,
                                        6 * u.arcsec, 6 * u.arcsec,
                                        theta=0 * u.arcsec),
            method='subpixel', subpixels=20, wcs=wcs)

        assert_allclose(photometry_skycoord_rec['aperture_sum'][2],
                        photometry_skycoord_rec_s['aperture_sum'])

        assert np.all(photometry_skycoord_rec['aperture_sum']
                      > photometry_skycoord_circ['aperture_sum'])

        assert_allclose(photometry_skycoord_rec_ann['aperture_sum'][2],
                        photometry_skycoord_rec_ann_s['aperture_sum'])

        assert_allclose(photometry_skycoord_rec_ann['aperture_sum'],
                        photometry_skycoord_rec['aperture_sum']
                        - photometry_skycoord_rec_4['aperture_sum'], rtol=1e-4)

    def test_scalar_skycoord(self, data):
        """
        Regression test to check that scalar SkyCoords are added to the
        table as a length-1 SkyCoord array.
        """
        wcs = make_wcs(data.shape, position_angle=60 * u.deg)
        skycoord = wcs.pixel_to_world(90, 60)
        aper = SkyCircularAperture(skycoord, r=0.1 * u.arcsec)
        tbl = aperture_photometry(data, aper, wcs=wcs)
        assert isinstance(tbl['sky_center'], SkyCoord)


class TestUnitsAndMasking:
    """
    Tests for Quantity inputs, masks, and nonfinite values.
    """

    def test_data_units(self):
        radius = 3
        true_flux = np.pi * radius * radius
        aper = CircularAperture((12, 12), radius)

        data1 = np.ones((25, 25), dtype=float)
        table1 = aperture_photometry(data1, aper)
        assert_allclose(table1['aperture_sum'], true_flux)

        unit = u.adu
        data2 = u.Quantity(data1 * unit)
        table2 = aperture_photometry(data2, aper)
        assert_allclose(table2['aperture_sum'].value, true_flux)
        assert table2['aperture_sum'].unit == data2.unit == unit

        error1 = np.ones((25, 25))
        match = 'then they both must have the same units'
        with pytest.raises(ValueError, match=match):
            # data has unit, but error does not
            aperture_photometry(data2, aper, error=error1)

        error2 = u.Quantity(error1 * u.Jy)
        with pytest.raises(ValueError, match=match):
            # data and error have different units
            aperture_photometry(data2, aper, error=error2)

    def test_error_units(self):
        """
        Test aperture_photometry when error has units (see #176).
        """
        data1 = np.ones((40, 40), dtype=float)
        data2 = u.Quantity(data1, unit=u.adu)
        error = u.Quantity(data1, unit=u.adu)
        radius = 3
        true_flux = np.pi * radius * radius
        unit = u.adu
        position = (20, 20)
        aperture = CircularAperture(position, radius)
        table1 = aperture_photometry(data2, aperture, error=error)
        assert_allclose(table1['aperture_sum'].value, true_flux)
        assert_allclose(table1['aperture_sum_err'].value,
                        expected_sum_err(aperture, data1))
        assert table1['aperture_sum'].unit == unit
        assert table1['aperture_sum_err'].unit == unit

    def test_mask(self):
        """
        Test that aperture_photometry does not modify the input data or
        error array when a mask is input.
        """
        data = np.ones((5, 5))
        aperture = CircularAperture((2, 2), 2.0)
        mask = np.zeros_like(data, dtype=bool)
        data[2, 2] = 100.0  # bad pixel
        mask[2, 2] = True
        error = np.sqrt(data)
        data_in = data.copy()
        error_in = error.copy()
        t1 = aperture_photometry(data, aperture, error=error, mask=mask)
        assert_equal(data, data_in)
        assert_equal(error, error_in)
        assert_allclose(t1['aperture_sum'][0], 11.5663706144)
        t2 = aperture_photometry(data, aperture)
        assert_allclose(t2['aperture_sum'][0], 111.566370614)

    @pytest.mark.parametrize('value', [np.nan, np.inf])
    def test_nan_inf_mask(self, value):
        """
        Test that nans and infs are properly masked [#267].
        """
        data = np.ones((9, 9))
        mask = np.zeros_like(data, dtype=bool)
        data[4, 4] = value
        mask[4, 4] = True
        radius = 2.0
        aper = CircularAperture((4, 4), radius)
        tbl = aperture_photometry(data, aper, mask=mask)
        desired = (np.pi * radius**2) - 1
        assert_allclose(tbl['aperture_sum'], desired)

    @pytest.mark.parametrize('units', [False, True])
    def test_nddata_input(self, units):
        data = np.arange(400).reshape((20, 20))
        error = np.sqrt(data)
        mask = np.zeros((20, 20), dtype=bool)
        mask[8:13, 8:13] = True
        if units:
            unit = u.Jy
            data = data * unit
            error = error * unit
        else:
            unit = None

        wcs = make_wcs(data.shape, position_angle=60 * u.deg)
        skycoord = wcs.pixel_to_world(10, 10)
        aper = SkyCircularAperture(skycoord, r=0.7 * u.arcsec)

        tbl1 = aperture_photometry(data, aper, error=error, mask=mask, wcs=wcs)

        uncertainty = StdDevUncertainty(error)
        nddata = NDData(data, uncertainty=uncertainty, mask=mask, wcs=wcs,
                        unit=unit)
        tbl2 = aperture_photometry(nddata, aper)

        for column in tbl1.columns:
            if column == 'sky_center':  # cannot test SkyCoord equality
                continue
            assert_allclose(tbl1[column], tbl2[column])

        match = 'keyword is ignored. Its value is obtained from the input'
        with pytest.warns(AstropyUserWarning, match=match):
            aperture_photometry(nddata, aper, error=error)


class TestExactOverlap:
    """
    Tests for the exact overlap grid and the aperture bounding boxes.
    """

    @pytest.mark.parametrize(('x', 'y', 'r'), TEST_ELLIPSE_EXACT_APERTURES)
    def test_ellipse_exact_grid(self, x, y, r):
        """
        Test elliptical exact aperture photometry on a grid of pixel
        positions.

        This is a regression test for the bug discovered in this issue:
        https://github.com/astropy/photutils/issues/198
        """
        data = np.ones((10, 10))

        aperture = EllipticalAperture((x, y), a=r, b=r, theta=0.0)
        t = aperture_photometry(data, aperture, method='exact')
        actual = t['aperture_sum'][0] / (np.pi * r**2)
        assert_allclose(actual, 1)

    def test_rectangular_bbox(self):
        # Test odd sizes
        width = 7
        height = 3
        a = RectangularAperture((50, 50), w=width, h=height, theta=0)
        assert a.bbox.shape == (height, width)

        a = RectangularAperture((50.5, 50.5), w=width, h=height, theta=0)
        assert a.bbox.shape == (height + 1, width + 1)

        a = RectangularAperture((50, 50), w=width, h=height,
                                theta=np.deg2rad(90.0))
        assert a.bbox.shape == (width, height)

        # Test even sizes
        width = 8
        height = 4
        a = RectangularAperture((50, 50), w=width, h=height, theta=0)
        assert a.bbox.shape == (height + 1, width + 1)

        a = RectangularAperture((50.5, 50.5), w=width, h=height, theta=0)
        assert a.bbox.shape == (height, width)

        a = RectangularAperture((50.5, 50.5), w=width, h=height,
                                theta=np.deg2rad(90.0))
        assert a.bbox.shape == (width, height)

    def test_elliptical_bbox(self):
        # Integer axes
        a = 7
        b = 3
        ap = EllipticalAperture((50, 50), a=a, b=b, theta=0)
        assert ap.bbox.shape == (2 * b + 1, 2 * a + 1)

        ap = EllipticalAperture((50.5, 50.5), a=a, b=b, theta=0)
        assert ap.bbox.shape == (2 * b, 2 * a)

        ap = EllipticalAperture((50, 50), a=a, b=b, theta=np.deg2rad(90.0))
        assert ap.bbox.shape == (2 * a + 1, 2 * b + 1)

        # Fractional axes
        a = 7.5
        b = 4.5
        ap = EllipticalAperture((50, 50), a=a, b=b, theta=0)
        assert ap.bbox.shape == (2 * b, 2 * a)

        ap = EllipticalAperture((50.5, 50.5), a=a, b=b, theta=0)
        assert ap.bbox.shape == (2 * b + 1, 2 * a + 1)

        ap = EllipticalAperture((50, 50), a=a, b=b, theta=np.deg2rad(90.0))
        assert ap.bbox.shape == (2 * a, 2 * b)


class TestApertureRepr:
    """
    Tests for the aperture repr and str output.
    """

    def test_pixel(self):
        aper = CircularAperture((10, 20), r=3.0)
        assert repr(aper).startswith('CircularAperture(')
        assert str(aper).startswith(
            '<photutils.aperture.CircularAperture>')

        aper = CircularAnnulus((10, 20), r_in=3.0, r_out=5.0)
        assert repr(aper).startswith('CircularAnnulus(')
        assert str(aper).startswith(
            '<photutils.aperture.CircularAnnulus>')

        aper = EllipticalAperture((10, 20), a=5.0, b=3.0, theta=15.0)
        assert repr(aper).startswith('EllipticalAperture(')
        assert str(aper).startswith(
            '<photutils.aperture.EllipticalAperture>')

        aper = EllipticalAnnulus((10, 20), a_in=4.0, a_out=8.0, b_out=4.0,
                                 theta=15.0)
        assert repr(aper).startswith('EllipticalAnnulus(')
        assert str(aper).startswith(
            '<photutils.aperture.EllipticalAnnulus>')

        aper = RectangularAperture((10, 20), w=5.0, h=3.0, theta=15.0)
        assert repr(aper).startswith('RectangularAperture(')
        assert str(aper).startswith(
            '<photutils.aperture.RectangularAperture>')

        aper = RectangularAnnulus((10, 20), w_in=4.0, w_out=8.0, h_out=4.0,
                                  theta=15.0)
        assert repr(aper).startswith('RectangularAnnulus(')
        assert str(aper).startswith(
            '<photutils.aperture.RectangularAnnulus>')

    def test_sky(self):
        s = SkyCoord([1, 2], [3, 4], unit='deg')

        aper = SkyCircularAperture(s, r=3 * u.deg)
        a_repr = ('SkyCircularAperture(<SkyCoord (ICRS): (ra, dec) in deg\n'
                  '    [(1., 3.), (2., 4.)]>, r=3.0 deg)')
        a_str = ('<photutils.aperture.SkyCircularAperture>\n'
                 'positions: <SkyCoord '
                 '(ICRS): (ra, dec) in deg\n    [(1., 3.), (2., 4.)]>\n'
                 'r: 3.0 deg')

        assert repr(aper) == a_repr
        assert str(aper) == a_str

        aper = SkyCircularAnnulus(s, r_in=3.0 * u.deg, r_out=5 * u.deg)
        a_repr = ('SkyCircularAnnulus(<SkyCoord (ICRS): (ra, dec) in deg\n'
                  '    [(1., 3.), (2., 4.)]>, r_in=3.0 deg, r_out=5.0 deg)')
        a_str = ('<photutils.aperture.SkyCircularAnnulus>\n'
                 'positions: <SkyCoord '
                 '(ICRS): (ra, dec) in deg\n    [(1., 3.), (2., 4.)]>\n'
                 'r_in: 3.0 deg\nr_out: 5.0 deg')

        assert repr(aper) == a_repr
        assert str(aper) == a_str

        aper = SkyEllipticalAperture(s, a=3 * u.deg, b=5 * u.deg,
                                     theta=15 * u.deg)
        a_repr = ('SkyEllipticalAperture(<SkyCoord (ICRS): (ra, dec) in '
                  'deg\n    [(1., 3.), (2., 4.)]>, a=3.0 deg, b=5.0 deg, '
                  'theta=15.0 deg)')
        a_str = ('<photutils.aperture.SkyEllipticalAperture>\n'
                 'positions: <SkyCoord '
                 '(ICRS): (ra, dec) in deg\n    [(1., 3.), (2., 4.)]>\n'
                 'a: 3.0 deg\nb: 5.0 deg\ntheta: 15.0 deg')

        assert repr(aper) == a_repr
        assert str(aper) == a_str

        aper = SkyEllipticalAnnulus(s, a_in=3 * u.deg, a_out=5 * u.deg,
                                    b_out=3 * u.deg, theta=15 * u.deg)
        a_repr = ('SkyEllipticalAnnulus(<SkyCoord (ICRS): (ra, dec) in '
                  'deg\n    [(1., 3.), (2., 4.)]>, a_in=3.0 deg, '
                  'a_out=5.0 deg, b_in=1.8 deg, b_out=3.0 deg, '
                  'theta=15.0 deg)')
        a_str = ('<photutils.aperture.SkyEllipticalAnnulus>\n'
                 'positions: <SkyCoord '
                 '(ICRS): (ra, dec) in deg\n    [(1., 3.), (2., 4.)]>\n'
                 'a_in: 3.0 deg\na_out: 5.0 deg\nb_in: 1.8 deg\n'
                 'b_out: 3.0 deg\ntheta: 15.0 deg')

        assert repr(aper) == a_repr
        assert str(aper) == a_str

        aper = SkyRectangularAperture(s, w=3 * u.deg, h=5 * u.deg,
                                      theta=15 * u.deg)
        a_repr = ('SkyRectangularAperture(<SkyCoord (ICRS): (ra, dec) in '
                  'deg\n    [(1., 3.), (2., 4.)]>, w=3.0 deg, h=5.0 deg'
                  ', theta=15.0 deg)')
        a_str = ('<photutils.aperture.SkyRectangularAperture>\n'
                 'positions: <SkyCoord '
                 '(ICRS): (ra, dec) in deg\n    [(1., 3.), (2., 4.)]>\n'
                 'w: 3.0 deg\nh: 5.0 deg\ntheta: 15.0 deg')

        assert repr(aper) == a_repr
        assert str(aper) == a_str

        aper = SkyRectangularAnnulus(s, w_in=5 * u.deg, w_out=10 * u.deg,
                                     h_out=6 * u.deg, theta=15 * u.deg)
        a_repr = ('SkyRectangularAnnulus(<SkyCoord (ICRS): (ra, dec) in deg'
                  '\n    [(1., 3.), (2., 4.)]>, w_in=5.0 deg, '
                  'w_out=10.0 deg, h_in=3.0 deg, h_out=6.0 deg, '
                  'theta=15.0 deg)')
        a_str = ('<photutils.aperture.SkyRectangularAnnulus>\n'
                 'positions: <SkyCoord '
                 '(ICRS): (ra, dec) in deg\n    [(1., 3.), (2., 4.)]>\n'
                 'w_in: 5.0 deg\nw_out: 10.0 deg\nh_in: 3.0 deg\n'
                 'h_out: 6.0 deg\ntheta: 15.0 deg')

        assert repr(aper) == a_repr
        assert str(aper) == a_str


class TestInputValidation:
    """
    Tests for the aperture_photometry input validation.
    """

    def test_invalid_inputs(self):
        data = np.ones((11, 11))
        aper = CircularAperture((5, 5), r=3)
        wcs = make_wcs(data.shape, position_angle=60 * u.deg)
        sky_aper = aper.to_sky(wcs=wcs)

        match = 'A WCS transform must be defined'
        with pytest.raises(ValueError, match=match):
            aperture_photometry(data, sky_aper)

        aper2 = CircularAperture((7, 7), r=3)
        sky_aper2 = aper2.to_sky(wcs=wcs)
        apers = [aper, aper2]
        sky_apers = [sky_aper, sky_aper2]

        match = 'Input apertures must all have identical positions'
        with pytest.raises(ValueError, match=match):
            aperture_photometry(data, apers)
        with pytest.raises(ValueError, match=match):
            aperture_photometry(data, sky_apers, wcs=wcs)

        data = np.ones((11, 11))
        aper = CircularAperture((5, 5), r=3)
        match = 'subpixels must be a positive integer'
        for subpixels in (0, -1):
            with pytest.raises(ValueError, match=match):
                aperture_photometry(data, aper, method='subpixel',
                                    subpixels=subpixels)
        match = 'subpixels must be an integer'
        for subpixels in (2.0, 2.5, True):
            with pytest.raises(TypeError, match=match):
                aperture_photometry(data, aper, method='subpixel',
                                    subpixels=subpixels)

    def test_mask_validation(self):
        """
        Test that the mask must be a boolean array with the same shape
        as the data.
        """
        data = np.ones((11, 11))
        aper = CircularAperture((5, 5), r=3)

        # A nested list of bools is converted to a boolean array
        mask_list = [[False] * 11 for _ in range(11)]
        tbl1 = aperture_photometry(data, aper, mask=np.array(mask_list))
        tbl2 = aperture_photometry(data, aper, mask=mask_list)
        assert_allclose(tbl2['aperture_sum'], tbl1['aperture_sum'])

        match = 'mask must be a boolean array'
        with pytest.raises(TypeError, match=match):
            aperture_photometry(data, aper, mask=np.zeros(data.shape,
                                                          dtype=int))

        # The mask of a MaskedArray input is combined with the input
        # mask only after the input mask is validated
        data_ma = np.ma.MaskedArray(data, mask=np.eye(11, dtype=bool))
        with pytest.raises(TypeError, match=match):
            aperture_photometry(data_ma, aper, mask=np.zeros(data.shape,
                                                             dtype=int))

        match = 'mask must have the same shape as data'
        with pytest.raises(ValueError, match=match):
            aperture_photometry(data, aper,
                                mask=np.zeros((3, 3), dtype=bool))

    @pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
    def test_unsupported_region_input(self):
        # regions is an optional dependency
        from regions import LinePixelRegion, PixCoord

        region = LinePixelRegion(start=PixCoord(x=1, y=1),
                                 end=PixCoord(x=5, y=5))
        data = np.ones((10, 10))
        match = r'Cannot convert .* to an Aperture object'
        with pytest.raises(TypeError, match=match):
            aperture_photometry(data, region)


class TestApertureMetadata:
    """
    Tests for the aperture metadata stored in the output table.
    """

    def test_metadata(self):
        x = [10, 20, 3]
        y = [3, 5, 10]
        xypos = list(zip(x, y, strict=False))
        a1 = CircularAperture(xypos, r=3)
        a2 = CircularAperture(xypos, r=4)
        a3 = CircularAnnulus(xypos, 5, 10)
        a4 = EllipticalAperture(xypos, 10, 5, theta=10 * u.deg)
        a5 = EllipticalAnnulus(xypos, a_in=5, a_out=10, b_in=3, b_out=5,
                               theta=20 * u.deg)
        a6 = RectangularAperture(xypos, 10, 5, theta=30 * u.deg)
        a7 = RectangularAnnulus(xypos, w_in=5, w_out=10, h_in=3, h_out=5,
                                theta=40 * u.deg)
        apers = (a1, a2, a3, a4, a5, a6, a7)
        data = np.ones((50, 50))
        tbl = aperture_photometry(data, apers)

        for i, aper in enumerate(apers):
            assert tbl.meta[f'aperture{i}'] == aper.__class__.__name__
            params = aper._params
            for param in params:
                if param != 'positions':
                    assert (tbl.meta[f'aperture{i}_{param}']
                            == getattr(aper, param))

        wcs = make_wcs(data.shape, position_angle=60 * u.deg)
        skycoord = wcs.pixel_to_world(10, 10)
        unit = u.arcsec
        saper = SkyEllipticalAnnulus(skycoord, a_in=0.1 * unit,
                                     a_out=0.2 * unit,
                                     b_in=0.05 * unit, b_out=0.1 * unit,
                                     theta=10 * u.deg)
        tbl = aperture_photometry(data, saper, wcs=wcs)
        assert tbl.meta['aperture'] == saper.__class__.__name__
        assert tbl.meta['aperture_a_in'] == saper.a_in
        assert tbl.meta['aperture_a_out'] == saper.a_out
        assert tbl.meta['aperture_b_out'] == saper.b_out
        assert tbl.meta['aperture_theta'] == saper.theta


class TestPartialPixelErrorWeights:
    """
    Tests that flux errors weight the pixel variances by the squared
    overlap fractions.

    The reported flux is sum(w * data) over the aperture pixels, where
    ``w`` is the pixel overlap fraction. With independent pixel errors,
    its variance is sum(w**2 * sigma**2), so boundary pixels must
    contribute their variance weighted by the squared fraction.
    """

    @pytest.fixture(name='scene')
    def fixture_scene(self):
        """
        A deterministic image and nonuniform error array.
        """
        rng = np.random.default_rng(seed=123)
        data = rng.normal(10.0, 1.0, (25, 25))
        error = rng.uniform(0.5, 1.5, (25, 25))
        return data, error

    @pytest.mark.parametrize(('method', 'subpixels'),
                             [('exact', 5), ('subpixel', 3)])
    def test_batch_path(self, scene, method, subpixels):
        data, error = scene
        aperture = CircularAperture((12.2, 11.7), 3.3)
        table = aperture_photometry(data, aperture, error=error,
                                    method=method, subpixels=subpixels)
        expected = expected_sum_err(aperture, error, method=method,
                                    subpixels=subpixels)
        assert_allclose(table['aperture_sum_err'][0], expected)

    @pytest.mark.parametrize(('method', 'subpixels'),
                             [('exact', 5), ('subpixel', 3)])
    def test_mask_path(self, scene, method, subpixels):
        data, error = scene
        aperture = NoBatchCircularAperture((12.2, 11.7), 3.3)
        table = aperture_photometry(data, aperture, error=error,
                                    method=method, subpixels=subpixels)
        expected = expected_sum_err(aperture, error, method=method,
                                    subpixels=subpixels)
        assert_allclose(table['aperture_sum_err'][0], expected)
