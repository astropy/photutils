# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the wcs module.
"""

import warnings

import astropy.units as u
import numpy as np
import pytest
from astropy.table import Column, MaskedColumn
from astropy.utils.exceptions import AstropyUserWarning
from astropy.utils.masked import Masked
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_area
from astropy.wcs.wcsapi import SlicedLowLevelWCS
from numpy.testing import assert_allclose, assert_equal

from photutils.simulation import make_gwcs
from photutils.utils._optional_deps import HAS_GWCS
from photutils.utils._wcs_helpers import compute_pixel_to_sky_jacobians
from photutils.utils.tests.wcs_test_helpers import (
    INVALID_WCS_PARAMS, SIP_WCS_PARAM, WCS_CDELT_ARCSEC, WCS_CENTER,
    make_coupled_cube_slice_wcs, make_cube_wcs, make_frameless_gwcs,
    make_sip_wcs)
from photutils.utils.wcs import (compute_pixel_area_map, compute_pixel_areas,
                                 pixel_to_sky_covariance)

UNIFORM_AREA = WCS_CDELT_ARCSEC**2


def _make_sip_wcs(shape, *, coeff=2e-5):
    """
    Build a TAN-SIP WCS whose pixel area varies smoothly across an array
    of the given shape.
    """
    return make_sip_wcs(shape=shape, coeffs={'A_2_0': coeff, 'B_0_2': coeff})


def _make_wide_tan_wcs(shape, *, deg_per_pix=0.01):
    """
    Build a TAN WCS whose pixels are large enough that the pixel area
    varies non-polynomially across the field.

    A quadratic SIP distortion is reproduced exactly by the bicubic
    spline in ``compute_pixel_area_map``, so it cannot detect an interpolation
    error. The gnomonic area factor of a wide field can.
    """
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [shape[1] / 2 + 0.5, shape[0] / 2 + 0.5]
    wcs.wcs.crval = [WCS_CENTER.ra.deg, WCS_CENTER.dec.deg]
    wcs.wcs.cdelt = [-deg_per_pix, deg_per_pix]
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    return wcs


ALLSKY_SHAPE = (180, 360)


def _make_allsky_wcs(projection):
    """
    Build an all-sky WCS with 1 degree pixels in the given
    projection (e.g., ``'CAR'`` or ``'AIT'``) for an array of shape
    ``ALLSKY_SHAPE``.
    """
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [ALLSKY_SHAPE[1] / 2 + 0.5, ALLSKY_SHAPE[0] / 2 + 0.5]
    wcs.wcs.crval = [0.0, 0.0]
    wcs.wcs.cdelt = [-1.0, 1.0]
    wcs.wcs.ctype = [f'RA---{projection}', f'DEC--{projection}']
    return wcs


def _make_cd_wcs(cd_deg):
    """
    Build a TAN WCS with the given CD matrix in degrees per pixel.
    """
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [10.5, 10.5]
    wcs.wcs.crval = [WCS_CENTER.ra.deg, WCS_CENTER.dec.deg]
    wcs.wcs.cd = cd_deg
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    return wcs


class TestComputePixelAreas:
    def test_uniform_wcs(self, simple_wcs):
        x = np.array([2.0, 10.0, 17.3])
        y = np.array([1.5, 10.0, 4.0])
        areas = compute_pixel_areas(simple_wcs, x, y)
        assert areas.shape == (3,)
        assert_allclose(areas, UNIFORM_AREA, rtol=1e-6)

    def test_scalar_input(self, simple_wcs):
        area = compute_pixel_areas(simple_wcs, 10.0, 10.0)
        assert isinstance(area, float)
        assert_allclose(area, UNIFORM_AREA, rtol=1e-6)

    @pytest.mark.parametrize('shape', [(3, 7), (4, 3), (2, 3, 4)])
    def test_input_shape_preserved(self, shape):
        wcs = _make_sip_wcs((200, 200))
        rng = np.random.default_rng(0)
        x = rng.uniform(0, 199, shape)
        y = rng.uniform(0, 199, shape)
        areas = compute_pixel_areas(wcs, x, y)
        assert areas.shape == shape
        expected = compute_pixel_areas(wcs, x.ravel(), y.ravel())
        assert_allclose(areas.ravel(), expected, rtol=1e-12)

    def test_shape_mismatch(self, simple_wcs):
        match = 'y must have the same shape as x'
        with pytest.raises(ValueError, match=match):
            compute_pixel_areas(simple_wcs, [1.0, 2.0], [1.0, 2.0, 3.0])

    @pytest.mark.parametrize(('bad_wcs', 'error', 'match'),
                             INVALID_WCS_PARAMS, indirect=['bad_wcs'])
    def test_invalid_wcs(self, bad_wcs, error, match):
        with pytest.raises(error, match=match):
            compute_pixel_areas(bad_wcs, 10.0, 10.0)

    def test_low_level_wcs(self, simple_wcs):
        """
        Test that a WCS with only the low-level interface is accepted.
        """
        cube_wcs = make_cube_wcs()
        cube_wcs.wcs.crpix[:2] = simple_wcs.wcs.crpix
        cube_wcs.wcs.crval[:2] = simple_wcs.wcs.crval
        cube_wcs.wcs.cdelt[:2] = simple_wcs.wcs.cdelt
        wcs = SlicedLowLevelWCS(cube_wcs, 0)
        area = compute_pixel_areas(wcs, 10.0, 10.0)
        assert_allclose(area, UNIFORM_AREA, rtol=1e-6)

    def test_nonsquare_pixels(self, nonsquare_wcs):
        expected = (0.03 * 3600) * (0.05 * 3600)
        area = compute_pixel_areas(nonsquare_wcs, 10.0, 10.0)
        assert_allclose(area, expected, rtol=1e-6)

    def test_sheared_wcs(self):
        cd = np.array([[-2.0e-5, 0.5e-5], [0.3e-5, 3.0e-5]])
        wcs = _make_cd_wcs(cd)
        expected = np.abs(np.linalg.det(cd)) * 3600**2
        area = compute_pixel_areas(wcs, 10.0, 10.0)
        assert_allclose(area, expected, rtol=1e-6)

    def test_flipped_parity_is_positive(self, flipped_wcs):
        area = compute_pixel_areas(flipped_wcs, 10.0, 10.0)
        assert area > 0
        assert_allclose(area, UNIFORM_AREA, rtol=1e-6)

    @pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
    def test_nonfinite_position(self, simple_wcs, bad):
        x = np.array([10.0, bad, 10.0])
        y = np.array([10.0, 10.0, bad])
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            areas = compute_pixel_areas(simple_wcs, x, y)
        assert_allclose(areas[0], UNIFORM_AREA, rtol=1e-6)
        assert np.all(np.isnan(areas[1:]))

    def test_outside_projection(self):
        # An all-sky Aitoff map has corners outside the projection
        wcs = _make_allsky_wcs('AIT')
        areas = compute_pixel_areas(wcs, [0.0, 180.0], [0.0, 90.0])
        assert np.isnan(areas[0])
        assert np.isfinite(areas[1])
        assert areas[1] > 0

    def test_varies_with_distortion(self):
        wcs = _make_sip_wcs((200, 200))
        areas = compute_pixel_areas(wcs, np.array([10.0, 190.0]),
                                    np.array([10.0, 190.0]))
        assert not np.isclose(areas[0], areas[1], rtol=1e-4)


class TestPixelAreaMap:
    def test_uniform_wcs(self, simple_wcs):
        shape = (20, 30)
        area = compute_pixel_area_map(simple_wcs, shape)
        assert isinstance(area, np.ndarray)
        assert area.shape == shape
        assert_allclose(area, UNIFORM_AREA, rtol=1e-6)

    def test_matches_point_values_with_distortion(self):
        shape = (300, 200)
        wcs = _make_sip_wcs(shape)
        area = compute_pixel_area_map(wcs, shape)

        # The distortion must actually produce a gradient
        assert np.ptp(area) / area.mean() > 1e-3

        rng = np.random.default_rng(0)
        y = rng.integers(0, shape[0], 50)
        x = rng.integers(0, shape[1], 50)
        expected = compute_pixel_areas(wcs, x, y)
        assert_allclose(area[y, x], expected, rtol=1e-6)

    @pytest.mark.parametrize('shape', [(1, 1), (2, 5), (10, 10), (65, 3),
                                       (3, 130)])
    def test_small_shapes(self, shape):
        wcs = _make_sip_wcs(shape)
        area = compute_pixel_area_map(wcs, shape)
        assert area.shape == shape
        yy, xx = np.mgrid[:shape[0], :shape[1]]
        expected = compute_pixel_areas(wcs, xx.ravel(), yy.ravel())
        assert_allclose(area.ravel(), expected, rtol=1e-6)

    def test_matches_point_values_wide_field(self):
        shape = (300, 200)
        wcs = _make_wide_tan_wcs(shape)
        area = compute_pixel_area_map(wcs, shape)

        # The gnomonic projection must actually produce a gradient
        assert np.ptp(area) / area.mean() > 1e-3

        rng = np.random.default_rng(0)
        y = rng.integers(0, shape[0], 50)
        x = rng.integers(0, shape[1], 50)
        expected = compute_pixel_areas(wcs, x, y)
        assert_allclose(area[y, x], expected, rtol=1e-6)

    def test_step_independent(self):
        shape = (1040, 1040)
        wcs = _make_wide_tan_wcs(shape)
        fine = compute_pixel_area_map(wcs, shape, step=16)
        coarse = compute_pixel_area_map(wcs, shape, step=128)
        assert_allclose(fine, coarse, rtol=1e-6)

    @pytest.mark.parametrize('step', [7, 1000])
    def test_step_capped(self, step):
        """
        Test that a step larger than min(shape) // 8 is reduced to
        it with a warning, so the result is identical to that of the
        largest allowed step and differs from a smaller step.
        """
        shape = (64, 48)
        wcs = _make_wide_tan_wcs(shape, deg_per_pix=0.2)
        capped = compute_pixel_area_map(wcs, shape, step=6)
        match = f'step={step} was reduced to 6 '
        with pytest.warns(AstropyUserWarning, match=match):
            area = compute_pixel_area_map(wcs, shape, step=step)
        assert np.array_equal(area, capped)
        smaller = compute_pixel_area_map(wcs, shape, step=5)
        assert not np.array_equal(smaller, capped)

    def test_default_step_small_image(self):
        """
        Test that the default step is silently reduced on a small image
        and equals the largest allowed step.
        """
        shape = (64, 48)
        wcs = _make_wide_tan_wcs(shape, deg_per_pix=0.2)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            area = compute_pixel_area_map(wcs, shape)
            expected = compute_pixel_area_map(wcs, shape, step=6)
        assert np.array_equal(area, expected)

    def test_default_step_large_image(self):
        shape = (600, 520)
        wcs = _make_wide_tan_wcs(shape)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            area = compute_pixel_area_map(wcs, shape)
            expected = compute_pixel_area_map(wcs, shape, step=64)
        assert np.array_equal(area, expected)

    @pytest.mark.parametrize('projection', ['CAR', 'AIT'])
    def test_coarse_grid_outside_projection(self, projection):
        """
        Test all-sky maps whose padded coarse grid leaves the valid
        region of the projection.

        Every pixel of the CAR map is valid, while the AIT map has
        corners outside the projection. In both cases the map must
        match the directly evaluated areas pixel for pixel, including
        the NaN pattern.
        """
        wcs = _make_allsky_wcs(projection)
        yy, xx = np.mgrid[:ALLSKY_SHAPE[0], :ALLSKY_SHAPE[1]]
        expected = compute_pixel_areas(wcs, xx, yy)
        area = compute_pixel_area_map(wcs, ALLSKY_SHAPE)
        assert area.shape == ALLSKY_SHAPE
        assert_allclose(area, expected, rtol=1e-12, equal_nan=True)

        finite = np.isfinite(expected)
        if projection == 'CAR':
            assert np.all(finite)
        else:
            assert 0 < finite.mean() < 1

    @pytest.mark.parametrize('shape', [(1, 1), (2, 5), (65, 3), (300, 200),
                                       (600, 520)])
    def test_exact_matches_direct_evaluation(self, shape):
        """
        Test that ``interpolate=False`` returns the areas evaluated
        directly at every pixel, without any interpolation.

        The largest shape has more pixels than one evaluation block,
        with a partial final block, so it also checks that the blocks
        are stitched together correctly.
        """
        wcs = _make_wide_tan_wcs(shape)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            area = compute_pixel_area_map(wcs, shape, interpolate=False)
        assert isinstance(area, np.ndarray)
        assert area.shape == shape
        yy, xx = np.mgrid[:shape[0], :shape[1]]
        expected = compute_pixel_areas(wcs, xx, yy)
        assert np.array_equal(area, expected)

    def test_exact_agrees_with_interpolated(self):
        shape = (300, 200)
        wcs = _make_wide_tan_wcs(shape)
        exact = compute_pixel_area_map(wcs, shape, interpolate=False)
        interpolated = compute_pixel_area_map(wcs, shape)
        assert np.ptp(exact) / exact.mean() > 1e-3
        assert_allclose(interpolated, exact, rtol=1e-6)

    def test_exact_outside_projection(self):
        """
        Test that ``interpolate=False`` keeps the NaN pattern of the
        pixels outside the projection.
        """
        wcs = _make_allsky_wcs('AIT')
        area = compute_pixel_area_map(wcs, ALLSKY_SHAPE, interpolate=False)
        yy, xx = np.mgrid[:ALLSKY_SHAPE[0], :ALLSKY_SHAPE[1]]
        expected = compute_pixel_areas(wcs, xx, yy)
        assert np.array_equal(area, expected, equal_nan=True)
        assert 0 < np.isfinite(area).mean() < 1

    @pytest.mark.parametrize(('shape', 'step'),
                             [((300, 200), 1), ((12, 9), None),
                              ((12, 9), 1)])
    def test_step_one_is_exact(self, shape, step):
        """
        Test that a step of 1, explicit or from the default on a tiny
        image, evaluates every pixel directly instead of interpolating.
        """
        wcs = _make_wide_tan_wcs(shape)
        exact = compute_pixel_area_map(wcs, shape, interpolate=False)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            area = compute_pixel_area_map(wcs, shape, step=step)
        assert np.array_equal(area, exact)

    def test_step_capped_to_one(self):
        """
        Test that a step capped to 1 on a tiny image warns that every
        pixel is evaluated directly and gives the exact map.
        """
        shape = (12, 9)
        wcs = _make_wide_tan_wcs(shape)
        exact = compute_pixel_area_map(wcs, shape, interpolate=False)
        match = ('step=64 was reduced to 1, so the area is evaluated '
                 'directly at every pixel')
        with pytest.warns(AstropyUserWarning, match=match):
            area = compute_pixel_area_map(wcs, shape, step=64)
        assert np.array_equal(area, exact)

    @pytest.mark.parametrize('interpolate', ['no', None, 0, 1])
    def test_invalid_interpolate(self, simple_wcs, interpolate):
        match = f'interpolate must be a boolean, got {interpolate!r}'
        with pytest.raises(TypeError, match=match):
            compute_pixel_area_map(simple_wcs, (20, 20),
                                   interpolate=interpolate)

    @pytest.mark.parametrize('step', [1, 16, 1000])
    def test_exact_rejects_step(self, simple_wcs, step):
        match = 'step must be None when interpolate=False'
        with pytest.raises(ValueError, match=match):
            compute_pixel_area_map(simple_wcs, (20, 20), step=step,
                                   interpolate=False)

    @pytest.mark.parametrize(('step', 'error', 'match'), [
        (0, ValueError, 'step must be a positive integer'),
        (-4, ValueError, 'step must be a positive integer'),
        (2.0, TypeError, 'step must be an integer'),
        (2.5, TypeError, 'step must be an integer'),
        (True, TypeError, 'step must be an integer'),
    ])
    def test_invalid_step(self, simple_wcs, step, error, match):
        with pytest.raises(error, match=match):
            compute_pixel_area_map(simple_wcs, (20, 20), step=step)

    @pytest.mark.parametrize('shape', [(20,), (20, 20, 20), (0, 20),
                                       (20, -1), (20.0, 20), (True, 20)])
    def test_invalid_shape(self, simple_wcs, shape):
        match = 'shape must be two positive integers'
        with pytest.raises(ValueError, match=match):
            compute_pixel_area_map(simple_wcs, shape)
        with pytest.raises(ValueError, match=match):
            compute_pixel_area_map(simple_wcs, shape, interpolate=False)

    @pytest.mark.parametrize('interpolate', [True, False])
    @pytest.mark.parametrize(('bad_wcs', 'error', 'match'),
                             INVALID_WCS_PARAMS, indirect=['bad_wcs'])
    def test_invalid_wcs(self, bad_wcs, error, match, interpolate):
        with pytest.raises(error, match=match):
            compute_pixel_area_map(bad_wcs, (20, 30),
                                   interpolate=interpolate)

    @pytest.mark.skipif(not HAS_GWCS, reason='gwcs is required')
    def test_gwcs_bounding_box(self):
        shape = (40, 50)
        gwcs = make_gwcs(shape, position_angle=60 * u.deg)
        gwcs.bounding_box = ((-0.5, shape[1] - 0.5), (-0.5, shape[0] - 0.5))
        area = compute_pixel_area_map(gwcs, shape)
        assert np.all(np.isfinite(area))
        # make_gwcs has a uniform 0.1 arcsec pixel scale
        assert_allclose(area, 0.01, rtol=1e-6)

    def test_matches_astropy_proj_plane_area(self, simple_wcs):
        expected = (proj_plane_pixel_area(simple_wcs) * u.deg**2).to_value(
            u.arcsec**2)
        area = compute_pixel_area_map(simple_wcs, (20, 20))
        assert_allclose(area, expected, rtol=1e-6)


def _sky_offsets(wcs, x, y, dx, dy):
    """
    Return the (longitude, latitude) offsets in arcsec of the sky
    position at pixel ``(x + dx, y + dy)`` from that at ``(x, y)``,
    measured with the astropy spherical offsets.
    """
    start = wcs.pixel_to_world(x, y)
    end = wcs.pixel_to_world(x + dx, y + dy)
    lon, lat = start.spherical_offsets_to(end)
    return lon.to_value(u.arcsec), lat.to_value(u.arcsec)


def _make_covariance(x_err, y_err, *, xy_cov=0.0):
    """
    Build pixel covariance matrices from the errors of the x and y
    coordinates and their covariance.
    """
    x_err, y_err, xy_cov = np.broadcast_arrays(
        np.asarray(x_err, dtype=float), np.asarray(y_err, dtype=float),
        np.asarray(xy_cov, dtype=float))
    covariance = np.empty((*x_err.shape, 2, 2))
    covariance[..., 0, 0] = x_err**2
    covariance[..., 1, 1] = y_err**2
    covariance[..., 0, 1] = xy_cov
    covariance[..., 1, 0] = xy_cov
    return covariance


class TestPixelToSkyCovariance:
    def test_uniform_wcs(self, simple_wcs):
        x = np.array([2.0, 10.0, 17.3])
        y = np.array([1.5, 10.0, 4.0])
        x_err = np.array([0.1, 0.2, 0.0])
        y_err = np.array([0.3, 0.05, 0.0])
        covariance = _make_covariance(x_err, y_err)
        sky_cov = pixel_to_sky_covariance(simple_wcs, x, y, covariance)
        assert sky_cov.unit == u.arcsec**2
        assert sky_cov.shape == (3, 2, 2)
        assert_allclose(sky_cov[:, 0, 0].value,
                        (x_err * WCS_CDELT_ARCSEC)**2, rtol=1e-6)
        assert_allclose(sky_cov[:, 1, 1].value,
                        (y_err * WCS_CDELT_ARCSEC)**2, rtol=1e-6)
        # The pixel axes are aligned with the sky axes to within the
        # convergence of the meridians away from the reference pixel.
        assert_allclose(sky_cov[:, 0, 1].value, 0.0,
                        atol=1e-4 * WCS_CDELT_ARCSEC**2)
        assert_equal(sky_cov[:, 1, 0], sky_cov[:, 0, 1])

    @pytest.mark.parametrize('wcs', ['rotated_wcs', SIP_WCS_PARAM,
                                     'nonsquare_wcs', 'flipped_wcs',
                                     'swapped_wcs'], indirect=True)
    @pytest.mark.parametrize('rho', [-1.0, -0.3, 0.0, 0.3, 1.0])
    def test_matches_spherical_offsets(self, wcs, rho):
        """
        Test the covariance against the propagation of the pixel errors
        through offsets measured independently with astropy.

        The steps are small enough that the offsets are linear in them.
        A correlation of +1 or -1 is the boundary of a valid
        covariance, where the variances must not be negative.
        """
        x = np.array([2.0, 10.0, 17.3])
        y = np.array([15.5, 10.0, 4.0])
        x_err = np.array([0.02, 0.05, 0.01])
        y_err = np.array([0.04, 0.01, 0.03])
        covariance = _make_covariance(x_err, y_err,
                                      xy_cov=rho * x_err * y_err)
        sky_cov = pixel_to_sky_covariance(wcs, x, y, covariance).value

        lon_x, lat_x = _sky_offsets(wcs, x, y, x_err, 0.0)
        lon_y, lat_y = _sky_offsets(wcs, x, y, 0.0, y_err)
        lon_var = lon_x**2 + lon_y**2 + 2 * rho * lon_x * lon_y
        lat_var = lat_x**2 + lat_y**2 + 2 * rho * lat_x * lat_y
        lon_lat = (lon_x * lat_x + lon_y * lat_y
                   + rho * (lon_x * lat_y + lon_y * lat_x))
        assert np.all(sky_cov[:, (0, 1), (0, 1)] >= 0)
        assert_allclose(np.sqrt(sky_cov[:, 0, 0]), np.sqrt(lon_var),
                        rtol=1e-5)
        assert_allclose(np.sqrt(sky_cov[:, 1, 1]), np.sqrt(lat_var),
                        rtol=1e-5)
        scale = np.sqrt(lon_var * lat_var)
        assert_allclose(sky_cov[:, 0, 1] / scale, lon_lat / scale,
                        atol=1e-5)
        assert_equal(sky_cov[:, 1, 0], sky_cov[:, 0, 1])

    def test_no_negative_variance(self, rotated_wcs):
        """
        Test that a variance that is zero to within rounding is never
        negative.

        Each matrix is a rank-1 matrix whose only direction maps to the
        latitude direction, so its longitude variance is zero. The
        product with the Jacobian gives a slightly negative value for
        about half of the matrices.
        """
        rng = np.random.default_rng(0)
        n_matrices = 1000
        x = rng.uniform(0.0, 19.0, n_matrices)
        y = rng.uniform(0.0, 19.0, n_matrices)
        jacobian = compute_pixel_to_sky_jacobians(rotated_wcs, x, y)
        vector = np.column_stack((jacobian[:, 0, 1], -jacobian[:, 0, 0]))
        vector /= np.hypot(vector[:, 0], vector[:, 1])[:, np.newaxis]
        covariance = (vector[:, :, np.newaxis] * vector[:, np.newaxis, :]
                      * rng.uniform(0.01, 1.0, n_matrices)[:, np.newaxis,
                                                           np.newaxis])
        product = jacobian @ covariance @ jacobian.transpose(0, 2, 1)
        assert np.count_nonzero(product[:, 0, 0] < 0) > 100

        sky_cov = pixel_to_sky_covariance(rotated_wcs, x, y, covariance)
        assert np.all(sky_cov[:, 0, 0] >= 0)
        assert np.all(sky_cov[:, 0, 0] < 1.0e-12 * sky_cov[:, 1, 1])

    def test_rotation_correlates_errors(self, rotated_wcs):
        """
        Test that independent pixel errors of different sizes are
        correlated on the sky for a rotated WCS.
        """
        covariance = _make_covariance(0.1, 0.3)
        sky_cov = pixel_to_sky_covariance(rotated_wcs, 10.0, 10.0,
                                          covariance).value
        corr = sky_cov[0, 1] / np.sqrt(sky_cov[0, 0] * sky_cov[1, 1])
        assert abs(corr) > 0.1

    def test_axis_order_independent(self, simple_wcs, swapped_wcs):
        x = np.array([2.0, 10.0, 17.3])
        y = np.array([15.5, 10.0, 4.0])
        covariance = _make_covariance(0.1, 0.2, xy_cov=0.01)
        expected = pixel_to_sky_covariance(simple_wcs, x, y, covariance)
        result = pixel_to_sky_covariance(swapped_wcs, x, y, covariance)
        assert_allclose(result, expected, rtol=1e-6)

    def test_scalar_input(self, simple_wcs):
        covariance = _make_covariance(0.1, 0.2)
        sky_cov = pixel_to_sky_covariance(simple_wcs, 10.0, 10.0,
                                          covariance)
        assert isinstance(sky_cov, u.Quantity)
        assert sky_cov.shape == (2, 2)
        assert_allclose(np.sqrt(np.diag(sky_cov.value)),
                        np.array([0.1, 0.2]) * WCS_CDELT_ARCSEC, rtol=1e-6)

    @pytest.mark.parametrize('shape', [(3, 7), (2, 3, 4)])
    def test_input_shape_preserved(self, shape):
        wcs = _make_sip_wcs((200, 200))
        rng = np.random.default_rng(0)
        x = rng.uniform(0, 199, shape)
        y = rng.uniform(0, 199, shape)
        covariance = _make_covariance(rng.uniform(0.01, 0.1, shape),
                                      rng.uniform(0.01, 0.1, shape))
        sky_cov = pixel_to_sky_covariance(wcs, x, y, covariance)
        assert sky_cov.shape == (*shape, 2, 2)
        expected = pixel_to_sky_covariance(wcs, x.ravel(), y.ravel(),
                                           covariance.reshape(-1, 2, 2))
        assert_allclose(sky_cov.reshape(-1, 2, 2), expected, rtol=1e-12)

    def test_covariance_broadcast(self, simple_wcs):
        """
        Test that a single matrix is used for every position.
        """
        x = np.array([2.0, 10.0, 17.3])
        y = np.array([1.5, 10.0, 4.0])
        covariance = _make_covariance(0.1, 0.2, xy_cov=0.01)
        sky_cov = pixel_to_sky_covariance(simple_wcs, x, y, covariance)
        expected = pixel_to_sky_covariance(simple_wcs, x, y,
                                           np.tile(covariance, (3, 1, 1)))
        assert sky_cov.shape == (3, 2, 2)
        assert_equal(sky_cov, expected)

    def test_shape_mismatch(self, simple_wcs):
        match = 'y must have the same shape as x'
        with pytest.raises(ValueError, match=match):
            pixel_to_sky_covariance(simple_wcs, [1.0, 2.0], [1.0, 2.0, 3.0],
                                    _make_covariance(0.1, 0.1))

    @pytest.mark.parametrize('shape', [(), (2,), (3,), (2, 3), (4, 2, 2),
                                       (3, 3, 3)])
    def test_covariance_shape(self, simple_wcs, shape):
        match = 'covariance must be broadcastable to the shape of x and y'
        with pytest.raises(ValueError, match=match):
            pixel_to_sky_covariance(simple_wcs, [1.0, 2.0, 3.0],
                                    [1.0, 2.0, 3.0], np.ones(shape))

    @pytest.mark.parametrize('x', [10.0, np.nan])
    def test_non_celestial_wcs(self, x):
        """
        Test that a WCS without celestial axes raises an error, even
        when no position is finite.
        """
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ['FREQ', 'STOKES']
        match = 'wcs must have exactly one celestial longitude axis'
        with pytest.raises(ValueError, match=match):
            pixel_to_sky_covariance(wcs, x, 10.0, _make_covariance(0.1, 0.1))

    def test_invalid_wcs_type(self):
        match = 'wcs must be a WCS object'
        with pytest.raises(TypeError, match=match):
            pixel_to_sky_covariance('wcs', 10.0, 10.0,
                                    _make_covariance(0.1, 0.1))

    def test_invalid_pixel_dimensions(self, simple_wcs):
        """
        Test that a WCS with celestial world axes but without exactly
        two pixel dimensions raises an error.

        A celestial WCS sliced to one pixel axis keeps both celestial
        world axes and would otherwise ignore the second pixel
        coordinate.
        """
        covariance = _make_covariance(0.1, 0.1)
        match = 'wcs must have exactly two pixel dimensions, but it has 3'
        with pytest.raises(ValueError, match=match):
            pixel_to_sky_covariance(make_cube_wcs(), 10.0, 10.0, covariance)

        wcs = SlicedLowLevelWCS(simple_wcs, (5, slice(None)))
        match = 'wcs must have exactly two pixel dimensions, but it has 1'
        with pytest.raises(ValueError, match=match):
            pixel_to_sky_covariance(wcs, 10.0, 10.0, covariance)

    def test_invalid_world_axes(self):
        """
        Test that a WCS with two pixel dimensions and a world axis
        besides the two celestial axes raises an error.
        """
        match = 'wcs must have exactly two world axes, but it has 3'
        with pytest.raises(ValueError, match=match):
            pixel_to_sky_covariance(make_coupled_cube_slice_wcs(), 10.0,
                                    10.0, _make_covariance(0.1, 0.1))

    @pytest.mark.parametrize(('name', 'value'), [
        ('x', None), ('y', None), ('covariance', None), ('x', '10'),
        ('y', [10.0, None]), ('covariance', [['a', 'b'], ['c', 'd']])])
    def test_non_numeric_input(self, simple_wcs, name, value):
        """
        Test that an input that is not numeric raises an error instead
        of being converted to NaN or parsed as a number.
        """
        kwargs = {'x': 10.0, 'y': 10.0,
                  'covariance': _make_covariance(0.1, 0.1)}
        if name == 'y' and value is not None:
            kwargs['x'] = [10.0, 10.0]
        kwargs[name] = value
        with pytest.raises(TypeError, match=f'{name} must be numeric'):
            pixel_to_sky_covariance(simple_wcs, **kwargs)

    @pytest.mark.parametrize('x', [
        np.ma.array(['10', '20']),
        np.ma.array([10, None], dtype=object),
        np.ma.array([10.0 + 1.0j, 20.0]),
        Masked(np.array(['10', '20'])),
        Masked(np.array([10.0 + 1.0j, 20.0])),
        MaskedColumn(['10', '20'])])
    def test_non_numeric_masked_input(self, simple_wcs, x):
        """
        Test that a masked input that is not numeric raises the error
        of an input that is not masked.
        """
        with pytest.raises(TypeError, match='x must be numeric'):
            pixel_to_sky_covariance(simple_wcs, x, [10.0, 20.0],
                                    _make_covariance(0.1, 0.1))

    def test_frameless_gwcs(self):
        """
        Test that a gwcs whose coordinate frames are given only by
        name raises the error of a noncelestial WCS.
        """
        match = 'wcs must have exactly one celestial longitude axis'
        with pytest.raises(ValueError, match=match):
            pixel_to_sky_covariance(make_frameless_gwcs(), 10.0, 10.0,
                                    _make_covariance(0.1, 0.1))

    def test_low_level_wcs(self, rotated_wcs):
        """
        Test that an object with only the low-level WCS interface is
        accepted.
        """
        covariance = _make_covariance(0.1, 0.2, xy_cov=0.01)
        expected = pixel_to_sky_covariance(rotated_wcs, 10.0, 10.0,
                                           covariance)
        wcs = SlicedLowLevelWCS(rotated_wcs, np.s_[2:18, 3:18])
        result = pixel_to_sky_covariance(wcs, 7.0, 8.0, covariance)
        assert_allclose(result, expected, rtol=1e-12)

    @pytest.mark.parametrize('delta', [1.0e-6, -1.0e-6])
    def test_not_symmetric(self, simple_wcs, delta):
        covariance = _make_covariance(0.1, 0.2, xy_cov=0.01)
        covariance[0, 1] += delta
        match = 'covariance must be symmetric'
        with pytest.raises(ValueError, match=match):
            pixel_to_sky_covariance(simple_wcs, 10.0, 10.0, covariance)

    def test_symmetric_within_rounding(self, simple_wcs):
        """
        Test that an asymmetry at the level of rounding is accepted.
        """
        covariance = _make_covariance(0.1, 0.2, xy_cov=0.01)
        covariance[0, 1] *= 1.0 + 4 * np.finfo(float).eps
        sky_cov = pixel_to_sky_covariance(simple_wcs, 10.0, 10.0, covariance)
        assert np.all(np.isfinite(sky_cov))

        # The rounding is relative to the larger variance, here the y
        # variance.
        covariance = np.array([[1.0e-8, 5.0e-5], [5.0e-5, 1.0]])
        covariance[0, 1] *= 1.0 + 4 * np.finfo(float).eps
        assert covariance[0, 1] != covariance[1, 0]
        sky_cov = pixel_to_sky_covariance(simple_wcs, 10.0, 10.0, covariance)
        assert np.all(np.isfinite(sky_cov))

    @pytest.mark.parametrize(('var_x', 'var_y', 'xy_cov'), [
        (-0.01, 0.04, 0.0), (0.01, -0.04, 0.0), (0.01, 0.04, 0.0201),
        (0.01, 0.04, -0.0201), (0.01, 0.04, np.inf), (0.01, 0.04, -np.inf),
        (1.0, 1e-14, 1e-6), (0.0, 0.01, 1e-3)])
    def test_not_positive_semidefinite(self, simple_wcs, var_x, var_y,
                                       xy_cov):
        covariance = np.array([[var_x, xy_cov], [xy_cov, var_y]])
        match = 'covariance must be positive semidefinite'
        with pytest.raises(ValueError, match=match):
            pixel_to_sky_covariance(simple_wcs, 10.0, 10.0, covariance)

    def test_positive_semidefinite_within_rounding(self, rotated_wcs):
        """
        Test that a matrix whose negative eigenvalue is at the level of
        the rounding of its trace is accepted.

        A rank-1 matrix rotated close to an axis is such a matrix. Its
        sky variances must not be negative.
        """
        tilt = np.linspace(0.001, 0.02, 200)
        direction = np.linspace(0.0, 2.0 * np.pi, 200)
        vector = 3.0 * np.array([np.cos(direction), np.sin(direction)])
        covariance = vector.T[:, :, np.newaxis] * vector.T[:, np.newaxis, :]
        cos = np.cos(tilt - direction)
        sin = np.sin(tilt - direction)
        rotation = np.array([[cos, -sin], [sin, cos]]).transpose(2, 0, 1)
        covariance = rotation @ covariance @ rotation.transpose(0, 2, 1)
        covariance = 0.5 * (covariance + covariance.transpose(0, 2, 1))

        # The x-y covariance of some of the matrices is larger than the
        # product of the x and y errors.
        bound = np.sqrt(covariance[:, 0, 0] * covariance[:, 1, 1])
        assert np.any(np.abs(covariance[:, 0, 1]) > bound)

        x = np.full(200, 10.0)
        sky_cov = pixel_to_sky_covariance(rotated_wcs, x, x, covariance)
        assert np.all(np.isfinite(sky_cov))
        assert np.all(sky_cov[:, (0, 1), (0, 1)] >= 0)

    def test_float32_covariance(self, rotated_wcs):
        """
        Test that matrices computed in single precision are validated
        with single-precision tolerances.

        A matrix product in float32 is symmetric and positive
        semidefinite only to about 1e-7, which is far above the
        float64 tolerances.
        """
        rng = np.random.default_rng(0)
        n_matrices = 500
        angle = rng.uniform(0.0, np.pi, n_matrices).astype(np.float32)
        cos = np.cos(angle)
        sin = np.sin(angle)
        rotation = np.array([[cos, -sin], [sin, cos]]).transpose(2, 0, 1)
        diagonal = np.zeros((n_matrices, 2, 2), dtype=np.float32)
        diagonal[:, 0, 0] = rng.uniform(0.01, 1.0, n_matrices)
        diagonal[:, 1, 1] = rng.uniform(0.01, 1.0, n_matrices)
        full_rank = rotation @ diagonal @ rotation.transpose(0, 2, 1)
        vector = rng.uniform(0.1, 1.0, (n_matrices, 2)).astype(np.float32)
        rank1 = vector[:, :, np.newaxis] * vector[:, np.newaxis, :]
        assert full_rank.dtype == np.float32
        assert rank1.dtype == np.float32
        assert np.any(full_rank[:, 0, 1] != full_rank[:, 1, 0])

        x = np.full(n_matrices, 10.0)
        for covariance in (full_rank, rank1):
            sky_cov = pixel_to_sky_covariance(rotated_wcs, x, x, covariance)
            assert np.all(np.isfinite(sky_cov))
            assert np.all(sky_cov[:, (0, 1), (0, 1)] >= 0)

            # The same values in double precision keep the
            # double-precision tolerances and are rejected.
            with pytest.raises(ValueError, match='covariance must be'):
                pixel_to_sky_covariance(rotated_wcs, x, x,
                                        covariance.astype(float))

        # A list of float32 rows has the tolerances of a float32 array.
        sky_cov = pixel_to_sky_covariance(rotated_wcs, x, x,
                                          [list(row) for row in rank1])
        assert np.all(np.isfinite(sky_cov))

        # A float32 matrix that is invalid well beyond its rounding is
        # still rejected.
        covariance = np.array([[0.01, 0.0201], [0.0201, 0.04]],
                              dtype=np.float32)
        match = 'covariance must be positive semidefinite'
        with pytest.raises(ValueError, match=match):
            pixel_to_sky_covariance(rotated_wcs, 10.0, 10.0, covariance)

    @pytest.mark.parametrize(('covariance', 'match'), [
        ([[1.0, 0.3], [0.0, 1.0]], 'covariance must be symmetric'),
        ([[1.0, 1.3], [1.3, 1.0]],
         'covariance must be positive semidefinite')])
    def test_float16_covariance(self, simple_wcs, covariance, match):
        """
        Test that the tolerances are not relaxed beyond single
        precision.

        The rounding of float16 values is about 1e-3, which would
        accept matrices that are far from valid.
        """
        with pytest.raises(ValueError, match=match):
            pixel_to_sky_covariance(simple_wcs, 10.0, 10.0,
                                    np.array(covariance, dtype=np.float16))

    @pytest.mark.parametrize('position', [np.nan, np.inf, np.ma.masked])
    @pytest.mark.parametrize('covariance', [
        [[0.01, 1.0], [1.0, 0.01]], [[0.01, 0.5], [0.0, 0.01]],
        [[-0.01, 0.0], [0.0, 0.01]]])
    def test_invalid_matrix_not_validated_without_position(
            self, simple_wcs, position, covariance):
        """
        Test that a matrix at a position that is not finite or is masked
        gives a NaN matrix, even if the matrix is not symmetric or not
        positive semidefinite.
        """
        x = np.ma.array([10.0, 10.0], mask=[False, position is np.ma.masked])
        if position is not np.ma.masked:
            x = np.array([10.0, position])
        matrices = np.array([_make_covariance(0.1, 0.1), covariance])
        sky_cov = pixel_to_sky_covariance(simple_wcs, x, [10.0, 10.0],
                                          matrices)
        assert np.all(np.isfinite(sky_cov[0]))
        assert np.all(np.isnan(sky_cov[1]))

    @pytest.mark.parametrize('covariance', [
        [[np.nan, 0.0], [0.0, -0.01]], [[np.inf, 0.0], [0.0, -0.01]],
        [[-0.01, 0.0], [0.0, np.nan]], [[-0.01, 0.0], [0.0, np.inf]],
        [[0.01, np.nan], [0.5, 0.01]], [[0.01, 0.5], [np.nan, 0.01]],
        [[np.inf, 0.5], [0.0, 0.01]]])
    def test_invalid_matrix_not_validated_with_nan_element(
            self, simple_wcs, covariance):
        """
        Test that a matrix with a NaN element or an infinite variance
        gives a NaN matrix, even if its other elements are not
        symmetric or not positive semidefinite.
        """
        sky_cov = pixel_to_sky_covariance(simple_wcs, 10.0, 10.0, covariance)
        assert np.all(np.isnan(sky_cov))

    def test_infinite_variance(self, simple_wcs):
        """
        Test that an infinite variance gives a NaN matrix without a
        warning.
        """
        covariance = np.array([[[np.inf, 0.0], [0.0, 0.01]],
                               [[np.inf, 0.0], [0.0, np.inf]],
                               [[0.01, 0.0], [0.0, 0.04]]])
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            sky_cov = pixel_to_sky_covariance(simple_wcs, np.full(3, 10.0),
                                              np.full(3, 10.0), covariance)
        assert np.all(np.isnan(sky_cov[:2]))
        assert np.all(np.isfinite(sky_cov[2]))

    def test_quantity_input(self, rotated_wcs):
        x = np.array([2.0, 10.0, 17.3])
        y = np.array([15.5, 10.0, 4.0])
        covariance = _make_covariance(0.1, 0.2, xy_cov=0.01)
        expected = pixel_to_sky_covariance(rotated_wcs, x, y, covariance)
        result = pixel_to_sky_covariance(rotated_wcs, x * u.pix, y * u.pix,
                                         covariance * u.pix**2)
        assert_equal(result, expected)

    def test_quantity_unit_conversion(self, rotated_wcs):
        """
        Test that inputs in other pixel units are converted to pixels.
        """
        covariance = _make_covariance(0.1, 0.2, xy_cov=0.01)
        expected = pixel_to_sky_covariance(rotated_wcs, 10.0, 12.0,
                                           covariance)
        result = pixel_to_sky_covariance(
            rotated_wcs, 0.010 * u.kpix, 12000.0 * u.mpix,
            (covariance * u.pix**2).to(u.mpix**2))
        assert_allclose(result, expected, rtol=1e-12)

    def test_integer_input(self, simple_wcs):
        """
        Test integer positions and an integer covariance matrix.
        """
        sky_cov = pixel_to_sky_covariance(simple_wcs, 10, 10,
                                          np.array([[1, 0], [0, 4]]))
        assert_allclose(np.sqrt(np.diag(sky_cov.value)),
                        np.array([1.0, 2.0]) * WCS_CDELT_ARCSEC, rtol=1e-6)

    @pytest.mark.parametrize(('name', 'kwargs'), [
        ('x', {'x': 10.0 * u.deg}),
        ('y', {'y': 10.0 * u.dimensionless_unscaled}),
        ('covariance', {'covariance': np.eye(2) * 0.01 * u.pix}),
        ('covariance', {'covariance': np.eye(2) * 0.01 * u.arcsec**2})])
    def test_quantity_invalid_unit(self, simple_wcs, name, kwargs):
        values = {'x': 10.0, 'y': 10.0, 'covariance': np.eye(2) * 0.01}
        values.update(kwargs)
        with pytest.raises(ValueError, match=f'{name} must be in units of'):
            pixel_to_sky_covariance(simple_wcs, **values)

    def test_column_input(self, rotated_wcs):
        """
        Test that table columns are accepted and that a column unit is
        checked like the unit of a Quantity.
        """
        x = np.array([2.0, 10.0, 17.3])
        y = np.array([15.5, 10.0, 4.0])
        covariance = _make_covariance([0.1, 0.2, 0.3], 0.2)
        expected = pixel_to_sky_covariance(rotated_wcs, x, y, covariance)
        result = pixel_to_sky_covariance(
            rotated_wcs, Column(x), Column(y, unit='pix'),
            Column(covariance, unit='pix2'))
        assert_equal(result, expected)

        with pytest.raises(ValueError,
                           match='covariance must be in units of'):
            pixel_to_sky_covariance(rotated_wcs, x, y,
                                    Column(covariance, unit='arcsec2'))

    @pytest.mark.parametrize(('masked_cls', 'unit'), [
        (np.ma.array, None), (Masked, None), (Masked, u.pix)])
    def test_masked_input(self, simple_wcs, masked_cls, unit):
        """
        Test that a masked position or covariance element gives a NaN
        matrix, even where the masked value is invalid.

        A `~numpy.ma.MaskedArray` cannot carry a unit, so only the
        `~astropy.utils.masked.Masked` input is tested as a Quantity.
        """
        x = masked_cls(np.full(4, 10.0), mask=[False, True, False, False])
        y = np.full(4, 10.0)
        values = _make_covariance(np.full(4, 0.1), 0.1)
        values[2, 0, 0] = -1.0
        values[3, 0, 1] = 1.0
        mask = np.zeros(values.shape, dtype=bool)
        mask[2, 0, 0] = True
        mask[3, 0, 1] = True
        covariance = masked_cls(values, mask=mask)
        if unit is not None:
            x = x * unit
            covariance = covariance * unit**2
        sky_cov = pixel_to_sky_covariance(simple_wcs, x, y, covariance)
        assert not isinstance(sky_cov.value, (np.ma.MaskedArray, Masked))
        assert_allclose(np.sqrt(np.diag(sky_cov[0].value)),
                        0.1 * WCS_CDELT_ARCSEC, rtol=1e-6)
        assert np.all(np.isnan(sky_cov[1:]))

    def test_masked_column_input(self, simple_wcs):
        """
        Test that the masked values of a masked table column give a NaN
        matrix.
        """
        x = MaskedColumn([10.0, -1.0], mask=[False, True], unit='pix')
        sky_cov = pixel_to_sky_covariance(simple_wcs, x, [10.0, 10.0],
                                          _make_covariance(0.1, 0.1))
        assert np.all(np.isfinite(sky_cov[0]))
        assert np.all(np.isnan(sky_cov[1]))

    @pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
    def test_nonfinite_input(self, simple_wcs, bad):
        """
        Test that a nonfinite position or a NaN covariance element gives
        a NaN matrix for that position only, without a warning.
        """
        x = np.array([10.0, bad, 10.0, 10.0])
        y = np.full(4, 10.0)
        covariance = _make_covariance(np.full(4, 0.1), 0.1)
        covariance[2, 0, 1] = np.nan
        covariance[2, 1, 0] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            sky_cov = pixel_to_sky_covariance(simple_wcs, x, y, covariance)
        expected = (0.1 * WCS_CDELT_ARCSEC)**2
        assert_allclose(sky_cov[[0, 3]][:, (0, 1), (0, 1)].value, expected,
                        rtol=1e-6)
        assert np.all(np.isnan(sky_cov[[1, 2]]))

    def test_outside_projection(self):
        # An all-sky Aitoff map has corners outside the projection.
        wcs = _make_allsky_wcs('AIT')
        sky_cov = pixel_to_sky_covariance(wcs, [0.0, 180.0], [0.0, 90.0],
                                          _make_covariance(0.1, 0.1))
        assert np.all(np.isnan(sky_cov[0]))
        assert np.all(np.isfinite(sky_cov[1]))

    def test_no_bounding_box_outside_image(self, simple_wcs):
        """
        Test that the covariance is finite outside the image for a WCS
        without a bounding box.
        """
        sky_cov = pixel_to_sky_covariance(simple_wcs, -5.0, 30.0,
                                          _make_covariance(0.1, 0.2))
        assert_allclose(np.sqrt(np.diag(sky_cov.value)),
                        np.array([0.1, 0.2]) * WCS_CDELT_ARCSEC, rtol=1e-6)

    @pytest.mark.skipif(not HAS_GWCS, reason='gwcs is required')
    def test_gwcs_bounding_box(self):
        """
        Test the covariance for a gwcs with a bounding box.

        The matrices are NaN exactly where ``pixel_to_world`` returns
        NaN. Positions within half a pixel of the bounding-box edge are
        inside it, so their matrices must be finite even though the
        finite differences step outside it.
        """
        shape = (40, 50)
        gwcs = make_gwcs(shape, position_angle=60 * u.deg)
        gwcs.bounding_box = ((-0.5, shape[1] - 0.5), (-0.5, shape[0] - 0.5))
        x = np.array([0.0, 49.0, 25.0, -0.5, -0.3, 49.3, 49.5, -0.6, 49.6,
                      25.0, 25.0])
        y = np.array([0.0, 39.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0,
                      -0.6, 39.6])
        sky_cov = pixel_to_sky_covariance(gwcs, x, y,
                                          _make_covariance(0.1, 0.2))

        outside = ~np.isfinite(gwcs.pixel_to_world(x, y).ra.deg)
        assert_equal(outside, [False] * 7 + [True] * 4)
        assert np.all(np.isnan(sky_cov[outside]))

        # The make_gwcs WCS has a uniform 0.1 arcsec pixel scale. It is
        # rotated, so only the trace is independent of the orientation.
        trace = sky_cov[~outside][:, 0, 0] + sky_cov[~outside][:, 1, 1]
        assert_allclose(trace.to_value(u.arcsec**2),
                        0.1**2 * (0.1**2 + 0.2**2), rtol=1e-6)

    @pytest.mark.parametrize('wcs_type', [
        'fits',
        pytest.param('gwcs', marks=pytest.mark.skipif(
            not HAS_GWCS, reason='gwcs is required'))])
    @pytest.mark.parametrize('cov_shape', [(0, 2, 2), (2, 2)])
    def test_empty_input(self, simple_wcs, wcs_type, cov_shape):
        wcs = simple_wcs if wcs_type == 'fits' else make_gwcs((10, 10))
        sky_cov = pixel_to_sky_covariance(wcs, [], [], np.ones(cov_shape))
        assert sky_cov.unit == u.arcsec**2
        assert sky_cov.shape == (0, 2, 2)
