# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the pill module.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.stats import SigmaClip
from numpy.testing import assert_allclose, assert_array_equal

from photutils.aperture import (AperturePhotometry, ApertureStats,
                                CircularAnnulus, CircularAperture,
                                RectangularAperture, aperture_photometry)
from photutils.aperture.pill import (PillAnnulus, PillAperture, SkyPillAnnulus,
                                     SkyPillAperture)
from photutils.aperture.tests.test_aperture_common import (
    BaseTestAperture, BaseTestRotatedPixelAperture)
from photutils.utils._optional_deps import HAS_MATPLOTLIB

POSITIONS = [(10, 20), (30, 40), (50, 60), (70, 80)]
RA, DEC = np.transpose(POSITIONS)
SKYCOORD = SkyCoord(ra=RA, dec=DEC, unit='deg')
UNIT = u.arcsec
RADII = (0.0, -1.0, -np.inf)


class NoBatchPillAperture(PillAperture):
    """
    A `PillAperture` subclass that does not opt in to the batch Cython
    driver (it is not decorated with ``_enable_batch_photometry``),
    forcing the mask-based code path.
    """


class NoBatchPillAnnulus(PillAnnulus):
    """
    A `PillAnnulus` subclass that does not opt in to the batch Cython
    driver (it is not decorated with ``_enable_batch_photometry``),
    forcing the mask-based code path.
    """


class TestPillAperture(BaseTestRotatedPixelAperture):
    aperture = PillAperture(POSITIONS, length=10.0, width=5.0,
                            theta=np.pi / 2.0)
    copy_param = 'length'
    copy_value = 20.0

    @staticmethod
    @pytest.mark.parametrize('radius', RADII)
    def test_invalid_params(radius):
        match = "'length' must be a positive scalar"
        with pytest.raises(ValueError, match=match):
            PillAperture(POSITIONS, length=radius, width=5.0)
        match = "'width' must be a positive scalar"
        with pytest.raises(ValueError, match=match):
            PillAperture(POSITIONS, length=10.0, width=radius)

    def test_length_less_than_width(self):
        match = "'length' must be greater than or equal to 'width'"
        with pytest.raises(ValueError, match=match):
            PillAperture(POSITIONS, length=4.0, width=5.0)

    def test_ordering_on_mutation(self):
        aper = PillAperture(POSITIONS, length=10.0, width=5.0)
        match = "'length' must be greater than or equal to 'width'"
        with pytest.raises(ValueError, match=match):
            aper.width = 11.0
        assert aper.width == 5.0
        with pytest.raises(ValueError, match=match):
            aper.length = 4.0
        assert aper.length == 10.0
        area = aper.area
        bbox = aper.bbox
        aper.width = 10.0
        assert_allclose(aper.area, np.pi * 25.0)
        assert aper.area != area
        assert aper.bbox != bbox

    def test_area(self):
        aper = PillAperture((10, 20), length=12.0, width=5.0)
        assert_allclose(aper.area, 35.0 + 6.25 * np.pi)

    def test_circle_limit(self):
        pill = PillAperture((10.3, 20.6), length=6.0, width=6.0,
                            theta=0.4)
        circ = CircularAperture((10.3, 20.6), r=3.0)
        assert pill.bbox == circ.bbox
        assert_allclose(pill.to_mask().data, circ.to_mask().data,
                        atol=1e-12)

    @pytest.mark.parametrize('theta', [0.0, np.pi / 2.0])
    def test_bbox_matches_rectangle(self, theta):
        pill = PillAperture((10.3, 20.6), length=12.0, width=5.0,
                            theta=theta)
        rect = RectangularAperture((10.3, 20.6), w=12.0, h=5.0,
                                   theta=theta)
        assert pill.bbox == rect.bbox

    @pytest.mark.parametrize('theta', [0.0, 0.6, 2.1, -1.0])
    def test_exact_mask_sum(self, theta):
        aper = PillAperture((25.3, 24.6), length=12.0, width=5.0,
                            theta=theta)
        assert_allclose(aper.to_mask().data.sum(), aper.area,
                        rtol=1e-10)

    @pytest.mark.parametrize('theta', [0.6 + np.pi, 0.6 - 2 * np.pi,
                                       np.rad2deg(0.6) * u.deg])
    def test_theta_wrapping(self, theta):
        ref = PillAperture((25.3, 24.6), length=12.0, width=5.0,
                           theta=0.6)
        aper = PillAperture((25.3, 24.6), length=12.0, width=5.0,
                            theta=theta)
        assert_allclose(aper.to_mask().data, ref.to_mask().data,
                        atol=1e-12)

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_patch_geometry(self):
        # The arc end points and the straight sides of the outline lie
        # at a distance of width / 2 from the trail segment.
        position = np.array((10.3, 20.6))
        origin = np.array((1.5, -2.0))
        length = 12.0
        width = 5.0
        theta = 0.6
        aper = PillAperture(position, length=length, width=width,
                            theta=theta)
        path = aper._to_patch(origin=origin).get_path()
        half_straight = 0.5 * (length - width)
        direction = np.array((np.cos(theta), np.sin(theta)))
        center = position - origin
        start = center - half_straight * direction
        vertices = [segment[-2:] for segment, code
                    in path.iter_segments(curves=True, simplify=False)
                    if code != path.CLOSEPOLY]
        assert len(vertices) > 4
        for vertex in vertices:
            along = np.clip(np.dot(vertex - start, direction), 0.0,
                            2.0 * half_straight)
            distance = np.hypot(*(vertex - start - along * direction))
            assert_allclose(distance, 0.5 * width, rtol=1e-12)

    @pytest.mark.parametrize(('method', 'rtol'),
                             [('center', 0.05), ('subpixel', 0.01)])
    def test_approximate_methods(self, method, rtol):
        aper = PillAperture((25.3, 24.6), length=12.0, width=5.0,
                            theta=0.6)
        mask = aper.to_mask(method=method, subpixels=5)
        assert_allclose(mask.data.sum(), aper.area, rtol=rtol)

    @pytest.mark.parametrize(('length', 'width', 'theta'),
                             [(6.0, 6.0, -45 * u.deg),
                              (1.0, 1.0, 45 * u.deg),
                              (np.hypot(6, 6) + 6, 6.0, np.arctan2(6, 6))])
    def test_exact_junction_on_corners(self, length, width, theta):
        # Pixel corners lie on a junction line between the straight
        # section and an end.
        data = np.ones((41, 41))
        aper = PillAperture((20, 20), length=length, width=width,
                            theta=theta)
        mask = aper.to_mask()
        assert mask.data.max() <= 1.0 + 1e-12
        assert_allclose(mask.data.sum(), aper.area, rtol=1e-12)
        tbl = aperture_photometry(data, aper)
        assert_allclose(tbl['aperture_sum'][0], aper.area, rtol=1e-12)
        stats = ApertureStats(data, aper)
        assert_allclose(stats.sum, aper.area, rtol=1e-12)

    def test_photometry_on_ones(self):
        aper = PillAperture((25.3, 24.6), length=12.0, width=5.0,
                            theta=0.6)
        tbl = aperture_photometry(np.ones((50, 50)), aper)
        assert_allclose(tbl['aperture_sum'][0], aper.area, rtol=1e-10)


class TestPillBatch:
    data = np.random.default_rng(0).normal(10.0, 1.0, (60, 60))
    positions = ((25.3, 24.6), (2.2, 30.1), (58.9, 58.2), (-20.0, 5.0))

    @pytest.mark.parametrize('theta', [0.5, np.pi / 2])
    @pytest.mark.parametrize('method', ['exact', 'center', 'subpixel'])
    def test_batch_matches_mask(self, method, theta):
        aper = PillAperture(self.positions, length=12.0, width=5.0,
                            theta=theta)
        assert aper._batch_shape_params() is not None
        tbl = aperture_photometry(self.data, aper, method=method)
        expected = [mask.multiply(self.data).sum()
                    if mask.cutout(self.data) is not None else np.nan
                    for mask in aper.to_mask(method=method)]
        assert_allclose(tbl['aperture_sum'], expected, rtol=1e-13,
                        equal_nan=True)

    def test_stats_match_mask(self):
        aper = PillAperture(self.positions[:3], length=12.0, width=5.0,
                            theta=0.5)
        stats = ApertureStats(self.data, aper)
        assert stats._batch_inputs is not None
        expected = [mask.multiply(self.data).sum()
                    for mask in aper.to_mask()]
        assert_allclose(stats.sum, expected, rtol=1e-13)

    @pytest.mark.parametrize('theta', [0.0, np.pi / 2])
    @pytest.mark.parametrize('method', ['center', 'subpixel'])
    def test_batch_matches_mask_on_boundary(self, method, theta):
        # Pixel centers and subpixel centers lie exactly on the pill
        # boundary, on the straight sides and at the tips, and the
        # lengths are not exactly representable.
        data = np.arange(61.0 * 61.0).reshape(61, 61)
        positions = ((30, 30), (30.5, 30.5))
        for width in (1.0, 2.0, 3.0):
            for length in np.round(np.arange(3.0, 11.0, 0.7), 1):
                sizes = (float(length), width)
                aper = PillAperture(positions, *sizes, theta=theta)
                nobatch = NoBatchPillAperture(positions, *sizes,
                                              theta=theta)
                kwargs = {'method': method, 'subpixels': 5}
                flux = AperturePhotometry(data, aper, **kwargs).flux
                flux_nobatch = AperturePhotometry(data, nobatch,
                                                  **kwargs).flux
                assert_allclose(flux, flux_nobatch, rtol=1e-13,
                                err_msg=f'flux {sizes}')
                stats = ApertureStats(data, aper)
                stats_nobatch = ApertureStats(data, nobatch)
                assert stats._batch_inputs is not None
                assert stats_nobatch._batch_inputs is None
                assert_array_equal(stats.center_aper_area,
                                   stats_nobatch.center_aper_area,
                                   err_msg=f'center_aper_area {sizes}')

    def test_flags_match_rectangle(self):
        pill = PillAperture(self.positions, length=12.0, width=5.0)
        mask_pill = NoBatchPillAperture(self.positions, length=12.0,
                                        width=5.0)
        rect = RectangularAperture(self.positions, w=12.0, h=5.0)
        kwargs = {'error': None, 'mask': None, 'method': 'exact',
                  'subpixels': 5}
        assert pill._batch_photometry(self.data, **kwargs) is not None
        assert mask_pill._batch_photometry(self.data, **kwargs) is None
        flags_pill = AperturePhotometry(self.data, pill).flags
        flags_mask = AperturePhotometry(self.data, mask_pill).flags
        flags_rect = AperturePhotometry(self.data, rect).flags
        assert_array_equal(flags_pill, flags_mask)
        assert_array_equal(flags_pill, flags_rect)


class TestPillAnnulusBatch:
    """
    Tests for the batch code paths of `PillAnnulus`.

    The aperture sums use the batch photometry driver and the
    pixel-value statistics of `ApertureStats` use the batch gather
    driver. Both are compared with the mask-based code path.
    """

    data = np.random.default_rng(0).normal(10.0, 1.0, (60, 60))
    positions = ((25.3, 24.6), (2.2, 30.1), (58.9, 58.2), (-20.0, 5.0))
    sizes = {'length_in': 8.0, 'length_out': 12.0,  # noqa: RUF012
             'width_in': 3.0}

    def test_stats_match_mask_path(self):
        aper = PillAnnulus(self.positions, **self.sizes, theta=0.5)
        nobatch = NoBatchPillAnnulus(self.positions, **self.sizes,
                                     theta=0.5)
        stats = ApertureStats(self.data, aper)
        stats_nobatch = ApertureStats(self.data, nobatch)
        assert stats._batch_inputs is not None
        assert stats._fast_sum is not None
        assert stats_nobatch._batch_inputs is None
        for prop in ('median', 'mean', 'std', 'min', 'max', 'sum'):
            assert_allclose(getattr(stats, prop),
                            getattr(stats_nobatch, prop), rtol=1e-13,
                            equal_nan=True, err_msg=prop)
        assert_array_equal(stats.flags, stats_nobatch.flags)

    @pytest.mark.parametrize('theta', [0.0, np.pi / 2])
    @pytest.mark.parametrize('width_in', [1.0, 2.0, 3.0])
    def test_stats_match_mask_path_on_inner_boundary(self, width_in, theta):
        # Pixel centers lie exactly on the inner pill boundary, on the
        # straight sides and at the tips, and the lengths are not
        # exactly representable. The batch driver must then evaluate
        # the inner pill with the same values as the mask path.
        data = np.arange(61.0 * 61.0).reshape(61, 61)
        positions = ((30, 30), (30.5, 30.5))
        lengths = np.round(np.arange(3.0, 11.0, 0.7), 1)
        for length_in in lengths:
            for length_out in lengths[lengths > length_in]:
                sizes = (float(length_in), float(length_out), width_in)
                aper = PillAnnulus(positions, *sizes, theta=theta)
                nobatch = NoBatchPillAnnulus(positions, *sizes, theta=theta)
                stats = ApertureStats(data, aper, sum_method='center')
                stats_nobatch = ApertureStats(data, nobatch,
                                              sum_method='center')
                assert stats._batch_inputs is not None
                assert stats_nobatch._batch_inputs is None
                for prop in ('center_aper_area', 'mean', 'sum',
                             'sum_aper_area'):
                    assert_allclose(getattr(stats, prop),
                                    getattr(stats_nobatch, prop),
                                    rtol=1e-13, equal_nan=True,
                                    err_msg=f'{prop} {sizes}')
                # The sums use the batch photometry driver and the
                # value statistics use the batch gather driver, so the
                # two footprints must hold the same pixels.
                assert_array_equal(stats.sum_aper_area,
                                   stats.center_aper_area,
                                   err_msg=f'footprints {sizes}')

    @pytest.mark.parametrize('sum_method', ['exact', 'center', 'subpixel'])
    def test_sums_match_mask_path(self, sum_method):
        error = np.full(self.data.shape, 0.5)
        mask = np.zeros(self.data.shape, dtype=bool)
        mask[20:30, 22:26] = True
        aper = PillAnnulus(self.positions, **self.sizes, theta=0.5)
        nobatch = NoBatchPillAnnulus(self.positions, **self.sizes,
                                     theta=0.5)
        kwargs = {'error': error, 'mask': mask, 'sum_method': sum_method,
                  'subpixels': 5}
        stats = ApertureStats(self.data, aper, **kwargs)
        stats_nobatch = ApertureStats(self.data, nobatch, **kwargs)
        assert stats._fast_sum is not None
        assert stats_nobatch._fast_sum is None
        for prop in ('sum', 'sum_err', 'sum_aper_area'):
            assert_allclose(getattr(stats, prop),
                            getattr(stats_nobatch, prop), rtol=1e-13,
                            equal_nan=True, err_msg=prop)
        assert_array_equal(stats.flags, stats_nobatch.flags)

    @pytest.mark.parametrize('sum_method', ['exact', 'center'])
    def test_sigma_clip_follows_one_rule(self, sum_method):
        # One clipping iteration removes every value of this two-valued
        # data. The batch code path uses the compiled clip kernel, which
        # clips every value, and the mask-based code path uses
        # SigmaClip. SigmaClip clips every value in astropy 8.0.3 and
        # later, while older versions keep every value, so the
        # comparison is made only when the installed astropy clips
        # every value.
        yy, xx = np.mgrid[:41, :41]
        data = ((xx + yy) % 2).astype(float)
        sigma_clip = SigmaClip(sigma=0.9, cenfunc='mean', stdfunc='std',
                               maxiters=5)
        with np.errstate(invalid='ignore'):
            clipped = sigma_clip(data.ravel(), masked=True)
        if not np.all(clipped.mask):
            pytest.skip('installed astropy keeps all values when sigma '
                        'clipping rejects every value')

        aper = PillAnnulus((20, 20), 8, 12, 3, theta=0.5)
        nobatch = NoBatchPillAnnulus((20, 20), 8, 12, 3, theta=0.5)
        stats = ApertureStats(data, aper, sigma_clip=sigma_clip,
                              sum_method=sum_method)
        stats_nobatch = ApertureStats(data, nobatch, sigma_clip=sigma_clip,
                                      sum_method=sum_method)
        assert stats._batch_inputs is not None
        for prop in ('mean', 'median', 'center_aper_area', 'sum',
                     'sum_aper_area'):
            assert_allclose(getattr(stats, prop),
                            getattr(stats_nobatch, prop), rtol=1e-13,
                            equal_nan=True, err_msg=prop)
        assert_array_equal(stats.flags, stats_nobatch.flags)

    @pytest.mark.parametrize('theta', [0.5, np.pi / 2])
    @pytest.mark.parametrize('method', ['exact', 'center', 'subpixel'])
    def test_photometry_matches_mask(self, method, theta):
        aper = PillAnnulus(self.positions, **self.sizes, theta=theta)
        tbl = aperture_photometry(self.data, aper, method=method)
        expected = [mask.multiply(self.data).sum()
                    if mask.cutout(self.data) is not None else np.nan
                    for mask in aper.to_mask(method=method)]
        assert_allclose(tbl['aperture_sum'], expected, rtol=1e-13,
                        equal_nan=True)

    def test_flags_match_mask_path(self):
        aper = PillAnnulus(self.positions, **self.sizes, theta=0.5)
        nobatch = NoBatchPillAnnulus(self.positions, **self.sizes,
                                     theta=0.5)
        kwargs = {'error': None, 'mask': None, 'method': 'exact',
                  'subpixels': 5}
        assert aper._batch_photometry(self.data, **kwargs) is not None
        assert nobatch._batch_photometry(self.data, **kwargs) is None
        assert_array_equal(AperturePhotometry(self.data, aper).flags,
                           AperturePhotometry(self.data, nobatch).flags)

    def test_n_threads(self):
        aper = PillAnnulus(self.positions, **self.sizes, theta=0.5)
        flux1 = AperturePhotometry(self.data, aper, n_threads=1).flux
        flux2 = AperturePhotometry(self.data, aper, n_threads=2).flux
        assert_array_equal(flux2, flux1)


class TestSkyPillAperture(BaseTestAperture):
    aperture = SkyPillAperture(SKYCOORD, length=10.0 * UNIT,
                               width=5.0 * UNIT, theta=30 * u.deg)
    copy_param = 'length'
    copy_value = 20.0 * UNIT

    @staticmethod
    @pytest.mark.parametrize('radius', RADII)
    def test_invalid_params(radius):
        match = "'length' must be greater than zero"
        with pytest.raises(ValueError, match=match):
            SkyPillAperture(SKYCOORD, length=radius * UNIT,
                            width=5.0 * UNIT, theta=30 * u.deg)

        match = "'width' must be greater than zero"
        with pytest.raises(ValueError, match=match):
            SkyPillAperture(SKYCOORD, length=10.0 * UNIT,
                            width=radius * UNIT, theta=30 * u.deg)

    def test_length_less_than_width(self):
        match = "'length' must be greater than or equal to 'width'"
        with pytest.raises(ValueError, match=match):
            SkyPillAperture(SKYCOORD, length=4 * UNIT, width=5 * UNIT)


class TestSkyPillAnnulus(BaseTestAperture):
    aperture = SkyPillAnnulus(SKYCOORD, length_in=10.0 * UNIT,
                              length_out=14.0 * UNIT, width_in=5.0 * UNIT,
                              theta=30 * u.deg)
    copy_param = 'length_out'
    copy_value = 15.0 * UNIT

    @staticmethod
    @pytest.mark.parametrize('radius', RADII)
    def test_invalid_params(radius):
        match = "'length_in' must be greater than zero"
        with pytest.raises(ValueError, match=match):
            SkyPillAnnulus(SKYCOORD, length_in=radius * UNIT,
                           length_out=14.0 * UNIT, width_in=5.0 * UNIT)
        match = "'length_out' must be greater than zero"
        with pytest.raises(ValueError, match=match):
            SkyPillAnnulus(SKYCOORD, length_in=10.0 * UNIT,
                           length_out=radius * UNIT, width_in=5.0 * UNIT)
        match = "'width_in' must be greater than zero"
        with pytest.raises(ValueError, match=match):
            SkyPillAnnulus(SKYCOORD, length_in=10.0 * UNIT,
                           length_out=14.0 * UNIT, width_in=radius * UNIT)

    def test_length_ordering(self):
        match = "'length_out' must be greater than 'length_in'"
        with pytest.raises(ValueError, match=match):
            SkyPillAnnulus(SKYCOORD, length_in=14.0 * UNIT,
                           length_out=14.0 * UNIT, width_in=5.0 * UNIT)

    def test_width_in_greater_than_length_in(self):
        match = "'length_in' must be greater than or equal to 'width_in'"
        with pytest.raises(ValueError, match=match):
            SkyPillAnnulus(SKYCOORD, length_in=4.0 * UNIT,
                           length_out=6.0 * UNIT, width_in=5.0 * UNIT)

    def test_validation_on_mutation(self):
        aper = SkyPillAnnulus(SKYCOORD, length_in=10.0 * UNIT,
                              length_out=14.0 * UNIT, width_in=5.0 * UNIT)
        match = "'length_in' must be greater than or equal to 'width_in'"
        with pytest.raises(ValueError, match=match):
            aper.length_in = 4.0 * UNIT
        assert aper.length_in == 10.0 * UNIT
        with pytest.raises(ValueError, match=match):
            aper.width_in = 11.0 * UNIT
        assert aper.width_in == 5.0 * UNIT
        match = "'length_out' must be greater than 'length_in'"
        with pytest.raises(ValueError, match=match):
            aper.length_out = 10.0 * UNIT
        assert aper.length_out == 14.0 * UNIT
        aper.length_out = 16.0 * UNIT
        assert_allclose(aper.width_out.to_value(UNIT), 11.0)

    def test_mixed_angular_units(self):
        aper = SkyPillAnnulus(SKYCOORD, length_in=0.004 * u.deg,
                              length_out=20.0 * u.arcsec,
                              width_in=10.0 * u.arcsec)
        assert_allclose(aper.width_out.to_value(u.arcsec), 10.0 + 5.6)

        match = "'length_in' must be greater than or equal to 'width_in'"
        with pytest.raises(ValueError, match=match):
            SkyPillAnnulus(SKYCOORD, length_in=0.002 * u.deg,
                           length_out=20.0 * u.arcsec,
                           width_in=10.0 * u.arcsec)

    def test_width_out(self):
        aper = SkyPillAnnulus(SKYCOORD, length_in=24.0 * UNIT,
                              length_out=30.0 * UNIT, width_in=10.0 * UNIT)
        assert_allclose(aper.width_out.to_value(UNIT), 16.0)
        with pytest.raises(AttributeError):
            aper.width_out = 5.0 * UNIT


class TestPillAnnulus(BaseTestRotatedPixelAperture):
    aperture = PillAnnulus(POSITIONS, length_in=10.0, length_out=14.0,
                           width_in=5.0, theta=np.pi / 2.0)
    copy_param = 'length_out'
    copy_value = 15.0

    @staticmethod
    @pytest.mark.parametrize('radius', RADII)
    def test_invalid_params(radius):
        match = "'length_in' must be a positive scalar"
        with pytest.raises(ValueError, match=match):
            PillAnnulus(POSITIONS, length_in=radius, length_out=14.0,
                        width_in=5.0)
        match = "'length_out' must be a positive scalar"
        with pytest.raises(ValueError, match=match):
            PillAnnulus(POSITIONS, length_in=10.0, length_out=radius,
                        width_in=5.0)
        match = "'width_in' must be a positive scalar"
        with pytest.raises(ValueError, match=match):
            PillAnnulus(POSITIONS, length_in=10.0, length_out=14.0,
                        width_in=radius)

    def test_length_ordering(self):
        match = "'length_out' must be greater than 'length_in'"
        with pytest.raises(ValueError, match=match):
            PillAnnulus(POSITIONS, length_in=14.0, length_out=14.0,
                        width_in=5.0)

    def test_width_in_greater_than_length_in(self):
        match = "'length_in' must be greater than or equal to 'width_in'"
        with pytest.raises(ValueError, match=match):
            PillAnnulus(POSITIONS, length_in=4.0, length_out=6.0,
                        width_in=5.0)

    def test_validation_on_mutation(self):
        aper = PillAnnulus(POSITIONS, length_in=10.0, length_out=14.0,
                           width_in=5.0)
        match = "'length_in' must be greater than or equal to 'width_in'"
        with pytest.raises(ValueError, match=match):
            aper.length_in = 4.0
        assert aper.length_in == 10.0
        with pytest.raises(ValueError, match=match):
            aper.width_in = 11.0
        assert aper.width_in == 5.0
        match = "'length_out' must be greater than 'length_in'"
        with pytest.raises(ValueError, match=match):
            aper.length_out = 10.0
        assert aper.length_out == 14.0
        area = aper.area
        bbox = aper.bbox
        aper.length_out = 16.0
        assert_allclose(aper.width_out, 11.0)
        assert aper.area != area
        assert aper.bbox != bbox

    def test_width_out(self):
        aper = PillAnnulus((10, 20), length_in=24.0, length_out=30.0,
                           width_in=10.0)
        assert_allclose(aper.width_out, 16.0)
        with pytest.raises(AttributeError):
            aper.width_out = 5.0

    def test_area(self):
        aper = PillAnnulus((10, 20), length_in=24.0, length_out=30.0,
                           width_in=10.0)
        assert_allclose(aper.area, 84.0 + 39.0 * np.pi)

    @pytest.mark.parametrize('theta', [0.0, 0.6, 2.1, -1.0])
    def test_outer_minus_inner(self, theta):
        xypos = (30.3, 29.6)
        shape = (60, 60)
        annulus = PillAnnulus(xypos, length_in=24.0, length_out=30.0,
                              width_in=10.0, theta=theta)
        outer = PillAperture(xypos, length=30.0, width=16.0, theta=theta)
        inner = PillAperture(xypos, length=24.0, width=10.0, theta=theta)
        assert annulus.bbox == outer.bbox
        expected = (outer.to_mask().to_image(shape)
                    - inner.to_mask().to_image(shape))
        assert_allclose(annulus.to_mask().to_image(shape), expected,
                        atol=1e-12)

    def test_circle_limit(self):
        pill = PillAnnulus((10.3, 20.6), length_in=6.0, length_out=10.0,
                           width_in=6.0, theta=0.4)
        circ = CircularAnnulus((10.3, 20.6), r_in=3.0, r_out=5.0)
        assert pill.bbox == circ.bbox
        assert_allclose(pill.to_mask().data, circ.to_mask().data,
                        atol=1e-12)

    @pytest.mark.parametrize(
        ('length_in', 'length_out', 'width_in'),
        [(24.0, 30.0, 10.0), (12.0, 12.2, 4.8), (7.01, 12.0, 0.01)])
    @pytest.mark.parametrize('theta', [0.0, 0.6, 2.1, -1.0])
    def test_exact_mask_sum(self, theta, length_in, length_out,
                            width_in):
        # The second case is a ring far thinner than a pixel and the
        # third has an inner width far below one pixel.
        aper = PillAnnulus((35.3, 34.6), length_in=length_in,
                           length_out=length_out, width_in=width_in,
                           theta=theta)
        data = aper.to_mask().data
        assert_allclose(data.sum(), aper.area, rtol=1e-9)
        assert data.min() >= 0.0
        assert data.max() <= 1.0 + 1e-12

    @pytest.mark.parametrize(
        ('length_in', 'length_out', 'width_in', 'theta'),
        [(4.0, 6.0, 4.0, 45 * u.deg),
         (np.hypot(2, 2) + 1, np.hypot(2, 2) + 3, 1.0, np.arctan2(2, 2)),
         (np.hypot(6, 6) + 2, np.hypot(6, 6) + 6, 2.0, np.arctan2(6, 6))])
    def test_exact_junction_on_corners(self, length_in, length_out,
                                       width_in, theta):
        # Pixel corners lie on the junction lines of both pills.
        data = np.ones((41, 41))
        aper = PillAnnulus((20, 20), length_in=length_in,
                           length_out=length_out, width_in=width_in,
                           theta=theta)
        mask = aper.to_mask()
        assert mask.data.min() >= 0.0
        assert mask.data.max() <= 1.0 + 1e-12
        assert_allclose(mask.data.sum(), aper.area, rtol=1e-12)
        tbl = aperture_photometry(data, aper)
        assert_allclose(tbl['aperture_sum'][0], aper.area, rtol=1e-12)
        stats = ApertureStats(data, aper)
        assert_allclose(stats.sum, aper.area, rtol=1e-12)

    @pytest.mark.parametrize(('method', 'rtol'),
                             [('center', 0.05), ('subpixel', 0.01)])
    def test_approximate_methods(self, method, rtol):
        aper = PillAnnulus((35.3, 34.6), length_in=24.0, length_out=30.0,
                           width_in=10.0, theta=0.6)
        mask = aper.to_mask(method=method, subpixels=5)
        assert_allclose(mask.data.sum(), aper.area, rtol=rtol)

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_patch_has_empty_interior(self):
        # matplotlib is an optional dependency
        from matplotlib.path import Path

        position = np.array((10.3, 20.6))
        origin = np.array((1.5, -2.0))
        theta = 0.6
        aper = PillAnnulus(position, length_in=24.0, length_out=30.0,
                           width_in=10.0, theta=theta)
        path = aper._to_patch(origin=origin).get_path()
        center = position - origin
        across = np.array((-np.sin(theta), np.cos(theta)))

        def is_filled(point):
            # Matplotlib's contains_point ignores holes, so sum the signed
            # winding of each closed outline to apply the nonzero rule.
            winding = 0
            for polygon in path.to_polygons(closed_only=True):
                x, y = polygon[:, 0], polygon[:, 1]
                orientation = np.sign(np.sum(x * np.roll(y, -1)
                                             - np.roll(x, -1) * y))
                if Path(polygon).contains_point(point):
                    winding += orientation
            return winding != 0

        assert not is_filled(center)
        assert is_filled(center + 6.5 * across)
        assert not is_filled(center + 9.0 * across)
