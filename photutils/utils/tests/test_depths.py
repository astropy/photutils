# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the depths module.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.convolution import convolve
from astropy.stats import SigmaClip
from astropy.tests.helper import assert_quantity_allclose
from astropy.utils.exceptions import AstropyUserWarning
from astropy.utils.masked import Masked
from numpy.testing import assert_allclose

from photutils.segmentation import SourceFinder, make_2dgaussian_kernel
from photutils.simulation._example_images import make_100gaussians_image
from photutils.utils.depths import ImageDepth
from photutils.utils.exceptions import PhotutilsDeprecationWarning

bool_vals = (True, False)


class TestImageDepth:
    def setup_class(self):
        bkg = 5.0
        data = make_100gaussians_image() - bkg
        kernel = make_2dgaussian_kernel(3.0, size=5)
        convolved_data = convolve(data, kernel)

        n_pixels = 10
        threshold = 3.2
        finder = SourceFinder(n_pixels=n_pixels)
        segment_map = finder(convolved_data, threshold)
        self.data = data
        self.mask = segment_map.make_source_mask()

    @pytest.mark.parametrize('units', bool_vals)
    @pytest.mark.parametrize('overlap', bool_vals)
    def test_image_depth(self, units, overlap):
        """
        Test ImageDepth with various unit and overlap settings.
        """
        radius = 4
        depth = ImageDepth(radius, n_sigma=5.0, n_apertures=100, n_iters=2,
                           mask_pad=5, overlap=overlap, rng=123,
                           zeropoint=23.9, progress_bar=False)

        if overlap:
            exp_limits = (72.65695364143787, 19.246807037943814)
        else:
            exp_limits = (71.07332848526178, 19.27073336332396)

        data = self.data
        fluxlim = exp_limits[0]
        if units:
            data = self.data * u.Jy
            fluxlim *= u.Jy

        limits = depth(data, self.mask)
        assert_allclose(limits[1], exp_limits[1])

        if not units:
            assert_allclose(limits[0], fluxlim)
        else:
            assert_quantity_allclose(limits[0], fluxlim)

    @pytest.mark.parametrize('masked_cls', [np.ma.MaskedArray, Masked])
    def test_masked_array(self, masked_cls):
        """
        Test that the mask of a masked array input is used and combined
        with the input mask.
        """
        depth = ImageDepth(4, n_sigma=5.0, n_apertures=100, n_iters=2,
                           mask_pad=5, rng=123, progress_bar=False)
        mask2 = np.zeros(self.data.shape, dtype=bool)
        mask2[:, :250] = True
        data_ma = masked_cls(self.data, mask=mask2)

        limits0 = depth(self.data, mask2)
        limits1 = depth(data_ma, None)
        assert_allclose(limits1, limits0)

        limits0 = depth(self.data, self.mask | mask2)
        limits1 = depth(data_ma, self.mask)
        assert_allclose(limits1, limits0)

    def test_mask_none(self):
        """
        Test ImageDepth with mask=None.
        """
        radius = 4
        depth = ImageDepth(radius, n_sigma=5.0, n_apertures=100, n_iters=2,
                           mask_pad=5, overlap=True, rng=123, zeropoint=23.9,
                           progress_bar=False)
        limits = depth(self.data, mask=None)
        assert_allclose(limits, (79.348118, 19.151158))

    @pytest.mark.parametrize('dtype', [int, float])
    def test_non_bool_mask(self, dtype):
        """
        Test that a nonboolean mask raises an error.
        """
        depth = ImageDepth(4, n_apertures=100, rng=123, progress_bar=False)
        match = 'mask must be a boolean array'
        with pytest.raises(TypeError, match=match):
            depth(self.data, self.mask.astype(dtype))

    def test_many_apertures(self):
        """
        Test ImageDepth with too many apertures.
        """
        radius = 4
        depth = ImageDepth(radius, n_sigma=5.0, n_apertures=5000, n_iters=2,
                           mask_pad=5, overlap=True, rng=123, zeropoint=23.9,
                           progress_bar=False)
        mask = np.zeros(self.data.shape, dtype=bool)
        mask[:, 20:] = True
        match = 'Too many apertures for given unmasked area'
        with pytest.raises(ValueError, match=match):
            depth(self.data, mask)

        depth = ImageDepth(radius, n_sigma=5.0, n_apertures=250, n_iters=2,
                           mask_pad=5, overlap=False, rng=123, zeropoint=23.9,
                           progress_bar=False)
        mask = np.zeros(self.data.shape, dtype=bool)
        mask[:, 100:] = True
        match = r'Unable to generate .* nonoverlapping apertures'
        with pytest.warns(AstropyUserWarning, match=match):
            depth(self.data, mask)

        # Test for zero nonoverlapping apertures before slow loop
        radius = 5
        depth = ImageDepth(radius, n_sigma=5.0, n_apertures=100, n_iters=2,
                           overlap=False, rng=123, zeropoint=23.9,
                           progress_bar=False)
        mask = np.zeros(self.data.shape, dtype=bool)
        mask[:, 40:] = True
        match = r'Unable to generate .* nonoverlapping apertures'
        with pytest.warns(AstropyUserWarning, match=match):
            depth(self.data, mask)

    def test_zero_data(self):
        """
        Test ImageDepth with all-zero data.
        """
        radius = 4
        depth = ImageDepth(radius, n_apertures=500, n_iters=2,
                           overlap=True, rng=123, progress_bar=False)
        data = np.zeros((300, 400))
        mask = None
        match = 'One or more flux_limit values was zero'
        with pytest.warns(AstropyUserWarning, match=match):
            limits = depth(data, mask)
        assert_allclose(limits, (0.0, np.inf))

    def test_all_masked(self):
        """
        Test ImageDepth when all pixels are masked.
        """
        radius = 4
        depth = ImageDepth(radius, n_apertures=500, n_iters=1, mask_pad=5,
                           overlap=True, rng=123, progress_bar=False)
        data = np.zeros(self.data.shape)
        mask = np.zeros(data.shape, dtype=bool)
        mask[:, 10:] = True
        match = 'There are no unmasked pixel values'
        with pytest.raises(ValueError, match=match):
            depth(data, mask)

    def test_mask_not_modified(self):
        """
        Test that the input mask is not modified in place.
        """
        radius = 4
        depth = ImageDepth(radius, n_sigma=5.0, n_apertures=100, n_iters=2,
                           mask_pad=5, overlap=True, rng=123,
                           zeropoint=23.9, progress_bar=False)
        mask_orig = np.zeros(self.data.shape, dtype=bool)
        mask_copy = mask_orig.copy()
        depth(self.data, mask_orig)
        np.testing.assert_array_equal(mask_orig, mask_copy)

        # Also when mask has no True pixels (border-only masking path)
        mask_empty = np.zeros(self.data.shape, dtype=bool)
        mask_empty_copy = mask_empty.copy()
        depth(self.data, mask_empty)
        np.testing.assert_array_equal(mask_empty, mask_empty_copy)

    def test_sigma_clip_none(self):
        """
        Test that the aperture fluxes are not clipped when sigma_clip is
        None.
        """
        radius = 4
        depth = ImageDepth(radius, n_sigma=5.0, n_apertures=100, n_iters=2,
                           mask_pad=5, overlap=True, rng=123,
                           zeropoint=23.9, sigma_clip=None,
                           progress_bar=False)
        flux_limit, _ = depth(self.data, self.mask)
        assert all(len(fluxes) == 100 for fluxes in depth.fluxes)
        expected = [5.0 * np.std(fluxes) for fluxes in depth.fluxes]
        assert_allclose(depth.flux_limits, expected)
        assert_allclose(flux_limit, np.mean(expected))

    def test_inputs(self):
        """
        Test ImageDepth with invalid input parameters.
        """
        match = 'aper_radius must be a finite positive number'
        with pytest.raises(ValueError, match=match):
            ImageDepth(0.0, n_sigma=5.0, n_apertures=500, n_iters=2,
                       overlap=True, rng=123, zeropoint=23.9,
                       progress_bar=False)

        match = 'aper_radius must be a finite positive number'
        with pytest.raises(ValueError, match=match):
            ImageDepth(-12.4, n_sigma=5.0, n_apertures=500, n_iters=2,
                       overlap=True, rng=123, zeropoint=23.9,
                       progress_bar=False)

        match = 'mask_pad must be a finite nonnegative number'
        with pytest.raises(ValueError, match=match):
            ImageDepth(12.4, n_sigma=5.0, n_apertures=500, n_iters=2,
                       mask_pad=-7.1, overlap=True, rng=123, zeropoint=23.9,
                       progress_bar=False)

        match = 'n_apertures must be a positive integer'
        with pytest.raises(ValueError, match=match):
            ImageDepth(4.0, n_sigma=5.0, n_apertures=0, n_iters=2,
                       progress_bar=False)

        match = 'n_iters must be a positive integer'
        with pytest.raises(ValueError, match=match):
            ImageDepth(4.0, n_sigma=5.0, n_apertures=500, n_iters=0,
                       progress_bar=False)

        match = 'n_sigma must be a finite positive number'
        for n_sigma in (0.0, np.nan):
            with pytest.raises(ValueError, match=match):
                ImageDepth(4.0, n_sigma=n_sigma, progress_bar=False)

        match = 'n_apertures must be an integer'
        with pytest.raises(TypeError, match=match):
            ImageDepth(4.0, n_apertures=500.0, progress_bar=False)

        match = 'n_iters must be an integer'
        with pytest.raises(TypeError, match=match):
            ImageDepth(4.0, n_iters=True, progress_bar=False)

        match = 'sigma_clip must be an astropy SigmaClip instance or None'
        with pytest.raises(TypeError, match=match):
            ImageDepth(4.0, n_sigma=5.0, n_apertures=500, n_iters=2,
                       sigma_clip='not_callable', progress_bar=False)

        def no_clip(fluxes, **_kwargs):
            return fluxes

        match = ('A callable that is not a SigmaClip instance is '
                 'deprecated')
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            depth = ImageDepth(4.0, n_apertures=500, n_iters=2,
                               sigma_clip=no_clip, progress_bar=False)
        assert record[0].filename == __file__
        assert depth.sigma_clip is no_clip

    def test_repeated_calls(self):
        """
        Test that repeated calls with a fixed rng produce identical
        results and do not accumulate state from previous calls.
        """
        depth = ImageDepth(4, n_sigma=5.0, n_apertures=100, n_iters=2,
                           mask_pad=5, overlap=True, rng=123,
                           zeropoint=23.9, progress_bar=False)
        limits1 = depth(self.data, self.mask)
        fluxes1 = depth.fluxes
        apertures1 = depth.apertures

        limits2 = depth(self.data, self.mask)
        assert_allclose(limits2, limits1)

        # The result attributes reflect only the most recent call
        assert len(depth.fluxes) == 2
        assert len(depth.apertures) == 2
        assert len(depth.flux_limits) == 2
        assert len(depth.mag_limits) == 2
        assert len(depth.n_apertures_used) == 2

        # A fresh per-call generator makes calls idempotent
        for fluxes_a, fluxes_b in zip(fluxes1, depth.fluxes, strict=True):
            assert_allclose(fluxes_a, fluxes_b)
        for apers_a, apers_b in zip(apertures1, depth.apertures,
                                    strict=True):
            assert_allclose(apers_a.positions, apers_b.positions)

    @pytest.mark.parametrize(('rng', 'expected'),
                             [(123, '123'),
                              (np.random.default_rng(0), '<Generator>')])
    def test_repr(self, rng, expected):
        """
        Test ImageDepth __repr__ output.
        """
        depth = ImageDepth(aper_radius=4, n_sigma=5.0, n_apertures=100,
                           n_iters=2, overlap=False, rng=rng,
                           zeropoint=23.9, sigma_clip=None,
                           progress_bar=False)
        assert repr(depth) == (
            'ImageDepth(aper_radius=4, n_sigma=5.0, mask_pad=0, '
            'n_apertures=100, n_iters=2, overlap=False, '
            f'rng={expected}, zeropoint=23.9, sigma_clip=None, '
            'progress_bar=False)')

    def test_overlap_maxiters_deprecation(self):
        """
        Test that the unused overlap_maxiters keyword is deprecated.
        """
        match = "'overlap_maxiters' was deprecated in version 3.1"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            ImageDepth(4, overlap_maxiters=10)

    def test_progress_bar(self):
        """
        Test running ImageDepth with progress_bar=True.
        """
        radius = 4
        depth = ImageDepth(radius, n_sigma=5.0, n_apertures=100, n_iters=1,
                           mask_pad=5, overlap=True, rng=123,
                           zeropoint=23.9, progress_bar=True)
        limits = depth(self.data, self.mask)
        assert np.isfinite(limits[0])
        assert np.isfinite(limits[1])

    def test_deprecation(self):
        """
        Test ImageDepth deprecation warnings.
        """
        depth = ImageDepth(aper_radius=4, n_sigma=5.0, n_apertures=100,
                           n_iters=2, mask_pad=5, overlap=True, rng=123,
                           zeropoint=23.9, progress_bar=False)
        match = 'attribute was deprecated'
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            _ = depth.napers

    def test_seed_deprecation(self):
        """
        Test that the deprecated ``seed`` keyword and attribute raise
        deprecation warnings and that setting the attribute sets
        ``rng``.
        """
        match = "'seed' was deprecated in version 3.2"
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            depth = ImageDepth(4, n_apertures=100, n_iters=1, seed=123,
                               progress_bar=False)
        assert record[0].filename == __file__
        assert depth.rng == 123

        match = "'seed' attribute was deprecated in version 3.2"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            assert depth.seed == 123
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            depth.seed = 456
        assert depth.rng == 456
        assert 'seed' not in vars(depth)

    def test_rng_generator(self):
        """
        Test that a Generator input is used directly, so separate calls
        continue its random stream.
        """
        kwargs = {'n_sigma': 5.0, 'n_apertures': 100, 'n_iters': 1,
                  'mask_pad': 5, 'overlap': True, 'progress_bar': False}
        rng = np.random.default_rng(123)
        depth = ImageDepth(4, rng=rng, **kwargs)
        limits1 = depth(self.data, self.mask)
        limits2 = depth(self.data, self.mask)
        assert not np.allclose(limits1, limits2)

        depth = ImageDepth(4, rng=np.random.default_rng(123), **kwargs)
        assert_allclose(depth(self.data, self.mask), limits1)

    def test_user_sigma_clip_instance_not_called(self, monkeypatch):
        """
        Test that the user's SigmaClip instance is never called directly
        (an internal copy must be used).

        astropy SigmaClip stores internal state on the instance during
        calls, so a shared instance is not safe to call concurrently
        from multiple threads.
        """
        sigclip = SigmaClip(sigma=3.0, maxiters=5)
        depth = ImageDepth(4, n_sigma=5.0, n_apertures=50, n_iters=1,
                           mask_pad=5, overlap=True, rng=123,
                           sigma_clip=sigclip, progress_bar=False)

        called_ids = []
        orig_call = SigmaClip.__call__

        def spy(self, *args, **kwargs):
            called_ids.append(id(self))
            return orig_call(self, *args, **kwargs)

        monkeypatch.setattr(SigmaClip, '__call__', spy)
        limits = depth(self.data, self.mask)

        assert np.isfinite(limits[0])
        assert len(called_ids) > 0  # sigma clipping was exercised
        assert id(sigclip) not in called_ids
