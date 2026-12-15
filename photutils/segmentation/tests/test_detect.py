# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the detect module.
"""

import warnings

import astropy.units as u
import numpy as np
import pytest
from astropy.stats import SigmaClip
from astropy.utils.exceptions import AstropyUserWarning
from astropy.utils.masked import Masked
from numpy.testing import assert_allclose, assert_equal

from photutils.segmentation.detect import detect_sources, detect_threshold
from photutils.segmentation.utils import make_2dgaussian_kernel
from photutils.utils.exceptions import NoDetectionsWarning

DATA = np.array([[0, 1, 0], [0, 2, 0], [0, 0, 0]]).astype(float)
REF1 = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]])


class TestDetectThreshold:
    @pytest.mark.parametrize(('n_sigma', 'error', 'match'), [
        (-1.0, ValueError, 'n_sigma must be a finite nonnegative number'),
        (np.nan, ValueError, 'n_sigma must be a finite nonnegative number'),
        (np.inf, ValueError, 'n_sigma must be a finite nonnegative number'),
        (True, TypeError, 'n_sigma must be a real number'),
    ])
    def test_invalid_nsigma(self, n_sigma, error, match):
        """
        Test that an invalid n_sigma raises an error.
        """
        with pytest.raises(error, match=match):
            detect_threshold(DATA, n_sigma=n_sigma)

    def test_nsigma(self):
        """
        Test basic n_sigma.
        """
        threshold = detect_threshold(DATA, n_sigma=0.1)
        ref = 0.4 * np.ones((3, 3))
        assert_allclose(threshold, ref)

        threshold = detect_threshold(DATA << u.uJy, n_sigma=0.1)
        assert isinstance(threshold, u.Quantity)
        assert_allclose(threshold.value, ref)

    def test_nsigma_zero(self):
        """
        Test n_sigma=0.
        """
        threshold = detect_threshold(DATA, n_sigma=0.0)
        ref = (1.0 / 3.0) * np.ones((3, 3))
        assert_allclose(threshold, ref)

    def test_background(self):
        """
        Test background.
        """
        threshold = detect_threshold(DATA, n_sigma=1.0, background=1)
        ref = (5.0 / 3.0) * np.ones((3, 3))
        assert_allclose(threshold, ref)

    def test_background_image(self):
        """
        Test background image.
        """
        background = np.ones((3, 3))
        threshold = detect_threshold(DATA, n_sigma=1.0, background=background)
        ref = (5.0 / 3.0) * np.ones((3, 3))
        assert_allclose(threshold, ref)

        threshold = detect_threshold(DATA << u.Jy, n_sigma=1.0,
                                     background=background << u.Jy)
        assert isinstance(threshold, u.Quantity)
        assert_allclose(threshold.value, ref)

    def test_background_badshape(self):
        """
        Test background badshape.
        """
        wrong_shape = np.zeros((2, 2))
        match = 'background must have the same shape as data'
        with pytest.raises(ValueError, match=match):
            detect_threshold(DATA, n_sigma=2.0, background=wrong_shape)

    def test_error(self):
        """
        Test error.
        """
        threshold = detect_threshold(DATA, n_sigma=1.0, error=1)
        ref = (4.0 / 3.0) * np.ones((3, 3))
        assert_allclose(threshold, ref)

    def test_error_image(self):
        """
        Test error image.
        """
        error = np.ones((3, 3))
        threshold = detect_threshold(DATA, n_sigma=1.0, error=error)
        ref = (4.0 / 3.0) * np.ones((3, 3))
        assert_allclose(threshold, ref)

        threshold = detect_threshold(DATA << u.Jy, n_sigma=1.0,
                                     error=error << u.Jy)
        assert isinstance(threshold, u.Quantity)
        assert_allclose(threshold.value, ref)

    def test_error_badshape(self):
        """
        Test error badshape.
        """
        wrong_shape = np.zeros((2, 2))
        match = 'error must have the same shape as data'
        with pytest.raises(ValueError, match=match):
            detect_threshold(DATA, n_sigma=2.0, error=wrong_shape)

    def test_zero_dimensional_background_error(self):
        """
        Test that 0-d array background and error values are treated as
        scalars.
        """
        ref = detect_threshold(DATA, n_sigma=2.0, background=1.0, error=0.5)
        threshold = detect_threshold(DATA, n_sigma=2.0,
                                     background=np.array(1.0),
                                     error=np.array(0.5))
        assert_allclose(threshold, ref)

    def test_background_error(self):
        """
        Test background error.
        """
        threshold = detect_threshold(DATA, n_sigma=2.0, background=10.0,
                                     error=1.0)
        ref = 12.0 * np.ones((3, 3))
        assert_allclose(threshold, ref)

        threshold = detect_threshold(DATA << u.Jy, n_sigma=2.0,
                                     background=10.0 * u.Jy,
                                     error=1.0 * u.Jy)
        assert isinstance(threshold, u.Quantity)
        assert_allclose(threshold.value, ref)

        match = 'must all have the same units'
        with pytest.raises(ValueError, match=match):
            detect_threshold(DATA << u.Jy, n_sigma=2.0, background=10.0,
                             error=1.0 * u.Jy)
        with pytest.raises(ValueError, match=match):
            detect_threshold(DATA << u.Jy, n_sigma=2.0, background=10.0 * u.m,
                             error=1.0 * u.Jy)

    def test_background_error_images(self):
        """
        Test background error images.
        """
        background = np.ones((3, 3)) * 10.0
        error = np.ones((3, 3))
        threshold = detect_threshold(DATA, n_sigma=2.0, background=background,
                                     error=error)
        ref = 12.0 * np.ones((3, 3))
        assert_allclose(threshold, ref)

    def test_image_mask(self):
        """
        Test detection with image_mask.

        Set sigma=10 and iters=1 to prevent sigma clipping after
        applying the mask.
        """
        mask = REF1.astype(bool)
        sigma_clip = SigmaClip(sigma=10, maxiters=1)
        threshold = detect_threshold(DATA, n_sigma=1.0, error=0, mask=mask,
                                     sigma_clip=sigma_clip)
        ref = (1.0 / 8.0) * np.ones((3, 3))
        assert_equal(threshold, ref)

    @pytest.mark.parametrize('dtype', [int, float])
    def test_non_bool_mask(self, dtype):
        """
        Test that a nonboolean mask raises an error, even if the mask
        is not used because ``background`` and ``error`` are input.
        """
        mask = REF1.astype(dtype)
        match = 'mask must be a boolean array'
        with pytest.raises(TypeError, match=match):
            detect_threshold(DATA, n_sigma=1.0, mask=mask)
        with pytest.raises(TypeError, match=match):
            detect_threshold(DATA, n_sigma=1.0, background=0.0, error=1.0,
                             mask=mask)

    def test_sigma_clip_none(self):
        """
        Test that sigma_clip=None turns off the sigma clipping.
        """
        rng = np.random.default_rng(0)
        data = rng.normal(5.0, 1.0, (50, 50))
        data[10, 10] = 1000.0
        threshold = detect_threshold(data, n_sigma=2.0, sigma_clip=None)
        assert_allclose(threshold, np.mean(data) + 2.0 * np.std(data))
        clipped = detect_threshold(data, n_sigma=2.0)
        assert np.all(clipped < threshold)

        # Masked pixels are still excluded
        mask = np.zeros(data.shape, dtype=bool)
        mask[10, 10] = True
        threshold = detect_threshold(data, n_sigma=2.0, mask=mask,
                                     sigma_clip=None)
        expected = np.mean(data[~mask]) + 2.0 * np.std(data[~mask])
        assert_allclose(threshold, expected)

    @pytest.mark.parametrize('masked_cls', [np.ma.MaskedArray, Masked])
    @pytest.mark.parametrize('sigma_clip', [None, SigmaClip(sigma=3.0)])
    def test_masked_array(self, masked_cls, sigma_clip):
        """
        Test that the mask of a masked array input is used and combined
        with the input mask.
        """
        # The masked regions are too large to be sigma clipped
        rng = np.random.default_rng(0)
        data = rng.normal(5.0, 1.0, (50, 50))
        data[:20] += 5.0
        data[40:] += 3.0
        mask1 = np.zeros(data.shape, dtype=bool)
        mask1[:20] = True
        mask2 = np.zeros(data.shape, dtype=bool)
        mask2[40:] = True
        data_ma = masked_cls(data, mask=mask1)

        threshold0 = detect_threshold(data, n_sigma=2.0, mask=mask1,
                                      sigma_clip=sigma_clip)
        threshold1 = detect_threshold(data_ma, n_sigma=2.0,
                                      sigma_clip=sigma_clip)
        assert type(threshold1) is np.ndarray
        assert_allclose(threshold1, threshold0)
        nomask = detect_threshold(data, n_sigma=2.0, sigma_clip=sigma_clip)
        assert not np.allclose(threshold1, nomask)

        threshold0 = detect_threshold(data, n_sigma=2.0, mask=mask1 | mask2,
                                      sigma_clip=sigma_clip)
        threshold1 = detect_threshold(data_ma, n_sigma=2.0, mask=mask2,
                                      sigma_clip=sigma_clip)
        assert_allclose(threshold1, threshold0)

    @pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
    def test_sigma_clip_none_nonfinite(self, value):
        """
        Test that sigma_clip=None warns about the unmasked nonfinite
        values and excludes them from the statistics.
        """
        rng = np.random.default_rng(0)
        data = rng.normal(5.0, 1.0, (50, 50))
        data[10, 10] = value
        good = np.isfinite(data)
        expected = np.mean(data[good]) + 2.0 * np.std(data[good])
        match = 'Input data contains nonfinite values'
        with pytest.warns(AstropyUserWarning, match=match):
            threshold = detect_threshold(data, n_sigma=2.0, sigma_clip=None)
        assert_allclose(threshold, expected)

        # No warning is emitted if the nonfinite value is masked
        threshold = detect_threshold(data, n_sigma=2.0, mask=~good,
                                     sigma_clip=None)
        assert_allclose(threshold, expected)

    @pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
    def test_sigma_clip_nonfinite(self, value):
        """
        Test that a SigmaClip instance emits only the photutils warning
        about the unmasked nonfinite values.
        """
        rng = np.random.default_rng(0)
        data = rng.normal(5.0, 1.0, (50, 50))
        data[10, 10] = value
        good = np.isfinite(data)
        sigma_clip = SigmaClip(sigma=3.0, maxiters=10)
        expected = detect_threshold(data, n_sigma=2.0, mask=~good,
                                    sigma_clip=sigma_clip)

        match = 'Input data contains nonfinite values'
        with pytest.warns(AstropyUserWarning, match=match) as record:
            threshold = detect_threshold(data, n_sigma=2.0,
                                         sigma_clip=sigma_clip)
        assert len(record) == 1
        assert_allclose(threshold, expected)

    def test_invalid_sigma_clip(self):
        """
        Test invalid sigma clip.
        """
        match = 'sigma_clip must be an astropy SigmaClip instance'
        with pytest.raises(TypeError, match=match):
            detect_threshold(DATA, 1.0, sigma_clip=10)


def test_detect_sources_seeds_areas():
    """
    Test that detect_sources returns a SegmentationImage with the
    areas already cached and correct.
    """
    data = np.zeros((10, 10))
    data[2:5, 2:5] = 10.0
    data[6:8, 6:9] = 10.0

    segm = detect_sources(data, 1.0, 4)
    assert 'areas' in segm.__dict__

    expected = np.unique(segm.data[segm.data != 0],
                         return_counts=True)[1]
    assert_equal(segm.areas, expected)


def test_detect_sources_seeded_areas_after_relabel():
    """
    Test that the seeded areas stay aligned with the labels when the
    n_pixels cut removes sources and the remaining ones are relabeled.
    """
    data = np.zeros((20, 20))
    data[1:2, 1:2] = 10.0  # 1 pixel, removed
    data[4:7, 4:7] = 10.0  # 9 pixels, kept
    data[9:10, 9:11] = 10.0  # 2 pixels, removed
    data[12:16, 12:17] = 10.0  # 20 pixels, kept

    segm = detect_sources(data, 1.0, 4)
    assert_equal(segm.labels, [1, 2])
    assert_equal(segm.areas, [9, 20])

    expected = np.unique(segm.data[segm.data != 0],
                         return_counts=True)[1]
    assert_equal(segm.areas, expected)


class TestDetectSources:
    def setup_class(self):
        self.data = np.array([[0, 1, 0], [0, 2, 0],
                              [0, 0, 0]]).astype(float)
        self.refdata = np.array([[0, 1, 0], [0, 1, 0], [0, 0, 0]])

        kernel = make_2dgaussian_kernel(2.0, size=3)
        self.kernel = kernel

    def test_detection(self):
        """
        Test basic detection.
        """
        segm = detect_sources(self.data, threshold=0.9, n_pixels=2)
        assert_equal(segm.data, self.refdata)

        assert segm.data.dtype == np.int32
        assert segm.labels.dtype == np.int32

        segm = detect_sources(self.data << u.uJy, threshold=0.9 * u.uJy,
                              n_pixels=2)
        assert_equal(segm.data, self.refdata)

        match = 'must all have the same units'
        with pytest.raises(ValueError, match=match):
            detect_sources(self.data << u.uJy, threshold=0.9, n_pixels=2)
        with pytest.raises(ValueError, match=match):
            detect_sources(self.data, threshold=0.9 * u.Jy, n_pixels=2)
        with pytest.raises(ValueError, match=match):
            detect_sources(self.data << u.uJy, threshold=0.9 * u.m, n_pixels=2)

    @pytest.mark.parametrize('threshold', [-1.0, -1e-6])
    def test_negative_scalar_threshold(self, threshold):
        """
        Test that a negative scalar threshold emits a warning and that
        the detection still proceeds.
        """
        match = f'threshold is negative \\({threshold}\\)'
        with pytest.warns(AstropyUserWarning, match=match):
            segm = detect_sources(self.data, threshold=threshold,
                                  n_pixels=2)
        assert segm is not None
        assert segm.n_labels == 1

    def test_negative_quantity_threshold(self):
        """
        Test that the warning is emitted for a Quantity threshold.
        """
        match = 'threshold is negative'
        with pytest.warns(AstropyUserWarning, match=match):
            detect_sources(self.data << u.uJy, threshold=-1.0 * u.uJy,
                           n_pixels=2)

        threshold = np.full(self.data.shape, 0.9) << u.uJy
        threshold[0, 0] = -1.0 * u.uJy
        match = r'threshold has 1 negative value\(s\)'
        with pytest.warns(AstropyUserWarning, match=match):
            detect_sources(self.data << u.uJy, threshold=threshold,
                           n_pixels=2)

    def test_negative_array_threshold(self):
        """
        Test that a threshold array with negative values emits a
        warning that counts only the negative values and that the
        detection still proceeds.
        """
        threshold = np.full(self.data.shape, 0.9)
        threshold[0, 0] = 0.0
        threshold[2, 2] = -1.0
        match = r'threshold has 1 negative value\(s\)'
        with pytest.warns(AstropyUserWarning, match=match):
            segm = detect_sources(self.data, threshold=threshold,
                                  n_pixels=2)
        # The zero-valued pixel above the negative threshold joins the
        # source through its corner
        expected = self.refdata.copy()
        expected[2, 2] = 1
        assert_equal(segm.data, expected)

    def test_nonnegative_threshold_no_warning(self):
        """
        Test that zero and positive thresholds, including an array with
        zero and NaN values, do not emit the warning.

        Pixels must be strictly greater than the threshold, so a zero
        threshold cannot include pixels with zero or negative values.
        """
        threshold = np.full(self.data.shape, 0.9)
        threshold[0, 0] = np.nan
        threshold[1, 1] = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            segm = detect_sources(self.data, threshold=threshold,
                                  n_pixels=2)
            assert_equal(segm.data, self.refdata)
            segm = detect_sources(self.data, threshold=0.0, n_pixels=2)
            assert_equal(segm.data, self.refdata)
            segm = detect_sources(self.data, threshold=1e-6, n_pixels=2)
            assert_equal(segm.data, self.refdata)

    def test_small_sources(self):
        """
        Test detection where sources are smaller than n_pixels size.
        """
        match = 'No sources were found'
        with pytest.warns(NoDetectionsWarning, match=match):
            detect_sources(self.data, threshold=0.9, n_pixels=5)

    def test_nan_data(self):
        """
        Test that NaN pixels are excluded from sources and that the
        threshold comparison with NaN values does not emit warnings.
        """
        data = np.ones((5, 5))
        data[2, 2] = np.nan
        segm = detect_sources(data, threshold=0.5, n_pixels=5)
        assert segm.n_labels == 1
        expected = np.ones((5, 5), dtype=np.int32)
        expected[2, 2] = 0
        assert_equal(segm.data, expected)

    def test_n_pixels(self):
        """
        Test removal of sources whose size is less than n_pixels.

        Regression tests for #663.
        """
        data = np.zeros((8, 8))
        data[0:4, 0] = 1
        data[0, 0:4] = 1
        data[3, 3:] = 2
        data[3:, 3] = 2

        segm = detect_sources(data, 0, n_pixels=4)
        assert segm.n_labels == 2
        assert segm.data.dtype == np.int32

        # Removal of labels with size less than n_pixels
        # dtype should still be np.int32
        segm = detect_sources(data, 0, n_pixels=8)
        assert segm.n_labels == 1
        assert segm.data.dtype == np.int32

        segm = detect_sources(data, 0, n_pixels=9)
        assert segm.n_labels == 1
        assert segm.data.dtype == np.int32

        data = np.zeros((8, 8))
        data[0:4, 0] = 1
        data[0, 0:4] = 1
        data[3, 2:] = 2
        data[3:, 2] = 2
        data[5:, 3] = 2

        n_pixels = np.arange(9, 14)
        for n_pixels in np.arange(9, 14):
            segm = detect_sources(data, 0, n_pixels=n_pixels)
            assert segm.n_labels == 1
            assert segm.areas[0] == 13

        match = 'No sources were found'
        with pytest.warns(NoDetectionsWarning, match=match):
            detect_sources(data, 0, n_pixels=14)

    def test_zerothresh(self):
        """
        Test detection with zero threshold.
        """
        segm = detect_sources(self.data, threshold=0.0, n_pixels=2)
        assert_equal(segm.data, self.refdata)

    def test_zerodet(self):
        """
        Test detection with large threshold giving no detections.
        """
        match = 'No sources were found'
        with pytest.warns(NoDetectionsWarning, match=match):
            detect_sources(self.data, threshold=7, n_pixels=2)

    def test_8connectivity(self):
        """
        Test detection with connectivity=8.
        """
        data = np.eye(3)
        segm = detect_sources(data, threshold=0.9, n_pixels=1, connectivity=8)
        assert_equal(segm.data, data)

    def test_4connectivity(self):
        """
        Test detection with connectivity=4.
        """
        data = np.eye(3)
        ref = np.diag([1, 2, 3])
        segm = detect_sources(data, threshold=0.9, n_pixels=1, connectivity=4)
        assert_equal(segm.data, ref)

    def test_n_pixels_nonint(self):
        """
        Test if an error is raised when npixel is noninteger.
        """
        match = 'n_pixels must be an integer'
        for n_pixels in (0.1, 2.0, True):
            with pytest.raises(TypeError, match=match):
                detect_sources(self.data, threshold=1, n_pixels=n_pixels)

    def test_n_pixels_negative(self):
        """
        Test if an error is raised when npixel is negative.
        """
        match = 'n_pixels must be a positive integer'
        with pytest.raises(ValueError, match=match):
            detect_sources(self.data, threshold=1, n_pixels=-1)

    @pytest.mark.parametrize('connectivity', [0, -1, 3, 6, 10])
    def test_connectivity_invalid(self, connectivity):
        """
        Test if an error is raised when connectivity is invalid.
        """
        match = f'connectivity must be 4 or 8, got {connectivity}'
        with pytest.raises(ValueError, match=match):
            detect_sources(self.data, threshold=1, n_pixels=1,
                           connectivity=connectivity)

    def test_mask(self):
        """
        Test mask.
        """
        data = np.zeros((11, 11))
        data[3:8, 3:8] = 5.0
        mask = np.zeros(data.shape, dtype=bool)
        mask[4:6, 4:6] = True
        segm1 = detect_sources(data, 1.0, 1)
        segm2 = detect_sources(data, 1.0, 1, mask=mask)
        assert segm2.areas[0] == segm1.areas[0] - mask.sum()

        # Mask with all True
        mask = np.ones(data.shape, dtype=bool)
        match = 'mask must not be True for every pixel'
        with pytest.raises(ValueError, match=match):
            detect_sources(data, 1.0, 1, mask=mask)

    def test_mask_shape(self):
        """
        Test mask shape.
        """
        match = 'mask must have the same shape as data'
        with pytest.raises(ValueError, match=match):
            detect_sources(self.data, 1.0, 1,
                           mask=np.ones((5, 5), dtype=bool))

    @pytest.mark.parametrize('shape', [(11,), (3, 11, 11)])
    def test_mask_not_2d(self, shape):
        """
        Test that a mask with the same shape as non-2D data is used.
        """
        data = np.zeros(shape)
        data[..., 3:8] = 5.0
        mask = np.zeros(shape, dtype=bool)
        mask[..., 3] = True
        segm1 = detect_sources(data, 1.0, 1)
        segm2 = detect_sources(data, 1.0, 1, mask=mask)
        assert segm2.areas[0] == segm1.areas[0] - mask.sum()

    @pytest.mark.parametrize('dtype', [int, float])
    @pytest.mark.parametrize('masked_data', [False, True])
    def test_non_bool_mask(self, dtype, masked_data):
        """
        Test that a nonboolean mask raises an error, including for a
        MaskedArray input.
        """
        data = self.data
        if masked_data:
            data_mask = np.zeros(data.shape, dtype=bool)
            data = np.ma.MaskedArray(data, mask=data_mask)
        mask = np.zeros(data.shape, dtype=dtype)
        match = 'mask must be a boolean array'
        with pytest.raises(TypeError, match=match):
            detect_sources(data, 1.0, 1, mask=mask)

    @pytest.mark.parametrize('masked_cls', [np.ma.MaskedArray, Masked])
    def test_masked_array(self, masked_cls):
        """
        Test that the mask of a masked array input is used and combined
        with the input mask.
        """
        data = np.zeros((11, 11))
        data[3:8, 3:8] = 5.0
        mask1 = np.zeros(data.shape, dtype=bool)
        mask1[4:6, 4:6] = True
        mask2 = np.zeros(data.shape, dtype=bool)
        mask2[6, 3:8] = True
        data_ma = masked_cls(data, mask=mask1)

        segm1 = detect_sources(data_ma, 1.0, 1)
        segm2 = detect_sources(data, 1.0, 1, mask=mask1)
        assert segm1.areas[0] == 25 - mask1.sum()
        assert_equal(segm1.data, segm2.data)

        segm1 = detect_sources(data_ma, 1.0, 1, mask=mask2)
        segm2 = detect_sources(data, 1.0, 1, mask=mask1 | mask2)
        assert_equal(segm1.data, segm2.data)

    def test_masked_array_no_masked_values(self):
        """
        Test a MaskedArray input without any masked values.
        """
        segm1 = detect_sources(np.ma.MaskedArray(self.data), 0.9, 2)
        assert_equal(segm1.data, self.refdata)
