# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the core module.
"""

import inspect

import astropy.units as u
import numpy as np
import pytest
from astropy.stats import SigmaClip
from astropy.utils.masked import Masked
from numpy.testing import assert_allclose, assert_equal

from photutils.background.core import (BiweightLocationBackground,
                                       BiweightScaleBackgroundRMS,
                                       MADStdBackgroundRMS, MeanBackground,
                                       MedianBackground, MMMBackground,
                                       ModeEstimatorBackground,
                                       SExtractorBackground, StdBackgroundRMS)
from photutils.datasets import make_noise_image
from photutils.utils._stats import nanmean

# Parametrize lists for background estimator classes
BACKGROUND_CLASSES = [MeanBackground, MedianBackground,
                      ModeEstimatorBackground, MMMBackground,
                      SExtractorBackground, BiweightLocationBackground]

# Parametrize lists for background RMS estimator classes
BACKGROUND_RMS_CLASSES = [StdBackgroundRMS, MADStdBackgroundRMS,
                          BiweightScaleBackgroundRMS]


@pytest.fixture
def bkg_value():
    """
    Expected background value for test data.
    """
    return 12.4


@pytest.fixture
def std_value():
    """
    Expected standard deviation for test data.
    """
    return 0.42


@pytest.fixture
def test_data(bkg_value, std_value):
    """
    Create test data with Gaussian noise.
    """
    return make_noise_image((100, 100), distribution='gaussian',
                            mean=bkg_value, stddev=std_value, seed=0)


@pytest.fixture
def sigma_clip():
    """
    Sigma clipping instance for tests.
    """
    return SigmaClip(sigma=3.0)


class TestBackgroundEstimators:
    """
    Test suite for all background estimator classes.

    Tests common functionality shared by all background estimators
    including basic calculations, axis handling, masking, units, and
    error handling.
    """

    @pytest.mark.parametrize('bkg_class', BACKGROUND_CLASSES)
    def test_constant_background(self, bkg_class, sigma_clip):
        """
        Test background calculation on constant data.
        """
        data = np.ones((100, 100))
        bkg = bkg_class(sigma_clip=sigma_clip)
        bkgval = bkg.calc_background(data)
        assert not np.ma.isMaskedArray(bkgval)
        assert_allclose(bkgval, 1.0)
        assert_allclose(bkg(data), bkg.calc_background(data))

        # Test with masked array
        mask = np.zeros(data.shape, dtype=bool)
        mask[0, 0:10] = True
        data = np.ma.MaskedArray(data, mask=mask)
        bkgval = bkg.calc_background(data)
        assert not np.ma.isMaskedArray(bkgval)
        assert_allclose(bkgval, 1.0)
        assert_allclose(bkg(data), bkg.calc_background(data))

    @pytest.mark.parametrize('bkg_class', BACKGROUND_CLASSES)
    def test_background_with_sigma_clip(self, bkg_class, sigma_clip,
                                        test_data, bkg_value):
        """
        Test background calculation with sigma clipping.
        """
        bkg = bkg_class(sigma_clip=sigma_clip)
        bkgval = bkg.calc_background(test_data)
        assert not np.ma.isMaskedArray(bkgval)
        assert_allclose(bkgval, bkg_value, atol=0.017)
        assert_allclose(bkg(test_data), bkg.calc_background(test_data))

    @pytest.mark.parametrize('bkg_class', BACKGROUND_CLASSES)
    def test_background_without_sigma_clip(self, bkg_class, test_data,
                                           bkg_value):
        """
        Test background calculation without sigma clipping.
        """
        bkg = bkg_class(sigma_clip=None)
        bkgval = bkg.calc_background(test_data)
        assert not np.ma.isMaskedArray(bkgval)
        assert_allclose(bkgval, bkg_value, atol=0.017)
        assert_allclose(bkg(test_data), bkg.calc_background(test_data))

        # Test with masked array
        mask = np.zeros(test_data.shape, dtype=bool)
        mask[0, 0:10] = True
        data = np.ma.MaskedArray(test_data, mask=mask)
        bkgval = bkg.calc_background(data)
        assert not np.ma.isMaskedArray(bkgval)
        assert_allclose(bkgval, bkg_value, atol=0.018)
        assert_allclose(bkg(data), bkg.calc_background(data))

    @pytest.mark.parametrize('bkg_class', BACKGROUND_CLASSES)
    def test_axis_parameter(self, bkg_class, sigma_clip, test_data):
        """
        Test background calculation along specific axes.
        """
        bkg = bkg_class(sigma_clip=sigma_clip)

        # Test axis=0
        bkg_arr = bkg.calc_background(test_data, axis=0)
        bkgi = np.array([bkg.calc_background(test_data[:, i])
                        for i in range(100)])
        assert_allclose(bkg_arr, bkgi)

        # Test axis=1
        bkg_arr = bkg.calc_background(test_data, axis=1)
        bkgi = []
        for i in range(100):
            bkgi.append(bkg.calc_background(test_data[i, :]))
        bkgi = np.array(bkgi)
        assert_allclose(bkg_arr, bkgi)

    @pytest.mark.parametrize('bkg_class', BACKGROUND_CLASSES)
    def test_axis_tuple(self, bkg_class, test_data):
        """
        Test that axis=None and axis=(0,1) give same result.
        """
        bkg = bkg_class(sigma_clip=None)
        bkg_val1 = bkg.calc_background(test_data, axis=None)
        bkg_val2 = bkg.calc_background(test_data, axis=(0, 1))
        assert np.ndim(bkg_val1) == 0
        assert np.ndim(bkg_val2) == 0
        assert_allclose(bkg_val1, bkg_val2)

    @pytest.mark.parametrize('bkg_class', BACKGROUND_CLASSES)
    def test_multidimensional_arrays(self, bkg_class):
        """
        Test background calculation with multidimensional arrays.
        """
        data1 = np.ones((1, 100, 100))
        data2 = np.ones((1, 100 * 100))
        data3 = np.ones((1, 1, 100 * 100))
        data4 = np.ones((1, 1, 1, 100 * 100))

        bkg = bkg_class(sigma_clip=None)
        val = bkg(data1, axis=None)
        assert np.ndim(val) == 0
        val = bkg(data1, axis=(1, 2))
        assert val.shape == (1,)
        val = bkg(data1, axis=-1)
        assert val.shape == (1, 100)
        val = bkg(data2, axis=-1)
        assert val.shape == (1,)
        val = bkg(data3, axis=-1)
        assert val.shape == (1, 1)
        val = bkg(data4, axis=-1)
        assert val.shape == (1, 1, 1)
        val = bkg(data4, axis=(2, 3))
        assert val.shape == (1, 1)
        val = bkg(data4, axis=(1, 2, 3))
        assert val.shape == (1,)
        val = bkg(data4, axis=(0, 1, 2))
        assert val.shape == (10000,)

    @pytest.mark.parametrize('bkg_class', BACKGROUND_CLASSES)
    @pytest.mark.parametrize('masked_cls', [np.ma.MaskedArray, Masked])
    def test_masked_arrays(self, bkg_class, test_data, bkg_value, masked_cls):
        """
        Test masked array handling with masked parameter.
        """
        bkg = bkg_class(sigma_clip=None)
        mask = np.zeros(test_data.shape, dtype=bool)
        mask[0, 0:10] = True
        values = test_data.copy()
        values[mask] = 1.0e4
        data = masked_cls(values, mask=mask)

        # Test masked array with masked=True with axis
        bkgval1 = bkg(data, masked=True, axis=1)
        bkgval2 = bkg.calc_background(data, masked=True, axis=1)
        assert np.ma.isMaskedArray(bkgval1)
        assert_allclose(np.mean(bkgval1), np.mean(bkgval2))
        assert_allclose(np.mean(bkgval1), bkg_value, atol=0.004)

        # Test masked array with masked=False with axis
        bkgval2 = bkg.calc_background(data, masked=False, axis=1)
        assert not np.ma.isMaskedArray(bkgval2)
        assert_allclose(nanmean(bkgval2), bkg_value, atol=0.004)

        # The masked values of the first row are excluded
        assert_allclose(bkgval2[0], bkg.calc_background(values[0, 10:]))

    @pytest.mark.parametrize('bkg_class', BACKGROUND_CLASSES)
    def test_units(self, bkg_class, sigma_clip):
        """
        Test that units are properly propagated.
        """
        data = np.ones((100, 100)) << u.Jy
        bkg = bkg_class(sigma_clip=sigma_clip)
        bkgval = bkg.calc_background(data)
        assert isinstance(bkgval, u.Quantity)

    @pytest.mark.parametrize('bkg_class', BACKGROUND_CLASSES)
    @pytest.mark.parametrize('sigma_clip', [None, SigmaClip(sigma=3.0)])
    @pytest.mark.parametrize('axis', [None, 1])
    def test_astropy_masked(self, bkg_class, sigma_clip, axis, test_data):
        """
        Test that an astropy Masked input gives the same result as the
        equivalent MaskedArray input, and that the unit of a masked
        Quantity input is kept.
        """
        mask = np.zeros(test_data.shape, dtype=bool)
        mask[0, 0:10] = True
        data = test_data.copy()
        data[mask] = 1.0e6
        estimator = bkg_class(sigma_clip=sigma_clip)
        func = estimator.calc_background
        expected = func(np.ma.MaskedArray(data, mask=mask), axis=axis)
        result = func(Masked(data, mask=mask), axis=axis)
        assert_allclose(result, expected)

        result = func(Masked(data << u.Jy, mask=mask), axis=axis)
        assert result.unit == u.Jy
        assert_allclose(result.value, expected)

    @pytest.mark.parametrize('bkg_class', BACKGROUND_CLASSES)
    def test_repr(self, bkg_class):
        """
        Test string representation.
        """
        bkg = bkg_class()
        assert repr(bkg).startswith(f'{bkg.__class__.__name__}(')
        header = f'<photutils.background.{bkg.__class__.__name__}>\n'
        assert str(bkg).startswith(header)

    def test_repr_mmm(self):
        """
        Test that the repr of MMMBackground shows only its constructor
        parameter.
        """
        bkg = MMMBackground(sigma_clip=None)
        assert repr(bkg) == 'MMMBackground(sigma_clip=None)'
        expected = '<photutils.background.MMMBackground>\nsigma_clip: None'
        assert str(bkg) == expected

    @pytest.mark.parametrize('bkg_class', BACKGROUND_CLASSES)
    def test_invalid_sigma_clip(self, bkg_class):
        """
        Test error handling for invalid sigma_clip parameter.
        """
        match = 'sigma_clip must be an astropy SigmaClip instance or None'
        with pytest.raises(TypeError, match=match):
            bkg_class(sigma_clip=3)


class TestBackgroundEdgeCases:
    """
    Test edge cases for background estimators.

    Tests unusual data conditions like all-NaN arrays, various data
    types, 1D arrays, and completely masked arrays.
    """

    @pytest.mark.parametrize('bkg_class', BACKGROUND_CLASSES)
    def test_all_nan_data(self, bkg_class):
        """
        Test behavior with all-NaN data.
        """
        data = np.full((10, 10), np.nan)
        bkg = bkg_class(sigma_clip=None)
        result = bkg.calc_background(data)
        assert np.isnan(result)

    @pytest.mark.parametrize('bkg_class', BACKGROUND_CLASSES)
    @pytest.mark.parametrize('dtype', [np.int8, np.int16, np.int32, np.int64,
                                       np.float16, np.float32, np.float64])
    def test_various_dtypes(self, bkg_class, dtype):
        """
        Test with various numeric data types.
        """
        data = np.ones((50, 50), dtype=dtype)
        bkg = bkg_class(sigma_clip=None)
        result = bkg.calc_background(data)
        assert_allclose(result, 1.0)

    @pytest.mark.parametrize('bkg_class', BACKGROUND_CLASSES)
    def test_1d_arrays(self, bkg_class):
        """
        Test with 1D arrays.
        """
        rng = np.random.default_rng(0)
        data = rng.standard_normal(1000) + 5.0
        bkg = bkg_class(sigma_clip=None)
        result = bkg.calc_background(data)
        assert_allclose(result, 5.0, atol=0.2)

    @pytest.mark.parametrize('bkg_class', BACKGROUND_CLASSES)
    def test_completely_masked_array(self, bkg_class):
        """
        Test with completely masked array.
        """
        data = np.ma.array(np.ones((10, 10)), mask=True)
        bkg = bkg_class(sigma_clip=None)
        result = bkg.calc_background(data)
        assert np.isnan(result)

    @pytest.mark.parametrize('estimator_class',
                             BACKGROUND_CLASSES + BACKGROUND_RMS_CLASSES)
    @pytest.mark.parametrize('masked_cls', [np.ma.MaskedArray, Masked])
    @pytest.mark.parametrize('dtype', [np.bool_, np.int16, np.int64,
                                       np.float32])
    def test_masked_array_dtypes(self, estimator_class, masked_cls, dtype):
        """
        Test that masked array inputs of bool, integer, or float32 type
        without sigma clipping give the same result, with the same
        dtype, as a plain array with NaN at the masked values.
        """
        rng = np.random.default_rng(0)
        values = rng.integers(0, 100, (20, 20)).astype(dtype)
        mask = np.zeros(values.shape, dtype=bool)
        mask[0, :5] = True
        values[mask] = 1  # a value that every dtype can hold
        plain = values.astype(np.result_type(dtype, 1.0))
        plain[mask] = np.nan

        estimator = estimator_class(sigma_clip=None)
        expected = estimator(plain, axis=1)
        result = estimator(masked_cls(values, mask=mask), axis=1)
        assert result.dtype == expected.dtype
        assert_allclose(result, expected)

    @pytest.mark.parametrize('estimator_class',
                             BACKGROUND_CLASSES + BACKGROUND_RMS_CLASSES)
    @pytest.mark.parametrize('masked_input', [False, True])
    def test_masked_result_units(self, estimator_class, masked_input):
        """
        Test that a masked array result keeps the unit of a Quantity
        input.
        """
        rng = np.random.default_rng(0)
        values = rng.normal(5.0, 1.0, (10, 20))
        values[3] = np.nan  # gives a NaN result for row 3
        data = values << u.Jy
        if masked_input:
            data = Masked(data, mask=np.zeros(data.shape, dtype=bool))
        estimator = estimator_class(sigma_clip=None)
        expected = estimator(values, axis=1, masked=True)
        result = estimator(data, axis=1, masked=True)
        assert isinstance(result, Masked)
        assert result.unit == u.Jy
        assert_equal(result.mask, np.ma.getmaskarray(expected))
        assert result.mask[3]
        assert_allclose(result.unmasked.value, expected.data, equal_nan=True)

        # A scalar result is not masked
        result = estimator(data, masked=True)
        assert not isinstance(result, (Masked, np.ma.MaskedArray))
        assert isinstance(result, u.Quantity)
        assert result.isscalar
        assert result.unit == u.Jy

    def test_sigma_clipping_effect(self):
        """
        Test that sigma clipping removes outliers for MeanBackground.
        """
        data = np.ones((100, 100))
        data[0:5, 0:5] = 1000  # Add outliers

        bkg_no_clip = MeanBackground(sigma_clip=None)
        bkg_with_clip = MeanBackground(sigma_clip=SigmaClip(sigma=3.0))

        result_no_clip = bkg_no_clip.calc_background(data)
        result_with_clip = bkg_with_clip.calc_background(data)

        # With clipping should be closer to 1.0
        assert abs(result_with_clip - 1.0) < abs(result_no_clip - 1.0)
        assert result_no_clip > 1.0
        assert_allclose(result_with_clip, 1.0, atol=0.01)


class TestSpecificEstimators:
    """
    Test class-specific behavior for individual estimators.

    Tests functionality unique to specific estimator implementations.
    """

    def test_sextractor_zero_std(self):
        """
        Test SExtractorBackground with zero standard deviation.
        """
        data = np.ones((100, 100))
        bkg = SExtractorBackground(sigma_clip=None)
        assert_allclose(bkg.calc_background(data), 1.0)

    def test_sextractor_skewed_data(self):
        """
        Test SExtractorBackground with highly skewed data.
        """
        data = np.arange(100)
        data[70:] = 1.0e7
        bkg = SExtractorBackground(sigma_clip=None)
        assert_allclose(bkg.calc_background(data), np.median(data))

    def test_sextractor_scalar_result_with_axis(self):
        """
        Test that SExtractorBackground returns a scalar when the
        reduction consumes all axes, consistent with the other
        estimator classes.
        """
        rng = np.random.default_rng(0)
        bkg = SExtractorBackground(sigma_clip=None)

        data = rng.normal(10.0, 1.0, (10, 10))
        result = bkg.calc_background(data, axis=(0, 1))
        assert np.ndim(result) == 0

        data1d = rng.normal(10.0, 1.0, 100)
        result = bkg.calc_background(data1d, axis=0)
        assert np.ndim(result) == 0
        assert_allclose(result, bkg.calc_background(data1d, axis=None))

    @pytest.mark.parametrize(('median_factor', 'mean_factor'), [
        (3.0, 2.0),  # default
        (2.5, 1.5),  # custom
        (1.0, 0.0),  # edge case
    ])
    def test_mode_estimator_parameters(self, median_factor, mean_factor):
        """
        Test ModeEstimatorBackground with different parameters.
        """
        rng = np.random.default_rng(0)
        data = rng.standard_normal((100, 100)) + 10
        bkg = ModeEstimatorBackground(median_factor=median_factor,
                                      mean_factor=mean_factor,
                                      sigma_clip=None)
        result = bkg.calc_background(data)

        # Verify the formula is applied correctly
        expected = (median_factor * np.median(data)
                    - mean_factor * np.mean(data))
        assert_allclose(result, expected)

    @pytest.mark.parametrize('kwargs', [{'median_factor': np.nan},
                                        {'median_factor': -1.0},
                                        {'mean_factor': np.nan},
                                        {'mean_factor': -1.0}])
    def test_mode_estimator_invalid_factors(self, kwargs):
        name = next(iter(kwargs))
        match = f'{name} must be a finite nonnegative number'
        with pytest.raises(ValueError, match=match):
            ModeEstimatorBackground(**kwargs)

    @pytest.mark.parametrize('cls', [BiweightLocationBackground,
                                     BiweightScaleBackgroundRMS])
    @pytest.mark.parametrize('c', [0.0, -6.0, np.nan, np.inf])
    def test_biweight_invalid_c(self, cls, c):
        match = 'c must be a finite positive number'
        with pytest.raises(ValueError, match=match):
            cls(c=c)

    def test_biweight_location_constant_data(self):
        """
        Test BiweightLocationBackground with constant data.

        Regression test for
        https://github.com/astropy/astropy/pull/16964.
        """
        data = np.full((5, 1, 10), 7.5)
        bkg = BiweightLocationBackground(sigma_clip=None)
        result = bkg.calc_background(data, axis=-1)
        assert result.shape == (5, 1)

        data = np.full((5, 1, 4, 10), 1.4)
        bkg = BiweightLocationBackground(sigma_clip=None)
        result = bkg.calc_background(data, axis=-1)
        assert result.shape == (5, 1, 4)

        data = np.full((5, 1, 10), 1.4)
        bkg = BiweightLocationBackground(sigma_clip=None)
        result1 = bkg.calc_background(data, axis=None)
        result2 = bkg.calc_background(data, axis=(0, 1, 2))
        assert result1.shape == ()
        assert result2.shape == ()
        assert result1 == result2

    def test_biweight_scale_constant_data(self):
        """
        Test BiweightScaleBackgroundRMS with constant data.

        Regression test for
        https://github.com/astropy/astropy/pull/16964.
        """
        data = np.full((5, 1, 10), 7.5)
        bkg = BiweightScaleBackgroundRMS(sigma_clip=None)
        result = bkg.calc_background_rms(data, axis=-1)
        assert result.shape == (5, 1)

        data = np.full((5, 1, 4, 10), 1.4)
        bkg = BiweightScaleBackgroundRMS(sigma_clip=None)
        result = bkg.calc_background_rms(data, axis=-1)
        assert result.shape == (5, 1, 4)

        data = np.full((5, 1, 10), 1.4)
        bkg = BiweightScaleBackgroundRMS(sigma_clip=None)
        result1 = bkg.calc_background_rms(data, axis=None)
        result2 = bkg.calc_background_rms(data, axis=(0, 1, 2))
        assert result1.shape == ()
        assert result2.shape == ()
        assert result1 == result2

    @pytest.mark.parametrize('cls', [BiweightLocationBackground,
                                     BiweightScaleBackgroundRMS])
    @pytest.mark.parametrize('m_value', [40.0, 40, np.float64(40.0),
                                         np.array(40.0)],
                             ids=['float', 'int', 'np_float64', 'array_0d'])
    @pytest.mark.parametrize('axis', [None, 0, 1, -1, (0, 2), (0, 1, 2)])
    def test_biweight_scalar_location(self, cls, m_value, axis):
        """
        Test that a scalar ``M`` works for any ``axis`` and gives the
        same result as an ``M`` array with the shape of the result.
        """
        rng = np.random.default_rng(0)
        data = rng.normal(40.0, 3.0, (4, 5, 25))
        shape = () if axis is None else tuple(np.delete(data.shape, axis))

        result = cls(M=m_value, sigma_clip=None)(data, axis=axis)
        expected = cls(M=np.full(shape, 40.0), sigma_clip=None)(data,
                                                                axis=axis)
        assert np.shape(result) == shape
        assert_allclose(result, expected)

        # M changes the result
        default = cls(sigma_clip=None)(data, axis=axis)
        assert np.any(result != default)


class TestBackgroundRMSEstimators:
    """
    Test suite for all background RMS estimator classes.

    Tests common functionality shared by all RMS estimators.
    """

    @pytest.mark.parametrize('rms_class', BACKGROUND_RMS_CLASSES)
    def test_background_rms_with_sigma_clip(self, rms_class, sigma_clip,
                                            test_data, std_value):
        """
        Test RMS calculation with sigma clipping.
        """
        bkgrms = rms_class(sigma_clip=sigma_clip)
        assert_allclose(bkgrms.calc_background_rms(test_data), std_value,
                        atol=0.007)
        assert_allclose(bkgrms(test_data),
                        bkgrms.calc_background_rms(test_data))

    @pytest.mark.parametrize('rms_class', BACKGROUND_RMS_CLASSES)
    def test_background_rms_without_sigma_clip(self, rms_class, test_data,
                                               std_value):
        """
        Test RMS calculation without sigma clipping.
        """
        bkgrms = rms_class(sigma_clip=None)
        assert_allclose(bkgrms.calc_background_rms(test_data), std_value,
                        atol=0.004)
        assert_allclose(bkgrms(test_data),
                        bkgrms.calc_background_rms(test_data))

        # Test with masked array
        mask = np.zeros(test_data.shape, dtype=bool)
        mask[0, 0:10] = True
        data = np.ma.MaskedArray(test_data, mask=mask)
        rms = bkgrms.calc_background_rms(data)
        assert not np.ma.isMaskedArray(rms)
        assert_allclose(rms, std_value, atol=0.004)
        assert_allclose(bkgrms(data), bkgrms.calc_background_rms(data))

    @pytest.mark.parametrize('rms_class', BACKGROUND_RMS_CLASSES)
    def test_axis_parameter(self, rms_class, sigma_clip, test_data):
        """
        Test RMS calculation along specific axes.
        """
        bkgrms = rms_class(sigma_clip=sigma_clip)

        # Test axis=0
        rms_arr = bkgrms.calc_background_rms(test_data, axis=0)
        rmsi = np.array([bkgrms.calc_background_rms(test_data[:, i])
                        for i in range(100)])
        assert_allclose(rms_arr, rmsi)

        # Test axis=1
        rms_arr = bkgrms.calc_background_rms(test_data, axis=1)
        rmsi = []
        for i in range(100):
            rmsi.append(bkgrms.calc_background_rms(test_data[i, :]))
        rmsi = np.array(rmsi)
        assert_allclose(rms_arr, rmsi)

    @pytest.mark.parametrize('rms_class', BACKGROUND_RMS_CLASSES)
    def test_multidimensional_arrays(self, rms_class):
        """
        Test RMS calculation with multidimensional arrays.
        """
        data1 = np.ones((1, 100, 100))
        data2 = np.ones((1, 100 * 100))
        data3 = np.ones((1, 1, 100 * 100))
        data4 = np.ones((1, 1, 1, 100 * 100))

        bkgrms = rms_class(sigma_clip=None)
        val = bkgrms(data1, axis=None)
        assert np.ndim(val) == 0
        val = bkgrms(data1, axis=(1, 2))
        assert val.shape == (1,)
        val = bkgrms(data1, axis=-1)
        assert val.shape == (1, 100)
        val = bkgrms(data2, axis=-1)
        assert val.shape == (1,)
        val = bkgrms(data3, axis=-1)
        assert val.shape == (1, 1)
        val = bkgrms(data4, axis=-1)
        assert val.shape == (1, 1, 1)
        val = bkgrms(data4, axis=(2, 3))
        assert val.shape == (1, 1)
        val = bkgrms(data4, axis=(1, 2, 3))
        assert val.shape == (1,)
        val = bkgrms(data4, axis=(0, 1, 2))
        assert val.shape == (10000,)

    @pytest.mark.parametrize('rms_class', BACKGROUND_RMS_CLASSES)
    @pytest.mark.parametrize('masked_cls', [np.ma.MaskedArray, Masked])
    def test_masked_arrays(self, rms_class, test_data, std_value, masked_cls):
        """
        Test masked array handling with masked parameter.
        """
        bkgrms = rms_class(sigma_clip=None)
        mask = np.zeros(test_data.shape, dtype=bool)
        mask[0, 0:10] = True
        values = test_data.copy()
        values[mask] = 1.0e4
        data = masked_cls(values, mask=mask)

        # Test masked array with masked=True with axis
        rms1 = bkgrms(data, masked=True, axis=1)
        rms2 = bkgrms.calc_background_rms(data, masked=True, axis=1)
        assert np.ma.isMaskedArray(rms1)
        assert_allclose(np.mean(rms1), np.mean(rms2))
        assert_allclose(np.mean(rms1), std_value, atol=0.04)

        # Test masked array with masked=False with axis
        rms3 = bkgrms.calc_background_rms(data, masked=False, axis=1)
        assert not np.ma.isMaskedArray(rms3)
        assert_allclose(nanmean(rms3), std_value, atol=0.04)

        # The masked values of the first row are excluded
        assert_allclose(rms3[0], bkgrms.calc_background_rms(values[0, 10:]))

    @pytest.mark.parametrize('rms_class', BACKGROUND_RMS_CLASSES)
    def test_units(self, rms_class, sigma_clip):
        """
        Test that units are properly propagated.
        """
        data = np.ones((100, 100)) << u.Jy
        bkgrms = rms_class(sigma_clip=sigma_clip)
        rmsval = bkgrms.calc_background_rms(data)
        assert isinstance(rmsval, u.Quantity)

    @pytest.mark.parametrize('rms_class', BACKGROUND_RMS_CLASSES)
    @pytest.mark.parametrize('sigma_clip', [None, SigmaClip(sigma=3.0)])
    @pytest.mark.parametrize('axis', [None, 1])
    def test_astropy_masked(self, rms_class, sigma_clip, axis, test_data):
        """
        Test that an astropy Masked input gives the same result as the
        equivalent MaskedArray input, and that the unit of a masked
        Quantity input is kept.
        """
        mask = np.zeros(test_data.shape, dtype=bool)
        mask[0, 0:10] = True
        data = test_data.copy()
        data[mask] = 1.0e6
        estimator = rms_class(sigma_clip=sigma_clip)
        func = estimator.calc_background_rms
        expected = func(np.ma.MaskedArray(data, mask=mask), axis=axis)
        result = func(Masked(data, mask=mask), axis=axis)
        assert_allclose(result, expected)

        result = func(Masked(data << u.Jy, mask=mask), axis=axis)
        assert result.unit == u.Jy
        assert_allclose(result.value, expected)

    @pytest.mark.parametrize('rms_class', BACKGROUND_RMS_CLASSES)
    def test_repr(self, rms_class):
        """
        Test string representation.
        """
        bkgrms = rms_class()
        assert repr(bkgrms).startswith(f'{bkgrms.__class__.__name__}(')
        header = f'<photutils.background.{bkgrms.__class__.__name__}>\n'
        assert str(bkgrms).startswith(header)

    @pytest.mark.parametrize('rms_class', BACKGROUND_RMS_CLASSES)
    def test_invalid_sigma_clip(self, rms_class):
        """
        Test error handling for invalid sigma_clip parameter.
        """
        match = 'sigma_clip must be an astropy SigmaClip instance or None'
        with pytest.raises(TypeError, match=match):
            rms_class(sigma_clip=3)


class TestInputNotMutated:
    """
    Test that input data is never modified by background estimator
    calls.
    """

    @pytest.mark.parametrize('bkg_class', BACKGROUND_CLASSES)
    def test_background_does_not_mutate_input(self, bkg_class):
        """
        Test that calc_background does not modify a plain ndarray.
        """
        data = np.ones((100, 100))
        data[0:5, 0:5] = 1000.0  # outliers that trigger sigma clipping
        data_orig = data.copy()

        bkg = bkg_class(sigma_clip=SigmaClip(sigma=3.0))
        bkg.calc_background(data)
        assert_equal(data, data_orig)

    @pytest.mark.parametrize('bkg_class', BACKGROUND_CLASSES)
    def test_background_does_not_mutate_input_no_clip(self, bkg_class):
        """
        Test that calc_background does not modify input when sigma
        clipping is disabled.
        """
        data = np.ones((100, 100))
        data[0:5, 0:5] = 1000.0
        data_orig = data.copy()

        bkg = bkg_class(sigma_clip=None)
        bkg.calc_background(data)
        assert_equal(data, data_orig)

    @pytest.mark.parametrize('bkg_class', BACKGROUND_CLASSES)
    def test_background_does_not_mutate_masked_input(self, bkg_class):
        """
        Test that calc_background does not modify a masked array (data
        values or mask).
        """
        data = np.ones((100, 100))
        data[0:5, 0:5] = 1000.0
        mask = np.zeros(data.shape, dtype=bool)
        mask[0:5, 0:5] = True
        data_ma = np.ma.MaskedArray(data.copy(), mask=mask)
        data_values_orig = data_ma.data.copy()
        mask_orig = mask.copy()

        bkg = bkg_class(sigma_clip=None)
        bkg.calc_background(data_ma)
        assert_equal(data_ma.data, data_values_orig)
        assert_equal(data_ma.mask, mask_orig)

    @pytest.mark.parametrize('rms_class', BACKGROUND_RMS_CLASSES)
    def test_background_rms_does_not_mutate_input(self, rms_class):
        """
        Test that calc_background_rms does not modify a plain ndarray.
        """
        data = np.ones((100, 100))
        data[0:5, 0:5] = 1000.0
        data_orig = data.copy()

        bkgrms = rms_class(sigma_clip=SigmaClip(sigma=3.0))
        bkgrms.calc_background_rms(data)
        assert_equal(data, data_orig)

    @pytest.mark.parametrize('rms_class', BACKGROUND_RMS_CLASSES)
    def test_background_rms_does_not_mutate_input_no_clip(self, rms_class):
        """
        Test that calc_background_rms does not modify input when sigma
        clipping is disabled.
        """
        data = np.ones((100, 100))
        data[0:5, 0:5] = 1000.0
        data_orig = data.copy()

        bkgrms = rms_class(sigma_clip=None)
        bkgrms.calc_background_rms(data)
        assert_equal(data, data_orig)

    @pytest.mark.parametrize('rms_class', BACKGROUND_RMS_CLASSES)
    def test_background_rms_does_not_mutate_masked_input(self, rms_class):
        """
        Test that calc_background_rms does not modify a masked array
        (data values or mask).
        """
        data = np.ones((100, 100))
        data[0:5, 0:5] = 1000.0
        mask = np.zeros(data.shape, dtype=bool)
        mask[0:5, 0:5] = True
        data_ma = np.ma.MaskedArray(data.copy(), mask=mask)
        data_values_orig = data_ma.data.copy()
        mask_orig = mask.copy()

        bkgrms = rms_class(sigma_clip=None)
        bkgrms.calc_background_rms(data_ma)
        assert_equal(data_ma.data, data_values_orig)
        assert_equal(data_ma.mask, mask_orig)


class TestFastFlatClip:
    """
    Tests for routing axis=None sigma clipping through astropy's fast
    C implementation.
    """

    @classmethod
    def setup_class(cls):
        rng = np.random.default_rng(0)
        data = rng.normal(10.0, 2.0, (301, 199))
        data[10:20, 10:20] = 200.0  # outliers to clip
        cls.data = data

    @pytest.mark.parametrize('est_class',
                             BACKGROUND_CLASSES + BACKGROUND_RMS_CLASSES)
    @pytest.mark.parametrize('sigma_clip', [
        SigmaClip(sigma=2.5, maxiters=10),
        SigmaClip(sigma_lower=2.0, sigma_upper=4.0, maxiters=None),
        SigmaClip(sigma=3.0, maxiters=5, cenfunc='mean'),
        SigmaClip(sigma=3.0, maxiters=5, stdfunc='mad_std')])
    def test_matches_slow_path(self, est_class, sigma_clip, monkeypatch):
        """
        Test that the rerouted fast clipping gives the same results as
        the previous axis=None code path for all estimator classes.
        """
        estimator = est_class(sigma_clip=sigma_clip)
        result_fast = estimator(self.data)

        monkeypatch.setattr('photutils.background.core._use_fast_flat_clip',
                            lambda _sigma_clip: False)
        result_slow = estimator(self.data)
        assert_allclose(result_fast, result_slow, rtol=1e-12)

    def test_all_clipped_consistent_with_axis(self):
        """
        Test that when sigma clipping rejects all values, the
        axis=None result is consistent with the axis-based result.

        The value itself depends on the astropy version. Older
        versions of astropy's C implementation kept all values in
        this degenerate case (giving 50.0), while newer versions mask
        all values (giving NaN). Both code paths must agree either way.
        """
        data = np.array([0.0, 100.0])
        sigma_clip = SigmaClip(sigma=0.1, maxiters=10)
        bkg = MeanBackground(sigma_clip=sigma_clip)
        # Older astropy versions emit a numpy RuntimeWarning for the NaN
        # bound comparisons in this degenerate case.
        with np.errstate(invalid='ignore'):
            value = bkg.calc_background(data)
            value_axis = bkg.calc_background(data[np.newaxis, :], axis=1)
        assert_allclose(value, value_axis[0])

    def test_unsupported_sigma_clip_uses_slow_path(self):
        """
        Test that a sigma_clip with a callable cenfunc (unsupported by
        the fast C path) still works via the previous code path.
        """
        sigma_clip = SigmaClip(sigma=2.5, maxiters=10,
                               cenfunc=np.nanmedian)
        bkg1 = MeanBackground(sigma_clip=sigma_clip)
        bkg2 = MeanBackground(sigma_clip=SigmaClip(sigma=2.5, maxiters=10))
        assert_allclose(bkg1(self.data), bkg2(self.data), rtol=1e-12)


@pytest.mark.parametrize('estimator_class',
                         BACKGROUND_CLASSES + BACKGROUND_RMS_CLASSES)
def test_sigma_clip_docstring(estimator_class):
    """
    Test that the shared ``sigma_clip`` parameter description is
    inserted into the class docstring with the indentation of the
    parameter section.
    """
    doc = inspect.getdoc(estimator_class)
    assert '<sigma_clip_param>' not in doc
    expected = ('sigma_clip : `~astropy.stats.SigmaClip` or `None`, '
                'optional\n    A `~astropy.stats.SigmaClip` object')
    assert expected in doc
