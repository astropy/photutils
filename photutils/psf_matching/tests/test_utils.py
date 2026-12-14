# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the utils module.
"""

import astropy.units as u
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.fft import fft2

from photutils.psf_matching.tests.conftest import _make_gaussian_psf
from photutils.psf_matching.utils import (_apply_window_to_fourier,
                                          _convert_psf_to_otf, _validate_psf,
                                          _validate_window_array, resize_psf)


class TestValidatePSF:
    def test_valid_psf(self):
        """
        Test that a valid PSF passes validation without error.
        """
        psf = _make_gaussian_psf(5, 1.5)
        _validate_psf(psf, 'psf')  # should not raise

    def test_non_2d(self):
        """
        Test that non-2D array raises ValueError.
        """
        match = 'psf must be a 2D array'
        with pytest.raises(ValueError, match=match):
            _validate_psf(np.ones(5), 'psf')

    def test_even_shape(self):
        """
        Test that even-shaped array raises ValueError.
        """
        psf = np.zeros((4, 4))
        psf[2, 2] = 1.0
        match = 'must have odd dimensions'
        with pytest.raises(ValueError, match=match):
            _validate_psf(psf, 'psf')

    def test_nan_inf_values(self):
        """
        Test that NaN or Inf values raise ValueError.
        """
        psf = np.zeros((25, 25))
        psf[12, 12] = np.nan
        match = 'contains NaN or Inf values'
        with pytest.raises(ValueError, match=match):
            _validate_psf(psf, 'psf')

        psf[12, 12] = np.inf
        with pytest.raises(ValueError, match=match):
            _validate_psf(psf, 'psf')

    def test_zero_psf_raises(self):
        """
        Test that an all-zero PSF raises ValueError (cannot be
        normalized).
        """
        psf = np.zeros((5, 5))
        match = 'must have a nonzero sum'
        with pytest.raises(ValueError, match=match):
            _validate_psf(psf, 'psf')


class TestValidateWindowArray:
    def test_valid_window(self):
        """
        Test that a valid window array passes validation.
        """
        shape = (25, 25)
        window = np.ones(shape)
        _validate_window_array(window, shape)  # should not raise

    def test_not_2d(self):
        """
        Test that non-2D window raises ValueError.
        """
        match = 'window function must return a 2D array'
        with pytest.raises(ValueError, match=match):
            _validate_window_array(np.ones(10), (10,))

    def test_wrong_shape(self):
        """
        Test that wrong-shaped window raises ValueError.
        """
        match = 'window function must return an array with shape'
        with pytest.raises(ValueError, match=match):
            _validate_window_array(np.ones((10, 10)), (25, 25))

    def test_values_below_zero(self):
        """
        Test that window values < 0 raise ValueError.
        """
        arr = np.ones((10, 10))
        arr[0, 0] = -0.1
        match = 'window function values must be in the range'
        with pytest.raises(ValueError, match=match):
            _validate_window_array(arr, (10, 10))

    def test_values_above_one(self):
        """
        Test that window values > 1 raise ValueError.
        """
        arr = np.ones((10, 10))
        arr[0, 0] = 1.5
        match = 'window function values must be in the range'
        with pytest.raises(ValueError, match=match):
            _validate_window_array(arr, (10, 10))


class TestConvertPsfToOtf:
    def test_zero_psf(self):
        """
        Test that an all-zero PSF returns an all-zero OTF.
        """
        psf = np.zeros((3, 3))
        otf = _convert_psf_to_otf(psf, (5, 5))
        assert_allclose(otf, 0.0)

    def test_invalid_psf(self):
        match = 'psf must be a 2D array'
        with pytest.raises(ValueError, match=match):
            _convert_psf_to_otf(np.ones(5), (5, 5))

        match = 'psf must have odd dimensions'
        with pytest.raises(ValueError, match=match):
            _convert_psf_to_otf(np.ones((6, 6)), (11, 11))

    def test_output_shape(self):
        """
        Test that the output OTF has the requested shape.
        """
        psf = np.array([[0, -1, 0],
                        [-1, 4, -1],
                        [0, -1, 0]])
        otf = _convert_psf_to_otf(psf, (25, 25))
        assert otf.shape == (25, 25)

    def test_delta_function(self):
        """
        Test that a delta function produces a flat OTF.
        """
        # A single-pixel PSF at the center of a 1x1 array
        psf = np.array([[1.0]])
        otf = _convert_psf_to_otf(psf, (5, 5))
        assert_allclose(np.abs(otf), 1.0)

    def test_power_spectrum_shift_invariant(self):
        """
        Test that |OTF|^2 is the same regardless of PSF centering.

        The power spectrum should be independent of the input kernel
        position because the circular shift only affects the phase.
        """
        laplacian = np.array([[0, -1, 0],
                              [-1, 4, -1],
                              [0, -1, 0]])
        shape = (25, 25)

        otf = _convert_psf_to_otf(laplacian, shape)
        power = np.abs(otf) ** 2

        # Compare to a naive approach (no circular shift)
        padded = np.zeros(shape)
        padded[:3, :3] = laplacian
        otf_naive = fft2(padded)
        power_naive = np.abs(otf_naive) ** 2

        assert_allclose(power, power_naive)

    def test_psf_larger_than_shape(self):
        """
        Test that a PSF larger than the target shape raises ValueError.
        """
        psf = np.ones((7, 7))
        match = 'PSF shape.*is larger than the target shape'
        with pytest.raises(ValueError, match=match):
            _convert_psf_to_otf(psf, (5, 5))

    def test_laplacian_dc_is_zero(self):
        """
        Test that the Laplacian OTF has zero power at DC.

        The Laplacian sums to zero, so its DC component should be zero.
        """
        laplacian = np.array([[0, -1, 0],
                              [-1, 4, -1],
                              [0, -1, 0]])
        otf = _convert_psf_to_otf(laplacian, (25, 25))
        assert_allclose(otf[0, 0], 0.0, atol=1e-15)

    def test_normalized_psf_dc_component(self):
        """
        Test that a normalized PSF has DC component equal to 1.0.

        For a normalized PSF (sum = 1), the DC component of the OTF
        should be 1.0.
        """
        psf = _make_gaussian_psf(5, 1.5)
        otf = _convert_psf_to_otf(psf, (25, 25))
        assert_allclose(otf[0, 0], 1.0, rtol=1e-10)

    def test_non_square_shapes(self):
        """
        Test with nonsquare PSF and output shapes.
        """
        # 3x5 PSF to 11x21 output
        psf = np.zeros((3, 5))
        psf[1, 2] = 1.0  # center at (1, 2)
        otf = _convert_psf_to_otf(psf, (11, 21))
        assert otf.shape == (11, 21)
        assert_allclose(np.abs(otf), 1.0, rtol=1e-10)

    def test_no_padding_needed(self):
        """
        Test when PSF size equals output size (no padding).
        """
        psf = _make_gaussian_psf(7, 1.5)
        otf = _convert_psf_to_otf(psf, (7, 7))
        assert otf.shape == (7, 7)
        assert_allclose(otf[0, 0], 1.0, rtol=1e-10)

    def test_symmetric_psf_real_otf(self):
        """
        Test that a symmetric PSF produces a nearly real OTF.

        A centered, symmetric PSF should produce an OTF with negligible
        imaginary components.
        """
        psf = _make_gaussian_psf(7, 2.0)
        otf = _convert_psf_to_otf(psf, (25, 25))
        # Imaginary components should be negligible
        assert np.max(np.abs(otf.imag)) < 1e-10

    def test_larger_psf_sizes(self):
        """
        Test with various PSF sizes to ensure centering works correctly.
        """
        for psf_size in [5, 7, 9]:
            psf = _make_gaussian_psf(psf_size, psf_size / 4.0)
            otf = _convert_psf_to_otf(psf, (25, 25))
            # Normalized PSF should have DC component of 1.0
            assert_allclose(otf[0, 0], 1.0, rtol=1e-10)
            # OTF should be nearly real for symmetric PSF
            assert np.max(np.abs(otf.imag)) < 1e-10


class TestResizePSF:
    def test_resize(self):
        """
        Test that resizing returns an odd-shaped output.

        For a (5, 5) input with ratio=2.0, the output grid spans the 4
        input pixels between the outermost pixel centers in 8 steps,
        which gives (9, 9).
        """
        psf = _make_gaussian_psf(5, 1.5)
        result = resize_psf(psf, 0.1, 0.05)
        assert result.shape == (9, 9)
        assert_allclose(result.sum(), psf.sum())

    def test_resize_odd_output(self):
        """
        Test that resizing to a naturally odd output shape is unchanged.
        """
        psf = _make_gaussian_psf(5, 1.5)
        result = resize_psf(psf, 0.1, 0.1)  # ratio=1.0 -> 5x5 (odd)
        assert result.shape == (5, 5)

    def test_resize_always_odd(self):
        """
        Test that the output is always odd across a range of ratios.
        """
        psf = _make_gaussian_psf(5, 1.5)
        for scale_out in [0.04, 0.05, 0.06, 0.07, 0.08]:
            result = resize_psf(psf, 0.1, scale_out)
            assert result.shape[0] % 2 == 1
            assert result.shape[1] % 2 == 1

    @pytest.mark.parametrize(('size', 'std', 'scale_in', 'scale_out'),
                             [(101, 4.0, 0.25, 1.0),
                              (101, 4.0, 0.25, 0.5),
                              (51, 3.0, 0.5, 0.25),
                              (51, 3.0, 1.0, 0.6),
                              (201, 10.0, 0.1, 0.3),
                              (41, 3.0, 0.3, 0.2)])
    def test_pixel_scale(self, size, std, scale_in, scale_out):
        """
        Test that the output has exactly the requested pixel scale.

        A well-sampled Gaussian that is resized must match the same
        Gaussian evaluated on a grid with the output pixel scale.
        """
        psf = _make_gaussian_psf(size, std)
        result = resize_psf(psf, scale_in, scale_out)

        n_out = result.shape[0]
        offsets = (np.arange(n_out) - n_out // 2) * scale_out / scale_in
        assert np.abs(offsets).max() <= size // 2
        profile = np.exp(-offsets**2 / (2 * std**2))
        expected = np.outer(profile, profile)
        expected /= expected.sum()
        assert_allclose(result, expected, atol=1e-3 * expected.max())

        # The second moment gives the width in output pixels
        xx = np.arange(n_out) - n_out // 2
        marginal = result.sum(axis=0)
        sigma = np.sqrt(np.sum(marginal * xx**2) / marginal.sum())
        assert_allclose(sigma, std * scale_in / scale_out, rtol=1e-3)

    def test_same_scale(self):
        """
        Test that resizing to the same pixel scale returns the input.
        """
        psf = _make_gaussian_psf(11, 2.0)
        result = resize_psf(psf, 0.1, 0.1)
        assert_allclose(result, psf, rtol=1e-12, atol=1e-15)

    def test_integer_downsample(self):
        """
        Test that an integer change of the pixel scale samples the
        input at every nth pixel from its center.
        """
        psf = _make_gaussian_psf(101, 6.0)
        result = resize_psf(psf, 0.25, 1.0)
        assert result.shape == (25, 25)
        expected = psf[2::4, 2::4]
        expected = expected / expected.sum() * psf.sum()
        assert_allclose(result, expected, rtol=1e-10, atol=1e-15)

    def test_within_input(self):
        """
        Test that the output grid ends at the outermost pixel centers
        of the input, so that no output value is extrapolated or
        padded.
        """
        psf = np.ones((25, 25))
        result = resize_psf(psf, 1.0, 0.25)
        # The input pixel centers span -12 to 12 pixels from the
        # center, which is 96 steps of the output pixel scale
        assert result.shape == (97, 97)
        assert_allclose(result, psf.sum() / 97**2, rtol=1e-10)

        # A round-trip returns the input shape
        result2 = resize_psf(result, 0.25, 1.0)
        assert result2.shape == psf.shape

    @pytest.mark.parametrize(('size', 'scale_out', 'n_out'),
                             [(25, 0.3, 81), (25, 3.0, 9), (25, 13.0, 1),
                              (11, 0.7, 15), (1, 0.5, 1), (1, 2.0, 1)])
    def test_output_size(self, size, scale_out, n_out):
        """
        Test the output size for pixel scale ratios that are not
        integers and for sizes that reduce to a single pixel.
        """
        psf = _make_gaussian_psf(size, max(size / 8, 1.0))
        result = resize_psf(psf, 1.0, scale_out)
        assert result.shape == (n_out, n_out)
        assert_allclose(result.sum(), psf.sum())

    @pytest.mark.parametrize('order', [0, 1, 2, 3, 4, 5])
    @pytest.mark.parametrize('scale_out',
                             [0.03, 0.05, 0.07, 0.1, 0.13, 0.2, 0.31])
    def test_centered(self, order, scale_out):
        """
        Test that the output is symmetric about the central output
        pixel for every spline order.
        """
        psf = _make_gaussian_psf(31, 2.5)
        result = resize_psf(psf, 0.1, scale_out, order=order)
        assert_allclose(result, result[::-1, ::-1], rtol=1e-10,
                        atol=1e-15)
        assert_allclose(result, result.T, rtol=1e-10, atol=1e-15)

        # The peak is unique only for the interpolating orders.
        # Nearest-neighbor interpolation can repeat the central value.
        center = result.shape[0] // 2
        assert result[center, center] == result.max()
        if order > 0:
            idx = np.unravel_index(np.argmax(result), result.shape)
            assert idx == (center, center)

    @pytest.mark.parametrize(('size', 'scale_in', 'scale_out', 'n_out'),
                             [(11, 0.022, 0.01, 23),
                              (51, 0.022, 0.025, 45),
                              (11, 0.022, 0.055, 5),
                              (51, 0.022, 0.55, 3)])
    def test_whole_number_size(self, size, scale_in, scale_out, n_out):
        """
        Test that roundoff in a half size that is a whole number does
        not remove pixels from the output.
        """
        psf = _make_gaussian_psf(size, size / 8)
        result = resize_psf(psf, scale_in, scale_out)
        assert result.shape == (n_out, n_out)

    def test_quantity_pixel_scales(self):
        """
        Test pixel scales that are quantities with different units.
        """
        psf = _make_gaussian_psf(11, 2.0)
        expected = resize_psf(psf, 0.1, 0.05)
        result = resize_psf(psf, 0.1 * u.arcsec, 50 * u.mas)
        assert isinstance(result, np.ndarray)
        assert_allclose(result, expected, rtol=1e-12, atol=1e-15)

        with pytest.raises(TypeError):
            resize_psf(psf, 0.1 * u.arcsec, 0.05 * u.pix)

    def test_zero_sum_output(self):
        """
        Test that a resized PSF with a zero sum raises ValueError.
        """
        psf = np.zeros((5, 5))
        psf[0, 0] = 1.0
        match = 'resized PSF has a zero sum'
        with pytest.raises(ValueError, match=match):
            resize_psf(psf, 1.0, 3.0, order=1)

    @pytest.mark.parametrize(('order', 'error', 'match'), [
        (-1, ValueError, r'order must be an integer in the range \[0, 5\]'),
        (6, ValueError, r'order must be an integer in the range \[0, 5\]'),
        (1.5, TypeError, 'order must be an integer'),
        (3.0, TypeError, 'order must be an integer'),
        (True, TypeError, 'order must be an integer'),
        ('3', TypeError, 'order must be an integer'),
        (None, TypeError, 'order must be an integer'),
    ])
    def test_invalid_order(self, order, error, match):
        """
        Test that an order that is not an integer from 0 to 5 raises an
        error.
        """
        psf = _make_gaussian_psf(11, 2.0)
        with pytest.raises(error, match=match):
            resize_psf(psf, 0.1, 0.05, order=order)

    def test_rectangular(self):
        """
        Test a PSF with different sizes along the two axes.
        """
        yy, xx = np.mgrid[-10:11, -20:21]
        psf = np.exp(-(xx**2 + yy**2) / (2 * 3.0**2))
        psf /= psf.sum()
        result = resize_psf(psf, 1.0, 0.5)
        assert result.shape == (41, 81)
        yy, xx = np.mgrid[-20:21, -40:41] / 2
        expected = np.exp(-(xx**2 + yy**2) / (2 * 3.0**2))
        expected /= expected.sum()
        assert_allclose(result, expected, atol=1e-3 * expected.max())

    def test_non_2d(self):
        """
        Test that non-2D PSF raises ValueError.
        """
        match = 'psf must be a 2D array'
        with pytest.raises(ValueError, match=match):
            resize_psf(np.ones(5), 0.1, 0.05)

    def test_even_shape(self):
        """
        Test that even-shaped PSF raises ValueError.
        """
        psf = np.zeros((4, 4))
        psf[2, 2] = 1.0
        match = 'must have odd dimensions'
        with pytest.raises(ValueError, match=match):
            resize_psf(psf, 0.1, 0.05)

    def test_non_positive_input_scale(self):
        """
        Test that negative input_pixel_scale raises ValueError.
        """
        psf = _make_gaussian_psf(5, 1.5)
        match = 'must be positive'
        with pytest.raises(ValueError, match=match):
            resize_psf(psf, -0.1, 0.05)

    def test_non_positive_output_scale(self):
        """
        Test that negative output_pixel_scale raises ValueError.
        """
        psf = _make_gaussian_psf(5, 1.5)
        match = 'must be positive'
        with pytest.raises(ValueError, match=match):
            resize_psf(psf, 0.1, -0.05)

    def test_zero_scale(self):
        """
        Test that zero input_pixel_scale raises ValueError.
        """
        psf = _make_gaussian_psf(5, 1.5)
        match = 'must be positive'
        with pytest.raises(ValueError, match=match):
            resize_psf(psf, 0.0, 0.05)


class TestApplyWindowToFourier:
    def test_basic(self):
        """
        Test that _apply_window_to_fourier applies a window to a
        Fourier array.
        """
        shape = (11, 11)
        fourier_array = np.ones(shape, dtype=complex)

        def uniform_window(shape):
            return np.ones(shape)

        result = _apply_window_to_fourier(fourier_array, uniform_window,
                                          shape)
        assert result.shape == shape
        assert np.allclose(result, fourier_array)

    def test_zero_window(self):
        """
        Test that a zero window zeros out the Fourier array.
        """
        shape = (11, 11)
        fourier_array = np.ones(shape, dtype=complex)

        def zero_window(shape):
            return np.zeros(shape)

        result = _apply_window_to_fourier(fourier_array, zero_window, shape)
        assert np.allclose(result, 0.0)

    def test_invalid_window_raises(self):
        """
        Test that an invalid window function raises ValueError.
        """
        shape = (11, 11)
        fourier_array = np.ones(shape, dtype=complex)

        def bad_window(shape):  # noqa: ARG001
            return np.ones((5, 5))  # wrong shape

        match = 'window function must return an array with shape'
        with pytest.raises(ValueError, match=match):
            _apply_window_to_fourier(fourier_array, bad_window, shape)
