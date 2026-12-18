# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the validation module.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.stats import SigmaClip
from astropy.utils.exceptions import AstropyUserWarning
from astropy.utils.masked import Masked
from numpy.testing import assert_equal

from photutils.utils._parameters import SigmaClipSentinelDefault
from photutils.utils._validation import (as_pair, mask_nonfinite,
                                         validate_array, validate_bool,
                                         validate_callable, validate_choice,
                                         validate_int, validate_number,
                                         validate_origin, validate_plain_array,
                                         validate_real, validate_sigma_clip,
                                         validate_table_columns)
from photutils.utils.exceptions import PhotutilsDeprecationWarning


class TestAsPairBasic:
    """
    Tests for as_pair scalar/tuple broadcasting and basic validation.
    """

    def test_scalar_broadcast(self):
        assert_equal(as_pair('pair', 4), (4, 4))

    def test_tuple_passthrough(self):
        assert_equal(as_pair('pair', (3, 4)), (3, 4))

    def test_scalar_zero(self):
        assert_equal(as_pair('pair', 0), (0, 0))

    def test_too_many_elements(self):
        match = 'must have 1 or 2 elements'
        with pytest.raises(ValueError, match=match):
            as_pair('pair', (1, 2, 3))

    def test_2d_input(self):
        match = 'must be 1D'
        with pytest.raises(ValueError, match=match):
            as_pair('pair', np.array([[1, 2]]))

    @pytest.mark.parametrize('value', [
        1.5, 2.0, (3, 4.0), (1, np.nan), (1, np.inf), 3 + 0j, '3', None,
        True, np.True_, (True, True), (3, True), [3, np.False_],
        2**64, 3 * u.pix, np.ma.array([3, 4], mask=[True, False])],
        ids=repr)
    def test_non_integer(self, value):
        match = 'pair must be an integer or a pair of integers'
        with pytest.raises(TypeError, match=match):
            as_pair('pair', value)

    def test_unsigned_integer_dtype(self):
        result = as_pair('p', np.array([3, 4], dtype=np.uint8))
        assert_equal(result, (3, 4))

        # The result is int64, so it cannot overflow in later arithmetic
        result = as_pair('p', np.uint8(200))
        assert result.dtype == np.int64
        assert_equal(result * 2, (400, 400))

    def test_uint64_too_large(self):
        match = 'pair is too large'
        with pytest.raises(ValueError, match=match):
            as_pair('pair', np.uint64(2**63))


class TestAsPairCheckOdd:
    """
    Tests for the check_odd parameter.
    """

    def test_odd_tuple(self):
        assert_equal(as_pair('pair', (3, 5), check_odd=True), (3, 5))

    def test_odd_scalar(self):
        assert_equal(as_pair('pair', 3, check_odd=True), (3, 3))

    @pytest.mark.parametrize('value', [(3, 4), 4])
    def test_even_raises(self, value):
        match = 'must have an odd value for both axes'
        with pytest.raises(ValueError, match=match):
            as_pair('pair', value, check_odd=True)


class TestAsPairMinimum:
    """
    Tests for minimum validation.
    """

    def test_minimum_zero(self):
        result = as_pair('pair', 0, minimum=0)
        assert_equal(result, (0, 0))

    @pytest.mark.parametrize('value', [0, -1, (3, 0)])
    def test_minimum_violation(self, value):
        match = r'pair must be >= 1, got'
        with pytest.raises(ValueError, match=match):
            as_pair('pair', value, minimum=1)

    def test_no_minimum(self):
        assert_equal(as_pair('pair', -5), (-5, -5))


class TestAsPairUpperBound:
    """
    Tests for upper_bound validation and clamping.
    """

    def test_upper_bound_clipping(self):
        result = as_pair('pair', (10, 20), upper_bound=(5, 15))
        assert_equal(result, (5, 15))

    def test_upper_bound_no_clipping(self):
        result = as_pair('pair', (3, 4), upper_bound=(10, 10))
        assert_equal(result, (3, 4))

    def test_upper_bound_below_minimum(self):
        match = 'pair must be >= 3'
        with (pytest.warns(AstropyUserWarning, match='clamped'),
              pytest.raises(ValueError, match=match)):
            as_pair('pair', 5, minimum=3, upper_bound=(2, 2),
                    check_odd=True)

    def test_upper_bound_zero_check_odd(self):
        match = 'pair must have an odd value for both axes'
        with (pytest.warns(AstropyUserWarning, match='clamped'),
              pytest.raises(ValueError, match=match)):
            as_pair('pair', 9, upper_bound=(0, 0), check_odd=True)

    def test_upper_bound_wrong_length(self):
        match = 'upper_bound must contain only 2 elements'
        with pytest.raises(ValueError, match=match):
            as_pair('pair', (3, 4), upper_bound=(5,))

    def test_upper_bound_check_odd(self):
        match = "'pair' was clamped to the upper bound and reduced to"
        with pytest.warns(AstropyUserWarning, match=match):
            result = as_pair('pair', 5, upper_bound=(4, 4), check_odd=True)
        assert_equal(result, (3, 3))

        # Only one axis is clamped to an even value
        with pytest.warns(AstropyUserWarning, match=match):
            result = as_pair('pair', (5, 3), upper_bound=(4, 10),
                             check_odd=True)
        assert_equal(result, (3, 3))

    def test_upper_bound_check_odd_odd_bound(self):
        # Clamping to an odd bound also warns
        match = r"'pair' was clamped to the upper bound \(5, 5\)$"
        with pytest.warns(AstropyUserWarning, match=match):
            result = as_pair('pair', 7, upper_bound=(5, 5), check_odd=True)
        assert_equal(result, (5, 5))

        # Only one axis is clamped
        match = r"'pair' was clamped to the upper bound \(5, 3\)$"
        with pytest.warns(AstropyUserWarning, match=match):
            result = as_pair('pair', (7, 3), upper_bound=(5, 9),
                             check_odd=True)
        assert_equal(result, (5, 3))

    def test_upper_bound_check_odd_no_warning(self):
        # A value within the upper bound does not warn
        result = as_pair('pair', (5, 3), upper_bound=(5, 4), check_odd=True)
        assert_equal(result, (5, 3))


class TestValidateTableColumns:
    """
    Tests for the ``validate_table_columns`` helper function.
    """

    def test_str_column(self):
        result = validate_table_columns('a', ['a', 'b', 'c'])
        assert result == ['a']

    def test_list_column(self):
        result = validate_table_columns(['a', 'c'], ['a', 'b', 'c'])
        assert result == ['a', 'c']

    def test_tuple_column(self):
        result = validate_table_columns(('a', 'c'), ['a', 'b', 'c'])
        assert result == ['a', 'c']

    def test_invalid_column(self):
        match = "Invalid column name\\(s\\): \\['invalid'\\]"
        with pytest.raises(ValueError, match=match):
            validate_table_columns(['a', 'invalid'], ['a', 'b', 'c'])

    def test_deprecated_column_allowed(self):
        result = validate_table_columns(
            'old_name', ['new_name'], deprecated_names=['old_name'])
        assert result == ['old_name']

    def test_deprecated_column_not_allowed_without_map(self):
        match = "Invalid column name\\(s\\): \\['old_name'\\]"
        with pytest.raises(ValueError, match=match):
            validate_table_columns('old_name', ['new_name'])

    def test_error_message_lists_allowed_columns(self):
        match = "The allowed column names are: \\['a', 'b', 'c'\\]"
        with pytest.raises(ValueError, match=match):
            validate_table_columns(['invalid'], ['c', 'a', 'b'])


class TestValidateInt:
    """
    Tests for the ``validate_int`` helper function.
    """

    @pytest.mark.parametrize('value', [1, 5, np.int64(2), np.uint8(3)])
    def test_valid(self, value):
        result = validate_int(value, 'n')
        assert result == value
        assert type(result) is int

    def test_zero_allowed(self):
        assert validate_int(0, 'n', minimum=0) == 0

    @pytest.mark.parametrize('value', [True, False, np.True_, 2.0, 2.5,
                                       np.float64(2.0), np.nan, np.inf,
                                       '2', None, np.array(2), [2],
                                       2 * u.pix], ids=repr)
    def test_wrong_type(self, value):
        match = 'n must be an integer, got'
        with pytest.raises(TypeError, match=match):
            validate_int(value, 'n')

    @pytest.mark.parametrize('value', [0, -1, np.int64(-5)])
    def test_not_positive(self, value):
        match = 'n must be a positive integer, got'
        with pytest.raises(ValueError, match=match):
            validate_int(value, 'n')

    def test_negative_minimum_zero(self):
        match = 'n must be a nonnegative integer, got -1'
        with pytest.raises(ValueError, match=match):
            validate_int(-1, 'n', minimum=0)

    def test_minimum(self):
        assert validate_int(3, 'n', minimum=3) == 3
        match = 'n must be an integer >= 3, got 2'
        with pytest.raises(ValueError, match=match):
            validate_int(2, 'n', minimum=3)

    def test_maximum(self):
        assert validate_int(5, 'n', maximum=5) == 5
        match = r'n must be an integer in the range \[1, 5\], got 6'
        with pytest.raises(ValueError, match=match):
            validate_int(6, 'n', maximum=5)

    @pytest.mark.parametrize('value', [-1, 6])
    def test_minimum_and_maximum(self, value):
        assert validate_int(0, 'n', minimum=0, maximum=5) == 0
        match = rf'n must be an integer in the range \[0, 5\], got {value}'
        with pytest.raises(ValueError, match=match):
            validate_int(value, 'n', minimum=0, maximum=5)


class TestValidateNumber:
    """
    Tests for the ``validate_number`` helper function.
    """

    @pytest.mark.parametrize('value', [2, 2.5, np.float32(0.5),
                                       np.int64(3), np.array(1.5), 1e-300])
    def test_valid(self, value):
        result = validate_number(value, 'x')
        assert result == float(value)
        assert type(result) is float

    def test_zero_allowed(self):
        assert validate_number(0, 'x', allow_zero=True) == 0.0

    def test_inf_allowed(self):
        assert validate_number(np.inf, 'x', finite=False) == np.inf

    @pytest.mark.parametrize('value', [True, np.True_, '2', None, 1 + 2j,
                                       [2.0], np.array([2.0]), 2.0 * u.pix,
                                       2.0 * u.dimensionless_unscaled])
    def test_wrong_type(self, value):
        match = 'x must be a real number, got'
        with pytest.raises(TypeError, match=match):
            validate_number(value, 'x')

    @pytest.mark.parametrize('value', [0, 0.0, -1, -np.inf, np.nan, np.inf])
    def test_not_positive_finite(self, value):
        match = 'x must be a finite positive number, got'
        with pytest.raises(ValueError, match=match):
            validate_number(value, 'x')

    @pytest.mark.parametrize('value', [0, -1.0, np.nan])
    def test_not_positive_infinite_allowed(self, value):
        match = 'x must be a positive number, got'
        with pytest.raises(ValueError, match=match):
            validate_number(value, 'x', finite=False)

    @pytest.mark.parametrize('value', [-1.0, np.nan])
    def test_negative_allow_zero(self, value):
        match = 'x must be a finite nonnegative number, got'
        with pytest.raises(ValueError, match=match):
            validate_number(value, 'x', allow_zero=True)

    @pytest.mark.parametrize('value', [0.5, 1, np.float32(1.0)])
    def test_maximum(self, value):
        assert validate_number(value, 'x', maximum=1) == value

    @pytest.mark.parametrize('value', [0, 1.5, np.inf, np.nan, -1])
    def test_maximum_invalid(self, value):
        match = r'x must be a number in the range \(0, 1\], got'
        with pytest.raises(ValueError, match=match):
            validate_number(value, 'x', maximum=1)

    def test_maximum_allow_zero(self):
        assert validate_number(0, 'x', allow_zero=True,
                               maximum=1) == 0

        match = r'x must be a number in the range \[0, 1\], got'
        with pytest.raises(ValueError, match=match):
            validate_number(2, 'x', allow_zero=True, maximum=1)

    @pytest.mark.parametrize('value', [100, 150])
    def test_maximum_exclusive(self, value):
        assert validate_number(99.9, 'x', maximum=100,
                               allow_maximum=False) == 99.9

        match = r'x must be a number in the range \(0, 100\), got'
        with pytest.raises(ValueError, match=match):
            validate_number(value, 'x', maximum=100,
                            allow_maximum=False)

    @pytest.mark.parametrize('value', [True, '0.5'])
    def test_maximum_type(self, value):
        match = 'x must be a real number, got'
        with pytest.raises(TypeError, match=match):
            validate_number(value, 'x', maximum=1)


class TestValidateOrigin:
    """
    Tests for the ``validate_origin`` helper function.
    """

    @pytest.mark.parametrize('origin', [
        (0, 0), (3, -4), [1.5, 2.25], np.array([10, 20], dtype=np.uint8),
        np.array([1.0, 2.0], dtype=np.float32)])
    def test_valid(self, origin):
        result = validate_origin(origin)
        assert result.dtype == float
        assert_equal(result, np.asarray(origin, dtype=float))

    @pytest.mark.parametrize('origin', [
        (1, 2) * u.pix, ('1', '2'), (1 + 1j, 2), (True, False), (True, 2),
        [1.0, np.True_], np.array([True, False]), None,
        np.ma.array([1.0, 2.0], mask=[True, False])])
    def test_invalid_type(self, origin):
        match = 'origin must contain real numbers, got'
        with pytest.raises(TypeError, match=match):
            validate_origin(origin)

    def test_name(self):
        match = 'xyorigin must contain exactly two values, got'
        with pytest.raises(ValueError, match=match):
            validate_origin((1, 2, 3), name='xyorigin')

    @pytest.mark.parametrize('origin', [5, (1,), (1, 2, 3), np.ones((2, 2))])
    def test_invalid_shape(self, origin):
        match = 'origin must contain exactly two values, got'
        with pytest.raises(ValueError, match=match):
            validate_origin(origin)

    @pytest.mark.parametrize('origin', [(np.nan, 0), (0, np.inf)])
    def test_nonfinite(self, origin):
        match = 'origin must contain only finite values, got'
        with pytest.raises(ValueError, match=match):
            validate_origin(origin)


class TestValidateBool:
    """
    Tests for the ``validate_bool`` helper function.
    """

    @pytest.mark.parametrize('value', [True, False, np.True_, np.False_])
    def test_valid(self, value):
        result = validate_bool(value, 'flag')
        assert result == value
        assert type(result) is bool

    @pytest.mark.parametrize('value', [0, 1, 'True', None, np.ones((), bool),
                                       [True]])
    def test_invalid(self, value):
        match = 'flag must be a boolean, got'
        with pytest.raises(TypeError, match=match):
            validate_bool(value, 'flag')


class TestValidateArray:
    """
    Tests for the ``validate_array`` helper function.
    """

    def test_none(self):
        assert validate_array(None, 'error', shape=(3, 3)) is None

    def test_valid(self):
        result = validate_array([[1, 2], [3, 4]], 'data')
        assert isinstance(result, np.ndarray)
        assert result.shape == (2, 2)

    def test_subclass_preserved(self):
        data = np.ma.MaskedArray(np.ones((3, 3)))
        result = validate_array(data, 'data', shape=(3, 3))
        assert isinstance(result, np.ma.MaskedArray)

    def test_ndim(self):
        result = validate_array(np.arange(3), 'xpos', ndim=1)
        assert result.ndim == 1

        match = 'xpos must be a 1D array'
        with pytest.raises(ValueError, match=match):
            validate_array(np.ones((2, 2)), 'xpos', ndim=1)

    @pytest.mark.parametrize('value', [np.ones(3), np.ones((2, 2, 2)), 1.0])
    def test_not_2d(self, value):
        match = 'error must be a 2D array'
        with pytest.raises(ValueError, match=match):
            validate_array(value, 'error')

    def test_shape(self):
        match = 'error must have the same shape as data'
        with pytest.raises(ValueError, match=match):
            validate_array(np.ones((2, 3)), 'error', shape=(3, 2))

    def test_shape_list(self):
        result = validate_array(np.ones((2, 3)), 'error', shape=[2, 3])
        assert result.shape == (2, 3)

    def test_ref_name(self):
        match = 'mask must have the same shape as segmentation_image'
        with pytest.raises(ValueError, match=match):
            validate_array(np.ones((2, 3)), 'mask', shape=(3, 2),
                           ref_name='segmentation_image')

    @pytest.mark.parametrize('value', [np.ones(3), np.ones((2, 2, 2))])
    def test_ndim_none(self, value):
        result = validate_array(value, 'y', ndim=None, shape=value.shape)
        assert result.shape == value.shape

        match = 'y must have the same shape as x'
        with pytest.raises(ValueError, match=match):
            validate_array(value, 'y', ndim=None, shape=(4,), ref_name='x')


class TestValidateSigmaClip:
    """
    Tests for the ``validate_sigma_clip`` helper function.
    """

    def test_sentinel(self):
        sentinel = SigmaClipSentinelDefault(sigma=2.5, maxiters=4)
        result = validate_sigma_clip(sentinel)
        assert isinstance(result, SigmaClip)
        assert result.sigma == 2.5
        assert result.maxiters == 4

    def test_sentinel_new_instance(self):
        sentinel = SigmaClipSentinelDefault()
        assert validate_sigma_clip(sentinel) is not validate_sigma_clip(
            sentinel)

    def test_none(self):
        assert validate_sigma_clip(None) is None

    def test_sigmaclip(self):
        sigma_clip = SigmaClip(sigma=2.0)
        assert validate_sigma_clip(sigma_clip) is sigma_clip

    @pytest.mark.parametrize('value', [3.0, 'sigma', np.mean])
    def test_invalid(self, value):
        match = 'sigma_clip must be an astropy SigmaClip instance or None'
        with pytest.raises(TypeError, match=match):
            validate_sigma_clip(value)

    def test_warn_callable(self):
        match = ('sigma_clip must be an astropy SigmaClip instance or '
                 'None, got .* A callable that is not a SigmaClip instance '
                 'is deprecated and will raise a TypeError in version 4.0')
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            result = validate_sigma_clip(np.mean, warn_callable=True,
                                         stacklevel=1)
        assert result is np.mean
        assert record[0].filename.endswith('_validation.py')

    @pytest.mark.parametrize('value', [3.0, 'sigma'])
    def test_warn_callable_not_callable(self, value):
        match = 'sigma_clip must be an astropy SigmaClip instance or None'
        with pytest.raises(TypeError, match=match):
            validate_sigma_clip(value, warn_callable=True)

    def test_warn_callable_sigmaclip(self, recwarn):
        sigma_clip = SigmaClip(sigma=2.0)
        result = validate_sigma_clip(sigma_clip, warn_callable=True)
        assert result is sigma_clip
        assert len(recwarn) == 0


class TestValidateChoice:
    """
    Tests for the ``validate_choice`` helper function.
    """

    @pytest.mark.parametrize('value', ['a', 'b', None])
    def test_valid(self, value):
        assert validate_choice(value, 'x', ('a', 'b', None)) is value

    def test_numpy_int(self):
        assert validate_choice(np.int64(4), 'x', (4, 8)) == 4

    def test_invalid_three(self):
        match = "x must be 'a', 'b', or None, got 'c'"
        with pytest.raises(ValueError, match=match):
            validate_choice('c', 'x', ('a', 'b', None))

    def test_invalid_two(self):
        match = 'x must be 4 or 8, got 6'
        with pytest.raises(ValueError, match=match):
            validate_choice(6, 'x', (4, 8))

    def test_invalid_one(self):
        match = "x must be 'a', got 'c'"
        with pytest.raises(ValueError, match=match):
            validate_choice('c', 'x', ('a',))

    @pytest.mark.parametrize('value', [True, np.True_, np.array([1]),
                                       np.array(1)])
    def test_bool_array(self, value):
        match = 'x must be 1 or 2, got'
        with pytest.raises(ValueError, match=match):
            validate_choice(value, 'x', (1, 2))


class TestValidateCallable:
    """
    Tests for the ``validate_callable`` helper function.
    """

    def test_valid(self):
        assert validate_callable(np.mean, 'func') is np.mean

    def test_none(self):
        assert validate_callable(None, 'func', allow_none=True) is None

        match = 'func must be a callable, got None'
        with pytest.raises(TypeError, match=match):
            validate_callable(None, 'func')

    def test_invalid(self):
        match = 'func must be a callable or None, got 3'
        with pytest.raises(TypeError, match=match):
            validate_callable(3, 'func', allow_none=True)


class TestMaskNonfinite:
    """
    Tests for the ``mask_nonfinite`` helper function.
    """

    def setup_method(self):
        self.data = np.arange(12, dtype=float).reshape(3, 4)

    def test_finite_no_mask(self):
        assert mask_nonfinite(self.data) is None

    def test_finite_with_mask(self):
        mask = np.zeros(self.data.shape, dtype=bool)
        mask[0, 0] = True
        result = mask_nonfinite(self.data, mask=mask)
        assert result is mask

    @pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
    def test_nonfinite_no_mask(self, value):
        self.data[1, 2] = value
        match = ('Input data contains nonfinite values \\(NaN or inf\\) '
                 'that were automatically masked')
        with pytest.warns(AstropyUserWarning, match=match):
            result = mask_nonfinite(self.data)
        expected = np.zeros(self.data.shape, dtype=bool)
        expected[1, 2] = True
        assert_equal(result, expected)

    def test_nonfinite_with_mask(self):
        self.data[1, 2] = np.nan
        mask = np.zeros(self.data.shape, dtype=bool)
        mask[0, 0] = True
        mask_copy = mask.copy()
        with pytest.warns(AstropyUserWarning, match='nonfinite values'):
            result = mask_nonfinite(self.data, mask=mask)
        expected = mask_copy.copy()
        expected[1, 2] = True
        assert_equal(result, expected)
        assert_equal(mask, mask_copy)  # input mask is not mutated

    def test_nonfinite_already_masked(self):
        # Nonfinite values that are already masked do not warn
        self.data[1, 2] = np.nan
        mask = np.zeros(self.data.shape, dtype=bool)
        mask[1, 2] = True
        result = mask_nonfinite(self.data, mask=mask)
        assert_equal(result, mask)

    def test_no_warn(self):
        self.data[1, 2] = np.nan
        result = mask_nonfinite(self.data, warn=False)
        assert result[1, 2]
        assert np.count_nonzero(result) == 1

    def test_name(self):
        self.data[1, 2] = np.inf
        match = 'Input error contains nonfinite values'
        with pytest.warns(AstropyUserWarning, match=match):
            mask_nonfinite(self.data, name='error')

    def test_quantity(self):
        data = self.data << u.Jy
        data[0, 1] = np.nan * u.Jy
        with pytest.warns(AstropyUserWarning, match='nonfinite values'):
            result = mask_nonfinite(data)
        assert result.dtype == bool
        assert np.count_nonzero(result) == 1


@pytest.mark.parametrize('func', [validate_number, validate_real])
class TestMaskedScalar:
    """
    Tests for masked scalars input to validate_number and validate_real.
    """

    @pytest.mark.parametrize('value', [np.ma.masked,
                                       np.ma.array(5.0, mask=True),
                                       Masked(5.0, mask=True)])
    def test_masked(self, func, value):
        match = 'value must be a real number'
        with pytest.raises(TypeError, match=match):
            func(value, 'value')

    @pytest.mark.parametrize('value', [np.ma.array(5.0),
                                       np.ma.array(5.0, mask=False),
                                       Masked(5.0, mask=False)])
    def test_not_masked(self, func, value):
        assert func(value, 'value') == 5.0


class TestValidatePlainArray:
    """
    Tests for validate_plain_array.
    """

    @pytest.mark.parametrize('value', [1.0, [1, 2], np.ones((2, 3))])
    def test_valid(self, value):
        result = validate_plain_array(value, 'data')
        assert type(result) is np.ndarray
        assert_equal(result, value)

    @pytest.mark.parametrize('value', [
        np.ma.array([1.0, 2.0], mask=[False, True]),
        np.ma.array([1.0, 2.0]),
        Masked([1.0, 2.0], mask=[False, True]),
        [1.0, 2.0] * u.electron,
        [1.0, 2.0] * u.dimensionless_unscaled,
        Masked([1.0, 2.0] * u.Jy, mask=[False, True])])
    def test_invalid(self, value):
        match = 'data must not be a masked array or a Quantity'
        with pytest.raises(TypeError, match=match):
            validate_plain_array(value, 'data')

    @pytest.mark.parametrize('value', [None, 'a', ['a', 'b'], [True, False],
                                       [1j, 2.0], [None, 1.0]])
    def test_invalid_dtype(self, value):
        match = 'data must be an array of real numbers'
        with pytest.raises(TypeError, match=match):
            validate_plain_array(value, 'data')


class TestValidateReal:
    """
    Tests for validate_real.
    """

    @pytest.mark.parametrize('value', [-2, 0, 1.5, np.int32(-3),
                                       np.float32(0.5), np.array(-1.5)])
    def test_valid(self, value):
        result = validate_real(value, 'value')
        assert type(result) is float
        assert result == value

    @pytest.mark.parametrize('value', [None, True, np.True_, '1', 1j,
                                       [1.0], np.ones(2), 1.0 * u.m])
    def test_invalid_type(self, value):
        match = 'value must be a real number'
        with pytest.raises(TypeError, match=match):
            validate_real(value, 'value')

    @pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
    def test_nonfinite(self, value):
        match = 'value must be a finite number'
        with pytest.raises(ValueError, match=match):
            validate_real(value, 'value')
