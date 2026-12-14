# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the validation module.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.utils.exceptions import AstropyUserWarning
from numpy.testing import assert_equal

from photutils.utils._validation import (as_pair, validate_bool,
                                         validate_positive_int,
                                         validate_positive_number,
                                         validate_table_columns)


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

    def test_non_integer_dtype(self):
        match = 'must have integer values'
        with pytest.raises(ValueError, match=match):
            as_pair('pair', 1.5)

    def test_unsigned_integer_dtype(self):
        result = as_pair('p', np.array([3, 4], dtype=np.uint8))
        assert_equal(result, (3, 4))

    def test_bool_dtype(self):
        value = True
        match = 'must have integer values'
        with pytest.raises(ValueError, match=match):
            as_pair('p', value)

    @pytest.mark.parametrize('value', [(1, np.nan), (1, np.inf)])
    def test_non_finite(self, value):
        match = 'must be a finite value'
        with pytest.raises(ValueError, match=match):
            as_pair('pair', value)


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


class TestAsPairLowerBound:
    """
    Tests for lower_bound validation.
    """

    def test_exclusive_lower_bound(self):
        match = 'must be > 0'
        with pytest.raises(ValueError, match=match):
            as_pair('pair', 0, lower_bound=(0, 0))

    def test_inclusive_lower_bound(self):
        result = as_pair('pair', 0, lower_bound=(0, 1))
        assert_equal(result, (0, 0))

    def test_inclusive_lower_bound_violation(self):
        match = r'must be >= 1'
        with pytest.raises(ValueError, match=match):
            as_pair('pair', 0, lower_bound=(1, 1))

    def test_lower_bound_wrong_length(self):
        match = 'lower_bound must contain only 2 elements'
        with pytest.raises(ValueError, match=match):
            as_pair('pair', 1, lower_bound=(0,))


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


class TestValidatePositiveInt:
    """
    Tests for the ``validate_positive_int`` helper function.
    """

    @pytest.mark.parametrize('value', [1, 5, np.int64(2), np.uint8(3)])
    def test_valid(self, value):
        result = validate_positive_int(value, 'n')
        assert result == value
        assert type(result) is int

    def test_zero_allowed(self):
        assert validate_positive_int(0, 'n', allow_zero=True) == 0

    @pytest.mark.parametrize('value', [True, False, np.True_, 2.0, 2.5,
                                       np.float64(2.0), np.nan, np.inf,
                                       '2', None, np.array(2), [2],
                                       2 * u.pix], ids=repr)
    def test_wrong_type(self, value):
        match = 'n must be an integer, got'
        with pytest.raises(TypeError, match=match):
            validate_positive_int(value, 'n')

    @pytest.mark.parametrize('value', [0, -1, np.int64(-5)])
    def test_not_positive(self, value):
        match = 'n must be a positive integer, got'
        with pytest.raises(ValueError, match=match):
            validate_positive_int(value, 'n')

    def test_negative_allow_zero(self):
        match = 'n must be a nonnegative integer, got -1'
        with pytest.raises(ValueError, match=match):
            validate_positive_int(-1, 'n', allow_zero=True)


class TestValidatePositiveNumber:
    """
    Tests for the ``validate_positive_number`` helper function.
    """

    @pytest.mark.parametrize('value', [2, 2.5, np.float32(0.5),
                                       np.int64(3), np.array(1.5), 1e-300])
    def test_valid(self, value):
        result = validate_positive_number(value, 'x')
        assert result == float(value)
        assert type(result) is float

    def test_zero_allowed(self):
        assert validate_positive_number(0, 'x', allow_zero=True) == 0.0

    def test_inf_allowed(self):
        assert validate_positive_number(np.inf, 'x', finite=False) == np.inf

    @pytest.mark.parametrize('value', [True, np.True_, '2', None, 1 + 2j,
                                       [2.0], np.array([2.0]), 2.0 * u.pix,
                                       2.0 * u.dimensionless_unscaled])
    def test_wrong_type(self, value):
        match = 'x must be a real number, got'
        with pytest.raises(TypeError, match=match):
            validate_positive_number(value, 'x')

    @pytest.mark.parametrize('value', [0, 0.0, -1, -np.inf, np.nan, np.inf])
    def test_not_positive_finite(self, value):
        match = 'x must be a finite positive number, got'
        with pytest.raises(ValueError, match=match):
            validate_positive_number(value, 'x')

    @pytest.mark.parametrize('value', [0, -1.0, np.nan])
    def test_not_positive_infinite_allowed(self, value):
        match = 'x must be a positive number, got'
        with pytest.raises(ValueError, match=match):
            validate_positive_number(value, 'x', finite=False)

    @pytest.mark.parametrize('value', [-1.0, np.nan])
    def test_negative_allow_zero(self, value):
        match = 'x must be a finite nonnegative number, got'
        with pytest.raises(ValueError, match=match):
            validate_positive_number(value, 'x', allow_zero=True)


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
