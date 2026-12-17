# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the _repr module.
"""

import decimal
import functools

import astropy.units as u
import numpy as np
import pytest
from astropy.stats import SigmaClip
from astropy.table import Column, MaskedColumn
from astropy.utils.masked import Masked

from photutils.centroids import CentroidQuadratic
from photutils.detection.core import _StarFinderKernel
from photutils.utils._repr import (Placeholder, array_placeholder,
                                   format_value, get_public_path, make_repr,
                                   make_str)


class PlainClass:
    pass


class OuterClass:
    class InnerClass:
        pass


def example_function():
    pass


class ExampleClass:
    def __init__(self, x, y, *, z=1):
        self.x = x
        self.y = y
        self.z = z

    @property
    def total(self):
        return self.x + self.y

    @property
    def broken(self):
        return self.missing_attribute


class TestFormatValue:
    """
    Test the formatting of parameter values.
    """

    @pytest.mark.parametrize(('value', 'expected'), [
        (None, 'None'),
        (True, 'True'),
        (np.False_, 'False'),
        (3, '3'),
        (np.int64(44), '44'),
        (0.5, '0.5'),
        (256.0, '256.0'),
        (np.float64(0.1), '0.1'),
        (np.float32(0.1), '0.1'),
        (np.float32(7.5), '7.5'),
        (1e-10, '1e-10'),
        (np.nan, 'nan'),
        (-np.inf, '-inf'),
        ('exponential', "'exponential'"),
        ((0.2, np.float64(1.0)), '(0.2, 1.0)'),
        ((np.int64(5),), '(5,)'),
        ([np.int64(1), 2.5], '[1, 2.5]'),
        (list(range(11)), '<list; len=11>'),
        ([[1] * 20] * 2, '[<list; len=20>, <list; len=20>]'),
        (np.array([50, 50]), '[50, 50]'),
        (np.array(2.5), '2.5'),
        (np.arange(11), '<array; shape=(11,)>'),
        (np.ones((5, 5)), '<array; shape=(5, 5)>'),
        (30.0 * u.deg, '30.0 deg'),
        (np.float32(1.5) * u.Jy, '1.5 Jy'),
        (2.0 * u.dimensionless_unscaled, '2.0'),
        ([1.0, 2.0] * u.deg, '[1.0, 2.0] deg'),
        (np.ones((3, 4)) * u.Jy, '<array; shape=(3, 4), unit=Jy>'),
        (SigmaClip(sigma=2.0, maxiters=5),
         repr(SigmaClip(sigma=2.0, maxiters=5))),
        (Placeholder('<custom>'), '<custom>'),
        (example_function, 'example_function'),
        (np.median, 'median'),
        (len, 'len'),
        (PlainClass(), '<PlainClass>'),
        (np.random.default_rng(0), '<Generator>'),
        (np.random.PCG64(0), '<PCG64>'),
        (np.random.SeedSequence(0), '<SeedSequence>'),
        (functools.partial(example_function), 'partial(example_function)'),
        (functools.partial(np.median, axis=np.int64(0)),
         'partial(median, axis=0)'),
        (functools.partial(functools.partial(len), [1]),
         'partial(len, [1])'),
        (np.complex128(1 + 2j), '(1+2j)'),
        (np.complex64(1.1 + 2j), '(1.1+2j)'),
        (3 - 0.5j, '(3-0.5j)'),
        (decimal.Decimal('1.1'), "Decimal('1.1')"),
        (np.add, 'add'),
        (SigmaClip, 'SigmaClip'),
        (functools.partial(SigmaClip, sigma=3), 'partial(SigmaClip, sigma=3)'),
        ({np.str_('a'): np.int64(1)}, "{'a': 1}"),
        (Column([1.0, 2.0], unit='m'), '[1.0, 2.0] m'),
        (Column([1.0, 2.0]), '[1.0, 2.0]'),
        (np.array([1 + 2j, 3.5j]), '[(1+2j), 3.5j]'),
        (np.array(['a', 'b']), "['a', 'b']"),
        ({'a': np.float64(1.0), 'b': [np.int64(2)]}, "{'a': 1.0, 'b': [2]}"),
        (dict.fromkeys(range(11), 0), '<dict; len=11>'),
        (np.ma.array([1.0, 2.0, 3.0], mask=[0, 1, 0]), '[1.0, --, 3.0]'),
        (np.ma.array([1.0, 2.0]), '[1.0, 2.0]'),
        (np.ma.masked, '--'),
        (np.ma.array(np.ones((3, 4)), mask=True),
         '<masked array; shape=(3, 4)>'),
        (Masked(np.ones(12) * u.m), '<masked array; shape=(12,), unit=m>'),
        (np.datetime64('2020-01-01'), "np.datetime64('2020-01-01')"),
        (np.timedelta64(5, 's'), "np.timedelta64(5,'s')"),
        (np.array([5], dtype='timedelta64[s]'), "[np.timedelta64(5,'s')]"),
        (Masked([1.0, 2.0], mask=[True, False]), '[--, 2.0]'),
        (Masked([1.0, 2.0] * u.m, mask=[False, True]), '[1.0, --] m'),
        (MaskedColumn([1.0, 2.0], mask=[False, True]), '[1.0, --]'),
    ])
    def test_format_value(self, value, expected):
        """
        Test that values use their repr except for NumPy and Python
        numbers, arrays (including masked arrays), quantities,
        containers, functions, and objects whose repr is the default
        ``object`` repr.
        """
        assert format_value(value) == expected

    @pytest.mark.parametrize(('value', 'expected'), [
        (256.0, '256.0'),
        (np.float64(0.25405541098942225), '0.254055'),
        (29.282000000000007, '29.282'),
        (-1.0e-10, '-1e-10'),
        (123456789.0, '1.23457e+08'),
        (np.nan, 'nan'),
        (np.inf, 'inf'),
        (np.int64(44), '44'),
        (True, 'True'),
        (179.16365970229916 * u.deg, '179.164 deg'),
        ((0.123456789, 2), '(0.123457, 2)'),
    ])
    def test_format_value_n_digits(self, value, expected):
        """
        Test that ``n_digits`` rounds floats to the given number of
        significant digits and keeps a decimal point for whole numbers.
        """
        assert format_value(value, n_digits=6) == expected

    def test_array_placeholder(self):
        """
        Test that an array placeholder shows the shape as Python
        integers.
        """
        shape = (np.int64(300), np.int64(500))
        assert repr(array_placeholder(shape)) == '<array; shape=(300, 500)>'


class TestMakeRepr:
    """
    Test the one-line repr.
    """

    def test_params(self):
        """
        Test that the parameters are shown in the given order.
        """
        obj = ExampleClass(1, 2)
        assert make_repr(obj, ('x', 'y', 'z')) == 'ExampleClass(x=1, y=2, z=1)'
        assert make_repr(obj, ('z', 'x')) == 'ExampleClass(z=1, x=1)'
        assert make_repr(obj, 'x') == 'ExampleClass(x=1)'
        assert make_repr(obj, ()) == 'ExampleClass()'

    def test_property(self):
        """
        Test that a property can be shown.
        """
        obj = ExampleClass(1, 2)
        assert make_repr(obj, ('x', 'total')) == 'ExampleClass(x=1, total=3)'

    def test_brackets(self):
        """
        Test that the repr can be enclosed in angle brackets.
        """
        obj = ExampleClass(1, 2)
        repr_str = make_repr(obj, ('x', 'y', 'z'), brackets=True)
        assert repr_str == '<ExampleClass(x=1, y=2, z=1)>'

    def test_formatting(self):
        """
        Test that the values are formatted with ``format_value``.
        """
        obj = ExampleClass(np.float64(0.25405541098942225),
                           np.ones((3, 3)), z='a')
        repr_str = make_repr(obj, ('x', 'y', 'z'))
        expected = ('ExampleClass(x=0.25405541098942225, '
                    "y=<array; shape=(3, 3)>, z='a')")
        assert repr_str == expected

        repr_str = make_repr(obj, ('x',), n_digits=6)
        assert repr_str == 'ExampleClass(x=0.254055)'

    def test_overrides(self):
        """
        Test that the overrides replace or add values.
        """
        obj = ExampleClass(None, 2)
        params = ('a', 'x', 'y', 'z')
        overrides = {'a': 'text', 'x': Placeholder('<custom>')}
        repr_str = make_repr(obj, params, overrides=overrides)
        assert repr_str == "ExampleClass(a='text', x=<custom>, y=2, z=1)"

    def test_overrides_not_in_params(self):
        """
        Test that an override that is not shown raises an error.
        """
        obj = ExampleClass(1, 2)
        match = 'The overrides keys must be a subset of the params list'
        with pytest.raises(ValueError, match=match):
            make_repr(obj, ('x', 'y'), overrides={'a': 1})

    def test_property_error(self):
        """
        Test that an error raised inside a property is not hidden as an
        unset parameter.
        """
        obj = ExampleClass(1, 2)
        match = "no attribute 'missing_attribute'"
        with pytest.raises(AttributeError, match=match):
            make_repr(obj, ('x', 'broken'))
        with pytest.raises(AttributeError, match=match):
            make_str(obj, ('x', 'broken'))

    def test_missing_param(self):
        """
        Test that a parameter that is not set (e.g., on a partially
        constructed instance) is shown as unset instead of raising an
        error.
        """
        obj = ExampleClass(1, 2)
        assert make_repr(obj, ('a', 'x')) == 'ExampleClass(a=<unset>, x=1)'

        obj = ExampleClass.__new__(ExampleClass)
        expected = ('<photutils.utils.tests.test_repr.ExampleClass>\n'
                    'x: <unset>')
        assert make_str(obj, 'x') == expected


class TestMakeStr:
    """
    Test the multiline str.
    """

    def test_str(self):
        """
        Test the class header and one ``name: value`` line per
        parameter.
        """
        obj = ExampleClass(1, np.ones((3, 3)), z='a')
        overrides = {'total': Placeholder('<custom>')}
        str_str = make_str(obj, ('x', 'y', 'z', 'total'),
                           overrides=overrides)
        expected = ('<photutils.utils.tests.test_repr.ExampleClass>\n'
                    'x: 1\n'
                    'y: <array; shape=(3, 3)>\n'
                    "z: 'a'\n"
                    'total: <custom>')
        assert str_str == expected

    def test_public_path(self):
        """
        Test that the header uses the public import path of the class,
        or its module path if the class is not exported.
        """
        str_str = make_str(CentroidQuadratic(), 'fit_boxsize')
        assert str_str.startswith('<photutils.centroids.CentroidQuadratic>')

        str_str = make_str(_StarFinderKernel(3), 'fwhm')
        expected = '<photutils.detection.core._StarFinderKernel>'
        assert str_str.startswith(expected)

    def test_nested_class_path(self):
        """
        Test that the header of a nested class includes its outer class.
        """
        expected = 'photutils.utils.tests.test_repr.OuterClass.InnerClass'
        assert get_public_path(OuterClass.InnerClass) == expected

    def test_n_digits(self):
        """
        Test that ``n_digits`` rounds the float values.
        """
        obj = ExampleClass(1 / 3, 2)
        str_str = make_str(obj, 'x', n_digits=3)
        expected = ('<photutils.utils.tests.test_repr.ExampleClass>\n'
                    'x: 0.333')
        assert str_str == expected

    def test_overrides_not_in_params(self):
        """
        Test that an override that is not shown raises an error.
        """
        obj = ExampleClass(1, 2)
        match = 'The overrides keys must be a subset of the params list'
        with pytest.raises(ValueError, match=match):
            make_str(obj, ('x',), overrides={'a': 1})
