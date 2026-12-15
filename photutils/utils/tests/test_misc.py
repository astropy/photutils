# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the _misc module.
"""

import builtins
import threading
from copy import deepcopy
from datetime import UTC
from functools import cached_property
from unittest.mock import patch

import astropy.units as u
import numpy as np
import pytest
from astropy.utils.masked import Masked
from numpy.testing import assert_equal

from photutils.utils._misc import (_get_date, _get_meta, _get_version_info,
                                   deepcopy_instance,
                                   get_cached_property_names,
                                   split_masked_array)


def test_get_cached_property_names():
    """
    Test that get_cached_property_names returns the sorted names of
    the cached properties of a class, including inherited ones, and
    not plain properties.
    """
    class Base:
        @cached_property
        def b_value(self):
            return 1

        @property
        def plain(self):
            return 2

    class Derived(Base):
        @cached_property
        def a_value(self):
            return 3

    assert get_cached_property_names(Base) == ('b_value',)
    assert get_cached_property_names(Derived) == ('a_value', 'b_value')
    assert 'plain' not in get_cached_property_names(Derived)


def test_deepcopy_instance():
    """
    Test that deepcopy_instance deep copies the instance dict and the
    named cache dicts, and keeps references back to the instance.
    """
    class Cached:
        def __init__(self):
            self.values = np.arange(3)
            self.cache = {'a': np.ones(2)}
            self.parent = self

        def __deepcopy__(self, memo):
            return deepcopy_instance(self, memo, cache_names=('cache',))

        @cached_property
        def total(self):
            return self.values.sum()

    obj = Cached()
    _ = obj.total
    result = deepcopy(obj)

    assert type(result) is Cached
    assert result.total == obj.total
    assert result.parent is result
    assert result.values is not obj.values
    assert result.cache is not obj.cache
    assert result.cache['a'] is not obj.cache['a']
    result.cache['b'] = 1
    assert 'b' not in obj.cache


class _DeepcopyInstance:
    """
    Base class whose deep copies are made with deepcopy_instance.
    """

    def __deepcopy__(self, memo):
        return deepcopy_instance(
            self, memo, cache_names=getattr(self, 'cache_names', ()))


def test_deepcopy_instance_shared_cache():
    """
    Test that a cache dict shared by several objects is also shared by
    their copies.
    """
    class Cached(_DeepcopyInstance):
        cache_names = ('cache',)

        def __init__(self, cache):
            self.cache = cache

    cache = {'a': np.ones(2)}
    obj1, obj2 = deepcopy([Cached(cache), Cached(cache)])
    assert obj1.cache is obj2.cache
    assert obj1.cache is not cache
    assert obj1.cache['a'] is not cache['a']


def test_deepcopy_instance_slots():
    """
    Test that deepcopy_instance copies the slot values of a subclass
    that defines __slots__.
    """
    class Slotted(_DeepcopyInstance):
        __slots__ = ('value',)

    obj = Slotted()
    obj.value = [1, 2]
    obj.other = 3
    result = deepcopy(obj)
    assert result.value == [1, 2]
    assert result.value is not obj.value
    assert result.other == 3


@pytest.mark.parametrize('define_setstate', [True, False])
def test_deepcopy_instance_custom_state(define_setstate):
    """
    Test that deepcopy_instance copies a subclass that defines its own
    state through its __getstate__ and __setstate__ methods.
    """
    class CustomState(_DeepcopyInstance):
        def __init__(self):
            self.values = [1, 2]
            self.lock = threading.Lock()

        def __getstate__(self):
            state = self.__dict__.copy()
            del state['lock']
            return state

    if define_setstate:
        def setstate(self, state):
            self.__dict__.update(state)
            self.lock = threading.Lock()

        CustomState.__setstate__ = setstate

    obj = CustomState()
    result = deepcopy(obj)
    assert result.values == [1, 2]
    assert result.values is not obj.values
    if define_setstate:
        assert result.lock is not obj.lock
    else:
        assert 'lock' not in result.__dict__


def test_deepcopy_instance_custom_state_instance_dict():
    """
    Test that deepcopy_instance copies a custom state that is the
    instance dict itself without changing the original instance.
    """
    class DictState(_DeepcopyInstance):
        def __init__(self):
            self.values = [1, 2]

        def __getstate__(self):
            return self.__dict__

        def __setstate__(self, state):
            state['restored'] = True
            self.__dict__ = state

    obj = DictState()
    result = deepcopy(obj)
    assert result.values == [1, 2]
    assert result.values is not obj.values
    assert result.restored
    assert 'restored' not in obj.__dict__


def test_get_version_info_import_error():
    """
    Test that _get_version_info returns None for packages that cannot
    be imported.
    """
    real_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name == 'gwcs':
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    with patch('builtins.__import__', side_effect=mock_import):
        versions = _get_version_info()
    assert versions['gwcs'] is None


@pytest.mark.parametrize('utc', [False, True])
def test_get_date_oserror_fallback(utc):
    """
    Test that _get_date falls back when astimezone raises OSError.
    """
    with patch('photutils.utils._misc.datetime') as mock_dt:
        mock_now = mock_dt.now.return_value
        mock_now.astimezone.side_effect = OSError('no timezone')
        mock_now.strftime.return_value = '2025-01-01 00:00:00'
        mock_dt.now.return_value = mock_now
        mock_dt.UTC = UTC
        result = _get_date(utc=utc)
        assert isinstance(result, str)


@pytest.mark.parametrize('utc', [False, True])
def test_get_meta(utc):
    """
    Test _get_meta returns expected keys.
    """
    meta = _get_meta(utc=utc)
    keys = ('date', 'version')
    for key in keys:
        assert key in meta

    versions = meta['version']
    assert isinstance(versions, dict)
    keys = ('Python', 'photutils', 'astropy', 'numpy', 'scipy',
            'matplotlib', 'gwcs', 'bottleneck')
    for key in keys:
        assert key in versions


class TestSplitMaskedArray:
    """
    Tests for split_masked_array.
    """

    @pytest.fixture(autouse=True)
    def setup(self):
        self.data = np.arange(12.0).reshape(3, 4)
        self.mask1 = np.zeros(self.data.shape, dtype=bool)
        self.mask1[0, 1] = True
        self.mask2 = np.zeros(self.data.shape, dtype=bool)
        self.mask2[2, 3] = True

    def test_plain_array(self):
        """
        Test that a plain array is returned unchanged with the input
        mask.
        """
        data, mask = split_masked_array(self.data, self.mask2)
        assert data is self.data
        assert mask is self.mask2

        match = 'mask must be a boolean array'
        with pytest.raises(TypeError, match=match):
            split_masked_array(self.data, self.mask2.astype(int))

    @pytest.mark.parametrize('masked_cls', [np.ma.MaskedArray, Masked])
    def test_masked_input(self, masked_cls):
        """
        Test that a masked array is split into its plain data and its
        mask, combined with the input mask.
        """
        mask2 = self.mask2.copy()
        data_ma = masked_cls(self.data, mask=self.mask1)
        data, mask = split_masked_array(data_ma, None)
        assert type(data) is np.ndarray
        assert_equal(data, self.data)
        assert_equal(mask, self.mask1)

        data, mask = split_masked_array(data_ma, mask2)
        assert type(data) is np.ndarray
        assert_equal(mask, self.mask1 | self.mask2)
        assert_equal(mask2, self.mask2)

    @pytest.mark.parametrize('masked_cls', [np.ma.MaskedArray, Masked])
    def test_no_masked_values(self, masked_cls):
        """
        Test that only the input mask is returned for a masked array
        with no masked values.
        """
        data_ma = masked_cls(self.data)
        data, mask = split_masked_array(data_ma, None)
        assert type(data) is np.ndarray
        assert mask is None

        data, mask = split_masked_array(data_ma, self.mask2)
        assert mask is self.mask2

    @pytest.mark.parametrize('masked_cls', [np.ma.MaskedArray, Masked])
    def test_shape_mismatch(self, masked_cls):
        """
        Test that the input mask is returned unchanged if its shape
        differs from the data shape, so the caller can report it.
        """
        data_ma = masked_cls(self.data, mask=self.mask1)
        mask2 = np.zeros((2, 2), dtype=bool)
        _, mask = split_masked_array(data_ma, mask2)
        assert mask is mask2

    def test_masked_quantity(self):
        """
        Test that the plain data of a masked Quantity is a Quantity.
        """
        data_ma = Masked(self.data << u.Jy, mask=self.mask1)
        data, mask = split_masked_array(data_ma, self.mask2)
        assert type(data) is u.Quantity
        assert data.unit == u.Jy
        assert_equal(data.value, self.data)
        assert_equal(mask, self.mask1 | self.mask2)
