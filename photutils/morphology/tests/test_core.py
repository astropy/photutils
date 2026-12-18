# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the core module.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.utils.masked import Masked
from numpy.testing import assert_allclose

from photutils.morphology import data_properties
from photutils.simulation import make_wcs
from photutils.utils.exceptions import PhotutilsDeprecationWarning
from photutils.utils.tests.wcs_test_helpers import INVALID_WCS_PARAMS


def test_data_properties():
    """
    Test basics of ``data_properties`` with and without a mask.
    """
    data = np.ones((2, 2)).astype(float)
    mask = np.array([[False, False], [True, True]])
    props = data_properties(data, mask=None)
    props2 = data_properties(data, mask=mask)
    properties = ['x_centroid', 'y_centroid']
    result = [getattr(props, i) for i in properties]
    result2 = [getattr(props2, i) for i in properties]
    assert_allclose([0.5, 0.5], result, rtol=0, atol=1.0e-6)
    assert_allclose([0.5, 0.0], result2, rtol=0, atol=1.0e-6)
    assert props.area.value == 4.0
    assert props2.area.value == 2.0

    wcs = make_wcs(data.shape, position_angle=60 * u.deg)
    props = data_properties(data, mask=None, wcs=wcs)
    assert props.sky_centroid is not None


@pytest.mark.parametrize(('bad_wcs', 'error', 'match'), INVALID_WCS_PARAMS,
                         indirect=['bad_wcs'])
def test_data_properties_invalid_wcs(bad_wcs, error, match):
    """
    Test that an invalid WCS is deprecated and ignored.
    """
    with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
        props = data_properties(np.ones((5, 5)), wcs=bad_wcs)
    assert record[0].filename == __file__
    message = str(record[0].message)
    assert (f'deprecated in version 3.2 and will raise a '
            f'{error.__name__} in version 4.0') in message
    assert_allclose(props.x_centroid, 2.0)
    assert props.sky_centroid is None


def test_data_properties_invalid_data_shape():
    """
    Test that data must be a 2D array.
    """
    match = 'data must be a 2D array'
    with pytest.raises(ValueError, match=match):
        data_properties(np.ones(10))  # 1D

    with pytest.raises(ValueError, match=match):
        data_properties([1, 2, 3])  # 1D list

    with pytest.raises(ValueError, match=match):
        data_properties(np.ones((3, 3, 3)))  # 3D


@pytest.mark.parametrize('dtype', [int, float])
def test_data_properties_non_bool_mask(dtype):
    """
    Test that a nonboolean mask raises an error.
    """
    data = np.ones((10, 10))
    match = 'mask must be a boolean array'
    with pytest.raises(TypeError, match=match):
        data_properties(data, mask=np.zeros(data.shape, dtype=dtype))


def test_data_properties_mask_invalid_shape():
    """
    Test that mask must have the same shape as data.
    """
    data = np.ones((10, 10))

    match = 'mask must have the same shape as data'
    with pytest.raises(ValueError, match=match):
        data_properties(data, mask=np.zeros((5, 5), dtype=bool))

    match = 'mask must have the same shape as data'
    with pytest.raises(ValueError, match=match):
        data_properties(data, mask=np.zeros((10, 5), dtype=bool))


def test_data_properties_bkg():
    """
    Test with a scalar and 2D array background.
    """
    data = np.ones((3, 3)).astype(float)
    props = data_properties(data, background=1.0)
    assert props.area.value == 9.0
    assert props.background_sum == 9.0

    bkg_2d = np.full((3, 3), 2.0)
    props2 = data_properties(data, background=bkg_2d)
    assert props2.background_sum == 18.0


def test_data_properties_quantity_bkg():
    """
    Test that a ``~astropy.units.Quantity`` background preserves its
    units.
    """
    data = np.ones((3, 3)) * u.Jy
    props = data_properties(data, background=1.0 * u.Jy)
    assert props.background_sum == 9.0 * u.Jy

    bkg_2d = np.full((3, 3), 2.0) * u.Jy
    props2 = data_properties(data, background=bkg_2d)
    assert props2.background_sum == 18.0 * u.Jy


def test_data_properties_empty_data():
    """
    Test that empty data raises ``ValueError``.
    """
    match = 'data must not be empty'
    with pytest.raises(ValueError, match=match):
        data_properties(np.ones((0, 5)))

    with pytest.raises(ValueError, match=match):
        data_properties(np.ones((3, 0)))


def test_data_properties_bkg_invalid():
    """
    Test that invalid background inputs raise ``ValueError``.
    """
    data = np.ones((3, 3))

    match = 'background must be a scalar or a 2D array'
    with pytest.raises(ValueError, match=match):
        data_properties(data, background=[1.0, 2.0])

    with pytest.raises(ValueError, match=match):
        data_properties(data, background=np.ones((2, 2)))


def test_data_properties_all_masked():
    """
    Test that an all-True mask raises ``ValueError``.
    """
    data = np.ones((4, 4))
    mask = np.ones((4, 4), dtype=bool)
    match = 'All pixels in data are masked'
    with pytest.raises(ValueError, match=match):
        data_properties(data, mask=mask)


@pytest.mark.parametrize('masked_cls', [np.ma.MaskedArray, Masked])
def test_data_properties_masked_array(masked_cls):
    """
    Test that the mask of a masked array is used and is combined with
    the ``mask`` keyword.
    """
    rng = np.random.default_rng(0)
    data = rng.random((11, 15)) + 1.0
    mask1 = np.zeros(data.shape, dtype=bool)
    mask1[2:5, 3:7] = True
    mask2 = np.zeros(data.shape, dtype=bool)
    mask2[8:, :4] = True
    data_ma = masked_cls(data, mask=mask1)

    props1 = data_properties(data_ma)
    props2 = data_properties(data, mask=mask1)
    assert props1.area == props2.area
    assert_allclose(props1.centroid, props2.centroid)
    assert_allclose(props1.segment_flux, props2.segment_flux)

    props1 = data_properties(data_ma, mask=mask2)
    props2 = data_properties(data, mask=mask1 | mask2)
    assert props1.area == props2.area
    assert_allclose(props1.centroid, props2.centroid)

    data_ma = masked_cls(data, mask=np.ones(data.shape, dtype=bool))
    match = 'All pixels in data are masked'
    with pytest.raises(ValueError, match=match):
        data_properties(data_ma)


def test_data_properties_quantity():
    """
    Test that ``~astropy.units.Quantity`` input is accepted.
    """
    data = np.ones((3, 3)) * u.Jy
    props = data_properties(data)
    assert props.area.value == 9.0
