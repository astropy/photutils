# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the model_params module.
"""

import numpy as np
import pytest
from astropy.table import QTable, Table
from astropy.utils.exceptions import AstropyUserWarning

from photutils.datasets import (make_model_params, make_random_models_table,
                                params_table_to_models)
from photutils.psf import CircularGaussianPSF

# These tests cover the deprecated functions, so the deprecation
# warning is ignored.
pytestmark = pytest.mark.filterwarnings(
    'ignore:The .* function was deprecated in version 3.2')


def test_make_model_params():
    """
    Test the basic functionality of ``make_model_params``.
    """
    shape = (100, 100)
    n_sources = 10
    flux = (100, 1000)
    params = make_model_params(shape, n_sources, flux=flux)
    assert isinstance(params, Table)
    assert len(params) == 10
    cols = ('id', 'x_0', 'y_0', 'flux')
    for col in cols:
        assert col in params.colnames
        assert np.min(params[col]) >= 0
    assert np.min(params['flux']) >= flux[0]
    assert np.max(params['flux']) <= flux[1]

    # Test extra parameters
    sigma = (1, 2)
    alpha = (0, 1)
    params = make_model_params((120, 100), 5, flux=flux, sigma=sigma,
                               alpha=alpha, min_separation=3, border_size=10,
                               seed=0)
    cols = ('id', 'x_0', 'y_0', 'flux', 'sigma', 'alpha')
    for col in cols:
        assert col in params.colnames
        assert np.min(params[col]) >= 0
    assert np.min(params['flux']) >= flux[0]
    assert np.max(params['flux']) <= flux[1]
    assert np.min(params['sigma']) >= sigma[0]
    assert np.max(params['sigma']) <= sigma[1]
    assert np.min(params['alpha']) >= alpha[0]
    assert np.max(params['alpha']) <= alpha[1]

    match = 'flux must be a 2-tuple'
    with pytest.raises(ValueError, match=match):
        make_model_params(shape, n_sources, flux=(1, 2, 3))

    with pytest.raises(ValueError, match=match):
        make_model_params(shape, n_sources, flux=5)

    match = 'alpha must be a 2-tuple'
    with pytest.raises(ValueError, match=match):
        make_model_params(shape, n_sources, flux=(1, 2), alpha=(1, 2, 3))

    match = 'n_sources must be a nonnegative integer'
    with pytest.raises(ValueError, match=match):
        make_model_params(shape, -1, flux=(1, 2))
    match = 'n_sources must be an integer'
    with pytest.raises(TypeError, match=match):
        make_model_params(shape, 2.0, flux=(1, 2))


def test_make_model_params_meta():
    """
    Test that the output table contains version metadata.
    """
    params = make_model_params((50, 50), 2, seed=0)
    assert 'date' in params.meta
    assert 'version' in params.meta


def test_make_model_params_nsources():
    """
    Test case when the number of the possible sources is less than
    ``n_sources``.
    """
    match = r'Unable to produce .* coordinates within the given shape'
    shape = (200, 500)
    n_sources = 100
    with pytest.warns(AstropyUserWarning, match=match):
        params = make_model_params(shape, n_sources, min_separation=50,
                                   amplitude=(100, 500), x_stddev=(1, 5),
                                   y_stddev=(1, 5), theta=(0, np.pi))
    assert len(params) < 100


def test_make_model_params_no_min_separation():
    """
    Test that all of the sources are made in a crowded image if
    ``min_separation`` is zero.
    """
    params = make_model_params((10, 10), 500, min_separation=0)
    assert len(params) == 500


def test_make_model_params_no_sources():
    """
    Test that zero sources gives an empty table with all of the columns.
    """
    params = make_model_params((200, 500), 0, flux=(100, 500))
    assert len(params) == 0
    assert params.colnames == ['id', 'x_0', 'y_0', 'flux']


def test_make_model_params_border_size():
    """
    Test case when the border size is too large for the given shape.
    """
    shape = (10, 10)
    n_sources = 10
    flux = (100, 1000)
    match = 'border_size is too large for the given shape'
    with pytest.raises(ValueError, match=match):
        make_model_params(shape, n_sources, flux=flux, border_size=20)


def test_make_model_params_reserved_names():
    """
    Test that a keyword argument cannot replace the ID or position
    columns.
    """
    shape = (100, 100)
    for name in ('id', 'x_0', 'y_0'):
        match = f'{name} cannot be used as a keyword argument'
        with pytest.raises(ValueError, match=match):
            make_model_params(shape, 5, **{name: (1, 2)})

    match = 'x_mean cannot be used as a keyword argument'
    with pytest.raises(ValueError, match=match):
        make_model_params(shape, 5, x_name='x_mean', y_name='y_mean',
                          x_mean=(1, 2))

    # x_0 is an ordinary parameter name when x_name is different
    params = make_model_params(shape, 5, x_name='x_mean', y_name='y_mean',
                               x_0=(1, 2))
    assert params.colnames == ['id', 'x_mean', 'y_mean', 'x_0']


def test_make_random_models_table():
    """
    Test the basic functionality of ``make_random_models_table``.
    """
    param_ranges = {'x_0': (0, 300), 'y_0': (0, 500),
                    'gamma': (1, 3), 'alpha': (1.5, 3)}
    source_table = make_random_models_table(10, param_ranges)
    assert len(source_table) == 10
    assert 'id' in source_table.colnames
    cols = ('x_0', 'y_0', 'gamma', 'alpha')
    for col in cols:
        assert col in source_table.colnames
        assert np.min(source_table[col]) >= param_ranges[col][0]
        assert np.max(source_table[col]) <= param_ranges[col][1]


def test_make_random_models_table_inputs():
    """
    Test invalid inputs to ``make_random_models_table``.
    """
    match = 'amplitude must be a 2-tuple'
    with pytest.raises(ValueError, match=match):
        make_random_models_table(3, {'amplitude': (1, 2, 3)})

    with pytest.raises(ValueError, match=match):
        make_random_models_table(3, {'amplitude': 5})

    match = 'n_sources must be a nonnegative integer'
    with pytest.raises(ValueError, match=match):
        make_random_models_table(-1, {'amplitude': (1, 2)})
    match = 'n_sources must be an integer'
    with pytest.raises(TypeError, match=match):
        make_random_models_table(2.0, {'amplitude': (1, 2)})

    match = "param_ranges cannot contain an 'id' key"
    with pytest.raises(ValueError, match=match):
        make_random_models_table(3, {'id': (1, 2)})


def test_params_table_to_models():
    """
    Test the basic functionality of ``params_table_to_models``.
    """
    tbl = QTable()
    tbl['x_0'] = [1, 2, 3]
    tbl['y_0'] = [4, 5, 6]
    tbl['flux'] = [100, 200, 300]
    tbl['name'] = ['a', 'b', 'c']
    model = CircularGaussianPSF()
    models = params_table_to_models(tbl, model)

    assert len(models) == 3
    for i, model in enumerate(models):
        assert model.x_0 == tbl['x_0'][i]
        assert model.y_0 == tbl['y_0'][i]
        assert model.flux == tbl['flux'][i]
        assert model.name == tbl['name'][i]

    tbl = QTable()
    tbl['invalid1'] = [1, 2, 3]
    tbl['invalid2'] = [4, 5, 6]
    match = 'No matching model parameter names found in params_table'
    with pytest.raises(ValueError, match=match):
        params_table_to_models(tbl, model)

    match = 'model must be a Model instance'
    with pytest.raises(TypeError, match=match):
        params_table_to_models(tbl, None)
