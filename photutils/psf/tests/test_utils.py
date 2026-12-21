# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the utils module.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.modeling.models import Gaussian1D, Gaussian2D, Identity
from astropy.table import QTable
from astropy.utils.exceptions import AstropyUserWarning
from astropy.utils.masked import Masked
from numpy.testing import assert_allclose

from photutils.psf import (CircularGaussianPRF, IterativePSFPhotometry,
                           PSFPhotometry, extract_stars)
from photutils.psf.flags import decode_psf_flags
from photutils.psf.utils import (_get_psf_model_main_params,
                                 _interpolate_missing_data,
                                 _update_colname_docstring,
                                 _validate_psf_model, fit_2dgaussian, fit_fwhm)
from photutils.simulation import Uniform, make_random_image


@pytest.fixture(name='test_data')
def fixture_test_data():
    psf_model = CircularGaussianPRF()
    model_shape = (9, 9)
    n_sources = 10
    shape = (101, 101)
    data, true_params = make_random_image(
        shape, psf_model, n_sources,
        params={'flux': Uniform(500, 700),
                'fwhm': Uniform(2.7, 2.7)},
        model_shape=model_shape, min_separation=10, rng=0)
    return data, true_params


@pytest.mark.parametrize('fix_fwhm', [False, True])
def test_fit_2dgaussian_single(fix_fwhm):
    yy, xx = np.mgrid[:51, :51]
    fwhm = 3.123
    model = CircularGaussianPRF(x_0=22.17, y_0=28.87, fwhm=fwhm)
    data = model(xx, yy)

    match = ('fit_shape is None, so the input data array is assumed to be '
             'a cutout image containing only one source')
    with pytest.warns(AstropyUserWarning, match=match):
        fit = fit_2dgaussian(data, fwhm=3, fix_fwhm=fix_fwhm)
    fit_tbl = fit.results
    assert isinstance(fit_tbl, QTable)
    assert len(fit_tbl) == 1
    if fix_fwhm:
        assert 'fwhm_fit' not in fit_tbl.colnames
    else:
        assert 'fwhm_fit' in fit_tbl.colnames
        assert_allclose(fit_tbl['fwhm_fit'], fwhm)

    # Test with NaNs - will emit two warnings
    data[22, 29] = np.nan
    with pytest.warns(AstropyUserWarning) as record:
        fit = fit_2dgaussian(data, fwhm=3, fix_fwhm=fix_fwhm)
    # Check that both warnings were emitted
    assert len(record) == 2
    warning_msgs = [str(w.message) for w in record]
    assert any('fit_shape is None' in msg for msg in warning_msgs)
    assert any('nonfinite values' in msg for msg in warning_msgs)
    fit_tbl = fit.results
    assert isinstance(fit_tbl, QTable)
    assert len(fit_tbl) == 1

    # Test with NaNs and mask - only fit_shape warning
    data[22, 29] = np.nan
    mask = np.isnan(data)
    match = ('fit_shape is None, so the input data array is assumed to be '
             'a cutout image containing only one source')
    with pytest.warns(AstropyUserWarning, match=match):
        fit = fit_2dgaussian(data, fwhm=3, fix_fwhm=fix_fwhm, mask=mask)
    fit_tbl = fit.results
    assert isinstance(fit_tbl, QTable)
    assert len(fit_tbl) == 1


@pytest.mark.parametrize('dtype', [int, float])
@pytest.mark.parametrize('func', [fit_2dgaussian, fit_fwhm])
def test_fit_non_bool_mask(func, dtype):
    """
    Test that a nonboolean mask raises an error.
    """
    yy, xx = np.mgrid[0:31, 0:31]
    data = Gaussian2D(100, 15, 15, 3, 3)(xx, yy)
    mask = np.zeros(data.shape, dtype=dtype)
    match = 'mask must be a boolean array'
    with pytest.raises(TypeError, match=match):
        func(data, xypos=(15, 15), fit_shape=7, mask=mask)


def test_fit_2dgaussian_user_mask_with_nan():
    """
    Regression test that unmasked nonfinite values are merged into
    a user-provided mask.
    """
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:31, 0:31]
    data = Gaussian2D(100, 15, 15, 3, 3)(xx, yy)
    data += rng.normal(0, 0.1, data.shape)
    data[5, 5] = np.nan
    mask = np.zeros(data.shape, dtype=bool)
    mask[0, 0] = True
    # Expect exactly two warnings: fit_shape is None and unmasked
    # nonfinite values
    with pytest.warns(AstropyUserWarning) as record:
        fit = fit_2dgaussian(data, mask=mask, fix_fwhm=False)
    assert len(record) == 2
    warning_msgs = [str(w.message) for w in record]
    assert any('fit_shape is None' in msg for msg in warning_msgs)
    assert any('contains nonfinite values' in msg
               for msg in warning_msgs)
    assert_allclose(fit.results['x_fit'][0], 15.0, atol=0.1)


@pytest.mark.parametrize(('fix_fwhm', 'with_units'),
                         [(False, True), (True, False)])
def test_fit_2dgaussian_multiple(test_data, fix_fwhm, with_units):
    data, sources = test_data

    unit = u.nJy
    if with_units:
        data = data * unit

    xypos = list(zip(sources['x'], sources['y'], strict=True))
    fit = fit_2dgaussian(data, xypos=xypos, fit_shape=(5, 5),
                         fix_fwhm=fix_fwhm)
    fit_tbl = fit.results
    assert isinstance(fit_tbl, QTable)
    assert len(fit_tbl) == len(sources)
    if fix_fwhm:
        assert 'fwhm_fit' not in fit_tbl.colnames
    else:
        assert 'fwhm_fit' in fit_tbl.colnames
        assert_allclose(fit_tbl['fwhm_fit'], sources['fwhm'])

    # Test with zip instead of list
    xypos = zip(sources['x'], sources['y'], strict=True)
    fit2 = fit_2dgaussian(data, xypos=xypos, fit_shape=(5, 5),
                          fix_fwhm=fix_fwhm)
    fit_tbl2 = fit2.results
    assert isinstance(fit_tbl2, QTable)
    assert fit_tbl2.values_equal(fit_tbl)

    if with_units:
        for column in fit_tbl.colnames:
            if 'flux' in column:
                assert fit_tbl[column].unit == unit


@pytest.mark.parametrize('with_units', [False, True])
def test_fit_2dgaussian_no_overlap(test_data, with_units):
    """
    Test that a position whose fit region is off the image is flagged
    instead of raising an error.
    """
    data, sources = test_data
    if with_units:
        data = data * u.nJy
    xypos = [(sources['x'][0], sources['y'][0]), (200.0, 50.0)]
    fit = fit_2dgaussian(data, xypos=xypos, fit_shape=(5, 5),
                         fix_fwhm=False)
    fit_tbl = fit.results
    assert_allclose(fit_tbl['fwhm_fit'][0], sources['fwhm'][0])
    assert np.isnan(fit_tbl['fwhm_fit'][1])
    assert fit_tbl['flags'][0] == 0
    assert 'no_overlap' in decode_psf_flags(fit_tbl['flags'][1])

    fwhm = fit_fwhm(data, xypos=xypos, fit_shape=(5, 5))
    assert_allclose(fwhm[0], sources['fwhm'][0])
    assert np.isnan(fwhm[1])


def test_fit_2dgaussian_generator_xypos(test_data):
    """
    Test that xypos can be an iterator, such as a generator.
    """
    data, sources = test_data

    xypos = ((x, y) for x, y in zip(sources['x'], sources['y'],
                                    strict=True))
    fit = fit_2dgaussian(data, xypos=xypos, fit_shape=(5, 5))
    fit_tbl = fit.results
    assert isinstance(fit_tbl, QTable)
    assert len(fit_tbl) == len(sources)


def test_fit_2dgaussian_fit_shape_none_single():
    """
    Test fit_2dgaussian with fit_shape=None for a single source.

    Should emit a warning and use the data shape (adjusted to odd).
    """
    yy, xx = np.mgrid[:50, :50]  # Even shape
    fwhm = 3.0
    model = CircularGaussianPRF(x_0=25.0, y_0=25.0, fwhm=fwhm)
    data = model(xx, yy)

    match = ('fit_shape is None, so the input data array is assumed to be '
             'a cutout image containing only one source')
    with pytest.warns(AstropyUserWarning, match=match):
        fit = fit_2dgaussian(data, fit_shape=None, fix_fwhm=False)

    fit_tbl = fit.results
    assert isinstance(fit_tbl, QTable)
    assert len(fit_tbl) == 1
    assert_allclose(fit_tbl['fwhm_fit'], fwhm, rtol=0.01)


def test_fit_2dgaussian_fit_shape_none_single_odd():
    """
    Test fit_2dgaussian with fit_shape=None for single source with odd
    shape.

    Should emit a warning and use the data shape unchanged.
    """
    yy, xx = np.mgrid[:51, :51]  # Odd shape
    fwhm = 3.123
    model = CircularGaussianPRF(x_0=25.0, y_0=25.0, fwhm=fwhm)
    data = model(xx, yy)

    match = ('fit_shape is None, so the input data array is assumed to be '
             'a cutout image containing only one source')
    with pytest.warns(AstropyUserWarning, match=match):
        fit = fit_2dgaussian(data, fit_shape=None, fix_fwhm=False)

    fit_tbl = fit.results
    assert isinstance(fit_tbl, QTable)
    assert len(fit_tbl) == 1
    assert_allclose(fit_tbl['fwhm_fit'], fwhm, rtol=0.01)


def test_fit_2dgaussian_fit_shape_none_multiple():
    """
    Test fit_2dgaussian raises ValueError with fit_shape=None for
    multiple sources.
    """
    yy, xx = np.mgrid[:51, :51]
    model1 = CircularGaussianPRF(x_0=20.0, y_0=20.0, fwhm=3.0, flux=100)
    model2 = CircularGaussianPRF(x_0=30.0, y_0=30.0, fwhm=3.0, flux=100)
    data = model1(xx, yy) + model2(xx, yy)

    xypos = [(20.0, 20.0), (30.0, 30.0)]

    match = ('fit_shape is required when fitting multiple sources')
    with pytest.raises(ValueError, match=match):
        fit_2dgaussian(data, xypos=xypos, fit_shape=None)


def test_fit_fwhm_single():
    yy, xx = np.mgrid[:51, :51]
    fwhm0 = 3.123
    model = CircularGaussianPRF(x_0=22.17, y_0=28.87, fwhm=fwhm0)
    data = model(xx, yy)

    # fit_fwhm emits the fit_shape warning again
    match = ('fit_shape is None, so the input data array is assumed to be '
             'a cutout image containing only one source')
    with pytest.warns(AstropyUserWarning, match=match):
        fwhm = fit_fwhm(data, fwhm=3)
    assert isinstance(fwhm, np.ndarray)
    assert len(fwhm) == 1
    assert_allclose(fwhm, fwhm0)

    # Test warning message for convergence issues - flat data should also
    # emit the fit_shape warning since fit_shape=None
    with pytest.warns(AstropyUserWarning) as record:
        fwhm = fit_fwhm(np.zeros(data.shape) + 1)
    # Should get at least the fit_shape warning
    assert len(record) >= 1
    warning_msgs = [str(w.message) for w in record]
    assert any('fit_shape is None' in msg for msg in warning_msgs)
    assert len(fwhm) == 1


def test_fit_fwhm_convergence_warning_not_swallowed():
    """
    Test that the convergence warning is emitted even when the
    fit_shape warning also fired.
    """
    data = np.ones((25, 25))
    with pytest.warns(AstropyUserWarning) as record:
        fit_fwhm(data)
    warning_msgs = [str(w.message) for w in record]
    assert any('fit_shape is None' in msg for msg in warning_msgs)

    # Only the fit_fwhm convergence message is emitted, not the
    # PSFPhotometry one that refers to the results table
    convergence_msgs = [msg for msg in warning_msgs
                        if 'may not have converged' in msg]
    assert len(convergence_msgs) == 1
    assert '"xypos" and "fit_shape"' in convergence_msgs[0]


def test_fit_2dgaussian_convergence_warning():
    """
    Test that fit_2dgaussian emits the PSFPhotometry convergence
    warning.
    """
    data = np.ones((25, 25))
    match = 'check the "flags" column in the output table'
    with pytest.warns(AstropyUserWarning, match=match):
        fit_2dgaussian(data, fit_shape=25, fix_fwhm=False)


@pytest.mark.parametrize('with_units', [False, True])
def test_fit_fwhm_multiple(test_data, with_units):
    data, sources = test_data

    unit = u.nJy
    if with_units:
        data = data * unit

    xypos = list(zip(sources['x'], sources['y'], strict=True))
    fwhms = fit_fwhm(data, xypos=xypos, fit_shape=(5, 5))
    assert isinstance(fwhms, np.ndarray)
    assert len(fwhms) == len(sources)
    assert_allclose(fwhms, sources['fwhm'])


def test_fit_fwhm_fit_shape_none(test_data):
    data, sources = test_data
    xypos = (sources['x'][0], sources['y'][0])

    match = ('fit_shape is None, so the input data array is assumed to be '
             'a cutout image')
    with pytest.warns(AstropyUserWarning, match=match):
        fit_fwhm(data, xypos=xypos, fit_shape=None)


def test_interpolate_missing_data():
    data = np.arange(100).reshape(10, 10)
    mask = np.zeros_like(data, dtype=bool)
    mask[5, 5] = True

    data_int = _interpolate_missing_data(data, mask, method='nearest')
    # The 4 nearest unmasked neighbors are all equidistant (distance=1).
    # KD-tree tie-breaking is platform-dependent (e.g., win_arm64 picks
    # 45).
    assert data_int[5, 5] in (45, 54, 56, 65)

    data_int = _interpolate_missing_data(data, mask, method='cubic')
    assert 54 <= data_int[5, 5] <= 56

    match = 'data must be a 2D array'
    with pytest.raises(ValueError, match=match):
        _interpolate_missing_data(np.arange(10), mask)

    match = 'mask must have the same shape as data'
    with pytest.raises(ValueError, match=match):
        _interpolate_missing_data(data, mask[1:, :])

    match = 'Unsupported interpolation method'
    with pytest.raises(ValueError, match=match):
        _interpolate_missing_data(data, mask, method='invalid')


def test_interpolate_missing_data_edge_pixels():
    """
    Test that edge pixels are always filled with cubic interpolation.
    """
    data = np.arange(100, dtype=float).reshape(10, 10)
    mask = np.zeros_like(data, dtype=bool)

    # Mask corner and edge pixels where cubic interpolation typically
    # fails
    mask[0, 0] = True  # corner
    mask[0, 5] = True  # top edge
    mask[9, 9] = True  # corner
    mask[5, 9] = True  # right edge

    data_int = _interpolate_missing_data(data, mask, method='cubic')

    # All masked pixels should be filled (no NaN values)
    assert np.all(np.isfinite(data_int))
    assert not np.any(np.isnan(data_int[mask]))


def test_interpolate_missing_data_no_mask():
    """
    Test that data is returned unchanged when no pixels are masked.
    """
    data = np.arange(100, dtype=float).reshape(10, 10)
    mask = np.zeros_like(data, dtype=bool)

    data_int = _interpolate_missing_data(data, mask, method='cubic')
    assert np.array_equal(data, data_int)


def test_interpolate_missing_data_all_masked():
    """
    Test that all-masked data returns NaN array.
    """
    data = np.arange(100, dtype=float).reshape(10, 10)
    mask = np.ones_like(data, dtype=bool)  # All pixels masked

    data_int = _interpolate_missing_data(data, mask, method='cubic')

    # All values should be NaN when all data is masked
    assert np.all(np.isnan(data_int))

    # Same for nearest-neighbor method
    data_int = _interpolate_missing_data(data, mask, method='nearest')
    assert np.all(np.isnan(data_int))


def test_interpolate_missing_data_int_input():
    """
    Test that integer input data is interpolated in float.
    """
    data = np.arange(100).reshape(10, 10)
    mask = np.ones_like(data, dtype=bool)  # All pixels masked

    data_int = _interpolate_missing_data(data, mask, method='cubic')
    assert np.all(np.isnan(data_int))

    # A masked corner pixel must be filled with a finite value
    # derived from its neighbors
    mask = np.zeros_like(data, dtype=bool)
    mask[0, 0] = True
    data_int = _interpolate_missing_data(data, mask, method='cubic')
    assert np.isfinite(data_int[0, 0])
    assert 1 <= data_int[0, 0] <= 11


def test_validate_psf_model():
    model = np.arange(10)

    match = 'psf_model must be an Astropy Model subclass'
    with pytest.raises(TypeError, match=match):
        _validate_psf_model(model)

    match = 'psf_model must be two-dimensional'
    model = Gaussian1D()
    with pytest.raises(ValueError, match=match):
        _validate_psf_model(model)

    match = 'psf_model must be two-dimensional'
    model = Identity(2)  # 2 inputs, but also 2 outputs
    with pytest.raises(ValueError, match=match):
        _validate_psf_model(model)


def test_get_psf_model_main_params():
    model = CircularGaussianPRF(fwhm=1.0)
    params = _get_psf_model_main_params(model)
    assert len(params) == 3
    assert params == ('x_0', 'y_0', 'flux')

    match = 'Invalid PSF model - could not find PSF parameter names'
    model = Gaussian2D()
    with pytest.raises(ValueError, match=match):
        _get_psf_model_main_params(model)

    set_params = ('x_mean', 'y_mean', 'amplitude')
    model.x_name = set_params[0]
    model.y_name = set_params[1]
    model.flux_name = set_params[2]
    params = _get_psf_model_main_params(model)
    assert len(params) == 3
    assert params == set_params


def test_fit_2dgaussian_flux_init_excludes_masked_pixels():
    """
    Regression test that the initial flux estimate excludes pixels
    masked by the user mask.
    """
    yy, xx = np.mgrid[0:31, 0:31]
    data = CircularGaussianPRF(flux=50, x_0=15, y_0=15, fwhm=3.1)(xx, yy)
    data[15, 14] = 1e7
    mask = np.zeros(data.shape, dtype=bool)
    mask[15, 14] = True
    fit = fit_2dgaussian(data, xypos=(15, 15), fit_shape=7, mask=mask,
                         fix_fwhm=False)
    assert fit.results['flux_init'][0] < 100.0
    assert_allclose(fit.results['flux_fit'][0], 50.0, rtol=0.01)
    assert_allclose(fit.results['fwhm_fit'][0], 3.1, atol=0.01)


@pytest.mark.parametrize('masked_cls', [np.ma.MaskedArray, Masked])
def test_fit_masked_array(masked_cls):
    """
    Test that the mask of a masked array input is combined with the
    input mask in fit_2dgaussian and fit_fwhm.
    """
    yy, xx = np.mgrid[0:31, 0:31]
    data = CircularGaussianPRF(flux=50, x_0=15, y_0=15, fwhm=3.1)(xx, yy)
    data[15, 14] = 1e7
    data[16, 16] = 1e7
    mask1 = np.zeros(data.shape, dtype=bool)
    mask1[15, 14] = True
    mask2 = np.zeros(data.shape, dtype=bool)
    mask2[16, 16] = True
    data_ma = masked_cls(data, mask=mask1)
    kwargs = {'xypos': (15, 15), 'fit_shape': 7}

    fit0 = fit_2dgaussian(data, mask=mask1 | mask2, fix_fwhm=False,
                          **kwargs)
    fit1 = fit_2dgaussian(data_ma, mask=mask2, fix_fwhm=False, **kwargs)
    for col in ('flux_init', 'flux_fit', 'fwhm_fit', 'n_pixels_fit'):
        assert_allclose(fit1.results[col], fit0.results[col])
    assert_allclose(fit1.results['flux_fit'][0], 50.0, rtol=0.01)

    fwhm0 = fit_fwhm(data, mask=mask1 | mask2, **kwargs)
    fwhm1 = fit_fwhm(data_ma, mask=mask2, **kwargs)
    assert_allclose(fwhm1, fwhm0)
    assert_allclose(fwhm1, 3.1, atol=0.01)


def test_fit_fwhm_reemits_other_warnings():
    """
    Regression test that fit_fwhm passes on nonconvergence warnings
    verbatim instead of replacing them with a false convergence
    warning.
    """
    yy, xx = np.mgrid[0:31, 0:31]
    data = CircularGaussianPRF(flux=50, x_0=15, y_0=15, fwhm=3.1)(xx, yy)
    data[0, 0] = np.nan
    match = 'Input data contains nonfinite values'
    with pytest.warns(AstropyUserWarning, match=match) as record:
        fwhm = fit_fwhm(data, xypos=(15, 15), fit_shape=7)
    assert_allclose(fwhm[0], 3.1, atol=0.01)
    messages = [str(w.message) for w in record]
    assert not any('may not have converged' in msg for msg in messages)


@pytest.mark.parametrize('bad_geometry', ['two_pixels', 'collinear'])
def test_interpolate_missing_data_degenerate_geometry(bad_geometry):
    """
    Regression test that cubic interpolation falls back to nearest
    neighbor when too few or collinear valid pixels remain.
    """
    data = np.ones((5, 5))
    mask = np.ones(data.shape, dtype=bool)
    if bad_geometry == 'two_pixels':
        mask[0, 0] = mask[4, 4] = False
    else:
        mask[2, :] = False
    result = _interpolate_missing_data(data, mask, method='cubic')
    assert np.all(np.isfinite(result))


@pytest.mark.parametrize(('obj', 'expected'), [
    (PSFPhotometry, ("``'x_fit'``", "``'x_peak'``.")),
    (IterativePSFPhotometry, ("``'x_fit'``", "``'x_peak'``.")),
    (PSFPhotometry.__call__, ("* ``'x_fit'``", "* ``'y_fit'``",
                              "* ``'flux_fit'``", "``'kron_flux'``.")),
    (IterativePSFPhotometry.__call__, ("* ``'x_fit'``", "* ``'y_fit'``",
                                       "* ``'flux_fit'``",
                                       "``'kron_flux'``.")),
    (extract_stars, ("``'x_fit'``", "``'x_peak'``.")),
])
def test_column_name_docstrings(obj, expected):
    """
    Test that the column name placeholders are filled in the docstrings.
    """
    assert '_colname' not in obj.__doc__
    for text in expected:
        assert text in obj.__doc__


def test_column_name_docstrings_no_docstring():
    """
    Test that an object without a docstring (e.g., with ``python -OO``)
    is not changed.
    """
    def func():
        pass

    assert _update_colname_docstring(func) is func
    assert func.__doc__ is None
