# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the iterative module.
"""


import warnings

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.modeling.fitting import TRFLSQFitter
from astropy.modeling.models import Const2D, Gaussian2D
from astropy.nddata import NDData, StdDevUncertainty
from astropy.table import QTable, Table
from astropy.utils.exceptions import AstropyUserWarning
from astropy.wcs import WCS
from numpy.testing import assert_allclose, assert_equal

from photutils.background import LocalBackground, MMMBackground
from photutils.datasets import make_model_image, make_noise_image, make_wcs
from photutils.detection import DAOStarFinder
from photutils.psf import (CircularGaussianPRF, GaussianPRF,
                           IterativePSFPhotometry, SourceGrouper,
                           make_psf_model_image)
from photutils.psf.flags import decode_psf_flags
from photutils.utils import pixel_to_sky_covariance
from photutils.utils.exceptions import (NoDetectionsWarning,
                                        PhotutilsDeprecationWarning)


@pytest.fixture(name='test_data')
def fixture_test_data():
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    model_shape = (9, 9)
    n_sources = 10
    shape = (101, 101)
    data, true_params = make_psf_model_image(shape, psf_model, n_sources,
                                             model_shape=model_shape,
                                             flux=(500, 700),
                                             min_separation=10, seed=0)
    noise = make_noise_image(data.shape, mean=0, stddev=1, seed=0)
    data += noise
    error = np.ones(data.shape)

    return data, error, true_params


def make_mock_finder(x_col, y_col):
    def finder(data, *, mask=None):  # noqa: ARG001
        source_table = Table()
        source_table[x_col] = [25.1]
        source_table[y_col] = [24.9]
        return source_table
    return finder


FINDER_COLUMN_NAMES = [
    ('x', 'y'),
    ('x_init', 'y_init'),
    ('xcentroid', 'ycentroid'),
    ('x_centroid', 'y_centroid'),
    ('xpos', 'ypos'),
    ('x_peak', 'y_peak'),
    ('xcen', 'ycen'),
    ('x_fit', 'y_fit'),
    ('xcenter', 'ycenter'),
    ('x_center', 'y_center'),
    ('x_invalid', 'y_invalid'),
]


@pytest.mark.parametrize('mode', ['new', 'all'])
def test_iterative_psf_photometry_compound(mode):
    x_stddev = y_stddev = 1.7
    amplitude = 1.0 / (2.0 * np.pi * x_stddev * y_stddev)
    psf_model = Gaussian2D(amplitude=amplitude, x_mean=0, y_mean=0,
                           x_stddev=x_stddev,
                           y_stddev=y_stddev) * Const2D(1.0)
    psf_model.x_name = 'x_mean_0'
    psf_model.y_name = 'y_mean_0'
    psf_model.flux_name = 'amplitude_1'
    psf_model.amplitude_0.fixed = True
    psf_model.theta_0.fixed = True

    other_params = {psf_model.flux_name: (500, 700)}

    model_shape = (9, 9)
    n_sources = 10
    shape = (101, 101)
    data, true_params = make_psf_model_image(shape, psf_model, n_sources,
                                             model_shape=model_shape,
                                             **other_params,
                                             min_separation=10, seed=0)
    noise = make_noise_image(data.shape, mean=0, stddev=1, seed=0)
    data += noise
    error = np.ones(data.shape)

    init_params = QTable()
    init_params['x'] = [54, 29, 80]
    init_params['y'] = [8, 26, 29]
    fit_shape = (5, 5)
    finder = DAOStarFinder(6.0, 3.0)
    grouper = SourceGrouper(min_separation=2)

    psfphot = IterativePSFPhotometry(psf_model, fit_shape, finder=finder,
                                     grouper=grouper, aperture_radius=4,
                                     sub_shape=fit_shape,
                                     mode=mode, maxiters=2)
    phot = psfphot(data, error=error, init_params=init_params)
    assert isinstance(phot, QTable)
    assert len(phot) == len(true_params)

    cols = ('x_stddev_0', 'y_stddev_0')
    suffixes = ('_init', '_fit', '_err')
    colnames = [col + suffix for suffix in suffixes for col in cols]
    for colname in colnames:
        assert colname in phot.colnames

    # Test model and residual images
    psf_shape = (9, 9)
    model1 = psfphot.make_model_image(data.shape, psf_shape=psf_shape,
                                      include_local_bkg=False)
    resid1 = psfphot.make_residual_image(data, psf_shape=psf_shape,
                                         include_local_bkg=False)
    model2 = psfphot.make_model_image(data.shape, psf_shape=psf_shape,
                                      include_local_bkg=True)
    resid2 = psfphot.make_residual_image(data, psf_shape=psf_shape,
                                         include_local_bkg=True)
    assert model1.shape == data.shape
    assert model2.shape == data.shape
    assert resid1.shape == data.shape
    assert resid2.shape == data.shape
    assert_equal(data - model1, resid1)
    assert_equal(data - model2, resid2)

    # Test with init_params
    init_params = psfphot.fit_results[-1].results_to_init_params()
    phot = psfphot(data, error=error, init_params=init_params)
    assert isinstance(phot, QTable)
    assert len(phot) == len(true_params)

    cols = ('x_stddev_0', 'y_stddev_0')
    suffixes = ('_init', '_fit', '_err')
    colnames = [col + suffix for suffix in suffixes for col in cols]
    for colname in colnames:
        assert colname in phot.colnames


def test_iterative_psf_photometry_mode_new(test_data):
    data, error, sources = test_data

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    bkgstat = MMMBackground()
    local_bkg_estimator = LocalBackground(5, 10, bkg_estimator=bkgstat)
    finder = DAOStarFinder(10.0, 2.0)

    init_params = QTable()
    init_params['x'] = [54, 29, 80]
    init_params['y'] = [8, 26, 29]
    psfphot = IterativePSFPhotometry(psf_model, fit_shape, finder=finder,
                                     mode='new',
                                     local_bkg_estimator=local_bkg_estimator,
                                     aperture_radius=4)
    phot = psfphot(data, error=error, init_params=init_params)
    cols = ['id', 'group_id', 'group_size', 'iter_detected', 'local_bkg']
    assert phot.colnames[:5] == cols
    assert len(psfphot.fit_results) == 2

    assert 'iter_detected' in phot.colnames
    assert len(phot) == len(sources)

    resid_data = psfphot.make_residual_image(data, psf_shape=fit_shape)
    assert isinstance(resid_data, np.ndarray)
    assert resid_data.shape == data.shape

    nddata = NDData(data)
    resid_nddata = psfphot.make_residual_image(nddata, psf_shape=fit_shape)
    assert isinstance(resid_nddata, NDData)
    assert resid_nddata.data.shape == data.shape

    # Test that repeated calls reset the results
    phot = psfphot(data, error=error, init_params=init_params)
    assert len(psfphot.fit_results) == 2

    # Test NDData without units
    uncertainty = StdDevUncertainty(error)
    nddata = NDData(data, uncertainty=uncertainty)
    phot0 = psfphot(nddata, init_params=init_params)
    colnames = ('flux_init', 'flux_fit', 'flux_err', 'local_bkg')
    for col in colnames:
        assert_allclose(phot0[col], phot[col])
    resid_nddata = psfphot.make_residual_image(nddata, psf_shape=fit_shape)
    assert isinstance(resid_nddata, NDData)
    assert_equal(resid_nddata.data, resid_data)

    # Test with units and mode='new'
    unit = u.Jy
    finder_units = DAOStarFinder(10.0 * unit, 2.0)
    psfphot = IterativePSFPhotometry(psf_model, fit_shape,
                                     finder=finder_units, mode='new',
                                     local_bkg_estimator=local_bkg_estimator,
                                     aperture_radius=4)

    phot2 = psfphot(data << unit, error=error << unit, init_params=init_params)
    assert phot2['flux_fit'].unit == unit
    colnames = ('flux_init', 'flux_fit', 'flux_err', 'local_bkg')
    for col in colnames:
        assert phot2[col].unit == unit
        assert_allclose(phot2[col].value, phot[col])

    # Test NDData with units
    uncertainty = StdDevUncertainty(error << unit)
    nddata = NDData(data << unit, uncertainty=uncertainty)
    phot3 = psfphot(nddata, init_params=init_params)
    colnames = ('flux_init', 'flux_fit', 'flux_err', 'local_bkg')
    for col in colnames:
        assert phot3[col].unit == unit
        assert_allclose(phot3[col].value, phot2[col].value)
    resid_nddata = psfphot.make_residual_image(nddata, psf_shape=fit_shape)
    assert isinstance(resid_nddata, NDData)
    assert resid_nddata.unit == unit

    # Test return None if no stars are found on first iteration
    finder = DAOStarFinder(1000.0, 2.0)
    psfphot = IterativePSFPhotometry(psf_model, fit_shape, finder=finder,
                                     mode='new',
                                     local_bkg_estimator=local_bkg_estimator,
                                     aperture_radius=4)
    match = 'No sources were found'
    with pytest.warns(NoDetectionsWarning, match=match):
        phot = psfphot(data, error=error)
    assert phot is None


def test_iterative_psf_photometry_mode_all():
    sources = QTable()
    sources['x_0'] = [50, 45, 55, 27, 22, 77, 82]
    sources['y_0'] = [50, 52, 48, 27, 30, 77, 79]
    sources['flux'] = [1000, 100, 50, 1000, 100, 1000, 100]

    shape = (101, 101)
    psf_model = CircularGaussianPRF(flux=500, fwhm=9.4)
    psf_shape = (41, 41)
    data = make_model_image(shape, psf_model, sources, model_shape=psf_shape)

    fit_shape = (5, 5)
    finder = DAOStarFinder(0.2, fwhm=6.0, min_separation=0)
    sub_shape = psf_shape
    grouper = SourceGrouper(10)
    psfphot = IterativePSFPhotometry(psf_model, fit_shape, finder=finder,
                                     grouper=grouper, aperture_radius=4,
                                     sub_shape=sub_shape, mode='all',
                                     maxiters=3)
    phot = psfphot(data)
    cols = ['id', 'group_id', 'group_size', 'iter_detected', 'local_bkg']
    assert phot.colnames[:5] == cols

    assert len(phot) == 7
    assert_equal(phot['group_id'], [1, 2, 3, 1, 2, 2, 3])
    assert_equal(phot['iter_detected'], [1, 1, 1, 2, 2, 2, 2])
    assert_allclose(phot['flux_fit'], [1000, 1000, 1000, 100, 50, 100, 100])

    resid = psfphot.make_residual_image(data, psf_shape=sub_shape)
    assert_allclose(resid, 0, atol=1e-6)

    match = "mode must be 'new' or 'all'"
    with pytest.raises(ValueError, match=match):
        psfphot = IterativePSFPhotometry(psf_model, fit_shape, finder=finder,
                                         grouper=grouper, aperture_radius=4,
                                         sub_shape=sub_shape, mode='invalid')

    match = "grouper must be input for the 'all' mode"
    with pytest.raises(ValueError, match=match):
        psfphot = IterativePSFPhotometry(psf_model, fit_shape, finder=finder,
                                         grouper=None, aperture_radius=4,
                                         sub_shape=sub_shape, mode='all')

    # Test with units and mode='all'
    unit = u.Jy
    finderu = DAOStarFinder(0.2 * unit, fwhm=6.0, min_separation=0)
    psfphotu = IterativePSFPhotometry(psf_model, fit_shape, finder=finderu,
                                      grouper=grouper, aperture_radius=4,
                                      sub_shape=sub_shape, mode='all',
                                      maxiters=3)
    phot2 = psfphotu(data << unit)
    assert len(phot2) == 7
    assert_equal(phot2['group_id'], [1, 2, 3, 1, 2, 2, 3])
    assert_equal(phot2['iter_detected'], [1, 1, 1, 2, 2, 2, 2])
    colnames = ('flux_init', 'flux_fit', 'flux_err', 'local_bkg')
    for col in colnames:
        assert phot2[col].unit == unit
        assert_allclose(phot2[col].value, phot[col])

    # Test NDData with units
    nddata = NDData(data * unit)
    phot3 = psfphotu(nddata)
    colnames = ('flux_init', 'flux_fit', 'flux_err', 'local_bkg')
    for col in colnames:
        assert phot3[col].unit == unit
        assert_allclose(phot3[col].value, phot[col])
    resid_nddata = psfphotu.make_residual_image(nddata, psf_shape=fit_shape)
    assert isinstance(resid_nddata, NDData)
    assert resid_nddata.unit == unit


def test_iterative_mode_all_local_bkg_init_flux():
    """
    Test that the initial flux of a source found in a later iteration
    of mode='all' has the local background subtracted over the aperture
    area.
    """
    model = CircularGaussianPRF(fwhm=3)
    sources = Table({'x_0': [30.0, 34.5], 'y_0': [30.0, 30.0],
                     'flux': [5000.0, 800.0]})
    data = make_model_image((61, 61), model, sources, model_shape=(31, 31))
    data += make_noise_image(data.shape, mean=0, stddev=0.05, seed=0)
    bkg_level = 5.0
    local_bkg_estimator = LocalBackground(12, 18,
                                          bkg_estimator=MMMBackground())

    init_fluxes = []
    for level, estimator in ((0.0, None), (bkg_level, local_bkg_estimator)):
        psfphot = IterativePSFPhotometry(model, (7, 7),
                                         finder=DAOStarFinder(20.0, 3.0),
                                         grouper=SourceGrouper(10),
                                         aperture_radius=5,
                                         local_bkg_estimator=estimator,
                                         mode='all', maxiters=2)
        phot = psfphot(data + level)
        assert_equal(phot['iter_detected'], [1, 2])
        assert_allclose(phot['flux_fit'], sources['flux'], rtol=2e-3)
        init_params = psfphot.fit_results[1].init_params
        init_fluxes.append(init_params['flux_init'][1])

    # The initial flux does not depend on a constant background level
    assert_allclose(init_fluxes[1], init_fluxes[0], rtol=0.01)


def test_iterative_mode_all_local_bkg_units():
    """
    Test mode='all' with a local_bkg_estimator and data with units when
    a source is found in a later iteration.

    The results must match those for the same data without units.
    """
    model = CircularGaussianPRF(fwhm=3)
    sources = Table({'x_0': [30.0, 34.5], 'y_0': [30.0, 30.0],
                     'flux': [5000.0, 800.0]})
    data = make_model_image((61, 61), model, sources, model_shape=(31, 31))
    data += make_noise_image(data.shape, mean=5.0, stddev=0.05, seed=0)
    local_bkg_estimator = LocalBackground(12, 18,
                                          bkg_estimator=MMMBackground())

    unit = u.Jy
    results = []
    for data_unit in (1, unit):
        psfphot = IterativePSFPhotometry(
            model, (7, 7), finder=DAOStarFinder(20.0 * data_unit, 3.0),
            grouper=SourceGrouper(10), aperture_radius=5,
            local_bkg_estimator=local_bkg_estimator, mode='all',
            maxiters=2)
        phot = psfphot(data * data_unit)
        assert_equal(phot['iter_detected'], [1, 2])
        init_params = psfphot.fit_results[1].init_params
        results.append((phot, init_params))

    (phot, init_params), (phot_unit, init_params_unit) = results
    for col in ('flux_init', 'flux_fit', 'flux_err', 'local_bkg'):
        assert phot_unit[col].unit == unit
        assert_allclose(phot_unit[col].value, phot[col])
    assert init_params_unit['flux_init'].unit == unit
    assert_allclose(init_params_unit['flux_init'].value,
                    init_params['flux_init'])


def test_iterative_psf_photometry_mode_all_local_bkg():
    """
    Test mode='all' with a local_bkg_estimator, which is used to
    estimate the local background of sources detected in later
    iterations.
    """
    sources = QTable()
    sources['x_0'] = [50, 45, 55, 27, 22, 77, 82]
    sources['y_0'] = [50, 52, 48, 27, 30, 77, 79]
    sources['flux'] = [1000, 100, 50, 1000, 100, 1000, 100]

    shape = (101, 101)
    psf_model = CircularGaussianPRF(flux=500, fwhm=9.4)
    psf_shape = (41, 41)
    data = make_model_image(shape, psf_model, sources, model_shape=psf_shape)

    fit_shape = (5, 5)
    finder = DAOStarFinder(0.2, fwhm=6.0, min_separation=0)
    grouper = SourceGrouper(10)
    bkgstat = MMMBackground()
    local_bkg_estimator = LocalBackground(15, 20, bkg_estimator=bkgstat)
    psfphot = IterativePSFPhotometry(psf_model, fit_shape, finder=finder,
                                     grouper=grouper, aperture_radius=4,
                                     sub_shape=psf_shape, mode='all',
                                     local_bkg_estimator=local_bkg_estimator,
                                     maxiters=3)
    phot = psfphot(data)

    assert 'local_bkg' in phot.colnames
    assert np.max(phot['iter_detected']) == 2
    assert np.all(np.isfinite(phot['local_bkg']))


def make_one_shot_finder(x, y):
    """
    Make a mock finder that detects one source on the first call and
    nothing on subsequent calls.
    """
    state = {'called': False}

    def finder(data, *, mask=None):  # noqa: ARG001
        if state['called']:
            return None
        state['called'] = True
        tbl = QTable()
        tbl['x'] = [x]
        tbl['y'] = [y]
        return tbl

    return finder


def test_mode_all_invalid_source():
    """
    Regression test for mode='all' when an earlier iteration
    produced a nonfinite fit (the invalid row is dropped and
    iter_detected must stay aligned).
    """
    sources = QTable()
    sources['x_0'] = [30.0, 70.0, 50.0]
    sources['y_0'] = [30.0, 70.0, 50.0]
    sources['flux'] = [500.0, 300.0, 200.0]
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    data = make_model_image((101, 101), psf_model, sources,
                            model_shape=(9, 9))
    init_params = QTable()
    init_params['x'] = [30.0, 70.0, 1000.0]
    init_params['y'] = [30.0, 70.0, 1000.0]
    psfphot = IterativePSFPhotometry(
        psf_model, (5, 5), finder=make_one_shot_finder(50.0, 50.0),
        grouper=SourceGrouper(min_separation=5), aperture_radius=4,
        mode='all', maxiters=2, sub_shape=(5, 5))
    phot = psfphot(data, init_params=init_params)
    assert len(phot) == 3
    assert 'iter_detected' in phot.colnames
    assert_equal(phot['iter_detected'], [1, 1, 2])
    assert_allclose(phot['flux_fit'], [500.0, 300.0, 200.0],
                    rtol=0.01)


def test_mode_all_carries_local_bkg():
    """
    Regression test that user-supplied local_bkg persists across
    mode='all' iterations.
    """
    sources = QTable()
    sources['x_0'] = [30.0, 70.0, 50.0]
    sources['y_0'] = [30.0, 70.0, 50.0]
    sources['flux'] = [500.0, 300.0, 200.0]
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    data = make_model_image((101, 101), psf_model, sources,
                            model_shape=(9, 9)) + 5.0

    init_params = QTable()
    init_params['x'] = [30.0, 70.0]
    init_params['y'] = [30.0, 70.0]
    init_params['local_bkg'] = [5.0, 5.0]
    psfphot = IterativePSFPhotometry(
        psf_model, (5, 5), finder=make_one_shot_finder(50.0, 50.0),
        grouper=SourceGrouper(min_separation=5), aperture_radius=4,
        mode='all', maxiters=3, sub_shape=(5, 5))
    phot = psfphot(data, init_params=init_params)
    assert_allclose(phot['local_bkg'][:2], [5.0, 5.0])
    assert_allclose(phot['flux_fit'][:2], [500.0, 300.0], rtol=0.01)


def test_image_methods_after_no_detections(test_data):
    """
    Regression test that the image methods raise a clear error after
    a run in which no sources were detected.
    """
    data, _, _ = test_data
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    finder = DAOStarFinder(1e6, 2.0)
    psfphot = IterativePSFPhotometry(psf_model, (5, 5), finder=finder,
                                     aperture_radius=4)
    with pytest.warns(NoDetectionsWarning):
        result = psfphot(data)
    assert result is None

    match = 'No results available'
    with pytest.raises(ValueError, match=match):
        psfphot.make_model_image((25, 25))
    with pytest.raises(ValueError, match=match):
        psfphot.make_residual_image(data)


def test_empty_finder_table_stops_iteration():
    """
    Regression test that a callable finder returning a zero-row table
    stops the iteration cleanly.
    """
    sources = QTable()
    sources['x_0'] = [30.0, 70.0]
    sources['y_0'] = [30.0, 70.0]
    sources['flux'] = [500.0, 300.0]
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    data = make_model_image((101, 101), psf_model, sources,
                            model_shape=(9, 9))

    def finder(data, *, mask=None):  # noqa: ARG001
        tbl = QTable()
        tbl['x'] = np.array([], dtype=float)
        tbl['y'] = np.array([], dtype=float)
        return tbl

    init_params = QTable()
    init_params['x'] = [30.0, 70.0]
    init_params['y'] = [30.0, 70.0]
    psfphot = IterativePSFPhotometry(psf_model, (5, 5), finder=finder,
                                     aperture_radius=4, maxiters=3,
                                     sub_shape=(5, 5))
    phot = psfphot(data, init_params=init_params)
    assert len(phot) == 2
    assert_equal(phot['iter_detected'], [1, 1])


def test_iterative_methods(test_data):
    data, error, sources = test_data

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(10.0, 2.0)

    init_params = QTable()
    init_params['x'] = [54, 29, 80]
    init_params['y'] = [8, 26, 29]
    psfphot = IterativePSFPhotometry(psf_model, fit_shape, finder=finder,
                                     mode='new',
                                     aperture_radius=4)

    match = 'No results available. Please run the IterativePSFPhotometry'
    with pytest.raises(ValueError, match=match):
        psfphot.make_model_image(data.shape)
    with pytest.raises(ValueError, match=match):
        psfphot.make_residual_image(data)

    phot = psfphot(data, error=error, init_params=init_params)
    cols = ['id', 'group_id', 'group_size', 'iter_detected', 'local_bkg']
    assert phot.colnames[:5] == cols
    assert len(psfphot.fit_results) == 2

    init_params = psfphot.results_to_init_params()
    assert isinstance(init_params, QTable)
    assert len(init_params) == len(sources)

    model_params = psfphot.results_to_model_params()
    assert isinstance(model_params, QTable)
    assert len(model_params) == len(sources)


def test_iterative_psf_photometry_overlap():
    """
    Regression test for #1769.

    A ValueError should not be raised for no overlap.
    """
    fwhm = 3.5
    psf_model = CircularGaussianPRF(flux=1, fwhm=fwhm)
    data, _ = make_psf_model_image((150, 150), psf_model, n_sources=300,
                                   model_shape=(11, 11), flux=(50, 100),
                                   min_separation=1, seed=0)
    noise = make_noise_image(data.shape, mean=0, stddev=0.01, seed=0)
    data += noise
    error = np.abs(noise)
    slc = (slice(0, 50), slice(0, 50))
    data = data[slc]
    error = error[slc]

    daofinder = DAOStarFinder(threshold=0.5, fwhm=fwhm, min_separation=0)
    grouper = SourceGrouper(min_separation=1.3 * fwhm)
    fitter = TRFLSQFitter()
    fit_shape = (5, 5)
    sub_shape = fit_shape
    psfphot = IterativePSFPhotometry(psf_model, fit_shape=fit_shape,
                                     finder=daofinder, mode='all',
                                     grouper=grouper, maxiters=2,
                                     sub_shape=sub_shape,
                                     aperture_radius=3, fitter=fitter)
    match = r'One or more .* may not have converged'
    with pytest.warns(AstropyUserWarning, match=match):
        phot = psfphot(data, error=error)
    assert len(phot) == 38


def test_iterative_psf_photometry_subshape():
    """
    A ValueError should not be raised if sub_shape=None and the model
    does not have a bounding box.
    """
    fwhm = 3.5
    psf_model = CircularGaussianPRF(flux=1, fwhm=fwhm)
    data, _ = make_psf_model_image((150, 150), psf_model, n_sources=30,
                                   model_shape=(11, 11), flux=(50, 100),
                                   min_separation=1, seed=0)

    daofinder = DAOStarFinder(threshold=0.5, fwhm=fwhm)
    grouper = SourceGrouper(min_separation=1.3 * fwhm)
    fitter = TRFLSQFitter()
    fit_shape = (5, 5)
    sub_shape = None
    psf_model.bounding_box = None
    psfphot = IterativePSFPhotometry(psf_model, fit_shape=fit_shape,
                                     finder=daofinder, mode='all',
                                     grouper=grouper, maxiters=2,
                                     sub_shape=sub_shape,
                                     aperture_radius=3, fitter=fitter)
    match = r'model_shape must be specified .* does not have a bounding_box'
    with pytest.raises(ValueError, match=match):
        psfphot(data)


def test_iterative_psf_photometry_inputs():
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(10.0, 2.0)

    match = 'finder cannot be None for IterativePSFPhotometry'
    with pytest.raises(ValueError, match=match):
        _ = IterativePSFPhotometry(psf_model, fit_shape, finder=None,
                                   aperture_radius=4)

    match = 'aperture_radius cannot be None for IterativePSFPhotometry'
    with pytest.raises(ValueError, match=match):
        _ = IterativePSFPhotometry(psf_model, fit_shape, finder=finder,
                                   aperture_radius=None)

    match = 'maxiters must be a strictly-positive scalar'
    with pytest.raises(ValueError, match=match):
        _ = IterativePSFPhotometry(psf_model, fit_shape, finder=finder,
                                   aperture_radius=4, maxiters=-1)
    with pytest.raises(ValueError, match=match):
        _ = IterativePSFPhotometry(psf_model, fit_shape, finder=finder,
                                   aperture_radius=4, maxiters=[1, 2])

    match = 'maxiters must be a strictly-positive scalar'
    with pytest.raises(ValueError, match=match):
        _ = IterativePSFPhotometry(psf_model, fit_shape, finder=finder,
                                   aperture_radius=4, maxiters='3')
    with pytest.raises(ValueError, match=match):
        _ = IterativePSFPhotometry(psf_model, fit_shape, finder=finder,
                                   aperture_radius=4, maxiters=True)

    match = 'maxiters must be an integer'
    with pytest.raises(ValueError, match=match):
        _ = IterativePSFPhotometry(psf_model, fit_shape, finder=finder,
                                   aperture_radius=4, maxiters=3.14)

    psfphot = IterativePSFPhotometry(psf_model, fit_shape, finder=finder,
                                     aperture_radius=4, maxiters=3.0)
    assert psfphot.maxiters == 3
    assert isinstance(psfphot.maxiters, int)

    match = 'sub_shape must have an odd value for both axes'
    with pytest.raises(ValueError, match=match):
        _ = IterativePSFPhotometry(psf_model, fit_shape, finder=finder,
                                   aperture_radius=4, sub_shape=4)


@pytest.mark.parametrize(('x_col', 'y_col'), FINDER_COLUMN_NAMES)
def test_iterative_finder_column_names(x_col, y_col):
    """
    Test that IterativePSFPhotometry works correctly with a finder that
    returns different column names for source positions.
    """
    finder = make_mock_finder(x_col, y_col)

    sources = Table()
    sources['id'] = [1]
    sources['flux'] = 7.0
    sources['x_0'] = 25.0
    sources['y_0'] = 25.0
    shape = (31, 31)
    psf_model = CircularGaussianPRF(flux=1.0, fwhm=3.1)
    data = make_model_image(shape, psf_model, sources)

    fit_shape = (9, 9)
    psfphot = IterativePSFPhotometry(psf_model, fit_shape, finder=finder,
                                     aperture_radius=10, maxiters=3)

    # Invalid column names should raise an error
    if x_col == 'x_invalid' or y_col == 'y_invalid':
        match = 'must contain columns for x and y coordinates'
        with pytest.raises(ValueError, match=match):
            psfphot(data, init_params=sources)
        return

    phot_tbl = psfphot(data)

    assert len(phot_tbl) == 3
    assert_equal(phot_tbl['iter_detected'], [1, 2, 3])
    assert_allclose(phot_tbl['x_init'][0], 25.1)
    assert_allclose(phot_tbl['y_init'][0], 24.9)
    assert_allclose(phot_tbl['x_fit'][0], 25.0, atol=1e-6)
    assert_allclose(phot_tbl['y_fit'][0], 25.0, atol=1e-6)
    assert_allclose(phot_tbl['flux_fit'][0], 7.0, rtol=1e-6)


def test_iterative_results_as_init_params(test_data):
    """
    Test that a results table input as ``init_params`` starts the fits
    from its fitted values.
    """
    data, error, _ = test_data
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    finder = DAOStarFinder(6.0, 3.0)
    psfphot = IterativePSFPhotometry(psf_model, (5, 5), finder=finder,
                                     aperture_radius=4)
    phot1 = psfphot(data, error=error)
    phot2 = psfphot(data, error=error, init_params=phot1)

    assert len(phot2) >= len(phot1)
    n_sources = len(phot1)
    for name in ('x', 'y', 'flux'):
        assert_allclose(phot2[f'{name}_init'][:n_sources],
                        phot1[f'{name}_fit'])
        assert not np.allclose(phot1[f'{name}_init'], phot1[f'{name}_fit'])


def test_iterative_finder_mismatched_position_columns():
    """
    Test that finder x and y columns with different suffixes are not
    combined.
    """
    finder = make_mock_finder('x_centroid', 'y_peak')
    psf_model = CircularGaussianPRF(flux=1.0, fwhm=3.1)
    psfphot = IterativePSFPhotometry(psf_model, (9, 9), finder=finder,
                                     aperture_radius=10, maxiters=3)
    match = 'must contain columns for x and y coordinates'
    with pytest.raises(ValueError, match=match):
        psfphot(np.ones((31, 31)))


def test_repr():
    psf_model = CircularGaussianPRF(flux=1.0, fwhm=3.1)
    fit_shape = (9, 9)
    finder = DAOStarFinder(6.0, 2.0)

    psfphot = IterativePSFPhotometry(psf_model, fit_shape, finder=finder,
                                     aperture_radius=10)
    cls_repr = repr(psfphot)
    assert cls_repr.startswith(f'{psfphot.__class__.__name__}(')
    assert 'group_warning_threshold' in cls_repr
    assert 'n_threads=1' in cls_repr


@pytest.mark.usefixtures('gil_disabled')
def test_n_threads(test_data):
    """
    Test that n_threads is passed through to the PSFPhotometry
    instance and gives the same results as a single thread.
    """
    data, error, _ = test_data
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    finder = DAOStarFinder(6.0, 2.0)
    phots = []
    for n_threads in (1, 2):
        psfphot = IterativePSFPhotometry(psf_model, (5, 5), finder,
                                         aperture_radius=4, maxiters=2,
                                         n_threads=n_threads)
        assert psfphot._psfphot.n_threads == n_threads
        phots.append(psfphot(data, error=error))
    for name in ('x_fit', 'y_fit', 'flux_fit', 'flags', 'iter_detected'):
        assert_equal(np.asarray(phots[0][name]), np.asarray(phots[1][name]))

    match = 'n_threads must be a positive integer'
    with pytest.raises(ValueError, match=match):
        IterativePSFPhotometry(psf_model, (5, 5), finder, aperture_radius=4,
                               n_threads=0)


def test_move_column():
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(6.0, 2.0)
    psfphot = IterativePSFPhotometry(psf_model, fit_shape, finder=finder,
                                     aperture_radius=4, maxiters=1)
    tbl = QTable()
    tbl['a'] = [1, 2, 3]
    tbl['b'] = [4, 5, 6]
    tbl['c'] = [7, 8, 9]

    tbl1 = psfphot._move_column(tbl, 'a', 'c')
    assert tbl1.colnames == ['b', 'c', 'a']
    tbl2 = psfphot._move_column(tbl, 'd', 'b')
    assert tbl2.colnames == ['a', 'b', 'c']
    tbl3 = psfphot._move_column(tbl, 'b', 'b')
    assert tbl3.colnames == ['a', 'b', 'c']


def test_emit_warnings_unique():
    """
    Test that recorded warnings with the same message are emitted only
    once.
    """
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter('always')
        warnings.warn('repeated', AstropyUserWarning)
        warnings.warn('repeated', AstropyUserWarning)
        warnings.warn('other', AstropyUserWarning)
    assert len(recorded) == 3

    with pytest.warns(AstropyUserWarning) as record:
        IterativePSFPhotometry._emit_warnings(recorded)
    assert [str(rec.message) for rec in record] == ['repeated', 'other']


def test_iterative_deprecated_shims(test_data):
    """
    Test the deprecated keyword and positional-argument shims.
    """
    data, error, _ = test_data
    model = CircularGaussianPRF(flux=1, fwhm=2.7)
    finder = DAOStarFinder(6.0, 2.0)

    match = "'localbkg_estimator' was deprecated in version 3.0"
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        psfphot = IterativePSFPhotometry(model, (5, 5), finder=finder,
                                         aperture_radius=4,
                                         localbkg_estimator=None)
    psfphot(data, error=error)

    match = "'include_localbkg' was deprecated in version 3.0"
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        psfphot.make_model_image((25, 25), include_localbkg=False)
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        psfphot.make_residual_image(data, include_localbkg=False)

    match = ("Passing 'return_bit_values' positionally to "
             "'decode_flags' is deprecated")
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        psfphot.decode_flags(True)  # noqa: FBT003


def test_iterative_model_residual_image_nonfinite_localbkg(test_data):
    """
    Test that make_model_image and make_residual_image handle nonfinite
    local background values correctly for IterativePSFPhotometry.

    When include_local_bkg=True and the local_bkg is nonfinite (NaN or
    inf), the nonfinite value should not be included in the model or
    residual images.
    """
    data, error, _ = test_data

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(10.0, 2.0)

    # Find sources and manually set some local_bkg values to nonfinite
    sources = finder(data)
    sources['local_bkg'] = np.zeros(len(sources))
    sources['local_bkg'][0] = np.nan
    sources['local_bkg'][1] = np.inf
    if len(sources) > 2:
        sources['local_bkg'][2] = -np.inf

    # Perform iterative PSF photometry with nonfinite local_bkg
    psfphot = IterativePSFPhotometry(psf_model, fit_shape, finder=finder,
                                     aperture_radius=4, maxiters=2)
    phot = psfphot(data, error=error, init_params=sources)

    # Test make_model_image with include_local_bkg=True
    psf_shape = (15, 15)
    model_with_bkg = psfphot.make_model_image(data.shape, psf_shape=psf_shape,
                                              include_local_bkg=True)
    model_without_bkg = psfphot.make_model_image(
        data.shape, psf_shape=psf_shape, include_local_bkg=False)

    # The model images should be finite everywhere
    assert np.all(np.isfinite(model_with_bkg))
    assert np.all(np.isfinite(model_without_bkg))

    # For sources with nonfinite local_bkg, the model with and without
    # local_bkg should be identical (since nonfinite is not included).
    # Check this by comparing the models at source positions.
    for i in range(min(3, len(phot))):
        if not np.isfinite(phot['local_bkg'][i]):
            x_fit = int(phot['x_fit'][i])
            y_fit = int(phot['y_fit'][i])
            assert_allclose(model_with_bkg[y_fit, x_fit],
                            model_without_bkg[y_fit, x_fit], rtol=1e-6)


def test_iterative_residual_image_localbkg_invalid_sources(test_data):
    """
    Test that make_residual_image handles sources with nonfinite
    local_bkg values and sources outside the image (invalid sources)
    correctly for IterativePSFPhotometry.
    """
    data, error, _ = test_data

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(10.0, 2.0)

    sources = finder(data)

    # Add nonfinite local_bkg values to init_params
    sources['local_bkg'] = np.zeros(len(sources))
    sources['local_bkg'][0] = np.nan
    sources['local_bkg'][1] = np.inf
    sources['local_bkg'][2] = -np.inf
    # Add an invalid source outside the image
    sources['x_centroid'][-3] = 1000
    sources['y_centroid'][-3] = 1000

    # Perform iterative PSF photometry with init_params containing
    # nonfinite local_bkg
    psfphot = IterativePSFPhotometry(psf_model, fit_shape, finder=finder,
                                     aperture_radius=4, maxiters=2)
    psfphot(data, error=error, init_params=sources)

    residual_img = psfphot.make_residual_image(data, include_local_bkg=True)

    assert residual_img.shape == data.shape
    assert np.all(np.isfinite(residual_img))


def test_decode_flags():
    """
    Test the decode_flags convenience method.
    """
    # Create test data with some sources that will have flags
    yy, xx = np.mgrid[:21, :21]
    psf_model = CircularGaussianPRF(flux=1, x_0=10, y_0=10, fwhm=2)

    # Source 1: normal source (no flags expected)
    m1 = CircularGaussianPRF(flux=100, x_0=10, y_0=10, fwhm=2)
    # Source 2: negative flux (will have non_positive_flux flag)
    m2 = CircularGaussianPRF(flux=-50, x_0=5, y_0=5, fwhm=2)
    # Source 3: outside the image (will have the no_overlap flag)
    m3 = CircularGaussianPRF(flux=100, x_0=25, y_0=25, fwhm=2)

    data = m1(xx, yy) + m2(xx, yy) + m3(xx, yy)

    init_params = Table({
        'x': [10, 5, 25],
        'y': [10, 5, 25],
        'flux': [100, 100, 100],
    })

    finder = DAOStarFinder(6.0, 2.0)
    psfphot = IterativePSFPhotometry(psf_model, (3, 3), finder=finder,
                                     aperture_radius=4, maxiters=1)

    # Test that decode_flags raises ValueError before running photometry
    match = 'No results available'
    with pytest.raises(ValueError, match=match):
        psfphot.decode_flags()

    # Run photometry
    results = psfphot(data, init_params=init_params)

    # Test decode_flags method
    decoded_flags = psfphot.decode_flags()

    # Check that we get a dictionary keyed by source id
    assert isinstance(decoded_flags, dict)
    assert len(decoded_flags) == len(results)
    assert list(decoded_flags) == list(results['id'])
    assert all(type(key) is int for key in decoded_flags)

    # Each value should be a list of strings
    for decoded in decoded_flags.values():
        assert isinstance(decoded, list)
        for flag_name in decoded:
            assert isinstance(flag_name, str)

    # Check that the first source has no flags or minimal flags
    # (depending on fitting success)
    assert isinstance(decoded_flags[1], list)

    # Check that the second source has the non_positive_flux flag
    assert 'non_positive_flux' in decoded_flags[2]

    # Check that the third source has flags (it's outside the image
    # bounds). It should have 'no_overlap' since it's completely outside.
    assert len(decoded_flags[3]) > 0
    assert 'no_overlap' in decoded_flags[3]

    # Verify that decode_flags gives the same result as calling
    # decode_psf_flags directly
    direct_decoded = decode_psf_flags(results['flags'])
    assert list(decoded_flags.values()) == direct_decoded


@pytest.mark.parametrize('mode', ['new', 'all'])
def test_masked_array(test_data, mode):
    """
    Test that the mask of a MaskedArray input is used and combined with
    the input mask.
    """
    data, error, _ = test_data
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    finder = DAOStarFinder(6.0, 2.0)
    psfphot = IterativePSFPhotometry(psf_model, (5, 5), finder=finder,
                                     grouper=SourceGrouper(10),
                                     aperture_radius=4, mode=mode,
                                     maxiters=2)

    # Mask the left column and top row of the fit box of the source at
    # ~(63, 49), but not its peak
    mask1 = np.zeros(data.shape, dtype=bool)
    mask1[:, :62] = True
    mask2 = np.zeros(data.shape, dtype=bool)
    mask2[51, 62:66] = True
    data_ma = np.ma.MaskedArray(data, mask=mask1)

    phot0 = psfphot(data, error=error, mask=mask1)
    phot1 = psfphot(data_ma, error=error)
    assert len(phot1) < len(psfphot(data, error=error))
    assert np.any(phot1['n_pixels_fit'] == 20)
    assert_equal(phot1['n_pixels_fit'], phot0['n_pixels_fit'])
    assert_allclose(phot1['flux_fit'], phot0['flux_fit'])

    phot0 = psfphot(data, error=error, mask=mask1 | mask2)
    phot1 = psfphot(data_ma, error=error, mask=mask2)
    assert np.any(phot1['n_pixels_fit'] == 16)
    assert_equal(phot1['n_pixels_fit'], phot0['n_pixels_fit'])
    assert_allclose(phot1['flux_fit'], phot0['flux_fit'])


@pytest.fixture(name='rotated_psf_data')
def fixture_rotated_psf_data():
    """
    Create an image of three sources with an elliptical PSF rotated
    with respect to the pixel axes, for which the fit x and y positions
    are correlated.

    The initial parameters hold only the first two sources. The third
    source is left for the finder of the second iteration.
    """
    psf_model = GaussianPRF(flux=1, x_fwhm=2.0, y_fwhm=4.0, theta=30.0)
    sources = QTable()
    sources['x_0'] = [30.0, 70.0, 50.0]
    sources['y_0'] = [30.0, 70.0, 50.0]
    sources['flux'] = [500.0, 300.0, 400.0]
    data = make_model_image((101, 101), psf_model, sources,
                            model_shape=(15, 15))
    sigma = 0.5
    data += make_noise_image(data.shape, mean=0, stddev=sigma, seed=0)
    error = np.full(data.shape, sigma)

    init_params = QTable()
    init_params['x'] = [30.0, 70.0]
    init_params['y'] = [30.0, 70.0]
    return psf_model, data, error, init_params


@pytest.mark.parametrize('mode', ['new', 'all'])
def test_xy_cov(rotated_psf_data, mode):
    """
    Test that the ``position_err_covariance_xy`` column holds the x-y
    position covariance of each source from the ``fit_info`` of the
    iteration in which it was last fit.
    """
    psf_model, data, error, init_params = rotated_psf_data
    psfphot = IterativePSFPhotometry(
        psf_model, (7, 7), finder=make_one_shot_finder(50.0, 50.0),
        grouper=SourceGrouper(min_separation=5), aperture_radius=4,
        mode=mode, maxiters=3, sub_shape=(15, 15))
    phot = psfphot(data, error=error, init_params=init_params)

    assert len(phot) == 3
    assert_equal(phot['iter_detected'], [1, 1, 2])
    err_colnames = [name for name in phot.colnames
                    if name.endswith('_err')]
    assert (phot.colnames.index('position_err_covariance_xy')
            == phot.colnames.index(err_colnames[-1]) + 1)

    fitted = [name for name in psf_model.param_names
              if not psf_model.fixed[name]]
    x_index = fitted.index('x_0')
    y_index = fitted.index('y_0')
    fit_results = psfphot.fit_results
    if mode == 'all':
        fit_results = fit_results[-1:]
    expected = [info['param_cov'][x_index, y_index]
                for result in fit_results for info in result.fit_info]
    assert_allclose(phot['position_err_covariance_xy'], expected, rtol=0,
                    atol=0)

    corr = (phot['position_err_covariance_xy']
            / (phot['x_err'] * phot['y_err']))
    assert np.all(corr < -0.3)


SKY_COLNAMES = ['sky_position', 'sky_position_lon_err',
                'sky_position_lat_err',
                'sky_position_err_covariance_lon_lat']


def make_rotated_psfphot(psf_model, mode):
    """
    Make an `IterativePSFPhotometry` object for the ``rotated_psf_data``
    image, whose finder returns the third source once.
    """
    return IterativePSFPhotometry(
        psf_model, (7, 7), finder=make_one_shot_finder(50.0, 50.0),
        grouper=SourceGrouper(min_separation=5), aperture_radius=4,
        mode=mode, maxiters=3, sub_shape=(15, 15))


@pytest.mark.parametrize('mode', ['new', 'all'])
def test_wcs(rotated_psf_data, mode):
    """
    Test that the sky position columns are added to the results of
    every iteration when a WCS is input.
    """
    psf_model, data, error, init_params = rotated_psf_data
    wcs = make_wcs(data.shape)

    psfphot = make_rotated_psfphot(psf_model, mode)
    phot0 = psfphot(data, error=error, init_params=init_params)
    psfphot = make_rotated_psfphot(psf_model, mode)
    phot = psfphot(data, error=error, init_params=init_params, wcs=wcs)

    assert phot.colnames == [*phot0.colnames, *SKY_COLNAMES]
    assert_equal(phot['iter_detected'], [1, 1, 2])
    assert isinstance(phot['sky_position'], SkyCoord)
    expected = wcs.pixel_to_world(phot['x_fit'], phot['y_fit'])
    assert_allclose(phot['sky_position'].ra.deg, expected.ra.deg)
    assert_allclose(phot['sky_position'].dec.deg, expected.dec.deg)
    covariance = np.empty((len(phot), 2, 2))
    covariance[:, 0, 0] = phot['x_err']**2
    covariance[:, 1, 1] = phot['y_err']**2
    covariance[:, 0, 1] = phot['position_err_covariance_xy']
    covariance[:, 1, 0] = phot['position_err_covariance_xy']
    sky_cov = pixel_to_sky_covariance(wcs, phot['x_fit'], phot['y_fit'],
                                      covariance)
    assert_allclose(phot['sky_position_lon_err'], np.sqrt(sky_cov[:, 0, 0]))
    assert_allclose(phot['sky_position_lat_err'], np.sqrt(sky_cov[:, 1, 1]))
    assert_allclose(phot['sky_position_err_covariance_lon_lat'],
                    sky_cov[:, 0, 1])
    for result in psfphot.fit_results:
        assert result.results.colnames[-4:] == SKY_COLNAMES


@pytest.mark.parametrize('mode', ['new', 'all'])
def test_wcs_nddata(rotated_psf_data, mode):
    """
    Test that the WCS of an NDData input gives the same sky position
    columns as the ``wcs`` keyword, and that the keyword must not be
    set with an NDData input.
    """
    psf_model, data, error, init_params = rotated_psf_data
    wcs = make_wcs(data.shape)

    psfphot = make_rotated_psfphot(psf_model, mode)
    phot = psfphot(data, error=error, init_params=init_params, wcs=wcs)

    psfphot = make_rotated_psfphot(psf_model, mode)
    nddata = NDData(data, uncertainty=StdDevUncertainty(error), wcs=wcs)
    phot2 = psfphot(nddata, init_params=init_params)
    assert phot2.colnames == phot.colnames
    for colname in SKY_COLNAMES[1:]:
        assert_allclose(phot2[colname], phot[colname])

    match = 'must be None when data is an NDData instance'
    with pytest.raises(ValueError, match=match):
        psfphot(nddata, init_params=init_params, wcs=wcs)


@pytest.mark.parametrize('mode', ['new', 'all'])
def test_wcs_nddata_non_celestial(rotated_psf_data, mode):
    """
    Test that a noncelestial NDData WCS is deprecated and ignored.
    """
    psf_model, data, error, init_params = rotated_psf_data
    psfphot = make_rotated_psfphot(psf_model, mode)
    expected = psfphot(data, error=error, init_params=init_params)

    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['LINEAR', 'LINEAR']
    psfphot = make_rotated_psfphot(psf_model, mode)
    nddata = NDData(data, uncertainty=StdDevUncertainty(error), wcs=wcs)
    match = 'wcs must have exactly one celestial longitude axis'
    with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
        phot = psfphot(nddata, init_params=init_params)
    assert record[0].filename == __file__
    assert phot.colnames == expected.colnames
    assert_allclose(phot['flux_fit'], expected['flux_fit'])
