# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the photometry module.
"""

import gc
import sys
import warnings
from itertools import pairwise
from types import MappingProxyType

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.modeling.fitting import (LevMarLSQFitter, LMLSQFitter,
                                      SimplexLSQFitter, TRFLSQFitter)
from astropy.modeling.models import Const2D, Gaussian1D, Gaussian2D
from astropy.nddata import NDData, StdDevUncertainty
from astropy.table import MaskedColumn, QTable, Table
from astropy.utils.exceptions import AstropyUserWarning
from astropy.utils.masked import Masked
from astropy.wcs import WCS
from astropy.wcs.wcsapi import SlicedLowLevelWCS
from numpy.testing import assert_allclose, assert_equal

from photutils.background import LocalBackground, MMMBackground
from photutils.detection import DAOStarFinder
from photutils.psf import (CircularGaussianPRF, GaussianPRF, ImagePSF,
                           IterativePSFPhotometry, PSFPhotometry,
                           SourceGrouper, make_psf_model)
from photutils.psf.flags import decode_psf_flags
from photutils.simulation import (Uniform, make_gaussian_noise, make_gwcs,
                                  make_image, make_random_image)
from photutils.utils import pixel_to_sky_covariance
from photutils.utils._optional_deps import HAS_GWCS
from photutils.utils._overlap import overlap_slices
from photutils.utils.exceptions import (NoDetectionsWarning,
                                        PhotutilsDeprecationWarning)
from photutils.utils.tests.wcs_test_helpers import (make_cube_wcs,
                                                    make_frameless_gwcs)


def _table_sky_covariance(wcs, phot, *, use_xy_cov=True):
    """
    Compute the sky covariance matrices of the fit positions of a
    results table from its pixel position errors.
    """
    xy_cov = np.zeros(len(phot))
    if use_xy_cov:
        xy_cov = phot['position_err_covariance_xy']
    covariance = np.empty((len(phot), 2, 2))
    covariance[:, 0, 0] = phot['x_err']**2
    covariance[:, 1, 1] = phot['y_err']**2
    covariance[:, 0, 1] = xy_cov
    covariance[:, 1, 0] = xy_cov
    return pixel_to_sky_covariance(wcs, phot['x_fit'], phot['y_fit'],
                                   covariance)


@pytest.fixture(name='test_data')
def fixture_test_data():
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    model_shape = (9, 9)
    n_sources = 10
    shape = (101, 101)
    data, true_params = make_random_image(
        shape, psf_model, n_sources,
        params={'flux': Uniform(500, 700)},
        model_shape=model_shape, min_separation=10, rng=0)
    sigma = 0.9
    noise = make_gaussian_noise(data.shape, mean=0, sigma=sigma, rng=0)
    data += noise
    error = np.full(data.shape, sigma)

    return data, error, true_params


def make_mock_finder(x_col, y_col, *, units=False):
    def finder(data, *, mask=None):  # noqa: ARG001
        source_table = Table()
        x_val = [25.1]
        y_val = [24.9]
        if units:
            x_val *= u.pixel
            y_val *= u.pixel
        source_table[x_col] = x_val
        source_table[y_col] = y_val
        return source_table
    return finder


def test_invalid_inputs():
    model = CircularGaussianPRF(fwhm=1.0)

    match = 'psf_model must be an Astropy Model subclass'
    with pytest.raises(TypeError, match=match):
        _ = PSFPhotometry(1, 3)

    match = 'psf_model must be two-dimensional'
    psf_model = Gaussian1D()
    with pytest.raises(ValueError, match=match):
        _ = PSFPhotometry(psf_model, 3)

    match = 'psf_model must be two-dimensional'
    psf_model = Gaussian1D()
    with pytest.raises(ValueError, match=match):
        _ = PSFPhotometry(psf_model, 3)

    match = 'Invalid PSF model - could not find PSF parameter names'
    psf_model = Gaussian2D()
    with pytest.raises(ValueError, match=match):
        _ = PSFPhotometry(psf_model, 3)

    match = 'fit_shape must have an odd value for both axes'
    for shape in ((0, 0), (4, 3)):
        with pytest.raises(ValueError, match=match):
            _ = PSFPhotometry(model, shape)

    match = 'fit_shape must be >= 1'
    with pytest.raises(ValueError, match=match):
        _ = PSFPhotometry(model, (-1, 1))

    match = 'fit_shape must be an integer or a pair of integers'
    for shape in ((np.nan, 3), (5, np.inf)):
        with pytest.raises(TypeError, match=match):
            _ = PSFPhotometry(model, shape)

    kwargs = {'finder': 1, 'fitter': 1}
    for key, val in kwargs.items():
        match = f'{key} must be a callable'
        with pytest.raises(TypeError, match=match):
            _ = PSFPhotometry(model, 1, **{key: val})

    match = 'local_bkg_estimator must be a LocalBackground instance'
    localbkg = MMMBackground()
    with pytest.raises(TypeError, match=match):
        _ = PSFPhotometry(model, 1, local_bkg_estimator=localbkg)

    match = 'aperture_radius must be a finite positive number'
    for radius in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match=match):
            _ = PSFPhotometry(model, 1, aperture_radius=radius)

    match = 'grouper must be a callable or None'
    with pytest.raises(TypeError, match=match):
        _ = PSFPhotometry(model, (5, 5), grouper=1)

    match = 'data must be a 2D array'
    psfphot = PSFPhotometry(model, (3, 3))
    with pytest.raises(ValueError, match=match):
        _ = psfphot(np.arange(3))

    match = 'error must have the same shape as data'
    data = np.ones((11, 11))
    error = np.ones((3, 3))
    with pytest.raises(ValueError, match=match):
        _ = psfphot(data, error=error)

    match = 'mask must have the same shape as data'
    data = np.ones((11, 11))
    mask = np.ones((3, 3), dtype=bool)
    with pytest.raises(ValueError, match=match):
        _ = psfphot(data, mask=mask)

    match = 'init_params must be an astropy Table'
    data = np.ones((11, 11))
    with pytest.raises(TypeError, match=match):
        _ = psfphot(data, init_params=1)

    match = ('init_params must contain valid column names for the x and y '
             'source positions')
    tbl = Table()
    tbl['a'] = np.arange(3)
    data = np.ones((11, 11))
    with pytest.raises(ValueError, match=match):
        _ = psfphot(data, init_params=tbl)

    # Test no finder or init_params
    match = 'finder must be defined if init_params is not input'
    psfphot = PSFPhotometry(model, (3, 3), aperture_radius=5)
    data = np.ones((11, 11))
    with pytest.raises(ValueError, match=match):
        _ = psfphot(data)

    # data has unmasked nonfinite value
    match = 'Input data contains nonfinite values'
    psfphot2 = PSFPhotometry(model, (3, 3), aperture_radius=3)
    init_params = Table()
    init_params['x_init'] = [1, 2]
    init_params['y_init'] = [1, 2]
    data = np.ones((11, 11))
    data[5, 5] = np.nan
    with pytest.warns(AstropyUserWarning, match=match):
        _ = psfphot2(data, init_params=init_params)

    # mask is input, but data has unmasked nonfinite value
    match = 'Input data contains nonfinite values'
    data = np.ones((11, 11))
    data[5, 5] = np.nan
    mask = np.zeros(data.shape, dtype=bool)
    mask[7, 7] = True
    with pytest.warns(AstropyUserWarning, match=match):
        _ = psfphot2(data, mask=mask, init_params=init_params)

    data = np.ones((11, 11))
    tbl = Table()
    tbl['x'] = [1, 2]
    tbl['y'] = [1, 2]

    tbl['group_id'] = [1.1, 2.0]
    match = 'group_id must be an integer array'
    with pytest.raises(TypeError, match=match):
        _ = psfphot(data, init_params=tbl)

    tbl['group_id'] = [1, np.nan]
    match = 'group_id must be finite'
    with pytest.raises(ValueError, match=match):
        _ = psfphot(data, init_params=tbl)

    tbl['group_id'] = [0, 1]
    match = 'group_id must contain only positive'
    with pytest.raises(ValueError, match=match):
        _ = psfphot(data, init_params=tbl)

    tbl['group_id'] = [-1, 1]
    with pytest.raises(ValueError, match=match):
        _ = psfphot(data, init_params=tbl)


def test_validate_type_tuple():
    """
    Test the type validation error message for a tuple of types.
    """
    match = 'value must be a int or float instance'
    with pytest.raises(TypeError, match=match):
        PSFPhotometry._validate_type('a', 'value', (int, float))


def test_psf_photometry(test_data):
    data, error, sources = test_data

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(6.0, 2.0)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4)
    phot = psfphot(data, error=error)
    resid_data = psfphot.make_residual_image(data, psf_shape=fit_shape)

    assert isinstance(psfphot.finder_results, QTable)
    assert isinstance(phot, QTable)
    assert isinstance(psfphot.results, QTable)
    assert len(phot) == len(sources)
    assert isinstance(resid_data, np.ndarray)
    assert resid_data.shape == data.shape
    assert phot.colnames[:4] == ['id', 'group_id', 'group_size', 'local_bkg']
    # Test that error columns are ordered correctly
    assert phot['x_err'].max() > 0.0062
    assert phot['y_err'].max() > 0.0065
    assert phot['flux_err'].max() > 2.5

    assert isinstance(psfphot.fit_info, list)

    # Test that repeated calls reset the results
    phot = psfphot(data, error=error)
    assert len(psfphot.fit_info) == len(phot)

    # Test units
    unit = u.Jy
    finderu = DAOStarFinder(6.0 * unit, 2.0)
    psfphotu = PSFPhotometry(psf_model, fit_shape, finder=finderu,
                             aperture_radius=4)
    photu = psfphotu(data * unit, error=error * unit)
    colnames = ('flux_init', 'flux_fit', 'flux_err', 'local_bkg')
    for col in colnames:
        assert photu[col].unit == unit
    resid_datau = psfphotu.make_residual_image(data << unit,
                                               psf_shape=fit_shape)
    assert resid_datau.unit == unit
    colnames = ('qfit', 'cfit', 'reduced_chi2')
    for col in colnames:
        assert not isinstance(photu[col], u.Quantity)

    match = ('The fit_params attribute was deprecated in version '
             '2.3 and will be removed in version 4.0')
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        assert isinstance(psfphot.fit_params, Table)


def test_psf_photometry_progress_bar(test_data):
    """
    Test that photometry runs with a progress bar enabled.
    """
    data, error, sources = test_data

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(6.0, 2.0)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4, progress_bar=True)
    phot = psfphot(data, error=error)

    assert isinstance(phot, QTable)
    assert len(phot) == len(sources)


@pytest.mark.parametrize('fit_fwhm', [False, True])
def test_psf_photometry_forced(test_data, fit_fwhm):
    data, error, sources = test_data

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    psf_model.x_0.fixed = True
    psf_model.y_0.fixed = True
    if fit_fwhm:
        psf_model.fwhm.fixed = False
    fit_shape = (5, 5)
    finder = DAOStarFinder(6.0, 2.0)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4)
    phot = psfphot(data, error=error)
    resid_data = psfphot.make_residual_image(data, psf_shape=fit_shape)

    assert isinstance(psfphot.finder_results, QTable)
    assert isinstance(phot, QTable)
    assert len(phot) == len(sources)
    assert isinstance(resid_data, np.ndarray)
    assert resid_data.shape == data.shape
    assert phot.colnames[:4] == ['id', 'group_id', 'group_size', 'local_bkg']
    assert_equal(phot['x_init'], phot['x_fit'])

    if fit_fwhm:
        col = 'fwhm'
        suffixes = ('_init', '_fit', '_err')
        colnames = [col + suffix for suffix in suffixes]
        for colname in colnames:
            assert colname in phot.colnames


def test_psf_photometry_nddata(test_data):
    data, error, _ = test_data

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(6.0, 2.0)

    # Test NDData input
    uncertainty = StdDevUncertainty(error)
    nddata = NDData(data, uncertainty=uncertainty)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4)
    phot1 = psfphot(data, error=error)
    phot2 = psfphot(nddata)
    resid_data1 = psfphot.make_residual_image(data, psf_shape=fit_shape)
    resid_data2 = psfphot.make_residual_image(nddata, psf_shape=fit_shape)

    assert np.all(phot1 == phot2)
    assert isinstance(resid_data2, NDData)
    assert resid_data2.data.shape == data.shape
    assert_allclose(resid_data1, resid_data2.data)

    # Test NDData input with units
    unit = u.Jy
    finderu = DAOStarFinder(6.0 * unit, 2.0)
    psfphotu = PSFPhotometry(psf_model, fit_shape, finder=finderu,
                             aperture_radius=4)
    photu = psfphotu(data * unit, error=error * unit)
    uncertainty = StdDevUncertainty(error)
    nddata = NDData(data, uncertainty=uncertainty, unit=unit)
    photu = psfphotu(nddata)
    assert photu['flux_init'].unit == unit
    assert photu['flux_fit'].unit == unit
    assert photu['flux_err'].unit == unit
    resid_data3 = psfphotu.make_residual_image(nddata, psf_shape=fit_shape)
    assert resid_data3.unit == unit


def test_psf_photometry_finite_weights(test_data):
    data, _, _ = test_data
    error = np.zeros_like(data)

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(6.0, 2.0)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4)
    match = 'Error array contains nonpositive or nonfinite values'
    with pytest.raises(ValueError, match=match):
        _ = psfphot(data, error=error)


def test_model_residual_image(test_data):
    data, error, _ = test_data

    data = data + 10
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(16.0, 2.0)
    bkgstat = MMMBackground()
    local_bkg_estimator = LocalBackground(5, 10, bkg_estimator=bkgstat)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4,
                            local_bkg_estimator=local_bkg_estimator)
    psfphot(data, error=error)

    psf_shape = (25, 25)
    model1 = psfphot.make_model_image(data.shape, psf_shape=psf_shape,
                                      include_local_bkg=False)
    model2 = psfphot.make_model_image(data.shape, psf_shape=psf_shape,
                                      include_local_bkg=True)
    resid1 = psfphot.make_residual_image(data, psf_shape=psf_shape,
                                         include_local_bkg=False)
    resid2 = psfphot.make_residual_image(data, psf_shape=psf_shape,
                                         include_local_bkg=True)

    x, y = 0, 100
    assert model1[y, x] < 0.1
    assert model2[y, x] > 9
    assert resid1[y, x] > 9
    assert resid2[y, x] < 0

    # The psf_shape regions of two sources overlap at this pixel, where
    # the mean of their local backgrounds is included
    x, y = 0, 80
    assert model1[y, x] < 0.1
    assert 9 < model2[y, x] < 11
    assert resid1[y, x] > 9
    assert abs(resid2[y, x]) < 2


@pytest.mark.parametrize('local_bkg', [(1.0, 3.0), (1.0, np.nan),
                                       (np.inf, 3.0), (np.nan, np.nan)])
def test_model_residual_image_local_bkg_overlap(local_bkg):
    """
    Test that the local background included where the psf_shape regions
    of several sources overlap is the mean of their finite local
    backgrounds.

    A nonfinite local background is not included in the psf_shape
    region of its source and is left out of the mean.
    """
    psf_model = CircularGaussianPRF(fwhm=2.7)
    shape = (41, 51)
    init_params = Table({'x': [20.2, 24.1], 'y': [19.9, 22.2],
                         'flux': [500.0, 700.0], 'local_bkg': local_bkg})
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    data = np.full(shape, 2.0)
    for row in init_params:
        data += CircularGaussianPRF(flux=row['flux'], x_0=row['x'],
                                    y_0=row['y'], fwhm=2.7)(xx, yy)

    psfphot = PSFPhotometry(psf_model, (5, 5))
    psfphot(data, init_params=init_params)

    psf_shape = (9, 9)
    model_no_bkg = psfphot.make_model_image(shape, psf_shape=psf_shape)
    model = psfphot.make_model_image(shape, psf_shape=psf_shape,
                                     include_local_bkg=True)
    regions = ((slice(16, 25), slice(16, 25)), (slice(18, 27), slice(20, 29)))
    bkg_sum = np.zeros(shape)
    n_finite = np.zeros(shape)
    for slices, bkg in zip(regions, local_bkg, strict=True):
        if np.isfinite(bkg):
            bkg_sum[slices] += bkg
            n_finite[slices] += 1
    expected = bkg_sum / np.maximum(n_finite, 1)
    assert_allclose(model - model_no_bkg, expected, atol=1e-12)

    residual = psfphot.make_residual_image(data, psf_shape=psf_shape,
                                           include_local_bkg=True)
    assert_allclose(residual, data - model)


def test_model_residual_image_nonfinite_localbkg(test_data):
    """
    Test that make_model_image and make_residual_image handle nonfinite
    local background values correctly.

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

    # Perform PSF photometry with nonfinite local_bkg
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4)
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
            # At the source center, both models should be similar
            assert_allclose(model_with_bkg[y_fit, x_fit],
                            model_without_bkg[y_fit, x_fit], atol=1e-6)


def test_residual_image_localbkg_invalid_sources(test_data):
    """
    Test that make_residual_image handles sources with nonfinite
    local_bkg values and sources outside the image (invalid sources)
    correctly.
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

    # Perform PSF photometry with init_params containing nonfinite
    # local_bkg
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4)
    psfphot(data, error=error, init_params=sources)

    residual_img = psfphot.make_residual_image(data, include_local_bkg=True)

    assert residual_img.shape == data.shape
    assert np.all(np.isfinite(residual_img))


@pytest.mark.parametrize('fit_stddev', [False, True])
def test_psf_photometry_compound_psfmodel(test_data, fit_stddev):
    """
    Test a compound model whose x, y, and flux parameters are defined
    by the ``x_name``, ``y_name``, and ``flux_name`` attributes.
    """
    data, error, sources = test_data
    x_stddev = y_stddev = 1.2
    amplitude = 1.0 / (2.0 * np.pi * x_stddev * y_stddev)
    psf_model = Gaussian2D(amplitude=amplitude, x_mean=0, y_mean=0,
                           x_stddev=x_stddev,
                           y_stddev=y_stddev) * Const2D(1.0)
    psf_model.x_name = 'x_mean_0'
    psf_model.y_name = 'y_mean_0'
    psf_model.flux_name = 'amplitude_1'
    psf_model.amplitude_0.fixed = True
    psf_model.theta_0.fixed = True
    if not fit_stddev:
        psf_model.x_stddev_0.fixed = True
        psf_model.y_stddev_0.fixed = True

    fit_shape = (5, 5)
    finder = DAOStarFinder(5.0, 3.0)

    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4)
    phot = psfphot(data, error=error)
    assert isinstance(phot, QTable)
    assert len(phot) == len(sources)

    if fit_stddev:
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
    init_params = psfphot.results_to_init_params()
    phot = psfphot(data, error=error, init_params=init_params)
    assert isinstance(phot, QTable)
    assert len(phot) == len(sources)

    if fit_stddev:
        cols = ('x_stddev_0', 'y_stddev_0')
        suffixes = ('_init', '_fit', '_err')
        colnames = [col + suffix for suffix in suffixes for col in cols]
        for colname in colnames:
            assert colname in phot.colnames

    # Test results when fit does not converge (fitter_maxiters=3)
    match = r'One or more fit\(s\) may not have converged.'
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4, fitter_maxiters=3)
    with pytest.warns(AstropyUserWarning, match=match):
        phot = psfphot(data, error=error)
    assert len(phot) == len(sources)


def test_psf_photometry_mask(test_data):
    data, error, sources = test_data

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(6.0, 2.0)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4)

    # Test np.ma.nomask
    phot = psfphot(data, error=error, mask=None)
    photm = psfphot(data, error=error, mask=np.ma.nomask)
    assert np.all(phot == photm)

    # Masked near source at ~(63, 48)
    data_orig = data.copy()
    data = data.copy()
    data[55, 60:70] = np.nan

    match = 'Input data contains nonfinite values'
    with pytest.warns(AstropyUserWarning, match=match):
        phot1 = psfphot(data, error=error, mask=None)
    assert len(phot1) == len(sources)

    mask = ~np.isfinite(data)
    phot2 = psfphot(data, error=error, mask=mask)
    assert np.all(phot1 == phot2)

    # Unmasked NaN with mask not None
    match = 'Input data contains nonfinite values'
    mask = ~np.isfinite(data)
    mask[55, 65] = False
    with pytest.warns(AstropyUserWarning, match=match):
        phot = psfphot(data, error=error, mask=mask)
    assert len(phot) == len(sources)

    # With mask all True, the finder should return no sources
    match = 'No sources were found'
    mask = np.ones(data.shape, dtype=bool)
    with pytest.warns(NoDetectionsWarning, match=match):
        psfphot(data, mask=mask)

    # Completely masked source should return NaNs and not raise
    init_params = QTable()
    init_params['x'] = [63]
    init_params['y'] = [49]
    mask = np.ones(data.shape, dtype=bool)
    phot_masked = psfphot(data_orig, mask=mask, init_params=init_params)
    assert len(phot_masked) == 1

    colnames = ('x_fit', 'y_fit', 'flux_fit', 'x_err', 'y_err', 'flux_err',
                'qfit', 'cfit', 'reduced_chi2')
    for col in colnames:
        assert np.isnan(phot_masked[col][0])
    assert phot_masked['n_pixels_fit'][0] == 0
    assert phot_masked['group_size'][0] == 1
    # New flag 128 for fully masked
    assert (phot_masked['flags'][0] & 128) == 128

    # Masked central pixel
    init_params = QTable()
    init_params['x'] = [63]
    init_params['y'] = [49]
    mask = np.zeros(data.shape, dtype=bool)
    mask[49, 63] = True
    phot = psfphot(data_orig, mask=mask, init_params=init_params)
    assert len(phot) == 1
    assert np.isnan(phot['cfit'][0])

    # This should not raise a warning because the nonfinite pixel was
    # explicitly masked
    psfphot = PSFPhotometry(psf_model, (3, 3), aperture_radius=3)
    data = np.ones((11, 11))
    data[5, 5] = np.nan
    mask = np.zeros(data.shape, dtype=bool)
    mask[5, 5] = True
    init_params = Table()
    init_params['x_init'] = [1, 2]
    init_params['y_init'] = [1, 2]
    psfphot(data, mask=mask, init_params=init_params)


def test_psf_photometry_init_params(test_data):
    data, error, _ = test_data
    data = data.copy()

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(6.0, 2.0)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4)

    init_params = QTable()
    init_params['x'] = [63]
    init_params['y'] = [49]
    phot = psfphot(data, error=error, init_params=init_params)
    assert isinstance(phot, QTable)
    assert len(phot) == 1

    match = 'aperture_radius must be defined if a flux column is not'
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=None)
    with pytest.raises(ValueError, match=match):
        _ = psfphot(data, error=error, init_params=init_params)

    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4)
    init_params['flux'] = 650
    phot = psfphot(data, error=error, init_params=init_params)
    assert len(phot) == 1

    init_params['group_id'] = 1
    phot = psfphot(data, error=error, init_params=init_params)
    assert len(phot) == 1

    colnames = ('flux', 'local_bkg')
    for col in colnames:
        init_params2 = init_params.copy()
        init_params2.remove_column('flux')
        init_params2[col] = [650 * u.Jy]
        match = 'column has units, but the input data does not have units'
        with pytest.raises(ValueError, match=match):
            _ = psfphot(data, error=error, init_params=init_params2)

        init_params2[col] = [650 * u.Jy]
        match = 'column has units that are incompatible with the input data'
        with pytest.raises(ValueError, match=match):
            _ = psfphot(data << u.m, init_params=init_params2)

        init_params2[col] = [650]
        match = 'The input data has units, but the init_params'
        with pytest.raises(ValueError, match=match):
            _ = psfphot(data << u.Jy, init_params=init_params2)

    colnames = ('x_fit', 'y_fit', 'flux_fit', 'x_err', 'y_err', 'flux_err',
                'qfit', 'cfit', 'reduced_chi2')

    # No-overlap source should return NaNs and not raise. Also test
    # too-few-pixels
    init_params = QTable()
    init_params['x'] = [-63]
    init_params['y'] = [-49]
    init_params['flux'] = [100]
    phot_no_overlap = psfphot(data, init_params=init_params)
    assert len(phot_no_overlap) == 1
    for col in colnames:
        assert np.isnan(phot_no_overlap[col][0])
    assert phot_no_overlap['n_pixels_fit'][0] == 0
    assert phot_no_overlap['group_size'][0] == 1
    # New flag 64 for no overlap
    assert (phot_no_overlap['flags'][0] & 64) == 64

    # Too-few pixels (unmasking only 2 pixels < 3 free params) should
    # give NaNs
    init_params = QTable()
    init_params['x'] = [63]
    init_params['y'] = [49]
    mask = np.ones(data.shape, dtype=bool)
    mask[49, 63] = False
    mask[49, 64] = False
    phot_few = psfphot(data, error=error, mask=mask, init_params=init_params)
    assert len(phot_few) == 1
    for col in colnames:
        assert np.isnan(phot_few[col][0])
    assert phot_few['n_pixels_fit'][0] == 2
    assert phot_few['group_size'][0] == 1
    # New flag 256 for too few pixels
    assert (phot_few['flags'][0] & 256) == 256

    # Check that the first matching column name is used
    init_params = QTable()
    x = 63
    y = 49
    flux = 680
    init_params['x'] = [x]
    init_params['y'] = [y]
    init_params['flux'] = [flux]
    init_params['x_cen'] = [x + 0.1]
    init_params['y_cen'] = [y + 0.1]
    init_params['flux0'] = [flux + 0.1]
    phot = psfphot(data, error=error, init_params=init_params)
    assert isinstance(phot, QTable)
    assert len(phot) == 1
    assert phot['x_init'][0] == x
    assert phot['y_init'][0] == y
    assert phot['flux_init'][0] == flux


def test_psf_photometry_init_params_units(test_data):
    data, error, _ = test_data
    data2 = data.copy()
    error2 = error.copy()

    unit = u.Jy
    data2 <<= unit
    error2 <<= unit

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=None,
                            aperture_radius=4)

    init_params = QTable()
    init_params['x'] = [63]
    init_params['y'] = [49]
    init_params['flux'] = [650 * unit]
    init_params['local_bkg'] = [0.001 * unit]
    phot = psfphot(data2, error=error2, init_params=init_params)
    assert isinstance(phot, QTable)
    assert len(phot) == 1

    for val in (True, False):
        im = psfphot.make_model_image(data2.shape, psf_shape=fit_shape,
                                      include_local_bkg=val)
        assert isinstance(im, u.Quantity)
        assert im.unit == unit
        resid = psfphot.make_residual_image(data2, psf_shape=fit_shape,
                                            include_local_bkg=val)
        assert isinstance(resid, u.Quantity)
        assert resid.unit == unit

    # Test invalid units
    colnames = ('flux', 'local_bkg')
    for col in colnames:
        init_params2 = init_params.copy()
        init_params2.remove_column('flux')
        init_params2.remove_column('local_bkg')
        init_params2[col] = [650 * u.Jy]
        match = 'column has units, but the input data does not have units'
        with pytest.raises(ValueError, match=match):
            _ = psfphot(data, error=error, init_params=init_params2)

        init_params2[col] = [650 * u.Jy]
        match = 'column has units that are incompatible with the input data'
        with pytest.raises(ValueError, match=match):
            _ = psfphot(data << u.m, init_params=init_params2)

        init_params2[col] = [650]
        match = 'The input data has units, but the init_params'
        with pytest.raises(ValueError, match=match):
            _ = psfphot(data << u.Jy, init_params=init_params2)


def test_psf_photometry_init_params_columns(test_data):
    data, error, _ = test_data
    data = data.copy()

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(6.0, 2.0)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder)

    xy_suffixes = ('_init', 'init', 'centroid', '_centroid', '_peak', '',
                   'cen', '_cen', 'pos', '_pos', '_0', '0')
    flux_cols = ['flux_init', 'flux_0', 'flux0', 'flux', 'source_sum',
                 'segment_flux', 'kron_flux']
    pad = len(xy_suffixes) - len(flux_cols)
    flux_cols += flux_cols[0:pad]  # pad to have same length as xy_suffixes

    xcols = ['x' + i for i in xy_suffixes]
    ycols = ['y' + i for i in xy_suffixes]

    phots = []
    for xcol, ycol, fluxcol in zip(xcols, ycols, flux_cols, strict=True):
        init_params = QTable()
        init_params[xcol] = [42]
        init_params[ycol] = [36]
        init_params[fluxcol] = [680]
        phot = psfphot(data, error=error, init_params=init_params)
        assert isinstance(phot, QTable)
        assert len(phot) == 1
        phots.append(phot)

    for phot in phots[1:]:
        assert_allclose(phot['x_fit'], phots[0]['x_fit'])
        assert_allclose(phot['y_fit'], phots[0]['y_fit'])
        assert_allclose(phot['flux_fit'], phots[0]['flux_fit'])


def test_grouped_fit_two_image_psfs():
    """
    Regression test that grouped fits with two different same-class
    PSF models do not reuse a stale cached flat-model class.
    """
    def make_image_psf(sigma2):
        yy, xx = np.mgrid[:21, :21]
        psf_data = np.exp(-((xx - 10.0)**2 + (yy - 10.0)**2)
                          / (2 * sigma2))
        return ImagePSF(psf_data / psf_data.sum())

    def make_scene(psf):
        yy, xx = np.mgrid[:60, :60]
        data = np.zeros((60, 60))
        for (xpos, ypos), flux in zip(((20.0, 20.0), (24.0, 22.0)),
                                      (500.0, 300.0), strict=True):
            data += psf.evaluate(xx, yy, flux, xpos, ypos)
        return data

    init = Table({'x': [20.0, 24.0], 'y': [20.0, 22.0],
                  'flux': [450.0, 280.0], 'group_id': [1, 1]})
    # Disable garbage collection so that a stale cached flat-model
    # class cannot be silently evicted between the fits
    gc.disable()
    try:
        for sigma2 in (1.0, 16.0):
            psf = make_image_psf(sigma2)
            phot = PSFPhotometry(psf, (11, 11))
            result = phot(make_scene(psf), init_params=init.copy())
            assert_allclose(result['flux_fit'], [500.0, 300.0],
                            rtol=1e-3)
    finally:
        gc.enable()


def test_image_psf_spline_built_once(spline_builds):
    """
    Test that PSF photometry builds the spline of an ImagePSF model
    once, instead of once for every source.
    """

    yy, xx = np.mgrid[:21, :21]
    psf_data = np.exp(-((xx - 10.0)**2 + (yy - 10.0)**2) / 8.0)
    psf_data /= psf_data.sum()

    # Four isolated sources and one group of two sources
    xpos = np.array([20.0, 60.0, 20.0, 60.0, 40.0, 44.0])
    ypos = np.array([20.0, 20.0, 60.0, 60.0, 40.0, 42.0])
    fluxes = np.array([500.0, 300.0, 400.0, 600.0, 450.0, 350.0])
    yy, xx = np.mgrid[:81, :81]
    data = np.zeros((81, 81))
    scene_psf = ImagePSF(psf_data)
    for xval, yval, flux in zip(xpos, ypos, fluxes, strict=True):
        data += scene_psf.evaluate(xx, yy, flux, xval, yval)
    init = Table({'x': xpos + 0.2, 'y': ypos - 0.1, 'flux': 0.9 * fluxes,
                  'group_id': [1, 2, 3, 4, 5, 5]})

    psf_model = ImagePSF(psf_data)
    spline_builds.count = 0
    phot = PSFPhotometry(psf_model, (11, 11))
    result = phot(data, init_params=init)
    assert spline_builds.count == 1
    assert_allclose(result['flux_fit'], fluxes, rtol=1e-3)


def test_compound_image_psf_spline_not_rebuilt(spline_builds):
    """
    Test that PSF photometry with a compound model that contains an
    ImagePSF does not build the ImagePSF spline for every source. The
    copies of a compound model are deep copies.
    """

    yy, xx = np.mgrid[:21, :21]
    psf_data = np.exp(-((xx - 10.0)**2 + (yy - 10.0)**2) / 8.0)
    psf_data /= psf_data.sum()
    xpos = np.array([20.0, 60.0, 20.0, 60.0, 40.0])
    ypos = np.array([20.0, 20.0, 60.0, 60.0, 40.0])
    fluxes = np.array([500.0, 300.0, 400.0, 600.0, 450.0])
    yy, xx = np.mgrid[:81, :81]
    data = np.zeros((81, 81))
    scene_psf = ImagePSF(psf_data)
    for xval, yval, flux in zip(xpos, ypos, fluxes, strict=True):
        data += scene_psf.evaluate(xx, yy, flux, xval, yval)
    init = Table({'x': xpos + 0.2, 'y': ypos - 0.1, 'flux': 0.9 * fluxes})

    psf_model = ImagePSF(psf_data) + Const2D(0.0)
    psf_model.x_name = 'x_0_0'
    psf_model.y_name = 'y_0_0'
    psf_model.flux_name = 'flux_0'
    psf_model.amplitude_1.fixed = True
    psf_model(20.0, 20.0)
    spline_builds.count = 0
    phot = PSFPhotometry(psf_model, (11, 11))
    result = phot(data, init_params=init)
    assert spline_builds.count == 0
    assert_allclose(result['flux_fit'], fluxes, rtol=1e-3)


def test_parameter_near_bound_flag_grouped():
    """
    Regression test that the PARAMETER_NEAR_BOUND flag (bit 32) is set
    for grouped sources, matching single-source behavior.
    """
    model = CircularGaussianPRF(fwhm=2.7)
    data, params = make_random_image(
        (50, 50), model, 2, params={'flux': Uniform(500, 500)},
        model_shape=(9, 9), min_separation=15, rng=0)
    # Offset the initial positions so the fit runs into the bound
    init = Table({'x': params['x'] + 2.0, 'y': params['y'],
                  'flux': [500.0, 500.0],
                  'group_id': [1, 1]})
    psfphot = PSFPhotometry(model, (5, 5), xy_bounds=0.5)
    phot = psfphot(data, init_params=init)
    assert np.all(phot['flags'] & 32)


@pytest.mark.parametrize('flux_init', [[500.0, 700.0, 600.0],
                                       [1000.0, 1000.0, 1000.0]])
def test_grouped_fit_fixed_positions(flux_init):
    """
    Regression test that fixed parameters keep their values for grouped
    sources, and that the fluxes are fit when the initial fluxes do or
    do not match the true values.
    """
    model = CircularGaussianPRF(fwhm=3)
    model.x_0.fixed = True
    model.y_0.fixed = True
    sources = Table({'x_0': [20.0, 26.0, 60.0], 'y_0': [20.0, 22.0, 60.0],
                     'flux': [500.0, 700.0, 600.0]})
    data = make_image((80, 80), model, sources, model_shape=(21, 21))
    init = Table({'x': sources['x_0'], 'y': sources['y_0'],
                  'flux': flux_init})
    psfphot = PSFPhotometry(model, (7, 7), grouper=SourceGrouper(10))
    phot = psfphot(data, init_params=init)
    assert_equal(phot['group_size'], [2, 2, 1])
    assert_allclose(phot['x_fit'], sources['x_0'])
    assert_allclose(phot['y_fit'], sources['y_0'])
    assert_allclose(phot['flux_init'], flux_init)
    assert_allclose(phot['flux_fit'], sources['flux'], rtol=1e-4)
    assert_equal(phot['flags'], 0)


def test_grouped_fit_analytic_jacobian():
    """
    Test that a grouped fit of a blended pair with the analytic
    Jacobian of the PSF model agrees with the same fit with the
    finite-difference Jacobian of the fitter.
    """
    model = CircularGaussianPRF(fwhm=3.0)
    sources = Table({'x_0': [20.3, 24.1], 'y_0': [20.6, 22.4],
                     'flux': [500.0, 300.0]})
    data = make_image((45, 45), model, sources, model_shape=(21, 21))
    data += make_gaussian_noise(data.shape, mean=0.0, sigma=0.5, rng=0)
    error = np.full(data.shape, 0.5)
    init = Table({'x': [20.0, 24.0], 'y': [21.0, 22.0],
                  'flux': [450.0, 330.0], 'group_id': [1, 1]})

    psfphot = PSFPhotometry(model, (9, 9))
    phot = psfphot(data, error=error, init_params=init)

    # A PSF model without fit_deriv gives a group model without
    # fit_deriv, so the fitter estimates the Jacobian
    fd_model = model.copy()
    fd_model.fit_deriv = None
    fd_psfphot = PSFPhotometry(fd_model, (9, 9))
    fd_phot = fd_psfphot(data, error=error, init_params=init)

    assert_equal(phot['group_size'], 2)
    assert_equal(phot['flags'], 0)
    assert_equal(fd_phot['flags'], 0)
    assert_allclose(phot['x_fit'], sources['x_0'], atol=0.02)
    assert_allclose(phot['y_fit'], sources['y_0'], atol=0.02)
    assert_allclose(phot['flux_fit'], sources['flux'], rtol=0.03)

    # The tolerances are set by the finite-difference step of
    # astropy < 7.2.3. The results agree to better than 1e-7 with the
    # smaller step of later versions.
    for col in ('x_fit', 'y_fit', 'flux_fit', 'qfit', 'reduced_chi2'):
        assert_allclose(phot[col], fd_phot[col], rtol=1e-4)
    for col in ('x_err', 'y_err', 'flux_err', 'cfit'):
        assert_allclose(phot[col], fd_phot[col], rtol=5e-3)


@pytest.mark.parametrize('sign', [1, -1])
def test_exact_fit_metrics_not_negative_zero(sign):
    """
    Test that an exact fit gives ``qfit`` and ``cfit`` values of zero
    without a negative sign, for both positive and negative fit fluxes.
    """
    model = CircularGaussianPRF(fwhm=3)
    model.x_0.fixed = True
    model.y_0.fixed = True
    sources = Table({'x_0': [20.0, 60.0], 'y_0': [20.0, 60.0],
                     'flux': [sign * 300.0, sign * 1600.0]})
    data = make_image((80, 80), model, sources, model_shape=(21, 21))
    init = Table({'x': sources['x_0'], 'y': sources['y_0'],
                  'flux': sources['flux']})
    phot = PSFPhotometry(model, (7, 7))(data, init_params=init)
    for colname in ('qfit', 'cfit'):
        assert_equal(phot[colname], 0.0)
        assert not np.any(np.signbit(phot[colname]))


def test_int_data_with_local_bkg():
    """
    Regression test that integer-dtype data works with a float
    local_bkg column.
    """
    model = CircularGaussianPRF(fwhm=2.7)
    data, params = make_random_image(
        (50, 50), model, 3, params={'flux': Uniform(500, 700)},
        model_shape=(9, 9), min_separation=10, rng=0)
    data = (data * 100).astype(int)
    init = Table({'x': params['x'], 'y': params['y'],
                  'local_bkg': [10.5, 10.5, 10.5]})
    psfphot = PSFPhotometry(model, (5, 5), aperture_radius=4)
    phot = psfphot(data, init_params=init)
    assert len(phot) == 3


def test_grouper(test_data):
    data, error, sources = test_data

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(6.0, 2.0)
    grouper = SourceGrouper(min_separation=20)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            grouper=grouper, aperture_radius=4)
    phot = psfphot(data, error=error)
    assert isinstance(phot, QTable)
    assert len(phot) == len(sources)
    assert_equal(phot['group_id'], (1, 2, 3, 4, 5, 5, 5, 6, 6, 7))
    assert_equal(phot['group_size'], (1, 1, 1, 1, 3, 3, 3, 2, 2, 1))


def test_grouper_init_params(test_data):
    data, error, _ = test_data

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(6.0, 2.0)
    grouper = SourceGrouper(min_separation=20)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            grouper=grouper, aperture_radius=4)
    phot0 = psfphot(data, error=error)

    init_params = QTable()
    init_params['id'] = phot0['id']
    init_params['group_id'] = 1
    init_params['x'] = phot0['x_init']
    init_params['y'] = phot0['y_init']
    init_params['flux'] = phot0['flux_init']
    phot1 = psfphot(data, error=error, init_params=init_params)
    n_sources = len(phot1)
    assert isinstance(phot1, QTable)
    assert_equal(phot1['group_id'], np.ones(n_sources, dtype=int))
    assert_equal(phot1['group_size'],
                 np.ones(n_sources, dtype=int) * n_sources)

    # Test with grouper=None
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            grouper=None, aperture_radius=4)
    phot2 = psfphot(data, error=error, init_params=init_params)
    assert isinstance(phot2, QTable)
    assert_equal(phot2['group_id'], np.ones(n_sources, dtype=int))
    assert_equal(phot2['group_size'],
                 np.ones(n_sources, dtype=int) * n_sources)


def test_grouper_not_mutated_by_group_id():
    """
    Regression test that a call with init_params['group_id'] does
    not disable the grouper for subsequent calls.
    """
    model = CircularGaussianPRF(fwhm=2.7)
    data, true_params = make_random_image(
        (80, 80), model, 10, params={'flux': Uniform(500, 700)},
        model_shape=(9, 9), min_separation=3, rng=0)
    init = Table({'x': true_params['x'], 'y': true_params['y']})
    grouper = SourceGrouper(min_separation=10)
    psfphot = PSFPhotometry(model, (5, 5), grouper=grouper,
                            aperture_radius=4)
    phot1 = psfphot(data, init_params=init)

    init2 = init.copy()
    init2['group_id'] = np.ones(len(init2), dtype=int)
    psfphot(data, init_params=init2)
    assert psfphot.grouper is grouper

    phot3 = psfphot(data, init_params=init)
    assert_equal(phot1['group_id'], phot3['group_id'])


def test_large_group_warning():
    psf_model = CircularGaussianPRF(flux=1, fwhm=2)
    grouper = SourceGrouper(min_separation=50)
    model_shape = (5, 5)
    fit_shape = (5, 5)
    n_sources = 50
    shape = (301, 301)
    data, true_params = make_random_image(
        shape, psf_model, n_sources,
        params={'flux': Uniform(500, 700)},
        model_shape=model_shape, min_separation=10, rng=0)
    match = 'Some groups have more than'
    psfphot = PSFPhotometry(psf_model, fit_shape, grouper=grouper)
    with pytest.warns(AstropyUserWarning, match=match):
        psfphot(data, init_params=true_params)


def _union_fit_pixels(shape, x, y, *, fit_shape):
    """
    Return the (y, x) indices of the unique pixels in the union of the
    fit boxes centered on the input positions.
    """
    union = np.zeros(shape, dtype=bool)
    for x_cen, y_cen in zip(x, y, strict=True):
        slices, _ = overlap_slices(shape, fit_shape, (y_cen, x_cen),
                                   mode='trim')
        union[slices] = True
    return np.nonzero(union)


def _expected_group_covariances(psf_model, x, y, flux, *, shape, fit_shape,
                                sigma):
    """
    Return the (flux, x, y) covariance matrix expected for each source
    of a group.

    The covariance of the group is the inverse of the Fisher matrix of
    the model Jacobian on the unique pixels of the union of the fit
    boxes. The parameters are in the order of the model parameters.
    """
    yy, xx = _union_fit_pixels(shape, x, y, fit_shape=fit_shape)
    step = 1.0e-5
    columns = []
    for x_cen, y_cen, flux_val in zip(x, y, flux, strict=True):
        model = psf_model.copy()
        model.x_0 = x_cen
        model.y_0 = y_cen
        model.flux = flux_val
        columns.append(model(xx, yy) / flux_val)
        for name in ('x_0', 'y_0'):
            value = getattr(model, name).value
            setattr(model, name, value + step)
            upper = model(xx, yy)
            setattr(model, name, value - step)
            lower = model(xx, yy)
            setattr(model, name, value)
            columns.append((upper - lower) / (2.0 * step))

    jacobian = np.transpose(columns)
    group_cov = np.linalg.inv(jacobian.T @ jacobian / sigma**2)
    return [group_cov[i:i + 3, i:i + 3] for i in range(0, len(columns), 3)]


def _make_sources_image(psf_model, x, y, flux, *, shape):
    """
    Return an image of the PSF model evaluated at each source over the
    whole image.
    """
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    data = np.zeros(shape)
    for x_cen, y_cen, flux_val in zip(x, y, flux, strict=True):
        model = psf_model.copy()
        model.x_0 = x_cen
        model.y_0 = y_cen
        model.flux = flux_val
        data += model(xx, yy)
    return data


@pytest.mark.parametrize(('x', 'y', 'grouped'), [
    ((30.2,), (30.4,), False),  # isolated source
    ((20.2, 32.3), (30.4, 30.1), True),  # group with disjoint fit boxes
    ((28.2, 32.3), (28.4, 31.3), True),  # overlapping fit boxes
    ((29.2, 31.3), (29.4, 31.3), True),  # strongly overlapping fit boxes
])
def test_group_fit_errors(x, y, grouped):
    """
    Test that the parameter errors of a group fit count each pixel of
    the union of the fit boxes once.

    A pixel in the fit boxes of two sources is a single measurement, so
    the errors must equal those from the model Jacobian on the unique
    pixels.
    """
    psf_model = GaussianPRF(x_fwhm=2, y_fwhm=4, theta=30)
    shape = (61, 61)
    fit_shape = (9, 9)
    sigma = 0.5
    flux = (500.0, 700.0)[:len(x)]
    init_params = Table({'x': x, 'y': y, 'flux': flux})

    # The data are noiseless so that the fit stays at the true
    # parameters, where the expected covariance is evaluated
    data = _make_sources_image(psf_model, x, y, flux, shape=shape)
    error = np.full(shape, sigma)

    grouper = SourceGrouper(min_separation=20) if grouped else None
    psfphot = PSFPhotometry(psf_model, fit_shape, grouper=grouper)
    phot = psfphot(data, error=error, init_params=init_params)
    assert_equal(phot['group_size'], len(x))
    assert_equal(phot['n_pixels_fit'], 81)

    expected = _expected_group_covariances(psf_model, x, y, flux,
                                           shape=shape, fit_shape=fit_shape,
                                           sigma=sigma)

    # The fitter estimates the Jacobian of a group model with finite
    # differences. The step used by astropy < 7.2.3 and by astropy
    # 8.0.0 and 8.0.1 is large enough to change the errors by 1e-4 and
    # the correlation coefficients by 1e-3. Counting the pixels shared
    # by two fit boxes twice changes the errors by 9 to 29% and the
    # correlation coefficients by 0.3 to 0.5.
    for i, cov in enumerate(expected):
        assert_allclose(phot['flux_err'][i], np.sqrt(cov[0, 0]), rtol=1e-3)
        assert_allclose(phot['x_err'][i], np.sqrt(cov[1, 1]), rtol=1e-3)
        assert_allclose(phot['y_err'][i], np.sqrt(cov[2, 2]), rtol=1e-3)

        # Compare the correlation coefficients, because the covariances
        # between the flux and the position are close to zero
        norm = np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
        assert_allclose(psfphot.fit_info[i]['param_cov'] / norm, cov / norm,
                        atol=5e-3)


@pytest.fixture(name='blended_pair')
def fixture_blended_pair():
    """
    Two sources whose (9, 9) fit boxes share 30 pixels.
    """
    psf_model = GaussianPRF(x_fwhm=2, y_fwhm=4, theta=30)
    shape = (61, 61)
    sigma = 0.5
    init_params = Table({'x': (28.2, 32.3), 'y': (28.4, 31.3),
                         'flux': (500.0, 700.0)})
    data = _make_sources_image(psf_model, init_params['x'], init_params['y'],
                               init_params['flux'], shape=shape)
    data += make_gaussian_noise(shape, mean=0, sigma=sigma, rng=0)
    error = np.full(shape, sigma)

    return psf_model, data, error, init_params


def test_group_fit_metrics_overlap(blended_pair):
    """
    Test that the fit metrics of a source with a fit box that overlaps
    another one are calculated over all the pixels of its own fit box.
    """
    psf_model, data, error, init_params = blended_pair
    fit_shape = (9, 9)
    mask = np.zeros(data.shape, dtype=bool)
    mask[30, 30] = True  # in both fit boxes

    grouper = SourceGrouper(min_separation=20)
    psfphot = PSFPhotometry(psf_model, fit_shape, grouper=grouper)
    phot = psfphot(data, error=error, mask=mask, init_params=init_params)
    assert_equal(phot['group_size'], 2)
    assert_equal(phot['n_pixels_fit'], 80)

    model = _make_sources_image(psf_model, phot['x_fit'], phot['y_fit'],
                                phot['flux_fit'], shape=data.shape)
    residual = data - model
    for row in phot:
        slices, _ = overlap_slices(data.shape, fit_shape,
                                   (row['y_init'], row['x_init']),
                                   mode='trim')
        box_residual = residual[slices][~mask[slices]]
        qfit = np.sum(np.abs(box_residual)) / row['flux_fit']
        cen_residual = residual[round(row['y_init']), round(row['x_init'])]
        reduced_chi2 = np.sum((box_residual / error[0, 0])**2) / (80 - 3)
        assert_allclose(row['qfit'], qfit)
        assert_allclose(row['cfit'], cen_residual / row['flux_fit'])
        assert_allclose(row['reduced_chi2'], reduced_chi2)


def test_group_fit_local_bkg_overlap(blended_pair):
    """
    Test that a pixel in the fit boxes of several sources of a group
    has the mean of their local backgrounds subtracted.
    """
    psf_model, data, error, init_params = blended_pair
    fit_shape = (9, 9)
    local_bkg = (1.0, 3.0)
    grouper = SourceGrouper(min_separation=20)
    psfphot = PSFPhotometry(psf_model, fit_shape, grouper=grouper)

    init_params_bkg = init_params.copy()
    init_params_bkg['local_bkg'] = local_bkg
    phot = psfphot(data, error=error, init_params=init_params_bkg)
    assert_equal(phot['group_size'], 2)

    bkg_sum = np.zeros(data.shape)
    n_boxes = np.zeros(data.shape)
    for row, bkg in zip(init_params, local_bkg, strict=True):
        slices, _ = overlap_slices(data.shape, fit_shape,
                                   (row['y'], row['x']), mode='trim')
        bkg_sum[slices] += bkg
        n_boxes[slices] += 1
    assert np.count_nonzero(n_boxes == 2) == 30
    bkg = bkg_sum / np.maximum(n_boxes, 1)

    phot_ref = psfphot(data - bkg, error=error, init_params=init_params)
    for name in ('x_fit', 'y_fit', 'flux_fit', 'x_err', 'y_err', 'flux_err',
                 'qfit', 'cfit', 'reduced_chi2'):
        assert_allclose(phot[name], phot_ref[name], rtol=1e-6)


@pytest.mark.parametrize('fitter', [TRFLSQFitter(), LevMarLSQFitter()])
def test_group_fit_too_few_unique_pixels(fitter):
    """
    Test flag=256 for a group with fewer unique pixels than fitted
    parameters.
    """
    psf_model = CircularGaussianPRF(fwhm=2.0)
    shape = (21, 21)
    init_params = Table({'x': (10.1, 10.3), 'y': (10.0, 10.2),
                         'flux': (500.0, 700.0)})
    data = _make_sources_image(psf_model, init_params['x'], init_params['y'],
                               init_params['flux'], shape=shape)

    # Both fit boxes are the same 9 pixels, of which 5 are unmasked.
    # That is enough for the 3 parameters of one source, but not for
    # the 6 parameters of the group.
    mask = np.zeros(shape, dtype=bool)
    mask[9, 9:12] = True
    mask[10, 9] = True

    grouper = SourceGrouper(min_separation=5)
    psfphot = PSFPhotometry(psf_model, (3, 3), grouper=grouper,
                            fitter=fitter)
    phot = psfphot(data, mask=mask, init_params=init_params)
    assert_equal(phot['group_size'], 2)
    assert_equal(phot['n_pixels_fit'], 5)
    assert np.all(np.isnan(phot['x_fit']))
    assert np.all(np.isnan(phot['flux_err']))
    assert np.all((phot['flags'] & 256) == 256)


def test_local_bkg(test_data):
    data, error, sources = test_data

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(6.0, 2.0)
    grouper = SourceGrouper(min_separation=20)
    bkgstat = MMMBackground()
    local_bkg_estimator = LocalBackground(5, 10, bkg_estimator=bkgstat)
    finder = DAOStarFinder(10.0, 2.0)

    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            grouper=grouper, aperture_radius=4,
                            local_bkg_estimator=local_bkg_estimator)
    phot = psfphot(data, error=error)
    assert np.count_nonzero(phot['local_bkg']) == len(sources)


def test_local_bkg_init_flux():
    """
    Test that the aperture-based initial flux has the local background
    subtracted over the whole aperture area.
    """
    model = CircularGaussianPRF(fwhm=3)
    sources = Table({'x_0': [30.0, 2.0], 'y_0': [30.0, 30.0],
                     'flux': [1000.0, 1000.0]})
    data = make_image((61, 61), model, sources, model_shape=(31, 31))
    data += 5.0
    init = Table({'x': sources['x_0'], 'y': sources['y_0'],
                  'local_bkg': [5.0, 5.0]})
    psfphot = PSFPhotometry(model, (7, 7), aperture_radius=5)
    phot = psfphot(data, init_params=init)

    # The aperture of the second source is cut off by the image edge
    assert_allclose(phot['flux_init'][0], 1000.0, rtol=1e-3)
    assert 950 < phot['flux_init'][1] < 1000
    assert_allclose(phot['flux_fit'], 1000.0)


def test_local_bkg_nonfinite(test_data):
    """
    Test that nonfinite local background values are handled correctly.

    When local_bkg is NaN or inf, the code should:

    1. Report the actual local_bkg value in the output table
    2. Not subtract it from the data before fitting
    3. Set a flag indicating nonfinite local background
    """
    data, error, _ = test_data

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(10.0, 2.0)

    # Find sources using the finder
    sources = finder(data)

    # Add nonfinite local_bkg values to init_params
    sources['local_bkg'] = np.zeros(len(sources))
    sources['local_bkg'][0] = np.nan
    sources['local_bkg'][1] = np.inf
    sources['local_bkg'][2] = -np.inf

    # Perform PSF photometry with init_params containing nonfinite local_bkg
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4)
    phot = psfphot(data, error=error, init_params=sources)

    # Check that nonfinite local_bkg values are preserved in output
    assert np.isnan(phot['local_bkg'][0])
    assert np.isinf(phot['local_bkg'][1])
    assert np.isinf(phot['local_bkg'][2])

    # Check that flags are set correctly (bit 2048 for nonfinite local_bkg)
    assert phot['flags'][0] & 2048
    assert phot['flags'][1] & 2048
    assert phot['flags'][2] & 2048

    # Check that sources with finite local_bkg don't have this flag
    if len(phot) > 3:
        assert not (phot['flags'][3] & 2048)


@pytest.mark.parametrize('column_type',
                         ['masked_column', 'masked_column_unit',
                          'masked_quantity'])
def test_local_bkg_masked(test_data, column_type):
    """
    Test that masked local_bkg values are handled as nonfinite values.

    The results must match those for NaN values in place of the masked
    values, so the values under the mask are never used.
    """
    data, error, true_params = test_data
    xy = {'x': true_params['x'], 'y': true_params['y']}
    local_bkg = np.ones(len(true_params))
    local_bkg_mask = np.zeros(len(true_params), dtype=bool)
    local_bkg_mask[[0, 3]] = True
    local_bkg_masked = np.where(local_bkg_mask, 500.0, local_bkg)
    local_bkg_nan = np.where(local_bkg_mask, np.nan, local_bkg)

    unit = u.Jy
    if column_type == 'masked_column':
        masked_col = MaskedColumn(local_bkg_masked, mask=local_bkg_mask)
        init_masked = Table({**xy, 'local_bkg': masked_col})
        init_nan = Table({**xy, 'local_bkg': local_bkg_nan})
    else:
        data = data << unit
        error = error << unit
        init_nan = QTable({**xy, 'local_bkg': local_bkg_nan << unit})
        if column_type == 'masked_column_unit':
            # A Table stores a column with a unit as a MaskedColumn
            masked_col = MaskedColumn(local_bkg_masked, mask=local_bkg_mask,
                                      unit=unit)
            init_masked = Table({**xy, 'local_bkg': masked_col})
        else:
            masked_col = Masked(local_bkg_masked << unit,
                                mask=local_bkg_mask)
            init_masked = QTable({**xy, 'local_bkg': masked_col})

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    psfphot = PSFPhotometry(psf_model, (5, 5), aperture_radius=4)
    phot_nan = psfphot(data, error=error, init_params=init_nan)
    resid_nan = psfphot.make_residual_image(data, include_local_bkg=True)
    phot = psfphot(data, error=error, init_params=init_masked)
    resid = psfphot.make_residual_image(data, include_local_bkg=True)

    assert not hasattr(phot['local_bkg'], 'mask')
    if column_type != 'masked_column':
        assert phot['local_bkg'].unit == unit
    assert_equal(phot['flags'] & 2048 > 0, local_bkg_mask)
    for col in ('local_bkg', 'flux_init', 'flux_fit', 'flux_err', 'flags'):
        assert_equal(np.asarray(phot[col]), np.asarray(phot_nan[col]))
    assert_equal(np.asarray(resid), np.asarray(resid_nan))

    # The input table is not modified
    assert_equal(init_masked['local_bkg'].mask, local_bkg_mask)


def test_local_bkg_nonfinite_measured(test_data):
    """
    Test that nonfinite local background values measured from the image
    are handled correctly.

    When the LocalBackground estimator returns NaN (e.g., due to a fully
    masked region), the code should:

    1. Report the NaN local_bkg value in the output table
    2. Not subtract it from the data before fitting
    3. Set a flag (bit 2048) indicating nonfinite local background
    """
    data, error, _ = test_data

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(10.0, 2.0)

    # Create a mask that will cause LocalBackground to return NaN for
    # some sources (mask out a large region around a source)
    mask = np.ones(data.shape, dtype=bool)
    mask[44:54, 58:68] = False  # around source at ~(63, 48)
    mask[70:, :20] = False  # two sources

    bkgstat = MMMBackground()
    local_bkg_estimator = LocalBackground(10, 25, bkg_estimator=bkgstat)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4,
                            local_bkg_estimator=local_bkg_estimator)
    phot = psfphot(data, error=error, mask=mask)

    assert_equal(phot['flags'], [2048, 0, 0])
    assert np.isnan(phot['local_bkg'][0])
    assert np.all(np.isfinite(phot['local_bkg'][1:]))
    assert np.all(phot['flux_fit'] > 0)
    assert np.all(phot['flux_err'] > 0)


@pytest.mark.parametrize('grouper', [None, SourceGrouper(20)])
def test_all_params_fixed(test_data, grouper):
    """
    Test that a PSF model with no free parameters raises a clear error.
    """
    data, error, _ = test_data

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    psf_model.x_0.fixed = True
    psf_model.y_0.fixed = True
    psf_model.flux.fixed = True
    fit_shape = (5, 5)
    finder = DAOStarFinder(6.0, 2.0)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            grouper=grouper, aperture_radius=4)

    match = 'psf_model has no free parameters to fit'
    with pytest.raises(ValueError, match=match):
        psfphot(data, error=error)


def test_fixed_params_units(test_data):
    data, error, _ = test_data
    unit = u.nJy

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    psf_model.x_0.fixed = False
    psf_model.y_0.fixed = False
    psf_model.flux.fixed = True
    fit_shape = (5, 5)
    finder = DAOStarFinder(6.0 * unit, 2.0)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4)

    phot = psfphot(data << unit, error=error << unit)
    assert phot['local_bkg'].unit == unit
    assert phot['flux_init'].unit == unit
    assert phot['flux_fit'].unit == unit
    assert phot['flux_err'].unit == unit


def test_fit_warning(test_data):
    data, _, _ = test_data

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    psf_model.flux.fixed = False
    psf_model.fwhm.bounds = (None, None)
    fit_shape = (5, 5)
    fitter = LMLSQFitter()  # uses "status" instead of "ierr"
    finder = DAOStarFinder(6.0, 2.0)
    # Set fitter_maxiters = 1 so that the fit error status is set
    psfphot = PSFPhotometry(psf_model, fit_shape, fitter=fitter,
                            fitter_maxiters=1, finder=finder,
                            aperture_radius=4)

    match = r'One or more fit\(s\) may not have converged.'
    with pytest.warns(AstropyUserWarning, match=match):
        phot = psfphot(data)

    # Check that flag=8 is set for these sources
    assert np.all(phot['flags'] & 8)


def test_fitter_no_maxiters_no_metrics(test_data):
    """
    Test with a fitter that does not have a maxiters parameter and does
    not produce a residual array.
    """
    data, error, _ = test_data

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    psf_model.flux.fixed = False
    fit_shape = (5, 5)
    fitter = SimplexLSQFitter()  # does not produce residual array
    finder = DAOStarFinder(6.0, 2.0)
    match = "'fitter_maxiters' will be ignored because the fitter's"
    with pytest.warns(AstropyUserWarning, match=match):
        psfphot = PSFPhotometry(psf_model, fit_shape, fitter=fitter,
                                finder=finder, aperture_radius=4)
    phot = psfphot(data, error=error)
    colnames = ('qfit', 'cfit', 'reduced_chi2')
    for col in colnames:
        assert np.all(np.isnan(phot[col]))


def test_xy_bounds(test_data):
    data, error, _ = test_data

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    init_params = QTable()
    init_params['x'] = [64.5]
    init_params['y'] = [50.5]
    xy_bounds = (1, 1)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=None,
                            aperture_radius=4, xy_bounds=xy_bounds)
    phot = psfphot(data, error=error, init_params=init_params)
    assert len(phot) == len(init_params)
    assert_allclose(phot['x_fit'], 63.5)  # at lower bound
    assert_allclose(phot['y_fit'], 49.5)  # at lower bound

    psfphot2 = PSFPhotometry(psf_model, fit_shape, finder=None,
                             aperture_radius=4, xy_bounds=1)
    phot2 = psfphot2(data, error=error, init_params=init_params)
    cols = ('x_fit', 'y_fit', 'flux_fit')
    for col in cols:
        assert np.all(phot[col] == phot2[col])

    xy_bounds = (None, 1)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=None,
                            aperture_radius=4, xy_bounds=xy_bounds)
    phot = psfphot(data, error=error, init_params=init_params)
    assert phot['x_fit'] < 63.5
    assert_allclose(phot['y_fit'], 49.5)  # at lower bound

    # Start closer to the source in y because the fit converges slowly
    # from y=50.5 while x_0 is held at its bound.
    xy_bounds = (1, None)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=None,
                            aperture_radius=4, xy_bounds=xy_bounds)
    init_params['y'] = [49.5]
    phot = psfphot(data, error=error, init_params=init_params)
    assert_allclose(phot['x_fit'], 63.5)  # at lower bound
    assert phot['y_fit'] < 49.5

    xy_bounds = (None, None)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=None,
                            aperture_radius=4, xy_bounds=xy_bounds)
    init_params['x'] = [62.5]
    init_params['y'] = [48.5]
    phot = psfphot(data, error=error, init_params=init_params)
    assert phot['x_fit'] < 62.8
    assert phot['y_fit'] < 48.2
    assert phot['flags'] == 0

    # Test invalid inputs
    match = 'xy_bounds must have 1 or 2 elements'
    with pytest.raises(ValueError, match=match):
        PSFPhotometry(psf_model, fit_shape, xy_bounds=(1, 2, 3))
    match = 'xy_bounds must be a 1D array'
    with pytest.raises(ValueError, match=match):
        PSFPhotometry(psf_model, fit_shape, xy_bounds=np.ones((1, 1)))
    match = 'xy_bounds must be strictly positive'
    with pytest.raises(ValueError, match=match):
        PSFPhotometry(psf_model, fit_shape, xy_bounds=(-1, 2))
    match = 'xy_bounds must be finite'
    with pytest.raises(ValueError, match=match):
        PSFPhotometry(psf_model, fit_shape, xy_bounds=(np.nan, 2))
    match = 'xy_bounds must be numeric'
    with pytest.raises(ValueError, match=match):
        PSFPhotometry(psf_model, fit_shape, xy_bounds='a')


def test_grouper_with_xy_bounds(test_data):
    """
    Test source grouping functionality with xy_bounds applied.
    """
    data, error, _ = test_data

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)

    init_params = QTable()
    init_params['x_init'] = [20.0, 22.0, 25.0]
    init_params['y_init'] = [20.0, 21.0, 23.0]
    init_params['flux_init'] = [1000.0, 800.0, 600.0]

    # Test with grouper and xy_bounds
    grouper = SourceGrouper(min_separation=5)
    xy_bounds = (1.0, 1.5)  # Different bounds for x and y

    psfphot = PSFPhotometry(psf_model, fit_shape, finder=None,
                            grouper=grouper, xy_bounds=xy_bounds,
                            aperture_radius=4)

    phot = psfphot(data, error=error, init_params=init_params)

    # Verify sources were grouped
    assert len(phot) == len(init_params)
    assert len(np.unique(phot['group_id'])) < len(phot)

    # Verify that xy_bounds were applied during fitting.
    # The fitted positions should be constrained.
    for i, row in enumerate(phot):
        x_init = init_params['x_init'][i]
        y_init = init_params['y_init'][i]
        x_fit = row['x_fit']
        y_fit = row['y_fit']

        # Check that fitted positions are within bounds
        # (allowing some tolerance for fitting convergence)
        assert abs(x_fit - x_init) <= xy_bounds[0] + 0.1
        assert abs(y_fit - y_init) <= xy_bounds[1] + 0.1

    # Test that the flat model creation worked with xy_bounds
    flat_model = psfphot._psf_fitter.make_psf_model(init_params)
    if len(init_params) > 1:
        # For multiple sources, check flat model has correct structure
        assert hasattr(flat_model, 'flux_0')
        assert hasattr(flat_model, 'x_0_0')
        assert hasattr(flat_model, 'y_0_0')
        if len(init_params) > 1:
            assert hasattr(flat_model, 'flux_1')
            assert hasattr(flat_model, 'x_0_1')
            assert hasattr(flat_model, 'y_0_1')


def test_negative_xy():
    sources = Table()
    sources['id'] = np.arange(3) + 1
    sources['flux'] = 1
    sources['x_0'] = [-1.4, 15.2, -0.7]
    sources['y_0'] = [-0.3, -0.4, 18.7]
    sources['sigma'] = 3.1
    shape = (31, 31)
    psf_model = CircularGaussianPRF(flux=1, fwhm=3.1)
    data = make_image(shape, psf_model, sources)
    fit_shape = (11, 11)
    psfphot = PSFPhotometry(psf_model, fit_shape, aperture_radius=10)
    phot = psfphot(data, init_params=sources)
    assert_equal(phot['x_init'], sources['x_0'])
    assert_equal(phot['y_init'], sources['y_0'])


def test_init_params_xy_with_units():
    """
    Test that init_params table x/y columns with units are accepted.
    """
    shape = (41, 41)
    psf_model = CircularGaussianPRF(flux=500, fwhm=3.0)
    data = np.zeros(shape)
    init_params = QTable()
    init_params['x'] = [20.0] * u.pixel  # units should be stripped
    init_params['y'] = [20.0] * u.pixel
    init_params['flux'] = [500]
    fit_shape = (5, 5)
    psfphot = PSFPhotometry(psf_model, fit_shape, aperture_radius=None)
    phot = psfphot(data, init_params=init_params)
    assert len(phot) == 1
    assert_equal(phot['x_init'][0], 20.0)
    assert_equal(phot['y_init'][0], 20.0)

    finder = make_mock_finder('x', 'y', units=True)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4)
    phot = psfphot(data, init_params=None)
    assert len(phot) == 1
    assert_equal(phot['x_init'][0], 25.1)
    assert_equal(phot['y_init'][0], 24.9)


def test_out_of_bounds_centroids():
    sources = Table()
    sources['id'] = np.arange(8) + 1
    sources['flux'] = 1
    sources['x_0'] = [-1.4, 34.5, 14.2, -0.7, 34.5, 14.2, 51.3, 52.0]
    sources['y_0'] = [13, -0.2, -1.6, 40, 51.1, 50.9, 12.2, 42.3]
    sources['sigma'] = 3.1

    shape = (51, 51)
    psf_model = CircularGaussianPRF(flux=1, fwhm=3.1)
    data = make_image(shape, psf_model, sources)
    fit_shape = (11, 11)
    psfphot = PSFPhotometry(psf_model, fit_shape, aperture_radius=10)

    phot = psfphot(data, init_params=sources)

    # At least one of the best-fit centroids should be out of the bounds
    # of the dataset, producing a masked value in the `cfit` column.
    assert np.any(np.isnan(phot['cfit']))


def test_make_psf_model():
    normalize = False
    sigma = 3.0
    amplitude = 1.0 / (2 * np.pi * sigma**2)
    xcen = ycen = 0.0
    psf0 = Gaussian2D(amplitude, xcen, ycen, sigma, sigma)
    with pytest.warns(PhotutilsDeprecationWarning):
        psf1 = make_psf_model(psf0, x_name='x_mean', y_name='y_mean',
                              normalize=normalize)
    with pytest.warns(PhotutilsDeprecationWarning):
        psf2 = make_psf_model(psf0, normalize=normalize)
    with pytest.warns(PhotutilsDeprecationWarning):
        psf3 = make_psf_model(psf0, x_name='x_mean', normalize=normalize)
    with pytest.warns(PhotutilsDeprecationWarning):
        psf4 = make_psf_model(psf0, y_name='y_mean', normalize=normalize)

    yy, xx = np.mgrid[0:101, 0:101]
    psf = psf1.copy()
    xval = 48
    yval = 52
    flux = 14.51
    psf.x_mean_2 = xval
    psf.y_mean_2 = yval
    data = psf(xx, yy) * flux

    fit_shape = 7
    init_params = Table([[46.1], [57.3], [7.1]],
                        names=['x_0', 'y_0', 'flux_0'])
    phot1 = PSFPhotometry(psf1, fit_shape, aperture_radius=None)
    tbl1 = phot1(data, init_params=init_params)

    phot2 = PSFPhotometry(psf2, fit_shape, aperture_radius=None)
    tbl2 = phot2(data, init_params=init_params)

    phot3 = PSFPhotometry(psf3, fit_shape, aperture_radius=None)
    tbl3 = phot3(data, init_params=init_params)

    phot4 = PSFPhotometry(psf4, fit_shape, aperture_radius=None)
    tbl4 = phot4(data, init_params=init_params)

    assert_allclose((tbl1['x_fit'][0], tbl1['y_fit'][0],
                     tbl1['flux_fit'][0]), (xval, yval, flux))
    assert_allclose((tbl2['x_fit'][0], tbl2['y_fit'][0],
                     tbl2['flux_fit'][0]), (xval, yval, flux))
    assert_allclose((tbl3['x_fit'][0], tbl3['y_fit'][0],
                     tbl3['flux_fit'][0]), (xval, yval, flux))
    assert_allclose((tbl4['x_fit'][0], tbl4['y_fit'][0],
                     tbl4['flux_fit'][0]), (xval, yval, flux))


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


@pytest.mark.parametrize(('x_col', 'y_col'), FINDER_COLUMN_NAMES)
def test_finder_column_names(x_col, y_col):
    """
    Test that PSFPhotometry works correctly with a finder that returns
    different column names for source positions.
    """
    finder = make_mock_finder(x_col, y_col)

    sources = Table()
    sources['id'] = [1]
    sources['flux'] = 7.0
    sources['x_0'] = 25.0
    sources['y_0'] = 25.0
    shape = (31, 31)
    psf_model = CircularGaussianPRF(flux=1.0, fwhm=3.1)
    data = make_image(shape, psf_model, sources)

    fit_shape = (9, 9)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=10)

    # Invalid column names should raise an error
    if x_col == 'x_invalid' or y_col == 'y_invalid':
        match = 'must contain columns for x and y coordinates'
        with pytest.raises(ValueError, match=match):
            psfphot(data)
        return

    phot_tbl = psfphot(data)

    assert len(phot_tbl) == 1
    assert_allclose(phot_tbl['x_init'][0], 25.1)
    assert_allclose(phot_tbl['y_init'][0], 24.9)
    assert_allclose(phot_tbl['x_fit'][0], 25.0, atol=1e-6)
    assert_allclose(phot_tbl['y_fit'][0], 25.0, atol=1e-6)
    assert_allclose(phot_tbl['flux_fit'][0], 7.0, rtol=1e-6)


def test_finder_mismatched_position_columns():
    """
    Test that finder x and y columns with different suffixes are not
    combined.
    """
    finder = make_mock_finder('x_centroid', 'y_peak')
    psf_model = CircularGaussianPRF(flux=1.0, fwhm=3.1)
    psfphot = PSFPhotometry(psf_model, (9, 9), finder=finder,
                            aperture_radius=10)
    match = 'must contain columns for x and y coordinates'
    with pytest.raises(ValueError, match=match):
        psfphot(np.ones((31, 31)))


def test_init_params_mismatched_position_columns():
    """
    Test that init_params x and y columns with different suffixes are
    not combined.
    """
    psf_model = CircularGaussianPRF(flux=1.0, fwhm=3.1)
    psfphot = PSFPhotometry(psf_model, (9, 9), aperture_radius=10)
    tbl = Table({'x_centroid': [15.0], 'y_peak': [15]})
    match = 'init_params must contain valid column names'
    with pytest.raises(ValueError, match=match):
        psfphot(np.ones((31, 31)), init_params=tbl)


@pytest.mark.parametrize('unpaired_col', ['x_init', 'y_init'])
def test_init_params_unpaired_position_column(unpaired_col):
    """
    Test that a position column without a matching partner is ignored
    in favor of a complete x and y pair.
    """
    yy, xx = np.mgrid[:31, :31]
    data = CircularGaussianPRF(flux=7.0, x_0=15.0, y_0=15.0, fwhm=3.1)(xx, yy)
    psf_model = CircularGaussianPRF(flux=1.0, fwhm=3.1)
    psfphot = PSFPhotometry(psf_model, (9, 9), aperture_radius=10)

    tbl = Table({unpaired_col: [10.0], 'x_centroid': [15.1],
                 'y_centroid': [14.9]})
    phot_tbl = psfphot(data, init_params=tbl)
    assert_allclose(phot_tbl['x_init'][0], 15.1)
    assert_allclose(phot_tbl['y_init'][0], 14.9)
    assert tbl.colnames == [unpaired_col, 'x_centroid', 'y_centroid']


def test_init_params_position_column_priority():
    """
    Test the priority order of the position column names.
    """
    yy, xx = np.mgrid[:31, :31]
    data = CircularGaussianPRF(flux=7.0, x_0=15.0, y_0=15.0, fwhm=3.1)(xx, yy)
    psf_model = CircularGaussianPRF(flux=1.0, fwhm=3.1)
    psfphot = PSFPhotometry(psf_model, (9, 9), aperture_radius=10)

    tbl = Table()
    suffixes = ('_peak', '_pos', '_cen', '_center', '_centroid', '_0', '',
                '_init', '_fit')
    for i, suffix in enumerate(suffixes):
        value = 14.6 + 0.1 * i
        tbl[f'x{suffix}'] = [value]
        tbl[f'y{suffix}'] = [value]
        phot_tbl = psfphot(data, init_params=tbl)
        assert_allclose(phot_tbl['x_init'][0], value)
        assert_allclose(phot_tbl['y_init'][0], value)


def make_fit_and_init_table():
    """
    Make a two-source table with fitted and initial parameter columns.
    """
    return Table({'x_init': [10.4, 30.4], 'y_init': [10.3, 30.3],
                  'flux_init': [5.0, 6.0], 'fwhm_init': [3.0, 3.05],
                  'x_fit': [10.1, 30.1], 'y_fit': [9.9, 29.9],
                  'flux_fit': [7.0, 8.0], 'fwhm_fit': [3.1, 3.15]})


def make_two_source_image():
    """
    Make an image with two sources.
    """
    yy, xx = np.mgrid[:41, :41]
    data = CircularGaussianPRF(flux=7.0, x_0=10.0, y_0=10.0, fwhm=3.1)(xx, yy)
    data += CircularGaussianPRF(flux=8.0, x_0=30.0, y_0=30.0, fwhm=3.1)(xx, yy)
    return data


def test_init_params_fit_columns_preferred():
    """
    Test that all fitted parameters take priority over their initial
    values.
    """
    psf_model = CircularGaussianPRF(flux=1.0, fwhm=3.1)
    psf_model.fwhm.fixed = False
    psfphot = PSFPhotometry(psf_model, (9, 9))
    phot_tbl = psfphot(make_two_source_image(),
                       init_params=make_fit_and_init_table())
    assert_allclose(phot_tbl['x_init'], [10.1, 30.1])
    assert_allclose(phot_tbl['y_init'], [9.9, 29.9])
    assert_allclose(phot_tbl['flux_init'], [7.0, 8.0])
    assert_allclose(phot_tbl['fwhm_init'], [3.1, 3.15])


@pytest.mark.parametrize('bad_col', ['x_fit', 'y_fit', 'flux_fit', 'fwhm_fit'])
@pytest.mark.parametrize('use_mask', [False, True])
def test_init_params_nonfinite_fit_fallback(bad_col, use_mask):
    """
    Test that a row with a nonfinite or masked fitted parameter uses all
    of its initial values.
    """
    psf_model = CircularGaussianPRF(flux=1.0, fwhm=3.1)
    psf_model.fwhm.fixed = False
    psfphot = PSFPhotometry(psf_model, (9, 9))

    tbl = make_fit_and_init_table()
    if use_mask:
        tbl[bad_col] = MaskedColumn(tbl[bad_col], mask=[False, True])
    else:
        tbl[bad_col][1] = np.nan

    phot_tbl = psfphot(make_two_source_image(), init_params=tbl)
    assert_allclose(phot_tbl['x_init'], [10.1, 30.4])
    assert_allclose(phot_tbl['y_init'], [9.9, 30.3])
    assert_allclose(phot_tbl['flux_init'], [7.0, 6.0])
    assert_allclose(phot_tbl['fwhm_init'], [3.1, 3.05])


def test_init_params_nonfinite_fit_fallback_no_underscore():
    """
    Test the fallback to the initial values for the column names
    without an underscore.
    """
    psf_model = CircularGaussianPRF(flux=1.0, fwhm=3.1)
    psfphot = PSFPhotometry(psf_model, (9, 9))

    tbl = Table({'xinit': [10.4, 30.4], 'yinit': [10.3, 30.3],
                 'fluxinit': [5.0, 6.0],
                 'xfit': [10.1, np.nan], 'yfit': [9.9, 29.9],
                 'fluxfit': [7.0, 8.0]})
    phot_tbl = psfphot(make_two_source_image(), init_params=tbl)
    assert_allclose(phot_tbl['x_init'], [10.1, 30.4])
    assert_allclose(phot_tbl['y_init'], [9.9, 30.3])
    assert_allclose(phot_tbl['flux_init'], [7.0, 6.0])


def test_init_params_nonfinite_fit_fallback_units():
    """
    Test the fallback to the initial values with flux units.
    """
    psf_model = CircularGaussianPRF(flux=1.0, fwhm=3.1)
    psfphot = PSFPhotometry(psf_model, (9, 9))

    tbl = QTable({'x_init': [10.4, 30.4], 'y_init': [10.3, 30.3],
                  'flux_init': [5.0, 6.0] * u.Jy,
                  'x_fit': [10.1, np.nan], 'y_fit': [9.9, np.nan],
                  'flux_fit': [7.0, np.nan] * u.Jy})
    phot_tbl = psfphot(make_two_source_image() * u.Jy, init_params=tbl)
    assert_allclose(phot_tbl['x_init'], [10.1, 30.4])
    assert_allclose(phot_tbl['flux_init'].to_value(u.Jy), [7.0, 6.0])


def test_init_params_unpaired_init_no_fallback():
    """
    Test that an unpaired initial position column is not used for a
    nonfinite fitted position.
    """
    psf_model = CircularGaussianPRF(flux=1.0, fwhm=3.1)
    psfphot = PSFPhotometry(psf_model, (9, 9))
    tbl = Table({'x_init': [10.4, 30.4], 'x_fit': [10.1, 30.1],
                 'y_fit': [9.9, np.nan], 'flux': [7.0, 8.0]})
    phot_tbl = psfphot(make_two_source_image(), init_params=tbl)
    assert_allclose(phot_tbl['x_init'], [10.1, 30.1])
    assert np.isnan(phot_tbl['y_init'][1])


def test_results_table_reuse_recovers_failed_fit():
    """
    Test that a source with a failed fit is refit from its initial
    values when a results table is used as ``init_params``.
    """
    data = make_two_source_image()
    mask = np.zeros(data.shape, dtype=bool)
    mask[22:39, 22:39] = True
    psf_model = CircularGaussianPRF(flux=1.0, fwhm=3.1)
    init_params = Table({'x': [10.2, 30.2], 'y': [9.8, 29.8],
                         'flux': [6.0, 7.0]})
    psfphot = PSFPhotometry(psf_model, (9, 9))
    first = psfphot(data, mask=mask, init_params=init_params)
    assert np.isnan(first['x_fit'][1])

    second = PSFPhotometry(psf_model, (9, 9))(data, init_params=first)
    assert_allclose(second['x_init'][1], 30.2)
    assert_allclose(second['x_fit'], [10.0, 30.0], atol=1e-5)
    assert_allclose(second['flux_fit'], [7.0, 8.0], rtol=1e-5)


def test_repr():
    psf_model = CircularGaussianPRF(flux=1.0, fwhm=3.1)
    fit_shape = (9, 9)
    finder = DAOStarFinder(6.0, 2.0)

    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=10)
    cls_repr = repr(psfphot)
    assert cls_repr.startswith(f'{psfphot.__class__.__name__}(')


def test_group_warning_threshold(test_data):
    data, error, sources = test_data
    sources = sources.copy()
    sources['group_id'] = [1, 1, 1, 1, 1, 1, 1, 2, 2, 2]
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(6.0, 2.0)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4, group_warning_threshold=6)
    match = 'Some groups have more than 6 sources'
    with pytest.warns(AstropyUserWarning, match=match):
        phot = psfphot(data, error=error, init_params=sources)

    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4, group_warning_threshold=7)
    phot = psfphot(data, error=error, init_params=sources)
    assert len(phot) == 10


def test_flag2_boundaries():
    shape = (35, 21)
    psf_model = CircularGaussianPRF(fwhm=3.0)
    init_params = QTable()
    init_params['x_0'] = [-0.4, 20.4, -1.0, 21.0, 5.0, 5.0, 15.0, 15.0]
    init_params['y_0'] = [10.0, 10.0, 20.0, 20.0, -0.4, 34.4, -1.0, 35.0]
    init_params['flux'] = 500
    data = make_image(shape, psf_model, init_params)

    fit_shape = (5, 5)
    psfphot = PSFPhotometry(psf_model, fit_shape)
    phot = psfphot(data, init_params=init_params)
    assert len(phot) == 8
    # Sources fit outside the image are also outside the fit region,
    # which is trimmed to the image
    assert_equal(phot['flags'][[2, 3, 6, 7]], [4099, 4099, 4099, 4099])
    assert_equal(phot['flags'][[0, 1, 4, 5]], [1, 1, 1, 1])


def test_flag64_edge_no_overlap():
    """
    Test flag=64 for a source whose fit region ends exactly at the lower
    edge of the image.

    Regression test for the array-valued ``fit_shape`` being compared to
    a tuple in ``overlap_slices``.
    """
    psf_model = CircularGaussianPRF(fwhm=3.0)
    data = np.zeros((21, 21))
    init_params = QTable()
    init_params['x_0'] = [-3.0, 10.0]
    init_params['y_0'] = [10.0, -3.0]
    init_params['flux'] = [500.0, 500.0]
    psfphot = PSFPhotometry(psf_model, (5, 5))
    phot = psfphot(data, init_params=init_params)
    assert len(phot) == 2
    assert np.all((phot['flags'] & 64) == 64)
    assert np.all(phot['n_pixels_fit'] == 0)


def test_flag64_no_overlap():
    """
    Test flag=64 for source with no overlap (completely outside).
    """
    shape = (21, 21)
    psf_model = CircularGaussianPRF(fwhm=3.0)
    data = np.zeros(shape)
    init_params = QTable()
    # Place source completely outside (beyond + side)
    init_params['x_0'] = [100.0]
    init_params['y_0'] = [100.0]
    init_params['flux'] = [500.0]
    fit_shape = (5, 5)
    psfphot = PSFPhotometry(psf_model, fit_shape)
    phot = psfphot(data, init_params=init_params)
    assert len(phot) == 1
    # Expect bits include 64 (no overlap). Others (2,1,16,32) may also
    # be present. Only assert 64 is set.
    assert (phot['flags'][0] & 64) == 64
    assert phot['n_pixels_fit'][0] == 0


def test_flag128_fully_masked():
    """
    Test flag=128 for fully masked source region.
    """
    shape = (25, 25)
    psf_model = CircularGaussianPRF(fwhm=3.0)
    data = np.zeros(shape)
    init_params = QTable()
    init_params['x_0'] = [12.0]
    init_params['y_0'] = [12.0]
    init_params['flux'] = [500.0]
    mask = np.ones(shape, dtype=bool)  # fully masked image
    fit_shape = (5, 5)
    psfphot = PSFPhotometry(psf_model, fit_shape)
    phot = psfphot(data, init_params=init_params, mask=mask)
    assert len(phot) == 1
    assert phot['n_pixels_fit'][0] == 0
    assert (phot['flags'][0] & 128) == 128


def test_flag256_too_few_pixels():
    """
    Test flag=256 for too few unmasked pixels to perform a fit.
    """
    shape = (25, 25)
    psf_model = CircularGaussianPRF(fwhm=3.0)
    data = np.zeros(shape)
    init_params = QTable()
    init_params['x_0'] = [12.0]
    init_params['y_0'] = [12.0]
    init_params['flux'] = [500.0]
    mask = np.ones(shape, dtype=bool)
    # Unmask only a single pixel inside the fit box (fewer than params)
    mask[12, 12] = False
    fit_shape = (5, 5)
    psfphot = PSFPhotometry(psf_model, fit_shape)
    phot = psfphot(data, init_params=init_params, mask=mask)
    assert len(phot) == 1
    assert phot['n_pixels_fit'][0] == 1
    # Ensure 256 bit set (too few pixels) and not fully masked (no 128).
    assert (phot['flags'][0] & 256) == 256


def test_flag16_missing_covariance():
    """
    Test flag=16 when fitter does not provide a covariance matrix.
    """
    shape = (21, 21)
    psf_model = CircularGaussianPRF(fwhm=2.5)
    data = np.zeros(shape)
    init_params = QTable()
    init_params['x_0'] = [10.0, 20.0]
    init_params['y_0'] = [10.0, 20.0]
    init_params['flux'] = [500.0, 500.0]
    init_params['group_id'] = [1, 1]

    # Mock fitter that does not return a covariance matrix
    def mock_fitter(model, *args, **kwargs):  # noqa: ARG001
        mock_fitter.fit_info = {'status': 1}
        return model

    mock_fitter.fit_info = {}
    fit_shape = (5, 5)

    match = "'fitter_maxiters' will be ignored because the fitter's"
    with pytest.warns(AstropyUserWarning, match=match):
        psfphot = PSFPhotometry(psf_model, fit_shape, fitter=mock_fitter)

    phot = psfphot(data, init_params=init_params)
    assert len(phot) == 2
    cols = ('x_err', 'y_err', 'flux_err')
    for col in cols:
        assert col in phot.colnames
        assert np.all(np.isnan(phot[col]))
    assert (phot['flags'][0] & 16) == 16


@pytest.mark.filterwarnings('ignore:One or more fit.* may not have '
                            'converged:astropy.utils.exceptions.'
                            'AstropyUserWarning')
@pytest.mark.parametrize('fitter', [TRFLSQFitter, LevMarLSQFitter])
def test_flag16_degenerate_covariance(fitter):
    """
    Test that nonfinite parameter errors from a degenerate fit are
    always flagged as missing covariance (flag=16).

    Two grouped sources at the same position have degenerate fluxes,
    so the fit covariance matrix is singular. The fitters either
    return a covariance matrix with finite (but large) errors or none
    at all. Whether the fit also emits a convergence warning depends
    on the platform, so that warning is ignored.
    """
    psf_model = CircularGaussianPRF(fwhm=3.0)
    sources = QTable({'x_0': [12.0], 'y_0': [12.0], 'flux': [1000.0]})
    data = make_image((25, 25), psf_model, sources)
    data += make_gaussian_noise(data.shape, mean=0.0, sigma=1.0, rng=0)
    init_params = QTable({'x_0': [12.0, 12.0], 'y_0': [12.0, 12.0],
                          'flux': [500.0, 500.0], 'group_id': [1, 1]})

    psfphot = PSFPhotometry(psf_model, (7, 7), fitter=fitter())
    phot = psfphot(data, init_params=init_params)

    errs = np.array([phot[col] for col in ('x_err', 'y_err', 'flux_err')])
    non_finite = ~np.all(np.isfinite(errs), axis=0)
    assert_equal(non_finite, (phot['flags'] & 16) > 0)


def test_flag32_parameter_at_bounds():
    """
    Test flag=32 when fitted x/y are exactly at imposed bounds.
    """
    shape = (21, 21)
    psf_model = CircularGaussianPRF(fwhm=2.5)
    data = np.zeros(shape)
    data[11, 11] = 1000.0
    init_params = QTable()
    init_params['x_0'] = [10.0]
    init_params['y_0'] = [10.0]
    init_params['flux'] = [500.0]

    fit_shape = (5, 5)
    psfphot = PSFPhotometry(psf_model, fit_shape, xy_bounds=0.1)
    phot = psfphot(data, init_params=init_params)
    assert len(phot) == 1
    assert (phot['flags'][0] & 32) == 32


def test_flag512_non_finite_position():
    """
    Test flag=512 for nonfinite fitted position.

    When a source has nonfinite initial position or when the fit fails
    to converge properly, the fitted x or y position can be nonfinite.
    """
    shape = (25, 25)
    psf_model = CircularGaussianPRF(fwhm=3.0)
    data = np.zeros(shape)

    # Create init_params with nonfinite initial position
    init_params = QTable()
    init_params['x_init'] = [12.0, np.nan, 12.0]
    init_params['y_init'] = [12.0, 12.0, np.inf]
    init_params['flux_init'] = [500.0, 500.0, 500.0]

    fit_shape = (5, 5)
    psfphot = PSFPhotometry(psf_model, fit_shape, aperture_radius=3)
    phot = psfphot(data, init_params=init_params)

    assert len(phot) == 3

    # First source should be valid (no flag 512)
    assert np.isfinite(phot['x_fit'][0])
    assert np.isfinite(phot['y_fit'][0])
    assert (phot['flags'][0] & 512) == 0

    # Second source should have nonfinite x_fit (flag 512 set)
    assert not np.isfinite(phot['x_fit'][1])
    assert (phot['flags'][1] & 512) == 512

    # Third source should have nonfinite y_fit (flag 512 set)
    assert not np.isfinite(phot['y_fit'][2])
    assert (phot['flags'][2] & 512) == 512


def test_flag1024_non_finite_flux():
    """
    Test flag=1024 for nonfinite flux in init_params.

    When a source has nonfinite initial flux (NaN or inf), the code
    should handle it gracefully and set flag 1024.
    """
    shape = (25, 25)
    psf_model = CircularGaussianPRF(fwhm=3.0)
    data = np.zeros(shape)

    # Create init_params with nonfinite initial flux
    init_params = QTable()
    init_params['x_init'] = [12.0, 12.0, 12.0]
    init_params['y_init'] = [12.0, 12.0, 12.0]
    init_params['flux_init'] = [500.0, np.nan, np.inf]

    fit_shape = (5, 5)
    psfphot = PSFPhotometry(psf_model, fit_shape, aperture_radius=3)
    phot = psfphot(data, init_params=init_params)

    assert len(phot) == 3

    # First source should be valid (no flag 1024)
    assert np.isfinite(phot['flux_fit'][0])
    assert (phot['flags'][0] & 1024) == 0

    # Second source should have nonfinite flux_fit (flag 1024 set)
    assert not np.isfinite(phot['flux_fit'][1])
    assert (phot['flags'][1] & 1024) == 1024

    # Third source should have nonfinite flux_fit (flag 1024 set)
    assert not np.isfinite(phot['flux_fit'][2])
    assert (phot['flags'][2] & 1024) == 1024


@pytest.mark.parametrize(('x_init', 'y_init', 'dx', 'dy', 'expected'), [
    # The 5x5 fit region spans pixel edges 9.5 to 14.5
    (12.0, 12.0, 2.4, 0.0, False),
    (12.0, 12.0, 2.5, -2.5, False),
    (12.0, 12.0, 2.6, 0.0, True),
    (12.0, 12.0, -2.6, 0.0, True),
    (12.0, 12.0, 0.0, 2.6, True),
    (12.0, 12.0, 0.0, -2.6, True),
    (12.3, 11.6, 2.1, 0.0, False),  # region spans x edges 9.5 to 14.5
    (12.6, 11.6, -2.2, 0.0, True),  # region spans x edges 10.5 to 15.5
    # The fit region is trimmed to the image, spanning x edges -0.5
    # to 3.5
    (1.0, 12.0, 2.6, 0.0, True),
    (1.0, 12.0, -1.4, 0.0, False),
])
def test_flag4096_position_outside_fit_region(x_init, y_init, dx, dy,
                                              expected):
    """
    Test flag=4096 for a fitted position outside the fitted data
    region.

    A mock fitter shifts the fitted position by a known offset from the
    initial position.
    """
    shape = (25, 25)
    psf_model = CircularGaussianPRF(fwhm=3.0)
    data = np.zeros(shape)
    init_params = QTable()
    init_params['x_0'] = [x_init]
    init_params['y_0'] = [y_init]
    init_params['flux'] = [500.0]

    def mock_fitter(model, *args, **kwargs):  # noqa: ARG001
        model = model.copy()
        model.x_0 += dx
        model.y_0 += dy
        return model

    mock_fitter.fit_info = {'status': 1}
    match = "'fitter_maxiters' will be ignored because the fitter's"
    with pytest.warns(AstropyUserWarning, match=match):
        psfphot = PSFPhotometry(psf_model, (5, 5), fitter=mock_fitter)
    phot = psfphot(data, init_params=init_params)

    assert_allclose(phot['x_fit'][0], x_init + dx)
    assert_allclose(phot['y_fit'][0], y_init + dy)
    assert bool(phot['flags'][0] & 4096) is expected
    # The trimmed region case lies inside the image
    if x_init == 1.0:
        assert (phot['flags'][0] & 2) == 0


def test_flag4096_position_outside_fit_region_fit():
    """
    Test flag=4096 when a fit converges on a bright neighbor outside
    the fitted data region.
    """
    shape = (25, 41)
    psf_model = CircularGaussianPRF(fwhm=3.0)
    sources = QTable()
    sources['x_0'] = [20.0]
    sources['y_0'] = [12.0]
    sources['flux'] = [1.0e5]
    data = make_image(shape, psf_model, sources)

    # The fit region spans x edges 13.5 to 18.5
    init_params = QTable()
    init_params['x_0'] = [16.0]
    init_params['y_0'] = [12.0]
    init_params['flux'] = [1.0e4]
    psfphot = PSFPhotometry(psf_model, (5, 5))
    phot = psfphot(data, init_params=init_params)

    assert_allclose(phot['x_fit'][0], 20.0)
    assert phot['flags'][0] == 4096


def test_flag4096_non_finite_position():
    """
    Test that flag=4096 is not set for a nonfinite fitted position.
    """
    psf_model = CircularGaussianPRF(fwhm=3.0)
    data = np.zeros((25, 25))
    init_params = QTable()
    init_params['x_0'] = [12.0, 40.0]
    init_params['y_0'] = [12.0, 12.0]
    init_params['flux'] = [500.0, 500.0]
    psfphot = PSFPhotometry(psf_model, (5, 5))
    phot = psfphot(data, init_params=init_params)

    assert np.isnan(phot['x_fit'][1])
    assert (phot['flags'][1] & 64) == 64
    assert not np.any(phot['flags'] & 4096)


def test_psf_photometry_methods(test_data):
    data, error, _ = test_data

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(6.0, 2.0)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4)

    match = ('The fit_params attribute was deprecated in version '
             '2.3 and will be removed in version 4.0')
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        assert psfphot.fit_params is None

    match = 'No results available. Please run the PSFPhotometry'
    with pytest.raises(ValueError, match=match):
        psfphot.make_model_image(data.shape)
    with pytest.raises(ValueError, match=match):
        psfphot.make_residual_image(data.shape)

    assert psfphot.results_to_init_params() is None
    assert psfphot.results_to_model_params() is None

    phot = psfphot(data, error=error)
    assert isinstance(phot, QTable)

    resid_data = psfphot.make_residual_image(data, psf_shape=fit_shape)
    assert isinstance(resid_data, np.ndarray)

    assert isinstance(psfphot.fit_info, list)

    match = ('The fit_params attribute was deprecated in version '
             '2.3 and will be removed in version 4.0')
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        assert isinstance(psfphot.fit_params, Table)


@pytest.mark.parametrize('units', [False, True])
def test_invalid_sources(test_data, units):
    data, error, sources = test_data
    if units:
        unit = u.nJy
        data = data << unit
        error = error << unit
    init_params = sources.copy()

    # One item in group is invalid
    init_params['x'][0] = 1000
    init_params['y'][0] = 1000
    init_params['x'][5] = 1000

    # Entire group is invalid
    init_params['x'][-2] = 1000
    init_params['x'][-1] = 1000

    if units:
        init_params['flux'] *= unit

    init_params['group_id'] = [1, 2, 1, 2, 2, 3, 2, 3, 4, 4]
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(6.0, 2.0)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4)
    phot = psfphot(data, error=error, init_params=init_params)

    assert len(phot) == len(init_params)
    assert_equal(phot['group_id'], init_params['group_id'])
    assert_equal(phot['group_size'], [2, 4, 2, 4, 4, 2, 4, 2, 2, 2])

    cols = ('x_fit', 'y_fit', 'flux_fit', 'x_err', 'y_err', 'flux_err',
            'qfit', 'cfit', 'reduced_chi2')
    for col in cols:
        assert np.all(np.isnan(phot[col][[0, 5, -2, -1]]))

    resid = psfphot.make_residual_image(data, psf_shape=fit_shape)
    assert isinstance(resid, np.ndarray)
    assert resid.shape == data.shape
    if units:
        assert isinstance(resid, u.Quantity)
        assert resid.unit == unit

    init_params = psfphot.results_to_init_params()
    assert isinstance(init_params, QTable)
    assert len(init_params) == 6  # 6 valid sources
    assert_equal(init_params['id'], np.arange(1, 7))

    model_params = psfphot.results_to_model_params()
    assert isinstance(model_params, QTable)
    assert len(model_params) == 6
    assert_equal(model_params['id'], np.arange(1, 7))


def test_results_to_params_exclude_n_pixels():
    """
    Regression test that the n_pixels_fit column does not leak into
    the init/model parameter tables.
    """
    model = CircularGaussianPRF(fwhm=2.7)
    data, params = make_random_image(
        (60, 60), model, 5, params={'flux': Uniform(500, 700)},
        model_shape=(9, 9), min_separation=10, rng=0)
    init = Table({'x': params['x'], 'y': params['y']})
    psfphot = PSFPhotometry(model, (5, 5), aperture_radius=4)
    psfphot(data, init_params=init)
    init_tbl = psfphot.results_to_init_params()
    assert 'n_pixels_init' not in init_tbl.colnames
    model_tbl = psfphot.results_to_model_params()
    assert 'n_pixels' not in model_tbl.colnames
    assert set(model_tbl.colnames) == {'id', 'x_0', 'y_0', 'flux'}


def test_results_to_params_keep_ids():
    """
    Test that the ids of the valid sources are kept when invalid
    sources are removed with reset_ids=False.
    """
    model = CircularGaussianPRF(fwhm=2.7)
    data, params = make_random_image(
        (60, 60), model, 5, params={'flux': Uniform(500, 700)},
        model_shape=(9, 9), min_separation=10, rng=0)
    init = Table({'x': params['x'], 'y': params['y']})

    # Mask the third source so that it cannot be fit
    mask = np.zeros(data.shape, dtype=bool)
    xcen = round(params['x'][2])
    ycen = round(params['y'][2])
    mask[ycen - 4:ycen + 5, xcen - 4:xcen + 5] = True

    psfphot = PSFPhotometry(model, (5, 5), aperture_radius=4)
    psfphot(data, mask=mask, init_params=init)

    for method in (psfphot.results_to_init_params,
                   psfphot.results_to_model_params):
        assert_equal(method()['id'], [1, 2, 3, 4])
        assert_equal(method(reset_ids=False)['id'], [1, 2, 4, 5])


def test_duplicate_init_params_ids():
    """
    Regression test that duplicate init_params ids are rejected
    instead of producing a cartesian product of mispaired rows.
    """
    model = CircularGaussianPRF(fwhm=2.7)
    data = np.zeros((30, 30))
    init = Table({'id': [1, 1], 'x': [12.0, 13.0],
                  'y': [12.0, 13.0], 'flux': [1.0, 1.0]})
    psfphot = PSFPhotometry(model, (5, 5))
    match = 'id column must contain unique values'
    with pytest.raises(ValueError, match=match):
        psfphot(data, init_params=init)


def test_finder_results_reset(test_data):
    """
    Regression test that finder_results from a finder-based call does
    not persist into a subsequent call that uses init_params.
    """
    data, error, _ = test_data
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    finder = DAOStarFinder(6.0, 2.0)
    psfphot = PSFPhotometry(psf_model, (5, 5), finder=finder,
                            aperture_radius=4)
    phot = psfphot(data, error=error)
    assert psfphot.finder_results is not None

    init = Table({'x': phot['x_fit'], 'y': phot['y_fit']})
    psfphot(data, error=error, init_params=init)
    assert psfphot.finder_results is None


def test_empty_init_params():
    """
    Test that a zero-row init_params table raises an error.
    """
    model = CircularGaussianPRF(fwhm=2.7)
    data = np.ones((11, 11))
    init = Table({'x': [1.0], 'y': [1.0]})[:0]
    psfphot = PSFPhotometry(model, (3, 3), aperture_radius=3)
    match = 'init_params must contain at least one row'
    with pytest.raises(ValueError, match=match):
        psfphot(data, init_params=init)


def test_reduced_chi2_zero_dof():
    """
    Regression test that reduced_chi2 is NaN (with no warning) when
    the number of fit pixels equals the number of fit parameters.
    """
    model = CircularGaussianPRF(fwhm=2.7)
    data, params = make_random_image(
        (50, 50), model, 1, params={'flux': Uniform(500, 700)},
        model_shape=(9, 9), min_separation=10, rng=0)
    error = np.ones(data.shape)
    xcen = int(params['x'][0])
    ycen = int(params['y'][0])

    # Unmask exactly 3 pixels, matching the number of fit parameters
    mask = np.ones(data.shape, dtype=bool)
    mask[ycen, xcen] = False
    mask[ycen, xcen + 1] = False
    mask[ycen + 1, xcen] = False

    init = Table({'x': params['x'], 'y': params['y'],
                  'flux': [600.0]})
    psfphot = PSFPhotometry(model, (3, 3))
    phot = psfphot(data, error=error, mask=mask, init_params=init)
    assert np.isnan(phot['reduced_chi2'][0])


def test_group_warning_threshold_validation():
    """
    Test that invalid group_warning_threshold values raise an error.
    """
    model = CircularGaussianPRF(fwhm=2.7)
    match = 'group_warning_threshold must be a positive integer'
    for value in (0, -1):
        with pytest.raises(ValueError, match=match):
            PSFPhotometry(model, (5, 5), group_warning_threshold=value)
    match = 'group_warning_threshold must be an integer'
    for value in (None, 2.0, 2.5, True):
        with pytest.raises(TypeError, match=match):
            PSFPhotometry(model, (5, 5), group_warning_threshold=value)


def test_row_index_not_leaked_on_failure():
    """
    Regression test that a failed call does not leak the private
    _row_index column into the stored init_params table.
    """
    model = CircularGaussianPRF(fwhm=2.7)
    data, params = make_random_image(
        (50, 50), model, 3, params={'flux': Uniform(500, 700)},
        model_shape=(9, 9), min_separation=10, rng=0)
    error = np.full(data.shape, -1.0)
    init = Table({'x': params['x'], 'y': params['y'],
                  'flux': [500.0, 500.0, 500.0]})
    psfphot = PSFPhotometry(model, (5, 5))
    match = 'Error array contains nonpositive'
    with pytest.raises(ValueError, match=match):
        psfphot(data, error=error, init_params=init)
    assert '_row_index' not in psfphot.init_params.colnames


def test_group_id_from_float_id_message():
    """
    Test that the group_id dtype error names the id column when
    group_id was derived from it.
    """
    model = CircularGaussianPRF(fwhm=2.7)
    data = np.ones((11, 11))
    init = Table({'id': [1.0, 2.0], 'x': [3.0, 7.0], 'y': [3.0, 7.0],
                  'flux': [1.0, 1.0]})
    psfphot = PSFPhotometry(model, (3, 3))
    match = (r'group_id \(or the id column it was derived from\) '
             'must be an integer array')
    with pytest.raises(TypeError, match=match):
        psfphot(data, init_params=init)


def test_aperture_radius_0d_array():
    """
    Test that a 0-d array aperture_radius is accepted.
    """
    model = CircularGaussianPRF(fwhm=2.7)
    psfphot = PSFPhotometry(model, (5, 5),
                            aperture_radius=np.array(3.0))
    assert psfphot.aperture_radius == 3.0


def test_deprecated_shims(test_data):
    """
    Test the deprecated keyword and positional-argument shims.
    """
    data, error, _ = test_data
    model = CircularGaussianPRF(flux=1, fwhm=2.7)
    finder = DAOStarFinder(6.0, 2.0)

    match = "'localbkg_estimator' was deprecated in version 3.0"
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        psfphot = PSFPhotometry(model, (5, 5), finder=finder,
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


def test_psf_photometry_table_serialization(test_data, tmp_path):
    """
    Test that photometry results table can be written to file.
    """
    data, error, _ = test_data

    # Create PSFPhotometry with various components to test metadata
    # serialization
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(6.0, 2.0)
    grouper = SourceGrouper(min_separation=2.0)
    local_bkg_estimator = LocalBackground(5, 10)
    fitter = TRFLSQFitter()

    psfphot = PSFPhotometry(
        psf_model, fit_shape,
        finder=finder,
        grouper=grouper,
        local_bkg_estimator=local_bkg_estimator,
        fitter=fitter,
        aperture_radius=4,
    )

    # Perform photometry
    results = psfphot(data, error=error)

    # Test that we have results
    assert isinstance(results, QTable)
    assert len(results) > 0

    # Test that metadata contains repr strings for class objects
    meta = results.meta
    assert 'psf_model' in meta
    assert 'finder' in meta
    assert 'grouper' in meta
    assert 'local_bkg_estimator' in meta
    assert 'fitter' in meta

    # Verify these are string representations, not objects
    assert isinstance(meta['psf_model'], str)
    assert isinstance(meta['finder'], str)
    assert isinstance(meta['grouper'], str)
    assert isinstance(meta['local_bkg_estimator'], str)
    assert isinstance(meta['fitter'], str)

    # Verify the repr strings contain expected content
    assert 'CircularGaussianPRF' in meta['psf_model']
    assert 'DAOStarFinder' in meta['finder']
    assert 'SourceGrouper' in meta['grouper']
    assert 'LocalBackground' in meta['local_bkg_estimator']
    assert 'TRFLSQFitter' in meta['fitter']

    # Test file writing - this should not raise any errors
    filename = tmp_path / 'psf_results.ecsv'

    # Write table to ECSV format
    results.write(filename, format='ascii.ecsv', overwrite=True)

    # Read it back to verify it's readable
    read_table = Table.read(filename, format='ascii.ecsv')

    # Basic checks that the table was written and read correctly
    assert len(read_table) == len(results)
    assert set(read_table.colnames) == set(results.colnames)

    # Check that metadata was preserved
    read_meta = read_table.meta
    assert 'psf_model' in read_meta
    assert 'finder' in read_meta
    assert isinstance(read_meta['psf_model'], str)
    assert isinstance(read_meta['finder'], str)


def test_psf_photometry_invalid_coordinates():
    """
    Test PSF photometry with invalid coordinates.
    """
    yy, xx = np.mgrid[:50, :50]

    psf_model = CircularGaussianPRF(x_0=25, y_0=25, flux=120, fwhm=2.7)
    data = psf_model(xx, yy)
    psfphot = PSFPhotometry(psf_model, (5, 5), aperture_radius=3)

    n_sources = 3
    init_params = Table()
    init_params['id'] = np.arange(1, n_sources + 1)
    init_params['x_init'] = [25.0, -5.0, 55.0]
    init_params['y_init'] = [25.0, 25.0, 25.0]
    init_params['flux_init'] = 100.0
    init_params['group_id'] = 1

    results = psfphot(data, init_params=init_params)
    assert len(results) == n_sources
    assert_equal(results['group_size'], [3, 3, 3])
    cols = ('x_fit', 'y_fit', 'flux_fit', 'x_err', 'y_err', 'flux_err',
            'qfit', 'cfit', 'reduced_chi2')
    for col in cols:
        assert np.all(np.isnan(results[col][1:]))


def test_should_skip_source_coverage():
    """
    Test the _should_skip_source method directly to ensure coverage of
    specific boundary conditions.
    """
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    psfphot = PSFPhotometry(psf_model, (5, 5), aperture_radius=3)

    data_shape = (50, 50)

    should_skip_source = psfphot._data_processor.should_skip_source

    # Test outside bounds - clearly beyond fit region
    row_data = {
        psfphot._param_mapper.init_colnames['x']: -5.0,
        psfphot._param_mapper.init_colnames['y']: 25.0,
        psfphot._param_mapper.init_colnames['flux']: 100.0,
    }
    row = Table([row_data])[0]  # Create a table row
    should_skip, reason = should_skip_source(row, data_shape)
    assert should_skip is True
    assert reason == 'no_overlap'

    # Test outside bounds - coordinates well beyond data dimensions
    row_data = {
        psfphot._param_mapper.init_colnames['x']: 25.0,
        psfphot._param_mapper.init_colnames['y']: 60.0,
        psfphot._param_mapper.init_colnames['flux']: 100.0,
    }
    row = Table([row_data])[0]
    should_skip, reason = should_skip_source(row, data_shape)
    assert should_skip is True
    assert reason == 'no_overlap'

    # Test nonfinite coordinates - NaN (this will bypass bounds check)
    row_data = {
        psfphot._param_mapper.init_colnames['x']: np.nan,
        psfphot._param_mapper.init_colnames['y']: 25.0,
        psfphot._param_mapper.init_colnames['flux']: 100.0,
    }
    row = Table([row_data])[0]
    should_skip, reason = should_skip_source(row, data_shape)
    assert should_skip is True
    assert reason == 'invalid_position'

    # Test nonfinite coordinates - NaN in y coordinate
    row_data = {
        psfphot._param_mapper.init_colnames['x']: 25.0,
        psfphot._param_mapper.init_colnames['y']: np.nan,
        psfphot._param_mapper.init_colnames['flux']: 100.0,
    }
    row = Table([row_data])[0]
    should_skip, reason = should_skip_source(row, data_shape)
    assert should_skip is True
    assert reason == 'invalid_position'

    # Test nonfinite flux
    row_data = {
        psfphot._param_mapper.init_colnames['x']: 25.0,
        psfphot._param_mapper.init_colnames['y']: 25.0,
        psfphot._param_mapper.init_colnames['flux']: np.nan,
    }
    row = Table([row_data])[0]
    should_skip, reason = should_skip_source(row, data_shape)
    assert should_skip is True
    assert reason == 'non_finite_flux'

    # Test valid coordinates
    row_data = {
        psfphot._param_mapper.init_colnames['x']: 25.0,
        psfphot._param_mapper.init_colnames['y']: 25.0,
        psfphot._param_mapper.init_colnames['flux']: 100.0,
    }
    row = Table([row_data])[0]
    should_skip, reason = should_skip_source(row, data_shape)
    assert should_skip is False
    assert reason is None


def test_get_source_cutout_data_no_overlap():
    """
    Test the _get_source_cutout_data method with NoOverlapError
    exception.
    """
    shape = (10, 10)
    data = np.zeros(shape)
    psf_model = CircularGaussianPRF(fwhm=2.0)
    fit_shape = (5, 5)
    psfphot = PSFPhotometry(psf_model, fit_shape)

    y_offsets, x_offsets = psfphot._data_processor.get_fit_offsets()

    # Create a source that will definitely cause NoOverlapError.
    # Place it far outside the data bounds (-100, -100) to trigger
    # the exception in overlap_slices.
    init_params = QTable()
    init_params['x_init'] = [-100.0]
    init_params['y_init'] = [-100.0]
    init_params['flux_init'] = [1000.0]
    init_params['local_bkg'] = [0.0]
    init_params['id'] = [1]

    row = init_params[0]

    # Call the method that should trigger NoOverlapError
    result = psfphot._data_processor.get_source_cutout_data(row, data, None,
                                                            y_offsets,
                                                            x_offsets)

    # Verify the expected result for NoOverlapError exception handling
    assert result['valid'] is False
    assert result['reason'] == 'no_overlap'
    assert result['xx'] is None
    assert result['yy'] is None
    assert result['cutout'] is None
    assert result['n_pixels'] == 0
    assert np.isnan(result['cen_index'])


def test_flags_with_invalid_and_nonfinite_sources():
    """
    Test flag computation with invalid and nonfinite sources.

    This test creates scenarios with invalid sources and sources that
    end up with nonfinite fitted positions, triggering the continue
    statements in the flag computation.
    """
    shape = (30, 30)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    psf_model = CircularGaussianPRF(x_0=15, y_0=15, fwhm=2.0, flux=100)
    data = psf_model(xx, yy)

    # Use xy_bounds to trigger bound checking code paths
    psf_model = CircularGaussianPRF(fwhm=2.0)
    fit_shape = (7, 7)
    psfphot = PSFPhotometry(psf_model, fit_shape, xy_bounds=2.0)

    # Create init_params with mix of valid and invalid sources
    init_params = QTable()
    init_params['x_init'] = [15.0,    # Valid source
                             -100.0,  # Invalid - outside bounds
                             15.0]    # Valid source
    init_params['y_init'] = [15.0,    # Valid source
                             -100.0,  # Invalid - outside bounds
                             15.0]    # Valid source
    init_params['flux_init'] = [100.0, 100.0, 100.0]

    # Run photometry - should handle mix of valid/invalid sources
    results = psfphot(data, init_params=init_params)

    # Should return results for all sources
    assert len(results) == 3

    # Check that flags were computed appropriately
    assert 'flags' in results.colnames

    # First and third sources should have valid fits
    assert np.isfinite(results['x_fit'][0])
    assert np.isfinite(results['x_fit'][2])

    # Second source should be flagged as invalid (no overlap)
    assert (results['flags'][1] & 64) == 64  # No overlap flag


def test_levmar_fitter_with_fvec_residuals():
    """
    Test LevMarLSQFitter to exercise the 'fvec' residual key path.
    """
    shape = (25, 25)
    psf_model = CircularGaussianPRF(flux=100, fwhm=2.5)
    data, _ = make_random_image(
        shape, psf_model, params={'flux': Uniform(100, 100)},
        n_sources=1, model_shape=(7, 7), rng=0)

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.5)

    # Use LevMarLSQFitter which produces 'fvec' in fit_info
    fitter = LevMarLSQFitter()

    init_params = Table()
    init_params['x_init'] = [15.0]
    init_params['y_init'] = [18.0]
    init_params['flux_init'] = [100.0]

    psfphot = PSFPhotometry(psf_model, fit_shape=(7, 7), fitter=fitter)

    # Run photometry - should use 'fvec' residual key
    results = psfphot(data, init_params=init_params)

    # Verify the fit completed successfully
    assert len(results) == 1
    assert np.isfinite(results['x_fit'][0])
    assert np.isfinite(results['y_fit'][0])
    assert np.isfinite(results['flux_fit'][0])

    # Verify that 'fvec' was found in fit_info
    assert 'fvec' in psfphot.fitter.fit_info


def _compare_lists_with_arrays(list1, list2):
    if len(list1) != len(list2):
        return False
    for item1, item2 in zip(list1, list2, strict=True):
        if isinstance(item1, dict) and isinstance(item2, dict):
            if item1.keys() != item2.keys():
                return False
            for key in item1:
                if isinstance(item1[key], np.ndarray):
                    # Array values (e.g., param_cov) can differ by
                    # float rounding when the within-group source
                    # order differs, so compare with a tolerance
                    if not np.allclose(item1[key], item2[key],
                                       equal_nan=True):
                        return False
                elif item1[key] != item2[key]:
                    return False
        elif item1 != item2:
            return False
    return True


@pytest.mark.parametrize('reorder', ['reversed', 'permutate'])
@pytest.mark.parametrize('with_groups', [True, False])
@pytest.mark.parametrize('nonconsec_groups', [True, False])
@pytest.mark.parametrize('nonconsec_ids', [True, False])
def test_init_params_id_order(test_data, reorder, with_groups,
                              nonconsec_groups, nonconsec_ids):
    data, error, sources = test_data
    init_params = sources.copy()

    n_sources = len(sources)
    rng = np.random.default_rng(seed=0)
    init_params['id'] = np.arange(1, n_sources + 1)
    if with_groups:
        # Same groupings, but different group ids
        if nonconsec_groups:
            group_ids = [11, 20, 11, 20, 20, 39, 20, 39, 44, 44]
        else:
            group_ids = [1, 2, 1, 2, 2, 3, 2, 3, 4, 4]
        init_params['group_id'] = group_ids
    init_params['local_bkg'] = rng.normal(size=n_sources)
    init_params['x'][0] = 1000
    init_params['y'][0] = 1000
    init_params['x'][5] = 1000
    init_params['x'][-2] = 1000
    init_params['x'][-1] = 1000

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    psfphot1 = PSFPhotometry(psf_model, fit_shape)
    phot1 = psfphot1(data, error=error, init_params=init_params)

    # Reorder init_params
    init_params2 = init_params.copy()
    if nonconsec_ids:
        # Nonconsecutive random ids, monotonically increasing so final
        # results order should be same
        steps = rng.integers(1, 51, size=n_sources - 1)
        init_params2['id'] = np.concatenate(([1], 1 + np.cumsum(steps)))
    if reorder == 'reversed':
        init_params2 = init_params2[::-1]
    elif reorder == 'permutate':
        init_params2 = init_params2[rng.permutation(n_sources)]

    psfphot2 = PSFPhotometry(psf_model, fit_shape)
    phot2 = psfphot2(data, error=error, init_params=init_params2)

    if not nonconsec_ids:
        assert_equal(phot1['id'], phot2['id'])

    if with_groups:
        # Without group_id, group_id gets set to id
        assert_equal(phot1['group_id'], phot2['group_id'])

    assert np.all([np.allclose(phot1[col], phot2[col], equal_nan=True)
                   for col in phot1.colnames if col not in ('id', 'group_id')])

    # Compare fit_info with special handling for numpy arrays
    assert _compare_lists_with_arrays(psfphot1.fit_info, psfphot2.fit_info)


def test_reduced_chi2_metric():
    """
    Test the reduced chi-squared metric calculation.
    """
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    model_shape = (9, 9)
    n_sources = 3
    shape = (51, 51)
    data, true_params = make_random_image(
        shape, psf_model, n_sources,
        params={'flux': Uniform(500, 700)},
        model_shape=model_shape, min_separation=10, rng=0)

    sigma = 0.9
    noise = make_gaussian_noise(data.shape, mean=0, sigma=sigma, rng=0)
    data += noise
    error = np.full(data.shape, sigma)

    # Test with error array
    psfphot = PSFPhotometry(psf_model, (5, 5), aperture_radius=4)
    results = psfphot(data, error=error, init_params=true_params)

    assert 'reduced_chi2' in results.colnames
    valid_fits = results['flags'] == 0
    assert np.all(np.isfinite(results['reduced_chi2'][valid_fits]))
    assert np.all(results['reduced_chi2'][valid_fits] > 0)
    assert not isinstance(results['reduced_chi2'], u.Quantity)

    # Test without error array
    results_no_error = psfphot(data, init_params=true_params)
    assert np.all(np.isnan(results_no_error['reduced_chi2']))


def test_qfit_cfit_with_different_errors(test_data):
    """
    Test qfit and cfit with different error values.
    """
    data, error, _ = test_data

    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fit_shape = (5, 5)
    finder = DAOStarFinder(6.0, 2.0)
    psfphot = PSFPhotometry(psf_model, fit_shape, finder=finder,
                            aperture_radius=4)

    # Test without errors
    phot_no_error = psfphot(data)

    # Test without providing error array
    phot = psfphot(data, error=error)

    # Test with small errors
    error_small = np.full(data.shape, 0.1)
    phot_small_error = psfphot(data, error=error_small)

    # Test with large errors
    error_large = np.full(data.shape, 10.0)
    phot_large_error = psfphot(data, error=error_large)

    assert np.all(phot['qfit'] >= 0)
    assert np.all(phot_no_error['qfit'] >= 0)
    assert np.all(phot_small_error['qfit'] >= 0)
    assert np.all(phot_large_error['qfit'] >= 0)

    assert_allclose(phot['qfit'], phot_no_error['qfit'])
    assert_allclose(phot['cfit'], phot_no_error['cfit'], rtol=1e-6)
    assert_allclose(phot_small_error['qfit'], phot_no_error['qfit'])
    assert_allclose(phot_small_error['cfit'], phot_no_error['cfit'],
                    rtol=1e-6)
    assert_allclose(phot_large_error['qfit'], phot_no_error['qfit'])
    assert_allclose(phot_large_error['cfit'], phot_no_error['cfit'],
                    rtol=1e-6)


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
    # Source 3: outside the image (will have position_outside_image flag)
    m3 = CircularGaussianPRF(flux=100, x_0=25, y_0=25, fwhm=2)

    data = m1(xx, yy) + m2(xx, yy) + m3(xx, yy)

    init_params = Table({
        'x': [10, 5, 25],
        'y': [10, 5, 25],
        'flux': [100, 100, 100],
    })

    psfphot = PSFPhotometry(psf_model, (3, 3))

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
    # bounds). It should have 'no_overlap' since it's completely
    # outside.
    assert len(decoded_flags[3]) > 0
    assert 'no_overlap' in decoded_flags[3]

    # Verify that decode_flags gives the same result as calling
    # decode_psf_flags directly
    direct_decoded = decode_psf_flags(results['flags'])
    assert list(decoded_flags.values()) == direct_decoded

    # Custom, nonsequential ids key the decoded dictionary
    init_params['id'] = [7, 3, 11]
    results2 = psfphot(data, init_params=init_params)
    decoded2 = psfphot.decode_flags()
    assert list(decoded2) == list(results2['id'])
    assert 'non_positive_flux' in decoded2[3]


@pytest.mark.parametrize('dtype', [int, float])
@pytest.mark.parametrize('use_nddata', [False, True])
@pytest.mark.parametrize('iterative', [False, True])
def test_non_bool_mask(dtype, use_nddata, iterative):
    """
    Test that a nonboolean mask, input with the ``mask`` keyword or as
    the mask of an NDData input, raises an error.
    """
    model = CircularGaussianPRF(fwhm=2.7)
    data = np.ones((35, 35))
    mask = np.zeros(data.shape, dtype=dtype)
    init = Table({'x': [17], 'y': [17]})
    if iterative:
        psfphot = IterativePSFPhotometry(model, (5, 5),
                                         finder=DAOStarFinder(6.0, 2.0),
                                         aperture_radius=4)
    else:
        psfphot = PSFPhotometry(model, (5, 5), aperture_radius=4)
    if use_nddata:
        args = (NDData(data, mask=mask),)
        kwargs = {'init_params': init}
    else:
        args = (data,)
        kwargs = {'mask': mask, 'init_params': init}
    match = 'mask must be a boolean array'
    with pytest.raises(TypeError, match=match):
        psfphot(*args, **kwargs)


@pytest.mark.parametrize('masked_cls', [np.ma.MaskedArray, Masked])
def test_masked_array(test_data, masked_cls):
    """
    Test that the mask of a masked array input is used and combined with
    the input mask.
    """
    data, error, _ = test_data
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    finder = DAOStarFinder(6.0, 2.0)
    psfphot = PSFPhotometry(psf_model, (5, 5), finder=finder,
                            aperture_radius=4)

    # Mask the left column and top row of the fit box of the source at
    # ~(63, 48), but not its peak
    mask1 = np.zeros(data.shape, dtype=bool)
    mask1[:, :62] = True
    mask2 = np.zeros(data.shape, dtype=bool)
    mask2[50, 62:66] = True
    data_ma = masked_cls(data, mask=mask1)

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

    # The residual image is made from the data values, as for plain
    # data, so the masked pixels have a residual value too
    resid = psfphot.make_residual_image(data_ma)
    assert type(resid) is np.ndarray
    assert_allclose(resid, psfphot.make_residual_image(data))


@pytest.mark.parametrize(('maxiters', 'error', 'match'), [
    (-5, ValueError, 'fitter_maxiters must be a positive integer'),
    (0, ValueError, 'fitter_maxiters must be a positive integer'),
    (3.0, TypeError, 'fitter_maxiters must be an integer'),
    (3.7, TypeError, 'fitter_maxiters must be an integer'),
    ('abc', TypeError, 'fitter_maxiters must be an integer'),
    (True, TypeError, 'fitter_maxiters must be an integer'),
])
def test_invalid_fitter_maxiters(maxiters, error, match):
    model = CircularGaussianPRF(fwhm=2.7)
    with pytest.raises(error, match=match):
        PSFPhotometry(model, (5, 5), fitter_maxiters=maxiters)


def _init_params_with_groups_and_invalid_sources(sources):
    """
    Initial parameters from the true sources, with two sources fitted
    as a group and three invalid sources (a NaN position, a position
    far outside the image, and a nonfinite flux).
    """
    init_params = QTable()
    init_params['x_init'] = [*sources['x'], np.nan, 500.0, 40.0]
    init_params['y_init'] = [*sources['y'], 40.0, 500.0, 40.0]
    init_params['flux_init'] = [*sources['flux'], 500.0, 500.0, np.nan]
    group_id = np.arange(1, len(init_params) + 1)
    group_id[1] = group_id[0]
    init_params['group_id'] = group_id
    return init_params


def _assert_fit_info_equal(info_a, info_b):
    assert len(info_a) == len(info_b)
    for fa, fb in zip(info_a, info_b, strict=True):
        assert fa.keys() == fb.keys()
        for key in fa:
            if key == 'param_cov':
                assert_equal(fa[key], fb[key])
            else:
                assert fa[key] == fb[key]


def _image_psf_model():
    yy, xx = np.mgrid[-12:13, -12:13]
    psf_data = CircularGaussianPRF(flux=1, fwhm=2.7)(xx, yy)
    return ImagePSF(psf_data)


@pytest.mark.usefixtures('gil_disabled')
@pytest.mark.parametrize('make_model', [
    lambda: CircularGaussianPRF(flux=1, fwhm=2.7), _image_psf_model])
def test_n_threads_identical(test_data, make_model):
    """
    Test that fitting in multiple threads gives identical results to
    the single-threaded fit, including grouped and invalid sources.
    """
    data, error, sources = test_data
    init_params = _init_params_with_groups_and_invalid_sources(sources)
    phots = []
    infos = []
    for n_threads in (1, 3):
        psfphot = PSFPhotometry(make_model(), (5, 5), aperture_radius=4,
                                n_threads=n_threads)
        phots.append(psfphot(data, error=error, init_params=init_params))
        infos.append(psfphot.fit_info)
        assert psfphot.n_threads == n_threads
        assert f'n_threads={n_threads}' in repr(psfphot)
    phot1, phot2 = phots
    assert phot1.colnames == phot2.colnames
    for name in phot1.colnames:
        assert_equal(np.asarray(phot1[name]), np.asarray(phot2[name]),
                     err_msg=name)
    assert phot2['group_size'][0] == 2
    assert np.all(phot2['flags'][-3:] > 0)
    assert np.all(np.isfinite(phot2['x_fit'][:-3]))
    _assert_fit_info_equal(infos[0], infos[1])


@pytest.mark.usefixtures('gil_disabled')
def test_n_threads_inputs_unchanged(test_data):
    """
    Test that the threads fit copies of the PSF model and the fitter,
    leaving the input objects untouched.
    """
    data, error, sources = test_data
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    fitter = TRFLSQFitter()
    init_params = _init_params_with_groups_and_invalid_sources(sources)
    fit_info = fitter.fit_info
    psfphot = PSFPhotometry(psf_model, (5, 5), aperture_radius=4,
                            fitter=fitter, n_threads=2)
    psfphot(data, error=error, init_params=init_params)
    assert psfphot.fitter is fitter
    assert fitter.fit_info is fit_info
    assert psfphot.psf_model.flux == 1


@pytest.mark.usefixtures('gil_disabled')
def test_n_threads_progress_bar(test_data):
    """
    Test the threaded path with a progress bar and more threads than
    groups.
    """
    data, error, sources = test_data
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    init_params = QTable()
    init_params['x_init'] = sources['x'][:2]
    init_params['y_init'] = sources['y'][:2]
    psfphot1 = PSFPhotometry(psf_model, (5, 5), aperture_radius=4)
    psfphot2 = PSFPhotometry(psf_model, (5, 5), aperture_radius=4,
                             n_threads=8, progress_bar=True)
    phot1 = psfphot1(data, error=error, init_params=init_params)
    phot2 = psfphot2(data, error=error, init_params=init_params)
    for name in ('x_fit', 'y_fit', 'flux_fit', 'flags', 'qfit'):
        assert_equal(np.asarray(phot1[name]), np.asarray(phot2[name]))


@pytest.mark.usefixtures('gil_disabled')
def test_n_threads_fit_error(test_data):
    """
    Test that an error raised while fitting in a thread is raised by
    the call.
    """
    data, error, sources = test_data
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    init_params = _init_params_with_groups_and_invalid_sources(sources)
    error = error.copy()
    error[int(sources['y'][3]), int(sources['x'][3])] = 0.0
    psfphot = PSFPhotometry(psf_model, (5, 5), aperture_radius=4,
                            n_threads=2)
    match = 'Error array contains nonpositive or nonfinite values'
    with pytest.raises(ValueError, match=match):
        psfphot(data, error=error, init_params=init_params)


def test_n_threads_gil_fallback(test_data, monkeypatch):
    """
    Test that n_threads > 1 warns and fits in a single thread when the
    GIL is enabled.
    """
    data, error, sources = test_data
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    init_params = _init_params_with_groups_and_invalid_sources(sources)
    psfphot1 = PSFPhotometry(psf_model, (5, 5), aperture_radius=4)
    phot1 = psfphot1(data, error=error, init_params=init_params)

    fitter = TRFLSQFitter()
    psfphot2 = PSFPhotometry(psf_model, (5, 5), aperture_radius=4,
                             fitter=fitter, n_threads=4)
    monkeypatch.setattr('photutils.psf.photometry._gil_enabled',
                        lambda: True)
    match = 'the sources are fitted in a single thread'
    with pytest.warns(AstropyUserWarning, match=match):
        phot2 = psfphot2(data, error=error, init_params=init_params)
    assert psfphot2.n_threads == 4
    for name in phot1.colnames:
        assert_equal(np.asarray(phot1[name]), np.asarray(phot2[name]),
                     err_msg=name)

    # The single-threaded fit calls the input fitter
    assert fitter.fit_info is not None


def test_n_threads_gil_fallback_single_group(test_data, monkeypatch):
    """
    Test that the fallback warning is not issued when there is only
    one group to fit.
    """
    data, error, sources = test_data
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    init_params = QTable()
    init_params['x_init'] = sources['x'][:1]
    init_params['y_init'] = sources['y'][:1]
    monkeypatch.setattr('photutils.psf.photometry._gil_enabled',
                        lambda: True)
    psfphot = PSFPhotometry(psf_model, (5, 5), aperture_radius=4,
                            n_threads=4)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        phot = psfphot(data, error=error, init_params=init_params)
    assert np.isfinite(phot['x_fit'][0])


def test_n_threads_build_detection(test_data):
    """
    Test that the fallback warning is issued only on a Python build
    with the GIL enabled.
    """
    data, error, sources = test_data
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    init_params = QTable()
    init_params['x_init'] = sources['x'][:4]
    init_params['y_init'] = sources['y'][:4]
    psfphot = PSFPhotometry(psf_model, (5, 5), aperture_radius=4,
                            n_threads=2)
    gil_enabled = getattr(sys, '_is_gil_enabled', lambda: True)()
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter('always')
        phot = psfphot(data, error=error, init_params=init_params)
    messages = [str(record.message) for record in records]
    fell_back = any('fitted in a single thread' in msg for msg in messages)
    assert fell_back == gil_enabled
    assert np.all(np.isfinite(phot['x_fit']))


def test_fitter_non_dict_fit_info(test_data):
    """
    Test that a fitter whose fit_info is not a dictionary gives NaN
    residual-based fit metrics.
    """
    class MappingFitInfoFitter(TRFLSQFitter):
        def __call__(self, model, x, y, z, *, weights=None, maxiter=100,
                     inplace=False):
            fit_model = super().__call__(model, x, y, z, weights=weights,
                                         maxiter=maxiter, inplace=inplace)
            self.fit_info = MappingProxyType(dict(self.fit_info))
            return fit_model

    data, error, sources = test_data
    psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
    init_params = QTable()
    init_params['x_init'] = sources['x'][:3]
    init_params['y_init'] = sources['y'][:3]
    psfphot = PSFPhotometry(psf_model, (5, 5), aperture_radius=4,
                            fitter=MappingFitInfoFitter())
    phot = psfphot(data, error=error, init_params=init_params)
    assert np.all(np.isfinite(phot['x_fit']))
    assert np.all(np.isfinite(phot['flux_err']))
    for name in ('qfit', 'cfit', 'reduced_chi2'):
        assert np.all(np.isnan(phot[name]))


@pytest.mark.parametrize(('n_threads', 'error', 'match'), [
    (-1, ValueError, 'n_threads must be a positive integer'),
    (0, ValueError, 'n_threads must be a positive integer'),
    (2.0, TypeError, 'n_threads must be an integer'),
    (2.5, TypeError, 'n_threads must be an integer'),
    ('abc', TypeError, 'n_threads must be an integer'),
    (True, TypeError, 'n_threads must be an integer'),
])
def test_invalid_n_threads(n_threads, error, match):
    model = CircularGaussianPRF(fwhm=2.7)
    with pytest.raises(error, match=match):
        PSFPhotometry(model, (5, 5), n_threads=n_threads)


def test_chunk_groups():
    """
    Test that the group chunks hold complete groups with roughly equal
    numbers of sources and cover every source once.
    """
    init_params = QTable()
    init_params['_row_index'] = np.arange(20)
    init_params['group_id'] = np.repeat(np.arange(1, 8), [1, 4, 2, 6, 1, 5, 1])
    grouped = init_params.group_by('group_id')
    for n_chunks in (1, 3, 7, 20):
        chunks = PSFPhotometry._chunk_groups(grouped, n_chunks)
        assert len(chunks) <= min(n_chunks, 7)
        rows = np.concatenate([np.asarray(chunk['_row_index'])
                               for chunk in chunks])
        assert_equal(np.sort(rows), np.arange(20))
        chunk_ids = [set(chunk['group_id']) for chunk in chunks]
        for ids_a, ids_b in pairwise(chunk_ids):
            assert not ids_a & ids_b


def test_valid_fitter_maxiters():
    model = CircularGaussianPRF(fwhm=2.7)
    psfphot = PSFPhotometry(model, (5, 5), fitter_maxiters=np.int64(50))
    assert psfphot.fitter_maxiters == 50


def test_nddata_with_explicit_mask_or_error():
    """
    Regression test that explicit mask/error keywords are rejected
    (not silently ignored) when data is an NDData instance.
    """
    model = CircularGaussianPRF(fwhm=2.7)
    data = np.ones((25, 25))
    init = Table({'x': [12.0], 'y': [12.0], 'flux': [1.0]})
    psfphot = PSFPhotometry(model, (5, 5))
    match = 'must be None when data is an NDData instance'
    with pytest.raises(ValueError, match=match):
        psfphot(NDData(data), error=np.ones(data.shape),
                init_params=init)
    with pytest.raises(ValueError, match=match):
        psfphot(NDData(data), mask=np.zeros(data.shape, dtype=bool),
                init_params=init)


@pytest.mark.parametrize('radius', [True, np.True_, '3', [3.0]])
def test_aperture_radius_type(radius):
    model = CircularGaussianPRF(fwhm=2.7)
    match = 'aperture_radius must be a real number'
    with pytest.raises(TypeError, match=match):
        PSFPhotometry(model, (5, 5), aperture_radius=radius)


def test_finder_empty_table():
    """
    Regression test that a finder returning a zero-row table is
    treated like no sources found instead of raising an aperture
    error.
    """
    def finder(data, *, mask=None):  # noqa: ARG001
        return Table({'x': np.array([]), 'y': np.array([])})

    model = CircularGaussianPRF(fwhm=2.7)
    psfphot = PSFPhotometry(model, (5, 5), finder=finder,
                            aperture_radius=4)
    phot = psfphot(np.ones((25, 25)))
    assert phot is None


def test_parameter_near_bound_flag_model_bounds():
    """
    Regression test that the parameter_near_bound flag (bit 32) is set
    when the fit is pinned at a bound set on the PSF model itself,
    without the xy_bounds keyword.
    """
    model = CircularGaussianPRF(fwhm=2.7)
    data, params = make_random_image(
        (35, 35), model, 1, params={'flux': Uniform(500, 500)},
        model_shape=(9, 9), min_separation=10, rng=0)
    xpos = params['x'][0]
    fit_model = CircularGaussianPRF(fwhm=2.7)
    fit_model.x_0.bounds = (xpos - 0.6, xpos - 0.3)
    init = Table({'x': [xpos - 0.5], 'y': params['y'],
                  'flux': [500.0]})
    psfphot = PSFPhotometry(fit_model, (5, 5))
    phot = psfphot(data, init_params=init)
    assert_allclose(phot['x_fit'][0], xpos - 0.3, atol=0.02)
    assert phot['flags'][0] & 32


def test_parameter_near_bound_flag_flux_bounds_units():
    """
    Regression test that the parameter_near_bound flag (bit 32) is
    evaluated for a flux parameter with bounds when the data has units
    (the fitted flux is then a Quantity).
    """
    unit = u.Jy
    model = CircularGaussianPRF(fwhm=2.7)
    data, params = make_random_image(
        (35, 35), model, 1, params={'flux': Uniform(500, 500)},
        model_shape=(9, 9), min_separation=10, rng=0)
    data <<= unit
    init = Table({'x': params['x'], 'y': params['y'],
                  'flux': [650.0 * unit]})

    # Bounds that pin the fitted flux at the lower bound
    fit_model = CircularGaussianPRF(fwhm=2.7)
    fit_model.flux.bounds = (600.0, 700.0)
    psfphot = PSFPhotometry(fit_model, (5, 5))
    phot = psfphot(data, init_params=init)
    assert phot['flux_fit'].unit == unit
    assert_allclose(phot['flux_fit'][0].value, 600.0, atol=0.02)
    assert phot['flags'][0] & 32

    # Bounds that do not constrain the fit
    fit_model = CircularGaussianPRF(fwhm=2.7)
    fit_model.flux.bounds = (0.0, 1000.0)
    psfphot = PSFPhotometry(fit_model, (5, 5))
    phot = psfphot(data, init_params=init)
    assert_allclose(phot['flux_fit'][0].value, 500.0, rtol=0.01)
    assert not phot['flags'][0] & 32


def test_error_weights_message_has_source_context():
    """
    Regression test that the invalid-error-value message names the
    fit region location.
    """
    model = CircularGaussianPRF(fwhm=2.7)
    data, params = make_random_image(
        (35, 35), model, 1, params={'flux': Uniform(500, 500)},
        model_shape=(9, 9), min_separation=10, rng=0)
    init = Table({'x': params['x'], 'y': params['y'],
                  'flux': [500.0]})
    error = np.ones(data.shape)
    error[int(params['y'][0]), int(params['x'][0])] = 0.0
    psfphot = PSFPhotometry(model, (5, 5))
    match = 'centered near'
    with pytest.raises(ValueError, match=match):
        psfphot(data, error=error, init_params=init)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('grouped', [False, True])
def test_read_only_inputs(dtype, grouped):
    """
    Regression test that read-only (nonwritable) input arrays are
    accepted, are not modified, and give results identical to writable
    arrays.
    """
    yy, xx = np.mgrid[-12:13, -12:13]
    psf_data = CircularGaussianPRF(fwhm=5.4)(xx, yy)
    psf_model = ImagePSF(psf_data, oversampling=2)

    params = Table({'x_0': [20.3, 25.1, 50.7], 'y_0': [20.6, 23.2, 40.2],
                    'flux': [500.0, 300.0, 800.0]})
    shape = (61, 71)
    data = make_image(shape, psf_model, params, model_shape=(11, 11))
    data += make_gaussian_noise(shape, mean=0, sigma=0.5, rng=0)
    data = data.astype(dtype)
    error = np.full(shape, 0.5, dtype=dtype)
    mask = np.zeros(shape, dtype=bool)
    mask[40, 52] = True
    x_init = np.array(params['x_0']) + 0.2
    y_init = np.array(params['y_0']) - 0.1
    arrays = (psf_data, data, error, mask, x_init, y_init)
    originals = [arr.copy() for arr in arrays]

    def compute():
        model = ImagePSF(psf_data, oversampling=2)
        grouper = SourceGrouper(10) if grouped else None
        psfphot = PSFPhotometry(model, (7, 7), grouper=grouper,
                                aperture_radius=4,
                                local_bkg_estimator=LocalBackground(6, 10))
        init_params = Table({'x': x_init, 'y': y_init})
        phot = psfphot(data, error=error, mask=mask,
                       init_params=init_params)
        result = [np.asarray(phot[name]) for name in phot.colnames]
        result.append(psfphot.make_model_image(shape))
        result.append(psfphot.make_residual_image(data))
        return result

    expected = compute()
    for arr in arrays:
        arr.setflags(write=False)
    result = compute()

    for res, exp in zip(result, expected, strict=True):
        assert_equal(res, exp)
    for arr, original in zip(arrays, originals, strict=True):
        assert_equal(arr, original)


def _fit_info_xy_cov(psf_model, fit_info):
    """
    Return the x-y position covariance of each source from its
    ``fit_info`` parameter covariance matrix.
    """
    fitted = [name for name in psf_model.param_names
              if not psf_model.fixed[name]]
    x_index = fitted.index(getattr(psf_model, 'x_name', 'x_0'))
    y_index = fitted.index(getattr(psf_model, 'y_name', 'y_0'))
    return np.array([info['param_cov'][x_index, y_index]
                     for info in fit_info])


class TestXYCovariance:
    """
    Test the ``position_err_covariance_xy`` column of the PSF photometry
    results.
    """

    @staticmethod
    def make_data(psf_model):
        data, true_params = make_random_image(
            (101, 101), psf_model, 10,
            params={'flux': Uniform(500, 700)},
            model_shape=(15, 15), min_separation=15, rng=0)
        sigma = 0.9
        data += make_gaussian_noise(data.shape, mean=0, sigma=sigma, rng=0)
        error = np.full(data.shape, sigma)
        init_params = Table({'x': true_params['x'],
                             'y': true_params['y']})
        return data, error, init_params

    @pytest.mark.parametrize(('psf_model', 'corr_range'), [
        (CircularGaussianPRF(flux=1, fwhm=2.7), (-0.1, 0.1)),
        (GaussianPRF(flux=1, x_fwhm=2.0, y_fwhm=4.0, theta=30.0),
         (-0.7, -0.3)),
    ])
    def test_matches_fit_info(self, psf_model, corr_range):
        data, error, init_params = self.make_data(psf_model)
        psfphot = PSFPhotometry(psf_model, (7, 7), aperture_radius=4)
        phot = psfphot(data, error=error, init_params=init_params)

        err_colnames = [name for name in phot.colnames
                        if name.endswith('_err')]
        assert (phot.colnames.index('position_err_covariance_xy')
                == phot.colnames.index(err_colnames[-1]) + 1)
        assert not isinstance(phot['position_err_covariance_xy'], u.Quantity)
        assert_allclose(phot['position_err_covariance_xy'],
                        _fit_info_xy_cov(psf_model, psfphot.fit_info),
                        rtol=0, atol=0)

        corr = (phot['position_err_covariance_xy']
                / (phot['x_err'] * phot['y_err']))
        assert np.all(corr > corr_range[0])
        assert np.all(corr < corr_range[1])

    def test_grouped_unsorted_ids(self):
        """
        Test that each source of a group gets the covariance of its
        own x and y positions and that the column follows the rows of
        the results table, which is sorted by ``id``.
        """
        psf_model = GaussianPRF(flux=1, x_fwhm=2.0, y_fwhm=4.0, theta=30.0)
        data, true_params = make_random_image(
            (101, 101), psf_model, 25,
            params={'flux': Uniform(500, 700)},
            model_shape=(15, 15), min_separation=5, rng=0)
        sigma = 0.9
        data += make_gaussian_noise(data.shape, mean=0, sigma=sigma, rng=0)
        error = np.full(data.shape, sigma)
        init_params = Table({'x': true_params['x'],
                             'y': true_params['y']})
        psfphot = PSFPhotometry(psf_model, (7, 7), aperture_radius=4,
                                grouper=SourceGrouper(min_separation=12))
        phot0 = psfphot(data, error=error, init_params=init_params)

        ids = np.random.default_rng(1).permutation(len(init_params)) + 1
        init_params['id'] = ids
        phot = psfphot(data, error=error, init_params=init_params)
        assert_equal(phot['id'], np.arange(len(phot)) + 1)
        assert np.count_nonzero(phot['group_size'] > 1) > 10

        # The rows of the fit_info attribute match the rows of the
        # results table.
        xy_cov = phot['position_err_covariance_xy']
        assert_allclose(xy_cov, _fit_info_xy_cov(psf_model, psfphot.fit_info),
                        rtol=0, atol=0)

        # The source with a given id has the covariance it had before
        # the ids were shuffled.
        assert_allclose(xy_cov, phot0['position_err_covariance_xy'][
            np.argsort(ids)], rtol=1e-10)

        # The sources of a group must not share the covariance of one
        # of them. Each covariance is that of the PSF orientation.
        assert len(np.unique(xy_cov)) == len(phot)
        corr = xy_cov / (phot['x_err'] * phot['y_err'])
        assert np.all(corr > -0.8)
        assert np.all(corr < -0.2)

    def test_units(self):
        psf_model = GaussianPRF(flux=1, x_fwhm=2.0, y_fwhm=4.0, theta=30.0)
        data, error, init_params = self.make_data(psf_model)
        psfphot = PSFPhotometry(psf_model, (7, 7), aperture_radius=4)
        phot = psfphot(data, error=error, init_params=init_params)
        photu = psfphot(data << u.Jy, error=error << u.Jy,
                        init_params=init_params)
        assert not isinstance(photu['position_err_covariance_xy'], u.Quantity)
        assert_allclose(photu['position_err_covariance_xy'],
                        phot['position_err_covariance_xy'])

    def test_model_aliases(self, test_data):
        """
        Test a compound model whose x and y parameters are not the
        first fitted parameters and are named by the ``x_name`` and
        ``y_name`` attributes.
        """
        data, error, _ = test_data
        psf_model = Const2D(1.0) * Gaussian2D(x_stddev=1.2, y_stddev=1.2)
        psf_model.x_name = 'x_mean_1'
        psf_model.y_name = 'y_mean_1'
        psf_model.flux_name = 'amplitude_0'
        psf_model.amplitude_1 = 1.0 / (2.0 * np.pi * 1.2**2)
        psf_model.amplitude_1.fixed = True
        psf_model.theta_1.fixed = True

        psfphot = PSFPhotometry(psf_model, (5, 5),
                                finder=DAOStarFinder(5.0, 3.0),
                                aperture_radius=4)
        phot = psfphot(data, error=error)
        expected = _fit_info_xy_cov(psf_model, psfphot.fit_info)
        assert np.all(np.isfinite(expected))
        assert_allclose(phot['position_err_covariance_xy'], expected,
                        rtol=0, atol=0)

    @pytest.mark.parametrize('fixed_param', ['x_0', 'y_0'])
    def test_fixed_position(self, test_data, fixed_param):
        data, error, sources = test_data
        psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
        getattr(psf_model, fixed_param).fixed = True
        init_params = Table({'x': sources['x'], 'y': sources['y']})
        psfphot = PSFPhotometry(psf_model, (5, 5), aperture_radius=4)
        phot = psfphot(data, error=error, init_params=init_params)
        assert np.all(np.isfinite(phot['flux_err']))
        assert np.all(np.isnan(phot['position_err_covariance_xy']))

    def test_missing_covariance(self):
        def mock_fitter(model, *args, **kwargs):  # noqa: ARG001
            mock_fitter.fit_info = {'status': 1}
            return model

        mock_fitter.fit_info = {}
        psf_model = CircularGaussianPRF(fwhm=2.5)
        data = np.zeros((21, 21))
        init_params = QTable({'x_0': [10.0], 'y_0': [10.0],
                              'flux': [500.0]})
        match = "'fitter_maxiters' will be ignored because the fitter's"
        with pytest.warns(AstropyUserWarning, match=match):
            psfphot = PSFPhotometry(psf_model, (5, 5), fitter=mock_fitter)
        phot = psfphot(data, init_params=init_params)
        assert np.isnan(phot['position_err_covariance_xy'][0])

    def test_invalid_source(self, test_data):
        data, error, sources = test_data
        psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
        init_params = Table({'x': [*sources['x'], -50.0],
                             'y': [*sources['y'], -50.0],
                             'flux': [600.0] * (len(sources) + 1)})
        psfphot = PSFPhotometry(psf_model, (5, 5))
        phot = psfphot(data, error=error, init_params=init_params)
        assert np.all(np.isfinite(phot['position_err_covariance_xy'][:-1]))
        assert np.isnan(phot['position_err_covariance_xy'][-1])
        assert phot['flags'][-1] & 64

    def test_not_in_init_params(self, test_data):
        data, error, sources = test_data
        psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
        init_params = Table({'x': sources['x'], 'y': sources['y']})
        psfphot = PSFPhotometry(psf_model, (5, 5), aperture_radius=4)
        psfphot(data, error=error, init_params=init_params)
        colname = 'position_err_covariance_xy'
        assert colname not in psfphot.results_to_init_params().colnames
        assert colname not in psfphot.results_to_model_params().colnames


def make_rotated_wcs(*, theta=30.0, pixel_scale=0.1):
    """
    Make a celestial WCS whose pixel axes are rotated by ``theta``
    degrees from North, with square pixels of ``pixel_scale`` arcsec.
    """
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crval = [150.0, 2.0]
    wcs.wcs.crpix = [50.0, 50.0]
    cos = np.cos(np.deg2rad(theta))
    sin = np.sin(np.deg2rad(theta))
    wcs.wcs.cd = pixel_scale / 3600.0 * np.array([[-cos, sin],
                                                  [sin, cos]])
    return wcs


class TestSkyColumns:
    """
    Test the sky position columns added when a WCS is input.
    """

    sky_colnames = ('sky_position', 'sky_position_lon_err',
                    'sky_position_lat_err',
                    'sky_position_err_covariance_lon_lat')

    @staticmethod
    def make_data():
        psf_model = GaussianPRF(flux=1, x_fwhm=2.0, y_fwhm=4.0, theta=30.0)
        data, true_params = make_random_image(
            (101, 101), psf_model, 10,
            params={'flux': Uniform(500, 700)},
            model_shape=(15, 15), min_separation=15, rng=0)
        sigma = 0.9
        data += make_gaussian_noise(data.shape, mean=0, sigma=sigma, rng=0)
        error = np.full(data.shape, sigma)
        init_params = Table({'x': true_params['x'],
                             'y': true_params['y']})
        return psf_model, data, error, init_params

    @staticmethod
    def check_sky_columns(phot, wcs):
        assert isinstance(phot['sky_position'], SkyCoord)
        expected = wcs.pixel_to_world(phot['x_fit'], phot['y_fit'])
        assert_allclose(phot['sky_position'].ra.deg, expected.ra.deg,
                        rtol=0, atol=1e-12)
        assert_allclose(phot['sky_position'].dec.deg, expected.dec.deg,
                        rtol=0, atol=1e-12)

        sky_cov = _table_sky_covariance(wcs, phot)
        assert phot['sky_position_lon_err'].unit == u.arcsec
        assert phot['sky_position_lat_err'].unit == u.arcsec
        assert_allclose(phot['sky_position_lon_err'],
                        np.sqrt(sky_cov[:, 0, 0]))
        assert_allclose(phot['sky_position_lat_err'],
                        np.sqrt(sky_cov[:, 1, 1]))
        colname = 'sky_position_err_covariance_lon_lat'
        assert phot[colname].unit == u.arcsec**2
        assert_allclose(phot[colname], sky_cov[:, 0, 1])

    def test_no_wcs(self):
        psf_model, data, error, init_params = self.make_data()
        psfphot = PSFPhotometry(psf_model, (7, 7), aperture_radius=4)
        phot = psfphot(data, error=error, init_params=init_params)
        err_colnames = [name for name in phot.colnames
                        if name.endswith('_err')]
        assert (phot.colnames.index('position_err_covariance_xy')
                == phot.colnames.index(err_colnames[-1]) + 1)
        for colname in self.sky_colnames:
            assert colname not in phot.colnames

    def test_wcs(self):
        psf_model, data, error, init_params = self.make_data()
        psfphot = PSFPhotometry(psf_model, (7, 7), aperture_radius=4)
        phot0 = psfphot(data, error=error, init_params=init_params)
        wcs = make_rotated_wcs()
        phot = psfphot(data, error=error, init_params=init_params, wcs=wcs)

        assert phot.colnames == [*phot0.colnames, *self.sky_colnames]
        for colname in phot0.colnames:
            assert_equal(phot[colname], phot0[colname])
        self.check_sky_columns(phot, wcs)
        assert np.all(np.isfinite(phot['sky_position_lon_err']))

        # The x-y covariance changes the sky errors for a WCS whose
        # axes are rotated with respect to the pixel axes.
        sky_cov = _table_sky_covariance(wcs, phot, use_xy_cov=False)
        lon_err = np.sqrt(sky_cov[:, 0, 0])
        lat_err = np.sqrt(sky_cov[:, 1, 1])
        assert np.all(np.abs(phot['sky_position_lon_err'] / lon_err - 1)
                      > 0.05)
        assert np.all(np.abs(phot['sky_position_lat_err'] / lat_err - 1)
                      > 0.05)

    def test_deprecated_fit_params(self):
        """
        Test that the deprecated ``fit_params`` table holds only the
        fit parameters and their errors when a WCS is input.
        """
        psf_model, data, error, init_params = self.make_data()
        psfphot = PSFPhotometry(psf_model, (7, 7), aperture_radius=4)
        psfphot(data, error=error, init_params=init_params,
                wcs=make_rotated_wcs())
        match = ('The fit_params attribute was deprecated in version '
                 '2.3 and will be removed in version 4.0')
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            fit_params = psfphot.fit_params
        assert fit_params.colnames == ['id', 'x_fit', 'y_fit', 'flux_fit',
                                       'x_err', 'y_err', 'flux_err']

    def test_units(self):
        psf_model, data, error, init_params = self.make_data()
        psfphot = PSFPhotometry(psf_model, (7, 7), aperture_radius=4)
        wcs = make_rotated_wcs()
        phot = psfphot(data, error=error, init_params=init_params, wcs=wcs)
        photu = psfphot(data << u.Jy, error=error << u.Jy,
                        init_params=init_params, wcs=wcs)
        self.check_sky_columns(photu, wcs)
        assert_allclose(photu['sky_position_lon_err'],
                        phot['sky_position_lon_err'])

    @pytest.mark.skipif(not HAS_GWCS, reason='gwcs is required')
    def test_gwcs(self):
        psf_model, data, error, init_params = self.make_data()
        psfphot = PSFPhotometry(psf_model, (7, 7), aperture_radius=4)
        wcs = make_gwcs(data.shape, position_angle=60 * u.deg)
        phot = psfphot(data, error=error, init_params=init_params, wcs=wcs)
        self.check_sky_columns(phot, wcs)
        assert np.all(np.isfinite(phot['sky_position_lon_err']))

    def test_nddata(self):
        psf_model, data, error, init_params = self.make_data()
        psfphot = PSFPhotometry(psf_model, (7, 7), aperture_radius=4)
        wcs = make_rotated_wcs()
        phot = psfphot(data, error=error, init_params=init_params, wcs=wcs)

        nddata = NDData(data, uncertainty=StdDevUncertainty(error), wcs=wcs)
        phot2 = psfphot(nddata, init_params=init_params)
        assert phot2.colnames == phot.colnames
        assert_allclose(phot2['sky_position_lon_err'],
                        phot['sky_position_lon_err'])

        nddata = NDData(data, uncertainty=StdDevUncertainty(error))
        phot3 = psfphot(nddata, init_params=init_params)
        assert 'sky_position' not in phot3.colnames

        match = 'must be None when data is an NDData instance'
        with pytest.raises(ValueError, match=match):
            psfphot(nddata, init_params=init_params, wcs=wcs)

    def test_non_celestial_wcs(self):
        """
        Test that a noncelestial WCS raises an error if it is input
        with the ``wcs`` keyword, and that it is deprecated and ignored
        if it is the ``wcs`` attribute of an NDData input.
        """
        psf_model, data, error, init_params = self.make_data()
        psfphot = PSFPhotometry(psf_model, (7, 7), aperture_radius=4)

        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ['LINEAR', 'LINEAR']
        match = 'wcs must have exactly one celestial longitude axis'
        with pytest.raises(ValueError, match=match):
            psfphot(data, error=error, init_params=init_params, wcs=wcs)

        nddata = NDData(data, uncertainty=StdDevUncertainty(error), wcs=wcs)
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            phot = psfphot(nddata, init_params=init_params)
        assert not set(self.sky_colnames) & set(phot.colnames)

    def test_invalid_wcs_before_fit(self, monkeypatch):
        """
        Test that an invalid ``wcs`` keyword is rejected before the
        sources are fit.
        """
        psf_model, data, error, init_params = self.make_data()
        psfphot = PSFPhotometry(psf_model, (7, 7), aperture_radius=4)

        def fit_sources(*_args, **_kwargs):
            msg = 'the sources were fit'
            raise AssertionError(msg)

        monkeypatch.setattr(psfphot, '_fit_sources', fit_sources)

        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ['LINEAR', 'LINEAR']
        match = 'wcs must have exactly one celestial longitude axis'
        with pytest.raises(ValueError, match=match):
            psfphot(data, error=error, init_params=init_params, wcs=wcs)
        assert psfphot.results is None

        match = 'wcs must be a WCS object'
        with pytest.raises(TypeError, match=match):
            psfphot(data, error=error, init_params=init_params, wcs='wcs')
        assert psfphot.results is None

        # An object with only part of the WCS interface is also rejected
        # with a TypeError.
        class PartialWCS:
            def pixel_to_world(self, *args):
                return args

        with pytest.raises(TypeError, match=match):
            psfphot(data, error=error, init_params=init_params,
                    wcs=PartialWCS())
        assert psfphot.results is None

        # The sky positions need the high-level WCS interface.
        wcs = SlicedLowLevelWCS(make_rotated_wcs(), np.s_[0:101, 0:101])
        match = 'wcs must support the high-level WCS interface'
        with pytest.raises(TypeError, match=match):
            psfphot(data, error=error, init_params=init_params, wcs=wcs)
        assert psfphot.results is None

        match = 'wcs must have exactly two pixel dimensions'
        with pytest.raises(ValueError, match=match):
            psfphot(data, error=error, init_params=init_params,
                    wcs=make_cube_wcs())
        assert psfphot.results is None

    @pytest.mark.parametrize(('make_invalid_wcs', 'match'), [
        (make_cube_wcs, 'exactly two pixel dimensions'),
        (make_frameless_gwcs, 'exactly one celestial longitude axis'),
        (lambda: SlicedLowLevelWCS(make_rotated_wcs(), (5, slice(None))),
         'exactly two pixel dimensions')],
        ids=['cube', 'frameless_gwcs', 'one_pixel_axis'])
    def test_nddata_invalid_wcs(self, make_invalid_wcs, match):
        """
        Test that an NDData WCS that is not a two-dimensional celestial
        WCS is deprecated and ignored.

        The frameless gwcs cannot describe its world axes, and the WCS
        with one pixel axis would ignore the y position.
        """
        psf_model, data, error, init_params = self.make_data()
        psfphot = PSFPhotometry(psf_model, (7, 7), aperture_radius=4)
        expected = psfphot(data, error=error, init_params=init_params)

        nddata = NDData(data, uncertainty=StdDevUncertainty(error),
                        wcs=make_invalid_wcs())
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            phot = psfphot(nddata, init_params=init_params)
        assert record[0].filename == __file__
        message = str(record[0].message)
        assert 'will raise a ValueError in version 4.0' in message
        assert phot.colnames == expected.colnames
        assert_allclose(phot['flux_fit'], expected['flux_fit'])

    def test_frameless_gwcs_keyword(self):
        """
        Test that a gwcs whose coordinate frames are given only by
        name raises the error of a noncelestial WCS.
        """
        psf_model, data, error, init_params = self.make_data()
        psfphot = PSFPhotometry(psf_model, (7, 7), aperture_radius=4)
        match = 'wcs must have exactly one celestial longitude axis'
        with pytest.raises(ValueError, match=match):
            psfphot(data, error=error, init_params=init_params,
                    wcs=make_frameless_gwcs())
        assert psfphot.results is None

    def test_wcs_transform_failure(self):
        """
        Test that the results are not set if the WCS transform fails
        after the sources are fit.
        """
        class FailingWCS(WCS):
            def pixel_to_world(self, *_args, **_kwargs):
                msg = 'the transform failed'
                raise RuntimeError(msg)

        psf_model, data, error, init_params = self.make_data()
        psfphot = PSFPhotometry(psf_model, (7, 7), aperture_radius=4)
        wcs = FailingWCS(make_rotated_wcs().to_header())
        with pytest.raises(RuntimeError, match='the transform failed'):
            psfphot(data, error=error, init_params=init_params, wcs=wcs)
        assert psfphot.results is None

        phot = psfphot(data, error=error, init_params=init_params,
                       wcs=make_rotated_wcs())
        self.check_sky_columns(phot, make_rotated_wcs())

    def test_invalid_and_fixed(self, test_data):
        data, error, sources = test_data
        wcs = make_rotated_wcs()
        psf_model = CircularGaussianPRF(flux=1, fwhm=2.7)
        init_params = Table({'x': [*sources['x'], -50.0],
                             'y': [*sources['y'], -50.0],
                             'flux': [600.0] * (len(sources) + 1)})
        psfphot = PSFPhotometry(psf_model, (5, 5))
        phot = psfphot(data, error=error, init_params=init_params, wcs=wcs)
        self.check_sky_columns(phot, wcs)
        for colname in self.sky_colnames[1:]:
            assert np.all(np.isfinite(phot[colname][:-1]))
            assert np.isnan(phot[colname][-1])
        assert np.isnan(phot['sky_position'][-1].ra.deg)

        # Fixed positions have a sky position but no sky errors.
        psf_model.x_0.fixed = True
        psfphot = PSFPhotometry(psf_model, (5, 5))
        phot = psfphot(data, error=error, init_params=init_params[:-1],
                       wcs=wcs)
        assert np.all(np.isfinite(phot['sky_position'].ra.deg))
        for colname in self.sky_colnames[1:]:
            assert np.all(np.isnan(phot[colname]))

    def test_invalid_covariance(self):
        """
        Test that a fitter covariance whose x-y term exceeds the product
        of the x and y errors gives NaN sky errors instead of an
        exception.
        """
        def mock_fitter(model, *args, **kwargs):  # noqa: ARG001
            # The fitted parameters are flux, x_0, and y_0.
            param_cov = np.array([[1.0, 0.0, 0.0],
                                  [0.0, 0.01, 0.02],
                                  [0.0, 0.02, 0.01]])
            mock_fitter.fit_info = {'status': 1, 'param_cov': param_cov}
            return model

        mock_fitter.fit_info = {}
        psf_model = CircularGaussianPRF(fwhm=2.5)
        data = np.zeros((21, 21))
        init_params = QTable({'x_0': [10.0], 'y_0': [10.0],
                              'flux': [500.0]})
        match = "'fitter_maxiters' will be ignored because the fitter's"
        with pytest.warns(AstropyUserWarning, match=match):
            psfphot = PSFPhotometry(psf_model, (5, 5), fitter=mock_fitter)
        phot = psfphot(data, init_params=init_params,
                       wcs=make_rotated_wcs())
        assert_allclose(phot['position_err_covariance_xy'], 0.02)
        assert np.isfinite(phot['sky_position'][0].ra.deg)
        for colname in self.sky_colnames[1:]:
            assert np.isnan(phot[colname][0])

    @pytest.mark.parametrize('fmt', ['ascii.ecsv', 'fits'])
    def test_write(self, tmp_path, fmt):
        psf_model, data, error, init_params = self.make_data()
        psfphot = PSFPhotometry(psf_model, (7, 7), aperture_radius=4)
        wcs = make_rotated_wcs()
        phot = psfphot(data, error=error, init_params=init_params, wcs=wcs)
        # The table metadata has nested dictionaries that cannot be
        # written to a FITS header.
        phot.meta.clear()
        filename = tmp_path / f'psf_results.{fmt.split(".")[-1]}'
        phot.write(filename, format=fmt)
        tbl = QTable.read(filename, format=fmt)
        assert isinstance(tbl['sky_position'], SkyCoord)
        assert_allclose(tbl['sky_position'].ra.deg,
                        phot['sky_position'].ra.deg)
        for colname in self.sky_colnames[1:]:
            assert tbl[colname].unit == phot[colname].unit
            assert_allclose(tbl[colname], phot[colname])


def test_make_model_image_offset_bbox():
    """
    Test that the model image does not truncate the sources if psf_shape
    is not input and the model bounding box is not centered on the
    source position.
    """
    yy, xx = np.mgrid[:21, :21]
    psf = CircularGaussianPRF(x_0=10, y_0=10, fwhm=3)(xx, yy)
    psf_model = ImagePSF(psf, origin=(2, 2))
    sources = QTable({'x_0': [30.0], 'y_0': [32.0], 'flux': [100.0]})
    data = make_image((81, 81), psf_model, sources, model_shape=61)
    init_params = QTable({'x': [30.0], 'y': [32.0]})
    psfphot = PSFPhotometry(psf_model, (25, 25), aperture_radius=15)
    phot = psfphot(data, init_params=init_params)
    assert_allclose(phot['flux_fit'], 100.0, rtol=1e-4)
    assert_allclose(psfphot.make_model_image(data.shape).sum(), 100.0,
                    rtol=1e-4)
    assert_allclose(psfphot.make_residual_image(data), 0.0, atol=1e-3)
