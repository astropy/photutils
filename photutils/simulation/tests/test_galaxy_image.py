# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for make_galaxy_sources and make_galaxy_image.
"""

import warnings

import numpy as np
import pytest
from astropy.table import QTable
from numpy.testing import assert_allclose, assert_equal
from scipy import stats

from photutils.psf import CircularGaussianPRF, GaussianPSF
from photutils.simulation import (PowerLaw, SersicSource, Uniform,
                                  make_galaxy_image, make_galaxy_sources,
                                  make_image, make_sources)

PSF_MODEL = CircularGaussianPRF(fwhm=2.5)
COLNAMES = ['flux', 'r_eff', 'n', 'ellip', 'theta']


def test_make_galaxy_image():
    shape = (60, 80)
    data, sources = make_galaxy_image(shape, PSF_MODEL, 20, rng=0)
    assert data.shape == shape
    assert isinstance(sources, QTable)
    assert len(sources) == 20
    assert sources.colnames == ['id', 'x', 'y', *COLNAMES]
    assert_equal(sources['id'], np.arange(1, 21))
    assert np.all((sources['x'] >= -0.5) & (sources['x'] < shape[1] - 0.5))
    assert np.all((sources['y'] >= -0.5) & (sources['y'] < shape[0] - 0.5))

    # A scalar shape is used for both dimensions
    data, _ = make_galaxy_image(40, PSF_MODEL, 5, rng=0)
    assert data.shape == (40, 40)


def test_make_galaxy_image_crowded():
    """
    Test that every requested galaxy is made, even if they overlap.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        _, sources = make_galaxy_image((10, 10), PSF_MODEL, 500, rng=0)
    assert len(sources) == 500


def test_make_galaxy_image_rng():
    data1, sources1 = make_galaxy_image((50, 50), PSF_MODEL, 10, rng=1)
    data2, sources2 = make_galaxy_image((50, 50), PSF_MODEL, 10, rng=1)
    assert_equal(data1, data2)
    for name in sources1.colnames:
        assert_equal(sources1[name], sources2[name])

    data3, sources3 = make_galaxy_image((50, 50), PSF_MODEL, 10, rng=2)
    assert not np.array_equal(data1, data3)
    assert not np.array_equal(sources1['flux'], sources3['flux'])

    # Fresh entropy by default
    _, sources4 = make_galaxy_image((50, 50), PSF_MODEL, 10)
    _, sources5 = make_galaxy_image((50, 50), PSF_MODEL, 10)
    assert not np.array_equal(sources4['flux'], sources5['flux'])


@pytest.mark.parametrize('psf_model', [PSF_MODEL, None])
def test_make_galaxy_image_rendered_table(psf_model):
    """
    Test that the image is the rendered table of galaxies, with no
    background or noise.
    """
    shape = (200, 200)
    data, sources = make_galaxy_image(shape, psf_model, 30, rng=0)
    assert_equal(data, make_image(shape, SersicSource(), sources,
                                  psf_model=psf_model))
    assert np.min(data) >= 0


def test_make_galaxy_sources():
    sources = make_galaxy_sources(20, rng=0)
    assert isinstance(sources, QTable)
    assert len(sources) == 20
    assert sources.colnames == ['id', *COLNAMES]
    assert_equal(sources['id'], np.arange(1, 21))

    shape = (60, 80)
    sources = make_galaxy_sources(20, shape=shape, rng=0)
    assert sources.colnames == ['id', 'x', 'y', *COLNAMES]
    assert np.all((sources['x'] >= -0.5) & (sources['x'] < shape[1] - 0.5))
    assert np.all((sources['y'] >= -0.5) & (sources['y'] < shape[0] - 0.5))

    # A scalar shape is used for both dimensions
    sources = make_galaxy_sources(200, shape=40, rng=0)
    assert np.max(sources['x']) < 39.5
    assert np.max(sources['y']) < 39.5

    sources1 = make_galaxy_sources(10, rng=1)
    sources2 = make_galaxy_sources(10, rng=1)
    for name in sources1.colnames:
        assert_equal(sources1[name], sources2[name])


def test_make_galaxy_image_params():
    """
    Test that make_galaxy_image renders the table made by
    make_galaxy_sources with the same random numbers.
    """
    shape = (60, 80)
    _, sources = make_galaxy_image(shape, PSF_MODEL, 20, rng=0)
    expected = make_galaxy_sources(20, shape=shape, rng=0)
    assert sources.colnames == expected.colnames
    for name in sources.colnames:
        assert_equal(sources[name], expected[name])


@pytest.mark.parametrize('shape', [None, (1000, 1000)])
def test_make_galaxy_sources_distributions(shape):
    """
    Test the flux, size, and shape distributions.
    """
    sources = make_galaxy_sources(3000, shape=shape, rng=0)
    flux = np.asarray(sources['flux'])
    r_eff = np.asarray(sources['r_eff'])

    # Power-law fluxes with index -2 between 100 and 1e5
    assert np.all((flux >= 100) & (flux <= 1e5))
    cdf = stats.truncpareto(1.0, 1e3, scale=100).cdf
    assert stats.kstest(flux, cdf).pvalue > 1e-3

    for name, upper in (('ellip', 0.8), ('theta', 180)):
        values = np.asarray(sources[name])
        assert np.all((values >= 0) & (values < upper))
        assert stats.kstest(values, stats.uniform(0, upper).cdf).pvalue > 1e-3

    assert_equal(np.unique(sources['n']), [1, 4])
    assert_allclose(np.mean(sources['n'] == 4), 0.2, atol=0.03)

    # The size grows as flux**0.3 with a log-normal scatter
    log_flux = np.log(flux / np.median(flux))
    slope, intercept = np.polyfit(log_flux, np.log(r_eff), 1)
    assert_allclose(slope, 0.3, atol=0.025)
    assert_allclose(np.exp(intercept), 1.2, rtol=0.05)
    residual = np.log10(r_eff / 1.2) - 0.3 * np.log10(flux / np.median(flux))
    assert_allclose(np.std(residual), 0.13, rtol=0.1)


def test_make_galaxy_sources_flux():
    """
    Test that the sizes do not depend on the scale of the fluxes.
    """
    sources = make_galaxy_sources(50, flux=PowerLaw(1, 100, index=-1.5),
                                  rng=0)
    assert np.all((sources['flux'] >= 1) & (sources['flux'] <= 100))
    scaled = make_galaxy_sources(50, flux=PowerLaw(1e-9, 1e-7, index=-1.5),
                                 rng=0)
    assert_allclose(scaled['flux'], sources['flux'] * 1e-9)
    for name in COLNAMES[1:]:
        assert_allclose(scaled[name], sources[name], rtol=1e-12)

    sources = make_galaxy_sources(5, flux=10, rng=0)
    assert_equal(sources['flux'], 10)
    assert np.all(sources['r_eff'] > 0)

    match = 'The galaxy fluxes must be positive'
    for flux in (0, -1, Uniform(-1, 1)):
        with pytest.raises(ValueError, match=match):
            make_galaxy_sources(20, flux=flux, rng=0)


def test_make_galaxy_sources_positions():
    """
    Test that the position keywords are passed to make_sources.
    """
    kwargs = {'shape': (100, 120), 'density': GaussianPSF(x_0=50, y_0=40,
                                                          x_fwhm=30,
                                                          y_fwhm=20),
              'min_separation': 2, 'border': (10, 5), 'rng': 0}
    sources = make_galaxy_sources(50, **kwargs)
    expected = make_sources(50, **kwargs)
    assert_equal(sources['x'], expected['x'])
    assert_equal(sources['y'], expected['y'])


def test_make_galaxy_image_no_sources():
    data, sources = make_galaxy_image((30, 40), PSF_MODEL, 0)
    assert len(sources) == 0
    assert_equal(data, np.zeros((30, 40)))

    sources = make_galaxy_sources(0)
    assert len(sources) == 0
    assert sources.colnames == ['id', *COLNAMES]


def test_make_galaxy_sources_inputs():
    match = 'n_sources must be'
    with pytest.raises(ValueError, match=match):
        make_galaxy_sources(-1)

    match = 'shape must be >= 1'
    with pytest.raises(ValueError, match=match):
        make_galaxy_sources(10, shape=(0, 50))

    match = 'takes 1 positional argument'
    with pytest.raises(TypeError, match=match):
        make_galaxy_sources(10, (50, 50))


def test_make_galaxy_image_inputs():
    match = 'n_sources must be'
    with pytest.raises(ValueError, match=match):
        make_galaxy_image((50, 50), PSF_MODEL, -1)

    match = 'shape must be >= 1'
    with pytest.raises(ValueError, match=match):
        make_galaxy_image((0, 50), PSF_MODEL, 10)

    match = 'psf_model must be a Model instance'
    with pytest.raises(TypeError, match=match):
        make_galaxy_image((50, 50), 2.5, 10)

    match = 'takes 3 positional arguments'
    with pytest.raises(TypeError, match=match):
        make_galaxy_image((50, 50), PSF_MODEL, 10, 0)
