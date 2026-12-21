# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the simulation module.
"""

import numpy as np
import pytest
from astropy.modeling.models import Const2D, Gaussian2D
from astropy.table import Table
from numpy.testing import assert_equal

from photutils.psf import CircularGaussianPRF, make_psf_model_image

# These tests cover the deprecated functions, so the deprecation
# warning is ignored.
pytestmark = pytest.mark.filterwarnings(
    'ignore:The .* function was deprecated in version 3.2')


def make_compound_psf_model():
    """
    Make a compound PSF model whose x, y, and flux parameters are
    defined by the ``x_name``, ``y_name``, and ``flux_name`` attributes.
    """
    psf_model = Gaussian2D(amplitude=1.0 / (2.0 * np.pi)) * Const2D(1.0)
    psf_model.x_name = 'x_mean_0'
    psf_model.y_name = 'y_mean_0'
    psf_model.flux_name = 'amplitude_1'
    return psf_model


def test_make_psf_model_image():
    shape = (401, 451)
    n_sources = 100
    model = CircularGaussianPRF(fwhm=2.7)
    data, params = make_psf_model_image(shape, model, n_sources)
    assert data.shape == shape
    assert isinstance(params, Table)
    assert len(params) == n_sources

    model_shape = (13, 13)
    data2, params2 = make_psf_model_image(shape, model, n_sources,
                                          model_shape=model_shape)
    assert_equal(data, data2)
    assert len(params2) == n_sources

    flux = (100, 200)
    fwhm = (2.5, 4.5)
    alpha = (0, 1)
    n_sources = 10
    data, params = make_psf_model_image(shape, model, n_sources,
                                        seed=0, flux=flux, fwhm=fwhm,
                                        alpha=alpha)
    assert len(params) == n_sources
    colnames = ('id', 'x_0', 'y_0', 'flux', 'fwhm')
    for colname in colnames:
        assert colname in params.colnames
    assert 'alpha' not in params.colnames
    assert np.min(params['flux']) >= flux[0]
    assert np.max(params['flux']) <= flux[1]
    assert np.min(params['fwhm']) >= fwhm[0]
    assert np.max(params['fwhm']) <= fwhm[1]


def test_make_psf_model_image_custom():
    shape = (401, 451)
    n_sources = 100
    psf_model = make_compound_psf_model()
    data, params = make_psf_model_image(shape, psf_model, n_sources,
                                        model_shape=(11, 11))
    assert data.shape == shape
    assert isinstance(params, Table)
    assert len(params) == n_sources


def test_make_psf_model_image_flux_mapping():
    """
    Test that the flux kwarg maps to the flux parameter name of a
    model with a ``flux_name`` attribute.
    """
    shape = (100, 100)
    n_sources = 5
    psf_model = make_compound_psf_model()
    flux = (100, 200)
    _, params = make_psf_model_image(shape, psf_model, n_sources,
                                     model_shape=(11, 11), flux=flux,
                                     seed=0)
    flux_name = psf_model.flux_name
    assert flux_name in params.colnames
    assert np.min(params[flux_name]) >= flux[0]
    assert np.max(params[flux_name]) <= flux[1]


def test_make_psf_model_image_border_size():
    """
    Test that an input border size is used instead of the default one.
    """
    shape = (100, 120)
    border_size = (30, 40)
    model = CircularGaussianPRF(fwhm=2.7)
    _, params = make_psf_model_image(shape, model, 50, min_separation=0,
                                     border_size=border_size)
    assert len(params) == 50
    for name, size, border in zip(('y_0', 'x_0'), shape, border_size,
                                  strict=True):
        assert np.min(params[name]) >= border
        assert np.max(params[name]) <= size - border


def test_make_psf_model_image_inputs():
    shape = (50, 50)
    match = 'psf_model must be an Astropy Model subclass'
    with pytest.raises(TypeError, match=match):
        make_psf_model_image(shape, None, 2)

    match = 'psf_model must be two-dimensional'
    model = CircularGaussianPRF(fwhm=2.7)
    model.n_inputs = 3
    with pytest.raises(ValueError, match=match):
        make_psf_model_image(shape, model, 2)

    match = 'model_shape must be specified if the model does not have'
    model = CircularGaussianPRF(fwhm=2.7)
    model.bounding_box = None
    with pytest.raises(ValueError, match=match):
        make_psf_model_image(shape, model, 2)

    match = 'Invalid PSF model - could not find PSF parameter names'
    model = Gaussian2D()
    with pytest.raises(ValueError, match=match):
        make_psf_model_image(shape, model, 2)
