# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for make_random_image.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.modeling.models import Const2D, Gaussian2D
from astropy.table import Table
from numpy.testing import assert_allclose, assert_equal

from photutils.psf import AiryDiskPRF, CircularGaussianPRF, ImagePSF
from photutils.simulation import (Normal, SersicSource, Uniform, make_image,
                                  make_random_image, make_sources)
from photutils.utils._overlap import overlap_slices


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


def test_make_random_image():
    shape = (401, 451)
    n_sources = 100
    model = CircularGaussianPRF(fwhm=2.7)
    data, sources = make_random_image(shape, model, n_sources, rng=0)
    assert data.shape == shape
    assert isinstance(sources, Table)
    assert len(sources) == n_sources

    model_shape = (13, 13)
    data2, params2 = make_random_image(shape, model, n_sources,
                                       model_shape=model_shape, rng=0)
    assert_equal(data, data2)
    assert len(params2) == n_sources

    flux = (100, 200)
    fwhm = (2.5, 4.5)
    n_sources = 10
    data, sources = make_random_image(
        shape, model, n_sources,
        params={'flux': Uniform(*flux), 'fwhm': Uniform(*fwhm)},
        rng=0)
    assert len(sources) == n_sources
    assert sources.colnames == ['id', 'x', 'y', 'flux', 'fwhm']
    assert np.min(sources['flux']) >= flux[0]
    assert np.max(sources['flux']) <= flux[1]
    assert np.min(sources['fwhm']) >= fwhm[0]
    assert np.max(sources['fwhm']) <= fwhm[1]


@pytest.mark.parametrize('fwhm', [(3, 8), (8, 12)])
def test_make_random_image_flux_with_random_width(fwhm):
    """
    Test that sources with random widths are not truncated when
    model_shape is not given.

    The bounding box of the input model is much smaller than the
    sources.
    """
    data, sources = make_random_image(
        (300, 300), CircularGaussianPRF(fwhm=1.0), 10,
        params={'flux': Uniform(100, 200),
                'fwhm': Uniform(*fwhm)},
        min_separation=40, border=30, rng=0)
    assert len(sources) == 10
    assert_allclose(data.sum(), sources['flux'].sum(), rtol=0.03)


def test_make_random_image_constant():
    """
    Test constant values in params.
    """
    model = CircularGaussianPRF(fwhm=2.7)
    data, sources = make_random_image((51, 51), model, 5,
                                      params={'flux': 100}, rng=0)
    assert_equal(sources['flux'], 100)
    assert_allclose(data.sum(), 500, rtol=1e-3)
    match = "values of 'fwhm' must be within the bounds"
    with pytest.raises(ValueError, match=match):
        make_random_image((51, 51), model, 5, params={'fwhm': -1})


def test_make_random_image_array():
    """
    Test an array of values in params.
    """
    model = CircularGaussianPRF(fwhm=2.7)
    flux = np.array([100.0, 200.0, 300.0])
    data, sources = make_random_image((51, 51), model, 3,
                                      params={'flux': flux}, rng=0)
    assert_equal(sources['flux'], flux)
    assert_allclose(data.sum(), 600, rtol=1e-3)
    match = "The values of 'fwhm' must be within the bounds"
    with pytest.raises(ValueError, match=match):
        make_random_image((51, 51), model, 2, params={'fwhm': [2, -1]})


@pytest.mark.parametrize('name', ['alpha', 'x_fwhm'])
def test_make_random_image_unknown_param(name):
    """
    Test that a params key that is not a model parameter raises
    an error.
    """
    model = CircularGaussianPRF(fwhm=2.7)
    match = f"'{name}' is not a parameter of model"
    with pytest.raises(ValueError, match=match):
        make_random_image((51, 51), model, 2,
                          params={name: Uniform(1, 2)})


@pytest.mark.parametrize('name', ['x_0', 'y_0'])
def test_make_random_image_position_param(name):
    """
    Test that a position parameter in params raises an error.
    """
    model = CircularGaussianPRF(fwhm=2.7)
    match = f"params cannot contain '{name}'"
    with pytest.raises(ValueError, match=match):
        make_random_image((51, 51), model, 2,
                          params={name: Uniform(1, 2)})


def test_make_random_image_generic_model():
    """
    Test a model that is not a PSF model and has other position
    parameter names.
    """
    model = Gaussian2D(x_stddev=1.5, y_stddev=1.0)
    data, sources = make_random_image(
        (60, 80), model, 4,
        params={'amplitude': Uniform(10, 20),
                'theta': Uniform(0, np.pi)},
        model_shape=11, rng=0)
    assert sources.colnames == ['id', 'x', 'y', 'amplitude', 'theta']
    assert data.shape == (60, 80)
    assert np.all(data >= 0)
    assert data.max() > 10

    # The default border keeps every source fully inside the image
    assert np.all(sources['x'] >= 5 - 0.5)
    assert np.all(sources['x'] < 80 - 5 - 0.5)

    # The same table renders the same image
    data2 = make_image((60, 80), model, sources, model_shape=11)
    assert_equal(data, data2)


@pytest.mark.parametrize('model_shape', [(8, 8), (9, 9), (8, 9)])
def test_make_random_image_default_border(model_shape):
    """
    Test that the default border keeps every source fully inside the
    image for even and odd model shapes.
    """
    shape = (20, 22)
    _, sources = make_random_image(
        shape, CircularGaussianPRF(fwhm=2.0), 500, model_shape=model_shape,
        min_separation=0, rng=0)
    for row in sources:
        slices, _ = overlap_slices(shape, model_shape,
                                   (row['y'], row['x']), mode='trim')
        assert tuple(slc.stop - slc.start for slc in slices) == model_shape


def test_make_random_image_offset_bbox():
    """
    Test that the default border keeps every source fully inside the
    image if the model bounding box is not centered on the source.
    """
    yy, xx = np.mgrid[:21, :21]
    psf = CircularGaussianPRF(x_0=10, y_0=10, fwhm=3)(xx, yy)
    model = ImagePSF(psf, origin=(0, 0))
    data, _ = make_random_image((80, 90), model, 50, rng=0)
    assert_allclose(data.sum(), 50.0, rtol=1e-3)


def test_make_random_image_fixed_bbox():
    """
    Test that only the size of a bounding box that does not move with
    the source sets the default border.
    """
    model = Gaussian2D(x_stddev=2, y_stddev=2)
    model.bounding_box = ((-3, 9), (-4, 9))
    data, sources = make_random_image((61, 61), model, 20, rng=0)
    expected, expected_sources = make_random_image(
        (61, 61), model, 20, model_shape=(12, 13), rng=0)
    assert_equal(data, expected)
    for name in ('x', 'y'):
        assert_equal(sources[name], expected_sources[name])


@pytest.mark.parametrize('size', [8, 9])
def test_make_random_image_shape_equals_model_shape(size):
    """
    Test that the default border leaves room for a source if the image
    has the same size as the model shape.
    """
    model = CircularGaussianPRF(fwhm=2.0)
    data, sources = make_random_image(size, model, 1, model_shape=size,
                                      rng=0)
    assert data.shape == (size, size)
    assert len(sources) == 1

    # No source of this size fits in a smaller image
    match = 'The default border .* leaves no room for sources'
    with pytest.raises(ValueError, match=match):
        make_random_image(size - 1, model, 1, model_shape=size)


@pytest.mark.parametrize('model_shape', [25, None])
def test_make_random_image_default_border_too_large(model_shape):
    """
    Test that a default border that leaves no room for sources raises
    an error that names the model shape, and that an input border
    is used instead.
    """
    model = CircularGaussianPRF(fwhm=10.0)
    match = (r'The default border of \(\d+, \d+\), which is set from '
             r'the model shape \(\d+, \d+\), leaves no room for sources in '
             r'an image of shape \(20, 20\)')
    with pytest.raises(ValueError, match=match):
        make_random_image((20, 20), model, 3, model_shape=model_shape)

    _, sources = make_random_image((20, 20), model, 3,
                                   model_shape=model_shape,
                                   border=2, rng=0)
    assert len(sources) == 3


@pytest.mark.filterwarnings('ignore:Invalid interval:RuntimeWarning')
@pytest.mark.parametrize('fwhm', [0.0, -1.0])
def test_make_random_image_nonpositive_bbox(fwhm):
    """
    Test that an input model whose bounding box has no positive size
    raises a clear error if it sets the default border.
    """
    model = CircularGaussianPRF(fwhm=fwhm)
    params = {'fwhm': Uniform(2, 3)}
    match = 'The bounding box of the input model does not have a positive'
    with pytest.raises(ValueError, match=match):
        make_random_image((50, 50), model, 5,
                          params=params)

    for kwargs in ({'model_shape': 15}, {'border': 7}):
        _, sources = make_random_image(
            (50, 50), model, 5, params=params,
            rng=0, **kwargs)
        assert len(sources) == 5


def test_make_random_image_same_as_two_calls():
    """
    Test that the image and table match make_sources followed by
    make_image.
    """
    model = CircularGaussianPRF(fwhm=2.7)
    data, sources = make_random_image(
        (101, 101), model, 10, params={'flux': Uniform(100, 200)},
        model_shape=9, min_separation=10, rng=0)
    params2 = make_sources(
        10, shape=(101, 101), params={'flux': Uniform(100, 200)},
        min_separation=10, border=4, rng=0)
    data2 = make_image((101, 101), model, params2, model_shape=9)
    for name in sources.colnames:
        assert_equal(sources[name], params2[name])
    assert_equal(data, data2)


def test_make_random_image_density():
    """
    Test that density is passed to make_sources.
    """
    model = CircularGaussianPRF(fwhm=2.7)
    density = Gaussian2D(1, 50, 40, 8, 8)
    data, sources = make_random_image(
        (101, 101), model, 30, params={'flux': Uniform(100, 200)},
        density=density, model_shape=9, min_separation=3, rng=0)
    params2 = make_sources(
        30, shape=(101, 101), params={'flux': Uniform(100, 200)},
        density=density, min_separation=3, border=4, rng=0)
    data2 = make_image((101, 101), model, params2, model_shape=9)
    for name in sources.colnames:
        assert_equal(sources[name], params2[name])
    assert_equal(data, data2)


def test_make_random_image_custom():
    shape = (401, 451)
    n_sources = 100
    psf_model = make_compound_psf_model()
    data, sources = make_random_image(shape, psf_model, n_sources,
                                      model_shape=(11, 11), rng=0)
    assert data.shape == shape
    assert isinstance(sources, Table)
    assert len(sources) == n_sources


def test_make_random_image_custom_roundtrip():
    """
    Test that the table can be input to make_image without the
    names of the position parameters.
    """
    shape = (51, 61)
    psf_model = make_compound_psf_model()
    data, sources = make_random_image(shape, psf_model, 3,
                                      model_shape=11, rng=0)
    assert data.sum() > 0
    assert_equal(make_image(shape, psf_model, sources, model_shape=11),
                 data)


def test_make_image_flux_mapping():
    """
    Test that a 'flux' column of the input table maps to the flux
    parameter name of a model with a ``flux_name`` attribute.
    """
    shape = (51, 51)
    model = make_compound_psf_model()
    sources = Table({model.x_name: [25.0], model.y_name: [25.0]})
    unit_image = make_image(shape, model, sources, model_shape=21)

    sources['flux'] = [50.0]
    image = make_image(shape, model, sources, model_shape=21)
    assert_allclose(image, 50.0 * unit_image)

    # A column with the name of the parameter takes precedence
    sources[model.flux_name] = [10.0]
    image = make_image(shape, model, sources, model_shape=21)
    assert_allclose(image, 10.0 * unit_image)

    # The column_map input takes precedence over both
    sources['other'] = [3.0]
    image = make_image(shape, model, sources, model_shape=21,
                       column_map={model.flux_name: 'other'})
    assert_allclose(image, 3.0 * unit_image)


def test_make_random_image_flux_mapping():
    """
    Test that the flux kwarg maps to the flux parameter name of a
    model with a ``flux_name`` attribute.
    """
    shape = (100, 100)
    n_sources = 5
    psf_model = make_compound_psf_model()
    flux = (100, 200)
    _, sources = make_random_image(
        shape, psf_model, n_sources,
        params={'flux': Uniform(*flux)}, model_shape=(11, 11),
        rng=0)
    flux_name = psf_model.flux_name
    assert flux_name in sources.colnames
    assert np.min(sources[flux_name]) >= flux[0]
    assert np.max(sources[flux_name]) <= flux[1]


@pytest.mark.parametrize('names', [('flux', 'amplitude_1'),
                                   ('amplitude_1', 'flux')])
def test_make_random_image_duplicate_flux(names):
    """
    Test that two keys for the same model parameter raise an error.
    """
    dists = {name: Uniform(1, 2) for name in names}
    match = "more than one key for the 'amplitude_1' parameter"
    with pytest.raises(ValueError, match=match):
        make_random_image((51, 51), make_compound_psf_model(), 2,
                          params=dists, model_shape=11)


def test_make_random_image_position_units():
    """
    Test that a model whose positions have units raises a clear error.
    """
    model = Gaussian2D(1.0, 0 * u.pix, 0 * u.pix, 2 * u.pix, 2 * u.pix)
    match = 'The source positions must not have units'
    with pytest.raises(ValueError, match=match):
        make_random_image((51, 51), model, 2)


def test_make_random_image_units():
    """
    Test a model with a flux that has units.
    """
    model = CircularGaussianPRF(flux=2.0 * u.Jy, fwhm=2.7)
    data, _ = make_random_image((51, 51), model, 2, rng=0)
    assert data.unit == u.Jy

    match = "Parameter 'flux' of model has units"
    with pytest.raises(ValueError, match=match):
        make_random_image((51, 51), model, 2,
                          params={'flux': Uniform(1, 2)})


@pytest.mark.parametrize('model_shape', [None, 11])
@pytest.mark.parametrize(('model', 'name'), [
    (CircularGaussianPRF(), 'fwhm'), (AiryDiskPRF(), 'radius')])
def test_make_random_image_bounds(model, name, model_shape):
    """
    Test that random values outside of the bounds of the model
    parameter raise an error with and without model_shape.
    """
    match = f"values of '{name}' must be within the bounds"
    for dist in (Normal(-3, 0.1), Uniform(0, 0)):
        with pytest.raises(ValueError, match=match):
            make_random_image((51, 51), model, 5,
                              params={name: dist},
                              model_shape=model_shape, rng=0)


def test_make_random_image_flat_sersic():
    """
    Test that an ellipticity of 1, which has no finite profile, raises
    an error.
    """
    match = "The values of 'ellip' must be within the bounds"
    with pytest.raises(ValueError, match=match):
        make_random_image(60, SersicSource(), 2, params={'ellip': 1},
                          border=5, rng=0)


def test_make_random_image_upper_bound():
    """
    Test that random values above an upper bound raise an error.
    """
    model = CircularGaussianPRF(fwhm=2.0)
    model.flux.bounds = (None, 10)
    match = "values of 'flux' must be within the bounds"
    with pytest.raises(ValueError, match=match):
        make_random_image((51, 51), model, 5,
                          params={'flux': Uniform(20, 30)},
                          rng=0)
    _, sources = make_random_image(
        (51, 51), model, 5, params={'flux': Uniform(5, 10)},
        rng=0)
    assert len(sources) == 5


def test_make_random_image_inputs():
    shape = (50, 50)
    match = 'model must be a Model instance'
    with pytest.raises(TypeError, match=match):
        make_random_image(shape, None, 2)

    match = 'model must be a 2D model'
    model = CircularGaussianPRF(fwhm=2.7)
    model.n_inputs = 3
    with pytest.raises(ValueError, match=match):
        make_random_image(shape, model, 2)

    match = 'model_shape must be specified if the model does not have'
    model = CircularGaussianPRF(fwhm=2.7)
    model.bounding_box = None
    with pytest.raises(ValueError, match=match):
        make_random_image(shape, model, 2)

    match = 'model has no parameter named x_0 or x_mean'
    model = Const2D()
    model.bounding_box = ((-5, 5), (-5, 5))
    with pytest.raises(ValueError, match=match):
        make_random_image(shape, model, 2)

    match = 'params must be a dict'
    model = CircularGaussianPRF(fwhm=2.7)
    with pytest.raises(TypeError, match=match):
        make_random_image(shape, model, 2,
                          params=[('flux', (1, 2))])
