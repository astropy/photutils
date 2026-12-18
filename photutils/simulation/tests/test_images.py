# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the images module.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.modeling.models import Gaussian2D, Moffat2D, Sersic2D
from astropy.table import MaskedColumn, QTable, Table
from astropy.utils.exceptions import AstropyUserWarning
from astropy.utils.masked import Masked
from numpy.testing import assert_allclose, assert_equal

from photutils.psf import (CircularGaussianPRF, CircularGaussianPSF,
                           CircularGaussianSigmaPRF, ImagePSF, MoffatPRF)
from photutils.simulation import SersicSource, make_image
from photutils.simulation.images import _make_image


def test_make_image():
    """
    Test the basic functionality of make_image.
    """
    sources = QTable()
    sources['x_0'] = [50, 70, 90]
    sources['y_0'] = [50, 50, 50]
    sources['gamma'] = [1.7, 2.32, 5.8]
    sources['alpha'] = [2.9, 5.7, 4.6]
    model = Moffat2D(amplitude=1)
    shape = (300, 500)
    model_shape = (11, 11)
    image = make_image(shape, model, sources, model_shape=model_shape)
    assert image.shape == shape

    # The sources do not overlap, and each one peaks at its center
    assert_equal(image[50, [50, 70, 90]], 1.0)
    assert np.count_nonzero(image) == 3 * 11**2

    # Test variable model shape
    sources['model_shape'] = [9, 7, 11]
    image = make_image(shape, model, sources, model_shape=model_shape)
    assert image.shape == shape
    assert_equal(image[50, [50, 70, 90]], 1.0)
    assert np.count_nonzero(image) == 9**2 + 7**2 + 11**2

    # Test local backgrounds
    image_bkg = _make_image(shape, model, sources, model_shape=model_shape,
                            local_bkg=[1, 2, 3])
    assert image_bkg.shape == shape
    assert_allclose(image_bkg.sum() - image.sum(),
                    1 * 9**2 + 2 * 7**2 + 3 * 11**2)

    # Test scalar shape
    del sources['model_shape']
    image = make_image(300, model, sources, model_shape=model_shape)
    assert image.shape == (300, 300)


def test_make_image_variable_shape_pairs():
    """
    Test a model_shape column containing (ny, nx) pairs.
    """
    sources = QTable()
    sources['x_0'] = [50, 70, 90]
    sources['y_0'] = [50, 50, 50]
    sources['gamma'] = [1.7, 2.32, 5.8]
    sources['alpha'] = [2.9, 5.7, 4.6]
    sources['model_shape'] = np.array([[9, 7], [7, 9], [11, 11]])
    model = Moffat2D(amplitude=1)
    shape = (300, 500)
    image = make_image(shape, model, sources)
    assert image.shape == shape
    assert_equal(image[50, [50, 70, 90]], 1.0)
    assert np.count_nonzero(image) == 9 * 7 + 7 * 9 + 11 * 11
    assert np.count_nonzero(image[:, 50]) == 9
    assert np.count_nonzero(image[50, 45:56]) == 7


def test_make_image_variable_shape_invalid():
    """
    Test that invalid values in a model_shape column raise an error.
    """
    sources = QTable()
    sources['x_0'] = [50, 70]
    sources['y_0'] = [50, 50]
    sources['gamma'] = [1.7, 2.32]
    sources['alpha'] = [2.9, 5.7]
    model = Moffat2D(amplitude=1)
    shape = (300, 500)

    match = 'model_shape must be >= 1'
    for model_shapes in ([0, 11], [-5, 11]):
        sources['model_shape'] = model_shapes
        with pytest.raises(ValueError, match=match):
            make_image(shape, model, sources)

    match = 'model_shape must be an integer or a pair of integers'
    sources['model_shape'] = [np.nan, 11.0]
    with pytest.raises(TypeError, match=match):
        make_image(shape, model, sources)


def test_make_image_local_bkg_column_ignored():
    """
    Test that a local_bkg column, as in a table of PSF photometry
    results, is ignored like any other column that is not a model
    parameter.
    """
    model = CircularGaussianPSF(fwhm=2.0)
    for table_cls in (Table, QTable):
        sources = table_cls({'x_0': [10.0], 'y_0': [10.0], 'flux': [5.0]})
        expected = make_image((21, 21), model, sources, model_shape=5)
        sources['local_bkg'] = [2.0] * u.Jy
        image = make_image((21, 21), model, sources, model_shape=5)
        assert_equal(image, expected)
        image = make_image((21, 21), SersicSource(), sources,
                           psf_model=CircularGaussianPRF())
        assert image.sum() > 4.9


def test_make_image_nonfinite_local_bkg():
    """
    Test that a source with a nonfinite local background is rendered
    without a local background and that the value is left out of the
    mean where model_shape regions overlap.
    """
    sources = QTable()
    sources['x_0'] = [50.0, 56.0, 90.0]
    sources['y_0'] = [50.0, 50.0, 50.0]
    sources['gamma'] = [1.7, 2.32, 5.8]
    sources['alpha'] = [2.9, 5.7, 4.6]
    model = Moffat2D(amplitude=1)
    shape = (100, 150)
    model_shape = (11, 11)
    image0 = make_image(shape, model, sources, model_shape=model_shape)
    assert image0[50, 50] > 0
    assert image0[50, 90] > 0

    # The model_shape regions of the first two sources overlap
    image = _make_image(shape, model, sources, model_shape=model_shape,
                        local_bkg=[np.nan, 2.0, np.inf])
    expected = np.zeros(shape)
    expected[45:56, 51:62] = 2.0
    assert_allclose(image - image0, expected, atol=1e-12)


@pytest.mark.parametrize('unit', [None, u.Jy])
def test_make_image_local_bkg_overlap(unit):
    """
    Test that the local background where the model_shape regions of
    several sources overlap is the mean of their local backgrounds.
    """
    sources = QTable()
    sources['x_0'] = [20, 24, 60]
    sources['y_0'] = [20, 22, 20]
    sources['flux'] = [1.0, 2.0, 3.0]
    local_bkg = np.array([1.0, 3.0, 5.0])
    if unit is not None:
        sources['flux'] <<= unit
        local_bkg <<= unit
    model = CircularGaussianSigmaPRF(sigma=1.5)
    shape = (41, 81)
    model_shape = (9, 9)
    image_no_bkg = make_image(shape, model, sources,
                              model_shape=model_shape)
    image = _make_image(shape, model, sources, model_shape=model_shape,
                        local_bkg=local_bkg)

    expected = np.zeros(shape)
    expected[16:25, 16:25] = 1.0
    expected[18:27, 20:29] = 3.0
    expected[18:25, 20:25] = 2.0  # overlap of the first two sources
    expected[16:25, 56:65] = 5.0
    bkg = image - image_no_bkg
    if unit is not None:
        assert bkg.unit == unit
        bkg = bkg.value
    assert_allclose(bkg, expected, atol=1e-12)


def test_make_image_units():
    """
    Test that the model image is created with the correct units when the
    flux column has units.
    """
    unit = u.Jy
    sources = QTable()
    sources['x_0'] = [30, 50, 70.5]
    sources['y_0'] = [50, 50, 50.5]
    sources['flux'] = [1, 2, 3] * unit
    model = CircularGaussianSigmaPRF(sigma=1.5)
    shape = (300, 500)
    model_shape = (11, 11)
    image = make_image(shape, model, sources, model_shape=model_shape)
    assert image.shape == shape
    assert isinstance(image, u.Quantity)
    assert image.unit == unit
    assert model.flux == 1.0  # Default flux (unchanged)

    image = _make_image(shape, model, sources, model_shape=model_shape,
                        local_bkg=[0.1, 0.2, 0.3] * unit)
    assert image.shape == shape
    assert isinstance(image, u.Quantity)
    assert image.unit == unit

    match = 'The local_bkg values must have the same flux units'
    with pytest.raises(ValueError, match=match):
        _make_image(shape, model, sources, model_shape=model_shape,
                    local_bkg=[0.1, 0.2, 0.3])

    # Local backgrounds with units and an image without units
    sources['flux'] = [1, 2, 3]
    with pytest.raises(ValueError, match=match):
        _make_image(shape, model, sources, model_shape=model_shape,
                    local_bkg=[0.1, 0.2, 0.3] * unit)


def test_make_image_units_no_overlap():
    """
    Test that the model image is created with the correct units when
    there is no overlap between the model and the image.
    """
    unit = u.Jy
    sources = QTable()
    sources['x_0'] = [50, 70.5]
    sources['y_0'] = [50, 50.5]
    sources['flux'] = [2, 3] * unit
    model = CircularGaussianSigmaPRF(sigma=1.5)
    shape = (10, 12)
    image = make_image(shape, model, sources)
    assert image.shape == shape
    assert isinstance(image, u.Quantity)
    assert image.unit == unit
    assert model.flux == 1.0  # Default flux (unchanged)

    sources['flux'] = [2, 3]
    image = make_image(shape, model, sources)
    assert image.shape == shape
    assert not isinstance(image, u.Quantity)
    assert model.flux == 1.0  # Default flux (unchanged)


def test_make_image_units_no_sources_rendered():
    """
    Test that the output units do not depend on whether any sources
    are actually rendered.
    """
    unit = u.Jy
    model = CircularGaussianSigmaPRF(sigma=1.5)
    shape = (10, 12)

    # Zero-row table
    sources = QTable()
    sources['x_0'] = np.array([], dtype=float)
    sources['y_0'] = np.array([], dtype=float)
    sources['flux'] = np.array([], dtype=float) * unit
    image = make_image(shape, model, sources, model_shape=(5, 5))
    assert isinstance(image, u.Quantity)
    assert image.unit == unit
    assert np.all(image.value == 0)

    # All rows nonfinite
    sources = QTable()
    sources['x_0'] = [np.nan]
    sources['y_0'] = [5.0]
    sources['flux'] = [1.0] * unit
    image = make_image(shape, model, sources, model_shape=(5, 5))
    assert isinstance(image, u.Quantity)
    assert image.unit == unit
    assert np.all(image.value == 0)

    # Zero-row table without units
    sources = QTable()
    sources['x_0'] = np.array([], dtype=float)
    sources['y_0'] = np.array([], dtype=float)
    image = make_image(shape, model, sources, model_shape=(5, 5))
    assert not isinstance(image, u.Quantity)
    assert np.all(image == 0)


@pytest.mark.parametrize('unit', [None, u.Jy])
def test_make_image_units_no_warning(unit):
    """
    Test that finding the output units does not warn for a model that
    is invalid when its mapped parameters are set to 1.

    Sersic2D divides by zero if ``ellip`` is 1.
    """
    sources = QTable({'x_0': [10.0], 'y_0': [10.0], 'amplitude': [1.0],
                      'r_eff': [3.0], 'ellip': [0.5]})
    if unit is not None:
        sources['amplitude'] <<= unit
    image = make_image((21, 21), Sersic2D(), sources, model_shape=21)
    assert np.all(np.isfinite(image))
    assert getattr(image, 'unit', None) == unit


def test_make_image_no_overlap():
    """
    Test the model image when there is no overlap between the model and
    the image.
    """
    sources = QTable()
    sources['x_0'] = [50]
    sources['y_0'] = [50]
    sources['gamma'] = [1.7]
    sources['alpha'] = [2.9]
    model = Moffat2D(amplitude=1)
    shape = (10, 10)
    model_shape = (3, 3)
    data = make_image(shape, model, sources, model_shape=model_shape)
    assert data.shape == shape
    assert np.sum(data) == 0


@pytest.mark.parametrize('per_source', [False, True])
def test_make_image_edge_no_overlap(per_source):
    """
    Test that a source whose model box ends exactly at the lower edge of
    the image is skipped.

    Regression test for the array-valued ``model_shape`` being compared
    to a tuple in ``overlap_slices``.
    """
    sources = QTable()
    sources['x_0'] = [50.0, -16.0, 50.0]
    sources['y_0'] = [50.0, 50.0, -16.0]
    sources['flux'] = [100.0, 100.0, 100.0]
    model = CircularGaussianPSF(fwhm=2.0)
    shape = (100, 100)
    model_shape = (31, 31)

    ref_image = make_image(shape, model, sources[:1],
                           model_shape=model_shape)
    if per_source:
        sources['model_shape'] = [31, 31, 31]
        image = make_image(shape, model, sources)
    else:
        image = make_image(shape, model, sources,
                           model_shape=model_shape)
    assert_allclose(image, ref_image)


def _make_1d_model():
    """
    Make a model whose number of inputs is not 2.
    """
    model = Moffat2D()
    model.n_inputs = 1
    return model


@pytest.mark.parametrize(('shape', 'model', 'sources', 'kwargs', 'error',
                          'match'), [
    ((100, 100, 3), Moffat2D(), QTable(), {}, ValueError,
     'shape must have 1 or 2 elements'),
    ((-100, 100), Moffat2D(), QTable(), {}, ValueError, 'shape must be >= 1'),
    ((100, 100), None, QTable(), {}, TypeError,
     'model must be a Model instance'),
    ((100, 100), _make_1d_model(), QTable(), {}, ValueError,
     'model must be a 2D model'),
    ((100, 100), Moffat2D(), None, {}, TypeError,
     'sources must be an astropy Table'),
    ((100, 100), Moffat2D(), QTable(), {'x_name': 'invalid'}, ValueError,
     "x_name='invalid' is not a parameter of model, whose parameters"),
    ((100, 100), Moffat2D(), QTable(), {'y_name': 'invalid'}, ValueError,
     "y_name='invalid' is not a parameter of model, whose parameters"),
    ((100, 100), Moffat2D(), QTable(), {}, ValueError,
     "sources must have a column named 'x' or 'x_0'"),
    ((100, 100), Moffat2D(), QTable({'x_0': [50, 70, 90]}), {}, ValueError,
     "sources must have a column named 'y' or 'y_0'"),
    ((100, 100), Moffat2D(amplitude=1),
     QTable({'x_0': [50], 'y_0': [50], 'gamma': [1.7], 'alpha': [2.9]}), {},
     ValueError, 'model_shape must be specified if the model does not have'),
])
def test_make_image_inputs(shape, model, sources, kwargs, error, match):
    """
    Test that the appropriate exceptions are raised for invalid inputs.
    """
    with pytest.raises(error, match=match):
        make_image(shape, model, sources, **kwargs)


def test_make_image_model_units():
    """
    Test that a column without units for a model parameter that has
    units raises a clear error.
    """
    model = CircularGaussianPSF(flux=1.0 * u.Jy)
    sources = QTable({'x_0': [10.0], 'y_0': [10.0], 'flux': [100.0]})
    match = "sources column 'flux' must have units"
    with pytest.raises(ValueError, match=match):
        make_image((21, 21), model, sources, model_shape=11)

    sources['flux'] <<= u.mJy
    image = make_image((21, 21), model, sources, model_shape=11)
    assert image.unit == u.mJy

    # Units that cannot be converted raise an error, also with
    # column_map and if no source is rendered
    match = ("sources column 'flux' has units of m, which cannot be "
             r"converted to the units \(Jy\) of the 'flux' parameter")
    sources['flux'] = [100.0] * u.m
    with pytest.raises(ValueError, match=match):
        make_image((21, 21), model, sources, model_shape=11)
    with pytest.raises(ValueError, match=match):
        make_image((21, 21), model, sources[:0], model_shape=11)
    sources['flux_r'] = [100.0] * u.m
    match = "sources column 'flux_r' has units of m"
    with pytest.raises(ValueError, match=match):
        make_image((21, 21), model, sources, model_shape=11,
                   column_map={'flux': 'flux_r'})


@pytest.mark.parametrize('x_0', [[10.0], [np.nan], []])
def test_make_image_table_units(x_0):
    """
    Test that a column with units in a plain Table raises a clear
    error, also if no source is rendered.
    """
    sources = Table()
    sources['x_0'] = np.array(x_0)
    sources['y_0'] = np.full(len(x_0), 10.0)
    sources['amplitude'] = np.full(len(x_0), 100.0) * u.Jy
    match = 'sources must be a QTable'
    with pytest.raises(ValueError, match=match):
        make_image((21, 21), Moffat2D(), sources, model_shape=(11, 11))

    image = make_image((21, 21), Moffat2D(), QTable(sources),
                       model_shape=(11, 11))
    assert image.unit == u.Jy


@pytest.mark.parametrize('unit', [None, u.Jy])
def test_make_image_masked(unit):
    """
    Test that a source with a masked parameter is skipped and that a
    source with a masked local background is rendered without a local
    background.
    """
    def make_column(values, mask):
        if unit is None:
            return MaskedColumn(values, mask=mask)
        return Masked(values * unit, mask=mask)

    shape = (21, 41)
    model = CircularGaussianPSF(fwhm=2.0)
    sources = QTable({'x_0': [10.0, 30.0], 'y_0': [10.0, 10.0]})
    sources['flux'] = make_column([1.0, 5.0], [False, True])
    image = make_image(shape, model, sources, model_shape=5)
    expected = make_image(shape, model, sources[:1], model_shape=5)
    assert type(image) is type(expected)
    assert_equal(image, expected)

    sources['flux'] = make_column([1.0, 5.0], [False, False])
    image0 = make_image(shape, model, sources, model_shape=5)
    local_bkg = make_column([2.0, 3.0], [False, True])
    image = _make_image(shape, model, sources, model_shape=5,
                        local_bkg=local_bkg)
    expected = np.zeros(shape)
    expected[8:13, 8:13] = 2.0
    assert_allclose(u.Quantity(image - image0).value, expected, atol=1e-12)


@pytest.mark.parametrize('unit', [u.pix, u.dimensionless_unscaled])
@pytest.mark.parametrize('name', ['x_0', 'y_0'])
def test_make_image_position_units(name, unit):
    """
    Test that positions with units raise a clear error.
    """
    match = 'The source positions must not have units'
    sources = QTable({'x_0': [10.0], 'y_0': [10.0]})
    sources[name] <<= unit
    for table in (sources, Table(sources)):
        with pytest.raises(ValueError, match=match):
            make_image((21, 21), CircularGaussianPSF(), table,
                       model_shape=5)

    # The model position parameters also must not have units
    sources = QTable({'x_mean': [10.0], 'y_mean': [10.0]})
    model = Gaussian2D(1.0, 0 * u.pix, 0 * u.pix, 2 * u.pix, 2 * u.pix)
    with pytest.raises(ValueError, match=match):
        make_image((21, 21), model, sources, model_shape=5,
                   x_name='x_mean', y_name='y_mean')


def test_make_image_same_position_names():
    """
    Test that x_name and y_name must be different.
    """
    sources = QTable({'x_0': [10.0], 'y_0': [15.0]})
    match = 'x_name and y_name must be different'
    with pytest.raises(ValueError, match=match):
        make_image((21, 21), CircularGaussianPSF(), sources,
                   y_name='x_0')


def test_make_image_bbox():
    """
    Test that the model bounding box sets the size of each source.
    """
    model = CircularGaussianPSF(x_0=50, y_0=50, fwhm=10)
    sources = QTable({'x': [50, 70, 90], 'y': [50, 50, 50]})
    shape = (100, 151)
    image1 = make_image(shape, model, sources)
    model.bbox_factor = 2
    image2 = make_image(shape, model, sources)
    assert np.count_nonzero(image2) < np.count_nonzero(image1)


@pytest.mark.parametrize('origin', [None, (10, 10), (0, 0), (3, 18),
                                    (-15, 40)])
def test_make_image_offset_bbox(origin):
    """
    Test that sources are not truncated if the model bounding box is not
    centered on the source position.
    """
    yy, xx = np.mgrid[:21, :21]
    psf = CircularGaussianPSF(x_0=10, y_0=10, fwhm=3)(xx, yy)
    model = ImagePSF(psf, origin=origin)
    sources = QTable({'x_0': [60.0, 60.3], 'y_0': [60.0, 59.6],
                      'flux': [1.0, 2.0]})
    image = make_image((121, 121), model, sources)
    expected = make_image((121, 121), model, sources, model_shape=119)
    assert_allclose(image, expected, atol=1e-12)


def test_make_image_fixed_bbox():
    """
    Test that only the size of a bounding box that does not move with
    the source is used.
    """
    model = Gaussian2D(x_stddev=2, y_stddev=2)
    model.bounding_box = ((-3, 9), (-4, 9))
    sources = QTable({'x_mean': [5.0, 30.0], 'y_mean': [5.0, 30.0]})
    kwargs = {'x_name': 'x_mean', 'y_name': 'y_mean'}
    image = make_image((61, 61), model, sources, **kwargs)
    expected = make_image((61, 61), model, sources,
                          model_shape=(12, 13), **kwargs)
    assert_equal(image, expected)


def test_make_image_column_map():
    """
    Test the model image when using a parameter mapping to map the model
    parameter names to different column names in the input table.
    """
    sources = QTable()
    sources['x_0'] = [50, 70, 90]
    sources['y_0'] = [50, 50, 50]
    sources['gamma'] = [1.7, 2.32, 5.8]
    sources['alpha'] = [2.9, 5.7, 4.6]
    model = Moffat2D(amplitude=1)
    shape = (300, 500)
    model_shape = (11, 11)
    image = make_image(shape, model, sources, model_shape=model_shape)

    sources = QTable()
    sources['x_0'] = [50, 70, 90]
    sources['y_0'] = [50, 50, 50]
    sources['gamma2'] = [1.7, 2.32, 5.8]
    sources['alpha4'] = [2.9, 5.7, 4.6]
    column_map = {'gamma': 'gamma2', 'alpha': 'alpha4'}
    model = Moffat2D(amplitude=1)
    shape = (300, 500)
    model_shape = (11, 11)
    image2 = make_image(shape, model, sources, model_shape=model_shape,
                        column_map=column_map)
    assert_allclose(image, image2)


@pytest.mark.parametrize('column_map', [['flux'], 'flux'])
def test_make_image_column_map_type(column_map):
    """
    Test that column_map must be a dictionary.
    """
    sources = QTable({'x_0': [10.0], 'y_0': [10.0]})
    match = 'column_map must be a dict'
    with pytest.raises(TypeError, match=match):
        make_image((21, 21), Moffat2D(), sources, model_shape=11,
                   column_map=column_map)


def test_make_image_column_map_key():
    """
    Test that a column_map key that is not a model parameter name raises
    an error.
    """
    sources = QTable({'x_0': [10.0], 'y_0': [10.0], 'flux': [1.0]})
    match = 'key "invalid" not in model parameter names'
    with pytest.raises(ValueError, match=match):
        make_image((21, 21), Moffat2D(), sources, model_shape=11,
                   column_map={'invalid': 'flux'})


def test_make_image_nonfinite():
    """
    Test the model image when the input table contains nonfinite
    values.
    """
    sources = QTable()
    sources['x_0'] = [50, np.nan, 90, 100]
    sources['y_0'] = [50, 50, 50, 50]
    sources['gamma'] = [1.7, 2.32, 5.8, np.inf]
    sources['alpha'] = [2.9, 5.7, 4.6, 3.1]
    model = Moffat2D(amplitude=1)
    shape = (300, 500)
    model_shape = (11, 11)
    image = make_image(shape, model, sources, model_shape=model_shape)
    assert image.shape == shape
    assert image.sum() < 33
    assert image[50, 100] == 0

    # All invalid sources
    sources = QTable()
    sources['x_0'] = [50, np.nan, 90, 100]
    sources['y_0'] = [-np.inf, 50, 50, 50]
    sources['gamma'] = [1.7, 2.32, 5.8, np.inf]
    sources['alpha'] = [2.9, 5.7, np.nan, 3.1]
    model = Moffat2D(amplitude=1)
    shape = (300, 500)
    model_shape = (11, 11)
    image = make_image(shape, model, sources, model_shape=model_shape)
    assert image.shape == shape
    assert image.sum() == 0


def test_make_image_progress_bar():
    """
    Test the model image with progress_bar=True.
    """
    pytest.importorskip('tqdm')
    sources = QTable()
    sources['x_0'] = [50, 70, 90]
    sources['y_0'] = [50, 50, 50]
    sources['gamma'] = [1.7, 2.32, 5.8]
    sources['alpha'] = [2.9, 5.7, 4.6]
    model = Moffat2D(amplitude=1)
    shape = (300, 500)
    model_shape = (11, 11)
    image = make_image(shape, model, sources, model_shape=model_shape,
                       progress_bar=True)
    expected = make_image(shape, model, sources, model_shape=model_shape)
    assert_equal(image, expected)


@pytest.mark.filterwarnings('ignore:Invalid interval:RuntimeWarning')
@pytest.mark.parametrize(('model', 'name'), [(CircularGaussianPSF(), 'fwhm'),
                                             (MoffatPRF(), 'alpha')])
@pytest.mark.parametrize('width', [0.0, -0.01, -3.0])
def test_make_image_invalid_width(model, name, width):
    """
    Test that sources with a zero or negative width are skipped with a
    single AstropyUserWarning. The RuntimeWarning that astropy issues
    for a bounding box with a negative size is ignored.
    """
    sources = QTable({'x_0': [10.0, 20.0, 5.0], 'y_0': [10.0, 20.0, 5.0],
                      name: [2.0, width, width]})
    match = r'Skipped the sources in table rows \[1, 2\] \(2 in total\)'
    with pytest.warns(AstropyUserWarning, match=match) as record:
        image = make_image((31, 31), model, sources)
    assert len([item for item in record
                if item.category is AstropyUserWarning]) == 1
    assert image.sum() > 0
    assert_allclose(image, make_image((31, 31), model, sources[:1]))


@pytest.mark.filterwarnings('ignore:Invalid interval:RuntimeWarning')
def test_make_image_many_invalid_widths():
    """
    Test that the warning lists only the first 10 skipped rows.
    """
    sources = QTable({'x_0': np.full(12, 10.0), 'y_0': np.full(12, 10.0),
                      'fwhm': np.full(12, -1.0)})
    match = r'rows \[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, \.\.\.\] \(12 in total\)'
    with pytest.warns(AstropyUserWarning, match=match):
        make_image((21, 21), CircularGaussianPSF(), sources)


@pytest.mark.parametrize(('model', 'x_name', 'y_name'), [
    (CircularGaussianPRF(fwhm=3), 'x_0', 'y_0'),
    (Gaussian2D(), 'x_mean', 'y_mean')])
def test_make_image_position_columns(model, x_name, y_name):
    """
    Test that the positions can be in x and y columns or in columns with
    the names of the model parameters.
    """
    shape = (40, 50)
    x = [10.0, 30.4]
    y = [20.2, 15.0]
    expected = make_image(shape, model, QTable({x_name: x, y_name: y}),
                          model_shape=15)
    assert expected.sum() > 0
    image = make_image(shape, model, QTable({'x': x, 'y': y}),
                       model_shape=15)
    assert_equal(image, expected)
    image = make_image(shape, model, QTable({'x': x, y_name: y}),
                       model_shape=15)
    assert_equal(image, expected)

    # Both columns for a position are ambiguous
    sources = QTable({'x': x, 'y': y, x_name: y})
    match = f"sources has both 'x' and '{x_name}' columns"
    with pytest.raises(ValueError, match=match):
        make_image(shape, model, sources, model_shape=15)
    image = make_image(shape, model, sources, model_shape=15,
                       column_map={x_name: 'x'})
    assert_equal(image, expected)

    match = f"sources must have a column named 'y' or '{y_name}'"
    with pytest.raises(ValueError, match=match):
        make_image(shape, model, QTable({'x': x}), model_shape=15)


def test_make_image_position_column_units():
    """
    Test that x and y columns with units raise an error.
    """
    sources = QTable({'x': [10.0] * u.pix, 'y': [10.0]})
    match = "must not have units, but 'x' has a unit of 'pix'"
    with pytest.raises(ValueError, match=match):
        make_image((20, 20), CircularGaussianPRF(), sources)
