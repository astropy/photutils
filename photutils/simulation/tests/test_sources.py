# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the sources module.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.modeling.models import Const2D, Gaussian2D, Moffat2D
from astropy.table import Column, MaskedColumn, QTable, Table
from astropy.utils.masked import Masked
from numpy.testing import assert_allclose, assert_equal
from scipy import stats
from scipy.spatial.distance import pdist

from photutils.psf import CircularGaussianPSF
from photutils.simulation import (LogNormal, LogUniform, Normal, PowerLaw,
                                  Uniform, make_galaxy_sources,
                                  make_source_models, make_sources)


def test_make_sources():
    """
    Test the basic functionality of ``make_sources``.
    """
    shape = (100, 100)
    n_sources = 10
    flux = (100, 1000)
    sources = make_sources(n_sources, shape=shape,
                           params={'flux': Uniform(*flux)},
                           rng=0)
    assert isinstance(sources, Table)
    assert len(sources) == 10
    cols = ('id', 'x', 'y', 'flux')
    for col in cols:
        assert col in sources.colnames
        # The image starts at a pixel coordinate of -0.5
        assert np.min(sources[col]) >= -0.5
    assert np.min(sources['flux']) >= flux[0]
    assert np.max(sources['flux']) <= flux[1]

    # Test extra parameters
    sigma = (1, 2)
    alpha = (0, 1)
    sources = make_sources(5, shape=(120, 100),
                           params={'flux': Uniform(*flux),
                                   'sigma': Uniform(*sigma),
                                   'alpha': Uniform(*alpha)},
                           min_separation=3, border=10, rng=0)
    cols = ('id', 'x', 'y', 'flux', 'sigma', 'alpha')
    for col in cols:
        assert col in sources.colnames
        assert np.min(sources[col]) >= 0
    assert np.min(sources['flux']) >= flux[0]
    assert np.max(sources['flux']) <= flux[1]
    assert np.min(sources['sigma']) >= sigma[0]
    assert np.max(sources['sigma']) <= sigma[1]
    assert np.min(sources['alpha']) >= alpha[0]
    assert np.max(sources['alpha']) <= alpha[1]

    match = 'n_sources must be a nonnegative integer'
    with pytest.raises(ValueError, match=match):
        make_sources(-1, shape=shape,
                     params={'flux': Uniform(1, 2)})
    match = 'n_sources must be an integer'
    with pytest.raises(TypeError, match=match):
        make_sources(2.0, shape=shape,
                     params={'flux': Uniform(1, 2)})


@pytest.mark.parametrize('value', [
    (1, 2), 'a', True, None, 5 * u.Jy, [1, 2] * u.Jy,
    Column([1, 2], unit='Jy'), np.ma.masked])
def test_make_sources_invalid_params(value):
    """
    Test that a params value must be a number, an array, or a
    distribution.

    In particular, a range cannot be given as a tuple, even if it has
    the same length as the number of sources.
    """
    match = (r"params\['alpha'\] must be a number or a list or array of "
             r'numbers without units, or a distribution with a sample or rvs '
             r'method, e\.g\., Uniform\(lower, upper\)')
    with pytest.raises(TypeError, match=match):
        make_sources(2, shape=(50, 50), params={'flux': Uniform(1, 2),
                                                'alpha': value})


@pytest.mark.parametrize('value', [['a', 'b'], [True, False], [1j, 2j]])
def test_make_sources_array_not_real(value):
    match = r"params\['alpha'\] must be an array of real numbers"
    with pytest.raises(TypeError, match=match):
        make_sources(2, params={'alpha': value})


@pytest.mark.parametrize('value', [
    [3, 1, 2], np.array([3.0, 1.0, 2.0]), np.array([3, 1, 2], dtype='>f4'),
    Column([3, 1, 2])])
def test_make_sources_array(value):
    """
    Test that an array gives each source its own value and does not use
    any random numbers.
    """
    sources = make_sources(3, shape=(50, 50),
                           params={'known': value, 'flux': Uniform(1, 2)},
                           rng=0)
    assert sources.colnames == ['id', 'x', 'y', 'known', 'flux']
    assert sources['known'].dtype == float
    assert_equal(sources['known'], [3, 1, 2])
    expected = make_sources(3, shape=(50, 50), params={'flux': Uniform(1, 2)},
                            rng=0)
    for name in expected.colnames:
        assert_equal(sources[name], expected[name])

    # The table has a copy of the input
    sources['known'] += 1
    assert_equal(value, [3, 1, 2])


def test_make_sources_array_empty():
    """
    Test an empty array for zero sources.
    """
    sources = make_sources(0, params={'flux': []})
    assert len(sources) == 0
    assert sources.colnames == ['id', 'flux']


def test_make_sources_array_with_sample_method():
    """
    Test that an array-like object is not used as a distribution if it
    has a ``sample`` method, as a pandas Series does.
    """
    class Series:
        def __array__(self, dtype=None, copy=None):
            return np.array([3.0, 1.0], dtype=dtype)

        def sample(self):
            raise AssertionError

    sources = make_sources(2, params={'flux': Series()})
    assert_equal(sources['flux'], [3, 1])


@pytest.mark.parametrize('value', [[1, 2], [1], [[1, 2, 3]], np.ones((3, 1))])
def test_make_sources_array_shape(value):
    """
    Test that an array must have one value for each source.
    """
    match = (r"params\['flux'\] must be a 1D array with one value for each of "
             r'the 3 sources, but it has shape .* For a uniform range, use '
             r'Uniform\(lower, upper\)')
    with pytest.raises(ValueError, match=match):
        make_sources(3, params={'flux': value})


@pytest.mark.parametrize('value', [np.nan, np.inf])
def test_make_sources_array_nonfinite(value):
    match = r"params\['flux'\] must contain only finite values"
    with pytest.raises(ValueError, match=match):
        make_sources(2, params={'flux': [1.0, value]})


@pytest.mark.parametrize('convert', [np.ma.array, Masked, MaskedColumn])
def test_make_sources_array_masked(convert):
    match = r"params\['flux'\] must not be a masked array"
    with pytest.raises(TypeError, match=match):
        make_sources(2, params={'flux': convert([1.0, 2.0])})


def test_make_galaxy_sources_flux_array():
    """
    Test that the galaxy fluxes can be an array.
    """
    sources = make_galaxy_sources(3, flux=[10, 20, 30], rng=0)
    assert_equal(sources['flux'], [10, 20, 30])
    match = 'The galaxy fluxes must be positive'
    with pytest.raises(ValueError, match=match):
        make_galaxy_sources(2, flux=[10, -1])


@pytest.mark.parametrize('value', [np.nan, np.inf])
def test_make_sources_nonfinite_constant(value):
    match = r"params\['flux'\] must be a finite number"
    with pytest.raises(ValueError, match=match):
        make_sources(5, params={'flux': value})


@pytest.mark.parametrize('value', [1000, 2.5, np.float32(0.5)])
def test_make_sources_constant(value):
    """
    Test that a number gives every source the same value and does not
    use any random numbers.
    """
    sources = make_sources(4, shape=(50, 50),
                           params={'const': value, 'flux': Uniform(1, 2)},
                           rng=0)
    assert sources.colnames == ['id', 'x', 'y', 'const', 'flux']
    assert sources['const'].dtype == float
    assert_equal(sources['const'], np.full(4, value))
    expected = make_sources(4, shape=(50, 50), params={'flux': Uniform(1, 2)},
                            rng=0)
    assert_equal(sources['flux'], expected['flux'])


def test_make_sources_meta():
    """
    Test that the output table contains version metadata.
    """
    sources = make_sources(2, shape=(50, 50), rng=0)
    assert 'date' in sources.meta
    assert 'version' in sources.meta


def test_make_sources_default_seed():
    """
    Test that the sources are different in every call without a seed.
    """
    params1 = make_sources(5, shape=(50, 50))
    params2 = make_sources(5, shape=(50, 50))
    assert not np.array_equal(params1['x'], params2['x'])


def test_make_sources_default_min_separation():
    """
    Test that the positions are the unfiltered random draws by default.
    """
    sources = make_sources(500, shape=(50, 50), rng=0)
    rng = np.random.default_rng(0)
    assert_equal(sources['x'], rng.uniform(-0.5, 49.5, 500))
    assert_equal(sources['y'], rng.uniform(-0.5, 49.5, 500))


def test_make_sources_nsources():
    """
    Test that an error is raised if n_sources do not fit in the image.
    """
    match = 'Unable to place 100 sources with a min_separation of 50 pixels'
    for density in (None, Gaussian2D(1, 250, 100, 20, 20)):
        with pytest.raises(ValueError, match=match):
            make_sources(100, shape=(200, 500), density=density,
                         min_separation=50, rng=0)


def test_make_sources_crowded_density():
    """
    Test that a dense cluster has all of its sources, kept apart.
    """
    sources = make_sources(300, shape=(200, 200),
                           density=Gaussian2D(1, 100, 100, 10, 10),
                           min_separation=3, rng=0)
    assert len(sources) == 300
    assert pdist(np.column_stack((sources['x'], sources['y']))).min() > 3


def test_make_sources_border():
    """
    Test case when the border size is too large for the given shape.
    """
    shape = (10, 10)
    n_sources = 10
    flux = (100, 1000)
    match = 'border is too large for the given shape'
    with pytest.raises(ValueError, match=match):
        make_sources(n_sources, shape=shape,
                     params={'flux': Uniform(*flux)},
                     border=20)


@pytest.mark.parametrize('params',
                         [[('flux', Uniform(1, 2))], 'flux'])
def test_make_sources_params_type(params):
    """
    Test that params must be a dictionary.
    """
    match = 'params must be a dict'
    with pytest.raises(TypeError, match=match):
        make_sources(2, shape=(10, 10),
                     params=params)


@pytest.mark.parametrize('dist', [LogUniform(10, 1e4),
                                  PowerLaw(10, 1e4, index=-2.5),
                                  Normal(3.0, 0.5, lower=2.0),
                                  LogNormal(2.0, 0.3),
                                  stats.Normal(mu=3.0, sigma=0.5),
                                  stats.loguniform(10, 1e4)])
def test_make_sources_distributions(dist):
    """
    Test the photutils distributions, the scipy.stats distributions with
    a sample method, and the frozen scipy.stats distributions with an
    rvs method as params values.
    """
    sources = make_sources(20, shape=(100, 100),
                           params={'flux': dist}, rng=3)
    rng = _rng_after_positions((100, 100), 20, 3)
    if hasattr(dist, 'sample'):
        expected = dist.sample(shape=20, rng=rng)
    else:
        expected = dist.rvs(size=20, random_state=rng)
    assert_equal(sources['flux'], expected)


def _rng_after_positions(shape, n_sources, seed):
    """
    Return a generator in the state that make_sources leaves it in
    after drawing the source positions.
    """
    rng = np.random.default_rng(seed)
    sources = make_sources(n_sources, shape=shape, rng=rng)
    assert len(sources) == n_sources
    return rng


def test_make_sources_bad_distribution():
    """
    Test that a distribution that does not return n_sources finite
    values raises an error.
    """
    class BadShape:
        def sample(self, *, shape=(), rng=None):  # noqa: ARG002
            return np.ones(shape[0] + 1)

    class NotFinite:
        def sample(self, *, shape=(), rng=None):  # noqa: ARG002
            return np.full(shape, np.nan)

    match = r"params\['flux'\] must return 5 finite values"
    for dist in (BadShape(), NotFinite()):
        with pytest.raises(ValueError, match=match):
            make_sources(5, shape=(50, 50),
                         params={'flux': dist})

    match = r"params\['flux'\] must return 1 finite value$"
    with pytest.raises(ValueError, match=match):
        make_sources(1, params={'flux': NotFinite()})


def test_make_sources_no_shape():
    """
    Test that no positions are made without shape.
    """
    params = {'flux': Uniform(100, 500),
              'x_fwhm': LogUniform(1, 5)}
    sources = make_sources(7, params=params,
                           rng=0)
    assert sources.colnames == ['id', 'flux', 'x_fwhm']
    assert_equal(sources['id'], np.arange(1, 8))

    # The draws are the same as drawing from one seeded generator
    rng = np.random.default_rng(0)
    assert_equal(sources['flux'],
                 Uniform(100, 500).sample(shape=7, rng=rng))
    assert_equal(sources['x_fwhm'],
                 LogUniform(1, 5).sample(shape=7, rng=rng))

    # Only an ID column without params
    sources = make_sources(3, rng=0)
    assert sources.colnames == ['id']
    assert len(make_sources(0, rng=0)) == 0

    # The position names are not reserved without shape
    sources = make_sources(4, params={
        'x': Uniform(0, 10), 'y': Uniform(0, 10)}, rng=0)
    assert sources.colnames == ['id', 'x', 'y']

    # The position keywords are ignored without shape
    sources = make_sources(4, border=1000, min_separation=1e6, rng=0)
    assert len(sources) == 4

    match = "params cannot contain 'id'"
    with pytest.raises(ValueError, match=match):
        make_sources(4, params={'id': Uniform(0, 1)})


def test_make_sources_shape_positions_first():
    """
    Test that with shape the positions come first and the parameters
    are drawn after them from the same generator.
    """
    sources = make_sources(5, shape=(50, 60),
                           params={'flux': Uniform(1, 2)},
                           rng=0)
    assert sources.colnames == ['id', 'x', 'y', 'flux']
    positions = make_sources(5, shape=(50, 60), rng=0)
    assert_equal(sources['x'], positions['x'])
    assert_equal(sources['y'], positions['y'])


def test_make_sources_reserved_names():
    """
    Test that params cannot replace the ID or position columns.
    """
    for name in ('id', 'x', 'y'):
        match = f"params cannot contain '{name}'"
        with pytest.raises(ValueError, match=match):
            make_sources(5, shape=(100, 100),
                         params={name: Uniform(1, 2)})


def test_make_sources_density():
    """
    Test positions drawn from a two-dimensional density.
    """
    density = Gaussian2D(1, 60, 40, 10, 8, theta=0.5)
    kwargs = {'shape': (100, 120),
              'params': {'flux': Uniform(1, 2)},
              'density': density, 'min_separation': 2, 'rng': 0}
    sources = make_sources(100, **kwargs)
    assert sources.colnames == ['id', 'x', 'y', 'flux']
    assert len(sources) == 100
    xycoords = np.column_stack((sources['x'], sources['y']))
    assert pdist(xycoords).min() >= 2
    assert_allclose(np.mean(xycoords, axis=0), [60, 40], atol=2.5)

    params2 = make_sources(100, **kwargs)
    for name in sources.colnames:
        assert_equal(sources[name], params2[name])


@pytest.mark.parametrize('scale', [1.0, 1e-300, 1e300, 1.0 * u.Jy])
def test_make_sources_density_types(scale):
    """
    Test that a model, a function, and an array of the same density give
    the same positions, whatever the scale and units of the density.
    """
    shape = (50, 60)
    model = Moffat2D(1, 20, 30, 8, 2)

    def func(x, y):
        return scale * (1 + ((x - 20)**2 + (y - 30)**2) / 64)**-2

    yy, xx = np.mgrid[:50, :60]
    expected = make_sources(200, shape=shape, density=model, rng=0)
    for density in (func, func(xx, yy)):
        sources = make_sources(200, shape=shape, density=density, rng=0)
        assert_allclose(sources['x'], expected['x'], rtol=1e-12)
        assert_allclose(sources['y'], expected['y'], rtol=1e-12)


def test_make_sources_density_float_coordinates():
    """
    Test that a density function is evaluated with float coordinates, so
    that negative and large powers do not fail.
    """
    def inverse_square(x, y):
        return ((x - 25)**2 + (y - 20)**2 + 1)**-1

    def steep(x, y):
        return (x + y)**20

    for density in (inverse_square, steep):
        sources = make_sources(50, shape=(40, 50), density=density, rng=0)
        assert len(sources) == 50


def test_make_sources_density_plummer():
    """
    Test that a Moffat2D density with alpha=2 is a Plummer profile, half
    of whose sources are within the core radius.
    """
    sources = make_sources(20000, shape=401,
                           density=Moffat2D(1, 200, 200, 10, 2), rng=0)
    radius = np.hypot(sources['x'] - 200, sources['y'] - 200)
    assert_allclose(np.median(radius), 10, rtol=0.03)


def test_make_sources_density_counts():
    """
    Test that the number of sources per pixel follows the density, that
    the positions are uniform within the pixels, and that no source is
    placed in a pixel with zero density.
    """
    density = np.array([[0, 1, 2], [3, 0, 4]])
    n_sources = 20000
    sources = make_sources(n_sources, shape=(2, 3), density=density,
                           rng=0)
    assert len(sources) == n_sources
    x, y = sources['x'], sources['y']
    counts = np.zeros((2, 3))
    np.add.at(counts, (np.round(y).astype(int), np.round(x).astype(int)), 1)
    assert_equal(counts[density == 0], 0)
    expected = density / density.sum() * n_sources
    good = density > 0
    assert stats.chisquare(counts[good], expected[good]).pvalue > 1e-3
    for values in (x, y):
        offset = values - np.round(values) + 0.5
        assert stats.kstest(offset, 'uniform').pvalue > 1e-3


def test_make_sources_density_border():
    """
    Test that the positions are outside of the border.
    """
    sources = make_sources(500, shape=(20, 30),
                           density=Gaussian2D(1, 0, 0, 20, 20),
                           border=(2, 3), rng=0)
    assert len(sources) == 500
    assert np.min(sources['x']) >= 2.5
    assert np.max(sources['x']) < 26.5
    assert np.min(sources['y']) >= 1.5
    assert np.max(sources['y']) < 17.5


def test_make_sources_density_draw_order():
    """
    Test that the parameters are drawn after the positions from the same
    generator.
    """
    kwargs = {'shape': (50, 60), 'density': Gaussian2D(1, 30, 30, 5, 5)}
    sources = make_sources(20, params={'flux': Uniform(1, 2)},
                           rng=0, **kwargs)
    rng = np.random.default_rng(0)
    positions = make_sources(20, rng=rng, **kwargs)
    assert_equal(sources['x'], positions['x'])
    assert_equal(sources['flux'], Uniform(1, 2).sample(shape=20, rng=rng))


def test_make_source_models():
    """
    Test the basic functionality of ``make_source_models``.
    """
    tbl = QTable()
    tbl['x_0'] = [1, 2, 3]
    tbl['y_0'] = [4, 5, 6]
    tbl['flux'] = [100, 200, 300]
    tbl['name'] = ['a', 'b', 'c']
    model = CircularGaussianPSF()
    models = make_source_models(model, tbl)

    assert len(models) == 3
    for i, model in enumerate(models):
        assert model.x_0 == tbl['x_0'][i]
        assert model.y_0 == tbl['y_0'][i]
        assert model.flux == tbl['flux'][i]
        assert model.name == tbl['name'][i]

    tbl = QTable()
    tbl['invalid1'] = [1, 2, 3]
    tbl['invalid2'] = [4, 5, 6]
    match = 'No matching model parameter names found in sources'
    with pytest.raises(ValueError, match=match):
        make_source_models(model, tbl)

    match = 'model must be a Model instance'
    with pytest.raises(TypeError, match=match):
        make_source_models(None, tbl)


@pytest.mark.parametrize('sources', [None, [1, 2], {'flux': [1, 2]}])
def test_make_source_models_table_type(sources):
    """
    Test that sources must be a table.
    """
    match = 'sources must be an astropy Table'
    with pytest.raises(TypeError, match=match):
        make_source_models(CircularGaussianPSF(), sources)


def test_make_source_models_masked():
    """
    Test that masked parameter values raise an error.
    """
    model = CircularGaussianPSF()
    tbl = Table({'flux': MaskedColumn([1.0, 2.0], mask=[False, True]),
                 'other': MaskedColumn([1.0, 2.0], mask=[False, True])})
    match = "sources column 'flux' has masked values"
    for sources in (tbl, QTable(tbl)):
        with pytest.raises(ValueError, match=match):
            make_source_models(model, sources)
    tbl['flux'].unit = 'Jy'
    with pytest.raises(ValueError, match=match):
        make_source_models(model, QTable(tbl))

    # Masked values in other columns are ignored
    tbl['flux'] = [1.0, 2.0]
    assert len(make_source_models(model, tbl)) == 2


def test_make_source_models_flux_name():
    """
    Test that a 'flux' column is used for the parameter named by the
    ``flux_name`` attribute of the model.
    """
    model = Moffat2D()
    model.flux_name = 'amplitude'
    tbl = QTable({'flux': [10.0, 20.0]})
    models = make_source_models(model, tbl)
    assert [item.amplitude.value for item in models] == [10.0, 20.0]

    # A column with the name of the parameter takes precedence
    tbl['amplitude'] = [1.0, 2.0]
    models = make_source_models(model, tbl)
    assert [item.amplitude.value for item in models] == [1.0, 2.0]

    # The 'flux' column is validated
    tbl = Table({'flux': MaskedColumn([1.0, 2.0], mask=[False, True])})
    match = "sources column 'flux' has masked values"
    with pytest.raises(ValueError, match=match):
        make_source_models(model, tbl)


def test_make_source_models_units():
    """
    Test columns with and without units.
    """
    tbl = Table({'flux': [1.0, 2.0] * u.Jy})
    match = 'sources must be a QTable when its columns have units'
    with pytest.raises(ValueError, match=match):
        make_source_models(CircularGaussianPSF(), tbl)
    models = make_source_models(CircularGaussianPSF(), QTable(tbl))
    assert models[1].flux.quantity == 2.0 * u.Jy

    match = "sources column 'flux' must have units"
    with pytest.raises(ValueError, match=match):
        make_source_models(CircularGaussianPSF(flux=1.0 * u.Jy),
                           QTable({'flux': [1.0, 2.0]}))

    # Convertible units are kept, and other units raise an error
    model = CircularGaussianPSF(flux=1.0 * u.Jy)
    models = make_source_models(model,
                                QTable({'flux': [1.0, 2.0] * u.mJy}))
    assert models[1].flux.quantity == 2.0 * u.mJy
    match = ("sources column 'flux' has units of m, which cannot be "
             r"converted to the units \(Jy\) of the 'flux' parameter")
    with pytest.raises(ValueError, match=match):
        make_source_models(model, QTable({'flux': [1.0, 2.0] * u.m}))

    # The 'flux' column used for the flux_name parameter is also checked
    model = Moffat2D(amplitude=1.0 * u.Jy)
    model.flux_name = 'amplitude'
    match = "sources column 'flux' has units of m"
    with pytest.raises(ValueError, match=match):
        make_source_models(model, QTable({'flux': [1.0, 2.0] * u.m}))


@pytest.mark.parametrize(('model', 'x_name', 'y_name'), [
    (CircularGaussianPSF(), 'x_0', 'y_0'), (Gaussian2D(), 'x_mean', 'y_mean')])
def test_make_source_models_positions(model, x_name, y_name):
    """
    Test that the x and y columns set the model positions.
    """
    sources = make_sources(3, shape=(50, 60), rng=0)
    models = make_source_models(model, sources)
    assert_equal([getattr(m, x_name).value for m in models], sources['x'])
    assert_equal([getattr(m, y_name).value for m in models], sources['y'])

    models = make_source_models(model, QTable({x_name: [3.0], 'y': [4.0]}))
    assert getattr(models[0], x_name) == 3
    assert getattr(models[0], y_name) == 4

    # The table can have only one of the positions
    models = make_source_models(model, QTable({'y': [4.0]}))
    assert getattr(models[0], x_name) == 0
    assert getattr(models[0], y_name) == 4

    sources[x_name] = 1.0
    match = f"sources has both 'x' and '{x_name}' columns"
    with pytest.raises(ValueError, match=match):
        make_source_models(model, sources)


def test_make_source_models_position_names():
    """
    Test models whose position parameters have other names.
    """
    model = Gaussian2D() * Const2D(1.0)
    sources = QTable({'x': [1.0], 'y': [2.0], 'amplitude_0': [3.0]})
    match = 'model has no parameter named x_0 or x_mean'
    with pytest.raises(ValueError, match=match):
        make_source_models(model, sources)

    models = make_source_models(model, sources, x_name='x_mean_0',
                                y_name='y_mean_0')
    assert models[0].x_mean_0 == 1
    assert models[0].y_mean_0 == 2
    assert models[0].amplitude_0 == 3

    # The position names are not needed without position columns
    models = make_source_models(model, sources['amplitude_0',])
    assert models[0].amplitude_0 == 3


def test_make_source_models_column_map():
    """
    Test that column_map maps model parameters to columns with other
    names, as for make_image.
    """
    model = CircularGaussianPSF()
    sources = QTable({'x_fit': [1.0, 2.0], 'y_fit': [3.0, 4.0],
                      'flux_fit': [5.0, 6.0], 'flux': [7.0, 8.0]})
    column_map = {'x_0': 'x_fit', 'y_0': 'y_fit', 'flux': 'flux_fit'}
    models = make_source_models(model, sources, column_map=column_map)
    assert [item.x_0.value for item in models] == [1.0, 2.0]
    assert [item.y_0.value for item in models] == [3.0, 4.0]
    assert [item.flux.value for item in models] == [5.0, 6.0]

    # The input mapping is not modified
    assert column_map == {'x_0': 'x_fit', 'y_0': 'y_fit',
                          'flux': 'flux_fit'}

    # It selects one of two columns for the same position
    sources = QTable({'x': [1.0], 'x_0': [2.0]})
    match = "sources has both 'x' and 'x_0' columns"
    with pytest.raises(ValueError, match=match):
        make_source_models(model, sources)
    for colname, value in (('x', 1.0), ('x_0', 2.0)):
        models = make_source_models(model, sources,
                                    column_map={'x_0': colname})
        assert models[0].x_0 == value


def test_make_source_models_column_map_invalid():
    """
    Test that invalid column_map inputs and mapped columns raise an
    error.
    """
    model = CircularGaussianPSF()
    sources = Table({'other': MaskedColumn([1.0, 2.0], mask=[False, True]),
                     'length': [1.0, 2.0] * u.m})

    match = 'column_map must be a dict'
    with pytest.raises(TypeError, match=match):
        make_source_models(model, sources, column_map=['flux'])
    match = 'key "invalid" not in model parameter names'
    with pytest.raises(ValueError, match=match):
        make_source_models(model, sources, column_map={'invalid': 'other'})
    match = 'value "invalid" not in sources column names'
    with pytest.raises(ValueError, match=match):
        make_source_models(model, sources, column_map={'flux': 'invalid'})
    match = "sources column 'other' has masked values"
    with pytest.raises(ValueError, match=match):
        make_source_models(model, sources, column_map={'flux': 'other'})
    match = 'sources must be a QTable when its columns have units'
    with pytest.raises(ValueError, match=match):
        make_source_models(model, sources, column_map={'flux': 'length'})
