# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the distributions module.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_equal
from scipy import stats

from photutils.simulation import (LogNormal, LogUniform, Normal, PowerLaw,
                                  Uniform)

N_SAMPLES = 20_000

# Each case is a distribution and the equivalent scipy.stats
# cumulative distribution function
KS_CASES = [
    (Uniform(-2.0, 5.0), stats.uniform(-2.0, 7.0).cdf),
    (LogUniform(10.0, 1e5), stats.loguniform(10.0, 1e5).cdf),
    (PowerLaw(10.0, 1e5, index=-2.5),
     stats.truncpareto(1.5, 1e4, scale=10.0).cdf),
    (PowerLaw(1.0, 10.0, index=0.0), stats.uniform(1.0, 9.0).cdf),
    (PowerLaw(1.0, 10.0, index=-1.0), stats.loguniform(1.0, 10.0).cdf),
    (Normal(3.0, 0.5), stats.norm(3.0, 0.5).cdf),
    (Normal(3.0, 0.5, lower=2.0, upper=3.5),
     stats.truncnorm(-2.0, 1.0, loc=3.0, scale=0.5).cdf),
    (LogNormal(2.0, 0.13), stats.lognorm(0.13 * np.log(10), scale=2.0).cdf),
]


@pytest.mark.parametrize(('dist', 'cdf'), KS_CASES)
def test_distribution_matches_scipy(dist, cdf):
    """
    Test each distribution against the equivalent scipy.stats
    distribution with a Kolmogorov-Smirnov test.
    """
    values = dist.sample(shape=N_SAMPLES, rng=0)
    assert values.shape == (N_SAMPLES,)
    assert np.all(np.isfinite(values))
    assert stats.kstest(values, cdf).pvalue > 0.01


@pytest.mark.parametrize('dist', [case[0] for case in KS_CASES])
def test_sample_seed_and_shape(dist):
    """
    Test that the same seed or generator gives the same values and that
    the shape keyword sets the output shape.
    """
    values1 = dist.sample(shape=10, rng=123)
    values2 = dist.sample(shape=10, rng=np.random.default_rng(123))
    assert_equal(values1, values2)

    assert np.shape(dist.sample(rng=0)) == ()
    assert dist.sample(shape=(2, 3), rng=0).shape == (2, 3)
    assert dist.sample(shape=0, rng=0).shape == (0,)


@pytest.mark.parametrize('dist', [case[0] for case in KS_CASES])
def test_sample_keyword_only(dist):
    """
    Test that the shape and rng arguments are keyword-only.
    """
    with pytest.raises(TypeError, match='positional argument'):
        dist.sample(10, 0)
    with pytest.raises(TypeError, match='positional argument'):
        dist.sample(10)


@pytest.mark.parametrize('dist', [case[0] for case in KS_CASES])
def test_sample_uses_generator(dist):
    """
    Test that the input generator is advanced instead of copied, so
    that successive draws from one generator differ.
    """
    rng = np.random.default_rng(0)
    values1 = dist.sample(shape=5, rng=rng)
    values2 = dist.sample(shape=5, rng=rng)
    assert not np.array_equal(values1, values2)


def test_bounds():
    """
    Test that the values are within the bounds.
    """
    values = Uniform(1.0, 2.0).sample(shape=N_SAMPLES, rng=0)
    assert np.all((values >= 1.0) & (values < 2.0))
    values = LogUniform(1.0, 2.0).sample(shape=N_SAMPLES, rng=0)
    assert np.all((values >= 1.0) & (values <= 2.0))
    values = PowerLaw(1.0, 2.0, index=3.0).sample(shape=N_SAMPLES, rng=0)
    assert np.all((values >= 1.0) & (values <= 2.0))
    values = Normal(0.0, 1.0, lower=-0.5).sample(shape=N_SAMPLES, rng=0)
    assert np.all(values >= -0.5)
    values = Normal(0.0, 1.0, upper=0.5).sample(shape=N_SAMPLES, rng=0)
    assert np.all(values <= 0.5)


@pytest.mark.parametrize('value', [3.0, 7.0, 10.0, 100.0])
def test_equal_bounds(value):
    """
    Test that equal bounds give exactly the bound.
    """
    for dist in (Uniform(value, value), LogUniform(value, value),
                 PowerLaw(value, value, index=-1.0),
                 PowerLaw(value, value, index=2.0)):
        assert_equal(dist.sample(shape=5, rng=0), value)


@pytest.mark.parametrize('index', [-500.0, -50.0, 50.0, 200.0, 1e6])
def test_power_law_steep(index):
    """
    Test that steep power laws do not overflow and that their values are
    within the bounds.
    """
    values = PowerLaw(10.0, 1e5, index=index).sample(shape=N_SAMPLES,
                                                     rng=0)
    assert np.all((values >= 10.0) & (values <= 1e5))

    # Far from the other bound, the logarithm of the values relative to
    # the nearest bound is exponentially distributed
    bound = 10.0 if index < 0 else 1e5
    assert_allclose(np.mean(np.abs(np.log(values / bound))),
                    1.0 / abs(index + 1.0), rtol=0.03)


@pytest.mark.parametrize('offset', [1e-8, 1e-12, 1e-15, -1e-12])
def test_power_law_index_near_minus_one(offset):
    """
    Test that the values are continuous at an index of -1.
    """
    values1 = PowerLaw(10.0, 1e5, index=-1.0 + offset).sample(shape=100,
                                                              rng=0)
    values2 = PowerLaw(10.0, 1e5, index=-1.0).sample(shape=100, rng=0)
    assert_allclose(values1, values2, rtol=20 * abs(offset) + 1e-13)


@pytest.mark.parametrize('dist', [Uniform(3.0, 3.0), LogUniform(3.0, 3.0),
                                  PowerLaw(3.0, 3.0, index=-2.0),
                                  Normal(3.0, 0.0), LogNormal(3.0, 0.0),
                                  Normal(3.0, 0.0, lower=2.0, upper=4.0)])
def test_constant(dist):
    """
    Test that equal bounds or a zero width give a constant value.
    """
    assert_allclose(dist.sample(shape=5, rng=0), 3.0, rtol=1e-15)


@pytest.mark.parametrize(('lower', 'upper'), [(1e-300, 1e-295),
                                              (1e200, 1e205)])
def test_power_law_scale(lower, upper):
    """
    Test that very small or large bounds do not overflow.
    """
    values = PowerLaw(lower, upper, index=-2.5).sample(shape=100, rng=0)
    assert np.all((values >= lower) & (values <= upper))


def test_scipy_interchangeable():
    """
    Test that the sample signature matches that of the scipy.stats
    distributions.
    """
    rng1 = np.random.default_rng(0)
    rng2 = np.random.default_rng(0)
    values1 = Uniform(2.0, 5.0).sample(shape=5, rng=rng1)
    values2 = stats.Uniform(a=2.0, b=5.0).sample(shape=5, rng=rng2)
    assert_allclose(values1, values2, rtol=1e-15)


def test_repr_str():
    assert repr(Uniform(1, 2)) == 'Uniform(lower=1.0, upper=2.0)'
    assert repr(LogUniform(1, 2)) == 'LogUniform(lower=1.0, upper=2.0)'
    assert (repr(PowerLaw(1, 2, index=-2.5))
            == 'PowerLaw(lower=1.0, upper=2.0, index=-2.5)')
    assert (repr(Normal(1, 2, lower=0))
            == 'Normal(mean=1.0, sigma=2.0, lower=0.0, upper=None)')
    assert repr(LogNormal(1, 2)) == 'LogNormal(median=1.0, sigma_dex=2.0)'
    assert str(Uniform(1, 2)) == ('<photutils.simulation.Uniform>\n'
                                  'lower: 1.0\nupper: 2.0')
    assert str(LogUniform(1, 2)) == ('<photutils.simulation.LogUniform>\n'
                                     'lower: 1.0\nupper: 2.0')
    assert (str(PowerLaw(1, 2, index=-2.5))
            == ('<photutils.simulation.PowerLaw>\n'
                'lower: 1.0\nupper: 2.0\nindex: -2.5'))
    assert (str(Normal(1, 2, lower=0))
            == ('<photutils.simulation.Normal>\n'
                'mean: 1.0\nsigma: 2.0\nlower: 0.0\nupper: None'))
    assert str(LogNormal(1, 2)) == ('<photutils.simulation.LogNormal>\n'
                                    'median: 1.0\nsigma_dex: 2.0')


@pytest.mark.parametrize('cls', [Uniform, LogUniform])
def test_bounds_inputs(cls):
    match = 'lower must not be larger than upper'
    with pytest.raises(ValueError, match=match):
        cls(2.0, 1.0)
    match = 'lower must be a real number'
    with pytest.raises(TypeError, match=match):
        cls('1', 2.0)
    with pytest.raises(TypeError, match=match):
        cls(lower=True, upper=2.0)
    match = 'upper must be a'
    with pytest.raises(ValueError, match=match):
        cls(1.0, np.inf)


def test_inputs():
    match = 'lower must be a finite positive number'
    for value in (0.0, -1.0):
        with pytest.raises(ValueError, match=match):
            LogUniform(value, 2.0)
        with pytest.raises(ValueError, match=match):
            PowerLaw(value, 2.0, index=-2.0)

    match = 'index must be a finite number'
    with pytest.raises(ValueError, match=match):
        PowerLaw(1.0, 2.0, index=np.nan)

    match = 'sigma must be a finite nonnegative number'
    with pytest.raises(ValueError, match=match):
        Normal(0.0, -1.0)
    match = 'lower must be smaller than upper'
    with pytest.raises(ValueError, match=match):
        Normal(0.0, 1.0, lower=1.0, upper=1.0)
    match = 'mean must be within the bounds if sigma is zero'
    with pytest.raises(ValueError, match=match):
        Normal(0.0, 0.0, lower=1.0)
    match = 'mean must be a real number'
    with pytest.raises(TypeError, match=match):
        Normal(None, 1.0)

    match = 'median must be a finite positive number'
    with pytest.raises(ValueError, match=match):
        LogNormal(0.0, 0.3)
    match = 'sigma_dex must be a finite nonnegative number'
    with pytest.raises(ValueError, match=match):
        LogNormal(1.0, -0.3)
