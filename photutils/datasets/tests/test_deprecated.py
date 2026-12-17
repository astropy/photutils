# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the deprecation of the photutils.datasets functions.
"""

import warnings

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.modeling.models import Gaussian2D
from astropy.table import QTable
from numpy.testing import assert_allclose, assert_array_equal

import photutils.datasets
import photutils.simulation
from photutils.simulation._example_images import make_4gaussians_image
from photutils.utils._optional_deps import HAS_GWCS
from photutils.utils.exceptions import PhotutilsDeprecationWarning

# The warning itself is tested here, so it must not be an error.
pytestmark = pytest.mark.filterwarnings(
    'ignore:The .* function was deprecated in version 3.2')


def _make_params_table():
    return QTable({'x_mean': [10.0], 'y_mean': [10.0], 'amplitude': [1.0]})


def _make_model_image():
    return photutils.datasets.make_model_image(
        (20, 20), Gaussian2D(), _make_params_table(), x_name='x_mean',
        y_name='y_mean')


CALLS = {
    'make_model_params': lambda: photutils.datasets.make_model_params(
        (50, 50), 3, flux=(1, 10)),
    'make_random_models_table': lambda:
        photutils.datasets.make_random_models_table(
            3, {'x_mean': [0, 100]}),
    'params_table_to_models': lambda:
        photutils.datasets.params_table_to_models(
            _make_params_table(), Gaussian2D()),
    'make_model_image': _make_model_image,
    'make_noise_image': lambda: photutils.datasets.make_noise_image(
        (5, 5), mean=0, stddev=1),
    'apply_poisson_noise': lambda: photutils.datasets.apply_poisson_noise(
        np.ones((5, 5))),
    'make_wcs': lambda: photutils.datasets.make_wcs((10, 10)),
    'make_gwcs': lambda: photutils.datasets.make_gwcs((10, 10)),
    'make_4gaussians_image': photutils.datasets.make_4gaussians_image,
    'make_100gaussians_image': photutils.datasets.make_100gaussians_image,
}


# Deprecated functions whose replacement has a different name
ALTERNATIVES = {'make_noise_image': 'make_gaussian_noise',
                'make_model_image': 'make_image',
                'make_model_params': 'make_sources',
                'make_random_models_table': 'make_sources',
                'params_table_to_models': 'make_source_models',
                'make_4gaussians_image': 'make_image',
                'make_100gaussians_image': 'make_galaxy_image'}


@pytest.mark.parametrize('name', list(CALLS))
def test_deprecated_warns(name):
    if name == 'make_gwcs' and not HAS_GWCS:
        pytest.skip('gwcs is required')
    alternative = ALTERNATIVES.get(name, name)
    match = (rf'deprecated in version 3\.2.*'
             rf'photutils\.simulation\.{alternative}')
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        CALLS[name]()


def test_deprecated_same_results():
    old = photutils.datasets.make_4gaussians_image()
    new = make_4gaussians_image()
    assert_array_equal(old, new)

    old = photutils.datasets.make_noise_image((5, 5), mean=0, stddev=1,
                                              seed=0)
    new = photutils.simulation.make_gaussian_noise((5, 5), mean=0, sigma=1,
                                                   rng=0)
    assert_array_equal(old, new)

    old = photutils.datasets.make_model_params((50, 50), 5, flux=(1, 10),
                                               seed=0)
    new = photutils.simulation.make_sources(
        5, shape=(50, 50),
        params={'flux': photutils.simulation.Uniform(1, 10)},
        min_separation=1, rng=0)
    assert old.colnames == ['id', 'x_0', 'y_0', 'flux']
    assert new.colnames == ['id', 'x', 'y', 'flux']

    # The new sampling range is the old one shifted by half a pixel
    for name in ('x', 'y'):
        assert_allclose(new[name], old[f'{name}_0'] - 0.5, rtol=0, atol=1e-12)
    for name in ('id', 'flux'):
        assert_array_equal(old[name], new[name])

    # The deprecated function has a different reference position, a
    # position angle of 60 degrees, and a reference pixel that is half a
    # pixel below the image center
    old = photutils.datasets.make_wcs((10, 10))
    sky_center = SkyCoord(197.8925, -1.36555556, unit='deg')
    new = photutils.simulation.make_wcs((10, 10), sky_center=sky_center,
                                        position_angle=60 * u.deg)
    new.wcs.crpix -= 0.5
    assert old.to_header() == new.to_header()


def test_one_warning_per_call():
    # Set the filters here so the test does not depend on the pytest
    # configuration.
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        photutils.datasets.make_4gaussians_image()
    deprecations = [w for w in record
                    if issubclass(w.category, PhotutilsDeprecationWarning)]
    assert len(deprecations) == 1


def test_old_submodule_paths():
    # Importing from the old submodule path is part of this test.
    from photutils.datasets.images import make_model_image

    with pytest.warns(PhotutilsDeprecationWarning,
                      match='deprecated in version 3.2'):
        make_model_image((20, 20), Gaussian2D(), _make_params_table(),
                         x_name='x_mean', y_name='y_mean')
