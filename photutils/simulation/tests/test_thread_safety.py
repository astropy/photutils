# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests that the simulation tools are safe for concurrent use.

The functions are pure (they copy the input model, use only local random
generators, and hold no module-level mutable state), so concurrent calls
must produce results identical to serial calls and must not modify
shared inputs.
"""

import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from astropy.modeling.models import Moffat2D
from astropy.table import QTable
from numpy.testing import assert_equal

from photutils.simulation import (Uniform, make_gaussian_noise, make_image,
                                  make_sources)
from photutils.simulation._positions import make_random_xycoords

N_THREADS = 8
N_CALLS = 10


def _run_concurrently(task, *, n_threads=N_THREADS):
    """
    Run ``task`` in ``n_threads`` threads and return all results.

    A barrier maximizes the overlap of the concurrent calls.
    """
    barrier = threading.Barrier(n_threads)

    def worker():
        barrier.wait()
        return [task() for _ in range(N_CALLS)]

    with ThreadPoolExecutor(max_workers=n_threads) as executor:
        futures = [executor.submit(worker) for _ in range(n_threads)]
        return [result for future in futures for result in future.result()]


def test_concurrent_make_image():
    """
    Test that concurrent make_image calls sharing a single model
    instance and parameter table return results identical to a serial
    call and do not modify the shared model.
    """
    sources = QTable()
    sources['x_0'] = [25.0, 50.0, 75.0]
    sources['y_0'] = [30.0, 50.0, 70.0]
    sources['gamma'] = [1.7, 2.32, 5.8]
    sources['alpha'] = [2.9, 5.7, 4.6]
    model = Moffat2D(amplitude=1)
    model_params_orig = model.parameters.copy()
    shape = (100, 100)
    model_shape = (11, 11)
    expected = make_image(shape, model, sources,
                          model_shape=model_shape)

    def task():
        return make_image(shape, model, sources,
                          model_shape=model_shape)

    for result in _run_concurrently(task):
        assert_equal(result, expected)

    assert_equal(model.parameters, model_params_orig)


def test_concurrent_make_sources():
    """
    Test that concurrent seeded make_sources calls return results
    identical to a serial call.
    """
    kwargs = {'params': {'flux': Uniform(100, 500)},
              'min_separation': 3,
              'rng': 0}
    expected = make_sources(5, shape=(100, 100), **kwargs)

    def task():
        return make_sources(5, shape=(100, 100), **kwargs)

    for result in _run_concurrently(task):
        assert_equal(result['x'], expected['x'])
        assert_equal(result['y'], expected['y'])
        assert_equal(result['flux'], expected['flux'])


def test_concurrent_make_gaussian_noise():
    """
    Test that concurrent seeded make_gaussian_noise calls return results
    identical to a serial call.
    """
    shape = (100, 100)
    kwargs = {'mean': 0.0, 'sigma': 2.0, 'rng': 123}
    expected = make_gaussian_noise(shape, **kwargs)

    def task():
        return make_gaussian_noise(shape, **kwargs)

    for result in _run_concurrently(task):
        assert_equal(result, expected)


def test_concurrent_make_gaussian_noise_unseeded_streams():
    """
    Test that concurrent unseeded make_gaussian_noise calls use
    independent random streams (no shared global state).
    """
    shape = (10, 10)

    def task():
        return make_gaussian_noise(shape, sigma=2.0)

    results = _run_concurrently(task)
    stacked = np.array(results)
    # All results should be distinct (independent entropy per call)
    assert len(np.unique(stacked.sum(axis=(1, 2)))) == len(results)


def test_concurrent_make_random_xycoords():
    """
    Test that concurrent seeded make_random_xycoords calls return
    results identical to a serial call.
    """
    kwargs = {'min_separation': 2.0, 'rng': 7}
    expected = make_random_xycoords(100, (0, 500), (0, 300), **kwargs)

    def task():
        return make_random_xycoords(100, (0, 500), (0, 300), **kwargs)

    for result in _run_concurrently(task):
        assert_equal(result, expected)
