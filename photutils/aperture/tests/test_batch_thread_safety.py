# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests that the aperture batch Cython drivers are free-threading
compatible and return identical results when run concurrently from
multiple threads.

This complements the low-level ``batch_aperture_sums`` concurrency tests
in ``test_batch_photometry_driver.py`` by covering the
``batch_aperture_gather`` gatherer, the higher-level `ApertureStats`
statistics pipeline (which drives the ``_batch_stats`` order/moment/
sigma-clip nogil kernels).
"""
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from astropy.stats import SigmaClip
from numpy.testing import assert_allclose, assert_array_equal

import photutils.aperture.stats as stats_mod
from photutils.aperture._batch_photometry import (SHAPE_CIRCLE,
                                                  SHAPE_CIRCULAR_ANNULUS,
                                                  SHAPE_ELLIPSE, SHAPE_PILL,
                                                  SHAPE_PILL_ANNULUS,
                                                  SHAPE_RECTANGLE)
from photutils.aperture._batch_stats import batch_aperture_gather
from photutils.aperture.circle import CircularAperture
from photutils.aperture.stats import ApertureStats
from photutils.simulation._example_images import make_100gaussians_image

N_THREADS = 8
N_CALLS_PER_THREAD = 4


def _gather_inputs():
    """
    Build deterministic data, mask, and source positions for the
    ``batch_aperture_gather`` tests.
    """
    rng = np.random.default_rng(42)
    data = rng.random((80, 80))
    mask = np.zeros((80, 80), dtype=np.uint8)
    mask[::7, ::5] = 1
    positions = np.array([[20.0, 25.0], [40.0, 40.0], [55.0, 30.0],
                          [10.0, 60.0], [70.0, 70.0], [35.0, 15.0]])
    return data, mask, positions


# Aperture shape specs for the gatherer: (shape_code, params, ext_x, ext_y).
_GATHER_SPECS = [
    (SHAPE_CIRCLE, [8.0], 8.0, 8.0),
    (SHAPE_CIRCULAR_ANNULUS, [5.0, 8.0], 8.0, 8.0),
    (SHAPE_ELLIPSE, [8.0, 5.0, 0.7], 8.0, 8.0),
    (SHAPE_RECTANGLE, [12.0, 7.0, 0.5], 7.0, 7.0),
    (SHAPE_PILL, [12.0, 5.0, 0.5], 8.0, 8.0),
    (SHAPE_PILL_ANNULUS, [8.0, 3.0, 7.0, 0.5], 8.0, 8.0),
]


def _assert_gather_equal(result, expected):
    """
    Assert two ``batch_aperture_gather`` results are equal.

    The packed ``values``/``local_x``/``local_y`` buffers are allocated
    with an upper-bound length (the sum of the bounding-box areas), so
    only the valid per-source region ``[starts[k]:starts[k] + counts[k]]``
    is meaningful. The trailing entries are uninitialized and must not
    be compared.
    """
    values, lx, ly, starts, counts, overlap, fcounts = result
    (e_values, e_lx, e_ly, e_starts, e_counts, e_overlap,
     e_fcounts) = expected
    assert_array_equal(starts, e_starts)
    assert_array_equal(counts, e_counts)
    assert_array_equal(overlap, e_overlap)
    assert_array_equal(fcounts, e_fcounts)
    for start, count in zip(starts, counts, strict=True):
        sl = slice(int(start), int(start) + int(count))
        assert_array_equal(values[sl], e_values[sl])
        assert_array_equal(lx[sl], e_lx[sl])
        assert_array_equal(ly[sl], e_ly[sl])


# Properties that exercise the ``_batch_stats`` order-statistic, moment,
# MAD, biweight, Gini, and mean/variance nogil kernels.
_STATS_PROPERTIES = ('mean', 'median', 'std', 'mad_std', 'biweight_location',
                     'biweight_midvariance', 'gini', 'min', 'max',
                     'sum', 'var', 'centroid')


class TestBatchApertureGather:
    """
    Tests for the batch_aperture_gather Cython driver.
    """

    def test_accepts_none_local_bkg(self):
        """
        Test that ``batch_aperture_gather`` accepts ``local_bkg=None`` and
        matches an all-zero local background.

        The per-pixel background subtraction is guarded by a ``has_bkg``
        check so that a `None` ``local_bkg`` is treated as no subtraction
        rather than dereferencing a NULL memoryview.
        """
        data, mask, positions = _gather_inputs()
        params = np.array([8.0], dtype=np.float64)
        zeros = np.zeros(positions.shape[0], dtype=np.float64)

        none_result = batch_aperture_gather(data, mask, positions,
                                            SHAPE_CIRCLE, params, 8.0, 8.0,
                                            0.0, 0.0, local_bkg=None)
        zero_result = batch_aperture_gather(data, mask, positions,
                                            SHAPE_CIRCLE, params, 8.0, 8.0,
                                            0.0, 0.0, local_bkg=zeros)

        _assert_gather_equal(none_result, zero_result)

    @pytest.mark.parametrize(('shape_code', 'params', 'ext_x', 'ext_y'),
                             _GATHER_SPECS)
    def test_threadsafe(self, shape_code, params, ext_x, ext_y):
        data, mask, positions = _gather_inputs()
        params = np.array(params, dtype=np.float64)
        local_bkg = np.linspace(0.0, 0.5, positions.shape[0])

        def fn():
            return batch_aperture_gather(data, mask, positions, shape_code,
                                         params, ext_x, ext_y, 0.0, 0.0,
                                         local_bkg=local_bkg)

        expected = fn()
        with ThreadPoolExecutor(max_workers=N_THREADS) as ex:
            futures = [ex.submit(fn)
                       for _ in range(N_THREADS * N_CALLS_PER_THREAD)]
            for future in futures:
                _assert_gather_equal(future.result(), expected)

    def test_mixed_concurrent(self):
        """
        Run every aperture shape through the gatherer concurrently.

        Mixing shapes within the thread pool surfaces interference between
        calls if any shared mutable state (e.g., a module-level scratch
        buffer) were introduced into the ``nogil`` gather loop.
        """
        data, mask, positions = _gather_inputs()
        local_bkg = np.linspace(0.0, 0.5, positions.shape[0])

        def task(spec):
            shape_code, params, ext_x, ext_y = spec
            params = np.array(params, dtype=np.float64)
            return batch_aperture_gather(data, mask, positions, shape_code,
                                         params, ext_x, ext_y, 0.0, 0.0,
                                         local_bkg=local_bkg)

        expected = {spec[0]: task(spec) for spec in _GATHER_SPECS}

        with ThreadPoolExecutor(max_workers=N_THREADS) as ex:
            futures = {ex.submit(task, spec): spec[0]
                       for spec in _GATHER_SPECS for _ in range(N_THREADS)}
            for fut, shape_code in futures.items():
                _assert_gather_equal(fut.result(), expected[shape_code])


class TestApertureStatsThreadSafety:
    """
    ApertureStats must give identical results when computed
    concurrently.
    """

    @pytest.mark.parametrize('use_sigma_clip', [False, True])
    def test_concurrent_stats(self, use_sigma_clip):
        """
        Test that `ApertureStats` releases the GIL and is thread-safe by
        running many concurrent calls that drive the ``_batch_stats`` nogil
        kernels and checking that they all give identical results.
        """
        data = make_100gaussians_image()
        error = np.sqrt(np.abs(data))
        positions = ((145.1, 168.3), (84.7, 224.1), (48.3, 200.3),
                     (200.0, 100.0))
        aperture = CircularAperture(positions, r=6.0)
        sigma_clip = (SigmaClip(sigma=3.0, maxiters=10) if use_sigma_clip
                      else None)

        def compute():
            stats = ApertureStats(data, aperture, error=error,
                                  sigma_clip=sigma_clip)
            return {name: np.asarray(getattr(stats, name))
                    for name in _STATS_PROPERTIES}

        expected = compute()
        with ThreadPoolExecutor(max_workers=N_THREADS) as ex:
            futures = [ex.submit(compute)
                       for _ in range(N_THREADS * N_CALLS_PER_THREAD)]
            for future in futures:
                result = future.result()
                for name in _STATS_PROPERTIES:
                    assert_allclose(result[name], expected[name],
                                    rtol=0, atol=0, equal_nan=True)

    def test_shared_instance(self):
        """
        Test that a single shared ApertureStats instance can be read
        concurrently.

        The instance is documented as immutable after construction,
        so concurrent readers racing to fill the cached-property
        caches (which fill without any locking) must all see
        identical values.
        """
        data = make_100gaussians_image()
        error = np.sqrt(np.abs(data))
        positions = ((145.1, 168.3), (84.7, 224.1), (48.3, 200.3),
                     (200.0, 100.0))
        aperture = CircularAperture(positions, r=6.0)
        stats = ApertureStats(data, aperture, error=error)

        def read():
            return {name: np.asarray(getattr(stats, name))
                    for name in (*_STATS_PROPERTIES, 'flags')}

        with ThreadPoolExecutor(max_workers=N_THREADS) as ex:
            futures = [ex.submit(read)
                       for _ in range(N_THREADS * N_CALLS_PER_THREAD)]
            results = [future.result() for future in futures]

        expected = read()
        for result in results:
            for name, values in result.items():
                assert_allclose(values, expected[name], rtol=0, atol=0,
                                equal_nan=True)

    @pytest.mark.parametrize('block_max_pixels', [None, 2000])
    def test_shared_instance_distinct_properties(self, monkeypatch,
                                                 block_max_pixels):
        """
        Test that threads reading different properties of one shared
        ApertureStats instance all see complete results.

        Each thread starts with a different property, so the threads
        fill the shared block-reduction cache concurrently, in both the
        single-block and the multiblock mode.
        """
        if block_max_pixels is not None:
            monkeypatch.setattr('photutils.aperture.stats._BLOCK_MAX_PIXELS',
                                block_max_pixels)
        rng = np.random.default_rng(0)
        data = rng.normal(10.0, 1.0, (300, 300))
        aperture = CircularAperture(rng.uniform(20, 280, (200, 2)), r=6.0)
        names = ('mean', 'std', 'min', 'median', 'mad_std',
                 'biweight_location', 'gini', 'moments_central',
                 'centroid', 'flags', 'center_aper_area')
        sigma_clip = SigmaClip(sigma=3.0, maxiters=10)

        for _ in range(5):
            stats = ApertureStats(data, aperture, sigma_clip=sigma_clip)
            expected = ApertureStats(data, aperture, sigma_clip=sigma_clip)
            barrier = threading.Barrier(len(names))

            def read(first, *, stats=stats, barrier=barrier):
                barrier.wait()
                return np.asarray(getattr(stats, first))

            with ThreadPoolExecutor(max_workers=len(names)) as ex:
                results = list(ex.map(read, names))
            for name, values in zip(names, results, strict=True):
                assert_array_equal(values, np.asarray(getattr(expected,
                                                              name)))

    @pytest.mark.parametrize('use_sigma_clip', [False, True])
    def test_shared_instance_all_properties(self, use_sigma_clip):
        """
        Regression test that threads reading every property of one
        shared ApertureStats instance never fail while another thread
        adds results to the shared block-reduction cache.

        Each thread reads all of the properties, starting from a
        different one, so that some threads look up the cache while
        others fill it. On a free-threaded build this raised
        "dictionary changed size during iteration".
        """
        rng = np.random.default_rng(0)
        data = rng.normal(10.0, 1.0, (150, 150))
        aperture = CircularAperture(rng.uniform(20, 130, (6, 2)), r=6.0)
        sigma_clip = SigmaClip(sigma=3.0) if use_sigma_clip else None
        names = (*_STATS_PROPERTIES, 'moments_central', 'flags',
                 'center_aper_area')

        expected_stats = ApertureStats(data, aperture, sigma_clip=sigma_clip)
        expected = {name: np.asarray(getattr(expected_stats, name))
                    for name in names}

        for _ in range(50):
            stats = ApertureStats(data, aperture, sigma_clip=sigma_clip)
            barrier = threading.Barrier(N_THREADS)

            def read(start, *, stats=stats, barrier=barrier):
                barrier.wait()
                order = names[start:] + names[:start]
                return {name: np.asarray(getattr(stats, name))
                        for name in order}

            with ThreadPoolExecutor(max_workers=N_THREADS) as ex:
                results = list(ex.map(read, range(N_THREADS)))
            for result in results:
                for name, values in result.items():
                    assert_array_equal(values, expected[name])

    @pytest.mark.parametrize('use_sigma_clip', [False, True])
    def test_shared_instance_index(self, use_sigma_clip):
        """
        Regression test that a shared ApertureStats instance can be
        indexed and sliced while other threads read its properties.

        Indexing collects the cached properties that were already
        calculated from the instance dict. On a free-threaded build
        this raised "dictionary changed size during iteration" when
        another thread added a cached property at the same time.
        """
        rng = np.random.default_rng(0)
        data = rng.normal(10.0, 1.0, (150, 150))
        aperture = CircularAperture(rng.uniform(20, 130, (6, 2)), r=6.0)
        sigma_clip = SigmaClip(sigma=3.0) if use_sigma_clip else None
        names = (*_STATS_PROPERTIES, 'moments_central', 'flags',
                 'center_aper_area')

        expected_stats = ApertureStats(data, aperture, sigma_clip=sigma_clip)
        expected = {name: np.asarray(getattr(expected_stats, name))
                    for name in names}

        for _ in range(50):
            stats = ApertureStats(data, aperture, sigma_clip=sigma_clip)
            barrier = threading.Barrier(N_THREADS)

            def read(start, *, stats=stats, barrier=barrier):
                barrier.wait()
                result = []
                for name in names[start:] + names[:start]:
                    _ = getattr(stats, name)
                    result.append((name, np.asarray(getattr(stats[1:4],
                                                            name))))
                return result

            with ThreadPoolExecutor(max_workers=N_THREADS) as ex:
                results = list(ex.map(read, range(N_THREADS)))
            for result in results:
                for name, values in result:
                    assert_array_equal(values, expected[name][1:4])

    @pytest.mark.parametrize('use_sigma_clip', [False, True])
    def test_shared_instance_copy(self, use_sigma_clip):
        """
        Regression test that a shared ApertureStats instance can be
        copied while other threads read its properties.

        A deep copy iterates the instance dict and the block-reduction
        cache. On a free-threaded build this raised "dictionary changed
        size during iteration" when another thread added a cached
        property or a cache entry at the same time.
        """
        rng = np.random.default_rng(0)
        data = rng.normal(10.0, 1.0, (150, 150))
        aperture = CircularAperture(rng.uniform(20, 130, (6, 2)), r=6.0)
        sigma_clip = SigmaClip(sigma=3.0) if use_sigma_clip else None
        names = (*_STATS_PROPERTIES, 'moments_central', 'flags',
                 'center_aper_area')

        expected_stats = ApertureStats(data, aperture, sigma_clip=sigma_clip)
        expected = {name: np.asarray(getattr(expected_stats, name))
                    for name in names}

        for _ in range(50):
            stats = ApertureStats(data, aperture, sigma_clip=sigma_clip)
            barrier = threading.Barrier(N_THREADS)

            def read(start, *, stats=stats, barrier=barrier):
                barrier.wait()
                result = []
                for name in names[start:] + names[:start]:
                    _ = getattr(stats, name)
                    result.append((name, np.asarray(getattr(stats.copy(),
                                                            name))))
                return result

            with ThreadPoolExecutor(max_workers=N_THREADS) as ex:
                results = list(ex.map(read, range(N_THREADS)))
            for result in results:
                for name, values in result:
                    assert_array_equal(values, expected[name])

    def test_no_cross_instance_serialization(self, monkeypatch):
        """
        Test that computing a cached property on one instance does not
        block the same property on a different instance in another
        thread.

        The astropy lazyproperty descriptor holds one lock per
        class attribute shared by all instances, which serialized
        the entire computation across instances and threads. The
        `functools.cached_property` descriptors used now have no lock,
        so instance B must complete while instance A is still blocked
        inside its getter. This test deadlocks instance B (until the
        timeout) if a class-level lock is ever reintroduced.
        """
        data = np.ones((50, 50))
        stats_a = ApertureStats(data, CircularAperture((25, 25), r=5.0))
        stats_b = ApertureStats(data, CircularAperture((30, 30), r=5.0))

        entered_a = threading.Event()
        release_a = threading.Event()
        real_gather = stats_mod.batch_aperture_gather

        def blocking_gather(data_arr, mask, positions, *args, **kwargs):
            # Block only instance A's gather. B's must run freely
            if positions[0, 0] == 25.0:
                entered_a.set()
                assert release_a.wait(timeout=30)
            return real_gather(data_arr, mask, positions, *args, **kwargs)

        monkeypatch.setattr(stats_mod, 'batch_aperture_gather',
                            blocking_gather)

        with ThreadPoolExecutor(max_workers=2) as ex:
            future_a = ex.submit(lambda: stats_a.median)
            assert entered_a.wait(timeout=30)

            # Instance A is now parked inside the median getter chain.
            # Instance B's median must complete while A is blocked.
            future_b = ex.submit(lambda: stats_b.median)
            result_b = future_b.result(timeout=30)
            assert not future_a.done()

            release_a.set()
            result_a = future_a.result(timeout=30)

        assert_allclose(result_a, result_b)
