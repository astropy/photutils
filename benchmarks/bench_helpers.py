# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Shared helper functions for the photutils benchmark scripts.
"""

import gc
import os
import platform
import sys
import textwrap
import time
import tracemalloc

import astropy
import numpy as np
import scipy

import photutils
from photutils.aperture import (CircularAnnulus, CircularAperture,
                                EllipticalAnnulus, EllipticalAperture,
                                PillAnnulus, PillAperture, PolygonAperture,
                                RectangularAnnulus, RectangularAperture)
from photutils.simulation import make_wcs
from photutils.utils._optional_deps import HAS_BOTTLENECK

# Whether time_best also reports the memory of each call (see
# set_memory_mode)
_options = {'memory': False}


def add_memory_argument(parser):
    """
    Add the ``--memory`` option to a benchmark argument parser.

    Pass the parsed value to `set_memory_mode`.

    Parameters
    ----------
    parser : `argparse.ArgumentParser`
        The argument parser of the benchmark script.
    """
    parser.add_argument('--memory', action='store_true',
                        help='also report the peak and retained memory '
                             'of each timed call, measured with '
                             'tracemalloc in one untimed call before '
                             'the timed repeats (the memory line is '
                             'printed before the timing row)')


def set_memory_mode(enabled):
    """
    Enable or disable the memory report of `time_best`.

    Parameters
    ----------
    enabled : bool
        Whether `time_best` reports the peak and retained memory of
        each call.
    """
    _options['memory'] = bool(enabled)


def print_memory(func):
    """
    Call ``func`` once under `tracemalloc` and print its peak and
    retained memory.

    The peak is the largest traced memory above the level at the start
    of the call. The retained memory is what remains allocated after
    the call returns and unreachable objects are collected, such as
    values cached on an object that outlives the call. Only
    allocations made through the Python allocator are traced, which
    includes NumPy arrays but not memory that extension code obtains
    from ``malloc`` directly.

    Parameters
    ----------
    func : callable
        The zero-argument callable to measure.
    """
    gc.collect()
    tracemalloc.start()
    try:
        start = tracemalloc.get_traced_memory()[0]
        func()
        peak = tracemalloc.get_traced_memory()[1]
        gc.collect()
        current = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()
    print(f'    memory: peak {(peak - start) / 1e6:.1f} MB, '
          f'retained {(current - start) / 1e6:.1f} MB')


def time_best(func, *, repeats=3):
    """
    Return the best wall-clock time of ``repeats`` calls to ``func``.

    When the memory mode is enabled (see `set_memory_mode`), ``func``
    is first called once more under `tracemalloc` and its peak and
    retained memory are printed (see `print_memory`). The timed
    repeats run without tracing, so the times are unaffected.

    Parameters
    ----------
    func : callable
        The zero-argument callable to time.

    repeats : int, optional
        The number of times to call ``func``.

    Returns
    -------
    result : float
        The best (minimum) wall-clock time in seconds.
    """
    if _options['memory']:
        print_memory(func)
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        func()
        best = min(best, time.perf_counter() - t0)
    return best


def make_image(shape, *, seed=0):
    """
    Return a Gaussian-noise image of the given shape.

    Parameters
    ----------
    shape : tuple of int
        The shape of the output image.

    seed : int, optional
        The random number generator seed.

    Returns
    -------
    result : 2D `~numpy.ndarray`
        The noise image.
    """
    rng = np.random.default_rng(seed)
    return rng.normal(100.0, 5.0, shape)


def print_environment():
    """
    Print information about the runtime environment.
    """
    gil = getattr(sys, '_is_gil_enabled', lambda: True)()
    print(f'python {platform.python_version()} (GIL enabled: {gil}), '
          f'{os.cpu_count()} CPUs')
    print(f'photutils {photutils.__version__}, numpy {np.__version__}, '
          f'scipy {scipy.__version__}, astropy {astropy.__version__}, '
          f'bottleneck: {HAS_BOTTLENECK}')
    print(f'photutils path: {os.path.dirname(photutils.__file__)}')


def print_guide(paragraphs):
    """
    Print the reading guide of a Monte Carlo validation table.

    The guide says what the table columns mean and which values are
    expected to differ from the ideal ones, so that a known effect is
    not mistaken for a bug.

    Parameters
    ----------
    paragraphs : list of str
        The paragraphs of the guide. Each one is wrapped to 79
        characters.
    """
    for paragraph in paragraphs:
        print(textwrap.fill(paragraph, width=79))


def parse_int_list(text):
    """
    Parse a comma-separated list of positive integers.

    Parameters
    ----------
    text : str
        The comma-separated integers (e.g., ``'250,500,1000'``).

    Returns
    -------
    result : list of int
        The parsed integers.
    """
    values = [int(item) for item in text.split(',')]
    if any(value < 1 for value in values):
        msg = 'values must be positive integers'
        raise ValueError(msg)
    return values


def parse_thread_counts(text):
    """
    Parse a comma-separated list of thread counts.

    Parameters
    ----------
    text : str
        The comma-separated thread counts (e.g., ``'1,2,4,8'``).

    Returns
    -------
    result : list of int
        The thread counts.
    """
    return parse_int_list(text)


def format_sweep_cells(times):
    """
    Format thread-sweep times, with speedups relative to the first
    time.

    Parameters
    ----------
    times : list of float
        The wall-clock times in seconds, one per thread count.

    Returns
    -------
    result : list of str
        The formatted cells (e.g., ``['0.3270s', '0.1700s (1.9x)']``).
    """
    cells = [f'{times[0]:.4f}s']
    cells.extend(f'{t:.4f}s ({times[0] / t:.1f}x)' for t in times[1:])
    return cells


def make_apertures(positions):
    """
    Return all of the pixel-based aperture types at the given
    positions, with roughly comparable sizes.

    Parameters
    ----------
    positions : 2D `~numpy.ndarray`
        The (x, y) aperture positions.

    Returns
    -------
    result : list of (str, aperture) tuples
        The aperture name and instance pairs.
    """
    theta = 0.5
    return [
        ('CircularAperture', CircularAperture(positions, r=8.0)),
        ('CircularAnnulus',
         CircularAnnulus(positions, r_in=5.0, r_out=10.0)),
        ('EllipticalAperture',
         EllipticalAperture(positions, a=10.0, b=6.0, theta=theta)),
        ('EllipticalAnnulus',
         EllipticalAnnulus(positions, a_in=6.0, a_out=12.0, b_out=8.0,
                           theta=theta)),
        ('RectangularAperture',
         RectangularAperture(positions, w=14.0, h=10.0, theta=theta)),
        ('RectangularAnnulus',
         RectangularAnnulus(positions, w_in=8.0, w_out=16.0, h_out=12.0,
                            theta=theta)),
        ('PillAperture',
         PillAperture(positions, length=14.0, width=10.0, theta=theta)),
        ('PillAnnulus',
         PillAnnulus(positions, length_in=14.0, length_out=20.0,
                     width_in=10.0, theta=theta)),
        ('PolygonAperture',
         PolygonAperture.from_regular_polygon(positions, n_vertices=6,
                                              radius=8.0)),
    ]


def make_aperture_inputs(size, n_sources, *, seed=0):
    """
    Return the data, error, wcs, and aperture positions used by the
    aperture benchmark scripts.

    Parameters
    ----------
    size : int
        The image size; the image is ``(size, size)``.

    n_sources : int
        The number of aperture positions.

    seed : int, optional
        The random number generator seed.

    Returns
    -------
    data, error : 2D `~numpy.ndarray`
        The image and its error array.

    wcs : `~astropy.wcs.WCS`
        A WCS for the image.

    positions : 2D `~numpy.ndarray`
        The (x, y) aperture positions.
    """
    data = make_image((size, size), seed=seed)
    error = np.sqrt(np.abs(data))
    wcs = make_wcs(data.shape)
    rng = np.random.default_rng(seed)
    margin = 20.0
    positions = np.column_stack(
        [rng.uniform(margin, size - margin, n_sources),
         rng.uniform(margin, size - margin, n_sources)])
    return data, error, wcs, positions
