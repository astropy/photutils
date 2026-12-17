#!/usr/bin/env python3
# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Benchmarks for the photutils.simulation subpackage.

The benchmarks cover the scaling of ``make_image`` with the number of
sources, the scaling of ``make_sources`` with the number of sources, the
random-position generation with a minimum separation, the noise
functions, the WCS factories, and the example-image functions.

Run ``python benchmarks/bench_simulation.py --help`` to see the
available options.
"""

import argparse
from functools import partial

import numpy as np
from astropy.modeling.models import Gaussian2D
from bench_helpers import (add_memory_argument, print_environment,
                           set_memory_mode, time_best)

from photutils.simulation import (Uniform, apply_poisson_noise,
                                  make_gaussian_noise, make_gwcs, make_image,
                                  make_sources, make_wcs)
from photutils.simulation._positions import make_random_xycoords
from photutils.utils._optional_deps import HAS_GWCS

MODEL_SHAPE = (25, 25)


def make_source_params(shape, n_sources):
    """
    Return a table of random Gaussian2D source parameters.

    Parameters
    ----------
    shape : 2-tuple of int
        The shape of the target image.

    n_sources : int
        The number of sources to generate.

    Returns
    -------
    params : `~astropy.table.QTable`
        The table of model parameters.
    """
    return make_sources(
        n_sources, shape=shape,
        params={'amplitude': Uniform(50, 200),
                'x_stddev': Uniform(1, 3),
                'y_stddev': Uniform(1, 3),
                'theta': Uniform(0, np.pi)},
        min_separation=1, border=10, rng=0)


def run_image(shape, params, n_iter, **kwargs):
    """
    Render a model image repeatedly.

    Parameters
    ----------
    shape : 2-tuple of int
        The shape of the output image.

    params : `~astropy.table.QTable`
        The table of model parameters.

    n_iter : int
        The number of calls.

    **kwargs : dict, optional
        Additional keyword arguments passed to ``make_image``
        (e.g., ``column_map``).
    """
    model = Gaussian2D()
    for _ in range(n_iter):
        make_image(shape, model, params, model_shape=MODEL_SHAPE,
                   **kwargs)


def bench_image(*, size=500, n_sources_list=(100, 400, 1600),
                n_iter=3, repeats=3):
    """
    Benchmark make_image versus the number of sources.

    Parameters
    ----------
    size : int, optional
        The image size. The image is ``(size, size)``.

    n_sources_list : tuple of int, optional
        The numbers of sources to render.

    n_iter : int, optional
        The number of calls per timing. The per-call time is reported.

    repeats : int, optional
        The number of repeats for each timing (best time is kept).
    """
    shape = (size, size)
    print(f'\n== make_image ({size}x{size} image, '
          f'{MODEL_SHAPE[0]}x{MODEL_SHAPE[1]} model shape, '
          'per-call time) ==')
    print(f'{"n_sources":>12}{"time":>12}{"per-source":>14}')
    for n_sources in n_sources_list:
        params = make_source_params(shape, n_sources)
        bench = partial(run_image, shape, params, n_iter)
        t_call = time_best(bench, repeats=repeats) / n_iter
        t_src = t_call / len(params)
        print(f'{n_sources:>12}{f"{t_call * 1e3:.2f}ms":>12}'
              f'{f"{t_src * 1e6:.1f}us":>14}')


def run_model_params(shape, n_sources, min_separation, n_iter):
    """
    Generate a table of source parameters repeatedly.

    Parameters
    ----------
    shape : 2-tuple of int
        The shape of the target image.

    n_sources : int
        The number of sources to generate.

    min_separation : float
        The minimum separation between source centers.

    n_iter : int
        The number of calls.
    """
    for _ in range(n_iter):
        make_sources(n_sources, shape=shape,
                     params={'flux': Uniform(100, 500)},
                     min_separation=min_separation, rng=0)


def bench_model_params(*, size=500, n_sources_list=(100, 400, 1600),
                       n_iter=10, repeats=3):
    """
    Benchmark make_sources versus the number of sources.

    The timing includes the minimum-separation (KDTree) filtering of
    the random coordinates.

    Parameters
    ----------
    size : int, optional
        The image size. The image is ``(size, size)``.

    n_sources_list : tuple of int, optional
        The numbers of sources to generate.

    n_iter : int, optional
        The number of calls per timing. The per-call time is reported.

    repeats : int, optional
        The number of repeats for each timing (best time is kept).
    """
    shape = (size, size)
    print(f'\n== make_sources ({size}x{size} image, per-call '
          'time) ==')
    print(f'{"n_sources":>12}{"min_sep=1":>14}{"min_sep=5":>14}')
    for n_sources in n_sources_list:
        cells = ''
        for min_separation in (1, 5):
            bench = partial(run_model_params, shape, n_sources,
                            min_separation, n_iter)
            t_call = time_best(bench, repeats=repeats) / n_iter
            cells += f'{f"{t_call * 1e3:.2f}ms":>14}'
        print(f'{n_sources:>12}{cells}')


def run_noise(func, n_iter, **kwargs):
    """
    Call a noise function repeatedly.

    Parameters
    ----------
    func : callable
        The zero-argument noise function variant.

    n_iter : int
        The number of calls.

    **kwargs : dict, optional
        Keyword arguments passed to ``func``.
    """
    for _ in range(n_iter):
        func(**kwargs)


def bench_noise(*, size=1000, n_iter=10, repeats=3):
    """
    Benchmark the noise functions.

    Parameters
    ----------
    size : int, optional
        The image size. The image is ``(size, size)``.

    n_iter : int, optional
        The number of calls per timing. The per-call time is reported.

    repeats : int, optional
        The number of repeats for each timing (best time is kept).
    """
    shape = (size, size)
    data = np.full(shape, 100.0)
    variants = (
        ('make_gaussian_noise',
         partial(make_gaussian_noise, shape, sigma=2.0, rng=0)),
        ('make_gaussian_noise 2D sigma',
         partial(make_gaussian_noise, shape, sigma=np.full(shape, 2.0),
                 rng=0)),
        ('apply_poisson_noise',
         partial(apply_poisson_noise, data, rng=0)),
    )

    print(f'\n== noise functions ({size}x{size} image, per-call '
          'time) ==')
    print(f'{"variant":>30}{"time":>12}')
    for label, func in variants:
        bench = partial(run_noise, func, n_iter)
        t_call = time_best(bench, repeats=repeats) / n_iter
        print(f'{label:>30}{f"{t_call * 1e3:.2f}ms":>12}')


def bench_wcs(*, size=1000, n_iter=100, repeats=3):
    """
    Benchmark the WCS factory functions.

    The gWCS benchmark is skipped if the optional gwcs package is not
    installed.

    Parameters
    ----------
    size : int, optional
        The image size. The image is ``(size, size)``.

    n_iter : int, optional
        The number of calls per timing. The per-call time is reported.

    repeats : int, optional
        The number of repeats for each timing (best time is kept).
    """
    shape = (size, size)
    variants = [('make_wcs', partial(make_wcs, shape))]
    if HAS_GWCS:
        variants.append(('make_gwcs', partial(make_gwcs, shape)))

    print('\n== WCS factories (per-call time) ==')
    print(f'{"function":>12}{"time":>12}')
    for label, func in variants:
        bench = partial(run_noise, func, n_iter)
        t_call = time_best(bench, repeats=repeats) / n_iter
        print(f'{label:>12}{f"{t_call * 1e3:.3f}ms":>12}')
    if not HAS_GWCS:
        print('make_gwcs skipped (gwcs is not installed)')


def bench_random_coords(*, size=1000, n_coords_list=(1_000, 10_000),
                        min_separations=(0.0, 5.0), repeats=3):
    """
    Benchmark make_random_xycoords with and without a minimum
    separation.

    Parameters
    ----------
    size : int, optional
        The coordinate range. The coordinates span ``(0, size)`` in x
        and y.

    n_coords_list : tuple of int, optional
        The numbers of coordinates to generate.

    min_separations : tuple of float, optional
        The minimum separations to apply.

    repeats : int, optional
        The number of repeats for each timing (best time is kept).
    """
    print('\n== make_random_xycoords (per-call time) ==')
    header = f'{"n_coords":>12}'
    header += ''.join(f'{f"min_sep={ms:g}":>16}' for ms in min_separations)
    print(header)
    for n_coords in n_coords_list:
        cells = [f'{n_coords:>12}']
        for min_separation in min_separations:
            bench = partial(make_random_xycoords, n_coords, (0, size),
                            (0, size), min_separation=min_separation,
                            rng=0)
            t_call = time_best(bench, repeats=repeats)
            cells.append(f'{f"{t_call * 1e3:.2f}ms":>16}')
        print(''.join(cells))


def parse_int_list(text):
    """
    Parse a comma-separated list of positive integers.

    Parameters
    ----------
    text : str
        The comma-separated integers (e.g., ``'100,400,1600'``).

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


def main():
    """
    Run the photutils.simulation benchmarks.
    """
    parser = argparse.ArgumentParser(
        description='Benchmarks for the photutils.simulation subpackage.')
    parser.add_argument('--size', type=int, default=500,
                        help='image size for the model-image and '
                             'model-params benchmarks '
                             '(default: %(default)s)')
    parser.add_argument('--n-sources-list', type=parse_int_list,
                        default=[100, 400, 1600],
                        help='comma-separated numbers of sources for '
                             'the scaling benchmarks '
                             '(default: 100,400,1600)')
    parser.add_argument('--n-iter', type=int, default=3,
                        help='number of calls per timing '
                             '(default: %(default)s)')
    parser.add_argument('--repeats', type=int, default=3,
                        help='number of repeats per timing (the best '
                             'time is reported, default: %(default)s)')
    parser.add_argument('--which', default='all',
                        choices=['all', 'model-image', 'model-params',
                                 'random-coords', 'noise', 'wcs'],
                        help='which benchmark to run '
                             '(default: %(default)s)')
    add_memory_argument(parser)
    args = parser.parse_args()
    set_memory_mode(args.memory)

    print_environment()

    if args.which in ('all', 'model-image'):
        bench_image(size=args.size,
                    n_sources_list=args.n_sources_list,
                    n_iter=args.n_iter, repeats=args.repeats)
    if args.which in ('all', 'model-params'):
        bench_model_params(size=args.size,
                           n_sources_list=args.n_sources_list,
                           n_iter=args.n_iter * 3,
                           repeats=args.repeats)
    if args.which in ('all', 'random-coords'):
        bench_random_coords(repeats=args.repeats)
    if args.which in ('all', 'noise'):
        bench_noise(n_iter=args.n_iter * 3, repeats=args.repeats)
    if args.which in ('all', 'wcs'):
        bench_wcs(n_iter=args.n_iter * 30, repeats=args.repeats)


if __name__ == '__main__':
    main()
