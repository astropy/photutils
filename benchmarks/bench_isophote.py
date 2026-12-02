#!/usr/bin/env python3
# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Benchmarks for the photutils.isophote subpackage.

The benchmarks cover full isophote fitting with Ellipse.fit_image
on a nearly noiseless image, on a noisy image, on a contaminated
image with masking and sigma clipping, and on a large image, forced
measurements with Ellipse.measure_isophotes, elliptical sample
extraction with EllipseSample.extract for each integration mode,
model-image reconstruction with IsophoteList.make_model_image, and
the scaling of the private build_ellipse_model_c Cython kernel with
image size.

Run ``python benchmarks/bench_isophote.py --help`` to see the
available options.
"""

import argparse
import warnings
from functools import partial

import astropy.units as u
import numpy as np
from astropy.stats import SigmaClip
from bench_helpers import (add_memory_argument, print_environment,
                           set_memory_mode, time_best)

from photutils.isophote import Ellipse, EllipseGeometry, EllipseSample
from photutils.isophote._ellipse_model import build_ellipse_model_c
from photutils.isophote.tests.helpers import make_test_image

FIT_MODES = ('bilinear', 'nearest_neighbor', 'mean', 'median')

EXTRACT_MODES = ('bilinear', 'nearest_neighbor', 'mean', 'median')

# Geometry of the reference isophote in the simulated galaxy image
X0 = Y0 = 256.0
SMA_START = 20.0
ELLIPTICITY = 0.2
ORIENTATION = 0.0 * u.rad

# Shape and noise of the galaxy in the noisy images. The shape differs
# from the initial ellipse above, so the fits must correct it, as in
# typical use.
NOISY_ELLIPTICITY = 0.3
NOISY_PA = 0.6  # radians
NOISE = 1.0

SIGMA_CLIP = SigmaClip(sigma=3.0, maxiters=3)


def make_galaxy_image(*, seed=0):
    """
    Return the simulated galaxy image used by the benchmarks.

    The image is nearly noiseless.

    Parameters
    ----------
    seed : int, optional
        The random number generator seed.

    Returns
    -------
    result : 2D `~numpy.ndarray`
        The simulated galaxy image.
    """
    return make_test_image(seed=seed)


def make_noisy_galaxy_image(*, size=512, i0=100.0, seed=0):
    """
    Return a simulated galaxy image with Gaussian noise.

    The galaxy is centered in the image, and its size scales with the
    image size.

    Parameters
    ----------
    size : int, optional
        The image size. The image is ``(size, size)``.

    i0 : float, optional
        The galaxy surface brightness at its effective radius.

    seed : int, optional
        The random number generator seed.

    Returns
    -------
    result : 2D `~numpy.ndarray`
        The simulated galaxy image.
    """
    return make_test_image(nx=size, ny=size, sma=40.0 * size / 512,
                           i0=i0, noise=NOISE, eps=NOISY_ELLIPTICITY,
                           pa=NOISY_PA, seed=seed)


def make_contaminated_image(*, seed=0):
    """
    Return a noisy galaxy image with a star, a companion, and hot pixels.

    Parameters
    ----------
    seed : int, optional
        The random number generator seed.

    Returns
    -------
    data : 2D `~numpy.ndarray`
        The contaminated galaxy image.

    mask : 2D bool `~numpy.ndarray`
        The mask that covers the companion galaxy.
    """
    data = make_noisy_galaxy_image(seed=seed)
    yy, xx = np.mgrid[0:data.shape[0], 0:data.shape[1]]
    star_r2 = (xx - 300.0)**2 + (yy - 270.0)**2
    companion_r2 = (xx - 170.0)**2 + (yy - 330.0)**2
    data += 500.0 * np.exp(-star_r2 / 8.0)
    data += 30.0 * np.exp(-companion_r2 / 200.0)
    rng = np.random.default_rng(seed)
    hot_y, hot_x = rng.integers(0, data.shape[0], size=(2, 300))
    data[hot_y, hot_x] += 200.0
    mask = companion_r2 < 25.0**2
    return data, mask


def run_fit_image(data, *, integration_mode='bilinear', max_sma=200.0,
                  x_center=X0, y_center=Y0, sma_start=SMA_START,
                  sigma_clip=None):
    """
    Run a full isophote fit on the data.

    RuntimeWarnings from degenerate inner and outer isophotes (e.g.,
    zero gradients) are routine during fitting and are suppressed.

    Parameters
    ----------
    data : 2D `~numpy.ndarray`
        The galaxy image.

    integration_mode : str, optional
        The integration mode.

    max_sma : float or `None`, optional
        The maximum semimajor axis length. If `None`, the fit
        continues to the edge of the galaxy or the image.

    x_center, y_center : float, optional
        The center of the initial ellipse.

    sma_start : float, optional
        The semimajor axis length of the initial ellipse.

    sigma_clip : `~astropy.stats.SigmaClip` or `None`, optional
        The sigma clipping applied to the sampled values.

    Returns
    -------
    result : `~photutils.isophote.IsophoteList`
        The fitted isophotes.
    """
    geometry = EllipseGeometry(x_center, y_center, sma_start, ELLIPTICITY,
                               ORIENTATION)
    ellipse = Ellipse(data, geometry=geometry)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return ellipse.fit_image(integration_mode=integration_mode,
                                 max_sma=max_sma, sigma_clip=sigma_clip)


def print_fit_header(label):
    """
    Print the column header of a fit benchmark table.

    Parameters
    ----------
    label : str
        The label of the first column.
    """
    print(f'{label:>18}{"time":>12}{"isophotes":>12}{"iterations":>12}')


def time_fit(label, bench):
    """
    Time a fit once and print its table row.

    Parameters
    ----------
    label : str
        The row label.

    bench : callable
        The function that runs the fit and returns an
        `~photutils.isophote.IsophoteList`.
    """
    t_run = time_best(bench, repeats=1)
    isolist = bench()
    print(f'{label:>18}{f"{t_run:.3f}s":>12}{len(isolist):>12}'
          f'{int(np.sum(isolist.n_iter)):>12}')


def bench_fit_image(*, max_sma=200.0, seed=0):
    """
    Benchmark Ellipse.fit_image for each integration mode.

    Each fit is timed once (a full fit takes seconds and its runtime
    is stable).

    Parameters
    ----------
    max_sma : float, optional
        The maximum semimajor axis length.

    seed : int, optional
        The random number generator seed.
    """
    data = make_galaxy_image(seed=seed)
    print(f'\n== Ellipse.fit_image ({data.shape[1]}x{data.shape[0]} '
          f'image, max_sma={max_sma:g}) ==')
    print(f'{"mode":>18}{"time":>12}{"isophotes":>12}')
    for mode in FIT_MODES:
        bench = partial(run_fit_image, data, integration_mode=mode,
                        max_sma=max_sma)
        try:
            t_run = time_best(bench, repeats=1)
            isolist = bench()
        except ValueError as exc:
            print(f'{mode:>18}  failed ({exc})')
            continue
        print(f'{mode:>18}{f"{t_run:.3f}s":>12}{len(isolist):>12}')


def bench_fit_noisy(*, seed=0):
    """
    Benchmark Ellipse.fit_image on a noisy image.

    Each integration mode is timed. The galaxy shape differs from the
    initial ellipse, and each fit continues to the edge of the galaxy
    or the image. Each fit is timed once.

    Parameters
    ----------
    seed : int, optional
        The random number generator seed.
    """
    data = make_noisy_galaxy_image(seed=seed)
    print(f'\n== Ellipse.fit_image, noisy image ({data.shape[1]}x'
          f'{data.shape[0]} image, noise={NOISE:g}) ==')
    print_fit_header('mode')
    for mode in FIT_MODES:
        time_fit(mode, partial(run_fit_image, data, integration_mode=mode,
                               max_sma=None))


def bench_fit_masked(*, seed=0):
    """
    Benchmark Ellipse.fit_image with masking and sigma clipping.

    The noisy galaxy image has a bright star, a companion galaxy,
    and hot pixels. The mask covers the companion, and sigma clipping
    rejects the star and the hot pixels. Each fit uses bilinear
    integration, continues to the edge of the galaxy or the image, and
    is timed once.

    Parameters
    ----------
    seed : int, optional
        The random number generator seed.
    """
    data, mask = make_contaminated_image(seed=seed)
    masked_data = np.ma.masked_array(data, mask=mask)
    print('\n== Ellipse.fit_image, contaminated image '
          f'({data.shape[1]}x{data.shape[0]} image) ==')
    print_fit_header('rejection')
    variants = (('none', data, None),
                ('mask', masked_data, None),
                ('sigma clip', data, SIGMA_CLIP),
                ('mask + sigma clip', masked_data, SIGMA_CLIP))
    for label, image, sigma_clip in variants:
        time_fit(label, partial(run_fit_image, image, max_sma=None,
                                sigma_clip=sigma_clip))


def bench_fit_large(*, size=2048, seed=0):
    """
    Benchmark Ellipse.fit_image on a large noisy image.

    The fit uses bilinear integration, continues to the edge of the
    galaxy or the image, and is timed once. The galaxy and the
    initial ellipse scale with the image size.

    Parameters
    ----------
    size : int, optional
        The image size. The image is ``(size, size)``.

    seed : int, optional
        The random number generator seed.
    """
    data = make_noisy_galaxy_image(size=size, seed=seed)
    print(f'\n== Ellipse.fit_image, large noisy image ({size}x{size} '
          'image) ==')
    print_fit_header('mode')
    time_fit('bilinear', partial(run_fit_image, data, max_sma=None,
                                 x_center=size / 2, y_center=size / 2,
                                 sma_start=SMA_START * size / 512))


def bench_measure(*, repeats=3, seed=0):
    """
    Benchmark Ellipse.measure_isophotes for each integration mode.

    The isophotes are fit once on a noisy image (not included in the
    timings) and then measured on a second noisy image of the same
    galaxy with a different brightness and noise, as for a second
    band.

    Parameters
    ----------
    repeats : int, optional
        The number of repeats for each timing (best time is kept).

    seed : int, optional
        The random number generator seed.
    """
    data = make_noisy_galaxy_image(seed=seed)
    isolist = run_fit_image(data, max_sma=None)
    band2 = make_noisy_galaxy_image(i0=50.0, seed=seed + 1)
    ellipse = Ellipse(band2)
    print('\n== Ellipse.measure_isophotes '
          f'({band2.shape[1]}x{band2.shape[0]} image, {len(isolist)} '
          'isophotes) ==')
    print(f'{"mode":>18}{"time":>12}')
    for mode in FIT_MODES:
        bench = partial(ellipse.measure_isophotes, isolist,
                        integration_mode=mode)
        t_run = time_best(bench, repeats=repeats)
        print(f'{mode:>18}{f"{t_run * 1e3:.1f}ms":>12}')


def run_extract(data, sma, n_iter, *, integration_mode='bilinear'):
    """
    Extract an elliptical sample repeatedly from fresh samples.

    A fresh EllipseSample is created for every extraction because
    extract caches its result on the instance.

    Parameters
    ----------
    data : 2D `~numpy.ndarray`
        The galaxy image.

    sma : float
        The semimajor axis length of the sample.

    n_iter : int
        The number of extractions.

    integration_mode : str, optional
        The integration mode.
    """
    for _ in range(n_iter):
        sample = EllipseSample(data, sma, x_center=X0, y_center=Y0,
                               ellipticity=ELLIPTICITY,
                               orientation=ORIENTATION,
                               integration_mode=integration_mode)
        sample.extract()


def bench_sample(*, sma_list=(20.0, 80.0), n_iter=20, repeats=3,
                 seed=0):
    """
    Benchmark EllipseSample.extract for each integration mode.

    Parameters
    ----------
    sma_list : tuple of float, optional
        The semimajor axis lengths to sample at.

    n_iter : int, optional
        The number of calls per timing; the per-call time is reported.

    repeats : int, optional
        The number of repeats for each timing (best time is kept).

    seed : int, optional
        The random number generator seed.
    """
    data = make_galaxy_image(seed=seed)
    print('\n== EllipseSample.extract (per-call time) ==')
    header = f'{"mode":>18}'
    for sma in sma_list:
        header += f'{f"sma={sma:g}":>12}'
    print(header)
    for mode in EXTRACT_MODES:
        cells = ''
        for sma in sma_list:
            bench = partial(run_extract, data, sma, n_iter,
                            integration_mode=mode)
            t_call = time_best(bench, repeats=repeats) / n_iter
            cells += f'{f"{t_call * 1e3:.3f}ms":>12}'
        print(f'{mode:>18}{cells}')


def bench_model(*, max_sma=200.0, repeats=3, seed=0):
    """
    Benchmark IsophoteList.make_model_image, with and without high harmonics.

    The isophote fit that provides the input IsophoteList is run once
    and is not included in the timings.

    Parameters
    ----------
    max_sma : float, optional
        The maximum semimajor axis length of the isophote fit.

    repeats : int, optional
        The number of repeats for each timing (best time is kept).

    seed : int, optional
        The random number generator seed.
    """
    data = make_galaxy_image(seed=seed)
    isolist = run_fit_image(data, max_sma=max_sma)
    print('\n== IsophoteList.make_model_image '
          f'({data.shape[1]}x{data.shape[0]} image, {len(isolist)} '
          'isophotes) ==')
    print(f'{"variant":>18}{"time":>12}')
    for name, high_harmonics in (('no harmonics', False),
                                 ('high harmonics', True)):
        bench = partial(isolist.make_model_image, data.shape,
                        high_harmonics=high_harmonics)
        t_run = time_best(bench, repeats=repeats)
        print(f'{name:>18}{f"{t_run * 1e3:.1f}ms":>12}')


def run_kernel(size, *, harmonics=False):
    """
    Call the build_ellipse_model_c kernel for a size x size image.

    The isophote parameter arrays mimic the finely spaced (0.01 pixel)
    interpolated arrays that IsophoteList.make_model_image passes to
    the kernel, with the outermost isophote at 0.35 * size.

    Parameters
    ----------
    size : int
        The image size; the image is ``(size, size)``.

    harmonics : bool, optional
        Whether to include the harmonic arrays.
    """
    max_sma = 0.35 * size
    n_sma = int(max_sma / 0.01)
    sma = np.linspace(0.5, max_sma, n_sma)
    intensity = np.full(n_sma, 100.0)
    ellipticity = np.full(n_sma, ELLIPTICITY)
    orientation = np.full(n_sma, 0.4)
    x0 = np.full(n_sma, size / 2.0)
    y0 = np.full(n_sma, size / 2.0)
    harmonic_arrays = {}
    if harmonics:
        harmonic_arrays = {f'{name}_array': np.full(n_sma, 0.01)
                           for name in ('a3', 'b3', 'a4', 'b4')}
    build_ellipse_model_c(size, size, sma, intensity, ellipticity,
                          orientation, x0, y0, **harmonic_arrays)


def bench_kernel(*, sizes=(256, 512), repeats=3):
    """
    Benchmark the build_ellipse_model_c kernel across image sizes.

    Parameters
    ----------
    sizes : tuple of int, optional
        The image sizes (pixels per side).

    repeats : int, optional
        The number of repeats for each timing (best time is kept).
    """
    print('\n== build_ellipse_model_c kernel vs image size ==')
    print(f'{"size":>12}{"no harmonics":>14}{"harmonics":>14}')
    for size in sizes:
        cells = ''
        for harmonics in (False, True):
            bench = partial(run_kernel, size, harmonics=harmonics)
            t_run = time_best(bench, repeats=repeats)
            cells += f'{f"{t_run * 1e3:.1f}ms":>14}'
        print(f'{f"{size}x{size}":>12}{cells}')


def parse_int_list(text):
    """
    Parse a comma-separated list of positive integers.

    Parameters
    ----------
    text : str
        The comma-separated integers (e.g., ``'256,512'``).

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


def parse_float_list(text):
    """
    Parse a comma-separated list of positive floats.

    Parameters
    ----------
    text : str
        The comma-separated floats (e.g., ``'20,80'``).

    Returns
    -------
    result : list of float
        The parsed floats.
    """
    values = [float(item) for item in text.split(',')]
    if any(value <= 0 for value in values):
        msg = 'values must be positive'
        raise ValueError(msg)
    return values


def main():
    """
    Run the photutils.isophote benchmarks.
    """
    parser = argparse.ArgumentParser(
        description='Benchmarks for the photutils.isophote subpackage.')
    parser.add_argument('--max-sma', type=float, default=200.0,
                        help='maximum semimajor axis length for the '
                             'isophote fits (default: %(default)s)')
    parser.add_argument('--sma-list', type=parse_float_list,
                        default=[20.0, 80.0],
                        help='comma-separated semimajor axis lengths '
                             'for the sample benchmark (default: '
                             '20,80)')
    parser.add_argument('--sizes', type=parse_int_list,
                        default=[256, 512],
                        help='comma-separated image sizes for the '
                             'kernel benchmark (default: 256,512)')
    parser.add_argument('--n-iter', type=int, default=20,
                        help='number of calls per timing for the '
                             'sample benchmark (default: %(default)s)')
    parser.add_argument('--repeats', type=int, default=3,
                        help='number of repeats per timing; the best '
                             'time is reported (default: %(default)s)')
    parser.add_argument('--seed', type=int, default=0,
                        help='random number generator seed '
                             '(default: %(default)s)')
    parser.add_argument('--which', default='all',
                        choices=['all', 'fit-image', 'fit-noisy',
                                 'fit-masked', 'fit-large', 'measure',
                                 'sample', 'model', 'kernel'],
                        help='which benchmark to run '
                             '(default: %(default)s)')
    add_memory_argument(parser)
    args = parser.parse_args()
    set_memory_mode(args.memory)

    print_environment()

    if args.which in ('all', 'fit-image'):
        bench_fit_image(max_sma=args.max_sma, seed=args.seed)
    if args.which in ('all', 'fit-noisy'):
        bench_fit_noisy(seed=args.seed)
    if args.which in ('all', 'fit-masked'):
        bench_fit_masked(seed=args.seed)
    if args.which in ('all', 'fit-large'):
        bench_fit_large(seed=args.seed)
    if args.which in ('all', 'measure'):
        bench_measure(repeats=args.repeats, seed=args.seed)
    if args.which in ('all', 'sample'):
        bench_sample(sma_list=args.sma_list, n_iter=args.n_iter,
                     repeats=args.repeats, seed=args.seed)
    if args.which in ('all', 'model'):
        bench_model(max_sma=args.max_sma, repeats=args.repeats,
                    seed=args.seed)
    if args.which in ('all', 'kernel'):
        bench_kernel(sizes=args.sizes, repeats=args.repeats)


if __name__ == '__main__':
    main()
