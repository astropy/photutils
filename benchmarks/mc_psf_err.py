#!/usr/bin/env python3
# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Monte Carlo verification of the PSFPhotometry parameter errors.

This is a validation script rather than a timing benchmark. It checks
the reported position and flux errors of ``PSFPhotometry``, and the
reported covariance between the x and y positions, against the scatter
of the fitted values over many noise realizations.

Three scenes are checked, each with an elliptical, rotated Gaussian
PRF, Gaussian noise, and a matching ``error`` array:

* an isolated source.

* a pair of sources fitted as one group whose ``fit_shape`` regions
  do not overlap.

* a blended pair fitted as one group whose ``fit_shape`` regions
  overlap. A pixel in both regions is a single measurement, so the
  group fit must use it only once. A fit that counts it once for each
  source reports errors that are too small, which shows up here as
  ratios well above one. The ratios grow as the sources get closer
  (``--separation``).

Every fit starts from the true positions and fluxes, so the check
isolates the errors from the convergence of the fit.

Run ``python benchmarks/mc_psf_err.py --help`` to see the available
options.
"""

import argparse
import warnings

import numpy as np
from astropy.table import Table
from bench_helpers import print_environment

from photutils.psf import GaussianPRF, PSFPhotometry, SourceGrouper

IMAGE_SHAPE = (61, 61)
FIT_SHAPE = (9, 9)
NOISE_SIGMA = 0.5

# The position of the first source and the fluxes of the two sources
XY_FIRST = (28.2, 28.4)
FLUXES = (500.0, 700.0)

# The separation of the grouped pair with fit_shape regions that do
# not overlap
DISJOINT_SEPARATION = (12.1, 1.7)

# The fitted parameters, in the order of their rows in the parameter
# covariance matrix of a source
PARAM_NAMES = ('flux', 'x', 'y')


def make_psf_model():
    """
    Return the PSF model of the sources.

    Returns
    -------
    model : `~photutils.psf.GaussianPRF`
        An elliptical, rotated Gaussian PRF, for which the x and y
        positions of a source are correlated.
    """
    return GaussianPRF(x_fwhm=2.0, y_fwhm=4.0, theta=30.0)


def count_shared_pixels(x, y):
    """
    Count the pixels in the ``fit_shape`` regions of both sources of a
    pair.

    Parameters
    ----------
    x, y : sequence of float
        The x and y positions of the two sources.

    Returns
    -------
    n_shared : int
        The number of shared pixels, which is zero for a single
        source.
    """
    if len(x) == 1:
        return 0
    x_offset = abs(np.floor(x[1] + 0.5) - np.floor(x[0] + 0.5))
    y_offset = abs(np.floor(y[1] + 0.5) - np.floor(y[0] + 0.5))
    return int(max(FIT_SHAPE[1] - x_offset, 0)
               * max(FIT_SHAPE[0] - y_offset, 0))


def check_scene(label, x, y, *, n_real=4000, seed=0):
    """
    Compare the reported errors of the sources of one scene with the
    scatter of the fitted values over noise realizations.

    Parameters
    ----------
    label : str
        The name of the scene.

    x, y : sequence of float
        The x and y positions of the sources. Two sources are fitted
        as one group.

    n_real : int, optional
        The number of noise realizations.

    seed : int, optional
        The random number generator seed.
    """
    n_sources = len(x)
    flux = FLUXES[:n_sources]
    psf_model = make_psf_model()
    yy, xx = np.mgrid[:IMAGE_SHAPE[0], :IMAGE_SHAPE[1]]
    model_image = np.zeros(IMAGE_SHAPE)
    for x_cen, y_cen, flux_val in zip(x, y, flux, strict=True):
        source = psf_model.copy()
        source.x_0 = x_cen
        source.y_0 = y_cen
        source.flux = flux_val
        model_image += source(xx, yy)
    error = np.full(IMAGE_SHAPE, NOISE_SIGMA)
    init_params = Table({'x': x, 'y': y, 'flux': flux})

    grouper = SourceGrouper(min_separation=20) if n_sources > 1 else None
    psfphot = PSFPhotometry(psf_model, FIT_SHAPE, grouper=grouper)

    # For each source, the fitted flux, x, and y, their reported
    # errors, and the reported x-y covariance
    n_params = len(PARAM_NAMES)
    results = np.empty((n_real, n_sources, 2 * n_params + 1))
    rng = np.random.default_rng(seed)
    for i in range(n_real):
        data = model_image + rng.normal(0.0, NOISE_SIGMA, IMAGE_SHAPE)
        phot = psfphot(data, error=error, init_params=init_params)
        for j, name in enumerate(PARAM_NAMES):
            results[i, :, j] = phot[f'{name}_fit']
            results[i, :, n_params + j] = phot[f'{name}_err']
        for k, info in enumerate(psfphot.fit_info):
            param_cov = info.get('param_cov')
            results[i, k, -1] = (np.nan if param_cov is None
                                 else param_cov[1, 2])

    # Realizations with a nonfinite value (e.g., a fit that returned no
    # covariance matrix) would corrupt the scatter, so they are
    # excluded and counted
    finite = np.all(np.isfinite(results), axis=(1, 2))
    n_dropped = n_real - np.count_nonzero(finite)
    results = results[finite]

    print(f'\n== {label} ==')
    positions = ', '.join(f'({x_cen:g}, {y_cen:g})'
                          for x_cen, y_cen in zip(x, y, strict=True))
    print(f'Sources at {positions}, group size {phot["group_size"][0]}, '
          f'fit_shape {FIT_SHAPE}, {count_shared_pixels(x, y)} shared '
          f'fit pixels, noise sigma {NOISE_SIGMA}, {n_real} '
          f'realizations, {n_dropped} realizations with nonfinite '
          'values dropped.')
    print(f'{"quantity":>26}{"MC scatter":>12}{"reported":>12}{"ratio":>8}')
    for k in range(n_sources):
        values = results[:, k]
        for j, name in enumerate(PARAM_NAMES):
            mc = values[:, j].std(ddof=1)
            reported = values[:, n_params + j].mean()
            print(f'{f"source {k + 1} {name}":>26}{mc:12.5f}'
                  f'{reported:12.5f}{mc / reported:8.4f}')
        mc = np.cov(values[:, 1], values[:, 2])[0, 1]
        reported = values[:, -1].mean()
        print(f'{f"source {k + 1} x-y covariance":>26}{mc:12.2e}'
              f'{reported:12.2e}{mc / reported:8.4f}')
    precision = 1.0 / np.sqrt(2.0 * len(results))
    print(f'Monte Carlo precision of a standard deviation: {precision:.4f}.')


def parse_separation(text):
    """
    Parse a separation given as ``dx,dy``.

    Parameters
    ----------
    text : str
        The x and y separations in pixels, separated by a comma.

    Returns
    -------
    separation : tuple of float
        The ``(dx, dy)`` separation.
    """
    values = tuple(float(value) for value in text.split(','))
    if len(values) != 2:
        msg = 'separation must be given as dx,dy'
        raise argparse.ArgumentTypeError(msg)
    return values


def main():
    """
    Run the PSFPhotometry error checks.
    """
    parser = argparse.ArgumentParser(
        description='Monte Carlo verification of the PSFPhotometry '
                    'parameter errors.')
    parser.add_argument('--separation', type=parse_separation,
                        default=(4.1, 2.9),
                        help='x and y separation of the blended pair in '
                             'pixels, as dx,dy (default: 4.1,2.9)')
    parser.add_argument('--n-real', type=int, default=4000,
                        help='number of noise realizations per scene '
                             '(default: %(default)s)')
    parser.add_argument('--seed', type=int, default=0,
                        help='random number generator seed '
                             '(default: %(default)s)')
    parser.add_argument('--which', default='all',
                        choices=['all', 'isolated', 'disjoint', 'blended'],
                        help='which scene to check (default: %(default)s)')
    args = parser.parse_args()

    print_environment()
    warnings.simplefilter('ignore')

    x0, y0 = XY_FIRST
    scenes = {
        'isolated': ('Isolated source', (x0,), (y0,)),
        'disjoint': ('Grouped pair with disjoint fit regions',
                     (x0, x0 + DISJOINT_SEPARATION[0]),
                     (y0, y0 + DISJOINT_SEPARATION[1])),
        'blended': ('Grouped pair with overlapping fit regions',
                    (x0, x0 + args.separation[0]),
                    (y0, y0 + args.separation[1])),
    }
    for name, (label, x, y) in scenes.items():
        if args.which in ('all', name):
            check_scene(label, x, y, n_real=args.n_real, seed=args.seed)


if __name__ == '__main__':
    main()
