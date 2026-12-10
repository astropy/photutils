#!/usr/bin/env python3
# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Monte Carlo verification of the isophote errors.

This is a validation script rather than a timing benchmark. It checks
the errors reported by ``photutils.isophote`` against the scatter of
the measured quantities over many noise realizations.

An elliptical galaxy with an exponential profile is simulated many
times with Gaussian noise. At a few fixed semimajor axis lengths, the
scatter of each measured value is compared with its mean reported
error, for each integration mode. Two checks are run:

* fixed ellipses: the image is measured along the true ellipses with
  ``Ellipse.measure_isophotes``. This checks the errors of the mean
  intensity, the local radial gradient, and the third and fourth
  harmonic amplitudes for a known geometry.

* fitted isophotes: each isophote is fitted with
  ``Ellipse.fit_isophote``, starting from the true ellipse. This adds
  the errors of the center, the ellipticity, and the orientation.
  ``Ellipse.fit_image`` fits each isophote in the same way, starting
  from the adjacent isophote, and gives the same ratios.

The reported errors are not propagated from an input error array.
They come from the rms scatter of the intensities sampled along the
ellipse and from the covariance of the harmonic fits (formulas
inherited from the STSDAS ``ellipse`` task), which take the scatter
of the samples to be noise. The ratios of the Monte Carlo scatter to
the reported error are therefore not all one. The known effects are
listed below.

Shared pixels. The ``'bilinear'`` mode (the default) samples the path
in steps of about one pixel and interpolates each sample from four
pixels, so adjacent samples share pixels. The ``'nearest_neighbor'``
mode samples some pixels twice. The errors take the shared pixels
into account, assuming that the pixels have independent noise of
equal variance. The sectors of the ``'mean'`` and ``'median'`` modes
do not share pixels. For a fixed ellipse, the ratios of all four
modes are consistent with one. Errors that treat the samples as
independent, as in the STSDAS task, are about 20% too small in the
``'bilinear'`` mode (ratios of 1.15 to 1.3).

Intensity of a fitted isophote. The ``intensity_err`` value is the
error of the mean along the fitted ellipse. It does not include the
uncertainty of the fitted geometry. An ellipse with a different
ellipticity and the same semimajor axis length has a different mean
intensity, so the intensity of a fitted isophote has about 1.9 times
the scatter of the intensity along a fixed ellipse. Its ratios are
1.8 to 1.9 with the default model.

Gradient. The local radial gradient is the difference between the
mean intensities along the ellipse and along one with a 10% larger
semimajor axis length. For a profile that flattens outward, it is
shallower than the derivative at the ellipse. The ratio of the two is
printed below each table. The geometry errors are inversely
proportional to the gradient, so they are too large by that ratio,
which lowers their ratios. The default model keeps this within 5%.
Use ``--r-eff 20 --amplitude 100 --sma 10 20 40`` to see a gradient
that is 15% too shallow at the largest ellipse, where the geometry
ratios are 0.86 to 0.89. Below a semimajor axis length of about 20
pixels, the two ellipses are less than two pixels apart and their
``'bilinear'`` samples share pixels, which the gradient error also
takes into account (``--which fixed --sma 10 15 20``).

Pixel sampling. Where the model changes across a pixel by an amount
comparable to the noise or larger, the ``'nearest_neighbor'``,
``'mean'``, and ``'median'`` samples also scatter along the ellipse
because of where the pixels fall with respect to the path. This
scatter is the same in every noise realization, but it is part of
the rms, so the reported errors are larger than the scatter due to
the noise. The default model is faint enough to keep this small. With
``--amplitude 120``, the ratios of these three modes fall to between
0.4 and 0.85 for a fixed ellipse, while the ``'bilinear'`` ratios do
not change. This script does not check whether the larger errors
describe how the measurements change with the subpixel position of
the galaxy.

Faint isophotes. The errors assume that the fitted geometry responds
linearly to the noise. If the errors move the ellipse by a large
fraction of a pixel, the sampled noise changes with the geometry and
the fitted values scatter less than a linear response would give.
With ``--amplitude 4``, the ``'bilinear'`` geometry ratios fall from
about 1.0 to between 0.8 and 0.9. The ``'nearest_neighbor'`` fits,
whose samples change in steps as the ellipse moves, sometimes stop at
the maximum number of iterations and have geometry ratios of 0.85 to
0.95 with the default model.

Few data points. Each upper harmonic is fit to the residuals of the
lower harmonic fits, and its residual variance does not count the
coefficients that were fitted before. The amplitude errors are then
5 to 10% too small for an ellipse with about 50 data points
(``--which fixed --sma 10 15 20``). The ``'mean'`` and ``'median'``
modes have one data point per sector, far fewer than the samples of
the other modes, so their errors are 4 to 6% too small at the
default semimajor axis length of 40 pixels.

The model has no third or fourth harmonic deviations, so only the
harmonic fit term of their amplitude errors is checked, and not the
term that propagates the relative error of the gradient.

The output starts with a short guide to these effects. Each table
has an ``expected`` column, the ratio predicted for the simulated
scene from the pixel sampling (measured on the noiseless image,
except in the ``'median'`` mode), the geometry of a fitted isophote,
the gradient, and the degrees of freedom of the harmonic fits. It
does not include the ``'nearest_neighbor'`` fits that stop at the
maximum number of iterations or the faint isophotes.

Run ``python benchmarks/mc_isophote_err.py --help`` to see the
available options.
"""

import argparse
import warnings

import astropy.units as u
import numpy as np
from astropy.modeling.models import Sersic2D
from bench_helpers import print_environment, print_guide

from photutils.isophote import Ellipse, EllipseGeometry

IMAGE_SHAPE = (321, 321)
NOISE_SIGMA = 1.0

# The geometry of the galaxy model, an elliptical exponential profile
# (a Sersic profile with n = 1). Its amplitude and effective radius
# are command-line options.
X_CENTER = 160.3
Y_CENTER = 159.6
ELLIPTICITY = 0.3
ORIENTATION = 40.0 * u.deg

INTEGRATION_MODES = ('bilinear', 'nearest_neighbor', 'mean', 'median')

# The isophote attributes that have a reported error, as (attribute,
# label) pairs. The error attribute is the attribute name followed by
# ``_err``. The geometry errors are reported only for a fitted
# isophote.
GEOMETRY_QUANTITIES = (('x_center', 'x_center (pix)'),
                       ('y_center', 'y_center (pix)'),
                       ('ellipticity', 'ellipticity'),
                       ('orientation', 'orientation (deg)'))
# The reading guide printed before the first table
GUIDE = (
    ('Each ratio is the Monte Carlo scatter divided by the mean reported '
     'error. The reported errors come from the scatter of the samples '
     'along the ellipse, which the error formulas take to be noise, so '
     'the ratios are not all 1 by design. The expected column is the '
     'ratio predicted for the simulated scene from the effects below. A '
     'ratio that differs from its expected value by much more than the '
     'Monte Carlo precision printed below each table points to a '
     'problem.'),
    ('Pixel sampling. Where the model changes across a pixel by more than '
     'the noise, the nearest_neighbor and mean samples also scatter '
     'because of where the pixels fall along the path. That scatter is '
     'measured on the noiseless image and removed from the expected '
     'ratios. It is small for the default model. The median mode is not '
     'linear in the pixel values, so its expected ratios do not include '
     'it, and its ratios can fall below them for a bright galaxy '
     '(--amplitude 120).'),
    ('Fitted isophotes. The intensity_err value does not include the '
     'uncertainty of the fitted geometry, so the intensity of a fitted '
     'isophote scatters 1.8 to 1.9 times its reported error. Its expected '
     'ratio adds the Monte Carlo ellipticity scatter times the change of '
     'the mean intensity with the ellipticity. The geometry errors are '
     'inversely proportional to the measured gradient, which is '
     'shallower than the model derivative (the gradient ratio printed '
     'below each table), so their expected ratios are lowered by that '
     'ratio.'),
    ('Few data points. Each upper harmonic is fit to the residuals of the '
     'lower harmonic fits, but its error counts only its own three '
     'coefficients in the degrees of freedom. For N data points, the '
     'expected ratios of a3 and b3 include a factor of sqrt((N - 3) / '
     '(N - 7)) and those of a4 and b4 a factor of sqrt((N - 3) / (N - '
     '9)). The mean and median modes have far fewer data points (their '
     'sectors) than the other modes, so the factor is 4 to 6% for them '
     'at sma 40. It is exact for their independent sectors and close for '
     'the bilinear mode. The nearest_neighbor samples of a small ellipse '
     'repeat many pixels, and at sma 10 the factor overestimates their '
     'ratios by about 10% (--sma 10 15 20).'),
    ('Two effects are not included in the expected ratios. Some '
     'nearest_neighbor fits stop at the maximum number of iterations, '
     'and their geometry ratios are 0.85 to 0.95. The geometry of a '
     'faint isophote responds nonlinearly to the noise (--amplitude 4).'),
)

SAMPLE_QUANTITIES = (('intensity', 'intensity'),
                     ('gradient', 'gradient'),
                     ('a3', 'a3'),
                     ('b3', 'b3'),
                     ('a4', 'a4'),
                     ('b4', 'b4'))


def make_galaxy_model(amplitude, r_eff):
    """
    Return the model of the galaxy.

    Parameters
    ----------
    amplitude : float
        The intensity at the effective radius.

    r_eff : float
        The effective radius in pixels.

    Returns
    -------
    model : `~astropy.modeling.models.Sersic2D`
        The galaxy model.
    """
    return Sersic2D(amplitude=amplitude, r_eff=r_eff, n=1.0, x_0=X_CENTER,
                    y_0=Y_CENTER, ellip=ELLIPTICITY,
                    theta=ORIENTATION.to_value(u.rad))


def model_profile(model, sma, *, delta=1.0e-3):
    """
    Return the intensity and the local radial gradient of the model at
    a semimajor axis length.

    Parameters
    ----------
    model : `~astropy.modeling.models.Sersic2D`
        The galaxy model.

    sma : float
        The semimajor axis length in pixels.

    delta : float, optional
        The half width in pixels of the central difference used for
        the gradient.

    Returns
    -------
    intensity, gradient : float
        The intensity and its derivative with respect to the semimajor
        axis length.
    """
    # The model along its semimajor axis
    lengths = sma + np.array([-delta, 0.0, delta])
    values = model(X_CENTER + lengths * np.cos(model.theta.value),
                   Y_CENTER + lengths * np.sin(model.theta.value))
    return values[1], (values[2] - values[0]) / (2.0 * delta)


def get_value(isophote, name):
    """
    Return an isophote attribute as a float.

    Parameters
    ----------
    isophote : `~photutils.isophote.Isophote`
        The isophote.

    name : str
        The attribute name. An angle is returned in degrees.

    Returns
    -------
    value : float
        The attribute value.
    """
    value = getattr(isophote, name)
    if isinstance(value, u.Quantity):
        value = value.to_value(u.deg)
    return value


def measure(ellipse, geometries, quantities, *, fit, integration_mode):
    """
    Return the measured values and reported errors of the isophotes of
    one image.

    Parameters
    ----------
    ellipse : `~photutils.isophote.Ellipse`
        The isophote fitter of the image.

    geometries : list of `~photutils.isophote.EllipseGeometry`
        The true ellipses, one for each semimajor axis length.

    quantities : tuple of (str, str) tuples
        The (attribute, label) pairs of the measured quantities.

    fit : bool
        Whether to fit the geometry of each isophote, starting from
        the true ellipse, instead of measuring the image along the
        true ellipse.

    integration_mode : str
        The integration mode.

    Returns
    -------
    rows : list of list of float
        For each isophote, the values of the quantities, followed by
        their reported errors, the stop code of the isophote, and its
        number of data points.
    """
    if fit:
        isophotes = [ellipse.fit_isophote(geometry.sma,
                                          integration_mode=integration_mode)
                     for geometry in geometries]
    else:
        isophotes = ellipse.measure_isophotes(
            geometries, integration_mode=integration_mode)

    rows = []
    for isophote in isophotes:
        row = [get_value(isophote, name) for name, _ in quantities]
        row.extend(get_value(isophote, f'{name}_err')
                   for name, _ in quantities)
        row.extend((isophote.stop_code, isophote.n_data))
        rows.append(row)
    return rows


def intensity_ellipticity_slope(model_image, smas, *, step=0.02):
    """
    Return the derivative of the mean intensity along an ellipse with
    respect to its ellipticity, at a fixed semimajor axis length.

    The mean intensities are measured on the noiseless image with the
    ``'bilinear'`` mode, whose samples vary smoothly with the ellipse.

    Parameters
    ----------
    model_image : 2D `~numpy.ndarray`
        The noiseless image.

    smas : list of float
        The semimajor axis lengths of the ellipses in pixels.

    step : float, optional
        The half width of the central difference in ellipticity.

    Returns
    -------
    slope : 1D `~numpy.ndarray`
        The derivative at each semimajor axis length.
    """
    intensities = []
    for ellipticity in (ELLIPTICITY - step, ELLIPTICITY + step):
        geometries = [EllipseGeometry(X_CENTER, Y_CENTER, sma, ellipticity,
                                      ORIENTATION)
                      for sma in smas]
        ellipse = Ellipse(model_image, geometry=geometries[0])
        isophotes = ellipse.measure_isophotes(geometries,
                                              integration_mode='bilinear')
        intensities.append([isophote.intensity for isophote in isophotes])
    return (np.array(intensities[1]) - np.array(intensities[0])) / (2 * step)


def check_errors(model, smas, *, fit, integration_mode, n_real=1000,
                 seed=0):
    """
    Compare the reported errors of the isophotes with the scatter of
    the measured values over noise realizations.

    Parameters
    ----------
    model : `~astropy.modeling.models.Sersic2D`
        The galaxy model.

    smas : list of float
        The semimajor axis lengths of the isophotes in pixels.

    fit : bool
        Whether to fit the geometry of each isophote instead of
        measuring the image along the true ellipse.

    integration_mode : str
        The integration mode.

    n_real : int, optional
        The number of noise realizations.

    seed : int, optional
        The random number generator seed.
    """
    yy, xx = np.mgrid[:IMAGE_SHAPE[0], :IMAGE_SHAPE[1]]
    model_image = model(xx, yy)
    geometries = [EllipseGeometry(X_CENTER, Y_CENTER, sma, ELLIPTICITY,
                                  ORIENTATION)
                  for sma in smas]
    quantities = SAMPLE_QUANTITIES
    if fit:
        quantities = (SAMPLE_QUANTITIES[:1] + GEOMETRY_QUANTITIES
                      + SAMPLE_QUANTITIES[1:])
    n_quantities = len(quantities)
    names = [name for name, _ in quantities]
    gradient_index = names.index('gradient')
    geometry_index = [names.index(name) for name, _ in GEOMETRY_QUANTITIES
                      if name in names]

    # The errors reported for the noiseless image come only from the
    # scatter of the samples caused by where the pixels fall along the
    # path. The expected ratios remove it from the reported errors in
    # quadrature. The median is not linear in the pixel values, and the
    # noise smooths this scatter, so it is not removed for that mode.
    if integration_mode == 'median':
        noiseless_err = np.zeros((len(smas), n_quantities))
    else:
        noiseless = measure(Ellipse(model_image, geometry=geometries[0]),
                            geometries, quantities, fit=fit,
                            integration_mode=integration_mode)
        noiseless_err = np.nan_to_num(
            np.array(noiseless)[:, n_quantities:2 * n_quantities])
    if fit:
        slope = intensity_ellipticity_slope(model_image, smas)

    # A fit starts from the geometry given to Ellipse, with the
    # semimajor axis length replaced by the one of the fitted isophote
    results = np.empty((n_real, len(smas), 2 * n_quantities + 2))
    rng = np.random.default_rng(seed)
    for i in range(n_real):
        data = model_image + rng.normal(0.0, NOISE_SIGMA, IMAGE_SHAPE)
        ellipse = Ellipse(data, geometry=geometries[0])
        results[i] = measure(ellipse, geometries, quantities, fit=fit,
                             integration_mode=integration_mode)

    label = ('Fitted isophotes (fit_isophote)' if fit
             else 'Fixed ellipses (measure_isophotes)')
    print(f'\n== {label}, {integration_mode} ==')
    print(f'{"sma":>6}{"quantity":>20}{"MC scatter":>12}{"reported":>12}'
          f'{"ratio":>8}{"expected":>10}')
    notes = []
    n_kept_min = n_real
    for j, sma in enumerate(smas):
        values = results[:, j]

        # Realizations with a nonfinite value (e.g., a gradient error
        # that could not be measured) would corrupt the scatter, so
        # they are excluded and counted
        finite = np.all(np.isfinite(values), axis=1)
        n_dropped = n_real - np.count_nonzero(finite)
        values = values[finite]
        n_kept_min = min(n_kept_min, len(values))

        mc = values[:, :n_quantities].std(axis=0, ddof=1)
        reported = values[:, n_quantities:2 * n_quantities].mean(axis=0)
        _, model_gradient = model_profile(model, sma)
        gradient_ratio = values[:, gradient_index].mean() / model_gradient

        expected = np.sqrt(np.clip(1.0 - (noiseless_err[j] / reported)**2,
                                   0.0, None))
        if fit:
            # The geometry errors are inversely proportional to the
            # measured gradient. The intensity of a fitted isophote also
            # scatters with the fitted ellipticity.
            expected[geometry_index] *= gradient_ratio
            ellipticity_scatter = mc[names.index('ellipticity')]
            expected[0] = np.hypot(
                expected[0], slope[j] * ellipticity_scatter / reported[0])

        # Each upper harmonic is fit to the residuals of the lower
        # harmonic fits, but its error counts only its own three
        # coefficients in the degrees of freedom of the residuals
        n_data = values[:, -1].mean()
        for n_lower, harmonic_names in ((7, ('a3', 'b3')), (9, ('a4', 'b4'))):
            for name in harmonic_names:
                expected[names.index(name)] *= np.sqrt(
                    (n_data - 3) / (n_data - n_lower))

        for k, (_, quantity_label) in enumerate(quantities):
            print(f'{sma:6g}{quantity_label:>20}{mc[k]:12.4g}'
                  f'{reported[k]:12.4g}{mc[k] / reported[k]:8.4f}'
                  f'{expected[k]:10.4f}')

        # A fit that did not converge (e.g., one that reached the
        # maximum number of iterations) is kept, as it is in the
        # results of a fit, and counted
        note = (f'sma {sma:g}: {n_dropped} realizations with nonfinite '
                'values dropped, ')
        if fit:
            n_stopped = np.count_nonzero(values[:, -2])
            note += f'{n_stopped} fits with a nonzero stop code, '
        notes.append(f'{note}mean gradient / model gradient '
                     f'{gradient_ratio:.3f}.')
    for note in notes:
        print(note)
    precision = 1.0 / np.sqrt(2.0 * n_kept_min)
    print(f'Monte Carlo precision of a standard deviation: {precision:.4f}.')


def main():
    """
    Run the isophote error checks.
    """
    parser = argparse.ArgumentParser(
        description='Monte Carlo verification of the isophote errors.')
    parser.add_argument('--amplitude', type=float, default=12.0,
                        help='intensity of the galaxy model at its '
                             'effective radius in units of the noise '
                             'sigma (default: %(default)s)')
    parser.add_argument('--r-eff', type=float, default=200.0,
                        help='effective radius of the galaxy model in '
                             'pixels (default: %(default)s)')
    parser.add_argument('--sma', type=float, nargs='+',
                        default=[40.0, 80.0, 120.0],
                        help='semimajor axis lengths of the isophotes '
                             'in pixels (default: 40 80 120)')
    parser.add_argument('--integration-mode', default='all',
                        choices=['all', *INTEGRATION_MODES],
                        help='which integration mode to check '
                             '(default: %(default)s)')
    parser.add_argument('--n-real', type=int, default=1000,
                        help='number of noise realizations per check '
                             '(default: %(default)s)')
    parser.add_argument('--seed', type=int, default=0,
                        help='random number generator seed '
                             '(default: %(default)s)')
    parser.add_argument('--which', default='all',
                        choices=['all', 'fixed', 'fitted'],
                        help='which check to run (default: %(default)s)')
    args = parser.parse_args()

    print_environment()
    warnings.simplefilter('ignore')
    print('\n== Reading the tables ==')
    print_guide(GUIDE)

    model = make_galaxy_model(args.amplitude, args.r_eff)
    print('\nExponential galaxy model with an effective radius of '
          f'{args.r_eff:g} px, an ellipticity of {ELLIPTICITY}, and an '
          f'orientation of {ORIENTATION.value:g} deg, noise sigma '
          f'{NOISE_SIGMA}, {args.n_real} realizations.')
    for sma in args.sma:
        intensity, gradient = model_profile(model, sma)
        print(f'sma {sma:g}: model intensity {intensity:.2f}, model '
              f'gradient {gradient:.4f} per px.')

    modes = (INTEGRATION_MODES if args.integration_mode == 'all'
             else (args.integration_mode,))
    for name, fit in (('fixed', False), ('fitted', True)):
        if args.which not in ('all', name):
            continue
        for integration_mode in modes:
            check_errors(model, args.sma, fit=fit,
                         integration_mode=integration_mode,
                         n_real=args.n_real, seed=args.seed)


if __name__ == '__main__':
    main()
