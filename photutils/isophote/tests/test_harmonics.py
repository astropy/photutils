# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the harmonics module.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.modeling.models import Gaussian2D
from numpy.testing import assert_allclose

from photutils.isophote.ellipse import Ellipse
from photutils.isophote.fitter import _EllipseFitter
from photutils.isophote.geometry import EllipseGeometry
from photutils.isophote.harmonics import (_coefficient_covariance,
                                          _first_and_second_harmonic_design,
                                          _first_and_second_harmonic_function,
                                          _fit_first_and_second_harmonics,
                                          _fit_upper_harmonic, _FittedColumns,
                                          _upper_harmonic_design)
from photutils.isophote.integrator import _PixelWeights
from photutils.isophote.sample import EllipseSample
from photutils.isophote.tests.helpers import make_test_image


@pytest.mark.parametrize('order', [None, 3, 4])
def test_harmonic_fit_noisy(order):
    """
    Test that the harmonic fits recover the coefficients of noisy data.

    The data cover two full turns. The noise has a standard deviation
    of 0.01, so each fitted coefficient has an error of about 0.0014.
    """
    n_points = 100
    phi = np.linspace(0, 4 * np.pi, n_points)
    rng = np.random.default_rng(0)
    noise = 0.01 * rng.standard_normal(n_points)
    if order is None:
        coeffs = np.array([100.0, 10.0, 5.0, 8.0, 2.0])
        data = _first_and_second_harmonic_function(phi, coeffs) + noise
        fit_coeffs, _ = _fit_first_and_second_harmonics(phi, data)
    else:
        coeffs = np.array([100.0, 10.0, 5.0])
        data = (coeffs[0] + coeffs[1] * np.sin(order * phi)
                + coeffs[2] * np.cos(order * phi) + noise)
        fit_coeffs, _ = _fit_upper_harmonic(phi, data, order)
    assert_allclose(fit_coeffs, coeffs, rtol=0, atol=0.007)


# The harmonic coefficients of samples of a galaxy with an ellipticity
# of 0.2. The galaxy position angle, the sample keywords, and the
# expected (y0, a1, b1, a2, b2) coefficients are listed. Only the
# sample of the matching ellipse has negligible harmonics.
SAMPLE_HARMONICS = {
    'matching': (0.0, {},
                 (200.019, -0.000148, -0.000229, -7.7e-05, -0.00959)),
    'rounder': (0.0, {'ellipticity': 0.1},
                (188.686, 0.000633, 0.00692, -0.000215, 10.153)),
    'offset_center': (0.0, {'x_center': 220.0, 'y_center': 210.0},
                      (152.660, 55.338, 33.091, 33.036, -14.306)),
    'tilted_flatter': (np.pi / 4, {'ellipticity': 0.4},
                       (245.119, -0.000755, -0.0179, 28.786, -63.144)),
}


@pytest.mark.parametrize('name', SAMPLE_HARMONICS)
def test_fit_sample_harmonics(galaxy_image, name):
    """
    Test the first and second harmonics fitted to samples of a galaxy
    image along ellipses that match it or differ from it in their
    center, ellipticity, or orientation.
    """
    pa, kwargs, expected = SAMPLE_HARMONICS[name]
    data = galaxy_image if pa == 0 else make_test_image(pa=pa, seed=0)
    sample = EllipseSample(data, 40.0, **kwargs)
    angles, _, intensities = sample.extract()

    coeffs, _ = _fit_first_and_second_harmonics(angles, intensities)
    assert_allclose(coeffs, expected, rtol=0, atol=0.001)

    if name == 'matching':
        residual = intensities - _first_and_second_harmonic_function(
            angles, coeffs)
        assert_allclose(np.mean(residual), 0.0, atol=0.001)
        assert_allclose(np.std(residual), 0.015, atol=0.01)


def test_fit_upper_harmonics():
    """
    Test the upper harmonics of a fitted isophote of a noiseless galaxy
    image with elliptical isophotes.
    """
    data = make_test_image(noise=1.0e-10, seed=0)
    sample = EllipseSample(data, 40)
    iso = _EllipseFitter(sample).fit(maxiters=400)

    assert_allclose(iso.a3, 7.160e-7, atol=1.0e-8)
    assert_allclose(iso.b3, -1.685e-6, atol=1.0e-8)
    assert_allclose(iso.a4, 4.364e-6, atol=1.0e-8)
    assert_allclose(iso.b4, -4.731e-5, atol=1.0e-7)

    assert_allclose(iso.a3_err, 1.063e-5, atol=1.0e-7)
    assert_allclose(iso.b3_err, 1.048e-5, atol=1.0e-7)
    assert_allclose(iso.a4_err, 9.622e-6, atol=1.0e-7)
    assert_allclose(iso.b4_err, 9.922e-6, atol=1.0e-7)


def test_upper_harmonics_sign():
    """
    Regression test for #1486/#1501.
    """
    angle = np.deg2rad(40.0)
    g1 = Gaussian2D(100.0, 75, 75, 15, 3, theta=angle)
    g2 = Gaussian2D(100.0, 75, 75, 10, 8, theta=angle)

    ny = nx = 150
    y, x = np.mgrid[0:ny, 0:nx]
    data = g1(x, y) + g2(x, y)
    geometry = EllipseGeometry(x_center=75, y_center=75, sma=20,
                               ellipticity=0.9, orientation=angle * u.rad)
    ellipse = Ellipse(data, geometry=geometry)
    isolist = ellipse.fit_image()

    # Test image is "disky" and disky isophotes have b4 > 0 (boxy
    # isophotes have b4 < 0).
    assert np.all(isolist.b4[30:] > 0)

    # The test image is symmetric about both axes of the ellipses, so
    # the other upper harmonics vanish. Their measured values are
    # small compared to b4 and their signs are not meaningful. The
    # outermost isophotes can have part of the elliptical path outside
    # of the image, which breaks the symmetry.
    complete = isolist.n_discarded[30:] == 0
    assert np.any(complete)
    for name in ('a3', 'b3', 'a4'):
        harmonic = getattr(isolist, name)[30:]
        assert np.all(np.abs(harmonic[complete])
                      < 0.2 * isolist.b4[30:][complete])


@pytest.mark.parametrize('sign', [1, -1])
def test_upper_harmonics_values(sign):
    """
    Test that the upper harmonics of an image with known deviations
    from elliptical isophotes are measured with the correct signs and
    amplitudes.

    The isophotes are ellipses whose radius at the polar angle ``phi``
    from the semimajor axis is multiplied by ``1 + a3 * sin(3 * phi)
    + b3 * cos(3 * phi) + a4 * sin(4 * phi) + b4 * cos(4 * phi)``.
    """
    coeffs = sign * np.array([0.02, -0.03, -0.015, 0.025])
    eps = 0.3
    pa = 0.5
    yy, xx = np.mgrid[0:201, 0:201]
    radius = np.hypot(xx - 100, yy - 100)
    phi = np.arctan2(yy - 100, xx - 100) - pa
    ellipse_radius = ((1.0 - eps)
                      / np.hypot((1.0 - eps) * np.cos(phi), np.sin(phi)))
    deviation = (coeffs[0] * np.sin(3 * phi) + coeffs[1] * np.cos(3 * phi)
                 + coeffs[2] * np.sin(4 * phi) + coeffs[3] * np.cos(4 * phi))
    sma = radius / ellipse_radius / (1.0 + deviation)
    data = 1000.0 * np.exp(-sma / 15.0)

    geometry = EllipseGeometry(x_center=100, y_center=100, sma=20,
                               ellipticity=eps, orientation=pa * u.rad)
    isolist = Ellipse(data, geometry=geometry).fit_image(max_sma=50.0)
    mask = (isolist.sma > 10) & (isolist.sma < 45)
    assert np.count_nonzero(mask) > 10
    for name, coeff in zip(('a3', 'b3', 'a4', 'b4'), coeffs, strict=True):
        assert_allclose(getattr(isolist, name)[mask], coeff, rtol=0.3)


def test_harmonic_fits_exact():
    """
    Test that the harmonic fits recover the exact coefficients and the
    unscaled covariance matrix of noiseless data.
    """
    phi = np.linspace(0.0, 2 * np.pi, 50, endpoint=False)
    coeffs = np.array([100.0, 1e-3, -2e-3, 3.0, -4.0])
    intensities = _first_and_second_harmonic_function(phi, coeffs)
    fit_coeffs, covariance = _fit_first_and_second_harmonics(phi,
                                                             intensities)
    assert_allclose(fit_coeffs, coeffs, rtol=0, atol=1e-12)

    # For angles sampled uniformly over the full circle, the harmonic
    # functions are orthogonal, so the unscaled covariance matrix is
    # diagonal.
    n_points = len(phi)
    expected = np.diag([1.0, 2.0, 2.0, 2.0, 2.0]) / n_points
    assert_allclose(covariance, expected, rtol=0, atol=1e-15)

    intensities = 10.0 + 2e-4 * np.sin(4 * phi) - 3e-4 * np.cos(4 * phi)
    fit_coeffs, covariance = _fit_upper_harmonic(phi, intensities, 4)
    assert_allclose(fit_coeffs, [10.0, 2e-4, -3e-4], rtol=0, atol=1e-12)
    expected = np.diag([1.0, 2.0, 2.0]) / n_points
    assert_allclose(covariance, expected, rtol=0, atol=1e-15)


def test_harmonic_fits_too_few_points():
    phi = np.array([0.0, 1.0, 2.0, 3.0])
    match = 'At least 5 data points are required'
    with pytest.raises(ValueError, match=match):
        _fit_first_and_second_harmonics(phi, phi)
    match = 'At least 3 data points are required'
    with pytest.raises(ValueError, match=match):
        _fit_upper_harmonic(phi[:2], phi[:2], 3)


def test_harmonic_fit_short_arc():
    """
    Test the covariance matrix of a harmonic fit to angles that cover
    only a short arc, where the harmonic functions are nearly
    degenerate.
    """
    phi = 1.0 + 0.05 * np.arange(17) / 16.0
    rng = np.random.default_rng(0)
    intensities = 100.0 + rng.standard_normal(len(phi))
    coeffs, covariance = _fit_first_and_second_harmonics(phi, intensities)

    # The reference covariance matrix is computed from the QR
    # decomposition of the design matrix.
    design = np.column_stack([np.ones_like(phi), np.sin(phi), np.cos(phi),
                              np.sin(2 * phi), np.cos(2 * phi)])
    r_inv = np.linalg.inv(np.linalg.qr(design)[1])
    expected = r_inv @ r_inv.T

    assert np.all(np.isfinite(coeffs))
    assert np.all(np.diag(covariance) > 0)
    assert_allclose(covariance, expected, rtol=1e-5)


@pytest.mark.parametrize('phi', [np.full(10, 0.3),
                                 [0.1, 0.1, 0.5, 1.0, 2.0, 2.0]])
def test_harmonic_fit_degenerate_angles(phi):
    """
    Test that the covariance matrix is `None` if the angles do not
    constrain all of the harmonic coefficients.
    """
    intensities = 10.0 + np.arange(len(phi))
    coeffs, covariance = _fit_first_and_second_harmonics(phi, intensities)
    assert np.all(np.isfinite(coeffs))
    assert covariance is None


def test_short_arc_isophote_errors():
    """
    Test that an isophote with valid data over only a short arc has
    finite and positive parameter errors.
    """
    data = make_test_image(noise=1.0, seed=0)
    yy, xx = np.mgrid[0:data.shape[0], 0:data.shape[1]]
    theta = np.arctan2(yy - 256.0, xx - 256.0)
    mask = (theta < 0.5) | (theta > 0.56)
    geometry = EllipseGeometry(x_center=256.0, y_center=256.0, sma=220.0,
                               ellipticity=0.2, orientation=0.0 * u.rad)
    ellipse = Ellipse(np.ma.masked_array(data, mask=mask), geometry=geometry)
    isophote = ellipse.fit_isophote(220.0)

    assert isophote.n_data >= 6
    for name in ('x_center_err', 'y_center_err', 'ellipticity_err',
                 'orientation_err'):
        value = getattr(isophote, name)
        assert np.isfinite(value)
        assert value > 0


def _make_shared_pixel_fit(n_points, n_pixels):
    """
    Make a harmonic fit to sample values that are weighted sums of
    shared pixels.

    Each sample is the weighted sum of two adjacent pixels of a ring
    of ``n_pixels`` pixels.

    Returns
    -------
    design : 2D `~numpy.ndarray`
        The design matrix of the first and second harmonic fit.

    unscaled_covariance : 2D `~numpy.ndarray`
        The unscaled covariance matrix of the coefficients.

    residual : 1D `~numpy.ndarray`
        The residuals of the fit.

    indices, weights : 2D `~numpy.ndarray`
        The pixel indices and pixel weights of the samples.
    """
    rng = np.random.default_rng(0)
    phi = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)
    position = phi / (2.0 * np.pi) * n_pixels
    first = np.floor(position).astype(int)
    fraction = position - first
    indices = np.column_stack([first, (first + 1) % n_pixels])
    weights = np.column_stack([1.0 - fraction, fraction])
    values = np.sum(weights * rng.normal(0.0, 1.0, n_pixels)[indices],
                    axis=1)

    design = _first_and_second_harmonic_design(phi)
    coeffs, unscaled_covariance = _fit_first_and_second_harmonics(phi,
                                                                  values)
    residual = values - design @ coeffs
    return design, unscaled_covariance, residual, indices, weights


def test_coefficient_covariance_independent():
    """
    Test the coefficient covariance matrix for independent samples.
    """
    _, unscaled, residual, _, _ = _make_shared_pixel_fit(60, 40)
    covariance = _coefficient_covariance(unscaled, residual)
    assert_allclose(covariance, unscaled * np.std(residual, ddof=5)**2)


def test_coefficient_covariance_shared_pixels():
    """
    Test the coefficient covariance matrix for samples that share
    pixels against the matrix computed from the covariance matrix of
    the samples.
    """
    n_points = 60
    n_pixels = 40
    design, unscaled, residual, indices, weights = _make_shared_pixel_fit(
        n_points, n_pixels)
    fitted = _FittedColumns(pixel_weights=_PixelWeights(indices, weights))
    fitted.add(design)
    covariance = _coefficient_covariance(unscaled, residual, design=design,
                                         fitted=fitted)

    # The covariance matrix of the samples for pixels with unit variance
    pixel_matrix = np.zeros((n_points, n_pixels))
    np.add.at(pixel_matrix, (np.arange(n_points)[:, np.newaxis], indices),
              weights)
    sample_covariance = pixel_matrix @ pixel_matrix.T

    residual_maker = np.eye(n_points) - design @ unscaled @ design.T
    pixel_variance = (np.sum(residual**2)
                      / np.trace(residual_maker @ sample_covariance))
    expected = pixel_variance * (unscaled @ design.T @ sample_covariance
                                 @ design @ unscaled)
    assert_allclose(covariance, expected, atol=1.0e-12)

    # The samples are positively correlated, so the errors are larger
    # than for independent samples with the same residuals.
    independent = _coefficient_covariance(unscaled, residual)
    assert np.all(np.diag(covariance) > 1.1 * np.diag(independent))


def test_coefficient_covariance_unconstrained():
    """
    Test that the coefficient covariance matrix is NaN if the pixels
    of the samples do not constrain the pixel variance.
    """
    # All the samples are the value of the same pixel, so the fit has
    # no residuals whatever the pixel value is.
    design, unscaled, _, _, _ = _make_shared_pixel_fit(60, 40)
    pixel_weights = _PixelWeights(np.zeros((60, 1), dtype=int),
                                  np.ones((60, 1)))
    fitted = _FittedColumns(pixel_weights=pixel_weights)
    fitted.add(design)
    covariance = _coefficient_covariance(unscaled, np.zeros(60),
                                         design=design, fitted=fitted)
    assert covariance.shape == (5, 5)
    assert np.all(np.isnan(covariance))


@pytest.mark.parametrize('shared_pixels', [False, True])
def test_coefficient_covariance_fit_in_steps(shared_pixels):
    """
    Test that the coefficient variances of an upper harmonic fit to the
    residuals of the lower harmonic fit are unbiased.

    The final residuals have lost the degrees of freedom of both fits.
    The mean reported variances over many noise realizations are
    compared with the true variances.
    """
    n_points = 20
    n_trials = 4000
    rng = np.random.default_rng(0)
    phi = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)
    if shared_pixels:
        # Each sample is the weighted sum of two adjacent pixels of a
        # ring of pixels.
        n_pixels = 15
        position = phi / (2.0 * np.pi) * n_pixels
        first = np.floor(position).astype(int)
        fraction = position - first
        indices = np.column_stack([first, (first + 1) % n_pixels])
        weights = np.column_stack([1.0 - fraction, fraction])
        pixel_weights = _PixelWeights(indices, weights)
    else:
        n_pixels = n_points
        indices = np.arange(n_points)[:, np.newaxis]
        weights = np.ones((n_points, 1))
        pixel_weights = None
    pixel_matrix = np.zeros((n_points, n_pixels))
    np.add.at(pixel_matrix, (np.arange(n_points)[:, np.newaxis], indices),
              weights)

    lower_design = _first_and_second_harmonic_design(phi)
    upper_design = _upper_harmonic_design(phi, 3)

    variances = np.empty((n_trials, 3))
    for i in range(n_trials):
        values = pixel_matrix @ rng.normal(0.0, 1.0, n_pixels)
        coeffs, _ = _fit_first_and_second_harmonics(phi, values)
        residual = values - lower_design @ coeffs
        up_coeffs, unscaled = _fit_upper_harmonic(phi, residual, 3)
        residual -= upper_design @ up_coeffs
        fitted = _FittedColumns(pixel_weights=pixel_weights)
        fitted.add(lower_design)
        fitted.add(upper_design[:, 1:])
        covariance = _coefficient_covariance(
            unscaled, residual, design=upper_design, fitted=fitted)
        variances[i] = np.diag(covariance)

    # The upper harmonic coefficients are linear in the values. The
    # constant term is fit to residuals with zero mean, so only the
    # harmonic amplitudes are compared.
    lower_residual_maker = (np.eye(n_points) - lower_design
                            @ np.linalg.pinv(lower_design))
    operator = unscaled @ upper_design.T @ lower_residual_maker @ pixel_matrix
    expected = np.sum(operator**2, axis=1)
    assert_allclose(np.mean(variances, axis=0)[1:], expected[1:], rtol=0.03)


def test_coefficient_covariance_too_few_points():
    """
    Test that the coefficient covariance matrix is NaN if the fits
    leave no degrees of freedom.
    """
    phi = np.linspace(0.0, 2.0 * np.pi, 7, endpoint=False)
    fitted = _FittedColumns()
    fitted.add(_first_and_second_harmonic_design(phi))
    fitted.add(_upper_harmonic_design(phi, 3)[:, 1:])
    _, unscaled = _fit_upper_harmonic(phi, np.arange(7.0), 3)
    covariance = _coefficient_covariance(unscaled, np.zeros(7),
                                         fitted=fitted)
    assert covariance.shape == (3, 3)
    assert np.all(np.isnan(covariance))


def test_harmonic_fit_singular():
    """
    Test that the covariance matrix is None for a singular fit.
    """
    phi = np.zeros(10)
    coeffs, covariance = _fit_first_and_second_harmonics(phi,
                                                         np.arange(10.0))
    assert coeffs.shape == (5,)
    assert covariance is None
