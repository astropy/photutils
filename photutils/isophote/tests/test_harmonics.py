# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the harmonics module.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.modeling.models import Gaussian2D
from numpy.testing import assert_allclose

from photutils.isophote import harmonics
from photutils.isophote.ellipse import Ellipse
from photutils.isophote.fitter import _EllipseFitter
from photutils.isophote.geometry import EllipseGeometry
from photutils.isophote.harmonics import (_first_and_second_harmonic_function,
                                          _fit_first_and_second_harmonics,
                                          _fit_upper_harmonic)
from photutils.isophote.sample import EllipseSample
from photutils.isophote.tests.make_test_data import make_test_image
from photutils.utils.exceptions import PhotutilsDeprecationWarning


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


class TestFitEllipseSamples:
    def setup_class(self):
        # Major axis parallel to X image axis
        self.data1 = make_test_image(seed=0)

        # Major axis tilted 45 deg wrt X image axis
        self.data2 = make_test_image(pa=np.pi / 4, seed=0)

    def test_fit_ellipsesample_1(self):
        sample = EllipseSample(self.data1, 40.0)
        s = sample.extract()

        harmonics = _fit_first_and_second_harmonics(s[0], s[2])
        y0, a1, b1, a2, b2 = harmonics[0]

        assert_allclose(y0, 200.019, atol=0.001)
        assert_allclose(a1, -0.000148, atol=0.001)
        assert_allclose(b1, -0.000229, atol=0.001)
        assert_allclose(a2, -7.7e-05, atol=0.001)
        assert_allclose(b2, -0.00959, atol=0.001)

        # Check that harmonics subtract nicely.
        model = _first_and_second_harmonic_function(
            s[0], np.array([y0, a1, b1, a2, b2]))
        residual = s[2] - model

        assert_allclose(np.mean(residual), 0.0, atol=0.001)
        assert_allclose(np.std(residual), 0.015, atol=0.01)

    def test_fit_ellipsesample_2(self):
        # Initial guess is rounder than actual image.
        sample = EllipseSample(self.data1, 40.0, ellipticity=0.1)
        s = sample.extract()

        harmonics = _fit_first_and_second_harmonics(s[0], s[2])
        y0, a1, b1, a2, b2 = harmonics[0]

        assert_allclose(y0, 188.686, atol=0.001)
        assert_allclose(a1, 0.000633, atol=0.001)
        assert_allclose(b1, 0.00692, atol=0.001)
        assert_allclose(a2, -0.000215, atol=0.001)
        assert_allclose(b2, 10.153, atol=0.001)

    def test_fit_ellipsesample_3(self):
        # Initial guess for center is offset.
        sample = EllipseSample(self.data1, x0=220.0, y0=210.0, sma=40.0)
        s = sample.extract()

        harmonics = _fit_first_and_second_harmonics(s[0], s[2])
        y0, a1, b1, a2, b2 = harmonics[0]

        assert_allclose(y0, 152.660, atol=0.001)
        assert_allclose(a1, 55.338, atol=0.001)
        assert_allclose(b1, 33.091, atol=0.001)
        assert_allclose(a2, 33.036, atol=0.001)
        assert_allclose(b2, -14.306, atol=0.001)

    def test_fit_ellipsesample_4(self):
        sample = EllipseSample(self.data2, 40.0, ellipticity=0.4)
        s = sample.extract()

        harmonics = _fit_first_and_second_harmonics(s[0], s[2])
        y0, a1, b1, a2, b2 = harmonics[0]

        assert_allclose(y0, 245.119, atol=0.001)
        assert_allclose(a1, -0.000755, atol=0.001)
        assert_allclose(b1, -0.0179, atol=0.001)
        assert_allclose(a2, 28.786, atol=0.001)
        assert_allclose(b2, -63.144, atol=0.001)

    def test_fit_upper_harmonics(self):
        data = make_test_image(noise=1.0e-10, seed=0)
        sample = EllipseSample(data, 40)
        fitter = _EllipseFitter(sample)
        iso = fitter.fit(maxiters=400)

        assert_allclose(iso.a3, 7.160e-7, atol=1.0e-8)
        assert_allclose(iso.b3, -1.685e-6, atol=1.0e-8)
        assert_allclose(iso.a4, 4.364e-6, atol=1.0e-8)
        assert_allclose(iso.b4, -4.731e-5, atol=1.0e-7)

        assert_allclose(iso.a3_err, 8.156e-6, atol=1.0e-7)
        assert_allclose(iso.b3_err, 8.121e-6, atol=1.0e-7)
        assert_allclose(iso.a4_err, 7.500e-6, atol=1.0e-7)
        assert_allclose(iso.b4_err, 7.472e-6, atol=1.0e-7)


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
    geometry = EllipseGeometry(x0=75, y0=75, sma=20, ellipticity=0.9,
                               orientation=angle * u.rad)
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
    complete = isolist.n_flagged[30:] == 0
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

    geometry = EllipseGeometry(x0=100, y0=100, sma=20, ellipticity=eps,
                               orientation=pa * u.rad)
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
    geometry = EllipseGeometry(x0=256.0, y0=256.0, sma=220.0,
                               ellipticity=0.2, orientation=0.0 * u.rad)
    ellipse = Ellipse(np.ma.masked_array(data, mask=mask), geometry=geometry)
    isophote = ellipse.fit_isophote(220.0)

    assert isophote.n_data >= 6
    for name in ('x0_err', 'y0_err', 'ellipticity_err', 'orientation_err'):
        value = getattr(isophote, name)
        assert np.isfinite(value)
        assert value > 0


def test_harmonic_fit_singular():
    """
    Test that the covariance matrix is None for a singular fit.
    """
    phi = np.zeros(10)
    coeffs, covariance = _fit_first_and_second_harmonics(phi,
                                                         np.arange(10.0))
    assert coeffs.shape == (5,)
    assert covariance is None


def test_harmonic_functions_deprecated():
    phi = np.linspace(0.0, 2.0 * np.pi, 20, endpoint=False)
    coeffs = np.array([1.0, 0.1, 0.2, 0.3, 0.4])
    match = "The 'first_and_second_harmonic_function' function was"
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        values = harmonics.first_and_second_harmonic_function(phi, coeffs)
    match = "The 'fit_first_and_second_harmonics' function was"
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        fit_coeffs, _ = harmonics.fit_first_and_second_harmonics(phi,
                                                                 values)
    assert_allclose(fit_coeffs, coeffs, atol=1.0e-10)
    match = "The 'fit_upper_harmonic' function was"
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        fit_coeffs, _ = harmonics.fit_upper_harmonic(phi, values, 3)
    assert fit_coeffs.shape == (3,)
