# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the models module.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.modeling.fitting import TRFLSQFitter
from astropy.modeling.models import Sersic2D
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.special import gamma, gammaincinv

from photutils.psf import GaussianPSF
from photutils.simulation import SersicSource


@pytest.mark.parametrize('n', [0.5, 1, 2.5, 4, 6])
def test_sersic_flux(n):
    """
    Test that the integral of a circular profile is the flux and that
    half of the flux is within r_eff.
    """
    r_eff = 3.0
    model = SersicSource(flux=100, r_eff=r_eff, n=n)

    def integrand(t):
        # The substitution r = r_eff * t**n makes the integrand smooth
        r = r_eff * t**n
        return 2 * np.pi * r * model(r, 0.0) * r_eff * n * t**(n - 1)

    half, _ = quad(integrand, 0, 1)
    outer, _ = quad(integrand, 1, np.inf)
    assert_allclose(half, 50, rtol=1e-8)
    assert_allclose(half + outer, 100, rtol=1e-8)


def test_sersic_matches_sersic2d():
    """
    Test that the model equals Sersic2D with the computed amplitude, and
    that a float theta is in degrees.
    """
    rng = np.random.default_rng(0)
    x = rng.uniform(-10, 10, 100)
    y = rng.uniform(-10, 10, 100)
    flux, r_eff, n, ellip = 50, 2.5, 3.2, 0.3
    b_n = gammaincinv(2 * n, 0.5)
    amplitude = flux / (2 * np.pi * n * gamma(2 * n) * np.exp(b_n)
                        * b_n**(-2 * n) * r_eff**2 * (1 - ellip))
    kwargs = {'x_0': 0.7, 'y_0': -0.4, 'r_eff': r_eff, 'n': n,
              'ellip': ellip}
    expected = Sersic2D(amplitude=amplitude, theta=np.radians(35),
                        **kwargs)(x, y)
    for theta in (35, 35 * u.deg, np.radians(35) * u.rad):
        model = SersicSource(flux=flux, theta=theta, **kwargs)
        assert_allclose(model(x, y), expected, rtol=1e-13)


def test_sersic_gaussian():
    """
    Test that the profile with n=0.5 is a Gaussian whose FWHM is twice
    r_eff, with the same theta convention.
    """
    yy, xx = np.mgrid[:21, :21]
    model = SersicSource(flux=10, x_0=10.2, y_0=9.7, r_eff=3, n=0.5,
                         ellip=0.4, theta=20)
    expected = GaussianPSF(flux=10, x_0=10.2, y_0=9.7, x_fwhm=6, y_fwhm=3.6,
                           theta=20)
    assert_allclose(model(xx, yy), expected(xx, yy), rtol=1e-12)


def test_sersic_bounding_box():
    """
    Test the default and keyword bounding box half-widths.
    """
    model = SersicSource(x_0=5, y_0=-2, r_eff=2.5)
    bbox = model.bounding_box.bounding_box()
    assert_allclose(bbox, [(-27, 23), (-20, 30)])
    assert_allclose(model.bounding_box(factor=5), [(-14.5, 10.5),
                                                   (-7.5, 17.5)])


def test_sersic_units():
    """
    Test that the units of flux propagate to the output.
    """
    x = np.array([0.0, 1.0, 2.0])
    result = SersicSource(flux=10 * u.nJy, r_eff=2, n=2)(x, 0 * x)
    assert result.unit == u.nJy
    expected = SersicSource(flux=10, r_eff=2, n=2)(x, 0 * x)
    assert_allclose(result.value, expected)

    # The output has the units of flux also if the positions have units
    model = SersicSource(flux=10 * u.nJy, x_0=0 * u.arcsec, y_0=0 * u.arcsec,
                         r_eff=2 * u.arcsec, n=2)
    result = model(x * u.arcsec, 0 * x * u.arcsec)
    assert result.unit == u.nJy
    assert_allclose(result.value, expected)


@pytest.mark.parametrize('xy_unit', [None, u.arcsec])
def test_sersic_fit_units(xy_unit):
    """
    Test fitting data with units.
    """
    scale = 1 if xy_unit is None else xy_unit
    yy, xx = np.mgrid[:31, :31] * scale
    kwargs = {'r_eff': 4 * scale, 'ellip': 0.3, 'theta': 30}
    model = SersicSource(flux=100 * u.nJy, x_0=15.2 * scale,
                         y_0=14.7 * scale, **kwargs)
    init = SersicSource(flux=80 * u.nJy, x_0=15 * scale, y_0=15 * scale,
                        **kwargs)
    fit = TRFLSQFitter()(init, xx, yy, model(xx, yy))
    assert fit.flux.unit == u.nJy
    assert_allclose(fit.parameters, model.parameters, rtol=1e-6)


def test_sersic_fit_mixed_units():
    model = SersicSource(flux=1 * u.nJy)
    match = "Units of 'x' and 'y' inputs should match"
    with pytest.raises(u.UnitsError, match=match):
        model._parameter_units_for_data_units({'x': u.arcsec, 'y': u.pix},
                                              {'z': u.nJy})
