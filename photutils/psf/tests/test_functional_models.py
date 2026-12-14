# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the functional_models module.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.modeling.fitting import TRFLSQFitter
from astropy.stats import gaussian_fwhm_to_sigma
from numpy.testing import assert_allclose
from scipy.special import erf

from photutils.psf import (AiryDiskPRF, AiryDiskPSF, CircularGaussianPRF,
                           CircularGaussianPSF, CircularGaussianSigmaPRF,
                           GaussianPRF, GaussianPSF, MoffatPRF, MoffatPSF,
                           functional_models)


def make_gaussian_models(name):
    flux = 71.4
    x_0 = 24.3
    y_0 = 25.2
    x_fwhm = 10.1
    y_fwhm = 5.82
    theta = 21.7
    flux_i = 50
    x_0_i = 20
    y_0_i = 30
    x_fwhm_i = 15
    y_fwhm_i = 8
    theta_i = 31
    if name == 'GaussianPSF':
        model = GaussianPSF(flux=flux, x_0=x_0, y_0=y_0, x_fwhm=x_fwhm,
                            y_fwhm=y_fwhm, theta=theta)
        model_init = GaussianPSF(flux=flux_i, x_0=x_0_i, y_0=y_0_i,
                                 x_fwhm=x_fwhm_i, y_fwhm=y_fwhm_i,
                                 theta=theta_i)
    elif name == 'GaussianPRF':
        model = GaussianPRF(flux=flux, x_0=x_0, y_0=y_0, x_fwhm=x_fwhm,
                            y_fwhm=y_fwhm, theta=theta)
        model_init = GaussianPRF(flux=flux_i, x_0=x_0_i, y_0=y_0_i,
                                 x_fwhm=x_fwhm_i, y_fwhm=y_fwhm_i,
                                 theta=theta_i)
    elif name == 'CircularGaussianPSF':
        model = CircularGaussianPSF(flux=flux, x_0=x_0, y_0=y_0, fwhm=x_fwhm)
        model_init = CircularGaussianPSF(flux=flux_i, x_0=x_0_i, y_0=y_0_i,
                                         fwhm=x_fwhm_i)
    elif name == 'CircularGaussianPRF':
        model = CircularGaussianPRF(flux=flux, x_0=x_0, y_0=y_0, fwhm=x_fwhm)
        model_init = CircularGaussianPRF(flux=flux_i, x_0=x_0_i, y_0=y_0_i,
                                         fwhm=x_fwhm_i)
    elif name == 'CircularGaussianSigmaPRF':
        model = CircularGaussianSigmaPRF(flux=flux, x_0=x_0, y_0=y_0,
                                         sigma=x_fwhm / 2.35)
        model_init = CircularGaussianSigmaPRF(flux=flux_i, x_0=x_0_i,
                                              y_0=y_0_i, sigma=x_fwhm_i / 2.35)
    else:
        msg = 'invalid model name'
        raise ValueError(msg)

    return model, model_init


def gaussian_tests(name, use_units):
    model, model_init = make_gaussian_models(name)
    fixed_types = ('fwhm', 'sigma', 'theta')
    for param in model.param_names:
        for fixed_type in fixed_types:
            if fixed_type in param:
                tparam = getattr(model_init, param)
                tparam.fixed = False

    yy, xx = np.mgrid[0:51, 0:51]

    if use_units:
        unit = u.m
        xx <<= unit
        yy <<= unit

        unit_params = ('x_0', 'y_0', 'x_fwhm', 'y_fwhm', 'fwhm', 'sigma')
        for param in model.param_names:
            if param in unit_params:
                tparam = getattr(model, param)
                tparam <<= unit
                setattr(model, param, tparam)
        if 'theta' in model.param_names:
            model.theta = model.theta.value * u.deg

    elliptical = 'x_fwhm' in model.param_names

    data = model(xx, yy)
    if use_units:
        data = data.value
    assert_allclose(data.sum(), model.flux.value)
    if elliptical:
        assert_allclose(model.x_sigma, model.x_fwhm * gaussian_fwhm_to_sigma)
        assert_allclose(model.y_sigma, model.y_fwhm * gaussian_fwhm_to_sigma)

        xsigma = model.x_sigma
        ysigma = model.y_sigma
        if isinstance(xsigma, u.Quantity):
            xsigma = xsigma.value
            ysigma = ysigma.value
        assert_allclose(model.amplitude * (2 * np.pi * xsigma * ysigma),
                        model.flux)
    else:
        assert_allclose(model.sigma, model.fwhm * gaussian_fwhm_to_sigma)

        sigma = model.sigma
        if isinstance(sigma, u.Quantity):
            sigma = sigma.value
        assert_allclose(model.amplitude * (2 * np.pi * sigma**2), model.flux)

    fitter = TRFLSQFitter()
    fit_model = fitter(model_init, xx, yy, data)
    assert_allclose(fit_model.x_0.value, model.x_0.value, rtol=1e-5)
    assert_allclose(fit_model.y_0.value, model.y_0.value, rtol=1e-5)
    if elliptical:
        assert_allclose(fit_model.x_fwhm.value, model.x_fwhm.value)
        assert_allclose(fit_model.y_fwhm.value, model.y_fwhm.value)
        assert_allclose(fit_model.theta.value, model.theta.value)
    elif name == 'CircularGaussianSigmaPRF':
        assert_allclose(fit_model.sigma.value, model.sigma.value)
    else:
        assert_allclose(fit_model.fwhm.value, model.fwhm.value)

    # Test the model derivatives
    fit_model2 = fitter(model_init, xx, yy, data, estimate_jacobian=True)
    assert_allclose(fit_model2.x_0, fit_model.x_0)
    assert_allclose(fit_model2.y_0, fit_model.y_0)
    if elliptical:
        assert_allclose(fit_model2.x_fwhm, fit_model.x_fwhm)
        assert_allclose(fit_model2.y_fwhm, fit_model.y_fwhm)
        assert_allclose(fit_model2.theta, fit_model.theta)
    else:
        assert_allclose(fit_model2.fwhm, fit_model.fwhm)

    if use_units and 'Circular' not in name:
        model.y_0 = model.y_0.value * u.s
        yy = yy.value * u.s
        match = 'Units .* inputs should match'
        with pytest.raises(u.UnitsError, match=match):
            fitter(model_init, xx, yy, data)


@pytest.mark.parametrize('name', ['GaussianPSF', 'CircularGaussianPSF'])
@pytest.mark.parametrize('use_units', [False, True])
def test_gaussian_psfs(name, use_units):
    gaussian_tests(name, use_units)


@pytest.mark.parametrize('name', ['GaussianPRF', 'CircularGaussianPRF',
                                  'CircularGaussianSigmaPRF'])
@pytest.mark.parametrize('use_units', [False, True])
def test_gaussian_prfs(name, use_units):
    gaussian_tests(name, use_units)


class TestFitDeriv:
    """
    Tests of the analytic model derivatives against numerical
    derivatives.
    """

    # Define (x, y) coordinates spanning the model peak
    yy, xx = np.mgrid[20:30, 19:29]
    xx = xx.astype(float)
    yy = yy.astype(float)

    gaussian_params = (71.4, 24.3, 25.2, 10.1, 5.82, 21.7)
    circular_params = (71.4, 24.3, 25.2, 10.1)

    def numerical_deriv(self, model, params, index, *, step=1e-6):
        """
        Calculate the central-difference derivative of a model with
        respect to a single parameter.

        Parameters
        ----------
        model : `~astropy.modeling.Fittable2DModel`
            The model to evaluate.

        params : tuple
            The model parameter values.

        index : int
            The index of the parameter to differentiate.

        step : float, optional
            The parameter step size.

        Returns
        -------
        result : `~numpy.ndarray`
            The numerical partial derivative.
        """
        params_hi = list(params)
        params_lo = list(params)
        params_hi[index] += step
        params_lo[index] -= step
        data_hi = model.evaluate(self.xx, self.yy, *params_hi)
        data_lo = model.evaluate(self.xx, self.yy, *params_lo)
        return (data_hi - data_lo) / (2.0 * step)

    @pytest.mark.parametrize(('model_class', 'params'),
                             [(GaussianPSF, gaussian_params),
                              (CircularGaussianPSF, circular_params),
                              (CircularGaussianPRF, circular_params),
                              (CircularGaussianSigmaPRF, circular_params),
                              (MoffatPSF, (71.4, 24.3, 25.2, 8.1, 7.2)),
                              (MoffatPSF, (71.4, 24.0, 25.0, 0.9, 1.5)),
                              (AiryDiskPSF, (71.4, 24.3, 25.2, 5.3)),
                              (AiryDiskPSF, (71.4, 24.0, 25.0, 1.1))])
    def test_fit_deriv(self, model_class, params):
        model = model_class()
        derivs = model.fit_deriv(self.xx, self.yy, *params)
        assert len(derivs) == len(params)

        for index in range(len(params)):
            numerical = self.numerical_deriv(model, params, index)
            assert_allclose(derivs[index], numerical, rtol=1e-5, atol=1e-9)

    def test_circular_fwhm_deriv(self):
        """
        Test that the circular Gaussian FWHM derivative is the sum of
        the x and y FWHM derivatives of the elliptical Gaussian model.
        """
        flux, x_0, y_0, fwhm = self.circular_params
        circular = CircularGaussianPSF.fit_deriv(self.xx, self.yy, flux,
                                                 x_0, y_0, fwhm)
        elliptical = GaussianPSF.fit_deriv(self.xx, self.yy, flux, x_0, y_0,
                                           fwhm, fwhm, 0.0)
        assert_allclose(circular[3], elliptical[3] + elliptical[4])

    def test_gaussian_fit_deriv_quantity_theta(self):
        """
        Test that the GaussianPSF derivatives are the same for a theta
        input in degrees and as an angular Quantity.
        """
        params = self.gaussian_params
        theta = params[-1]
        derivs = GaussianPSF.fit_deriv(self.xx, self.yy, *params)
        derivs_quantity = GaussianPSF.fit_deriv(
            self.xx, self.yy, *params[:-1], np.deg2rad(theta) * u.rad)
        for deriv, deriv_quantity in zip(derivs, derivs_quantity,
                                         strict=True):
            assert_allclose(deriv_quantity, deriv)

    def test_gaussian_fit_deriv_zero_flux(self):
        """
        Test that the flux derivative is finite when the flux is zero.
        """
        derivs = GaussianPSF.fit_deriv(1.0, 1.0, 0.0, 0.0, 0.0, 2.0,
                                       3.0, 10.0)
        assert np.isfinite(derivs[0])

    @pytest.mark.parametrize('params', [
        gaussian_params,
        (71.4, 24.3, 25.2, 1.0, 1.4, 45.0),
        (71.4, 24.5, 24.5, 0.8, 2.4, -60.0),
        (71.4, 24.0, 25.0, 2.0, 3.0, 0.0),
        (71.4, 24.3, 25.2, 3.0, 1.2, 90.0),
        (71.4, 24.3, 25.2, 2.0, 2.0, 30.0),
    ])
    def test_gaussian_prf_fit_deriv(self, params):
        """
        Test the GaussianPRF derivatives for undersampled, rotated, and
        unrotated Gaussians, including sources on a pixel corner and at
        a pixel center.

        The step of the numerical derivative is larger than for the
        other models because the rotated model is a difference of
        terms of order unity, which leaves rounding noise in a
        difference over a very small step.
        """
        model = GaussianPRF()
        derivs = model.fit_deriv(self.xx, self.yy, *params)
        assert len(derivs) == len(params)
        for index in range(len(params)):
            assert derivs[index].shape == self.xx.shape
            numerical = self.numerical_deriv(model, params, index,
                                             step=1e-4)
            assert_allclose(derivs[index], numerical, rtol=1e-5, atol=1e-8)

    @pytest.mark.parametrize('fwhm', [0.9, 2.1])
    def test_circular_prf_fit_deriv(self, fwhm):
        """
        Test the derivatives of the circular Gaussian PRF models,
        including an undersampled Gaussian.
        """
        params = (71.4, 24.5, 25.2, fwhm)
        sigma_params = (*params[:3], fwhm * gaussian_fwhm_to_sigma)
        for model, model_params in ((CircularGaussianPRF(), params),
                                    (CircularGaussianSigmaPRF(),
                                     sigma_params)):
            derivs = model.fit_deriv(self.xx, self.yy, *model_params)
            for index in range(len(model_params)):
                numerical = self.numerical_deriv(model, model_params, index)
                assert_allclose(derivs[index], numerical, rtol=1e-5,
                                atol=1e-8)

    def test_circular_prf_fwhm_deriv(self):
        """
        Test that the circular Gaussian PRF FWHM derivative is the sum
        of the x and y FWHM derivatives of the elliptical Gaussian PRF.
        """
        flux, x_0, y_0, fwhm = self.circular_params
        circular = CircularGaussianPRF.fit_deriv(self.xx, self.yy, flux,
                                                 x_0, y_0, fwhm)
        elliptical = GaussianPRF.fit_deriv(self.xx, self.yy, flux, x_0, y_0,
                                           fwhm, fwhm, 0.0)
        assert_allclose(circular[3], elliptical[3] + elliptical[4])
        for index in range(3):
            assert_allclose(circular[index], elliptical[index])

    def test_gaussian_prf_fit_deriv_theta_quantity(self):
        """
        Test that a Quantity theta gives the same derivatives as a
        float theta in degrees.
        """
        params = (71.4, 24.3, 25.2, 2.0, 3.0)
        derivs1 = GaussianPRF.fit_deriv(self.xx, self.yy, *params, 30.0)
        derivs2 = GaussianPRF.fit_deriv(self.xx, self.yy, *params,
                                        30.0 * u.deg)
        for deriv1, deriv2 in zip(derivs1, derivs2, strict=True):
            assert_allclose(deriv1, deriv2)

    @pytest.mark.parametrize(('model_class', 'params'), [
        (GaussianPRF, (0.0, 0.0, 0.0, 2.0, 3.0, 10.0)),
        (CircularGaussianPRF, (0.0, 0.0, 0.0, 2.0)),
        (CircularGaussianSigmaPRF, (0.0, 0.0, 0.0, 2.0)),
    ])
    def test_prf_fit_deriv_zero_flux(self, model_class, params):
        """
        Test that the flux derivative is the model for unit flux when
        the flux is zero.
        """
        derivs = model_class.fit_deriv(1.0, 1.0, *params)
        expected = model_class().evaluate(1.0, 1.0, 1.0, *params[1:])
        assert_allclose(derivs[0], expected)
        assert derivs[0] > 0

    def test_airy_fit_deriv_at_peak(self):
        """
        Test that the Airy disk derivatives are finite at the peak,
        where the Bessel function ratios take their limiting values.
        """
        params = (2.0, 0.0, 0.0, 2.0)
        derivs = AiryDiskPSF.fit_deriv(0.0, 0.0, *params)
        peak = AiryDiskPSF(flux=1.0, radius=2.0)(0.0, 0.0)
        assert_allclose(derivs[0], peak)
        assert_allclose(derivs[1:3], 0.0)
        # The peak scales as radius**-2
        assert_allclose(derivs[3], -2.0 * 2.0 * peak / 2.0)

    @pytest.mark.parametrize('offset', [1.0e-170, 1.0e-8, 0.19, 0.2])
    def test_airy_fit_deriv_near_peak(self, offset):
        """
        Test the Airy disk derivatives close to the peak, including an
        offset whose square underflows and offsets on either side of
        the radius where the Bessel function ratio changes from its
        power series to the recurrence.
        """
        params = (71.4, 0.0, 0.0, 2.0)
        model = AiryDiskPSF()
        derivs = AiryDiskPSF.fit_deriv(offset, 0.0, *params)
        step = 1.0e-6
        for index in range(len(params)):
            params_hi = list(params)
            params_lo = list(params)
            params_hi[index] += step
            params_lo[index] -= step
            numerical = (model.evaluate(offset, 0.0, *params_hi)
                         - model.evaluate(offset, 0.0, *params_lo)) / (
                             2.0 * step)
            assert_allclose(derivs[index], numerical, rtol=1e-6, atol=1e-8)

    def test_moffat_fit_deriv_beta_one(self):
        """
        Test that the Moffat derivatives are finite at beta = 1, where
        the normalized profile is zero everywhere.
        """
        derivs = MoffatPSF.fit_deriv(self.xx, self.yy, 71.4, 24.3, 25.2,
                                     2.0, 1.0)
        for deriv in derivs[:4]:
            assert_allclose(deriv, 0.0)
        assert np.all(derivs[4] > 0)

    def test_gaussian_prf_fit_free_shape(self):
        """
        Test fitting an undersampled rotated Gaussian PRF with free
        shape parameters using the analytic derivatives.
        """
        model = GaussianPRF(flux=71.4, x_0=12.3, y_0=11.8, x_fwhm=1.6,
                            y_fwhm=2.7, theta=33.0)
        yy, xx = np.mgrid[0:25, 0:25]
        data = model(xx, yy)

        model_init = GaussianPRF(flux=60.0, x_0=12.0, y_0=12.0, x_fwhm=2.0,
                                 y_fwhm=2.5, theta=20.0)
        for name in ('x_fwhm', 'y_fwhm', 'theta'):
            getattr(model_init, name).fixed = False
        fitter = TRFLSQFitter()
        fit_model = fitter(model_init, xx, yy, data)
        assert_allclose(fit_model.parameters, model.parameters, rtol=1e-6)

    def test_circular_fit_free_fwhm(self):
        """
        Test fitting a circular Gaussian with a free FWHM using the
        analytic derivatives.
        """
        model = CircularGaussianPSF(flux=71.4, x_0=24.3, y_0=25.2, fwhm=6.1)
        yy, xx = np.mgrid[0:51, 0:51]
        data = model(xx, yy)

        model_init = CircularGaussianPSF(flux=50.0, x_0=23.0, y_0=27.0,
                                         fwhm=8.0)
        model_init.fwhm.fixed = False
        fitter = TRFLSQFitter()
        fit_model = fitter(model_init, xx, yy, data)
        assert_allclose(fit_model.flux.value, model.flux.value, rtol=1e-6)
        assert_allclose(fit_model.fwhm.value, model.fwhm.value, rtol=1e-6)


def test_gaussian_prf_theta_quantity():
    """
    Test that a float theta (degrees) and an equivalent Quantity theta
    give the same model values.
    """
    assert_allclose(GaussianPRF(theta=30.0)(1.0, 2.0),
                    GaussianPRF(theta=30 * u.deg)(1.0, 2.0))


def test_circular_prf_fwhm_sigma_equivalence():
    """
    Test that CircularGaussianPRF and CircularGaussianSigmaPRF give
    identical values for equivalent widths.
    """
    fwhm = 2.7
    model1 = CircularGaussianPRF(fwhm=fwhm)
    model2 = CircularGaussianSigmaPRF(sigma=fwhm * gaussian_fwhm_to_sigma)
    yy, xx = np.mgrid[-5:6, -5:6]
    assert_allclose(model1(xx, yy), model2(xx, yy))


def test_gaussian_prf_matches_analytic_integral():
    """
    Test that GaussianPRF at theta=0 equals the erf-based analytic
    pixel integral of GaussianPSF.
    """
    flux = 71.4
    x_0 = 0.3
    y_0 = -0.6
    x_fwhm = 2.0
    y_fwhm = 3.0
    model = GaussianPRF(flux=flux, x_0=x_0, y_0=y_0, x_fwhm=x_fwhm,
                        y_fwhm=y_fwhm)
    yy, xx = np.mgrid[-5:6, -5:6]

    x_sigma = x_fwhm * gaussian_fwhm_to_sigma
    y_sigma = y_fwhm * gaussian_fwhm_to_sigma
    dx = xx - x_0
    dy = yy - y_0
    expected = (flux / 4.0
                * ((erf((dx + 0.5) / (np.sqrt(2) * x_sigma))
                    - erf((dx - 0.5) / (np.sqrt(2) * x_sigma)))
                   * (erf((dy + 0.5) / (np.sqrt(2) * y_sigma))
                      - erf((dy - 0.5) / (np.sqrt(2) * y_sigma)))))
    assert_allclose(model(xx, yy), expected)


def _numerical_pixel_integral(model, xx, yy, *, n_sub=101):
    """
    Integrate a model over the unit pixels centered at the input
    positions with the midpoint rule.
    """
    offsets = (np.arange(n_sub) + 0.5) / n_sub - 0.5
    xsub = xx[:, :, np.newaxis, np.newaxis] + offsets
    ysub = yy[:, :, np.newaxis, np.newaxis] + offsets[:, np.newaxis]
    return model(xsub, ysub).mean(axis=(2, 3))


class TestGaussianPRFRotated:
    @pytest.mark.parametrize('theta', [17.0, 30.0, 45.0, 90.0, 135.0, -20.0])
    @pytest.mark.parametrize(('x_fwhm', 'y_fwhm'),
                             [(1.0, 1.4), (0.6, 1.8), (3.0, 1.5)])
    @pytest.mark.parametrize(('x_0', 'y_0'),
                             [(0.37, -0.13), (0.5, 0.5), (0.5, 0.0),
                              (0.0, 0.0)])
    def test_matches_pixel_integral(self, theta, x_fwhm, y_fwhm, x_0, y_0):
        """
        Test that the model is the integral of the rotated GaussianPSF
        over the axis-aligned pixels.

        The source positions include pixel corners and edges, where
        the standardized pixel-edge coordinates are exactly zero.
        """
        params = {'flux': 3.2, 'x_0': x_0, 'y_0': y_0, 'x_fwhm': x_fwhm,
                  'y_fwhm': y_fwhm, 'theta': theta}
        yy, xx = np.mgrid[-6:7, -6:7]
        expected = _numerical_pixel_integral(GaussianPSF(**params), xx, yy)
        result = GaussianPRF(**params)(xx, yy)
        assert_allclose(result, expected, atol=5e-5 * expected.max())

    @pytest.mark.parametrize('theta', [30.0, 45.0, 73.0])
    def test_flux_conservation(self, theta):
        """
        Test that an undersampled rotated model conserves flux at any
        subpixel position and is never negative.
        """
        yy, xx = np.mgrid[-25:26, -25:26]
        for x_0, y_0 in [(0, 0), (0.5, 0), (0.5, 0.5), (0.37, -0.13)]:
            model = GaussianPRF(x_0=x_0, y_0=y_0, x_fwhm=1.0, y_fwhm=1.4,
                                theta=theta)
            data = model(xx, yy)
            assert_allclose(data.sum(), 1.0, rtol=1e-12)
            assert np.all(data >= 0)

    def test_equal_widths(self):
        """
        Test that the rotation has no effect for equal widths.
        """
        yy, xx = np.mgrid[-5:6, -5:6]
        model1 = GaussianPRF(x_0=0.2, y_0=0.3, x_fwhm=2, y_fwhm=2, theta=37)
        model2 = CircularGaussianPRF(x_0=0.2, y_0=0.3, fwhm=2)
        assert_allclose(model1(xx, yy), model2(xx, yy), rtol=1e-12)

    def test_right_angle(self):
        """
        Test that a rotation by 90 degrees swaps the widths.
        """
        yy, xx = np.mgrid[-5:6, -5:6]
        model1 = GaussianPRF(x_0=0.2, y_0=0.3, x_fwhm=2, y_fwhm=3, theta=90)
        model2 = GaussianPRF(x_0=0.2, y_0=0.3, x_fwhm=3, y_fwhm=2, theta=0)
        assert_allclose(model1(xx, yy), model2(xx, yy), rtol=1e-12)

    def test_small_angle_continuity(self):
        """
        Test that the values are continuous between the separable and
        rotated evaluations.
        """
        yy, xx = np.mgrid[-5:6, -5:6]
        model1 = GaussianPRF(x_0=0.2, y_0=0.3, x_fwhm=2, y_fwhm=3, theta=0)
        model2 = GaussianPRF(x_0=0.2, y_0=0.3, x_fwhm=2, y_fwhm=3,
                             theta=1e-9)
        assert_allclose(model1(xx, yy), model2(xx, yy), atol=1e-11)

    @pytest.mark.parametrize(('x_0', 'y_0'), [(0.37, -0.13),
                                              (4012.37, 3011.81)])
    @pytest.mark.parametrize('layout', ['grid', 'flat', 'holes', 'offset'])
    def test_shared_corners(self, x_0, y_0, layout):
        """
        Test that pixels on a pixel grid, whose shared corners are
        evaluated once, give the same values as pixels evaluated one at
        a time.

        The layouts are a 2D grid, a flattened grid, a shuffled list of
        pixels with some missing, and a grid offset by a fraction of a
        pixel.
        """
        model = GaussianPRF(flux=3.2, x_0=x_0, y_0=y_0, x_fwhm=1.1,
                            y_fwhm=2.3, theta=33.0)
        yy, xx = np.mgrid[-6:7, -8:9]
        xx = xx + np.floor(x_0)
        yy = yy + np.floor(y_0)
        if layout == 'flat':
            xx = xx.ravel()
            yy = yy.ravel()
        elif layout == 'holes':
            rng = np.random.default_rng(0)
            keep = rng.permutation(xx.size)[:150]
            xx = xx.ravel()[keep]
            yy = yy.ravel()[keep]
        elif layout == 'offset':
            xx = xx + 0.5
            yy = yy + 0.25

        result = model(xx, yy)
        expected = np.array([model(xval, yval) for xval, yval
                             in zip(xx.ravel(), yy.ravel(), strict=True)])
        assert result.shape == xx.shape
        assert_allclose(result.ravel(), expected, rtol=1e-12, atol=1e-15)
        assert expected.max() > 0.1

    def test_not_on_pixel_grid(self):
        """
        Test positions that are not on a grid with a spacing of one
        pixel, and positions too sparse to share corners.
        """
        params = {'flux': 3.2, 'x_0': 0.37, 'y_0': -0.13, 'x_fwhm': 1.1,
                  'y_fwhm': 2.3, 'theta': 33.0}
        model = GaussianPRF(**params)
        yy, xx = np.mgrid[-6:7, -6:7]
        xx = 0.5 * xx
        yy = 0.5 * yy
        expected = _numerical_pixel_integral(GaussianPSF(**params), xx, yy)
        assert_allclose(model(xx, yy), expected, atol=5e-5 * expected.max())

        yy, xx = np.mgrid[-6:7:4, -6:7:4]
        expected = _numerical_pixel_integral(GaussianPSF(**params), xx, yy)
        assert_allclose(model(xx, yy), expected, atol=5e-5 * expected.max())

    @pytest.mark.parametrize('value', [np.nan, np.inf])
    def test_non_finite_position(self, value):
        """
        Test that a nonfinite position gives NaN for that pixel only.
        """
        model = GaussianPRF(x_0=4.3, y_0=0.2, x_fwhm=1.1, y_fwhm=2.3,
                            theta=33.0)
        xx = np.arange(10.0)
        yy = np.zeros(10)
        expected = model(xx, yy)
        xx[2] = value
        result = model(xx, yy)
        assert np.isnan(result[2])
        assert_allclose(np.delete(result, 2), np.delete(expected, 2),
                        rtol=1e-12)

    def test_model_set(self):
        """
        Test that a model set with rotated and unrotated members gives
        the same values as the individual models.
        """
        yy, xx = np.mgrid[-5:6, -5:6]
        thetas = [0.0, 30.0]
        model_set = GaussianPRF(flux=[1.0, 2.0], x_0=[0.2, 0.7],
                                y_0=[0.3, -0.1], x_fwhm=[2.0, 2.0],
                                y_fwhm=[3.0, 3.0], theta=thetas, n_models=2)
        result = model_set(xx, yy, model_set_axis=False)
        for index, theta in enumerate(thetas):
            model = GaussianPRF(flux=model_set.flux.value[index],
                                x_0=model_set.x_0.value[index],
                                y_0=model_set.y_0.value[index], x_fwhm=2.0,
                                y_fwhm=3.0, theta=theta)
            assert_allclose(result[index], model(xx, yy), rtol=1e-12,
                            atol=1e-15)

    def test_units(self):
        """
        Test that a rotated model with units gives the same values as
        the model without units.
        """
        yy, xx = np.mgrid[-5:6, -5:6]
        model1 = GaussianPRF(flux=3, x_0=0.2, y_0=0.3, x_fwhm=2, y_fwhm=3,
                             theta=30)
        model2 = GaussianPRF(flux=3 * u.Jy, x_0=0.2 * u.pix, y_0=0.3 * u.pix,
                             x_fwhm=2 * u.pix, y_fwhm=3 * u.pix,
                             theta=30 * u.deg)
        result = model2(xx * u.pix, yy * u.pix)
        assert result.unit == u.Jy
        assert_allclose(result.value, model1(xx, yy), rtol=1e-12)


def test_gaussian_prf_sums():
    """
    Test that subpixel accuracy of Gaussian PRFs by checking the sum of
    pixels.
    """
    model1 = GaussianPRF(x_0=0, y_0=0, x_fwhm=0.001, y_fwhm=0.001)
    model2 = CircularGaussianPRF(x_0=0, y_0=0, fwhm=0.001)
    model3 = CircularGaussianSigmaPRF(x_0=0, y_0=0, sigma=0.001)
    yy, xx = np.mgrid[-10:11, -10:11]
    for model in (model1, model2, model3):
        assert_allclose(model(xx, yy).sum(), 1.0)


def test_gaussian_bounding_boxes():
    model1 = GaussianPSF(x_0=0, y_0=0, x_fwhm=2, y_fwhm=3)
    model2 = GaussianPRF(x_0=0, y_0=0, x_fwhm=2, y_fwhm=3)
    xbbox = (-4.6712699, 4.6712699)
    ybbox = (-7.0069049, 7.0069048)
    for model in (model1, model2):
        assert_allclose(model.bounding_box, (xbbox, ybbox))

    model3 = CircularGaussianPSF(x_0=0, y_0=0, fwhm=2)
    model4 = CircularGaussianPRF(x_0=0, y_0=0, fwhm=2)
    for model in (model3, model4):
        assert_allclose(model.bounding_box, (xbbox, xbbox))

    model5 = CircularGaussianSigmaPRF(x_0=0, y_0=0, sigma=2)
    assert_allclose(model5.bounding_box, ((-11, 11), (-11, 11)))


@pytest.mark.parametrize('model_cls', [GaussianPSF, GaussianPRF])
def test_gaussian_bounding_box_theta_units(model_cls):
    """
    Regression test that float theta (degrees) and Quantity theta
    give identical bounding boxes.
    """
    m_float = model_cls(x_0=0, y_0=0, x_fwhm=2, y_fwhm=3, theta=90)
    m_quant = model_cls(x_0=0, y_0=0, x_fwhm=2, y_fwhm=3,
                        theta=90 * u.deg)
    bbf = m_float.bounding_box
    bbq = m_quant.bounding_box
    for axis in ('x', 'y'):
        assert_allclose(bbf[axis].lower, bbq[axis].lower)
        assert_allclose(bbf[axis].upper, bbq[axis].upper)


@pytest.mark.parametrize('model_cls', [GaussianPSF, GaussianPRF])
def test_gaussian_bounding_box_theta90_swaps(model_cls):
    """
    Test that a 90 degree rotation swaps the x and y bounding box
    extents.
    """
    m0 = model_cls(x_0=0, y_0=0, x_fwhm=2, y_fwhm=3)
    m90 = model_cls(x_0=0, y_0=0, x_fwhm=2, y_fwhm=3, theta=90)
    bb0 = m0.bounding_box
    bb90 = m90.bounding_box
    assert_allclose(bb90['x'].upper, bb0['y'].upper)
    assert_allclose(bb90['y'].upper, bb0['x'].upper)


@pytest.mark.parametrize('use_units', [False, True])
def test_moffat_psf_model(use_units):
    model = MoffatPSF(flux=71.4, x_0=24.3, y_0=25.2, alpha=8.1, beta=7.2)
    model_init = MoffatPSF(flux=50, x_0=20, y_0=30, alpha=5, beta=4)
    model_init.alpha.fixed = False
    model_init.beta.fixed = False

    yy, xx = np.mgrid[0:51, 0:51]

    if use_units:
        unit = u.cm
        xx <<= unit
        yy <<= unit
        model.x_0 <<= unit
        model.y_0 <<= unit
        model.alpha <<= unit

    data = model(xx, yy)
    assert_allclose(data.sum(), model.flux.value, rtol=5e-6)
    fwhm = 2 * model.alpha * np.sqrt(2**(1 / model.beta) - 1)
    assert_allclose(model.fwhm, fwhm)

    fitter = TRFLSQFitter()
    fit_model = fitter(model_init, xx, yy, data)
    assert_allclose(fit_model.x_0.value, model.x_0.value)
    assert_allclose(fit_model.y_0.value, model.y_0.value)
    assert_allclose(fit_model.alpha.value, model.alpha.value)
    assert_allclose(fit_model.beta.value, model.beta.value)

    # Test bounding box
    model = MoffatPSF(x_0=0, y_0=0, alpha=1.0, beta=2.0)
    bbox = 12.871885058111655
    assert_allclose(model.bounding_box, ((-bbox, bbox), (-bbox, bbox)))


def test_moffat_psf_beta_bound():
    """
    Test that the default lower bound of beta is strictly greater
    than 1.
    """
    assert MoffatPSF().beta.bounds[0] > 1.0


def test_airydisk_psf_quantity_flux():
    """
    Test evaluating the Airy disk model with a flux Quantity.
    """
    model = AiryDiskPSF(flux=71.4 * u.Jy, x_0=24.3, y_0=25.2, radius=2.1)
    yy, xx = np.mgrid[0:51, 0:51]
    data = model(xx, yy)
    assert isinstance(data, u.Quantity)
    assert data.unit == u.Jy
    assert_allclose(data.value.sum(), model.flux.value, rtol=0.015)


def test_airydisk_psf_scalar_coords():
    """
    Test that the Airy disk model can be evaluated at a scalar
    coordinate, including at the peak where the radius is zero.
    """
    model = AiryDiskPSF(flux=1.0, x_0=0.0, y_0=0.0, radius=2.0)
    peak = model.evaluate(0.0, 0.0, 1.0, 0.0, 0.0, 2.0)
    assert np.ndim(peak) == 0

    normalization = (4.0 / np.pi) * (2.0 / model._rz) ** 2
    assert_allclose(peak, 1.0 / normalization)
    assert_allclose(model(0.0, 0.0), peak)


def test_moffat_psf_scalar_coords():
    """
    Test that the Moffat model can be evaluated with plain float
    parameters.
    """
    model = MoffatPSF(flux=71.4, x_0=0.0, y_0=0.0, alpha=5.1, beta=3.2)
    value = model.evaluate(1.0, 2.0, 71.4, 0.0, 0.0, 5.1, 3.2)
    assert_allclose(value, model(1.0, 2.0))


@pytest.mark.parametrize('model', [
    GaussianPSF(), CircularGaussianPSF(), GaussianPRF(),
    CircularGaussianPRF(), CircularGaussianSigmaPRF(),
    MoffatPSF(), AiryDiskPSF(), MoffatPRF(), AiryDiskPRF()])
def test_nan_propagation(model):
    """
    Test that NaN input coordinates propagate to NaN output values.
    """
    assert np.isnan(model(np.nan, 0.0))
    result = model(np.array([np.nan, 0.0]), np.array([0.0, 0.0]))
    assert np.isnan(result[0])
    assert np.isfinite(result[1])


@pytest.mark.parametrize('model', [
    CircularGaussianPSF(),
    CircularGaussianPRF(),
    CircularGaussianSigmaPRF()])
def test_circular_gaussian_unit_mismatch(model):
    inputs_unit = {'x': u.m, 'y': u.s}
    outputs_unit = {'z': u.Jy}
    match = "Units of 'x' and 'y' inputs should match"
    with pytest.raises(u.UnitsError, match=match):
        model._parameter_units_for_data_units(inputs_unit, outputs_unit)


@pytest.mark.parametrize('use_units', [False, True])
def test_airydisk_psf_model(use_units):
    model = AiryDiskPSF(flux=71.4, x_0=24.3, y_0=25.2, radius=2.1)
    model_init = AiryDiskPSF(flux=50, x_0=23, y_0=27, radius=2.5)
    model_init.radius.fixed = False

    yy, xx = np.mgrid[0:51, 0:51]

    if use_units:
        unit = u.cm
        xx <<= unit
        yy <<= unit
        model.x_0 <<= unit
        model.y_0 <<= unit
        model.radius <<= unit

    data = model(xx, yy)
    assert_allclose(data.sum(), model.flux.value, rtol=0.015)
    fwhm = 0.8436659602162364 * model.radius
    assert_allclose(model.fwhm, fwhm)

    fitter = TRFLSQFitter()
    fit_model = fitter(model_init, xx, yy, data)
    assert_allclose(fit_model.x_0.value, model.x_0.value)
    assert_allclose(fit_model.y_0.value, model.y_0.value)
    assert_allclose(fit_model.radius.value, model.radius.value)

    # Test bounding box
    model = AiryDiskPSF(x_0=0, y_0=0, radius=5)
    bbox = 42.18329801081182
    assert_allclose(model.bounding_box, ((-bbox, bbox), (-bbox, bbox)))


def test_airydisk_flux_array_broadcast():
    """
    Test that an array-valued flux can have more dimensions than the
    input coordinates.
    """
    flux = np.array([1.0, 2.0, 3.0])
    peak = AiryDiskPSF()(0, 0)
    assert_allclose(AiryDiskPSF(flux=flux)(0, 0), flux * peak)

    result = AiryDiskPSF(flux=flux * u.Jy)(0, 0)
    assert result.unit == u.Jy
    assert_allclose(result.value, flux * peak)


def test_airydisk_infinite_radial_distance():
    """
    Regression test that AiryDiskPSF evaluates to zero at infinite
    radial distance, matching the other models, while NaN inputs
    still propagate.
    """
    model = AiryDiskPSF(flux=1, radius=2)
    assert model(np.inf, 0.0) == 0.0
    assert np.isnan(model(np.nan, 0.0))
    result = model(np.array([np.inf, 0.0]), np.array([0.0, 0.0]))
    assert result[0] == 0.0
    assert result[1] > 0.0


PIXEL_INTEGRATED_CASES = [
    (MoffatPRF, MoffatPSF, {'alpha': 0.9, 'beta': 2.5}),
    (MoffatPRF, MoffatPSF, {'alpha': 3.1, 'beta': 4.2}),
    (AiryDiskPRF, AiryDiskPSF, {'radius': 1.0}),
    (AiryDiskPRF, AiryDiskPSF, {'radius': 3.3}),
]


class TestPixelIntegratedProfiles:
    """
    Tests of the pixel-integrated Moffat and Airy disk models.
    """

    @pytest.mark.parametrize(('prf_class', 'psf_class', 'shape_params'),
                             PIXEL_INTEGRATED_CASES)
    @pytest.mark.parametrize(('x_0', 'y_0'),
                             [(0.0, 0.0), (0.5, 0.5), (0.37, -0.13)])
    def test_matches_pixel_integral(self, prf_class, psf_class, shape_params,
                                    x_0, y_0):
        """
        Test that the model is the integral of the matching PSF model
        over the pixels.
        """
        params = {'flux': 3.2, 'x_0': x_0, 'y_0': y_0, **shape_params}
        yy, xx = np.mgrid[-6:7, -6:7]
        expected = _numerical_pixel_integral(psf_class(**params), xx, yy,
                                             n_sub=151)
        result = prf_class(**params)(xx, yy)
        assert_allclose(result, expected, atol=5e-5 * expected.max())

    @pytest.mark.parametrize(('prf_class', 'psf_class', 'shape_params'),
                             PIXEL_INTEGRATED_CASES[::2])
    def test_flux_conservation(self, prf_class, psf_class, shape_params):
        """
        Test that an undersampled model conserves flux at any subpixel
        position, unlike the matching PSF model.
        """
        yy, xx = np.mgrid[-30:31, -30:31]
        sums = {prf_class: [], psf_class: []}
        for x_0, y_0 in [(0, 0), (0.5, 0), (0.5, 0.5), (0.37, -0.13)]:
            for model_class, values in sums.items():
                model = model_class(x_0=x_0, y_0=y_0, **shape_params)
                values.append(model(xx, yy).sum())
        assert np.ptp(sums[prf_class]) < 1e-5
        assert np.ptp(sums[psf_class]) > 0.1
        assert_allclose(sums[prf_class], 1.0, atol=5e-3)

    @pytest.mark.parametrize(('model', 'params'), [
        (MoffatPRF(), (71.4, 24.3, 25.2, 0.9, 2.5)),
        (MoffatPRF(), (71.4, 24.5, 24.5, 4.1, 3.2)),
        (AiryDiskPRF(), (71.4, 24.3, 25.2, 1.1)),
        (AiryDiskPRF(), (71.4, 24.0, 25.0, 4.3)),
    ])
    def test_fit_deriv(self, model, params):
        yy, xx = np.mgrid[20:30, 19:29]
        derivs = model.fit_deriv(xx, yy, *params)
        assert len(derivs) == len(params)
        # The step and the absolute tolerance keep the roundoff error
        # of the central difference, which is the only difference where
        # a derivative is zero by symmetry, far below the tolerance
        step = 1e-5
        for index in range(len(params)):
            params_hi = list(params)
            params_lo = list(params)
            params_hi[index] += step
            params_lo[index] -= step
            numerical = ((model.evaluate(xx, yy, *params_hi)
                          - model.evaluate(xx, yy, *params_lo))
                         / (2.0 * step))
            assert derivs[index].shape == xx.shape
            assert_allclose(derivs[index], numerical, rtol=1e-5, atol=1e-8)

    @pytest.mark.parametrize(('model', 'model_init', 'free'), [
        (MoffatPRF(flux=71.4, x_0=12.3, y_0=11.8, alpha=1.1, beta=2.7),
         MoffatPRF(flux=60.0, x_0=12.0, y_0=12.0, alpha=1.5, beta=2.2),
         ('alpha', 'beta')),
        (AiryDiskPRF(flux=71.4, x_0=12.3, y_0=11.8, radius=1.3),
         AiryDiskPRF(flux=60.0, x_0=12.0, y_0=12.0, radius=1.6),
         ('radius',)),
    ])
    def test_fit_free_shape(self, model, model_init, free):
        """
        Test fitting an undersampled model with free shape parameters.
        """
        yy, xx = np.mgrid[0:25, 0:25]
        data = model(xx, yy)
        model_init = model_init.copy()
        for name in free:
            getattr(model_init, name).fixed = False
        fit_model = TRFLSQFitter()(model_init, xx, yy, data)
        assert_allclose(fit_model.parameters, model.parameters, rtol=1e-6)

    @pytest.mark.parametrize(('prf_class', 'psf_class', 'shape_params'),
                             PIXEL_INTEGRATED_CASES[::2])
    def test_single_node(self, prf_class, psf_class, shape_params):
        """
        Test that one quadrature node gives the value at the pixel
        center.
        """
        yy, xx = np.mgrid[-5:6, -5:6]
        params = {'flux': 3.2, 'x_0': 0.2, 'y_0': -0.3, **shape_params}
        assert_allclose(prf_class(n_nodes=1, **params)(xx, yy),
                        psf_class(**params)(xx, yy), rtol=1e-12)

    @pytest.mark.parametrize('model_class', [MoffatPRF, AiryDiskPRF])
    def test_n_nodes(self, model_class):
        model = model_class(n_nodes=5)
        assert model.n_nodes == 5
        assert model.copy().n_nodes == 5
        assert model_class().n_nodes == 9

        match = 'n_nodes must be a positive integer'
        for n_nodes in (0, -1):
            with pytest.raises(ValueError, match=match):
                model_class(n_nodes=n_nodes)
            with pytest.raises(ValueError, match=match):
                model.n_nodes = n_nodes
        match = 'n_nodes must be an integer'
        for n_nodes in (2.0, 2.5, True):
            with pytest.raises(TypeError, match=match):
                model_class(n_nodes=n_nodes)
            with pytest.raises(TypeError, match=match):
                model.n_nodes = n_nodes
        assert model.n_nodes == 5

        model.n_nodes = np.int64(3)
        assert model.n_nodes == 3
        assert isinstance(model.n_nodes, int)

    @pytest.mark.parametrize(('prf_class', 'psf_class', 'shape_params'),
                             PIXEL_INTEGRATED_CASES[::2])
    def test_model_set(self, prf_class, psf_class, shape_params):
        """
        Test that a model set can be evaluated at scalar and array
        inputs, like the matching PSF model.
        """
        params = {'flux': [1.0, 2.0], 'x_0': [0.2, 0.2], 'y_0': [-0.3, -0.3]}
        params.update({name: [value, value]
                       for name, value in shape_params.items()})
        model = prf_class(n_models=2, **params)
        single = prf_class(flux=1.0, x_0=0.2, y_0=-0.3, **shape_params)

        result = model(0, 0)
        assert result.shape == psf_class(n_models=2, **params)(0, 0).shape
        assert_allclose(result, single(0, 0) * np.array([1.0, 2.0]))

        xx = np.tile(np.arange(-2.0, 3.0), (2, 1))
        yy = np.zeros(xx.shape)
        result = model(xx, yy)
        assert result.shape == (2, 5)
        assert_allclose(result[1], 2.0 * single(xx[0], yy[0]))

    @pytest.mark.parametrize(('prf_class', 'psf_class', 'shape_params'),
                             PIXEL_INTEGRATED_CASES[::2])
    def test_parameter_array_broadcast(self, prf_class, psf_class,
                                       shape_params):
        """
        Test that a parameter array with more dimensions than the input
        coordinates broadcasts like the matching PSF model.
        """
        flux = np.array([[1.0], [2.0]])
        xx = np.arange(-1.0, 2.0)
        yy = np.zeros(3)
        result = prf_class(flux=flux, **shape_params)(xx, yy)
        expected = flux * prf_class(**shape_params)(xx, yy)
        assert result.shape == psf_class(flux=flux, **shape_params)(xx,
                                                                    yy).shape
        assert_allclose(result, expected)

        result = prf_class(flux=[1.0, 2.0, 3.0], **shape_params)(0, 0)
        assert_allclose(result,
                        prf_class(**shape_params)(0, 0) * np.arange(1, 4))

    @pytest.mark.parametrize(('model', 'params'), [
        (MoffatPRF(), (71.4, 4.3, 5.2, 0.9, 2.5)),
        (AiryDiskPRF(), (71.4, 4.3, 5.2, 1.1)),
    ])
    @pytest.mark.parametrize('coords', [
        tuple(np.mgrid[0:10, 0:11][::-1]),
        (4.0, 5.0),
        (np.array(4.0), np.array(5.0)),
    ])
    def test_node_rows(self, model, params, coords, monkeypatch):
        """
        Test that evaluating one row of quadrature nodes at a time, as
        is done for large inputs, gives the same result as evaluating
        all of the nodes in one call.
        """
        xx, yy = coords
        expected = model.evaluate(xx, yy, *params)
        expected_derivs = model.fit_deriv(xx, yy, *params)

        monkeypatch.setattr(functional_models, '_MAX_QUADRATURE_ELEMENTS', 0)
        assert_allclose(model.evaluate(xx, yy, *params), expected,
                        rtol=1e-12)
        derivs = model.fit_deriv(xx, yy, *params)
        assert len(derivs) == len(expected_derivs)
        for deriv, expected_deriv in zip(derivs, expected_derivs,
                                         strict=True):
            assert_allclose(deriv, expected_deriv, rtol=1e-12, atol=1e-14)

    @pytest.mark.parametrize(('model', 'model_units'), [
        (MoffatPRF(flux=3, x_0=0.2, y_0=0.3, alpha=1.2, beta=2.5),
         MoffatPRF(flux=3 * u.Jy, x_0=0.2 * u.pix, y_0=0.3 * u.pix,
                   alpha=1.2 * u.pix, beta=2.5)),
        (AiryDiskPRF(flux=3, x_0=0.2, y_0=0.3, radius=1.2),
         AiryDiskPRF(flux=3 * u.Jy, x_0=0.2 * u.pix, y_0=0.3 * u.pix,
                     radius=1.2 * u.pix)),
    ])
    def test_node_rows_units(self, model, model_units, monkeypatch):
        """
        Test evaluating one row of quadrature nodes at a time for inputs
        with units.
        """
        yy, xx = np.mgrid[-5:6, -5:6]
        expected = model(xx, yy)
        monkeypatch.setattr(functional_models, '_MAX_QUADRATURE_ELEMENTS', 0)
        result = model_units(xx * u.pix, yy * u.pix)
        assert result.unit == u.Jy
        assert_allclose(result.value, expected, rtol=1e-12)

    @pytest.mark.parametrize(('prf_class', 'psf_class', 'shape_params'),
                             PIXEL_INTEGRATED_CASES[::2])
    def test_node_rows_model_set(self, prf_class, psf_class, shape_params,
                                 monkeypatch):
        """
        Test evaluating one row of quadrature nodes at a time for a
        model set.
        """
        params = {'flux': [1.0, 2.0], 'x_0': [0.2, 0.2], 'y_0': [-0.3, -0.3]}
        params.update({name: [value, value]
                       for name, value in shape_params.items()})
        model = prf_class(n_models=2, **params)
        xx = np.tile(np.arange(-2.0, 3.0), (2, 1))
        yy = np.zeros(xx.shape)
        expected = model(xx, yy)
        expected_scalar = model(0, 0)
        assert expected_scalar.shape == psf_class(n_models=2,
                                                  **params)(0, 0).shape

        monkeypatch.setattr(functional_models, '_MAX_QUADRATURE_ELEMENTS', 0)
        assert_allclose(model(xx, yy), expected, rtol=1e-12)
        assert_allclose(model(0, 0), expected_scalar, rtol=1e-12)

    @pytest.mark.parametrize(('model', 'model_units'), [
        (MoffatPRF(flux=3, x_0=0.2, y_0=0.3, alpha=1.2, beta=2.5),
         MoffatPRF(flux=3 * u.Jy, x_0=0.2 * u.pix, y_0=0.3 * u.pix,
                   alpha=1.2 * u.pix, beta=2.5)),
        (AiryDiskPRF(flux=3, x_0=0.2, y_0=0.3, radius=1.2),
         AiryDiskPRF(flux=3 * u.Jy, x_0=0.2 * u.pix, y_0=0.3 * u.pix,
                     radius=1.2 * u.pix)),
    ])
    def test_units(self, model, model_units):
        yy, xx = np.mgrid[-5:6, -5:6]
        result = model_units(xx * u.pix, yy * u.pix)
        assert result.unit == u.Jy
        assert_allclose(result.value, model(xx, yy), rtol=1e-12)

    @pytest.mark.parametrize('model', [MoffatPRF(alpha=1.2, beta=2.5),
                                       AiryDiskPRF(radius=1.2)])
    def test_scalar_coords(self, model):
        yy, xx = np.mgrid[0:3, 0:3]
        assert_allclose(model(1.0, 2.0), model(xx, yy)[2, 1])


@pytest.mark.parametrize('model_class', [GaussianPSF, CircularGaussianPSF,
                                         GaussianPRF, CircularGaussianPRF,
                                         CircularGaussianSigmaPRF, MoffatPSF,
                                         MoffatPRF, AiryDiskPSF, AiryDiskPRF])
def test_invalid_bbox_factor(model_class):
    """
    Test that an invalid bbox_factor raises an error.
    """
    match = 'bbox_factor must be a finite positive number'
    for bbox_factor in (0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match=match):
            model_class(bbox_factor=bbox_factor)

    match = 'bbox_factor must be a real number'
    with pytest.raises(TypeError, match=match):
        model_class(bbox_factor=True)
