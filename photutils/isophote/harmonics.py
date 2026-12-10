# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for computing and fitting harmonic functions.
"""

import numpy as np
from scipy.linalg import qr

from photutils.utils._deprecation import deprecated

__all__ = ['first_and_second_harmonic_function',
           'fit_first_and_second_harmonics', 'fit_upper_harmonic']


def _linear_least_squares_fit(design, values):
    """
    Solve a linear least-squares problem.

    The harmonic functions are linear in their coefficients, so they
    are fit directly instead of with an iterative nonlinear fitter.

    Parameters
    ----------
    design : 2D `~numpy.ndarray`
        The design matrix, with one column per coefficient.

    values : 1D `~numpy.ndarray`
        The data values.

    Returns
    -------
    coeffs : 1D `~numpy.ndarray`
        The fitted coefficients.

    covariance : 2D `~numpy.ndarray` or `None`
        The unscaled covariance matrix of the coefficients, i.e., the
        inverse of the normal matrix. It must be multiplied by the
        residual variance to get the covariance matrix. It is `None`
        if the data points do not constrain all of the coefficients.

    Raises
    ------
    ValueError
        If there are fewer data values than coefficients.
    """
    n_coeffs = design.shape[1]
    if len(values) < n_coeffs:
        msg = (f'At least {n_coeffs} data points are required for the '
               f'harmonic fit, got {len(values)}')
        raise ValueError(msg)

    # The singular value decomposition of the design matrix gives both
    # the coefficients and their covariance matrix. Inverting the
    # normal matrix instead would square the condition number, which
    # is large if the angles cover only a short arc.
    u, s, vt = np.linalg.svd(design, full_matrices=False)

    # Singular values below this limit are zero to within the rounding
    # errors. Their directions are excluded from the solution, which
    # is then the minimum-norm solution.
    limit = s[0] * max(design.shape) * np.finfo(float).eps
    is_full_rank = s[-1] > limit
    s_inv = np.zeros_like(s)
    np.divide(1.0, s, out=s_inv, where=s > limit)

    coeffs = (vt.T * s_inv) @ (u.T @ values)
    covariance = (vt.T * s_inv**2) @ vt if is_full_rank else None

    return coeffs, covariance


def _coefficient_covariance(unscaled_covariance, residual, *,
                            pixel_weights=None, design=None,
                            fitted_design=None):
    """
    Return the covariance matrix of the coefficients of a linear
    least-squares fit to sample values.

    Parameters
    ----------
    unscaled_covariance : 2D `~numpy.ndarray`
        The unscaled covariance matrix of the coefficients, i.e., the
        inverse of the normal matrix.

    residual : 1D `~numpy.ndarray`
        The residuals of the fit.

    pixel_weights : `_PixelWeights` or `None`, optional
        The image pixels and weights that make up each sample value.
        If `None`, the sample values are independent, and the
        covariance matrix is ``unscaled_covariance`` times the
        variance of the residuals. Otherwise, the samples that share
        pixels are correlated. The pixels are assumed to have
        independent noise of equal variance, which is estimated from
        the residuals.

    design : 2D `~numpy.ndarray` or `None`, optional
        The design matrix of the fit, with one row per sample value
        and one column per coefficient. It is required if
        ``pixel_weights`` is not `None`.

    fitted_design : 2D `~numpy.ndarray` or `None`, optional
        The design matrix of all of the coefficients that were fit to
        the sample values to get ``residual``, without repeated
        columns. It is needed if the values were fit in steps, e.g.,
        an upper harmonic fit to the residuals of the lower harmonic
        fit, because the residuals lose the degrees of freedom of
        every step. If `None`, ``residual`` is the residual of this fit
        alone.

    Returns
    -------
    covariance : 2D `~numpy.ndarray`
        The covariance matrix of the coefficients. It is NaN if the
        residuals do not constrain the variance.
    """
    n_coeffs = unscaled_covariance.shape[0]
    n_fitted = n_coeffs if fitted_design is None else fitted_design.shape[1]
    if pixel_weights is None:
        if len(residual) <= n_fitted:
            return np.full((n_coeffs, n_coeffs), np.nan)
        return unscaled_covariance * np.std(residual, ddof=n_fitted)**2

    # For pixels with unit variance, the covariance matrix of the
    # samples is C = W @ W.T, where W holds the pixel weights of each
    # sample. An orthonormal basis Q of the design matrix (design =
    # Q @ R) is used because the normal matrix is ill-conditioned if
    # the angles cover only a short arc. This is Q.T @ C @ Q.
    q, r = qr(design, mode='economic', check_finite=False)
    projection = pixel_weights.project(q)
    q_covariance = projection.T @ projection

    # The expected sum of the squared residuals is the pixel variance
    # times the trace of M @ C, where M = I - Q @ Q.T. It is the number
    # of degrees of freedom for independent samples (C = I). For a fit
    # in steps, Q is the basis of all of the fitted columns. This is
    # exact if the columns of different steps are orthogonal over the
    # samples, and the harmonics of angles that go around the ellipse
    # nearly are.
    if fitted_design is None:
        fitted_trace = np.trace(q_covariance)
    else:
        fitted_q = qr(fitted_design, mode='economic', check_finite=False)[0]
        fitted_trace = np.sum(pixel_weights.project(fitted_q)**2)
    scale = pixel_weights.sum_of_squares - fitted_trace
    if not scale > 1.0e-10 * pixel_weights.sum_of_squares:
        return np.full((n_coeffs, n_coeffs), np.nan)
    pixel_variance = np.sum(residual**2) / scale

    # The coefficients are inv(R) @ Q.T @ values.
    r_inverse = np.linalg.inv(r)
    return pixel_variance * (r_inverse @ q_covariance @ r_inverse.T)


def _first_and_second_harmonic_design(phi):
    """
    Return the design matrix of the first and second harmonic fit.
    """
    # The isophote fitter relies on the coefficient order (mean, A1,
    # B1, A2, B2). See _HARMONIC_PARAMETERS in the geometry module.
    phi = np.asarray(phi)
    return np.column_stack([np.ones_like(phi), np.sin(phi), np.cos(phi),
                            np.sin(2 * phi), np.cos(2 * phi)])


def _upper_harmonic_design(phi, order):
    """
    Return the design matrix of an upper harmonic fit.
    """
    phi = np.asarray(phi)
    return np.column_stack([np.ones_like(phi), np.sin(order * phi),
                            np.cos(order * phi)])


def _first_and_second_harmonic_function(phi, c):
    r"""
    Private implementation of `first_and_second_harmonic_function`.
    """
    return (c[0] + c[1] * np.sin(phi) + c[2] * np.cos(phi)
            + c[3] * np.sin(2 * phi) + c[4] * np.cos(2 * phi))


def _fit_first_and_second_harmonics(phi, intensities):
    r"""
    Private implementation of `fit_first_and_second_harmonics`.
    """
    return _linear_least_squares_fit(_first_and_second_harmonic_design(phi),
                                     intensities)


def _fit_upper_harmonic(phi, intensities, order):
    r"""
    Private implementation of `fit_upper_harmonic`.
    """
    return _linear_least_squares_fit(_upper_harmonic_design(phi, order),
                                     intensities)


@deprecated('3.2', until='4.0')
def first_and_second_harmonic_function(phi, c):
    r"""
    Compute the harmonic function value used to calculate the
    corrections for ellipse fitting.

    This function includes both the first- and second-order harmonics:

    .. math::

        f(\phi) = c[0] + c[1]*\sin(\phi) + c[2]*\cos(\phi) +
                  c[3]*\sin(2*\phi) + c[4]*\cos(2*\phi)

    Parameters
    ----------
    phi : float or `~numpy.ndarray`
        The angle(s) (radians) along the elliptical path, measured
        counterclockwise from the end of the semimajor axis that points
        in the direction of the orientation.

    c : `~numpy.ndarray` of shape (5,)
        Array containing the five harmonic coefficients.

    Returns
    -------
    result : float or `~numpy.ndarray`
        The function value(s) at the given input angle(s).
    """
    return _first_and_second_harmonic_function(phi, c)


@deprecated('3.2', until='4.0')
def fit_first_and_second_harmonics(phi, intensities):
    r"""
    Fit the first and second harmonics to a set of (angle, intensity)
    pairs.

    This function is used to compute corrections for ellipse fitting:

    .. math::

        f(\phi) = y0 + a1*\sin(\phi) + b1*\cos(\phi) + a2*\sin(2*\phi) +
                  b2*\cos(2*\phi)

    Parameters
    ----------
    phi : 1D `~numpy.ndarray`
        The angle(s) (radians) along the elliptical path, measured
        counterclockwise from the end of the semimajor axis that points
        in the direction of the orientation.

    intensities : 1D `~numpy.ndarray`
        The intensities measured along the elliptical path, at the
        angles defined by the ``phi`` parameter.

    Returns
    -------
    coeffs : 1D `~numpy.ndarray`
        The fitted harmonic coefficient values ``(y0, a1, b1, a2,
        b2)``.

    covariance : 2D `~numpy.ndarray` or `None`
        The unscaled covariance matrix of the coefficients. It must be
        multiplied by the variance of the fit residuals to get the
        covariance matrix. It is `None` if the angles do not constrain
        all of the coefficients.

    Raises
    ------
    ValueError
        If there are fewer than 5 data points.
    """
    return _fit_first_and_second_harmonics(phi, intensities)


@deprecated('3.2', until='4.0')
def fit_upper_harmonic(phi, intensities, order):
    r"""
    Fit an upper harmonic function to a set of (angle, intensity) pairs.

    With ``order`` set to 3 or 4, the resulting amplitudes, divided by
    the semimajor axis length and the absolute value of the local
    radial intensity gradient, measure the deviations from perfect
    ellipticity.

    The harmonic function that is fit is:

    .. math::

        y(\phi, order) = y0 + An*\sin(order*\phi) + Bn*\cos(order*\phi)

    Parameters
    ----------
    phi : 1D `~numpy.ndarray`
        The angle(s) (radians) along the elliptical path, measured
        counterclockwise from the end of the semimajor axis that points
        in the direction of the orientation.

    intensities : 1D `~numpy.ndarray`
        The intensities measured along the elliptical path, at the
        angles defined by the ``phi`` parameter.

    order : int
        The order of the harmonic to be fitted.

    Returns
    -------
    coeffs : 1D `~numpy.ndarray`
        The fitted harmonic coefficient values ``(y0, An, Bn)``.

    covariance : 2D `~numpy.ndarray` or `None`
        The unscaled covariance matrix of the coefficients. It must be
        multiplied by the variance of the fit residuals to get the
        covariance matrix. It is `None` if the angles do not constrain
        all of the coefficients.

    Raises
    ------
    ValueError
        If there are fewer than 3 data points.
    """
    return _fit_upper_harmonic(phi, intensities, order)
