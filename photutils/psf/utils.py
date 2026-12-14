# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for PSF-fitting photometry.
"""

import copy
import re
import textwrap
import warnings
from collections.abc import Iterator

import numpy as np
from astropy.modeling import Model
from astropy.nddata import NoOverlapError
from astropy.table import QTable
from astropy.units import Quantity
from astropy.utils.exceptions import AstropyUserWarning
from scipy import interpolate
from scipy.spatial import QhullError

from photutils.centroids import centroid_com
from photutils.psf.flags import PSF_FLAGS
from photutils.psf.functional_models import CircularGaussianPRF
from photutils.utils import CutoutImage
from photutils.utils._flags import define_flag_docstring
from photutils.utils._misc import validate_mask
from photutils.utils._parameters import as_pair

__all__ = ['fit_2dgaussian', 'fit_fwhm']

# Suffixes of the pixel position column names (e.g., x_fit and y_fit)
# recognized by the PSF tools, in priority order. The same order is used
# by extract_stars, PSFPhotometry, and IterativePSFPhotometry. The fit,
# init, and unsuffixed names are in the same order as the flux names.
_XY_COLNAME_SUFFIXES = ('_fit', 'fit', '_init', 'init', '', '_0', '0',
                        '_centroid', 'centroid', '_center', 'center',
                        '_cen', 'cen', '_pos', 'pos', '_peak')
_X_COLNAMES = tuple(f'x{suffix}' for suffix in _XY_COLNAME_SUFFIXES)
_Y_COLNAMES = tuple(f'y{suffix}' for suffix in _XY_COLNAME_SUFFIXES)

# Flux column names recognized by PSFPhotometry and
# IterativePSFPhotometry, in priority order. The extract_stars function
# reads only the flux column.
_FLUX_COLNAMES = ('flux_fit', 'fluxfit', 'flux_init', 'fluxinit', 'flux',
                  'flux_0', 'flux0', 'source_sum', 'segment_flux',
                  'kron_flux')


def _copy_model_sharing_data(model):
    """
    Return a copy of a model that shares every attribute but the
    model parameters and astropy's parameter and constraint state.

    The PSF image models use this for their `copy` methods so that
    the (possibly large) image data and the cached interpolators are
    shared by the copies that the fitters make for every source.
    The model parameters are copied, and so are the attributes in
    which astropy keeps the parameter array (``_parameters``), the
    model constraints (``_mconstraints``), and the constraints cache
    (``_constraints_cache``), which the fitters update in place. Sharing
    them would let copies fitted concurrently in several threads
    interfere with each other. The cache entries are bound to the model
    instance that created them, so the copy starts with an empty cache.

    The copy is made for every fitted source, so each attribute is
    copied in the cheapest way that isolates it. In particular,
    the parameters are copied shallowly, since a deep copy of a
    `~astropy.modeling.Parameter` is many times slower. The copied
    parameters are then bound to the copy of the model.

    Parameters
    ----------
    model : `~astropy.modeling.Model`
        The model to copy.

    Returns
    -------
    result : `~astropy.modeling.Model`
        The copy.
    """
    new_model = object.__new__(model.__class__)
    param_names = model.param_names
    # Snapshot so concurrent cached_property fills cannot resize the
    # dict during iteration
    for key, val in dict(model.__dict__).items():
        if key in param_names:
            param = copy.copy(val)
            # The parameter passes its model to the parameter validator
            param._model = new_model
            new_model.__dict__[key] = param
        elif key == '_parameters':
            new_model.__dict__[key] = val.copy()
        elif key == '_mconstraints':
            new_model.__dict__[key] = {name: list(items)
                                       for name, items in val.items()}
        elif key == '_constraints_cache':
            new_model.__dict__[key] = {}
        else:
            new_model.__dict__[key] = val
    return new_model


def _make_mask(image, mask):
    """
    Create a mask for the input image.

    Nonfinite values (e.g., NaN or inf) in the ``image`` array are
    automatically masked. If a mask is provided, then the nonfinite
    values are combined with the provided mask.

    Parameters
    ----------
    image : 2D `~numpy.ndarray`
        The input image.

    mask : 2D bool `~numpy.ndarray` or None
        A boolean mask with the same shape as ``image``, where a `True`
        value indicates the corresponding element of ``image`` is
        masked.

    Returns
    -------
    mask : 2D bool `~numpy.ndarray` or `None`
        The mask for the input image. A `True` value indicates the
        corresponding element of ``image`` is masked.
    """
    def warn_nonfinite():
        msg = ('Input data contains unmasked nonfinite values '
               '(NaN or inf), which were automatically ignored.')
        warnings.warn(msg, AstropyUserWarning)

    mask = validate_mask(mask)

    # If NaNs are in the data, no actual fitting takes place
    # https://github.com/astropy/astropy/pull/12811
    finite_mask = ~np.isfinite(image)

    if mask is not None:
        combined_mask = finite_mask | mask
        if np.any(combined_mask & ~mask):
            warn_nonfinite()
        mask = combined_mask
    else:
        mask = finite_mask
        if np.any(finite_mask):
            warn_nonfinite()
        else:
            mask = None

    return mask


def _out_of_grid_mask(xi, yi, shape):
    """
    Compute a mask of positions outside an ePSF pixel grid.

    The bounds are the pixel-index domain of the ePSF image, ``[0, nx -
    1] x [0, ny - 1]``. This helper defines the pixel-grid bounds used
    by both the image-based PSF model evaluations and their analytic
    Jacobians (``fit_deriv``), which must agree.

    Parameters
    ----------
    xi, yi : `~numpy.ndarray`
        The (x, y) coordinates in the oversampled pixel frame of the
        ePSF image.

    shape : tuple of int
        The ``(ny, nx)`` shape of the ePSF image.

    Returns
    -------
    mask : bool `~numpy.ndarray`
        A mask where `True` indicates the position is outside the ePSF
        pixel grid.
    """
    ny, nx = shape
    return (xi < 0) | (xi > nx - 1) | (yi < 0) | (yi > ny - 1)


def fit_2dgaussian(data, *, xypos=None, fwhm=None, fix_fwhm=True,
                   fit_shape=None, mask=None, error=None):
    """
    Fit a 2D Gaussian model to one or more sources in an image.

    This convenience function uses a
    `~photutils.psf.CircularGaussianPRF` model to fit the sources using
    the `~photutils.psf.PSFPhotometry` class.

    Nonfinite values (e.g., NaN or inf) in the ``data`` array are
    automatically masked.

    Parameters
    ----------
    data : 2D array
        The 2D array of the image. The input array must be background
        subtracted.

    xypos : array-like, optional
        The initial (x, y) pixel coordinates of the sources as a list
        of tuples or a 2D array. If `None`, then one source will be fit
        with an initial position using the center-of-mass centroid of
        the ``data`` array.

    fwhm : float, optional
        The initial guess for the FWHM of the Gaussian PSF model. If
        `None`, then the initial guess is half the mean of the x and y
        sizes of the ``fit_shape`` values.

    fix_fwhm : bool, optional
        Whether to fix the FWHM of the Gaussian PSF model during the
        fitting process.

    fit_shape : int or tuple of two ints, optional
        The shape of the fitting region. Each element must be a positive
        odd number. If a scalar, then it is assumed to be a square. If
        `None`, then the shape of the input ``data`` is used, with any
        even dimension reduced by one pixel, and a warning is issued.
        ``fit_shape`` must be given when fitting more than one source.

    mask : array-like (bool), optional
        A boolean mask with the same shape as the input ``data``, where
        a `True` value indicates the corresponding element of ``data``
        is masked.

    error : 2D array, optional
        The pixel-wise Gaussian 1-sigma errors of the input
        ``data``. ``error`` is assumed to include *all* sources
        of error, including the Poisson error of the sources (see
        `~photutils.utils.calc_total_error`). ``error`` must have the
        same shape as the input ``data``. If a `~astropy.units.Quantity`
        array, then ``data`` must also be a `~astropy.units.Quantity`
        array with the same units.

    Returns
    -------
    result : `~photutils.psf.PSFPhotometry`
        The PSF-fitting photometry results.

    See Also
    --------
    fit_fwhm : Fit the FWHM of one or more sources in an image.

    Notes
    -----
    The source(s) are fit with a `~photutils.psf.CircularGaussianPRF`
    model using the `~photutils.psf.PSFPhotometry` class. The initial
    guess for the flux is the sum of the pixel values within the fitting
    region. If ``fwhm`` is `None`, then the initial guess for the FWHM
    is half the mean of the x and y sizes of the ``fit_shape`` values.

    The `~photutils.psf.CircularGaussianPRF` model is a Gaussian that
    is integrated over the pixels. Its FWHM is the FWHM of the Gaussian
    before that integration, which is smaller than the FWHM of the
    pixelated image of the source. The integration over a pixel adds
    1/12 pixel**2 to the variance of the profile, so the FWHM of the
    pixelated image is approximately ``sqrt(fwhm**2 + 8 * ln(2) / 12)``,
    or ``sqrt(fwhm**2 + 0.462)``, in pixels. The two widths differ by
    about 3% for a FWHM of 3 pixels, 6% for 2 pixels, and 21% for 1
    pixel.

    Examples
    --------
    Fit a 2D Gaussian model to an image containing only one source
    (e.g., a cutout image):

    >>> import numpy as np
    >>> from photutils.psf import CircularGaussianPRF, fit_2dgaussian
    >>> yy, xx = np.mgrid[:51, :51]
    >>> model = CircularGaussianPRF(x_0=22.17, y_0=28.87, fwhm=3.123, flux=9.7)
    >>> data = model(xx, yy)
    >>> fit = fit_2dgaussian(data, fix_fwhm=False, fit_shape=7)
    >>> phot_tbl = fit.results
    >>> cols = ['x_fit', 'y_fit', 'fwhm_fit', 'flux_fit']
    >>> for col in cols:
    ...     phot_tbl[col].info.format = '.4f'  # optional format
    >>> print(phot_tbl[['id'] + cols])
     id  x_fit   y_fit  fwhm_fit flux_fit
    --- ------- ------- -------- --------
      1 22.1700 28.8700   3.1230   9.7000

    Fit a 2D Gaussian model to multiple sources in an image:

    >>> import numpy as np
    >>> from photutils.psf import (CircularGaussianPRF, fit_2dgaussian,
    ...                            make_psf_model_image)
    >>> model = CircularGaussianPRF()
    >>> data, sources = make_psf_model_image((100, 100), model, 5,
    ...                                      min_separation=25,
    ...                                      model_shape=(15, 15),
    ...                                      flux=(100, 200), fwhm=[3, 8])
    >>> xypos = zip(sources['x_0'], sources['y_0'])
    >>> psfphot = fit_2dgaussian(data, xypos=xypos, fit_shape=7,
    ...                          fix_fwhm=False)
    >>> phot_tbl = psfphot.results
    >>> len(phot_tbl)
    5

    Here we show only a few columns of the photometry table:

    >>> cols = ['x_fit', 'y_fit', 'fwhm_fit', 'flux_fit']
    >>> for col in cols:
    ...     phot_tbl[col].info.format = '.4f'  # optional format
    >>> print(phot_tbl[['id'] + cols])
     id  x_fit   y_fit  fwhm_fit flux_fit
    --- ------- ------- -------- --------
      1 61.7787 74.6905   5.6947 147.9988
      2 30.2017 27.5858   5.2138 123.2373
      3 10.5237 82.3776   7.6551 180.1881
      4  8.4214 12.0369   3.2026 192.3530
      5 76.9412 35.9061   6.6600 126.6130
    """
    return _fit_2dgaussian(data, xypos=xypos, fwhm=fwhm, fix_fwhm=fix_fwhm,
                           fit_shape=fit_shape, mask=mask, error=error)


def _fit_2dgaussian(data, *, xypos=None, fwhm=None, fix_fwhm=True,
                    fit_shape=None, mask=None, error=None,
                    warn_no_convergence=True):
    """
    Fit a 2D Gaussian model to one or more sources in an image.

    The parameters are the same as for `fit_2dgaussian`, with the
    addition of ``warn_no_convergence``.

    Parameters
    ----------
    warn_no_convergence : bool, optional
        Whether the `~photutils.psf.PSFPhotometry` object emits its
        warning if one or more fits may not have converged.

    Returns
    -------
    result : `~photutils.psf.PSFPhotometry`
        The PSF-fitting photometry results.
    """
    # Avoid a circular import with photutils.psf.photometry
    from photutils.psf.photometry import PSFPhotometry

    # Mask nonfinite values
    mask = _make_mask(data, mask)

    if xypos is None:
        xypos = centroid_com(data, mask=mask)
    if isinstance(xypos, Iterator):
        # Consume iterators such as zip, map, and generators
        xypos = list(xypos)
    xypos = np.atleast_2d(xypos)

    if fit_shape is None:
        if len(xypos) > 1:
            msg = ('fit_shape is required when fitting multiple sources. If '
                   'fit_shape is not provided, then the fit may not converge '
                   'or may give poor results. For multiple sources, you '
                   'should provide a fit_shape value that is appropriate for '
                   'the size of the sources in your image.')
            raise ValueError(msg)

        fit_shape = data.shape
        # Ensure odd shape required by the PSF photometry fitting.
        # Here we trim the even edges by 1 pixel.
        fit_shape = tuple(s - 1 if s % 2 == 0 else s for s in fit_shape)

        msg = ('fit_shape is None, so the input data array is assumed to be '
               'a cutout image containing only one source. If your input '
               'data is not a cutout image, then the fit may not converge '
               'or may give poor results. For noncutout input data, you '
               'should provide a fit_shape value that is appropriate for '
               'the size of the sources in your image. '
               f'Using fit_shape={fit_shape}.')
        warnings.warn(msg, AstropyUserWarning)
    else:
        fit_shape = as_pair('fit_shape', fit_shape, lower_bound=(1, 1),
                            check_odd=True)

    flux_init = []
    for yxpos in xypos[:, ::-1]:
        try:
            cutout = CutoutImage(data, yxpos, tuple(fit_shape))
        except NoOverlapError:
            # PSFPhotometry flags a source whose fit region is off the
            # image, so it only needs a finite placeholder here
            zero_flux = 0.0
            if isinstance(data, Quantity):
                zero_flux <<= data.unit
            flux_init.append(zero_flux)
            continue
        good = np.isfinite(cutout.data)
        if mask is not None:
            mask_cutout = CutoutImage(mask, yxpos, tuple(fit_shape))
            good &= ~mask_cutout.data
        flux_init.append(np.sum(cutout.data[good]))

    if isinstance(data, Quantity):
        flux_init <<= data.unit

    init_params = QTable()
    init_params['x'] = xypos[:, 0]
    init_params['y'] = xypos[:, 1]
    init_params['flux'] = flux_init

    if fwhm is None:
        fwhm = np.mean(fit_shape) / 2.0
    init_params['fwhm'] = fwhm

    model = CircularGaussianPRF(fwhm=fwhm)
    model.fwhm.min = 0.0
    if not fix_fwhm:
        model.fwhm.fixed = False

    phot = PSFPhotometry(model, fit_shape)
    phot._warn_no_convergence = warn_no_convergence
    _ = phot(data, mask=mask, error=error, init_params=init_params)

    return phot


def fit_fwhm(data, *, xypos=None, fwhm=None, fit_shape=None, mask=None,
             error=None):
    """
    Fit the FWHM of one or more sources in an image.

    This convenience function uses a
    `~photutils.psf.CircularGaussianPRF` model to fit the sources using
    the `~photutils.psf.PSFPhotometry` class.

    Nonfinite values (e.g., NaN or inf) in the ``data`` array are
    automatically masked.

    Parameters
    ----------
    data : 2D array
        The 2D array of the image. The input array must be background
        subtracted.

    xypos : array-like, optional
        The initial (x, y) pixel coordinates of the sources as a list
        of tuples or a 2D array. If `None`, then one source will be fit
        with an initial position using the center-of-mass centroid of
        the ``data`` array.

    fwhm : float, optional
        The initial guess for the FWHM of the Gaussian PSF model. If
        `None`, then the initial guess is half the mean of the x and y
        sizes of the ``fit_shape`` values.

    fit_shape : int or tuple of two ints, optional
        The shape of the fitting region. Each element must be a positive
        odd number. If a scalar, then it is assumed to be a square. If
        `None`, then the shape of the input ``data`` is used, with any
        even dimension reduced by one pixel, and a warning is issued.
        ``fit_shape`` must be given when fitting more than one source.

    mask : array-like (bool), optional
        A boolean mask with the same shape as the input ``data``, where
        a `True` value indicates the corresponding element of ``data``
        is masked.

    error : 2D array, optional
        The pixel-wise Gaussian 1-sigma errors of the input
        ``data``. ``error`` is assumed to include *all* sources
        of error, including the Poisson error of the sources (see
        `~photutils.utils.calc_total_error`). ``error`` must have the
        same shape as the input ``data``. If a `~astropy.units.Quantity`
        array, then ``data`` must also be a `~astropy.units.Quantity`
        array with the same units.

    Returns
    -------
    fwhm : `~numpy.ndarray`
        The FWHM of the sources. The fitted FWHM values are constrained
        to be nonnegative. The value is NaN for a source that could
        not be fit (e.g., a fully masked source).

    Warns
    -----
    `~astropy.utils.exceptions.AstropyUserWarning`
        If one or more fits may not have converged, or if ``fit_shape``
        is `None`.

    See Also
    --------
    fit_2dgaussian : Fit a 2D Gaussian model to one or more sources in an
                     image.

    Notes
    -----
    The source(s) are fit using the :func:`fit_2dgaussian` function,
    which uses a `~photutils.psf.CircularGaussianPRF` model with the
    `~photutils.psf.PSFPhotometry` class. The initial guess for the
    flux is the sum of the pixel values within the fitting region. If
    ``fwhm`` is `None`, then the initial guess for the FWHM is half the
    mean of the x and y sizes of the ``fit_shape`` values.

    The `~photutils.psf.CircularGaussianPRF` model is a Gaussian that
    is integrated over the pixels. The returned FWHM is the FWHM of the
    Gaussian before that integration, which is smaller than the FWHM of
    the pixelated image of the source. The integration over a pixel adds
    1/12 pixel**2 to the variance of the profile, so the FWHM of the
    pixelated image is approximately ``sqrt(fwhm**2 + 8 * ln(2) / 12)``,
    or ``sqrt(fwhm**2 + 0.462)``, in pixels. The two widths differ by
    about 3% for a FWHM of 3 pixels, 6% for 2 pixels, and 21% for 1
    pixel.

    The fitter warnings are suppressed during the fits using the
    process-global warning filters, so warnings raised by other threads
    while this function runs may also be suppressed on
    non-free-threaded Python builds.

    Examples
    --------
    Fit the FWHM of a single source (e.g., a cutout image):

    >>> import numpy as np
    >>> from photutils.psf import CircularGaussianPRF, fit_fwhm
    >>> yy, xx = np.mgrid[:51, :51]
    >>> model = CircularGaussianPRF(x_0=22.17, y_0=28.87, fwhm=3.123, flux=9.7)
    >>> data = model(xx, yy)
    >>> fwhm = fit_fwhm(data, fit_shape=7)
    >>> fwhm
    array([3.123])

    Fit the FWHMs of multiple sources in an image:

    >>> import numpy as np
    >>> from photutils.psf import (CircularGaussianPRF, fit_fwhm,
    ...                            make_psf_model_image)
    >>> model = CircularGaussianPRF()
    >>> data, sources = make_psf_model_image((100, 100), model, 5,
    ...                                      min_separation=25,
    ...                                      model_shape=(15, 15),
    ...                                      flux=(100, 200), fwhm=[3, 8])
    >>> xypos = zip(sources['x_0'], sources['y_0'])
    >>> fwhms = fit_fwhm(data, xypos=xypos, fit_shape=7)
    >>> fwhms
    array([5.69467204, 5.21376414, 7.65508658, 3.20255356, 6.66003098])
    """
    phot = _fit_2dgaussian(data, xypos=xypos, fwhm=fwhm, fix_fwhm=False,
                           fit_shape=fit_shape, mask=mask, error=error,
                           warn_no_convergence=False)

    # The PSFPhotometry warning refers to its results table, which is
    # not returned here
    flags = np.asarray(phot.results['flags'])
    if np.any(flags & PSF_FLAGS.NO_CONVERGENCE):
        msg = ('One or more fit(s) may not have converged. Please '
               'carefully check your results. You may need to change '
               'the input "xypos" and "fit_shape" parameters.')
        warnings.warn(msg, AstropyUserWarning)

    return np.array(phot.results['fwhm_fit'])


def _interpolate_missing_data(data, mask, *, method='cubic'):
    """
    Interpolate missing data as identified by the ``mask`` keyword.

    Parameters
    ----------
    data : 2D `~numpy.ndarray`
        An array containing the 2D image.

    mask : 2D bool `~numpy.ndarray`
        A 2D boolean mask array with the same shape as the input
        ``data``, where a `True` value indicates the corresponding
        element of ``data`` is masked. The masked data points are those
        that will be interpolated.

    method : {'cubic', 'nearest'}, optional
        The method used to interpolate the missing data:

        * ``'cubic'``:  Masked data are interpolated using 2D cubic
          splines. If any masked pixels cannot be interpolated using
          cubic interpolation (e.g., at the edges), they will be filled
          using nearest-neighbor interpolation as a fallback.

        * ``'nearest'``:  Masked data are interpolated using
          nearest-neighbor interpolation.

    Returns
    -------
    data_interp : 2D `~numpy.ndarray`
        The interpolated 2D image. All masked pixels are guaranteed
        to be filled if there are any valid (unmasked) pixels. If all
        pixels are masked, the returned array will contain NaN values.
    """
    data_interp = np.array(data, dtype=float)

    if len(data_interp.shape) != 2:
        msg = 'data must be a 2D array'
        raise ValueError(msg)

    if mask.shape != data.shape:
        msg = 'mask and data must have the same shape'
        raise ValueError(msg)

    if not np.any(mask):
        return data_interp

    # Check if all pixels are masked - cannot interpolate
    if np.all(mask):
        data_interp[:] = np.nan
        return data_interp

    # Initialize the interpolator
    y, x = np.indices(data_interp.shape)
    xy = np.dstack((x[~mask].ravel(), y[~mask].ravel()))[0]
    z = data_interp[~mask].ravel()

    # Interpolate the missing data
    if method == 'nearest':
        interpol = interpolate.NearestNDInterpolator(xy, z)
    elif method == 'cubic':
        try:
            interpol = interpolate.CloughTocher2DInterpolator(xy, z)
        except QhullError:
            # Too few or collinear valid pixels for triangulation
            interpol = interpolate.NearestNDInterpolator(xy, z)
    else:
        msg = 'Unsupported interpolation method'
        raise ValueError(msg)

    xy_missing = np.dstack((x[mask].ravel(), y[mask].ravel()))[0]
    data_interp[mask] = interpol(xy_missing)

    # For cubic interpolation, some edge pixels may not be interpolated
    # (NaN values). Use nearest-neighbor interpolation as a fallback.
    if method == 'cubic':
        remaining_mask = ~np.isfinite(data_interp)
        if np.any(remaining_mask):
            xy_valid = np.dstack((x[~remaining_mask].ravel(),
                                  y[~remaining_mask].ravel()))[0]
            z_valid = data_interp[~remaining_mask].ravel()
            interpol_nn = interpolate.NearestNDInterpolator(xy_valid, z_valid)
            xy_remaining = np.dstack((x[remaining_mask].ravel(),
                                      y[remaining_mask].ravel()))[0]
            data_interp[remaining_mask] = interpol_nn(xy_remaining)

    return data_interp


def _validate_psf_model(psf_model):
    """
    Validate the PSF model.

    The PSF model must be an instance of `astropy.modeling.Model`. It
    must also be two-dimensional and have a single output.

    Parameters
    ----------
    psf_model : `astropy.modeling.Model`
        The PSF model to validate.

    Returns
    -------
    psf_model : `astropy.modeling.Model`
        The validated PSF model.

    Raises
    ------
    TypeError
        If the PSF model is not an Astropy Model instance.

    ValueError
        If the PSF model is not two-dimensional with n_inputs=2 and
        n_outputs=1.
    """
    if not isinstance(psf_model, Model):
        msg = 'psf_model must be an Astropy Model subclass'
        raise TypeError(msg)

    if psf_model.n_inputs != 2 or psf_model.n_outputs != 1:
        msg = ('psf_model must be two-dimensional with '
               'n_inputs=2 and n_outputs=1')
        raise ValueError(msg)

    return psf_model


def _get_psf_model_main_params(psf_model):
    """
    Get the names of the main PSF model parameters corresponding to x,
    y, and flux.

    The PSF model must have parameters called 'x_0', 'y_0', and
    'flux' or it must have 'x_name', 'y_name', and 'flux_name'
    attributes. Otherwise, a `ValueError` is raised.

    The PSF model must be an instance of `astropy.modeling.Model`. It
    must also be two-dimensional and have a single output.

    Parameters
    ----------
    psf_model : `astropy.modeling.Model`
        The PSF model to validate.

    Returns
    -------
    model_params : tuple
        A tuple of the PSF model parameter names. These are always
        returned in the order of (x, y, flux).
    """
    psf_model = _validate_psf_model(psf_model)

    params1 = ('x_0', 'y_0', 'flux')
    params2 = ('x_name', 'y_name', 'flux_name')
    if all(name in psf_model.param_names for name in params1):
        model_params = params1
    elif all(params := [getattr(psf_model, name, None) for name in params2]):
        model_params = tuple(params)
    else:
        msg = 'Invalid PSF model - could not find PSF parameter names'
        raise ValueError(msg)

    return model_params


def _format_name_list(names):
    """
    Format names as a comma-separated list that ends a sentence.

    Parameters
    ----------
    names : list of str
        The names to format.

    Returns
    -------
    result : str
        The formatted list.
    """
    return f"{', '.join(names[:-1])}, and {names[-1]}."


_COLNAME_PLACEHOLDERS = {
    '<x_colnames>': _format_name_list(
        [f"``'{name}'``" for name in _X_COLNAMES]),
    '<y_colnames>': _format_name_list(
        [f"``'{name}'``" for name in _Y_COLNAMES]),
    '<flux_colnames>': _format_name_list(
        [f"``'{name}'``" for name in _FLUX_COLNAMES]),
}


def _fill_colname_placeholders(docstring):
    """
    Replace the column name placeholders in a docstring.

    Each placeholder must be alone on its line, optionally after a
    ``*`` bullet marker. The replacement text is wrapped using the
    indentation of that line, which keeps it aligned on all Python
    versions, including Python 3.13+, which strips the common leading
    whitespace from docstrings at compile time.

    Parameters
    ----------
    docstring : str
        The input docstring.

    Returns
    -------
    result : str
        The docstring with the placeholders replaced.
    """
    placeholders = '|'.join(_COLNAME_PLACEHOLDERS)
    pattern = re.compile(rf'^([ \t]*)(\* )?({placeholders})[ \t]*$',
                         re.MULTILINE)

    def replace(match):
        indent, bullet, placeholder = match.groups(default='')
        return textwrap.fill(_COLNAME_PLACEHOLDERS[placeholder], width=72,
                             initial_indent=f'{indent}{bullet}',
                             subsequent_indent=indent + ' ' * len(bullet),
                             break_long_words=False, break_on_hyphens=False)

    return pattern.sub(replace, docstring)


def _update_colname_docstring(obj):
    """
    Decorator to replace the column name placeholders in a docstring.

    Parameters
    ----------
    obj : class or function
        The object whose docstring is updated in place.

    Returns
    -------
    obj : class or function
        The input object.
    """
    if obj.__doc__ is not None:
        obj.__doc__ = _fill_colname_placeholders(obj.__doc__)
    return obj


def _create_call_docstring(*, iterative=False):
    """
    Decorator factory to create the __call__ method docstring for PSF
    photometry methods.

    This decorator factory creates a decorator that provides a base
    docstring for PSF photometry methods and customizes it based on the
    class type (PSFPhotometry vs IterativePSFPhotometry).

    Parameters
    ----------
    iterative : bool, optional
        If True, customize the docstring for IterativePSFPhotometry.
        If False, customize for PSFPhotometry.

    Returns
    -------
    decorator : callable
        A method decorator that updates the method's docstring.
    """
    def decorator(func):
        """
        Method decorator that updates the method's docstring.
        """
        base_docstring = """
        Perform PSF photometry.

        Parameters
        ----------
        data : 2D `~numpy.ndarray`, `~numpy.ma.MaskedArray`, \
                `~astropy.units.Quantity`, or `~astropy.nddata.NDData`
            The 2D array on which to perform photometry. Invalid data
            values (i.e., NaN or inf) are automatically masked. If
            ``data`` is a `~numpy.ma.MaskedArray`, its mask is combined
            with the input ``mask``. If an `~astropy.nddata.NDData`
            object is input, its ``data``, ``mask``, ``uncertainty``,
            ``unit``, and ``wcs`` attributes are used, and the ``mask``,
            ``error``, and ``wcs`` keywords must not be set. Like the
            ``wcs`` keyword, a ``wcs`` attribute must be a
            two-dimensional celestial WCS. A ``wcs`` attribute that
            is not is deprecated and is ignored.

        mask : 2D bool `~numpy.ndarray`, optional
            A boolean mask with the same shape as ``data``, where
            a `True` value indicates the corresponding element of
            ``data`` is masked. Nonboolean mask arrays are coerced with
            `~numpy.ndarray.astype`, so any nonzero value is treated as
            masked.

        error : 2D `~numpy.ndarray`, optional
            The pixel-wise 1-sigma errors of the input ``data``.
            ``error`` is assumed to include *all* sources of error,
            including the Poisson error of the sources. ``error`` must
            have the same shape as the input ``data``. If ``data`` is a
            `~astropy.units.Quantity` array, then ``error`` must also be
            a `~astropy.units.Quantity` array with the same units.
            The ``error`` values of the unmasked pixels that are fit
            must be finite and strictly positive. Otherwise, a
            `ValueError` is raised.

        init_params : `~astropy.table.Table` or `None`, optional
            A table containing the initial guesses of the model
            parameters (e.g., x, y, flux) for each
            source{init_params_suffix}. If input, the table must
            include the initial x and y values. If `None`, the
            ``finder`` keyword must be defined and is used to find
            the sources. If the initial flux values are not included,
            then the ``aperture_radius`` keyword must be defined to
            measure the initial flux values. Note that the initial
            flux values refer to the model flux parameters and are
            not corrected for local background values (computed using
            ``local_bkg_estimator`` or input in a ``local_bkg`` column).
            The x and y column names must have the same suffix (e.g.,
            ``'x_centroid'`` and ``'y_centroid'``). The allowed column
            names are:

            * <x_colnames>

            * <y_colnames>

            * <flux_colnames>

            * If the PSF model has additional free parameters that are
              fit, they can be included in the table. The column names
              must match the parameter names in the PSF model. They can
              also be suffixed with either the ``'_fit'`` or ``'_init'``
              suffix. The suffix search order is ``'_fit'``, ``'_init'``,
              and ``''`` (no suffix). For example, if the PSF model has
              an additional parameter named "sigma", then the allowed
              column names are: ``'sigma_fit'``, ``'sigma_init'``, and
              ``'sigma'``. If the column name is not found in the
              table, then the default value from the PSF model will be
              used.

            The parameter names are searched in the input table in the
            above order, stopping at the first match. A table of
            previous results therefore restarts the fit from its fitted
            values. If any fitted value in a row is nonfinite or
            masked, then the initial values in that row are used
            instead.

            If ``data`` is a `~astropy.units.Quantity` array, then the
            initial flux values in this table must also have
            compatible units.

            The table can also have ``'group_id'`` and ``'local_bkg'``
            columns. If ``'group_id'`` is input, the values will
            be used and ``grouper`` keyword will be ignored. If
            ``local_bkg`` is input, those values will be used and the
            ``local_bkg_estimator`` will be ignored. If ``data`` has
            units, then the ``local_bkg`` values must have compatible
            units. Masked ``local_bkg`` values are replaced by NaN.
            Nonfinite ``local_bkg`` values are not subtracted from the
            data, and those sources are flagged.

            The table can also have an ``'id'`` column of unique source
            identification numbers. If it is not input, the sources are
            numbered from 1 in row order. The output table is sorted by
            ``'id'``.

        wcs : WCS object or `None`, optional
            A world coordinate system (WCS) transformation that
            supports the `astropy shared interface for WCS
            <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_
            (e.g., `astropy.wcs.WCS`, `gwcs.wcs.WCS`). If input, the
            sky positions of the fit source centers and their errors
            are added to the output table. The WCS must support the
            high-level interface (e.g., ``pixel_to_world``). Otherwise,
            a `TypeError` is raised. It must also be a two-dimensional
            celestial WCS. Otherwise, a `ValueError` is raised.

        Returns
        -------
        table : `~astropy.table.QTable` or `None`
            An astropy table with the PSF-fitting results. `None` is
            returned if no sources are found. If ``data`` has units,
            the ``'local_bkg'`` and flux columns have the same units.
            The columns are ordered as listed below, except that all
            of the ``_init`` columns come first, followed by all of
            the ``_fit`` columns, all of the ``_err`` columns, and the
            ``'position_err_covariance_xy'`` column.
            The table will contain the following columns:

            * ``'id'`` : unique identification number for the source

            * ``'group_id'`` : unique identification number for the
              source group

            * ``'group_size'`` : the total number of sources in the group.
              This number includes sources that are in the group,
              but were not fit due to being masked, having no overlap
              with the input data, or having too few pixels
              for a fit.{iter_detected_column}

            * ``'local_bkg'`` : the local background value subtracted
              from the data before the fit (zero if no local background
              was used)

            * ``'x_init'``, ``'x_fit'``, ``'x_err'`` : the initial,
              fit, and error of the source x center

            * ``'y_init'``, ``'y_fit'``, ``'y_err'`` : the initial, fit,
              and error of the source y center

            * ``'flux_init'``, ``'flux_fit'``, ``'flux_err'`` : the
              initial, fit, and error of the source flux

            * ``'<name>_init'``, ``'<name>_fit'``, ``'<name>_err'`` :
              the initial, fit, and error of any additional free model
              parameter, where ``<name>`` is the parameter name

            * ``'position_err_covariance_xy'`` : the covariance of the
              fit source x and y centers, in pixels squared. It is NaN
              if the x or y center is fixed, if the source was not fit,
              or if the ``fitter`` did not return a parameter covariance
              matrix. Together with ``'x_err'`` and ``'y_err'``, it
              describes the position uncertainty of a source whose fit
              x and y centers are correlated (e.g., for an elliptical
              PSF model rotated with respect to the pixel axes).

            * ``'n_pixels_fit'`` : the number of unmasked pixels used to
              fit the source

              .. deprecated:: 3.0
                  The ``'npixfit'`` column name is deprecated and will
                  be removed in version 4.0. Use ``'n_pixels_fit'``
                  instead.

            * ``'qfit'`` : a quality-of-fit metric defined as the sum
              of the absolute value of the fit residuals divided by
              the fit flux. ``'qfit'`` is zero for sources that are
              perfectly fit by the PSF model.

            * ``'cfit'`` : a quality-of-fit metric defined as the
              fit residual (data - model) in the initial central pixel
              value divided by the fit flux. NaN values indicate that
              the central pixel was masked or outside the image, or that
              the source was not fit. Large positive values indicate
              sources that are sharper than the PSF model (e.g., cosmic
              ray, hot pixel, etc.). Large negative values indicate
              sources that are broader than the PSF model.

            * ``'reduced_chi2'`` : the reduced chi-squared statistic. If
              no ``error`` array is provided, ``'reduced_chi2'`` values
              will be NaN.

            * ``'flags'`` : The bitwise quality flags for the source.
              A warning is issued if one or more fits may not have
              converged. See `~photutils.psf.decode_psf_flags` for
              decoding flag values. The flags are:
              <flag_descriptions>

            * ``'sky_position'`` : the sky coordinate of the fit
              source center as a `~astropy.coordinates.SkyCoord`, in
              the coordinate frame of the ``wcs``. This column is
              included only if a celestial ``wcs`` is input.

            * ``'sky_position_lon_err'``, ``'sky_position_lat_err'`` :
              the 1-sigma errors of the sky position along the
              longitude (as a great-circle angle, i.e., including the
              cos(lat) factor) and latitude directions of the celestial
              frame of the ``wcs``, in arcsec. They are computed from
              ``'x_err'``, ``'y_err'``, and
              ``'position_err_covariance_xy'`` with
              `~photutils.utils.pixel_to_sky_covariance`. For an
              equatorial frame (e.g., ICRS), they are the errors along
              the Right Ascension and Declination directions. They are
              NaN where ``'position_err_covariance_xy'`` is NaN (e.g.,
              for a fixed source center), where it is larger in
              absolute value than ``'x_err'`` and ``'y_err'`` allow
              (the position block of the parameter covariance matrix
              is not positive semidefinite), or where the WCS is
              undefined (e.g., outside the bounding box of a gwcs).
              These columns are included only if a celestial ``wcs``
              is input.

            * ``'sky_position_err_covariance_lon_lat'`` : the
              covariance of the longitude and latitude errors of the
              sky position, in arcsec squared. Together with
              ``'sky_position_lon_err'`` and
              ``'sky_position_lat_err'``, it describes the position
              uncertainty on the sky. It is generally nonzero for a
              WCS that is rotated with respect to the pixel axes, even
              if the fit x and y centers are uncorrelated. It is NaN
              where the sky errors are NaN. This column is included
              only if a celestial ``wcs`` is input.

        Notes
        -----
        The ``qfit`` and ``cfit`` metrics are equivalent to the ``q``
        and ``C`` fit metrics defined by the HST PSF photometry
        `hst1pass
        <https://www.stsci.edu/files/live/sites/www/files/home/hst/instr
        umentation/acs/documentation/instrument-science-reports-isrs/_do
        cuments/isr2202.pdf>`_ software. They are also similar to the
        ``chi`` (``qfit``) and ``sharp`` (``cfit``) metrics used by
        `DAOPHOT
        <https://ui.adsabs.harvard.edu/abs/1987PASP...99..191S/abstract>`_.
        """

        if iterative:
            # Customizations for IterativePSFPhotometry
            indent = ' ' * 12
            suffix = (' *only for the first iteration*')
            iter_detected_column = (f"\n\n{indent}* ``'iter_detected'`` : "
                                    'the iteration number in which the\n'
                                    f"{indent}  source was detected")
            customized_docstring = base_docstring.format(
                init_params_suffix=suffix,
                iter_detected_column=iter_detected_column,
            )
        else:
            # Customizations for PSFPhotometry
            customized_docstring = base_docstring.format(
                init_params_suffix='',
                iter_detected_column='',
            )

        # Replace the placeholder with the flag descriptions
        flag_descriptions = define_flag_docstring(PSF_FLAGS, indent=14)
        flag_text = '\n'.join(flag_descriptions)
        customized_docstring = customized_docstring.replace(
            '<flag_descriptions>', flag_text)
        customized_docstring = _fill_colname_placeholders(
            customized_docstring)

        # Update the method's docstring
        func.__doc__ = customized_docstring
        return func

    return decorator
