# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for storing the results of isophote fits.
"""

import warnings

import astropy.units as u
import numpy as np
from astropy.table import Table

from photutils.isophote.geometry import EllipseGeometry
from photutils.isophote.harmonics import (_coefficient_covariance,
                                          _first_and_second_harmonic_design,
                                          _first_and_second_harmonic_function,
                                          _fit_first_and_second_harmonics,
                                          _fit_upper_harmonic,
                                          _upper_harmonic_design)
from photutils.isophote.model import _make_model_image
from photutils.isophote.sample import _sample_std
from photutils.utils._deprecation import (create_empty_deprecated_qtable,
                                          deprecated, deprecated_attribute,
                                          deprecated_getattr,
                                          deprecated_positional_kwargs,
                                          warn_deprecated_attribute)
from photutils.utils._misc import _get_meta
from photutils.utils._repr import make_repr
from photutils.utils._validation import validate_table_columns
from photutils.utils.exceptions import PhotutilsDeprecationWarning

__all__ = ['Isophote', 'IsophoteList']

# The fluxes inside the ellipse and the circle of an isophote are summed
# in blocks of image rows with about this many pixels.
_FLUX_BLOCK_PIXELS = 2**16


# Remove in 4.0
_DEPRECATED_ATTRIBUTES = {
    'grad_error': 'gradient_err',
    'grad_r_error': 'gradient_rel_err',
    'niter': 'n_iter',
    'ndata': 'n_data',
    'nflag': 'n_discarded',
    'intens': 'intensity',
    'int_err': 'intensity_err',
    'eps': 'ellipticity',
    'ellip_err': 'ellipticity_err',
    'grad': 'gradient',
    'pix_stddev': 'pixel_stddev',
    'sarea': 'sector_area',
    'n_flag': 'n_discarded',
    'tflux_e': 'total_flux_ellipse',
    'tflux_c': 'total_flux_circle',
    'npix_e': 'n_pixels_ellipse',
    'npix_c': 'n_pixels_circle',
    'pa': 'orientation',
    'pa_err': 'orientation_err',
    'x0': 'x_center',
    'y0': 'y_center',
    'x0_err': 'x_center_err',
    'y0_err': 'y_center_err',
}

# The version in which each attribute name was deprecated
_DEPRECATED_SINCE = {
    **dict.fromkeys(('grad_error', 'grad_r_error', 'niter', 'ndata',
                     'nflag'), '3.0'),
    **dict.fromkeys(('tflux_e', 'tflux_c', 'npix_e', 'npix_c', 'intens',
                     'int_err', 'eps', 'ellip_err', 'grad', 'pix_stddev',
                     'sarea', 'n_flag', 'pa', 'pa_err', 'x0', 'y0',
                     'x0_err', 'y0_err'), '3.2'),
}

# Remove in 4.0
# The deprecated table column names and the version in which each was
# deprecated. The 'grad_rerror' and 'intens_err' names were table
# column names, not attributes.
_DEPRECATED_COLUMNS = {**_DEPRECATED_ATTRIBUTES,
                       'grad_rerror': 'gradient_rel_err',
                       'intens_err': 'intensity_err'}
_DEPRECATED_COLUMNS_SINCE = {**_DEPRECATED_SINCE, 'grad_rerror': '3.0',
                             'intens_err': '3.2'}

# Remove in 4.0
# The deprecated angle names are not aliases of the new names. They
# return floats in radians, from these private attributes, instead of
# a Quantity in degrees.
_DEPRECATED_RADIANS = {'pa': '_orientation_rad',
                       'pa_err': '_orientation_err_rad'}


def _nan_if_none(value):
    """
    Return NaN in place of `None`, otherwise return the value.
    """
    return np.nan if value is None else value


def _mean_pixel_noise(values, pixel_weights):
    """
    Return the noise of the mean of sample values as the contributions
    of the image pixels.

    The pixels are assumed to have independent noise of equal variance,
    which is estimated from the scatter of the values.

    Parameters
    ----------
    values : 1D `~numpy.ndarray`
        The sample values.

    pixel_weights : `~photutils.isophote.integrator._PixelWeights`
        The image pixels and weights that make up each sample value.

    Returns
    -------
    noise : 1D `~numpy.ndarray`
        The contribution of each pixel in ``pixel_weights.pixels`` to
        the noise of the mean. The variance of the mean is the sum of
        their squares. The contributions are NaN if the pixels do not
        constrain the pixel variance.
    """
    n_values = len(values)
    totals = pixel_weights.project(np.ones((n_values, 1)))[:, 0]

    # The expected sum of the squared deviations from the mean, for
    # pixels with unit variance (see _coefficient_covariance)
    scale = pixel_weights.sum_of_squares - np.sum(totals**2) / n_values
    if not scale > 1.0e-10 * pixel_weights.sum_of_squares:
        return np.full(totals.shape, np.nan)
    pixel_variance = np.sum((values - np.mean(values))**2) / scale

    return np.sqrt(pixel_variance) * totals / n_values


def _to_degrees(angle):
    """
    Convert an angle (float or array) in radians to a
    `~astropy.units.Quantity` in degrees.
    """
    return np.rad2deg(angle) << u.deg


class Isophote:
    """
    Container class to store the results of a single isophote fit.

    The extracted data sample at the given isophote (sampled intensities
    along the elliptical path on the image) is also kept as an attribute
    of this class. The container concept helps in segregating
    information directly related to the sample from information that
    more closely relates to the fitting process, such as status codes,
    errors for isophote parameters, and the like.

    Parameters
    ----------
    sample : `~photutils.isophote.EllipseSample` instance
        The sample information.

    n_iter : int
        The number of iterations used to fit the isophote.

    valid : bool
        The status of the fitting operation.

    stop_code : int
        The fitting stop code:

        * ``0``: Normal.

        * ``1``: Fewer than the prespecified fraction of the extracted
          data points are valid. This also applies to an isophote
          extracted without fitting (``n_iter=0``), except for those
          measured with
          :meth:`~photutils.isophote.Ellipse.measure_isophotes`. When
          :meth:`~photutils.isophote.Ellipse.fit_image` grows outward,
          such an isophote is extracted again with the geometry of the
          previous isophote, and the outward growth stops (or continues
          in noniterative mode up to ``max_sma``, if it is set). If it
          is the first isophote, an empty list is returned instead.

        * ``2``: Exceeded maximum number of iterations.

        * ``3``: The harmonic fit failed (e.g., a singular matrix) or
          there are too few valid data points to fit. Such an isophote
          is always invalid (``valid=False``) and is not included in
          the results of :meth:`~photutils.isophote.Ellipse.fit_image`.
          It is also returned by
          :meth:`~photutils.isophote.Ellipse.measure_isophotes` for an
          ellipse with no valid data points.

        * ``4``: The isophote was extracted with a fixed geometry,
          without fitting. This happens when the semimajor axis length
          is larger than ``max_iterative_sma``, with ``noniterate=True``
          in :meth:`~photutils.isophote.Ellipse.fit_isophote`,
          when :meth:`~photutils.isophote.Ellipse.fit_image`
          switches to noniterative mode, when all the ellipse
          parameters are fixed, and for isophotes measured with
          :meth:`~photutils.isophote.Ellipse.measure_isophotes`.

        * ``5``: No meaningful gradient could be measured, or the
          corrected ellipse diverged (its ellipticity exceeded 0.95
          or its center moved outside of the image). The isophote
          returned by :meth:`~photutils.isophote.Ellipse.fit_isophote`
          has the best geometry found before that.
          :meth:`~photutils.isophote.Ellipse.fit_image` extracts such
          an isophote again with the geometry of the adjacent isophote
          fitted just before it, which has the next smaller semimajor
          axis length when growing outward and the next larger one
          when going inward. After two consecutive isophotes with this
          code, the outward growth stops or continues in noniterative
          mode. If it is the first isophote, an empty list is returned
          instead.

        The geometry errors (``x_center_err``, ``y_center_err``,
        ``ellipticity_err``, and ``orientation_err``) are NaN for an
        isophote whose geometry was not fitted. This is an isophote
        with a stop code of 4, one with a stop code of 1 that was
        extracted without fitting, one with a stop code of 1 or 5 that
        :meth:`~photutils.isophote.Ellipse.fit_image` extracted again
        with the geometry of another isophote, and the central pixel.

    Attributes
    ----------
    geometry : `~photutils.isophote.EllipseGeometry`
        The geometry of the isophote. It is the same object as the
        geometry of the ``sample``. The central pixel has ``sma``,
        ``ellipticity``, and ``orientation`` of zero.

    intensity : float
        The mean intensity along the elliptical path.

    intens : float
        .. deprecated:: 3.2
            Use ``intensity`` instead.

    intensity_err : float
        The error of the mean intensity. It is rms / sqrt(# data
        points) for the ``'mean'`` and ``'median'`` integration modes.
        For the ``'bilinear'`` and ``'nearest_neighbor'`` modes, it
        also takes into account the image pixels shared by the data
        points (see the Notes section of `~photutils.isophote.Ellipse`).
        It is NaN for the central pixel.

    int_err : float
        .. deprecated:: 3.2
            Use ``intensity_err`` instead.

    ellipticity : float
        The ellipticity of the ellipse.

    eps : float
        .. deprecated:: 3.2
            Use ``ellipticity`` instead.

    ellipticity_err : float
        The ellipticity error. It is NaN if the geometry was not fitted
        (see ``stop_code``) or the error could not be computed.

    ellip_err : float
        .. deprecated:: 3.2
            Use ``ellipticity_err`` instead.

    orientation : `~astropy.units.Quantity`
        The orientation of the semimajor axis in degrees, measured
        counterclockwise from the positive x axis.

    pa : float
        .. deprecated:: 3.2
            Use ``orientation`` instead. This attribute is the
            orientation in radians.

    orientation_err : `~astropy.units.Quantity`
        The orientation error in degrees. It is NaN if the geometry was
        not fitted (see ``stop_code``) or the error could not be
        computed.

    pa_err : float
        .. deprecated:: 3.2
            Use ``orientation_err`` instead. This attribute is the
            orientation error in radians.

    x_center_err : float
        The error associated with the center x coordinate. It is NaN if
        the geometry was not fitted (see ``stop_code``) or the error
        could not be computed.

    y_center_err : float
        The error associated with the center y coordinate. It is NaN if
        the geometry was not fitted (see ``stop_code``) or the error
        could not be computed.

    x0, y0 : float
        .. deprecated:: 3.2
            Use ``x_center`` and ``y_center`` instead.

    x0_err, y0_err : float
        .. deprecated:: 3.2
            Use ``x_center_err`` and ``y_center_err`` instead.

    rms : float
        The root-mean-square scatter (sample standard deviation with
        ``ddof=1``) of the intensity values about their mean along the
        elliptical path. It is NaN if there are fewer than two valid
        data points.

    pixel_stddev : float
        The estimate of pixel standard deviation (rms * sqrt(average
        sector integration area)).

    pix_stddev : float
        .. deprecated:: 3.2
            Use ``pixel_stddev`` instead.

    gradient : float
        The local radial intensity gradient. It is zero for the central
        pixel.

    grad : float
        .. deprecated:: 3.2
            Use ``gradient`` instead.

    gradient_err : float
        The measurement error of the local radial intensity gradient.
        For the ``'bilinear'`` and ``'nearest_neighbor'`` integration
        modes, it takes into account the image pixels shared by the
        data points, unlike the ``gradient_err`` of the ``sample``. It
        is NaN if it could not be computed.

    grad_error : float
        .. deprecated:: 3.0
            Use ``gradient_err`` instead.

    gradient_rel_err : float
        The relative error of the local radial intensity gradient. It
        is NaN if it could not be computed.

    grad_r_error : float
        .. deprecated:: 3.0
            Use ``gradient_rel_err`` instead.

    sector_area : float
        The average sector area on the isophote (pixel**2).

    sarea : float
        .. deprecated:: 3.2
            Use ``sector_area`` instead.

    n_data : int
        The number of extracted data points.

    ndata : int
        .. deprecated:: 3.0
            Use ``n_data`` instead.

    n_discarded : int
        The number of discarded data points. Data points can be
        discarded either because they are physically outside the image
        frame boundaries, because they were rejected by sigma clipping,
        or because they are masked or nonfinite.

    nflag : int
        .. deprecated:: 3.0
            Use ``n_discarded`` instead.

    n_flag : int
        .. deprecated:: 3.2
            Use ``n_discarded`` instead.

    niter : int
        .. deprecated:: 3.0
            Use ``n_iter`` instead.

    total_flux_ellipse : float
        The sum of the valid (unmasked and finite) pixel values inside
        the ellipse.

    tflux_e : float
        .. deprecated:: 3.2
            Use ``total_flux_ellipse`` instead.

    total_flux_circle : float
        The sum of the valid (unmasked and finite) pixel values inside
        a circle with the same ``sma`` as the ellipse.

    tflux_c : float
        .. deprecated:: 3.2
            Use ``total_flux_circle`` instead.

    n_pixels_ellipse : int or float
        The total number of valid pixels inside the ellipse. It is NaN
        for the central pixel.

    npix_e : int
        .. deprecated:: 3.2
            Use ``n_pixels_ellipse`` instead.

    n_pixels_circle : int or float
        The total number of valid pixels inside a circle with the same
        ``sma`` as the ellipse. It is NaN for the central pixel.

    npix_c : int
        .. deprecated:: 3.2
            Use ``n_pixels_circle`` instead.

    a3, b3, a4, b4 : float
        The higher-order harmonics that measure the deviations from a
        perfect ellipse. These values are actually the raw harmonic
        amplitudes divided by the absolute value of the local radial
        gradient and the semimajor axis length, so they can directly be
        compared with each other. The ``b4`` parameter is positive for
        galaxies with disky (kite-like) isophotes and negative for
        galaxies with boxy isophotes. They are zero for the central
        pixel, so that it can be used to build model images. They are
        NaN if they could not be computed.

    a3_err, b3_err, a4_err, b4_err : float
        The errors associated with the ``a3``, ``b3``, ``a4``, and
        ``b4`` attributes. They are NaN for the central pixel or if they
        could not be computed.

    Raises
    ------
    ValueError
        If the semimajor axis length of the sample is negative or NaN.
    """

    def __init__(self, sample, n_iter, valid, stop_code):
        self.sample = sample
        self.n_iter = n_iter
        self.valid = valid
        self.stop_code = stop_code
        self.geometry = sample.geometry

        sma = sample.geometry.sma
        if sma == 0:
            self._set_central_values(sample)
        elif sma > 0 and sample.n_valid == 0:
            self._set_empty_values(sample)
        elif sma > 0:
            self._set_measured_values(sample)
        else:
            msg = f'The sma of the sample must be nonnegative, got {sma}'
            raise ValueError(msg)

    def _set_measured_values(self, sample):
        self.intensity = sample.intensity
        self.rms = _sample_std(sample.intensities)

        # The samples of single positions that share pixels are
        # correlated, which the errors take into account.
        pixel_weights = sample._pixel_weights()
        if pixel_weights is None:
            mean_noise = None
            self.intensity_err = self.rms / np.sqrt(sample.n_valid)
        else:
            mean_noise = _mean_pixel_noise(sample.intensities,
                                           pixel_weights)
            self.intensity_err = np.sqrt(np.sum(mean_noise**2))
        self.pixel_stddev = self.rms * np.sqrt(sample.sector_area)
        self.gradient = sample.gradient
        self.gradient_err = self._compute_gradient_err(
            sample, pixel_weights, mean_noise)

        # The sample value is tested because a gradient error that
        # could not be measured is `None` there.
        if sample.gradient_rel_err is None:
            self.gradient_rel_err = np.nan
        else:
            self.gradient_rel_err = self.gradient_err / np.abs(self.gradient)
        self.sector_area = sample.sector_area
        self.n_data = sample.n_valid
        self.n_discarded = sample.n_total - sample.n_valid

        # Flux contained inside ellipse and circle
        (self.total_flux_ellipse, self.total_flux_circle,
         self.n_pixels_ellipse,
         self.n_pixels_circle) = self._compute_fluxes()

        residual = self._compute_errors(pixel_weights=pixel_weights)

        # Deviations from a perfect ellipse. Each upper harmonic is fit
        # to the residuals of the lower harmonic fits.
        (self.a3, self.b3, self.a3_err, self.b3_err,
         residual) = self._compute_deviations(sample, residual, 3,
                                              pixel_weights=pixel_weights)
        (self.a4, self.b4, self.a4_err, self.b4_err,
         _) = self._compute_deviations(sample, residual, 4,
                                       pixel_weights=pixel_weights)

    def _set_empty_values(self, sample):
        # No valid sampled points (e.g., a trial geometry that fell
        # entirely outside the image). Operating on the empty sample
        # arrays would emit numpy warnings (e.g., "Mean of empty
        # slice"), so set nonmeaningful values directly and skip the
        # harmonic computations.
        self.intensity = sample.intensity
        self.rms = np.nan
        self.intensity_err = np.nan
        self.pixel_stddev = np.nan
        self.gradient = sample.gradient
        self.gradient_err = _nan_if_none(sample.gradient_err)
        self.gradient_rel_err = _nan_if_none(sample.gradient_rel_err)
        self.sector_area = sample.sector_area
        self.n_data = sample.n_valid
        self.n_discarded = sample.n_total - sample.n_valid
        self.total_flux_ellipse = self.total_flux_circle = 0.0
        self.n_pixels_ellipse = self.n_pixels_circle = 0
        self._clear_geometry_errors()
        self.a3 = self.b3 = self.a3_err = self.b3_err = np.nan
        self.a4 = self.b4 = self.a4_err = self.b4_err = np.nan

    @classmethod
    def _from_values(cls, geometry, values):
        """
        Create an isophote without a sample from its result values.

        Parameters
        ----------
        geometry : `~photutils.isophote.EllipseGeometry`
            The geometry of the isophote. It supplies ``sma``,
            ``x_center``, ``y_center``, ``ellipticity``, and
            ``orientation``.

        values : dict
            The scalar values of the other isophote attributes, keyed
            by attribute name. The orientation error is stored as a
            float in radians under the ``'_orientation_err_rad'`` key.

        Returns
        -------
        result : `~photutils.isophote.Isophote`
            The isophote, whose ``sample`` is `None`.
        """
        # __init__ computes the values from a sample, so it is skipped.
        isophote = cls.__new__(cls)
        isophote.sample = None
        isophote.geometry = geometry
        for name, value in values.items():
            setattr(isophote, name, value)
        return isophote

    def _set_central_values(self, sample):
        # The central pixel holds a single intensity value, so its
        # errors are not defined and are NaN. The gradient and the
        # harmonic amplitudes are zero so that the central pixel can be
        # used to build model images.
        self.intensity = sample.intensity
        self.rms = np.nan
        self.intensity_err = np.nan
        self.pixel_stddev = np.nan
        self.gradient = 0.0
        self.gradient_err = np.nan
        self.gradient_rel_err = np.nan
        self.sector_area = np.nan
        self.n_data = sample.n_valid
        self.n_discarded = sample.n_total - sample.n_valid

        self.total_flux_ellipse = self.total_flux_circle = np.nan
        self.n_pixels_ellipse = self.n_pixels_circle = np.nan

        self.a3 = self.b3 = 0.0
        self.a4 = self.b4 = 0.0
        self.a3_err = self.b3_err = np.nan
        self.a4_err = self.b4_err = np.nan
        self._clear_geometry_errors()

    # Remove in 4.0
    @property
    def eps(self):
        """
        The ellipticity of the ellipse.

        .. deprecated:: 3.2
            Use ``ellipticity`` instead.
        """
        warn_deprecated_attribute('eps', 'ellipticity', since='3.2',
                                  until='4.0')
        return self.ellipticity

    # Remove in 4.0
    @property
    def x0(self):
        """
        The center x coordinate (pixel).

        .. deprecated:: 3.2
            Use ``x_center`` instead.
        """
        warn_deprecated_attribute('x0', 'x_center', since='3.2',
                                  until='4.0')
        return self.x_center

    # Remove in 4.0
    @property
    def y0(self):
        """
        The center y coordinate (pixel).

        .. deprecated:: 3.2
            Use ``y_center`` instead.
        """
        warn_deprecated_attribute('y0', 'y_center', since='3.2',
                                  until='4.0')
        return self.y_center

    # Remove in 4.0
    @property
    def pa(self):
        """
        The orientation of the semimajor axis as a float in radians.

        .. deprecated:: 3.2
            Use ``orientation`` instead.
        """
        warn_deprecated_attribute('pa', 'orientation', since='3.2',
                                  until='4.0')
        return self._orientation_rad

    # Remove in 4.0
    @property
    def pa_err(self):
        """
        The orientation error as a float in radians.

        .. deprecated:: 3.2
            Use ``orientation_err`` instead.
        """
        warn_deprecated_attribute('pa_err', 'orientation_err', since='3.2',
                                  until='4.0')
        return self._orientation_err_rad

    @pa_err.setter
    def pa_err(self, value):  # numpydoc ignore=GL08
        warn_deprecated_attribute('pa_err', 'orientation_err', since='3.2',
                                  until='4.0')
        self._orientation_err_rad = value

    # The comparison methods are deprecated. Compare the ``sma`` values
    # instead. The isophotes are compared by their semimajor axis
    # length. Objects without a semimajor axis length are not
    # comparable.
    @staticmethod
    def _warn_comparison():
        msg = ('Comparing isophotes was deprecated in version 3.2 and '
               'will be removed in version 4.0. Compare the isophote.sma '
               'values instead.')
        warnings.warn(msg, PhotutilsDeprecationWarning, stacklevel=3)

    def __lt__(self, other):
        self._warn_comparison()
        try:
            return self.sma < other.sma
        except AttributeError:
            return NotImplemented

    def __gt__(self, other):
        self._warn_comparison()
        try:
            return self.sma > other.sma
        except AttributeError:
            return NotImplemented

    def __le__(self, other):
        self._warn_comparison()
        try:
            return self.sma <= other.sma
        except AttributeError:
            return NotImplemented

    def __ge__(self, other):
        self._warn_comparison()
        try:
            return self.sma >= other.sma
        except AttributeError:
            return NotImplemented

    def __eq__(self, other):
        # Equality with an object that has no semimajor axis length is
        # always False, so it is not deprecated.
        if hasattr(other, 'sma'):
            self._warn_comparison()
        try:
            return self.sma == other.sma
        except AttributeError:
            return NotImplemented

    def __repr__(self):
        params = ('sma', 'intensity', 'ellipticity', 'orientation',
                  'x_center', 'y_center', 'stop_code')
        return make_repr(self, params, brackets=True, n_digits=6)

    def __str__(self):
        return str(self.to_table())

    @property
    def sma(self):
        """
        The semimajor axis length (pixels).
        """
        return self.geometry.sma

    @property
    def ellipticity(self):
        """
        The ellipticity of the ellipse.
        """
        return self.geometry.ellipticity

    @property
    def orientation(self):
        """
        The orientation of the semimajor axis as an angular
        `~astropy.units.Quantity` in degrees, measured counterclockwise
        from the positive x axis.
        """
        return _to_degrees(self.geometry._orientation_rad)

    @property
    def _orientation_rad(self):
        return self.geometry._orientation_rad

    @property
    def orientation_err(self):
        """
        The orientation error as an angular `~astropy.units.Quantity`
        in degrees.
        """
        return _to_degrees(self._orientation_err_rad)

    @property
    def x_center(self):
        """
        The center x coordinate (pixel).
        """
        return self.geometry.x_center

    @property
    def y_center(self):
        """
        The center y coordinate (pixel).
        """
        return self.geometry.y_center

    @property
    def step(self):
        """
        The step value of the semimajor axis length used for this
        isophote.

        It is in pixels if ``linear_growth`` is `True` and a relative
        value otherwise. It sets the width of the sampling annulus
        used for the local radial gradient and the area integration
        modes. It is the ``step`` keyword of the method that fit or
        measured the isophote, or the ``step`` keyword of
        :meth:`~photutils.isophote.IsophoteList.from_table`.
        :meth:`~photutils.isophote.Ellipse.measure_isophotes` uses it
        by default.
        """
        return self.geometry._step

    @property
    def linear_growth(self):
        """
        Whether ``step`` is in pixels instead of a relative value.
        """
        return self.geometry._linear_growth

    def _compute_fluxes(self):
        """
        Compute integrated flux inside ellipse, as well as inside a
        circle defined with the same semimajor axis.

        Pixels in a square section enclosing the circle are scanned.
        A pixel is inside the circle or the ellipse if its center is
        inside or on the boundary. Masked and nonfinite pixels are
        excluded.
        """
        # Compute limits of square array that encloses circle.
        geometry = self.sample.geometry
        sma = geometry.sma
        x_center = geometry.x_center
        y_center = geometry.y_center
        image = self.sample.image
        ysize, xsize = image.shape

        imin = max(0, int(x_center - sma - 0.5) - 1)
        jmin = max(0, int(y_center - sma - 0.5) - 1)
        imax = min(xsize, int(x_center + sma + 0.5) + 1)
        jmax = min(ysize, int(y_center + sma + 0.5) + 1)

        # Integrate.
        if (jmax - jmin > 1) and (imax - imin) > 1:
            # The box is scanned in blocks of rows, so that the memory
            # use does not grow with the box size. The block sums are
            # added at the end.
            data = np.ma.getdata(image)
            mask = np.ma.getmask(image)
            dx = np.arange(imin, imax) - x_center
            n_rows = max(1, _FLUX_BLOCK_PIXELS // (imax - imin))
            fluxes_c = []
            fluxes_e = []
            npix_c = 0
            npix_e = 0
            for row in range(jmin, jmax, n_rows):
                rows = slice(row, min(row + n_rows, jmax))
                dy = (np.arange(rows.start, rows.stop)
                      - y_center)[:, np.newaxis]
                in_circle, in_ellipse = self._pixels_in_shapes(dx, dy)

                # Exclude masked and nonfinite pixels.
                block = data[rows, imin:imax]
                good = np.isfinite(block)
                if mask is not np.ma.nomask:
                    good &= ~mask[rows, imin:imax]
                in_circle &= good
                in_ellipse &= good
                fluxes_c.append(block[in_circle].sum())
                npix_c += np.count_nonzero(in_circle)
                fluxes_e.append(block[in_ellipse].sum())
                npix_e += np.count_nonzero(in_ellipse)

            tflux_c = np.sum(fluxes_c)
            tflux_e = np.sum(fluxes_e)
        else:
            tflux_e = 0.0
            tflux_c = 0.0
            npix_e = 0
            npix_c = 0

        return tflux_e, tflux_c, npix_e, npix_c

    def _pixels_in_shapes(self, dx, dy):
        """
        Return whether pixels are inside the circle and the ellipse of
        the isophote.

        A pixel is inside a shape if its center is inside or on the
        boundary.

        Parameters
        ----------
        dx : 1D `~numpy.ndarray`
            The x offsets of the pixel columns from the center.

        dy : 2D `~numpy.ndarray`
            The y offsets of the pixel rows from the center, as a
            column vector.

        Returns
        -------
        in_circle, in_ellipse : 2D bool `~numpy.ndarray`
            Whether each pixel is inside the circle and the ellipse.
            They are the same array if the ellipse is a circle.
        """
        # The pixel membership is tested in Cartesian coordinates, which
        # is much faster than converting the pixels to polar coordinates.
        geometry = self.sample.geometry
        sma = geometry.sma
        in_circle = dx**2 + dy**2 <= sma**2
        if sma == 0 or geometry.ellipticity == 0:
            # The ellipse is the circle. Its equation below would give
            # a slightly different boundary, because the pixel offsets
            # are rotated. Only a pixel at the center is inside both
            # shapes if the sma is zero.
            return in_circle, in_circle

        # The pixel offsets along the semimajor and semiminor axes are
        # compared with the ellipse equation, written without division
        # by the semiminor axis length. The rotation adds rounding
        # errors (e.g., sin(pi) is not zero), so a small relative
        # tolerance keeps the pixels that are exactly on the boundary
        # for any orientation.
        cos_pa = np.cos(geometry._orientation_rad)
        sin_pa = np.sin(geometry._orientation_rad)
        smb = sma * (1.0 - geometry.ellipticity)
        x_major = dx * cos_pa + dy * sin_pa
        y_minor = dy * cos_pa - dx * sin_pa
        in_ellipse = ((x_major * smb)**2 + (y_minor * sma)**2
                      <= (sma * smb)**2 * (1.0 + 1e-14))
        return in_circle, in_ellipse

    @staticmethod
    def _compute_gradient_err(sample, pixel_weights, mean_noise):
        """
        Compute the error of the local radial gradient.

        The gradient is the difference between the mean intensities
        of the gradient sample and of the sample, divided by the
        difference of their semimajor axis lengths. If the sample
        values are not samples of single positions (``pixel_weights``
        is `None`), the error is the one computed by the sample, which
        treats the values as independent. Otherwise, it takes into
        account the pixels shared by the values of each sample and by
        the two samples. The error is NaN if it could not be measured.
        """
        gradient_err = _nan_if_none(sample.gradient_err)
        if pixel_weights is None or not np.isfinite(gradient_err):
            return gradient_err

        gradient_sample = sample._gradient_sample
        gradient_values = gradient_sample.intensities
        gradient_weights = gradient_sample._pixel_weights()
        variance = np.sum(mean_noise**2)
        if gradient_weights is None:
            variance += (_sample_std(gradient_values)**2
                         / len(gradient_values))
        else:
            gradient_noise = _mean_pixel_noise(gradient_values,
                                               gradient_weights)

            # The pixels shared by the two samples. Both pixel arrays
            # are sorted.
            pixels = pixel_weights.pixels
            gradient_pixels = gradient_weights.pixels
            index = np.searchsorted(gradient_pixels, pixels)
            index[index == len(gradient_pixels)] = 0
            shared = gradient_pixels[index] == pixels
            variance += (np.sum(gradient_noise**2)
                         - 2.0 * np.sum(mean_noise[shared]
                                        * gradient_noise[index[shared]]))

        return (np.sqrt(variance)
                / (gradient_sample.geometry.sma - sample.geometry.sma))

    def _compute_deviations(self, sample, residual, n, *,
                            pixel_weights=None):
        """
        Compute deviations from a perfect ellipse, based on the
        amplitudes and errors for harmonic "n".

        As in the STSDAS ellipse task, the upper harmonic is fit,
        together with a constant term, to the residual intensities
        after the lower harmonics were subtracted. The residuals after
        this harmonic is also subtracted are returned for the fit of
        the next harmonic. If ``residual`` is `None` (the lower harmonic
        fit could not be done) or the gradient is zero, all of the
        returned values are NaN or `None`.
        """
        # The amplitudes are divided by the gradient, so they cannot be
        # computed for a zero gradient.
        if residual is None or sample.gradient == 0:
            return np.nan, np.nan, np.nan, np.nan, None

        try:
            # Upper (third and fourth) harmonics
            phi = sample.angles
            up_coeffs, up_inv_hessian = _fit_upper_harmonic(phi, residual, n)

            scale = self.sma * abs(sample.gradient)
            a = up_coeffs[1] / scale
            b = up_coeffs[2] / scale

            up_model = (up_coeffs[0] + up_coeffs[1] * np.sin(n * phi)
                        + up_coeffs[2] * np.cos(n * phi))
            residual = residual - up_model
            design = (None if pixel_weights is None
                      else _upper_harmonic_design(phi, n))

            # The residuals have lost the degrees of freedom of the
            # lower harmonic fits too. The constant term of each upper
            # harmonic fit repeats the mean of the first fit.
            fitted_design = np.column_stack(
                [_first_and_second_harmonic_design(phi)]
                + [_upper_harmonic_design(phi, order)[:, 1:]
                   for order in range(3, n + 1)])
            up_covariance = _coefficient_covariance(
                up_inv_hessian, residual, pixel_weights=pixel_weights,
                design=design, fitted_design=fitted_design)

            ce = np.sqrt(np.diag(up_covariance))

            # This comes from the old code. Likely it was based on
            # empirical experience with the STSDAS task, so we leave
            # it here without too much thought.
            # The sample value is tested because a gradient error that
            # could not be measured is `None` there, while a measured
            # relative error can also be NaN. Both are NaN on the
            # isophote.
            gre = (self.gradient_rel_err
                   if sample.gradient_rel_err is not None else 0.8)

            # The relative amplitude error is combined in quadrature with
            # the relative gradient error. The errors are written in a
            # form that does not divide by the amplitudes, which can be
            # zero.
            a_err = np.sqrt((ce[1] / scale)**2 + (a * gre)**2)
            b_err = np.sqrt((ce[2] / scale)**2 + (b * gre)**2)

        except Exception:  # we want to catch everything
            return np.nan, np.nan, np.nan, np.nan, None

        return a, b, a_err, b_err, residual

    def _compute_errors(self, *, pixel_weights=None):
        """
        Compute parameter errors based on the diagonal of the covariance
        matrix of the four harmonic coefficients for harmonics n=1 and
        n=2.

        The errors are NaN if the geometry was not fitted (stop code 4,
        or stop code 1 without iterations), as in the STSDAS ellipse
        task, or if they cannot be computed. The residual intensities
        of the first and second harmonic fit are returned for the upper
        harmonic fits, or `None` if that fit could not be done.
        """
        self._clear_geometry_errors()

        # The residual variance needs more data points than fitted
        # coefficients.
        if self.sample.n_valid <= 5:
            return None

        try:
            coeffs, covariance = _fit_first_and_second_harmonics(
                self.sample.angles, self.sample.intensities)
            model = _first_and_second_harmonic_function(self.sample.angles,
                                                        coeffs)
            residual = self.sample.intensities - model

            # The errors of a geometry that was not fitted are not
            # measured. The errors are divided by the gradient, so they
            # cannot be computed for a zero gradient.
            if (self.stop_code == 4
                    or (self.stop_code == 1 and self.n_iter == 0)
                    or self.gradient == 0):
                return residual

            design = (None if pixel_weights is None
                      else _first_and_second_harmonic_design(
                          self.sample.angles))
            errors = np.sqrt(np.diagonal(_coefficient_covariance(
                covariance, residual, pixel_weights=pixel_weights,
                design=design)))

            eps = self.sample.geometry.ellipticity
            orientation_rad = self.sample.geometry._orientation_rad

            # Parameter errors result from direct projection of
            # coefficient errors. These showed to be the error estimators
            # that best convey the errors measured in Monte Carlo
            # experiments (see Busko 1996, ASPC 101, 139).
            ea = abs(errors[2] / self.gradient)
            eb = abs(errors[1] * (1.0 - eps) / self.gradient)
            self.x_center_err = np.sqrt((ea * np.cos(orientation_rad))**2
                                        + (eb * np.sin(orientation_rad))**2)
            self.y_center_err = np.sqrt((ea * np.sin(orientation_rad))**2
                                        + (eb * np.cos(orientation_rad))**2)
            self.ellipticity_err = (abs(2.0 * errors[4] * (1.0 - eps)
                                        / self.sma / self.gradient))
            if abs(eps) > np.finfo(float).resolution:
                self._orientation_err_rad = (
                    abs(2.0 * errors[3] * (1.0 - eps) / self.sma
                        / self.gradient / (1.0 - (1.0 - eps)**2)))
            else:
                self._orientation_err_rad = 0.0
        except Exception:  # we want to catch everything
            self._clear_geometry_errors()
            return None

        return residual

    def _clear_geometry_errors(self):
        """
        Set the geometry errors to NaN, for a geometry that was not
        fitted or whose errors cannot be computed.
        """
        self.x_center_err = np.nan
        self.y_center_err = np.nan
        self._orientation_err_rad = np.nan
        self.ellipticity_err = np.nan

    def _fix_geometry(self, isophote):
        """
        Fix the geometry of this isophote to be identical to the input
        isophote. See the deprecated ``fix_geometry`` method.
        """
        self.geometry.ellipticity = isophote.geometry.ellipticity
        self.geometry._orientation_rad = isophote.geometry._orientation_rad
        self.geometry.x_center = isophote.geometry.x_center
        self.geometry.y_center = isophote.geometry.y_center

        # The initial polar radius and sector width depend on the
        # ellipticity, so they must be recomputed for the new geometry.
        self.geometry._reset_sma_dependent_attributes()

    @deprecated('3.2', until='4.0')
    def fix_geometry(self, isophote):
        """
        Fix the geometry of a problematic isophote to be identical to
        the input isophote.

        This method should be called when the fitting goes berserk and
        delivers an isophote with bad geometry, such as ellipticity > 1
        or another meaningless situation. This is not a problem in
        itself when fitting any given isophote, but will create an error
        when the affected isophote is used as starting guess for the
        next fit.

        The semimajor axis length is not changed, and the sampled data
        and derived attributes (e.g., ``intensity``) are not recomputed.

        Parameters
        ----------
        isophote : `~photutils.isophote.Isophote` instance
            The isophote from which to take the geometry information.
        """
        self._fix_geometry(isophote)

    def sampled_coordinates(self):
        """
        Return the (x, y) coordinates where the image was sampled in
        order to get the intensities associated with this isophote.

        Returns
        -------
        x, y : 1D `~numpy.ndarray`
            The x and y coordinates as 1D arrays.

        Raises
        ------
        ValueError
            If the isophote has no sample, which is the case for
            isophotes created by
            `~photutils.isophote.IsophoteList.from_table`.
        """
        if self.sample is None:
            msg = ('The isophote has no sample. Use '
                   'Ellipse.measure_isophotes to sample an image along '
                   'it.')
            raise ValueError(msg)
        return self.sample.coordinates()

    def to_aperture(self):
        """
        Return the ellipse of this isophote as an
        `~photutils.aperture.EllipticalAperture`.

        The aperture can be used to plot the ellipse with its
        :meth:`~photutils.aperture.EllipticalAperture.plot` method.
        Unlike the coordinates returned by
        :meth:`~photutils.isophote.Isophote.sampled_coordinates`, the
        aperture is the complete ellipse and does not depend on the
        sampled data points.

        Returns
        -------
        aperture : `~photutils.aperture.EllipticalAperture`
            The aperture with the center, semimajor axis length,
            ellipticity, and orientation of this isophote.

        Raises
        ------
        ValueError
            If the semimajor axis length is not positive, which is the
            case for the central pixel, or the ellipticity is 1 or
            larger.
        """
        return self.geometry.to_aperture()

    def to_table(self):
        """
        Return the default isophote parameters as an astropy
        `~astropy.table.QTable`.

        Returns
        -------
        result : `~astropy.table.QTable`
            A one-row table with the default isophote parameters (see
            ``IsophoteList.default_columns``). The
            ``orientation`` and ``orientation_err`` columns are
            `~astropy.units.Quantity` columns in degrees.
        """
        return _isophote_list_to_table([self])


# Remove in 4.0
# The other deprecated names were plain instance attributes, so they are
# properties that read and write the new attributes.
for _name, _new_name in _DEPRECATED_ATTRIBUTES.items():
    if _name not in ('eps', 'pa', 'pa_err', 'x0', 'y0'):
        setattr(Isophote, _name,
                deprecated_attribute(_name, _new_name,
                                     _DEPRECATED_SINCE[_name], until='4.0'))

del _name, _new_name


class IsophoteList:
    """
    Container class that provides the same attributes as the
    `~photutils.isophote.Isophote` class, but for a list of isophotes.

    The attributes of this class are arrays representing the values of
    the attributes for the entire list of `~photutils.isophote.Isophote`
    instances. See the `~photutils.isophote.Isophote` class for a
    description of the attributes.

    The class provides basic list behavior, such as indexing, slicing,
    appending, and the ``+`` and ``+=`` operators.

    Parameters
    ----------
    iso_list : list of `~photutils.isophote.Isophote`
        A list of `~photutils.isophote.Isophote` instances.

    Attributes
    ----------
    default_columns : list of str
        The names of the properties included in the output of
        `to_table` when ``columns`` is `None`. The list can be changed.
        It is copied to the lists created by slicing or adding.
    """

    def __init__(self, iso_list):
        self._list = iso_list
        self.default_columns = list(_DEFAULT_COLUMNS)

    # Remove in 4.0
    def __getattr__(self, name):
        if name in _DEPRECATED_RADIANS:
            warn_deprecated_attribute(name, _DEPRECATED_ATTRIBUTES[name],
                                      since=_DEPRECATED_SINCE[name],
                                      until='4.0')
            return self._collect_as_array(_DEPRECATED_RADIANS[name])
        return deprecated_getattr(self, name, _DEPRECATED_ATTRIBUTES,
                                  since=_DEPRECATED_SINCE, until='4.0')

    def __repr__(self):
        overrides = {'n_isophotes': len(self)}
        if self._list:
            sma = [isophote.sma for isophote in self._list]
            overrides['min_sma'] = min(sma)
            overrides['max_sma'] = max(sma)
        return make_repr(self, list(overrides), overrides=overrides,
                         brackets=True, n_digits=6)

    def __str__(self):
        return str(self.to_table())

    def __len__(self):
        return len(self._list)

    def __delitem__(self, index):
        self._list.__delitem__(index)

    def __setitem__(self, index, value):
        self._list.__setitem__(index, value)

    def __getitem__(self, index):
        if isinstance(index, slice):
            result = IsophoteList(self._list[index])
            result.default_columns = _as_column_list(self.default_columns)
            return result
        return self._list.__getitem__(index)

    def __iter__(self):
        return self._list.__iter__()

    def sort(self):
        """
        Sort the list of isophotes by semimajor axis length.
        """
        self._list.sort(key=lambda iso: iso.sma)

    def insert(self, index, value):
        """
        Insert an isophote at a given index.

        Parameters
        ----------
        index : int
            The index where to insert the isophote.

        value : `~photutils.isophote.Isophote`
            The isophote to be inserted.
        """
        self._list.insert(index, value)

    def append(self, value):
        """
        Append an isophote to the list.

        Parameters
        ----------
        value : `~photutils.isophote.Isophote`
            The isophote to be appended.
        """
        self._list.append(value)

    def extend(self, value):
        """
        Extend the list with the isophotes from another
        `~photutils.isophote.IsophoteList` instance.

        Parameters
        ----------
        value : `~photutils.isophote.IsophoteList`
            The isophotes to be appended.
        """
        self._list.extend(value._list)

    def __iadd__(self, value):
        self.extend(value)
        return self

    def __add__(self, value):
        temp = self._list[:]  # shallow copy
        temp.extend(value._list)
        result = IsophoteList(temp)
        result.default_columns = _as_column_list(self.default_columns)
        return result

    def get_closest(self, sma):
        """
        Return the `~photutils.isophote.Isophote` instance that has the
        closest semimajor axis length to the input semimajor axis.

        Parameters
        ----------
        sma : float
            The semimajor axis length.

        Returns
        -------
        isophote : `~photutils.isophote.Isophote` instance
            The isophote with the closest semimajor axis value.
        """
        index = (np.abs(self.sma - sma)).argmin()
        return self._list[index]

    def _collect_as_array(self, attr_name, *, dtype=float):
        return np.array(self._collect_as_list(attr_name), dtype=dtype)

    def _collect_as_list(self, attr_name):
        return [getattr(iso, attr_name) for iso in self._list]

    @property
    def sample(self):
        """
        The isophote `~photutils.isophote.EllipseSample` information.
        """
        return self._collect_as_list('sample')

    @property
    def properties(self):
        """
        A list of the names of the properties of an
        `~photutils.isophote.IsophoteList` instance.

        The ``sample`` property is excluded.
        """
        return list(_PROPERTY_NAMES)

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def to_table(self, columns=None):
        """
        Convert an `~photutils.isophote.IsophoteList` instance to a
        `~astropy.table.QTable`.

        Parameters
        ----------
        columns : list of str, `None`, optional
            Names of columns, in order, to include in the output
            `~astropy.table.QTable`. The allowed column names are the
            names in the ``properties`` attribute. If ``columns`` is
            `None`, then a default list of properties (as defined by
            the ``default_columns`` attribute) will be used. A
            deprecated name gives a column with its new name and emits
            a deprecation warning. The deprecated ``'main'`` and
            ``'all'`` values are equivalent to `None` and to the
            `properties` attribute, respectively.

        Returns
        -------
        result : `~astropy.table.QTable`
            A table with one row per isophote. The ``orientation`` and
            ``orientation_err`` columns are `~astropy.units.Quantity`
            columns in degrees.

        Raises
        ------
        ValueError
            If any name in ``columns`` is not a valid column name, or if
            ``'main'`` or ``'all'`` is input together with other names.
        """
        return _isophote_list_to_table(self, columns=columns)

    @classmethod
    def from_table(cls, table, *, step=0.1, linear_growth=False):
        """
        Create an `~photutils.isophote.IsophoteList` from a table.

        This is the inverse of `to_table`. The table has one row per
        isophote and the isophotes keep the order of the rows.

        The isophotes have no sample, so ``sample`` is `None` and
        ``sampled_coordinates`` raises an error. Use
        `Ellipse.measure_isophotes
        <photutils.isophote.Ellipse.measure_isophotes>` to sample an
        image along them.

        Parameters
        ----------
        table : `~astropy.table.Table` or `~astropy.table.QTable`
            The table. The ``sma``, ``ellipticity``, ``orientation``,
            ``x_center``, and ``y_center`` columns are required.
            The other columns are the names in the ``properties``
            attribute. A missing float column is NaN, a missing
            ``n_data``, ``n_discarded``, ``n_iter``, or ``stop_code``
            column is 0, and a missing ``valid`` column is `True`.
            Columns that are not isophote properties are ignored.
            Deprecated column names are accepted and emit a deprecation
            warning.

            The ``orientation`` and ``orientation_err`` columns must
            have an angular unit. Plain text formats such as CSV do
            not keep units, so set the unit after reading the table
            (e.g., ``table['orientation'].unit = 'deg'``). Any other
            column that has a unit, either a `~astropy.units.Quantity`
            column or a column with its ``unit`` attribute set, must
            be dimensionless, or in pixels for the ``sma``,
            ``x_center``, ``x_center_err``, ``y_center``, and
            ``y_center_err`` columns.

            The ``sma`` values must be finite and nonnegative, the
            ``ellipticity`` values must be at least 0 and less than 1,
            and the ``orientation``, ``x_center``, and ``y_center``
            values must be finite. The ``orientation_err`` values may
            be NaN but not infinite.

        step : float, optional
            The positive step value of each isophote, which sets the
            sampling annulus used by `Ellipse.measure_isophotes
            <photutils.isophote.Ellipse.measure_isophotes>` unless its
            ``step`` keyword is set. See the ``step`` keyword of
            :meth:`~photutils.isophote.Ellipse.fit_image`.

        linear_growth : bool, optional
            Whether ``step`` is a linear increment of the semimajor
            axis length instead of a relative one. See the
            ``linear_growth`` keyword of
            :meth:`~photutils.isophote.Ellipse.fit_image`.

        Returns
        -------
        result : `~photutils.isophote.IsophoteList`
            The isophotes.

        Raises
        ------
        TypeError
            If ``table`` is not an astropy `~astropy.table.Table` or
            `~astropy.table.QTable`.

        ValueError
            If a required column is missing, if a column has a unit
            that is not allowed, if a geometry value is out of range
            (the error names the column and the first invalid row), if
            ``step`` is not a positive finite number, or if a value
            cannot be represented with the type of its property (e.g.,
            NaN in the ``n_data`` column).
        """
        return _isophote_list_from_table(cls, table, step=step,
                                         linear_growth=linear_growth)

    def make_model_image(self, shape, *, fill_value=0.0,
                         high_harmonics=False, sma_interval=0.1):
        """
        Make a model elliptical galaxy image from the isophotes.

        The isophote list must contain at least 4 isophotes, sorted
        by strictly increasing semimajor axis length. Isophotes with a
        nonfinite intensity (e.g., the central pixel if it is masked)
        are ignored.

        The intensity, ellipticity, orientation, and center of the
        isophotes are interpolated with least-squares cubic splines
        onto a grid of semimajor axis lengths spaced by
        ``sma_interval``. Each interpolated ellipse is traced on the
        output image and its intensity is distributed over the
        overlapping pixels with bilinear weights. The pixel values are
        then normalized by the accumulated weights. If the list
        includes the central pixel isophote (``sma=0``), the pixel
        nearest to its center is set to its intensity, as in the STSDAS
        ``bmodel`` task.

        Parameters
        ----------
        shape : 2-tuple
            The (ny, nx) shape of the output model image, usually the
            shape of the array used to generate the isophotes.

        fill_value : float, optional
            The constant value to fill empty pixels. If an output pixel
            has no contribution from any isophote, it will be assigned
            this value. The default is 0.

        high_harmonics : bool, optional
            Whether to add the higher-order harmonics (i.e., ``a3``,
            ``b3``, ``a4``, and ``b4``) to the result. See
            `~photutils.isophote.Isophote` for details. The harmonic
            amplitudes are scaled by the ``gradient`` of the isophotes,
            which must be finite. Harmonics that could not be computed
            (NaN) are treated as zero. The default is `False`.

        sma_interval : float, optional
            The step in semimajor axis length of the grid on which the
            isophote parameters are interpolated and the model ellipses
            are drawn. It must be positive. Larger values are faster but
            can leave gaps (filled with ``fill_value``) in the model.
            The default is 0.1.

        Returns
        -------
        result : 2D `~numpy.ndarray`
            The image with the model galaxy.

        Raises
        ------
        ValueError
            If the list contains fewer than 4 isophotes with a finite
            intensity, if its isophotes are not sorted by strictly
            increasing semimajor axis length, or if ``high_harmonics``
            is `True` and the ``gradient`` of an isophote with a finite
            intensity is not finite, or if ``sma_interval`` is not a
            positive finite number.

        TypeError
            If ``sma_interval`` is not a real number.
        """
        return _make_model_image(self, shape, fill_value=fill_value,
                                 high_harmonics=high_harmonics,
                                 sma_interval=sma_interval)

    @deprecated('3.2', alternative='the ``properties`` attribute',
                until='4.0')
    def get_names(self):
        """
        Get the names of the properties of an
        `~photutils.isophote.IsophoteList` instance.

        The ``sample`` property is excluded.

        Returns
        -------
        list_names : list
            A list of the names of the properties.
        """
        return self.properties


# The properties of IsophoteList, as (name, dtype, unit, description)
# entries in the order of IsophoteList.properties.
_ISOPHOTE_PROPERTIES = (
    ('sma', float, None,
     'The semimajor axis length (pixels).'),
    ('intensity', float, None,
     'The mean intensity value along the elliptical path.'),
    ('intensity_err', float, None,
     ('The error of the mean intensity (rms / sqrt(# data '
      'points)).')),
    ('ellipticity', float, None,
     'The ellipticity of the ellipse.'),
    ('ellipticity_err', float, None,
     'The ellipticity error.'),
    ('orientation', float, u.deg,
     ('The orientation (degrees) of the semimajor axis, measured '
      'counterclockwise from the positive x axis.')),
    ('orientation_err', float, u.deg,
     'The orientation error (degrees).'),
    ('x_center', float, None,
     'The center x coordinate (pixel).'),
    ('x_center_err', float, None,
     'The error associated with the center x coordinate.'),
    ('y_center', float, None,
     'The center y coordinate (pixel).'),
    ('y_center_err', float, None,
     'The error associated with the center y coordinate.'),
    ('rms', float, None,
     ('The root-mean-square scatter (standard deviation) of the '
      'intensity values about their mean along the elliptical '
      'path.')),
    ('pixel_stddev', float, None,
     ('The estimate of pixel standard deviation (rms * '
      'sqrt(average sector integration area)).')),
    ('gradient', float, None,
     'The local radial intensity gradient.'),
    ('gradient_err', float, None,
     ('The measurement error of the local radial intensity '
      'gradient.')),
    ('gradient_rel_err', float, None,
     'The relative error of the local radial intensity gradient.'),
    ('sector_area', float, None,
     'The average sector area on the isophote (pixel**2).'),
    ('n_data', int, None,
     'The number of extracted data points.'),
    ('n_discarded', int, None,
     ('The number of discarded data points.\n\n'
      'Data points can be discarded either because they are '
      'physically outside the image frame boundaries, because '
      'they were rejected by sigma clipping, or because they are '
      'masked or nonfinite.')),
    ('n_iter', int, None,
     'The number of iterations used to fit the isophote.'),
    ('valid', bool, None,
     'The status of the fitting operation.'),
    ('stop_code', int, None,
     'The fitting stop code.'),
    ('total_flux_ellipse', float, None,
     ('The sum of the valid (unmasked and finite) pixel values '
      'inside the ellipse.')),
    ('total_flux_circle', float, None,
     ('The sum of the valid (unmasked and finite) pixel values '
      'inside a circle with the same ``sma`` as the ellipse.')),
    ('n_pixels_ellipse', float, None,
     'The total number of valid pixels inside the ellipse.'),
    ('n_pixels_circle', float, None,
     ('The total number of valid pixels inside a circle with the '
      'same ``sma`` as the ellipse.')),
    ('a3', float, None,
     ('The third-order harmonic amplitude of the sine term, '
      'divided by the semimajor axis length and the absolute '
      'value of the local radial intensity gradient.')),
    ('b3', float, None,
     ('The third-order harmonic amplitude of the cosine term, '
      'divided by the semimajor axis length and the absolute '
      'value of the local radial intensity gradient.')),
    ('a4', float, None,
     ('The fourth-order harmonic amplitude of the sine term, '
      'divided by the semimajor axis length and the absolute '
      'value of the local radial intensity gradient.')),
    ('b4', float, None,
     ('The fourth-order harmonic amplitude of the cosine term, '
      'divided by the semimajor axis length and the absolute '
      'value of the local radial intensity gradient.\n\n'
      'It is positive for disky isophotes and negative for boxy '
      'isophotes.')),
    ('a3_err', float, None,
     ('The error associated with '
      '`~photutils.isophote.IsophoteList.a3`.')),
    ('b3_err', float, None,
     ('The error associated with '
      '`~photutils.isophote.IsophoteList.b3`.')),
    ('a4_err', float, None,
     ('The error associated with '
      '`~photutils.isophote.IsophoteList.a4`.')),
    ('b4_err', float, None,
     ('The error associated with '
      '`~photutils.isophote.IsophoteList.b4`.')),
)


def _make_property(name, dtype, unit, description):
    if unit is None:
        def getter(self):
            return self._collect_as_array(name, dtype=dtype)
    elif unit == u.deg:
        # The properties in degrees are the angles. The isophotes store
        # them as floats in radians in private ``_<name>_rad``
        # attributes, and the unit is attached once to the whole array.
        def getter(self):
            return _to_degrees(self._collect_as_array(f'_{name}_rad',
                                                      dtype=dtype))
    else:
        msg = (f'The {name!r} isophote property has the unit {unit}. '
               'Only angle properties in degrees, stored in radians in '
               f"a private '_{name}_rad' attribute, can have a unit.")
        raise ValueError(msg)

    getter.__name__ = name
    getter.__qualname__ = f'IsophoteList.{name}'
    getter.__doc__ = description
    return property(getter)


for _name, _dtype, _unit, _description in _ISOPHOTE_PROPERTIES:
    setattr(IsophoteList, _name,
            _make_property(_name, _dtype, _unit, _description))

del _name, _dtype, _unit, _description

# The names of the generated IsophoteList properties.
_PROPERTY_NAMES = tuple(entry[0] for entry in _ISOPHOTE_PROPERTIES)


# The isophote_list properties included in to_table() by default.
_DEFAULT_COLUMNS = ('sma', 'intensity', 'intensity_err', 'ellipticity',
                    'ellipticity_err', 'orientation', 'orientation_err',
                    'x_center', 'x_center_err', 'y_center', 'y_center_err',
                    'gradient', 'gradient_err', 'gradient_rel_err',
                    'n_data', 'n_discarded', 'n_iter', 'stop_code')


def _as_column_list(columns):
    """
    Return a new list of column names from a name or an iterable of
    names.
    """
    return [columns] if isinstance(columns, str) else list(columns)


def _warn_deprecated_shortcut(name, replacement):
    # Remove in 4.0
    # The stacklevel points at the caller of IsophoteList.to_table,
    # through the deprecated_positional_kwargs wrapper.
    msg = (f'The columns={name!r} value was deprecated in version 3.2. '
           f'Use {replacement} instead. It will be removed in version '
           '4.0.')
    warnings.warn(msg, PhotutilsDeprecationWarning, stacklevel=5)


def _isophote_list_to_table(isophote_list, *, columns=None):
    """
    Convert an `~photutils.isophote.IsophoteList` instance to a
    `~astropy.table.QTable`.

    Parameters
    ----------
    isophote_list : list of `~photutils.isophote.Isophote` or \
            `~photutils.isophote.IsophoteList` instance
        A list of isophotes.

    columns : list of str, `None`, optional
        The names of the isophote properties to include. If `None`,
        the ``default_columns`` of ``isophote_list`` are used. A
        deprecated name gives a column with its new name and emits a
        deprecation warning.

    Returns
    -------
    result : `~astropy.table.QTable`
        A table with one row per isophote. The ``orientation`` and
        ``orientation_err`` columns are `~astropy.units.Quantity`
        columns in degrees.

    Raises
    ------
    ValueError
        If any name in ``columns`` is not a valid (or deprecated)
        column name, or if ``'main'`` or ``'all'`` is input together
        with other names.
    """
    # The IsophoteList properties are arrays with a numerical dtype,
    # where values that are not defined are NaN.
    if not isinstance(isophote_list, IsophoteList):
        isophote_list = IsophoteList(isophote_list)

    all_names = _PROPERTY_NAMES

    # The deprecated 'main' and 'all' shortcuts are allowed only in
    # the columns argument, not in default_columns.
    allowed_columns = {*all_names, 'main', 'all'}
    if columns is None:
        columns = isophote_list.default_columns
        allowed_columns = set(all_names)

    table_columns = validate_table_columns(
        columns, allowed_columns, deprecated_names=_DEPRECATED_COLUMNS)
    if len(table_columns) > 1 and {'main', 'all'} & set(table_columns):
        msg = ("'main' and 'all' must be input by themselves, not in a "
               'list with other column names.')
        raise ValueError(msg)

    # Replace with QTable in 4.0
    since = _DEPRECATED_COLUMNS_SINCE
    until = '4.0'
    isotable = create_empty_deprecated_qtable(
        _DEPRECATED_COLUMNS, since=since, until=until)

    isotable.meta.update(_get_meta())  # keep isotable.meta type

    # The names of the properties that are the table columns.
    if table_columns == ['all']:
        _warn_deprecated_shortcut('all', "the 'properties' attribute")
        names = list(all_names)
    elif table_columns == ['main']:
        _warn_deprecated_shortcut('main', 'columns=None')
        names = _as_column_list(isophote_list.default_columns)
    else:
        # A deprecated name uses the new name, with a single deprecation
        # warning instead of one per isophote.
        names = []
        for name in table_columns:
            if name in _DEPRECATED_COLUMNS:
                new_name = _DEPRECATED_COLUMNS[name]
                # The names that are not attributes were only columns.
                noun = ('attribute' if name in _DEPRECATED_ATTRIBUTES
                        else 'column')
                msg = (f'The {name!r} {noun} was deprecated in version '
                       f'{since[name]}. Use {new_name!r} instead. It will be '
                       f'removed in version {until}.')
                warnings.warn(msg, PhotutilsDeprecationWarning,
                              stacklevel=4)
                names.append(new_name)
            else:
                names.append(name)

    for name in names:
        isotable[name] = getattr(isophote_list, name)

    return isotable


_REQUIRED_COLUMNS = ('sma', 'ellipticity', 'orientation', 'x_center',
                     'y_center')

# The columns that may be a Quantity in pixels. The other columns of
# properties without a unit may be a dimensionless Quantity.
_PIXEL_COLUMNS = ('sma', 'x_center', 'x_center_err', 'y_center',
                  'y_center_err')

# The checks of the column values, as (test, requirement) pairs. The
# test returns a boolean array that is True for the valid values. The
# angles are tested in radians.
_VALUE_CHECKS = {
    'sma': (lambda value: np.isfinite(value) & (value >= 0),
            'finite, nonnegative values'),
    'ellipticity': (lambda value: (np.isfinite(value) & (value >= 0)
                                   & (value < 1)),
                    'finite values that are at least 0 and less than 1'),
    'orientation': (np.isfinite, 'finite values'),
    'orientation_err': (lambda value: ~np.isinf(value),
                        'finite or NaN values'),
    'x_center': (np.isfinite, 'finite values'),
    'y_center': (np.isfinite, 'finite values'),
}

# The values of the properties that are not in a table.
_MISSING_VALUES = {name: {float: np.nan, int: 0, bool: True}[dtype]
                   for name, dtype, _, _ in _ISOPHOTE_PROPERTIES}


def _unitless_column_value(data, unit, name, column_name):
    """
    Return the values of a column that has a unit for a property that
    has no unit.

    The column must be dimensionless, or in pixels for the
    ``_PIXEL_COLUMNS``.
    """
    allowed_units = [u.dimensionless_unscaled]
    requirement = 'dimensionless'
    if name in _PIXEL_COLUMNS:
        allowed_units.append(u.pix)
        requirement = 'dimensionless or in pixels'
    for allowed_unit in allowed_units:
        if unit == allowed_unit:
            return data
        if unit.is_equivalent(allowed_unit):
            return u.Quantity(data, unit).to_value(allowed_unit)
    msg = f'The {column_name!r} column must be {requirement}, not {unit}.'
    raise ValueError(msg)


def _isophote_list_from_table(cls, table, *, step, linear_growth):
    """
    Create an `~photutils.isophote.IsophoteList` from a table. See
    `~photutils.isophote.IsophoteList.from_table`.
    """
    if not isinstance(table, Table):
        msg = ('An astropy Table or QTable is required, not '
               f'{type(table).__name__}.')
        raise TypeError(msg)

    msg = f'step must be a positive finite number, got {step!r}.'
    try:
        step = float(step)
    except (TypeError, ValueError):
        raise ValueError(msg) from None
    if not (np.isfinite(step) and step > 0):
        raise ValueError(msg)

    # Remove in 4.0
    # Only the names in table.colnames are used to read the table,
    # because a table made by to_table warns on an old column name.
    matches = {}
    for name in table.colnames:
        new_name = (name if name in _PROPERTY_NAMES
                    else _DEPRECATED_COLUMNS.get(name))
        if new_name is not None:
            matches.setdefault(new_name, []).append(name)

    columns = {}
    for new_name, names in matches.items():
        if len(names) > 1:
            msg = (f'The table columns {names[0]!r} and {names[1]!r} both '
                   f'give {new_name!r}. Remove one of them.')
            raise ValueError(msg)
        name = names[0]
        if name != new_name:
            msg = (f'The {name!r} column name was deprecated in version '
                   f'{_DEPRECATED_COLUMNS_SINCE[name]}. Use {new_name!r} '
                   'instead. It will be removed in version 4.0.')
            warnings.warn(msg, PhotutilsDeprecationWarning, stacklevel=3)
        columns[new_name] = name

    for name in _REQUIRED_COLUMNS:
        if name not in columns:
            msg = f'The table must have a {name!r} column.'
            raise ValueError(msg)

    # Each value is a list of Python scalars, with angles in radians.
    dtypes = {name: dtype for name, dtype, _, _ in _ISOPHOTE_PROPERTIES}
    values = {}
    for name, column_name in columns.items():
        column = table[column_name]
        if hasattr(column, 'unmasked'):  # astropy Masked Quantity
            data = np.asarray(column.unmasked)
        else:
            data = np.ma.getdata(column)
        mask = getattr(column, 'mask', None)
        if mask is None or mask is np.ma.nomask:
            mask = np.zeros(len(data), dtype=bool)
        mask = np.asarray(mask, dtype=bool)

        # A float column may hold numeric text, e.g., from a text file.
        if dtypes[name] is float:
            try:
                data = np.asarray(data, dtype=float)
            except (TypeError, ValueError):
                msg = f'The {column_name!r} column must contain numbers.'
                raise ValueError(msg) from None

        if name in ('orientation', 'orientation_err'):
            unit = getattr(column, 'unit', None)
            if unit is None:
                msg = (f'The {column_name!r} column must have an angular '
                       'unit. Set its unit, e.g., '
                       f"table[{column_name!r}].unit = 'deg'.")
                raise ValueError(msg)
            try:
                data = u.Quantity(data, unit).to_value(u.rad)
            except u.UnitConversionError:
                unit_name = unit.to_string() or 'a dimensionless unit'
                msg = (f'The {column_name!r} column must have an angular '
                       f'unit, not {unit_name}.')
                raise ValueError(msg) from None
        elif (unit := getattr(column, 'unit', None)) is not None:
            data = _unitless_column_value(data, unit, name, column_name)

        if mask.any():
            if dtypes[name] is not float or name in _REQUIRED_COLUMNS:
                msg = (f'The {column_name!r} column has masked values, '
                       'which are not allowed in this column.')
                raise ValueError(msg)
            data = np.where(mask, np.nan, data.astype(float))

        if name == 'valid' and data.dtype.kind in 'USO':
            mapping = {'true': True, 'false': False}
            try:
                data = [mapping[str(item).strip().lower()]
                        for item in data]
            except KeyError:
                msg = ("The 'valid' column must contain True or False "
                       'values.')
                raise ValueError(msg) from None
        elif name == 'valid' and (data.dtype.kind not in 'biuf'
                                  or not np.all((data == 0) | (data == 1))):
            msg = "The 'valid' column must contain True or False values."
            raise ValueError(msg)

        data = np.asarray(data)
        if name in _VALUE_CHECKS:
            test, requirement = _VALUE_CHECKS[name]
            if not np.all(is_valid := test(data)):
                index = np.flatnonzero(~is_valid)[0]
                msg = (f'The {column_name!r} column must contain '
                       f'{requirement}. The value in row {index} is '
                       f'{data[index]}.')
                raise ValueError(msg)
        if dtypes[name] is int:
            integral = data.dtype.kind in 'biu' or (
                data.dtype.kind == 'f'
                and np.all(np.isfinite(data) & (data == np.round(data))))
            if not integral:
                msg = (f'The {column_name!r} column must contain integer '
                       'values.')
                raise ValueError(msg)
        values[name] = data.astype(dtypes[name]).tolist()

    n_rows = len(table)
    isophotes = []
    for i in range(n_rows):
        geometry = EllipseGeometry._from_radians(
            values['x_center'][i], values['y_center'][i], values['sma'][i],
            values['ellipticity'][i], values['orientation'][i],
            step=step, linear_growth=linear_growth)
        row = {}
        for name, missing in _MISSING_VALUES.items():
            if name in _REQUIRED_COLUMNS:
                continue
            attr = name
            if name == 'orientation_err':
                attr = '_orientation_err_rad'
            row[attr] = values[name][i] if name in values else missing
        isophotes.append(Isophote._from_values(geometry, row))

    return cls(isophotes)
