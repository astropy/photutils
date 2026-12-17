# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for calculating limiting fluxes.
"""

import warnings
from copy import copy

import astropy.units as u
import numpy as np
from astropy.utils.exceptions import AstropyUserWarning
from scipy.ndimage import binary_dilation

from photutils.utils._coords import apply_separation
from photutils.utils._deprecation import (deprecated_attribute,
                                          deprecated_getattr,
                                          deprecated_renamed_argument)
from photutils.utils._misc import split_masked_array
from photutils.utils._parameters import SigmaClipSentinelDefault
from photutils.utils._progress_bars import add_progress_bar
from photutils.utils._repr import make_repr, make_str
from photutils.utils._validation import (validate_int, validate_number,
                                         validate_sigma_clip)
from photutils.utils.footprints import circular_footprint

__all__ = ['ImageDepth']

SIGMA_CLIP = SigmaClipSentinelDefault(sigma=3.0, maxiters=10)

# Remove in 4.0
_DEPRECATED_ATTRIBUTES = {
    'nsigma': 'n_sigma',
    'napers': 'n_apertures',
    'niters': 'n_iters',
    'napers_used': 'n_apertures_used',
}


class ImageDepth:
    r"""
    Class to calculate the limiting flux and magnitude of an image.

    Parameters
    ----------
    aper_radius : float
        The radius (in pixels) of the circular apertures used to compute
        the image depth.

    n_sigma : float, optional
        The number of standard deviations at which to compute the image
        depths.

        .. deprecated:: 3.0
            The ``nsigma`` keyword is deprecated. Use ``n_sigma``
            instead.

    mask_pad : float, optional
        An additional padding (in pixels) to apply when dilating the
        input mask. The dilation radius is ``aper_radius`` plus
        ``mask_pad``, rounded up to the nearest integer.

    n_apertures : int, optional
        The number of circular apertures used to compute the image
        depth.

        .. deprecated:: 3.0
            The ``napers`` keyword is deprecated. Use ``n_apertures``
            instead.

    n_iters : int, optional
        The number of iterations, each with randomly-generated
        apertures, for which the image depth will be calculated.

        .. deprecated:: 3.0
            The ``niters`` keyword is deprecated. Use ``n_iters``
            instead.

    overlap : bool, optional
        Whether to allow the apertures to overlap. If `False`, fewer
        than ``n_apertures`` apertures may be used when the unmasked
        area is too small, in which case a warning is issued (see the
        ``n_apertures_used`` attribute).

    overlap_maxiters : int, optional
        This keyword is unused and has no effect.

        .. deprecated:: 3.1
            The ``overlap_maxiters`` keyword is deprecated and will be
            removed in version 4.0.

    rng : `None`, int, or `numpy.random.Generator`, optional
        The random number generator, or the seed used to create one.
        An int (e.g., ``rng=0``) seeds a new `numpy.random.Generator`,
        so the same int always gives the same results. If `None`,
        the generator is seeded with fresh entropy from the
        operating system, so the results differ every time. A
        `numpy.random.Generator` is used as is, so repeated calls
        continue its random stream. Any other input accepted by
        `numpy.random.default_rng` (e.g., a sequence of ints or a
        `numpy.random.SeedSequence`) is also allowed. Each call to the
        object seeds a new generator from an int, so every call gives
        the same results.

        .. deprecated:: 3.2
            The ``seed`` keyword is deprecated. Use ``rng`` instead.

    zeropoint : float, optional
        The zeropoint used to calculate the magnitude limit from the
        flux limit:

        .. math::

            m_{\mathrm{lim}} = -2.5 \log_{10} f_{\mathrm{lim}}
                + \mathrm{zeropoint}

    sigma_clip : `astropy.stats.SigmaClip`, optional
        A `~astropy.stats.SigmaClip` object that defines the sigma
        clipping parameters to use when computing the limiting flux.
        The default is a `~astropy.stats.SigmaClip` instance with
        ``sigma=3.0`` and ``maxiters=10``. If `None` then no sigma
        clipping will be performed.

        .. deprecated:: 3.2
           A callable that is not a `~astropy.stats.SigmaClip`
           instance is deprecated and will raise a ``TypeError`` in
           version 4.0.

    progress_bar : bool, optional
        Whether to display a progress bar. The progress bar requires
        that the `tqdm <https://tqdm.github.io/>`_ optional dependency
        be installed.

    Attributes
    ----------
    apertures : list of `~photutils.aperture.CircularAperture`
        A list of circular apertures for each iteration.

    napers_used : 1D `~numpy.ndarray`
        .. deprecated:: 3.0
            Use ``n_apertures_used`` instead.

    n_apertures_used : 1D `~numpy.ndarray`
        An array of the number of apertures used for each iteration.

    fluxes : list of `~numpy.ndarray`
        A list of arrays containing the flux measurements for each
        iteration.

    flux_limits : 1D `~numpy.ndarray`
        An array of the flux limits for each iteration.

    mag_limits : 1D `~numpy.ndarray`
        An array of the magnitude limits for each iteration.

    seed : `None`, int, or `numpy.random.Generator`
        .. deprecated:: 3.2
            Use ``rng`` instead.

    Notes
    -----
    The image depth is calculated by placing random circular apertures
    with the specified radius on blank regions of the image. The number
    of apertures is specified by the ``n_apertures`` keyword. The blank
    regions are calculated from an input mask, which should mask both
    sources in the image and areas without image coverage. The input
    mask will be dilated with a circular footprint with a radius equal
    to the input ``aper_radius`` plus ``mask_pad``, rounded up to the
    nearest integer. The image border is also masked with the same
    radius.

    The flux limit is calculated as the standard deviation of the
    aperture fluxes times the input ``n_sigma`` significance level. The
    aperture flux values can be sigma clipped prior to computing the
    standard deviation using the ``sigma_clip`` keyword.

    The flux limit is calculated ``n_iters`` times, each with a
    randomly-generated set of circular apertures. The returned flux
    limit is the average of these flux limits.

    The precision of the flux limit depends mainly on the total number
    of apertures, ``n_apertures * n_iters``, and not on how it is
    divided between the two parameters. For Gaussian noise and
    independent apertures, the fractional uncertainty of a standard
    deviation measured from :math:`N` apertures is about
    :math:`1 / \sqrt{2 N}`. However, every iteration samples the same
    blank regions, so the apertures are no longer independent once
    the total greatly exceeds the number of nonoverlapping apertures
    that fit in those regions. Beyond that point, increasing
    ``n_apertures`` or ``n_iters`` reduces only the scatter between
    results computed with different seeds. It does not improve the
    estimate of the underlying noise, which is limited by the blank
    area of the image.

    Overlapping apertures do not bias the flux limit. They are
    correlated, so each adds less information than a nonoverlapping
    aperture, but this matters only when ``n_apertures`` approaches
    the number of nonoverlapping apertures that fit in the blank
    regions. When ``overlap`` is `False`, the blank area limits the
    number of apertures per iteration, and ``n_iters`` is the only way
    to increase the total.

    Sigma clipping slightly lowers the standard deviation even for
    Gaussian noise, and this bias increases when ``n_apertures`` is
    small. Averaging over more iterations does not reduce it, so use
    at least several hundred apertures per iteration and increase
    ``n_iters`` to add more samples.

    The magnitude limit is calculated from the flux limit using the
    input ``zeropoint`` keyword as:

    .. math::

        m_{\mathrm{lim}} = -2.5 \log_{10} f_{\mathrm{lim}}
            + \mathrm{zeropoint}

    Instances are safe to call concurrently from multiple threads. Each
    call uses only local state, including a fresh random generator
    initialized with ``rng``. A `numpy.random.Generator` input is the
    exception, because all calls draw from it. The results of concurrent
    calls then depend on the order in which the threads draw from it,
    so use an integer ``rng`` for reproducible concurrent calls. The
    result attributes (``apertures``, ``n_apertures_used``, ``fluxes``,
    ``flux_limits``, and ``mag_limits``) reflect the most recently
    completed call.

    A `ValueError` is raised if no unmasked pixels remain after dilating
    the mask and masking the border, or if ``n_apertures`` exceeds
    the number of unmasked pixels. A warning is issued if fewer than
    ``n_apertures`` nonoverlapping apertures could be placed, or if any
    flux limit is zero.

    Examples
    --------
    >>> import numpy as np
    >>> from astropy.convolution import convolve
    >>> from photutils.psf import CircularGaussianPRF
    >>> from photutils.simulation import make_galaxy_image, make_gaussian_noise
    >>> from photutils.segmentation import SourceFinder, make_2dgaussian_kernel
    >>> from photutils.utils import ImageDepth
    >>> psf_model = CircularGaussianPRF(fwhm=2.5)
    >>> data, _ = make_galaxy_image((300, 500), psf_model, 100, rng=0)
    >>> data += make_gaussian_noise(data.shape, sigma=2.0, rng=1)
    >>> kernel = make_2dgaussian_kernel(3.0, size=5)
    >>> convolved_data = convolve(data, kernel)
    >>> n_pixels = 10
    >>> threshold = 3.2
    >>> finder = SourceFinder(n_pixels=n_pixels)
    >>> segment_map = finder(convolved_data, threshold)
    >>> mask = segment_map.make_source_mask()
    >>> radius = 4
    >>> depth = ImageDepth(radius, n_sigma=5.0, n_apertures=500,
    ...                    n_iters=2, mask_pad=5, overlap=False,
    ...                    rng=123, zeropoint=23.9,
    ...                    progress_bar=False)
    >>> limits = depth(data, mask)
    >>> print(np.array(limits))
    [66.32634469 19.34578484]

    .. plot::
        :include-source:

        # Plot the random apertures for the first iteration

        import matplotlib.pyplot as plt
        from astropy.convolution import convolve
        from astropy.visualization import simple_norm
        from photutils.psf import CircularGaussianPRF
        from photutils.simulation import make_galaxy_image, make_gaussian_noise
        from photutils.segmentation import SourceFinder, make_2dgaussian_kernel
        from photutils.utils import ImageDepth

        psf_model = CircularGaussianPRF(fwhm=2.5)
        data, _ = make_galaxy_image((300, 500), psf_model, 100, rng=0)
        data += make_gaussian_noise(data.shape, sigma=2.0, rng=1)
        kernel = make_2dgaussian_kernel(3.0, size=5)
        convolved_data = convolve(data, kernel)
        n_pixels = 10
        threshold = 3.2
        finder = SourceFinder(n_pixels=n_pixels)
        segment_map = finder(convolved_data, threshold)
        mask = segment_map.make_source_mask()
        radius = 4
        depth = ImageDepth(radius, n_sigma=5.0, n_apertures=500,
                           n_iters=2, mask_pad=5, overlap=False,
                           rng=123, zeropoint=23.9,
                           progress_bar=False)
        limits = depth(data, mask)

        fig, ax = plt.subplots(nrows=2, figsize=(5, 7))
        norm = simple_norm(data, 'sqrt', percent=99.5)
        ax[0].imshow(data, norm=norm, origin='lower')
        color = 'white'
        depth.apertures[0].plot(ax=ax[0], color=color)
        ax[0].set_title('Data with blank apertures')
        ax[1].imshow(mask, origin='lower')
        depth.apertures[0].plot(ax=ax[1], color=color)
        ax[1].set_title('Mask with blank apertures')

        fig.tight_layout()
    """

    _repr_params = ('aper_radius', 'n_sigma', 'mask_pad', 'n_apertures',
                    'n_iters', 'overlap', 'rng', 'zeropoint', 'sigma_clip',
                    'progress_bar')

    @deprecated_renamed_argument(
        ['nsigma', 'napers', 'niters', 'overlap_maxiters', 'seed'],
        ['n_sigma', 'n_apertures', 'n_iters', None, 'rng'],
        ['3.0', '3.0', '3.0', '3.1', '3.2'], until='4.0')
    def __init__(self, aper_radius, *, n_sigma=5.0, mask_pad=0,
                 n_apertures=1000, n_iters=10, overlap=True,
                 overlap_maxiters=100, rng=None, zeropoint=0.0,
                 sigma_clip=SIGMA_CLIP, progress_bar=True):

        validate_number(aper_radius, 'aper_radius')
        validate_number(n_sigma, 'n_sigma')
        validate_number(mask_pad, 'mask_pad', allow_zero=True)

        self.aper_radius = aper_radius
        self.n_sigma = n_sigma
        self.mask_pad = mask_pad
        self.n_apertures = validate_int(n_apertures, 'n_apertures')
        self.n_iters = validate_int(n_iters, 'n_iters')
        self.overlap = overlap
        self.overlap_maxiters = overlap_maxiters  # remove in 4.0
        self.rng = rng
        self.zeropoint = zeropoint
        # The stack level skips the frame of the
        # deprecated_renamed_argument decorator.
        self.sigma_clip = validate_sigma_clip(sigma_clip, warn_callable=True,
                                              stacklevel=4)
        self.progress_bar = progress_bar

        self.dilate_radius = int(np.ceil(self.aper_radius + self.mask_pad))
        self.dilate_footprint = circular_footprint(radius=self.dilate_radius)

        self.apertures = []
        self.n_apertures_used = np.array([])
        self.fluxes = []
        self.flux_limits = np.array([])
        self.mag_limits = np.array([])

    def __repr__(self):
        return make_repr(self, self._repr_params)

    def __str__(self):
        return make_str(self, self._repr_params)

    # Remove in 4.0
    seed = deprecated_attribute('seed', 'rng', '3.2', until='4.0')

    # Remove in 4.0
    def __getattr__(self, name):
        return deprecated_getattr(self, name,
                                  _DEPRECATED_ATTRIBUTES,
                                  since='3.0', until='4.0')

    def __call__(self, data, mask):
        """
        Calculate the limiting flux and magnitude of an image.

        Parameters
        ----------
        data : 2D `~numpy.ndarray`, `~numpy.ma.MaskedArray`, \
                `~astropy.utils.masked.Masked`, or `~astropy.units.Quantity`
            The 2D array, which should be in flux units (not surface
            brightness units). If ``data`` is a `~numpy.ma.MaskedArray`
            or an `~astropy.utils.masked.Masked` array, its mask is
            combined with the input ``mask``.

        mask : 2D bool `~numpy.ndarray`
            A 2D mask array with the same shape as ``data`` where
            a `True` value indicates the corresponding element of
            ``data`` is masked. The input array should mask both sources
            (e.g., from a segmentation image) and regions without image
            coverage. If `None`, then the entire image will be used,
            apart from the masked image border.

        Returns
        -------
        flux_limit : float or `~astropy.units.Quantity`
            The flux limit, in the same units as the input ``data``.

        mag_limit : float
            The magnitude limit, calculated from the flux limit and the
            input ``zeropoint``.
        """
        # Avoid a circular import with photutils.aperture
        from photutils.aperture import AperturePhotometry, CircularAperture

        data, mask = split_masked_array(data, mask)
        if mask is None or not np.any(mask):
            all_xycoords = self._make_all_coords_no_mask(data.shape)
        else:
            all_xycoords = self._make_all_coords(mask)

        if len(all_xycoords) == 0:
            msg = ('There are no unmasked pixel values (including the '
                   'masked image borders).')
            raise ValueError(msg)

        n_apertures = self.n_apertures
        if not self.overlap:
            n_apertures2 = 1.5 * self.n_apertures
            n_apertures = int(min(n_apertures2,
                                  0.1 * len(all_xycoords)))

        iter_range = range(self.n_iters)
        if self.progress_bar:
            desc = 'Image Depths'
            iter_range = add_progress_bar(iter_range,
                                          desc=desc)

        # Use a fresh, local random generator so that calls use no
        # shared mutable state and are safe to run concurrently from
        # multiple threads. With a fixed integer rng, every call
        # produces identical results.
        rng = np.random.default_rng(self.rng)

        # Use a local copy of the SigmaClip instance because, in astropy
        # versions before 8.1, SigmaClip stores internal state on the
        # instance during calls, so a shared instance is not safe to
        # call concurrently from multiple threads. The copy can be
        # removed when astropy >= 8.1 is required.
        sigma_clip = copy(self.sigma_clip)

        apertures = []
        all_fluxes = []
        flux_limits = []
        for _ in iter_range:
            if self.overlap:
                xycoords = self._make_coords(all_xycoords, n_apertures,
                                             rng=rng)
            else:
                # Cut the number of coords (only need to input ~10x)
                xycoords = self._make_coords(all_xycoords,
                                             n_apertures * 10, rng=rng)
                min_separation = self.aper_radius * 2.0
                xycoords = apply_separation(xycoords, min_separation,
                                            max_coords=self.n_apertures)

            apers = CircularAperture(xycoords, r=self.aper_radius)
            apertures.append(apers)
            fluxes = AperturePhotometry(data, apers).flux
            if sigma_clip is not None:
                fluxes = sigma_clip(fluxes, masked=False)  # ndarray
            all_fluxes.append(fluxes)
            flux_limits.append(self.n_sigma * np.std(fluxes))

        n_apertures_used = np.array([len(apers) for apers in apertures])
        if np.any(n_apertures_used < self.n_apertures):
            msg = (f'Unable to generate {self.n_apertures} '
                   'nonoverlapping apertures in unmasked regions. '
                   'The number of apertures used was less than '
                   f'{self.n_apertures} (see the '
                   '"n_apertures_used" ImageDepth object attribute). '
                   'To fix this, decrease the number of apertures '
                   'and/or aperture size. Alternatively, you may set '
                   'overlap=True')
            warnings.warn(msg, AstropyUserWarning)

        if isinstance(flux_limits[0], u.Quantity):
            units = True
            flux_limits = u.Quantity(flux_limits)
        else:
            units = False
            flux_limits = np.array(flux_limits)
        flux_limit = np.mean(flux_limits)
        if np.any(flux_limits == 0):
            msg = ('One or more flux_limit values was zero. This is '
                   'likely due to constant image values. Check the '
                   'input mask.')
            warnings.warn(msg, AstropyUserWarning)

        # Ignore divide-by-zero RuntimeWarning in log10
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            flux_limit_values = flux_limits
            flux_limit_ = flux_limit
            if units:
                flux_limit_values = flux_limits.value
                flux_limit_ = flux_limit.value
            mag_limits = -2.5 * np.log10(flux_limit_values) + self.zeropoint
            mag_limit = -2.5 * np.log10(flux_limit_) + self.zeropoint

        # Store the per-iteration results computed above. The result
        # attributes reflect the most recently completed call.
        self.apertures = apertures
        self.n_apertures_used = n_apertures_used
        self.fluxes = all_fluxes
        self.flux_limits = flux_limits
        self.mag_limits = mag_limits

        return flux_limit, mag_limit

    @staticmethod
    def _find_slice_axis(data, axis):
        """
        Calculate a slice for the minimal bounding box along an axis for
        the `True` values of a 2D boolean array.

        Parameters
        ----------
        data : 2D bool `~numpy.ndarray`
            The boolean array.

        axis : int
            The axis (0 or 1) that is collapsed. The returned slice is
            for the other axis.

        Returns
        -------
        slice : slice object
            A slice object for the axis orthogonal to ``axis``. If the
            array is all `False`, then the slice object will include the
            entire range of that axis.
        """
        xx = np.any(data, axis=axis)
        if np.all(~xx):
            idx = 0 if axis else 1
            slc = slice(0, data.shape[idx])
        else:
            x0, x1 = np.where(xx)[0][[0, -1]]
            slc = slice(x0, x1 + 1)

        return slc

    def _find_slices(self, data):
        """
        Calculate a tuple slice for the minimal bounding box for the
        `True` values of a 2D boolean array.

        Parameters
        ----------
        data : 2D bool `~numpy.ndarray`
            The boolean array.

        Returns
        -------
        slices : tuple of slices
            A tuple of slice objects for each axis of the array. If the
            data is all `False`, then the slice tuple will include the
            entire image range.
        """
        xslice = self._find_slice_axis(data, 0)
        yslice = self._find_slice_axis(data, 1)
        return yslice, xslice

    def _mask_border(self, mask):
        """
        Mask pixels around the image border.

        Parameters
        ----------
        mask : 2D bool `~numpy.ndarray`
            Boolean mask array.

        Returns
        -------
        mask : 2D bool `~numpy.ndarray`
            Boolean mask array.
        """
        mask[:self.dilate_radius, :] = True
        mask[-self.dilate_radius:, :] = True
        mask[:, :self.dilate_radius] = True
        mask[:, -self.dilate_radius:] = True

        return mask

    def _dilate_mask(self, mask):
        """
        Dilate the input mask to ensure that apertures do not overlap
        the mask.

        The mask is dilated with a circular footprint with a radius
        equal to the input ``aper_radius`` plus ``mask_pad``, rounded
        up to the nearest integer.

        Border pixels are also masked with the same radius.

        Parameters
        ----------
        mask : 2D bool `~numpy.ndarray`
            Boolean mask array.

        Returns
        -------
        mask : 2D bool `~numpy.ndarray`
            Dilated boolean mask array.
        """
        mask = binary_dilation(mask, structure=self.dilate_footprint)
        return self._mask_border(mask)

    def _make_all_coords_no_mask(self, shape):
        """
        Return an array of all possible (x, y) coordinates.

        Border pixels will be excluded.

        Parameters
        ----------
        shape : 2 tuple of int
            The array shape.

        Returns
        -------
        xycoords : Nx2 `~numpy.ndarray`
            The (x, y) coordinates.
        """
        ny, nx = shape

        # Remove the image borders
        border = self.dilate_radius
        border2 = 2 * border
        ny -= border2
        nx -= border2

        yi, xi = np.mgrid[0:ny, 0:nx]
        xi = xi.ravel()
        yi = yi.ravel()

        # Shift back to coordinates to the original image
        xi += border
        yi += border

        return np.column_stack((xi, yi))

    def _make_all_coords(self, mask):
        """
        Return an array of all possible unmasked (x, y) coordinates.

        Border pixels will be excluded.

        Parameters
        ----------
        mask : 2D bool `~numpy.ndarray`
            The boolean source mask array.

        Returns
        -------
        xycoords : Nx2 `~numpy.ndarray`
            The (x, y) coordinates.
        """
        mask_inv = ~self._dilate_mask(mask)
        mask_slc = self._find_slices(mask_inv)
        yi, xi = np.nonzero(mask_inv[mask_slc])

        # Shift back to coordinates to the original (unsliced) image
        xi += mask_slc[1].start
        yi += mask_slc[0].start

        return np.column_stack((xi, yi))

    @staticmethod
    def _make_coords(xycoords, n_apertures, *, rng):
        """
        Randomly choose ``n_apertures`` (without replacement) coordinates
        from the input ``xycoords``.

        This function also adds < +/-0.5 pixel random shifts so that the
        coordinates are not all integers.

        Parameters
        ----------
        xycoords : Nx2 `~numpy.ndarray`
            The (x, y) coordinates.

        n_apertures : int
            The number of apertures to make.

        rng : `~numpy.random.Generator`
            The random number generator.

        Returns
        -------
        xycoords : Nx2 `~numpy.ndarray`
            The (x, y) coordinates.
        """
        if n_apertures > xycoords.shape[0]:
            msg = 'Too many apertures for given unmasked area'
            raise ValueError(msg)

        idx = rng.choice(xycoords.shape[0], n_apertures, replace=False)
        xycoords = xycoords[idx, :].astype(float)

        shift = rng.uniform(-0.5, 0.5, size=xycoords.shape)
        xycoords += shift

        return xycoords
