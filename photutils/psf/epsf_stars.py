# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for extracting cutouts of stars and data structures to hold the
cutouts for fitting and building ePSFs.
"""

import warnings
from functools import cached_property

import astropy.units as u
import numpy as np
from astropy.nddata import (NDData, NoOverlapError, PartialOverlapError,
                            StdDevUncertainty)
from astropy.table import Table
from astropy.utils.exceptions import AstropyUserWarning
from astropy.utils.masked import Masked

from photutils.aperture import BoundingBox
from photutils.psf.utils import (_XY_COLNAME_SUFFIXES,
                                 _interpolate_missing_data,
                                 _update_colname_docstring)
from photutils.utils._misc import deepcopy_instance
from photutils.utils._overlap import overlap_slices
from photutils.utils._repr import make_repr
from photutils.utils._validation import (as_pair, mask_nonfinite,
                                         validate_array, validate_mask)
from photutils.utils._wcs_helpers import (get_celestial_axis_indices,
                                          get_low_level_wcs,
                                          ignore_invalid_wcs,
                                          pixel_to_world_radians)

__all__ = ['EPSFStar', 'EPSFStars', 'LinkedEPSFStar', 'extract_stars']


class EPSFStar:
    """
    A class to hold a 2D cutout image and associated metadata of a star
    used to build an ePSF.

    Parameters
    ----------
    data : `~numpy.ndarray`
        A 2D cutout image of a single star.

    weights : `~numpy.ndarray` or `None`, optional
        A 2D array of the weights associated with the input ``data``.
        Pixels where ``weights`` is not positive are treated as
        masked. Nonfinite weights are set to zero, and a warning is
        issued. Pixels where ``data`` is not finite are also masked,
        and a warning is issued if any of them has a positive weight.

    cutout_center : tuple of two floats or `None`, optional
        The ``(x, y)`` position of the star's center with respect to the
        input cutout ``data`` array. If `None`, then the center of the
        input cutout ``data`` array will be used.

    flux : float or `None`, optional
        The flux of the star. It must be finite. If `None`, then the
        flux will be estimated from the input ``data`` (see
        `estimate_flux`). In that case, a `ValueError` is raised if all
        pixels are masked.

    origin : tuple of two int, optional
        The ``(x, y)`` index of the origin (bottom-left corner) pixel
        of the input cutout array with respect to the original array
        from which the cutout was extracted. This can be used to convert
        positions within the cutout image to positions in the original
        image. ``origin`` and ``wcs_large`` must both be input for a
        linked star (a single star extracted from different images).

    wcs_large : `None` or WCS object, optional
        A WCS object associated with the large image from which
        the cutout array was extracted. It should not be the
        WCS object of the input cutout ``data`` array. The WCS
        object must support the `astropy shared interface for WCS
        <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_ (e.g.,
        `astropy.wcs.WCS`, `gwcs.wcs.WCS`). The WCS must be a
        two-dimensional celestial WCS. An invalid WCS is deprecated and
        is ignored. ``origin`` and ``wcs_large`` must both be input for
        a linked star (a single star extracted from different images).

    id_label : int, str, or `None`, optional
        An optional identification number or label for the star.
    """

    def __init__(self, data, *, weights=None, cutout_center=None, flux=None,
                 origin=(0, 0), wcs_large=None, id_label=None):

        # Only the low-level WCS interface is used for a linked star.
        # Remove in 4.0, and validate the wcs instead.
        wcs_large = ignore_invalid_wcs(wcs_large, high_level=False,
                                       name='wcs_large')

        if isinstance(data, u.Quantity):
            msg = ('data must be a plain ndarray. Quantity inputs are '
                   'not supported')
            raise TypeError(msg)
        if isinstance(data, (np.ma.MaskedArray, Masked)):
            msg = ('data must be a plain ndarray. Masked array inputs '
                   'are not supported. Use the weights keyword to mask '
                   'pixels')
            raise TypeError(msg)

        self._data = validate_array(data, 'data')
        if self._data.size == 0:
            msg = 'Input data cannot be empty'
            raise ValueError(msg)

        self.shape = self._data.shape

        # Validate and process weights
        if weights is not None:
            weights = validate_array(weights, 'weights', ndim=None,
                                     shape=self._data.shape)

            # Check for valid weight values
            if not np.all(np.isfinite(weights)):
                msg = ('Nonfinite weight values detected. These will '
                       'be set to zero.')
                warnings.warn(msg, AstropyUserWarning)
                weights = np.where(np.isfinite(weights), weights, 0.0)

            # Copy to avoid modifying the input weights
            self.weights = weights.astype(float, copy=True)
        else:
            self.weights = np.ones_like(self._data, dtype=float)

        # Create initial mask from weights
        self.mask = (self.weights <= 0.0)

        # Mask the nonfinite data values. A warning is emitted only for
        # those whose weight is positive.
        invalid_data = ~np.isfinite(self._data)
        self.mask = mask_nonfinite(self._data, mask=self.mask)
        self.weights[invalid_data] = 0.0

        # Validate origin
        origin = np.asarray(origin)
        if origin.shape != (2,):
            msg = f'Origin must have exactly 2 elements, got {origin.size}'
            raise ValueError(msg)
        if not np.all(np.isfinite(origin)):
            msg = 'Origin coordinates must be finite'
            raise ValueError(msg)
        if np.any(np.mod(origin, 1) != 0):
            msg = 'origin must have integer values'
            raise ValueError(msg)
        self.origin = origin.astype(int)

        self.wcs_large = wcs_large
        self.id_label = id_label

        if cutout_center is None:
            cutout_center = ((self.shape[1] - 1) / 2.0,
                             (self.shape[0] - 1) / 2.0)

        # Set cutout_center (triggers validation via setter)
        self.cutout_center = cutout_center

        # Keep track of the original center position (before fitting)
        # for reference
        self._center_original = cutout_center + self.origin

        if flux is not None:
            self.flux = float(flux)
            self._has_all_zero_data = False  # Unknown for explicit flux
        else:
            # Check if completely masked before attempting flux estimation
            if np.all(self.mask):
                msg = ('Star cutout is completely masked. No valid data '
                       'available')
                raise ValueError(msg)

            # Check if all unmasked data values are exactly zero.
            # Store flag for later warning (to avoid duplicate warnings).
            unmasked_data = self._data[~self.mask]
            self._has_all_zero_data = bool(np.all(unmasked_data == 0.0))

            # Warn if all data is zero
            if self._has_all_zero_data:
                msg = 'All unmasked data values in star cutout are zero'
                warnings.warn(msg, AstropyUserWarning)

            # Estimate flux
            self.flux = self.estimate_flux()

            # Note: We allow flux <= 0 for real sources that may have
            # negative net flux due to background subtraction or similar
            # effects

        self._excluded_from_fit = False
        self._fit_error_status = 0  # 0: no error, >0: error during fitting
        self._fit_info = None

    def __repr__(self):
        params = ('id_label', 'center', 'flux', 'shape')
        return make_repr(self, params, brackets=True)

    def __deepcopy__(self, memo):
        # Other threads may add cached properties while the copy runs
        return deepcopy_instance(self, memo)

    # NumPy calls `obj.__array__(dtype)` positionally with
    # `np.asarray(obj, dtype=int)`, so dtype must remain a positional
    # argument.
    def __array__(self, dtype=None, *, copy=None):
        """
        Array representation of the data array (e.g., for
        matplotlib).
        """
        return np.array(self._data, dtype=dtype, copy=copy)

    @property
    def data(self):
        """
        The 2D cutout image.
        """
        return self._data

    @property
    def flux(self):
        """
        The total flux of the star.
        """
        return self._flux

    @flux.setter
    def flux(self, value):
        """
        Set the total flux of the star.

        Parameters
        ----------
        value : float
            The total flux of the star.
        """
        value = float(value)
        if not np.isfinite(value):
            msg = 'flux must be a finite value'
            raise ValueError(msg)
        self._flux = value
        # The cached normalized data values depend on the flux
        self.__dict__.pop('_data_values_normalized', None)

    @property
    def cutout_center(self):
        """
        A `~numpy.ndarray` of the ``(x, y)`` position of the star's
        center with respect to the input cutout ``data`` array.

        This is initially the input ``cutout_center`` value, or the
        geometric center of the cutout if that was `None`. It is updated
        during the ePSF building iterations to the fitted center
        position as the star is aligned with the ePSF model.
        """
        return self._cutout_center

    @cutout_center.setter
    def cutout_center(self, value):
        # Convert to array-like for validation
        value = np.asarray(value)

        # Validate shape
        if value.shape != (2,):
            msg = ('cutout_center must have exactly two elements in '
                   f'(x, y) form, got shape {value.shape}')
            raise ValueError(msg)

        # Validate finite values
        if not np.all(np.isfinite(value)):
            msg = 'All cutout_center coordinates must be finite'
            raise ValueError(msg)

        # Validate bounds (should be within the cutout image)
        x, y = value
        if not (0 <= x < self.shape[1]):
            msg = (f'cutout_center x-coordinate {x} is outside the '
                   f'cutout bounds [0, {self.shape[1]})')
            warnings.warn(msg, AstropyUserWarning)

        if not (0 <= y < self.shape[0]):
            msg = (f'cutout_center y-coordinate {y} is outside the '
                   f'cutout bounds [0, {self.shape[0]})')
            warnings.warn(msg, AstropyUserWarning)

        self._cutout_center = np.array(value, dtype=float)

    @property
    def center(self):
        """
        A `~numpy.ndarray` of the ``(x, y)`` position of the star's
        center in the original (large) image (not the cutout image).
        """
        return self.cutout_center + self.origin

    @cached_property
    def slices(self):
        """
        A tuple of two slices representing the cutout region with
        respect to the original (large) image.
        """
        return (slice(self.origin[1], self.origin[1] + self.shape[0]),
                slice(self.origin[0], self.origin[0] + self.shape[1]))

    @cached_property
    def bbox(self):
        """
        The minimal `~photutils.aperture.BoundingBox` for the cutout
        region with respect to the original (large) image.
        """
        return BoundingBox(self.slices[1].start, self.slices[1].stop,
                           self.slices[0].start, self.slices[0].stop)

    def estimate_flux(self):
        """
        Estimate the star's flux by summing values in the input cutout
        array.

        Missing data is filled in by interpolation to better estimate
        the total flux.

        Returns
        -------
        flux : float
            The estimated star's flux.
        """
        if not np.any(self.mask):
            return float(np.sum(self.data))

        # Interpolate missing data to estimate total flux
        data_interp = _interpolate_missing_data(self.data, mask=self.mask,
                                                method='cubic')
        return float(np.sum(data_interp))

    def register_epsf(self, epsf):
        """
        Register and scale (in flux) the input ``epsf`` to the star.

        Parameters
        ----------
        epsf : `ImagePSF`
            The ePSF to register.

        Returns
        -------
        data : `~numpy.ndarray`
            A 2D array of the registered/scaled ePSF.
        """
        # Evaluate the input ePSF on the star cutout grid
        yy, xx = np.indices(self.shape, dtype=float)
        return epsf.evaluate(xx, yy, flux=self.flux,
                             x_0=self.cutout_center[0],
                             y_0=self.cutout_center[1])

    def compute_residual_image(self, epsf):
        """
        Compute the residual image of the star data minus the
        registered/scaled ePSF.

        Parameters
        ----------
        epsf : `ImagePSF`
            The ePSF to subtract.

        Returns
        -------
        data : `~numpy.ndarray`
            A 2D array of the residual image.
        """
        return self.data - self.register_epsf(epsf)

    @property
    def _xyidx_centered(self):
        """
        1D arrays of x and y indices of unmasked pixels, with respect
        to the star center, in the cutout reference frame.

        Returns
        -------
        x_centered, y_centered : tuple of `~numpy.ndarray`
            The x and y indices centered on the star position.
        """
        yidx, xidx = np.indices(self._data.shape)
        x_centered = xidx[~self.mask].ravel() - self.cutout_center[0]
        y_centered = yidx[~self.mask].ravel() - self.cutout_center[1]
        return x_centered, y_centered

    @cached_property
    def _data_values_normalized(self):
        """
        1D array of unmasked cutout data values, normalized by the
        star's total flux.

        For a star with all-zero cutout data (and therefore zero
        estimated flux), the values are all NaN and the star contributes
        nothing to an ePSF build. A zero flux with nonzero data gives
        infinite values.
        """
        with np.errstate(divide='ignore', invalid='ignore'):
            return self.data[~self.mask].ravel() / self.flux


class EPSFStars:
    """
    Class to hold a list of `EPSFStar` and/or `LinkedEPSFStar` objects.

    Parameters
    ----------
    stars_list : `EPSFStar`, `LinkedEPSFStar`, or list of these
        A single `EPSFStar` or `LinkedEPSFStar` object, or a list of
        `EPSFStar` and/or `LinkedEPSFStar` objects.
    """

    def __init__(self, stars_list):
        msg = ('stars_list must be a list of EPSFStar and/or '
               'LinkedEPSFStar objects')
        if isinstance(stars_list, (EPSFStar, LinkedEPSFStar)):
            self._data = [stars_list]
        elif isinstance(stars_list, list):
            for star in stars_list:
                if not isinstance(star, (EPSFStar, LinkedEPSFStar)):
                    raise TypeError(msg)
            self._data = stars_list
        else:
            raise TypeError(msg)

    def __repr__(self):
        params = ('n_stars', 'n_all_stars', 'n_good_stars')
        return make_repr(self, params, brackets=True)

    def __len__(self):
        """
        Return the number of stars in this container.
        """
        return len(self._data)

    def __getitem__(self, index):
        """
        Return a new EPSFStars instance containing the indexed star(s).
        """
        return self.__class__(self._data[index])

    def __delitem__(self, index):
        """
        Delete the star at the given index.
        """
        del self._data[index]
        for key in ('all_stars', 'n_stars', 'n_all_stars'):
            self.__dict__.pop(key, None)

    def __iter__(self):
        """
        Iterate over the stars in this container.
        """
        yield from self._data

    # NumPy calls `obj.__array__(dtype)` positionally with
    # `np.asarray(obj, dtype=int)`, so dtype must remain a positional
    # argument.
    def __array__(self, dtype=None, *, copy=None):
        """
        Array representation of the star cutout data (e.g., for
        matplotlib).

        A container holding a single star returns the 2D cutout of that
        star. Otherwise, the cutouts of all stars are stacked along the
        first axis (which requires that they have the same shape).
        """
        data = self._data[0] if len(self._data) == 1 else self._data
        return np.array(data, dtype=dtype, copy=copy)

    def __getstate__(self):
        """
        Return state for pickling (avoids __getattr__ recursion).
        """
        return self.__dict__

    def __setstate__(self, d):
        """
        Restore state from pickling.
        """
        self.__dict__ = d

    def __deepcopy__(self, memo):
        # Other threads may add cached properties while the copy runs
        return deepcopy_instance(self, memo)

    def __getattr__(self, attr):
        """
        Delegate attribute access to the underlying star list.

        This allows accessing star attributes (like ``cutout_center``,
        ``center``, ``flux``) directly on the EPSFStars container,
        returning an array of values from all contained stars. If
        the per-star values have inconsistent shapes (e.g., for a
        mix of `EPSFStar` and multistar `LinkedEPSFStar` objects),
        an object array is returned. Private attributes (other than
        ``_excluded_from_fit``) are not delegated, and empty containers
        raise `AttributeError`.
        """
        if attr != '_excluded_from_fit' and attr.startswith('_'):
            msg = (f"'{type(self).__name__}' object has no attribute "
                   f"'{attr}'")
            raise AttributeError(msg)
        if not self._data:
            msg = (f"'{type(self).__name__}' object is empty and has "
                   f"no attribute '{attr}'")
            raise AttributeError(msg)
        result = [getattr(star, attr) for star in self._data]
        if attr in ['cutout_center', 'center', 'flux', '_excluded_from_fit']:
            try:
                result = np.array(result)
            except ValueError:
                # Ragged per-star values (e.g., a mix of EPSFStar and
                # multistar LinkedEPSFStar objects)
                arr = np.empty(len(result), dtype=object)
                arr[:] = result
                result = arr
        if len(self._data) == 1:
            result = result[0]
        return result

    @property
    def cutout_center_flat(self):
        """
        A `~numpy.ndarray` of the ``(x, y)`` position of all the stars'
        centers (including linked stars) with respect to the input
        cutout ``data`` array, as a 2D array (``n_all_stars`` x 2).

        Note that when `EPSFStars` contains more than one item and
        any of them is a `LinkedEPSFStar` with more than one star, the
        ``cutout_center`` attribute is not a 2D array. It is a 3D array
        if every item is a `LinkedEPSFStar` with the same number of
        stars, and an object array of per-item arrays otherwise.
        """
        return np.array([star.cutout_center for star in self.all_stars])

    @property
    def center_flat(self):
        """
        A `~numpy.ndarray` of the ``(x, y)`` position of all the stars'
        centers (including linked stars) with respect to the original
        (large) image (not the cutout image) as a 2D array
        (``n_all_stars`` x 2).

        Note that when `EPSFStars` contains more than one item and
        any of them is a `LinkedEPSFStar` with more than one star, the
        ``center`` attribute is not a 2D array. It is a 3D array if
        every item is a `LinkedEPSFStar` with the same number of stars,
        and an object array of per-item arrays otherwise.
        """
        return np.array([star.center for star in self.all_stars])

    @cached_property
    def all_stars(self):
        """
        A list of all `EPSFStar` objects stored in this object,
        including those that comprise linked stars (i.e.,
        `LinkedEPSFStar`), as a flat list.
        """
        stars = []
        for item in self._data:
            if isinstance(item, LinkedEPSFStar):
                stars.extend(item.all_stars)
            else:
                stars.append(item)
        return stars

    @property
    def all_good_stars(self):
        """
        A list of all `EPSFStar` objects stored in this object that have
        not been excluded from fitting, including those that comprise
        linked stars (i.e., `LinkedEPSFStar`), as a flat list.
        """
        stars = []
        for star in self.all_stars:
            if star._excluded_from_fit:
                continue
            stars.append(star)
        return stars

    @cached_property
    def n_stars(self):
        """
        The total number of stars.

        A linked star is counted only once.
        """
        return len(self._data)

    @cached_property
    def n_all_stars(self):
        """
        The total number of `EPSFStar` objects, including all the linked
        stars within `LinkedEPSFStar`.

        Each linked star is included in the count.
        """
        return len(self.all_stars)

    @property
    def n_good_stars(self):
        """
        The total number of `EPSFStar` objects, including all the linked
        stars within `LinkedEPSFStar`, that have not been excluded from
        fitting.

        Each nonexcluded linked star is included in the count.
        """
        return len(self.all_good_stars)


class LinkedEPSFStar:
    """
    A class to hold a list of `EPSFStar` objects for linked stars.

    Linked stars are `EPSFStar` cutouts from different images that
    represent the same physical star. When building the ePSF, linked
    stars are constrained to have the same sky coordinates and, by
    default, the same flux.

    Note that unlike `EPSFStars` (which is a collection of potentially
    unrelated stars), `LinkedEPSFStar` represents a single logical star
    observed in multiple images.

    Parameters
    ----------
    stars_list : list of `EPSFStar` objects
        A list of `EPSFStar` objects for the same physical star. Each
        `EPSFStar` object must have a valid ``wcs_large`` attribute to
        convert between pixel and sky coordinates.
    """

    def __init__(self, stars_list):
        for star in stars_list:
            if not isinstance(star, EPSFStar):
                msg = 'stars_list must contain only EPSFStar objects'
                raise TypeError(msg)
            if star.wcs_large is None:
                msg = ('Each EPSFStar object must have a valid wcs_large '
                       'attribute')
                raise ValueError(msg)

        self._data = list(stars_list)

    def __repr__(self):
        return make_repr(self, ('n_stars', 'n_good_stars'), brackets=True)

    def __len__(self):
        """
        Return the number of EPSFStar objects in this linked star.
        """
        return len(self._data)

    def __getitem__(self, index):
        """
        Return the EPSFStar at the given index.
        """
        return self._data[index]

    def __iter__(self):
        """
        Iterate over the EPSFStar objects in this linked star.
        """
        yield from self._data

    def __getattr__(self, attr):
        """
        Delegate attribute access to the underlying star list.

        This provides access to common star attributes like cutout_center,
        center, flux, etc. as arrays when accessed on the LinkedEPSFStar.
        """
        if attr == '_excluded_from_fit':
            return np.array([star._excluded_from_fit
                             for star in self._data])
        if attr.startswith('_'):
            msg = f"'{type(self).__name__}' object has no attribute '{attr}'"
            raise AttributeError(msg)
        result = [getattr(star, attr) for star in self._data]
        if attr in ('cutout_center', 'center', 'flux', '_excluded_from_fit'):
            result = np.array(result)
        if len(self._data) == 1:
            result = result[0]
        return result

    def __getstate__(self):
        """
        Return state for pickling (avoids __getattr__ recursion).
        """
        return self.__dict__

    def __setstate__(self, d):
        """
        Restore state from pickling.
        """
        self.__dict__ = d

    @property
    def all_stars(self):
        """
        A flat list of all `EPSFStar` objects in this linked star.

        Since LinkedEPSFStar only contains EPSFStar objects (not nested
        LinkedEPSFStar), this is simply the internal list.
        """
        return self._data

    @property
    def cutout_center_flat(self):
        """
        A `~numpy.ndarray` of the ``(x, y)`` position of all the stars'
        centers with respect to the input cutout ``data`` array, as a
        2D array (``n_all_stars`` x 2).
        """
        return np.array([star.cutout_center for star in self._data])

    @property
    def center_flat(self):
        """
        A `~numpy.ndarray` of the ``(x, y)`` position of all the stars'
        centers with respect to the original (large) image (not the
        cutout image) as a 2D array (``n_all_stars`` x 2).
        """
        return np.array([star.center for star in self._data])

    @property
    def n_stars(self):
        """
        The number of `EPSFStar` objects in this linked star.

        For LinkedEPSFStar this is the same as n_all_stars since there
        is no nesting.
        """
        return len(self._data)

    @property
    def n_all_stars(self):
        """
        The total number of `EPSFStar` objects in this linked star.

        For LinkedEPSFStar this is the same as n_stars since there
        is no nesting.
        """
        return len(self._data)

    @property
    def n_good_stars(self):
        """
        The number of `EPSFStar` objects that have not been excluded
        from fitting.
        """
        return len(self.all_good_stars)

    @property
    def all_good_stars(self):
        """
        A list of all `EPSFStar` objects that have not been excluded
        from fitting.
        """
        return [star for star in self._data if not star._excluded_from_fit]

    @property
    def all_excluded(self):
        """
        Whether all `EPSFStar` objects in this linked star have been
        excluded from fitting during the ePSF build process.
        """
        return all(star._excluded_from_fit for star in self._data)

    def constrain_centers(self):
        """
        Constrain the centers of linked `EPSFStar` objects (i.e., the
        same physical star) to have the same sky coordinate.

        Only `EPSFStar` objects that have not been excluded during the
        ePSF build process will be used to constrain the centers.

        The single sky coordinate is calculated as the mean of sky
        coordinates of the linked stars.

        The ``cutout_center`` of each nonexcluded star is updated in
        place. Excluded stars are left unchanged. If all of the stars
        have been excluded, a warning is issued and no centers are
        changed. Nothing is done for a linked star with fewer than two
        stars.
        """
        if len(self._data) < 2:  # no linked stars
            return

        if self.all_excluded:
            msg = ('Cannot constrain centers of linked stars because '
                   'they have all been excluded during the ePSF '
                   'build process.')
            warnings.warn(msg, AstropyUserWarning)
            return

        # Convert pixel coordinates to sky coordinates.
        # Note: each star may have a different WCS, so we cannot
        # vectorize.
        good_stars = self.all_good_stars
        sky_coords = np.rad2deg([
            pixel_to_world_radians(star.wcs_large, *star.center)
            for star in good_stars])

        # Compute mean sky coordinate using spherical averaging
        mean_lon, mean_lat = _compute_mean_sky_coordinate(sky_coords)

        # Convert mean sky coordinate back to pixel coordinates for each
        # star
        for star in good_stars:
            pixel_center = _lonlat_to_pixel(star.wcs_large, mean_lon,
                                            mean_lat)
            star.cutout_center = np.asarray(pixel_center) - star.origin

    def constrain_fluxes(self):
        """
        Constrain the fluxes of linked `EPSFStar` objects (i.e., the
        same physical star) to have the same value.

        Only `EPSFStar` objects that have not been excluded during the
        ePSF build process will be used to constrain the fluxes.

        The single flux is calculated as the mean of the fluxes of the
        linked stars. This assumes that the linked images have the
        same flux scale (e.g., the same exposure time and throughput).
        Averaging the fluxes across dithered images removes the
        pixel-phase dependence of the individual flux measurements
        caused by intra-pixel sensitivity variations, which would
        otherwise be absorbed into the ePSF (Anderson and King 2000,
        Godden and Blundell 2026).

        The ``flux`` of each nonexcluded star is updated in place.
        Excluded stars are left unchanged. If all of the stars have been
        excluded, a warning is issued and no fluxes are changed. Nothing
        is done for a linked star with fewer than two stars.
        """
        if len(self._data) < 2:  # no linked stars
            return

        if self.all_excluded:
            msg = ('Cannot constrain fluxes of linked stars because '
                   'they have all been excluded during the ePSF '
                   'build process.')
            warnings.warn(msg, AstropyUserWarning)
            return

        good_stars = self.all_good_stars
        mean_flux = np.mean([star.flux for star in good_stars])
        for star in good_stars:
            star.flux = mean_flux


def _lonlat_to_pixel(wcs, lon, lat):
    """
    Convert a world longitude and latitude in degrees to pixel
    coordinates.

    The longitude and latitude are placed in the world axis order and
    units of the WCS, so a WCS whose latitude axis comes first (e.g.,
    ``CTYPE1 = 'DEC--TAN'``) is handled correctly.

    Parameters
    ----------
    wcs : WCS object
        A world coordinate system (WCS) transformation that
        supports the `astropy shared interface for WCS
        <https://docs.astropy.org/en/stable/wcs/wcsapi.html>`_ (e.g.,
        `astropy.wcs.WCS`, `gwcs.wcs.WCS`).

    lon, lat : float
        The world longitude and latitude in degrees.

    Returns
    -------
    x, y : float
        The pixel coordinates.
    """
    low_level_wcs = get_low_level_wcs(wcs)
    units = low_level_wcs.world_axis_units
    world = [None, None]
    for idx, value in zip(get_celestial_axis_indices(low_level_wcs),
                          (lon, lat), strict=True):
        world[idx] = value * u.deg.to(units[idx])
    return low_level_wcs.world_to_pixel_values(*world)


def _compute_mean_sky_coordinate(sky_coords):
    """
    Compute the mean sky coordinate using spherical trigonometry.

    This function properly handles coordinate system singularities by
    converting to Cartesian coordinates for averaging, then converting
    back to spherical coordinates.

    Parameters
    ----------
    sky_coords : `~numpy.ndarray`, shape (N, 2)
        Array of sky coordinates in degrees, where each row contains
        (longitude, latitude).

    Returns
    -------
    mean_lon, mean_lat : float
        Mean longitude and latitude in degrees.
    """
    lon, lat = sky_coords.T
    lon_rad = np.deg2rad(lon)
    lat_rad = np.deg2rad(lat)

    # Convert to Cartesian coordinates for averaging
    x_cart = np.cos(lat_rad) * np.cos(lon_rad)
    y_cart = np.cos(lat_rad) * np.sin(lon_rad)
    z_cart = np.sin(lat_rad)

    # Compute mean Cartesian coordinates
    mean_x = np.mean(x_cart)
    mean_y = np.mean(y_cart)
    mean_z = np.mean(z_cart)

    # Convert mean Cartesian coordinates back to spherical
    hypot = np.hypot(mean_x, mean_y)
    mean_lon = np.rad2deg(np.arctan2(mean_y, mean_x))
    mean_lat = np.rad2deg(np.arctan2(mean_z, hypot))

    return mean_lon, mean_lat


def _normalize_data_input(data):
    """
    Normalize the input data to a list of NDData objects.

    Any `~numpy.ndarray` is wrapped in an `~astropy.nddata.NDData`
    object. Other list elements are returned unchanged.

    Parameters
    ----------
    data : `~numpy.ndarray`, `~astropy.nddata.NDData`, or list of these
        The input data to normalize.

    Returns
    -------
    data : list
        The normalized list of images.

    Raises
    ------
    TypeError
        If the input data is not an array, an NDData object, or a list.
    """
    if isinstance(data, (NDData, np.ndarray)):
        data = [data]
    elif not isinstance(data, list):
        msg = ('data must be a 2D array, an NDData object, or a list of '
               '2D arrays or NDData objects')
        raise TypeError(msg)
    return [NDData(img) if isinstance(img, np.ndarray) else img
            for img in data]


def _normalize_catalog_input(catalogs):
    """
    Normalize the input catalogs to a list of Table objects.

    Parameters
    ----------
    catalogs : `~astropy.table.Table` or list of `~astropy.table.Table`
        The input catalogs to normalize.

    Returns
    -------
    catalogs : list of `~astropy.table.Table`
        The normalized list of Table objects.

    Raises
    ------
    TypeError
        If the input catalogs is not a Table object or list of Table
        objects.
    """
    if isinstance(catalogs, Table):
        return [catalogs]
    if isinstance(catalogs, list):
        return catalogs
    msg = 'catalogs must be a single Table object or list of Table objects'
    raise TypeError(msg)


def _validate_nddata_list(data):
    """
    Validate that a list contains only valid NDData objects.

    Parameters
    ----------
    data : list of `~astropy.nddata.NDData`
        The list of NDData objects to validate.

    Raises
    ------
    TypeError
        If any element is not an NDData object.

    ValueError
        If any NDData object does not have 2D data.
    """
    for i, img in enumerate(data):
        if not isinstance(img, NDData):
            msg = (f'All data elements must be 2D arrays or NDData '
                   f'objects. Element {i} is {type(img)}')
            raise TypeError(msg)
        if img.data.ndim != 2:
            msg = (f'All input images must be 2D. The image at index '
                   f'{i} has {img.data.ndim}D data')
            raise ValueError(msg)


def _validate_catalog_list(catalogs):
    """
    Validate that a list contains only valid Table objects.

    Parameters
    ----------
    catalogs : list of `~astropy.table.Table`
        The list of Table objects to validate.

    Raises
    ------
    TypeError
        If any element is not a Table object.
    """
    for i, cat in enumerate(catalogs):
        if not isinstance(cat, Table):
            msg = (f'All catalog elements must be Table objects. '
                   f'Element {i} is {type(cat)}')
            raise TypeError(msg)
        if len(cat) == 0:
            msg = (f'Catalog at index {i} is empty. No stars will '
                   'be extracted from this catalog.')
            warnings.warn(msg, AstropyUserWarning)


def _find_xy_colnames(catalog):
    """
    Find the names of the pixel position columns of a catalog.

    The column names are searched in the priority order that is shared
    with the PSF photometry classes. If the catalog has a ``skycoord``
    column, then only the ``x`` and ``y`` columns are used. The x and y
    column names must have the same suffix.

    Parameters
    ----------
    catalog : `~astropy.table.Table`
        The input catalog.

    Returns
    -------
    xy_colnames : tuple of str or `None`
        The names of the x and y position columns, or `None` if the
        pixel positions should not be read from the catalog.
    """
    colnames = set(catalog.colnames)
    suffixes = _XY_COLNAME_SUFFIXES
    if 'skycoord' in colnames:
        # The pixel columns of a catalog with sky coordinates may be
        # from a different image, so only the x and y columns are used.
        suffixes = ('',)
    for suffix in suffixes:
        xname = f'x{suffix}'
        yname = f'y{suffix}'
        if xname in colnames and yname in colnames:
            return xname, yname
    return None


def _get_pixel_positions(column):
    """
    Get the pixel positions in a catalog column as a float array.

    Parameters
    ----------
    column : `~astropy.table.Column` or `~astropy.units.Quantity`
        The catalog column. Any unit is ignored.

    Returns
    -------
    positions : 1D `~numpy.ndarray`
        The pixel positions. Masked positions are NaN.
    """
    values = np.ma.getdata(getattr(column, 'unmasked', column))
    positions = np.array(values, dtype=float)
    if (mask := getattr(column, 'mask', None)) is not None:
        positions[np.broadcast_to(mask, positions.shape)] = np.nan
    return positions


def _validate_coordinate_consistency(data, catalogs):
    """
    Validate coordinate system consistency between data and catalogs.

    This function ensures that the necessary coordinate information
    (either pixel coordinates or WCS for sky coordinates) is available
    to extract stars.

    Parameters
    ----------
    data : list of `~astropy.nddata.NDData`
        The list of NDData objects.

    catalogs : list of `~astropy.table.Table`
        The list of Table catalogs.

    Raises
    ------
    ValueError
        If the coordinate information is inconsistent or missing.
    """
    if len(catalogs) == 1 and len(data) > 1:
        # Single catalog with multiple images requires skycoord and WCS
        if 'skycoord' not in catalogs[0].colnames:
            msg = ('When inputting a single catalog with multiple images, '
                   "the catalog must have a 'skycoord' column.")
            raise ValueError(msg)

        if any(img.wcs is None for img in data):
            msg = ('When inputting a single catalog with multiple images, '
                   'each image must be an NDData object with a wcs '
                   'attribute.')
            raise ValueError(msg)
    else:
        # Multiple catalogs (or single catalog with single image)
        for i, cat in enumerate(catalogs):
            has_xy = _find_xy_colnames(cat) is not None
            has_skycoord = 'skycoord' in cat.colnames

            if not has_xy and not has_skycoord:
                alt_names = ', '.join(f"'x{suffix}'" for suffix
                                      in _XY_COLNAME_SUFFIXES if suffix)
                msg = (f'Catalog at index {i} must have either '
                       "'x' and 'y' columns or a 'skycoord' column. "
                       f"Alternative names for the 'x' column are {alt_names}"
                       ", each with a 'y' column of the same suffix.")
                raise ValueError(msg)

            # The skycoord column is used unless the catalog also has x
            # and y columns, so the corresponding NDData object must
            # have a WCS
            if has_skycoord and not has_xy:
                data_idx = i if len(data) == len(catalogs) else 0
                if (data_idx < len(data)
                        and data[data_idx].wcs is None):
                    msg = (f"Catalog at index {i} has a 'skycoord' column "
                           "and no 'x' and 'y' columns, so the "
                           'corresponding image must be an NDData object '
                           'with a wcs attribute. Other pixel position '
                           "columns are not used when a 'skycoord' column "
                           'is present.')
                    raise ValueError(msg)

        if len(data) != len(catalogs):
            msg = ('When inputting multiple catalogs, the number of '
                   'catalogs must match the number of input images.')
            raise ValueError(msg)


@_update_colname_docstring
def extract_stars(data, catalogs, *, size=(11, 11)):
    """
    Extract cutout images centered on stars defined in the input
    catalog(s).

    A star is not extracted, and a warning is issued, if its cutout
    bounds lie partially or completely outside the input ``data`` image,
    if its position or its catalog ``flux`` is masked or not finite,
    or if its cutout is completely masked and no catalog ``flux`` is
    given.

    Parameters
    ----------
    data : 2D `~numpy.ndarray`, `~astropy.nddata.NDData`, or list of these
        A 2D `~numpy.ndarray`, a `~astropy.nddata.NDData` object, or
        a list of 2D arrays and/or `~astropy.nddata.NDData` objects
        containing the 2D image(s) from which to extract the stars.

        A plain array carries no uncertainty or WCS, so its
        stars are given uniform weights and the star positions
        must be in pixel coordinates. If the array is a
        `~numpy.ma.MaskedArray` or an `~astropy.utils.masked.Masked`
        array, its masked pixels are given zero weight. Use a
        `~astropy.nddata.NDData` object to input an uncertainty, mask,
        or WCS.

        If an `~astropy.nddata.NDData` object has an ``uncertainty``,
        it is converted to a standard deviation and the weights of
        each star are the inverse of the standard deviation. An
        uncertainty that cannot be converted (e.g., an
        `~astropy.nddata.UnknownUncertainty`, which
        `~astropy.nddata.NDData` creates for a plain array) is assumed
        to be a standard deviation. An uncertainty object whose
        ``uncertainty_type`` is ``'weights'`` is used directly as the
        weights. Nonfinite weights (e.g., from a zero uncertainty)
        are set to zero, and a warning is issued. Pixels that are
        masked in the ``mask`` attribute are given zero weight.

        If the input ``catalogs`` contain only the sky coordinates
        (i.e., not the pixel coordinates) of the stars then each image
        must be a `~astropy.nddata.NDData` object with a valid ``wcs``
        attribute. A ``wcs`` attribute must be a two-dimensional
        celestial WCS. An invalid ``wcs`` attribute is deprecated and
        is ignored if the star positions are given in pixel
        coordinates. Any unit of an input `~astropy.units.Quantity` or
        `~astropy.nddata.NDData` object is ignored.

    catalogs : `~astropy.table.Table`, list of `~astropy.table.Table`
        A catalog or list of catalogs of sources to be extracted from
        the input ``data``. To link stars in multiple images as a
        single source, you must use a single source catalog where the
        positions are defined in sky coordinates. If a linked star can
        be extracted from only one of the input images, it is returned
        as a plain `EPSFStar` instead of a `LinkedEPSFStar`.

        If a list of catalogs is input (or a single catalog with a
        single `~astropy.nddata.NDData` object), they are assumed to
        correspond to the list of `~astropy.nddata.NDData` objects
        input in ``data`` (i.e., a separate source catalog for each
        2D image). For this case, the center of each source can be
        defined either in pixel coordinates (in ``x`` and ``y`` columns)
        or sky coordinates (in a ``skycoord`` column containing a
        `~astropy.coordinates.SkyCoord` object). If both are specified,
        then the pixel coordinates will be used.

        Other names for the pixel coordinate columns are also
        recognized, so that the output tables of the star finders and
        of the PSF photometry classes can be input directly. If a
        catalog has no ``skycoord`` column, then the pixel coordinates
        are read from the first available pair of x and y columns. The
        allowed ``x`` column names, in priority order, are (same suffix
        for ``y``):
        <x_colnames>
        If a catalog has a ``skycoord`` column, then only the ``x`` and
        ``y`` columns are read as pixel coordinates, because the other
        pixel coordinate columns may be from a different image.

        If a single source catalog is input with multiple
        `~astropy.nddata.NDData` objects, then these sources will be
        extracted from every 2D image in the input ``data``. In this
        case, the sky coordinates for each source must be specified as
        a `~astropy.coordinates.SkyCoord` object contained in a column
        called ``skycoord``. Each `~astropy.nddata.NDData` object in the
        input ``data`` must also have a valid ``wcs`` attribute. Pixel
        coordinate columns will be ignored.

        Optionally, each catalog may also contain an ``id`` column
        representing the ID/name of stars. If this column is not
        present then the ``id_label`` of each extracted star is set to
        its table row number (starting at 1). The catalogs may also
        contain an optional ``flux`` column giving the flux of each
        star. If present, these values are used instead of estimating
        the flux from the cutout data. Any other columns present in the
        input ``catalogs`` will be ignored.

    size : int or array_like (int), optional
        The extraction box size along each axis. If ``size`` is a scalar
        then a square box of size ``size`` will be used. If ``size`` has
        two elements, they must be in ``(ny, nx)`` order. ``size`` must
        have odd values and be greater than or equal to 3 for both axes.

    Returns
    -------
    stars : `EPSFStars` instance
        An `EPSFStars` instance containing the extracted stars.

    Warns
    -----
    AstropyUserWarning
        If any star is not extracted, if a cutout has nonfinite weights
        or nonfinite data values, if all unmasked values in a cutout
        are zero, or if an input catalog is empty.
    """
    data = _normalize_data_input(data)
    catalogs = _normalize_catalog_input(catalogs)
    _validate_nddata_list(data)
    _validate_catalog_list(catalogs)
    _validate_coordinate_consistency(data, catalogs)
    size = as_pair('size', size, minimum=3, check_odd=True)

    if len(catalogs) == 1:  # may include linked stars
        stars_out, n_overlap_failed = _extract_linked_stars(
            data, catalogs[0], size)
    else:  # no linked stars
        stars_out, n_overlap_failed = _extract_unlinked_stars(
            data, catalogs, size)

    if n_overlap_failed > 0:
        msg = (f'{n_overlap_failed} star cutout(s) were not extracted '
               'because their cutout region extended beyond the '
               'input image.')
        warnings.warn(msg, AstropyUserWarning)

    return EPSFStars(stars_out)


def _extract_linked_stars(data, catalog, size):
    """
    Extract stars that may be linked across multiple images.

    Parameters
    ----------
    data : list of `~astropy.nddata.NDData`
        A list of `~astropy.nddata.NDData` objects containing
        the 2D images from which to extract the stars. If there is more
        than one image, each must have a valid ``wcs`` attribute.

    catalog : `~astropy.table.Table`
        A single catalog of sources to be extracted from the input
        ``data``. If there is more than one image, the center of
        each source must be defined in sky coordinates (in a
        ``skycoord`` column containing a `~astropy.coordinates.SkyCoord`
        object). For a single image, pixel coordinates (in a pair of
        the x and y columns recognized by `extract_stars`) are used if
        present.

    size : int or array_like (int)
        The extraction box size along each axis. If ``size`` is a scalar
        then a square box of size ``size`` will be used. If ``size`` has
        two elements, they must be in ``(ny, nx)`` order.

    Returns
    -------
    stars : list of `EPSFStar` or `LinkedEPSFStar` objects
        A list of `EPSFStar` and/or `LinkedEPSFStar` instances
        containing the extracted stars. Stars that are linked across
        multiple images will be represented as a single `LinkedEPSFStar`
        instance containing the corresponding `EPSFStar` instances from
        each image. Stars that could not be extracted from any image
        are omitted.

    n_overlap_failed : int
        The number of star cutouts, summed over the images, that failed
        extraction because their cutout region extended beyond the input
        image.
    """
    # Use pixel coords only for single image
    use_xy = len(data) == 1

    # Extract stars from each image
    results = [_extract_stars(img, catalog, size=size, use_xy=use_xy)
               for img in data]
    stars = [r[0] for r in results]
    n_overlap_failed = sum(r[1] for r in results)

    # Transpose to associate linked stars across images
    stars = list(map(list, zip(*stars, strict=True)))

    # Process each potential linked star group
    stars_out = []
    for star_group in stars:
        good_stars = [star for star in star_group if star is not None]

        if not good_stars:
            continue  # No valid stars in any image

        if len(good_stars) == 1:
            # Single star, not linked
            stars_out.append(good_stars[0])
        else:
            # Multiple stars - create linked star
            stars_out.append(LinkedEPSFStar(good_stars))

    return stars_out, n_overlap_failed


def _extract_unlinked_stars(data, catalogs, size):
    """
    Extract stars from individual catalogs (no linking).

    Parameters
    ----------
    data : list of `~astropy.nddata.NDData`
        A list of `~astropy.nddata.NDData` objects containing
        the 2D images from which to extract the stars.

    catalogs : list of `~astropy.table.Table`
        A list of catalogs of sources to be extracted from the
        input ``data``. Each catalog corresponds to the list of
        `~astropy.nddata.NDData` objects input in ``data`` (i.e., a
        separate source catalog for each 2D image). The center of each
        source can be defined either in pixel coordinates (in a pair
        of the x and y columns recognized by `extract_stars`) or sky
        coordinates (in a ``skycoord`` column containing a
        `~astropy.coordinates.SkyCoord` object).

    size : int or array_like (int)
        The extraction box size along each axis. If ``size`` is a scalar
        then a square box of size ``size`` will be used. If ``size`` has
        two elements, they must be in ``(ny, nx)`` order.

    Returns
    -------
    stars : list of `EPSFStar` objects
        A list of `EPSFStar` instances containing the extracted stars.
        Failed extractions are omitted.

    n_overlap_failed : int
        The number of stars that failed extraction because their cutout
        region extended beyond the input image.
    """
    stars_out = []
    n_overlap_failed_total = 0
    for img, cat in zip(data, catalogs, strict=True):
        extracted, n_overlap_failed = _extract_stars(
            img, cat, size=size, use_xy=True)
        stars_out.extend(extracted)
        n_overlap_failed_total += n_overlap_failed

    # Filter out None values
    return ([star for star in stars_out if star is not None],
            n_overlap_failed_total)


def _extract_stars(data, catalog, *, size=(11, 11), use_xy=True):
    """
    Extract cutout images from a single image centered on stars defined
    in the single input catalog.

    Parameters
    ----------
    data : `~astropy.nddata.NDData`
        A `~astropy.nddata.NDData` object containing the 2D image from
        which to extract the stars. If the input ``catalog`` contains
        only the sky coordinates (i.e., not the pixel coordinates) of
        the stars then the `~astropy.nddata.NDData` object must have a
        valid ``wcs`` attribute.

    catalog : `~astropy.table.Table`
        A single catalog of sources to be extracted from the
        input ``data``. The center of each source can be defined
        either in pixel coordinates (in a pair of the x and y columns
        recognized by `extract_stars`) or sky coordinates (in a
        ``skycoord`` column containing a `~astropy.coordinates.SkyCoord`
        object). If both are specified, then the value of the ``use_xy``
        keyword determines which coordinates will be used.

    size : int or array_like (int), optional
        The extraction box size along each axis. If ``size`` is a scalar
        then a square box of size ``size`` will be used. If ``size`` has
        two elements, they must be in ``(ny, nx)`` order. ``size`` must
        have odd values and be greater than or equal to 3 for both axes.

    use_xy : bool, optional
        Whether to use the pixel position columns when both pixel
        and sky coordinates are present in the input catalog table. If
        `False` then sky coordinates are used instead of pixel
        coordinates (e.g., for linked stars). The default is `True`.

    Returns
    -------
    stars : list of `EPSFStar` objects
        A list of `EPSFStar` instances containing the extracted stars.
        Failed extractions are represented as `None`.

    n_overlap_failed : int
        The number of stars that failed extraction because their cutout
        region extended beyond the input image.
    """
    colnames = catalog.colnames
    xy_colnames = _find_xy_colnames(catalog) if use_xy else None

    # Remove in 4.0, and validate the wcs in _validate_nddata_list
    # instead. An invalid wcs is ignored unless the star positions are
    # given in sky coordinates.
    wcs = ignore_invalid_wcs(data.wcs, required=xy_colnames is None)

    if xy_colnames is None:
        xcenters, ycenters = wcs.world_to_pixel(catalog['skycoord'])
    else:
        xcenters = _get_pixel_positions(catalog[xy_colnames[0]])
        ycenters = _get_pixel_positions(catalog[xy_colnames[1]])

    if 'id' in colnames:
        ids = catalog['id']
    else:
        ids = np.arange(len(catalog), dtype=int) + 1

    fluxes = catalog['flux'] if 'flux' in colnames else None

    # Prepare uncertainty handling - defer weight array creation
    # until we know which cutouts we need
    uncertainty_info = _prepare_uncertainty_info(data)
    data_mask = validate_mask(data.mask)

    stars = []
    n_nonfinite_weights = 0
    n_nonfinite_positions = 0
    n_nonfinite_fluxes = 0
    n_overlap_failed = 0
    flux_failures = []  # Collect flux estimation failures
    all_zero_stars = []  # Collect stars with all-zero data
    for i, (xcenter, ycenter) in enumerate(zip(xcenters, ycenters,
                                               strict=True)):
        if not (np.isfinite(xcenter) and np.isfinite(ycenter)):
            stars.append(None)
            n_nonfinite_positions += 1
            continue

        if (fluxes is not None and not np.isfinite(fluxes[i])):
            stars.append(None)
            n_nonfinite_fluxes += 1
            continue

        try:
            large_slc, _ = overlap_slices(data.data.shape, size,
                                          (ycenter, xcenter), mode='strict')
        except (PartialOverlapError, NoOverlapError):
            stars.append(None)
            n_overlap_failed += 1
            continue

        # Extract data cutout
        data_cutout = data.data[large_slc]

        # Create weights cutout only for this specific region
        weights_cutout, has_nonfinite = _create_weights_cutout(
            uncertainty_info, data_mask, large_slc)
        if has_nonfinite:
            n_nonfinite_weights += 1

        origin = (large_slc[1].start, large_slc[0].start)
        cutout_center = (xcenter - origin[0], ycenter - origin[1])
        flux = fluxes[i] if fluxes is not None else None

        try:
            # Suppress all-zero warning in EPSFStar (we emit our own
            # below). This mutates the process-global warning filters,
            # so it is safe only for this brief star-construction
            # window under single-threaded use.
            with warnings.catch_warnings():
                msg = 'All unmasked data values in star cutout are zero'
                warnings.filterwarnings('ignore', message=msg,
                                        category=AstropyUserWarning)
                star = EPSFStar(data_cutout, weights=weights_cutout,
                                cutout_center=cutout_center, origin=origin,
                                id_label=ids[i], flux=flux)

            # The WCS was validated above, so it is set directly to
            # avoid validating it again for every star.
            star.wcs_large = wcs
            stars.append(star)

            # Track stars with all-zero data
            if star._has_all_zero_data:
                all_zero_stars.append((xcenter, ycenter))
        except ValueError as exc:
            # Collect flux estimation failures and emit warnings later
            flux_failures.append((xcenter, ycenter, exc))
            stars.append(None)

    # Emit consolidated warning for nonfinite positions
    if n_nonfinite_positions > 0:
        msg = (f'{n_nonfinite_positions} star(s) were not extracted '
               'because their (x, y) positions were masked or not '
               'finite.')
        warnings.warn(msg, AstropyUserWarning)

    # Emit consolidated warning for nonfinite catalog fluxes
    if n_nonfinite_fluxes > 0:
        msg = (f'{n_nonfinite_fluxes} star(s) were not extracted '
               'because their catalog flux values were masked or not '
               'finite.')
        warnings.warn(msg, AstropyUserWarning)

    # Emit consolidated warning for nonfinite weights
    if n_nonfinite_weights > 0:
        msg = (f'{n_nonfinite_weights} star cutout(s) had '
               'nonfinite weight values which were set to zero. '
               'Please check the input uncertainty values in the '
               'NDData object.')
        warnings.warn(msg, AstropyUserWarning)

    # Emit individual flux estimation failure warnings. These may be a
    # consequence of having all nonfinite weights (data then becomes
    # completely masked), so we emit them after the nonfinite weights
    # warning.
    for xcenter, ycenter, exc in flux_failures:
        msg = (f'Failed to create EPSFStar for object at '
               f'({xcenter:.2f}, {ycenter:.2f}): {exc}')
        warnings.warn(msg, AstropyUserWarning)

    # Emit warnings for stars with all-zero data
    for xcenter, ycenter in all_zero_stars:
        msg = (f'Star at ({xcenter:.1f}, {ycenter:.1f}) has all '
               'unmasked data values equal to zero')
        warnings.warn(msg, AstropyUserWarning)

    return stars, n_overlap_failed


def _prepare_uncertainty_info(data):
    """
    Prepare uncertainty information for efficient weight computation.

    This function analyzes the input NDData's uncertainty and returns
    a dictionary with information needed to compute weights for cutout
    regions without creating the full weight array.

    Parameters
    ----------
    data : `~astropy.nddata.NDData`
        The NDData object containing the data and possibly uncertainty.

    Returns
    -------
    info : dict
        A dictionary with keys:

        - 'type' : str
          One of 'none', 'weights', or 'uncertainty'.

        - 'array' : `~numpy.ndarray` (only if type='weights' or
          type='uncertainty')
          The weight array (type='weights') or the standard
          deviation array (type='uncertainty') from the input data.
    """
    if data.uncertainty is None:
        return {'type': 'none'}

    if data.uncertainty.uncertainty_type == 'weights':
        return {
            'type': 'weights',
            'array': data.uncertainty.array,
        }

    # For other uncertainties, convert the full array to standard
    # deviation once so that cutouts only need to be sliced. An
    # uncertainty that cannot be converted (e.g., UnknownUncertainty,
    # which NDData creates for a plain array) is taken to be a standard
    # deviation.
    uncertainty = data.uncertainty
    with np.errstate(divide='ignore', invalid='ignore'):
        try:
            stddev_array = uncertainty.represent_as(StdDevUncertainty).array
        except (AttributeError, TypeError):
            stddev_array = uncertainty.array

    return {
        'type': 'uncertainty',
        'array': stddev_array,
    }


def _create_weights_cutout(uncertainty_info, data_mask, slices):
    """
    Create a weights cutout for a specific region.

    This avoids creating the full weights array when only a small cutout
    is needed, improving memory efficiency.

    Parameters
    ----------
    uncertainty_info : dict
        Dictionary containing uncertainty information.

    data_mask : `~numpy.ndarray` or None
        Mask array for the data.

    slices : tuple of slice
        Slices defining the cutout region.

    Returns
    -------
    weights_cutout : `~numpy.ndarray`
        The weights array for the cutout region.

    has_nonfinite : bool
        True if nonfinite weights were found and set to zero.
    """
    cutout_shape = (slices[0].stop - slices[0].start,
                    slices[1].stop - slices[1].start)

    if uncertainty_info['type'] == 'none':
        weights_cutout = np.ones(cutout_shape, dtype=float)
    elif uncertainty_info['type'] == 'weights':
        # Copy so that modifications below (e.g., masking) do not
        # propagate back to the user's input array
        weights_cutout = np.array(
            uncertainty_info['array'][slices], dtype=float)
    else:
        # Convert the standard deviation cutout to weights
        with np.errstate(divide='ignore', invalid='ignore'):
            weights_cutout = 1.0 / uncertainty_info['array'][slices]

    # Check for nonfinite weights and track if found
    has_nonfinite = not np.all(np.isfinite(weights_cutout))
    if has_nonfinite:
        # Set nonfinite weights to 0
        weights_cutout = np.where(np.isfinite(weights_cutout),
                                  weights_cutout, 0.0)

    # Apply mask if present
    if data_mask is not None:
        mask_cutout = data_mask[slices]
        weights_cutout[mask_cutout] = 0.0

    return weights_cutout, has_nonfinite
