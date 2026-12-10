# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for integrating over pixels.
"""

import abc
import sys
import warnings

import numpy as np

from photutils.utils.exceptions import PhotutilsDeprecationWarning

# The integration mode constants were deprecated in version 3.2. They
# are not in ``__all__`` so that the wildcard import in the subpackage
# does not warn. See ``__getattr__`` below.
__all__ = []


# The area integrators process the sector bounding boxes in chunks of
# about this many pixels.
_CHUNK_PIXELS = 2**16

# The area integrators process a sector bounding box with more than this
# many pixels alone.
_LARGE_BOX_PIXELS = 4096


class _PixelWeights:
    """
    The image pixels and weights that make up a set of sample values.

    Each sample value is a weighted sum of image pixels. Samples that
    share pixels are correlated, even if the noise of the pixels is
    not. This class expresses linear combinations of the samples as
    weighted sums of pixels, which gives the noise of such
    combinations for pixels with independent noise.

    Parameters
    ----------
    indices : 2D int `~numpy.ndarray`
        The flat indices into the image of the pixels of each sample,
        with one row per sample.

    weights : 2D `~numpy.ndarray`
        The weights of those pixels.

    Attributes
    ----------
    pixels : 1D int `~numpy.ndarray`
        The sorted flat indices of the pixels used by the samples.

    sum_of_squares : float
        The sum of the squared weights. It is the sum of the variances
        of the samples for pixels with unit variance.
    """

    def __init__(self, indices, weights):
        self.pixels, inverse = np.unique(indices, return_inverse=True)
        self._inverse = inverse.ravel()
        self._weights = weights
        self.sum_of_squares = np.sum(weights**2)

    def project(self, design):
        """
        Express linear combinations of the samples as weighted sums of
        pixels.

        Parameters
        ----------
        design : 2D `~numpy.ndarray`
            The coefficients of the linear combinations, with one row
            per sample and one column per combination.

        Returns
        -------
        result : 2D `~numpy.ndarray`
            The weight of each pixel in each combination, with one row
            per pixel in ``pixels`` and one column per combination.
        """
        n_pixels = len(self.pixels)
        result = np.empty((n_pixels, design.shape[1]))
        for k in range(design.shape[1]):
            pixel_terms = self._weights * design[:, k:k + 1]
            result[:, k] = np.bincount(self._inverse,
                                       weights=pixel_terms.ravel(),
                                       minlength=n_pixels)
        return result


class _Integrator(abc.ABC):
    """
    Base class that supports different kinds of pixel integration
    methods.

    Parameters
    ----------
    image : 2D `~numpy.ndarray` or `~numpy.ma.MaskedArray`
        The image array. Masked pixels are not used.

    geometry : `~photutils.isophote.EllipseGeometry` instance
        Object that encapsulates geometry information about current
        ellipse.

    angles : list
        Output list containing the angle values along the elliptical
        path.

    radii : list
        Output list containing the radius values along the elliptical
        path.

    intensities : list
        Output list containing the extracted intensity values along the
        elliptical path.
    """

    def __init__(self, image, geometry, angles, radii, intensities):
        self._image = image
        self._geometry = geometry

        # Split a masked image into its data and mask arrays once,
        # because indexing a MaskedArray pixel by pixel is slow. The
        # mask is None if no pixels can be masked.
        self._data = np.ma.getdata(image)
        mask = np.ma.getmask(image)
        self._mask = None if mask is np.ma.nomask else mask

        self._angles = angles
        self._radii = radii
        self._intensities = intensities

    @abc.abstractmethod
    def integrate(self, radius, phi):
        """
        Sample the image at one point and append the polar angle,
        radius, and sampled value to the three lists.

        Nothing is appended if the point cannot be sampled.

        Subclasses should implement the actual integration method.

        Parameters
        ----------
        radius : float
            The length of the radius vector in pixels.

        phi : float
            The polar angle (radians) of the radius vector.
        """

    def _store_results(self, phi, radius, sample):
        self._angles.append(phi)
        self._radii.append(radius)
        self._intensities.append(sample)

    @abc.abstractmethod
    def get_sector_area(self):
        """
        Return the area of elliptical sectors where the integration
        takes place.

        This area is defined and managed by the actual integrator
        subclass. Depending on the integrator, the area may be a
        fixed constant, or may change along the elliptical path, so
        it's up to the caller to use this information in a correct way.

        Returns
        -------
        result : float
            The sector area.
        """

    @abc.abstractmethod
    def is_area(self):
        """
        Return the type of the integrator.

        An area integrator gets its value from operating over a (generally
        variable) number of pixels that define a finite area that lies
        around the elliptical path, at a certain point on the image defined
        by a polar angle and radius values. A pixel integrator, by contrast,
        integrates over a fixed and normally small area related to a single
        pixel on the image. An example is the bilinear integrator, which
        interpolates over a small, fixed, 2x2-pixel area. This method
        checks if the integrator is of the first type or not.

        Returns
        -------
        result : bool
            True if this is an area integrator, False otherwise.
        """


class _PixelIntegrator(_Integrator):
    """
    Base class for the integrators that sample single pixel positions.

    The path along the ellipse is sampled at once by the
    ``integrate_path`` method. The ``integrate`` method samples a single
    point.
    """

    def integrate(self, radius, phi):
        angles, radii, values = self.integrate_path(np.array([radius]),
                                                    np.array([phi]))
        if len(values) > 0:
            self._store_results(angles[0], radii[0], values[0])

    @abc.abstractmethod
    def integrate_path(self, radii, phis):
        """
        Sample the image at the input polar coordinates.

        Points outside of the image, or whose sample includes masked or
        nonfinite pixels, are skipped. The bilinear integrator also
        skips points in the outer half-pixel border of the image, where
        the 2x2 block of pixels needed for the interpolation is not
        complete.

        Parameters
        ----------
        radii : 1D `~numpy.ndarray`
            The polar radii (pixels).

        phis : 1D `~numpy.ndarray`
            The polar angles (radians).

        Returns
        -------
        angles, radii, values : 1D `~numpy.ndarray`
            The polar angles, polar radii, and sampled values of the
            valid points.
        """

    @abc.abstractmethod
    def pixel_weights(self, radii, phis):
        """
        Return the image pixels and weights that make up the samples
        at the input polar coordinates.

        Parameters
        ----------
        radii : 1D `~numpy.ndarray`
            The polar radii (pixels) of valid sample points.

        phis : 1D `~numpy.ndarray`
            The polar angles (radians) of valid sample points.

        Returns
        -------
        result : `_PixelWeights`
            The pixels and weights of the samples.
        """

    def _image_coordinates(self, radii, phis):
        angle = phis + self._geometry._orientation_rad
        return (radii * np.cos(angle) + self._geometry.x_center,
                radii * np.sin(angle) + self._geometry.y_center)

    def is_area(self):
        return False


class _NearestNeighborIntegrator(_PixelIntegrator):
    def integrate_path(self, radii, phis):
        ny, nx = self._data.shape

        # Get image coordinates of the (radius, phi) points. Pixel
        # centers are at integer coordinates, so the nearest pixel is
        # found by rounding.
        angle = phis + self._geometry._orientation_rad
        x = np.floor(radii * np.cos(angle) + self._geometry.x_center + 0.5)
        y = np.floor(radii * np.sin(angle) + self._geometry.y_center + 0.5)

        # Ignore data points outside image boundaries. The floating
        # point coordinates are checked before they are converted to
        # integers because nonfinite and very large coordinates do not
        # have a defined integer value.
        good = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
        i = x[good].astype(int)
        j = y[good].astype(int)
        radii = radii[good]
        phis = phis[good]

        # Skip masked and nonfinite pixels.
        values = self._data[j, i]
        good = np.isfinite(values)
        if self._mask is not None:
            good &= ~self._mask[j, i]

        return phis[good], radii[good], values[good]

    def pixel_weights(self, radii, phis):
        x, y = self._image_coordinates(radii, phis)
        i = np.floor(x + 0.5).astype(int)
        j = np.floor(y + 0.5).astype(int)
        indices = (j * self._data.shape[1] + i)[:, np.newaxis]
        return _PixelWeights(indices, np.ones(indices.shape))

    def get_sector_area(self):
        return 1.0


class _BiLinearIntegrator(_PixelIntegrator):
    def integrate_path(self, radii, phis):
        index, values = self._interpolate(radii, phis)
        return phis[index], radii[index], values

    def _interpolate(self, radii, phis):
        """
        Interpolate the image at the input polar coordinates.

        Parameters
        ----------
        radii : 1D `~numpy.ndarray`
            The polar radii (pixels).

        phis : 1D `~numpy.ndarray`
            The polar angles (radians).

        Returns
        -------
        index : 1D `~numpy.ndarray`
            The indices of the input points that could be sampled.

        values : 1D `~numpy.ndarray`
            The interpolated values at those points.
        """
        ny, nx = self._data.shape

        # Get image coordinates of the (radius, phi) points.
        angle = phis + self._geometry._orientation_rad
        x = radii * np.cos(angle) + self._geometry.x_center
        y = radii * np.sin(angle) + self._geometry.y_center

        # Use floor so that points before the first pixel center are
        # skipped instead of extrapolated.
        x_floor = np.floor(x)
        y_floor = np.floor(y)

        # Ignore data points outside image boundaries. The floating
        # point coordinates are checked before they are converted to
        # integers because nonfinite and very large coordinates do not
        # have a defined integer value.
        good = ((x_floor >= 0) & (x_floor < nx - 1)
                & (y_floor >= 0) & (y_floor < ny - 1))
        index = np.flatnonzero(good)
        i = x_floor[good].astype(int)
        j = y_floor[good].astype(int)
        fx = x[good] - i
        fy = y[good] - j

        # Nonfinite pixels can give invalid operations (e.g., inf - inf).
        # The resulting nonfinite samples are skipped below.
        qx = 1.0 - fx
        qy = 1.0 - fy
        data = self._data
        with np.errstate(invalid='ignore'):
            values = (data[j, i] * qx * qy
                      + data[j + 1, i] * qx * fy
                      + data[j, i + 1] * fx * qy
                      + data[j + 1, i + 1] * fy * fx)

        # Skip samples that include masked or nonfinite pixels.
        good = np.isfinite(values)
        if self._mask is not None:
            mask = self._mask
            good &= ~(mask[j, i] | mask[j + 1, i] | mask[j, i + 1]
                      | mask[j + 1, i + 1])

        return index[good], values[good]

    def pixel_weights(self, radii, phis):
        x, y = self._image_coordinates(radii, phis)
        i = np.floor(x).astype(int)
        j = np.floor(y).astype(int)
        fx = x - i
        fy = y - j
        qx = 1.0 - fx
        qy = 1.0 - fy

        # The pixels are in the order of the terms of the interpolation
        # in the _interpolate method.
        nx = self._data.shape[1]
        first = j * nx + i
        indices = np.column_stack([first, first + nx, first + 1,
                                   first + nx + 1])
        weights = np.column_stack([qx * qy, qx * fy, fx * qy, fy * fx])
        return _PixelWeights(indices, weights)

    def get_sector_area(self):
        return 2.0


class _AreaIntegrator(_Integrator):
    def __init__(self, image, geometry, angles, radii, intensities):
        super().__init__(image, geometry, angles, radii, intensities)

        # Build auxiliary bilinear integrator to be used when
        # sector areas contain a too small number of valid pixels.
        self._bilinear_integrator = _INTEGRATORS['bilinear'](image, geometry,
                                                             angles, radii,
                                                             intensities)

    def integrate(self, radius, phi):
        angles, radii, values, sector_areas = self.integrate_sectors(
            radius, phi, phi)
        self._sector_area = sector_areas[0]
        for angle, radius_, value in zip(angles, radii, values, strict=True):
            self._store_results(angle, radius_, value)

    def integrate_sectors(self, radius, phi, phi_end):
        """
        Sample the image in consecutive elliptical sectors along the
        elliptical path.

        The first sector is centered at the polar angle ``phi``. Each
        following sector starts where the previous one ends, and the
        walk stops when the center of the next sector would be past
        ``phi_end``. The angular width of each sector is set from
        the previous one so that the sectors have roughly constant
        area. The geometry is left with the attributes of the last
        sector.

        The sectors are first laid out along the path, and then the
        pixels of all of the sectors are selected at once, because
        selecting them sector by sector is slow.

        A sector that lies partially or totally outside of the image
        is not sampled. A sector with 6 or fewer valid pixels is
        sampled with bilinear interpolation at its center instead.

        Parameters
        ----------
        radius : float
            The polar radius (pixels) of the center of the first sector.

        phi : float
            The polar angle (radians) of the center of the first sector.

        phi_end : float
            The largest polar angle (radians) of a sector center.

        Returns
        -------
        angles, radii, values : 1D `~numpy.ndarray`
            The polar angles, polar radii, and sampled values of the
            sector centers that could be sampled.

        sector_areas : 1D `~numpy.ndarray`
            The areas of all of the sectors, including those that could
            not be sampled.
        """
        geometry = self._geometry
        ny, nx = self._data.shape

        # Walk along the path. The center and area of every sector are
        # kept. The index, bounding box, and polar angle limits are kept
        # only for the sectors inside the image.
        phis = []
        radii = []
        sector_areas = []
        boxes = []
        while phi <= phi_end:
            vertex_x, vertex_y = geometry._initialize_sector_geometry(phi)
            phi1, phi2 = geometry._polar_angle_sector_limits()
            phis.append(phi)
            radii.append(radius)
            sector_areas.append(geometry.sector_area)

            # Define the rectangular image area that encloses the
            # sector. We have to account for rounding of pixel indices.
            i1 = int(min(vertex_x)) - 1
            j1 = int(min(vertex_y)) - 1
            i2 = int(max(vertex_x)) + 1
            j2 = int(max(vertex_y)) + 1
            if i1 >= 0 and j1 >= 0 and i2 < nx - 1 and j2 < ny - 1:
                boxes.append((len(phis) - 1, i1, j1, i2, j2, phi1, phi2))

            phi_step = geometry._sector_angular_width / 2.0 + phi2 - phi
            phi += min(phi_step, 0.5)
            radius = geometry.radius(phi)

        phis = np.array(phis)
        radii = np.array(radii)
        sector_areas = np.array(sector_areas)
        sampled = np.zeros(phis.shape, dtype=bool)
        sample_values = np.zeros(phis.shape)

        if boxes:
            columns = [np.array(column) for column in zip(*boxes,
                                                          strict=True)]
            _, i1, j1, i2, j2, _, _ = columns

            # A large box is processed alone, because its pixel
            # offsets can be broadcast to the box shape, which is
            # faster. The other boxes are processed in chunks of about
            # _CHUNK_PIXELS pixels, because the pixel arrays of all of
            # the boxes of a large ellipse use too much memory.
            sizes = (i2 - i1) * (j2 - j1)
            large = sizes > _LARGE_BOX_PIXELS
            small = np.flatnonzero(~large)
            chunk = np.cumsum(sizes[small]) // _CHUNK_PIXELS
            parts = np.split(small, np.flatnonzero(np.diff(chunk)) + 1)
            parts.extend(np.array([box]) for box in np.flatnonzero(large))
            for part in parts:
                if part.size == 0:
                    continue
                sampled_index, values = self._sample_boxes(
                    *(column[part] for column in columns), phis, radii)
                sample_values[sampled_index] = values
                sampled[sampled_index] = True

        return (phis[sampled], radii[sampled], sample_values[sampled],
                sector_areas)

    def _sample_boxes(self, index, i1, j1, i2, j2, phi1, phi2, phis,
                      radii):
        """
        Sample the sectors whose bounding boxes are inside the image.

        Parameters
        ----------
        index : 1D `~numpy.ndarray`
            The indices of the sectors in ``phis`` and ``radii``.

        i1, j1, i2, j2 : 1D `~numpy.ndarray`
            The pixel limits of the sector bounding boxes. The upper
            limits are exclusive.

        phi1, phi2 : 1D `~numpy.ndarray`
            The polar angle limits (radians) of the sectors.

        phis, radii : 1D `~numpy.ndarray`
            The polar angles and radii of the centers of all of the
            sectors.

        Returns
        -------
        sampled_index : 1D `~numpy.ndarray`
            The indices of the sectors that could be sampled.

        values : 1D `~numpy.ndarray`
            The sample values of those sectors.
        """
        geometry = self._geometry

        if index.size == 1:
            # The pixel coordinates of a single box are broadcast to
            # the box shape.
            box = 0
            x = np.arange(i1[0], i2[0])
            y = np.arange(j1[0], j2[0])[:, np.newaxis]
        else:
            # The pixel coordinates of all of the boxes, box by box and
            # in row-major order within each box.
            widths = i2 - i1
            sizes = widths * (j2 - j1)
            box = np.repeat(np.arange(index.size), sizes)
            offset = np.arange(sizes.sum()) - np.repeat(np.cumsum(sizes)
                                                        - sizes, sizes)
            row, col = np.divmod(offset, widths[box])
            x = i1[box] + col
            y = j1[box] + row

        # Find the pixels whose polar coordinates put them inside
        # their elliptical sector, i.e., inside the angular limits and
        # between the bounding ellipses.
        dx = x - geometry.x_center
        dy = y - geometry.y_center
        rp = np.hypot(dx, dy)
        phip = np.mod(np.arctan2(dy, dx) - geometry._orientation_rad,
                      2.0 * np.pi)
        sma1, sma2 = geometry._bounding_ellipses()
        eps_ = 1.0 - geometry.ellipticity
        aux = eps_ / np.sqrt((eps_ * np.cos(phip))**2 + np.sin(phip)**2)
        # A sector can extend past a polar angle of 2 pi, so the pixel
        # angles are measured from the start of the sector.
        dphi = np.mod(phip - phi1[box], 2.0 * np.pi)
        inside = ((dphi < (phi2 - phi1)[box])
                  & (rp < sma2 * aux) & (rp >= sma1 * aux))
        if index.size == 1:
            pixels = (slice(j1[0], j2[0]), slice(i1[0], i2[0]))
            values = self._data[pixels][inside]
            masked = (None if self._mask is None
                      else self._mask[pixels][inside])
        else:
            pixels = (y[inside], x[inside])
            values = self._data[pixels]
            masked = None if self._mask is None else self._mask[pixels]

        # Skip masked and nonfinite pixels.
        good = np.isfinite(values)
        if masked is not None:
            good &= ~masked
        values = values[good]
        if index.size == 1:
            counts = np.array([values.size])
        else:
            counts = np.bincount(box[inside][good], minlength=index.size)

        # Sectors with more than 6 pixels get the sample value of their
        # pixels. The pixels of each sector are contiguous.
        is_area = counts > 6
        if not is_area.all():
            values = values[np.repeat(is_area, counts)]
        area_values = self.compute_sample_values(values, counts[is_area])
        if is_area.all():
            return index, area_values

        # If 6 or fewer pixels were sampled, get the bilinear
        # interpolated value at the sector center instead.
        fallback = index[~is_area]
        good, fallback_values = self._bilinear_integrator._interpolate(
            radii[fallback], phis[fallback])

        return (np.concatenate((index[is_area], fallback[good])),
                np.concatenate((area_values, fallback_values)))

    def get_sector_area(self):
        return self._sector_area

    def is_area(self):
        return True

    @abc.abstractmethod
    def compute_sample_values(self, values, counts):
        """
        Compute the sample values of sectors from the values of the
        pixels inside them.

        Parameters
        ----------
        values : 1D `~numpy.ndarray`
            The pixel values. The values of each sector are contiguous
            and in row-major order, and the sectors follow each other.

        counts : 1D `~numpy.ndarray`
            The number of pixel values of each sector.

        Returns
        -------
        result : 1D `~numpy.ndarray`
            The sample value of each sector.
        """


class _MeanIntegrator(_AreaIntegrator):
    def compute_sample_values(self, values, counts):
        # The mean of each sector is computed separately, because a
        # batched sum (e.g., np.add.reduceat) adds the values in a
        # different order and can differ in the last bit.
        ends = np.cumsum(counts)
        return np.array([values[end - count:end].mean(dtype=float)
                         for end, count in zip(ends.tolist(),
                                               counts.tolist(),
                                               strict=True)])


class _MedianIntegrator(_AreaIntegrator):
    def compute_sample_values(self, values, counts):
        if counts.size == 0:
            return np.zeros(0)

        # A single sector, typically a large one, is faster with a
        # partition than with a sort.
        if counts.size == 1:
            return np.array([np.median(values)])

        # Put the values of each sector in its own row of a 2D array,
        # padded at the end with the largest value, and sort the rows.
        # This is much faster than sorting by sector and value.
        starts = np.cumsum(counts) - counts
        sector = np.repeat(np.arange(counts.size), counts)
        column = np.arange(values.size) - starts[sector]
        rows = np.full((counts.size, counts.max()), values.max(),
                       dtype=values.dtype)
        rows[sector, column] = values
        rows.sort(axis=1)

        # As in the STSDAS ellipse task, the median of an even number
        # of values is the average of the two middle values. The median
        # of an odd number of values is the middle value, so it cannot
        # overflow. As in np.median, the median of integer values is a
        # float64 value.
        sector = np.arange(counts.size)
        lower = rows[sector, (counts - 1) // 2]
        upper = rows[sector, counts // 2]
        dtype = (values.dtype if np.issubdtype(values.dtype, np.inexact)
                 else np.float64)
        result = lower.astype(dtype, copy=False)
        even = counts % 2 == 0
        result[even] = np.mean((lower[even], upper[even]), axis=0)
        return result


# Specific integrator subclasses can be instantiated from here.
_INTEGRATORS = {
    'nearest_neighbor': _NearestNeighborIntegrator,
    'bilinear': _BiLinearIntegrator,
    'mean': _MeanIntegrator,
    'median': _MedianIntegrator,
}

# The deprecated public constants and the strings or objects that
# replace them.
_DEPRECATED_CONSTANTS = {
    'BILINEAR': 'bilinear',
    'NEAREST_NEIGHBOR': 'nearest_neighbor',
    'MEAN': 'mean',
    'MEDIAN': 'median',
    'INTEGRATORS': _INTEGRATORS,
}


def _get_deprecated_constant(name, module_name, *, warn=True):
    """
    Return a deprecated module-level constant and warn.

    This function must be called directly from a module ``__getattr__``
    so that the warning points to the line that used the constant.

    Parameters
    ----------
    name : str
        The name of the constant.

    module_name : str
        The name of the module that was searched, used in the error
        message.

    warn : bool, optional
        Whether to issue the deprecation warning.

    Returns
    -------
    value : str or dict
        The value of the constant.

    Raises
    ------
    AttributeError
        If ``name`` is not a deprecated constant.
    """
    if name not in _DEPRECATED_CONSTANTS:
        msg = f'module {module_name!r} has no attribute {name!r}'
        raise AttributeError(msg)

    value = _DEPRECATED_CONSTANTS[name]
    if not warn:
        return value

    if name == 'INTEGRATORS':
        advice = ('Pass the integration mode as a string, such as '
                  "'bilinear', 'nearest_neighbor', 'mean', or 'median'.")
    else:
        advice = f'Use the string {value!r} instead.'
    msg = (f'{name} was deprecated in version 3.2 and will be removed in '
           f'version 4.0. {advice}')
    warnings.warn(msg, PhotutilsDeprecationWarning, stacklevel=3)
    return value


def _is_fromlist_probe():
    """
    Return whether the module ``__getattr__`` that calls this function
    was called by the probe of the import system for a ``from package
    import name`` statement.

    For a package, the import system checks the name with `hasattr`
    in ``importlib._bootstrap._handle_fromlist`` before it reads the
    attribute. This check relies on that CPython implementation
    detail. If it does not detect the probe, a deprecated name warns
    twice instead of once.

    Returns
    -------
    result : bool
        Whether the caller of the module ``__getattr__`` is the import
        system probe.
    """
    # Frame 1 is the module __getattr__ and frame 2 is its caller.
    get_frame = getattr(sys, '_getframe', None)
    if get_frame is None:
        return False
    try:
        code = get_frame(2).f_code
    except ValueError:  # the call stack is not deep enough
        return False
    return (code.co_name == '_handle_fromlist'
            and 'importlib' in code.co_filename)


def __getattr__(name):
    return _get_deprecated_constant(name, __name__)
