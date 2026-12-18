# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Private tools for making random source positions.
"""

import astropy.units as u
import numpy as np
from astropy.modeling import Model
from astropy.utils.masked import Masked
from scipy.spatial import cKDTree

from photutils.utils._coords import apply_separation
from photutils.utils._validation import validate_plain_array


def make_density_image(density, shape):
    """
    Make an image of the relative source density.

    Parameters
    ----------
    density : 2D `~numpy.ndarray`, 2D `~astropy.modeling.Model`, or callable
        The relative density as an image, or as a function of the (x, y)
        pixel position that is evaluated at the pixel centers.

    shape : 2-tuple of int
        The (ny, nx) shape of the image.

    Returns
    -------
    density : 2D `~numpy.ndarray`
        The relative density in each pixel, as a float array with a
        maximum of 1. The units of the input density are dropped.

    Raises
    ------
    TypeError
        If ``density`` is not an array, a model, or a function, or if
        its values are masked or are not real numbers.

    ValueError
        If ``density`` is a model that is not two-dimensional, if its
        values do not have the input shape, or if any of them are
        negative or nonfinite.
    """
    if callable(density):
        if (isinstance(density, Model)
                and (density.n_inputs != 2 or density.n_outputs != 1)):
            msg = 'density must be a 2D model'
            raise ValueError(msg)
        # A negative power of an integer array raises an error, and a
        # large power can overflow
        yy, xx = np.mgrid[:shape[0], :shape[1]].astype(float)
        density = density(xx, yy)
    elif not isinstance(density, (np.ndarray, Masked)):
        msg = ('density must be a 2D array, a 2D astropy model, or a function '
               f'of x and y, got {density!r}')
        raise TypeError(msg)

    if isinstance(density, (np.ma.MaskedArray, Masked)):
        msg = 'density must not be a masked array'
        raise TypeError(msg)
    if isinstance(density, u.Quantity):
        # Only the relative values are used
        density = density.value
    density = validate_plain_array(density, 'density')
    if density.shape != tuple(shape):
        shape = tuple(int(size) for size in shape)
        msg = (f'density must have the same shape as the image, {shape}, '
               f'got {density.shape}')
        raise ValueError(msg)
    if not np.all(np.isfinite(density)) or np.any(density < 0):
        msg = 'density must not contain negative or nonfinite values'
        raise ValueError(msg)

    # Scale the maximum to 1 so that the sum cannot overflow
    density = density.astype(float)
    maximum = np.max(density)
    if maximum > 0:
        density /= maximum
    return density


def draw_density_xycoords(size, cumulative, rng):
    """
    Draw random (x, y) coordinates that follow a density image.

    Parameters
    ----------
    size : int
        The number of coordinates to draw.

    cumulative : 2D `~numpy.ndarray`
        The cumulative sum of the density image in C order.

    rng : `numpy.random.Generator`
        The random number generator.

    Returns
    -------
    xycoords : `~numpy.ndarray`
        The (x, y) coordinates with shape ``(size, 2)``. They are
        uniformly distributed within each pixel.
    """
    cdf = cumulative.ravel()
    # With side='right', pixels with zero density are never chosen
    index = np.searchsorted(cdf, rng.random(size) * cdf[-1], side='right')
    # The largest random values can be rounded up to the total. The last
    # pixel with a positive density is used for them.
    index = np.minimum(index, np.searchsorted(cdf, cdf[-1]))
    yx = np.column_stack(np.unravel_index(index, cumulative.shape))
    return (yx + rng.uniform(-0.5, 0.5, (size, 2)))[:, ::-1]


def draw_separated_xycoords(size, draw, min_separation):
    """
    Draw random (x, y) coordinates that are at least a minimum
    separation apart.

    Candidates are drawn in batches. Each candidate that is far enough
    from all the coordinates kept so far is kept, until ``size``
    coordinates are kept.

    Parameters
    ----------
    size : int
        The number of coordinates to draw.

    draw : callable
        A function that takes a number of coordinates and returns that
        many random (x, y) coordinates.

    min_separation : float
        The minimum separation in pixels between coordinates.

    Returns
    -------
    xycoords : `~numpy.ndarray`
        The (x, y) coordinates with shape ``(size, 2)``.

    Raises
    ------
    ValueError
        If ``size`` coordinates cannot be placed after many candidates.
    """
    xycoords = apply_separation(draw(10 * size), min_separation,
                                max_coords=size)

    # The later batches have a minimum size so that a few coordinates
    # that fit only in a small area are found
    batch_size = max(10 * size, 1000)
    for n_batches_left in range(99, -1, -1):
        if len(xycoords) == size:
            break
        candidates = draw(batch_size)
        distance, _ = cKDTree(xycoords).query(
            candidates, distance_upper_bound=2 * min_separation)
        candidates = candidates[distance > min_separation]
        n_added = 0
        if len(candidates) > 0:
            candidates = apply_separation(candidates, min_separation,
                                          max_coords=size - len(xycoords))
            n_added = len(candidates)
            xycoords = np.concatenate((xycoords, candidates))

        # The batches add fewer and fewer coordinates as the space
        # fills up, so stop if the batches left cannot add enough
        if max(n_added, 1) * n_batches_left < size - len(xycoords):
            break

    if len(xycoords) < size:
        msg = (f'Unable to place {size} sources with a min_separation of '
               f'{min_separation} pixels. Only {len(xycoords)} could be '
               'placed. Use a smaller min_separation or fewer sources.')
        raise ValueError(msg)

    return xycoords


def make_random_xycoords(size, x_range, y_range, *, min_separation=0.0,
                         density=None, rng=None):
    """
    Make random (x, y) coordinates.

    Parameters
    ----------
    size : int
        The number of coordinates to generate.

    x_range : tuple
        The range of x values (min, max).

    y_range : tuple
        The range of y values (min, max).

    min_separation : float, optional
        The minimum separation in pixels between coordinates.

    density : 2D `~numpy.ndarray` or `None`, optional
        The relative density of the coordinates in each pixel of the
        image, as returned by `make_density_image`. Only the pixels
        whose centers are within ``x_range`` and ``y_range`` are used.
        If `None`, the coordinates are uniformly distributed within the
        ranges.

    rng : `None`, int, or `numpy.random.Generator`, optional
        The random number generator, or the seed used to create one.
        An int (e.g., ``rng=0``) seeds a new `numpy.random.Generator`,
        so the same int always gives the same results. If `None`,
        the generator is seeded with fresh entropy from the
        operating system, so the results differ every time. A
        `numpy.random.Generator` is used as is, so repeated calls
        continue its random stream. Any other input accepted by
        `numpy.random.default_rng` (e.g., a sequence of ints or a
        `numpy.random.SeedSequence`) is also allowed.

    Returns
    -------
    xycoords : `~numpy.ndarray`
        The (x, y) random coordinates with shape ``(size, 2)``.

    Raises
    ------
    ValueError
        If a range minimum is not smaller than its maximum, if
        ``density`` is zero everywhere within the ranges, or if the
        coordinates cannot be placed with the given ``min_separation``.
    """
    if size == 0:
        return np.empty((0, 2))

    if x_range[0] >= x_range[1] or y_range[0] >= y_range[1]:
        msg = 'x_range and y_range must be (min, max) with min < max.'
        raise ValueError(msg)

    rng = np.random.default_rng(rng)
    if density is None:
        def draw(n_coords):
            xc = rng.uniform(x_range[0], x_range[1], n_coords)
            yc = rng.uniform(y_range[0], y_range[1], n_coords)
            return np.column_stack((xc, yc))
    else:
        x_min, x_max, y_min, y_max = np.ceil((*x_range, *y_range)).astype(int)
        cumulative = density[y_min:y_max, x_min:x_max]
        cumulative = np.cumsum(cumulative).reshape(cumulative.shape)
        if cumulative[-1, -1] == 0:
            msg = 'density is zero everywhere that sources can be placed'
            raise ValueError(msg)

        def draw(n_coords):
            xycoords = draw_density_xycoords(n_coords, cumulative, rng)
            xycoords += (x_min, y_min)
            return xycoords

    if min_separation > 0:
        return draw_separated_xycoords(size, draw, min_separation)
    return draw(size)
