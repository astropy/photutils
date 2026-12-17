# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for interpolating data.
"""

import numpy as np
from scipy.spatial import cKDTree

from photutils.utils._deprecation import (deprecated_getattr,
                                          deprecated_positional_kwargs,
                                          deprecated_renamed_argument)
from photutils.utils._repr import make_repr, make_str
from photutils.utils._validation import validate_int

__all__ = ['ShepardIDWInterpolator']

# Remove in 4.0
_DEPRECATED_ATTRIBUTES = {
    'ncoords': 'n_coords',
}


class ShepardIDWInterpolator:
    """
    Class to perform Inverse Distance Weighted (IDW) interpolation.

    This interpolator uses a modified version of `Shepard's method
    <https://en.wikipedia.org/wiki/Inverse_distance_weighting>`_ (see
    the Notes section for details).

    Parameters
    ----------
    coordinates : float, 1D array_like, or NxM array_like
        Coordinates of the known data points. In general, it is expected
        that these coordinates are in a form of an NxM-like array where
        N is the number of points and M is the dimension of the
        coordinate space. When M=1 (1D space), then the
        ``coordinates`` parameter may be entered as a 1D array or, if
        only one data point is available, ``coordinates`` can be a
        scalar number representing the 1D coordinate of the data point.

        .. note::
            If the dimensionality of ``coordinates`` is larger than 2,
            e.g., if it is of the form N1 x N2 x N3 x ... x Nn x M, then
            it will be flattened to form an array of size NxM where N =
            N1 * N2 * ... * Nn.

    values : float or 1D array_like
        Values of the data points corresponding to each coordinate
        provided in ``coordinates``. In general a 1D array is expected.
        When a single data point is available, then ``values`` can be a
        scalar number.

        .. note::
            If the dimensionality of ``values`` is larger than 1 then it
            will be flattened.

    weights : float or 1D array_like, optional
        Weights to be associated with each data value. These
        nonnegative weights, if provided, are multiplied by the inverse
        distance weights. When ``weights`` is `None`
        (default), then only inverse distance weights will be used. When
        provided, this input parameter must have the same form as
        ``values``.

    leafsize : int, optional
        The number of points at which the k-d tree algorithm switches
        over to brute-force. ``leafsize`` must be positive. See
        `scipy.spatial.cKDTree` for further information.

    Attributes
    ----------
    coordinates : NxM `~numpy.ndarray`
        The coordinates of the known data points, where N is the number
        of points and M is the dimension of the coordinate space.

    ncoords : int
        .. deprecated:: 3.1
            Use ``n_coords`` instead.

    n_coords : int
        The number of known data points.

    coords_ndim : int
        The dimension of the coordinate space.

    values : 1D `~numpy.ndarray`
        The values of the known data points.

    weights : 1D `~numpy.ndarray` or `None`
        The weights associated with each data value, or `None` if no
        weights were input.

    kdtree : `scipy.spatial.cKDTree`
        The k-d tree built from the input ``coordinates``.

    Notes
    -----
    This interpolator uses a slightly modified version of `Shepard's
    method <https://en.wikipedia.org/wiki/Inverse_distance_weighting>`_.
    The essential difference is the introduction of a "regularization"
    parameter (``regularization``) that is used when computing the
    inverse distance weights:

    .. math::

        w_i = 1 / (d(x, x_i)^{power} + r)

    where :math:`r` is the ``regularization`` parameter.

    By supplying a positive regularization parameter one can avoid
    singularities at the locations of the data points as well as control
    the "smoothness" of the interpolation (e.g., make the weights of the
    neighbors less varied). The "smoothness" of interpolation can also
    be controlled by the power parameter (``power``).

    Examples
    --------
    This class can be instantiated using the following syntax::

        >>> from photutils.utils import ShepardIDWInterpolator as idw

    Example of interpolating 1D data::

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> x = rng.random(100)  # 100 random values
        >>> y = np.sin(x)
        >>> f = idw(x, y)
        >>> float(f(0.4))
        0.38937843420912366
        >>> float(np.sin(0.4))
        0.3894183423086505

        >>> xi = rng.random(4)  # 4 random values
        >>> xi
        array([0.47998792, 0.23237292, 0.80188058, 0.92353016])
        >>> f(xi)
        array([0.46577097, 0.22837422, 0.71856662, 0.80125391])
        >>> np.sin(xi)
        array([0.46176846, 0.23028731, 0.71866503, 0.7977353 ])

    NOTE: In the last example, ``xi`` may be a ``Nx1`` array instead of
    a 1D vector.

    Example of interpolating 2D data::

        >>> rng = np.random.default_rng(0)
        >>> pos = rng.random((1000, 2))
        >>> val = np.sin(pos[:, 0] + pos[:, 1])
        >>> f = idw(pos, val)
        >>> float(f([0.5, 0.6]))
        0.8948257014687874
        >>> float(np.sin(0.5 + 0.6))
        0.8912073600614354
    """

    @deprecated_positional_kwargs(since='3.0', until='4.0')
    def __init__(self, coordinates, values, weights=None, leafsize=10):
        coordinates = np.asarray(coordinates)
        if coordinates.ndim == 0:  # scalar coordinate
            coordinates = np.atleast_2d(coordinates)

        if coordinates.ndim == 1:
            coordinates = np.transpose(np.atleast_2d(coordinates))

        if coordinates.ndim > 2:
            coordinates = np.reshape(coordinates, (-1, coordinates.shape[-1]))

        values = np.asanyarray(values).ravel()

        n_coords = coordinates.shape[0]
        if n_coords < 1:
            msg = 'coordinates must have at least one data point'
            raise ValueError(msg)

        if values.shape[0] != n_coords:
            msg = 'The number of values must match the number of coordinates.'
            raise ValueError(msg)

        if weights is not None:
            weights = np.asanyarray(weights).ravel()
            if weights.shape[0] != n_coords:
                msg = ('The number of weights must match the number of '
                       'coordinates.')
                raise ValueError(msg)
            if np.any(weights < 0.0):
                msg = 'All weight values must be nonnegative numbers.'
                raise ValueError(msg)

        self.coordinates = coordinates
        self.n_coords = n_coords
        self.coords_ndim = coordinates.shape[1]
        self.values = values
        self.weights = weights
        leafsize = validate_int(leafsize, 'leafsize')
        self.kdtree = cKDTree(coordinates, leafsize=leafsize)

    def __getattr__(self, name):
        return deprecated_getattr(self, name,
                                  _DEPRECATED_ATTRIBUTES,
                                  since='3.1', until='4.0')

    def _query_neighbors(self, positions, n_neighbors, eps):
        """
        Query the k-d tree for the nearest neighbors of each position,
        including all of the data points at the same distance as the
        last nearest neighbor.

        Which of the equidistant data points the k-d tree returns
        depends on the order of the data points and on the platform.
        Equidistant neighbors are common for data points on a regular
        grid. Using all of them makes the interpolation independent of
        that choice.

        Parameters
        ----------
        positions : 2D `~numpy.ndarray`
            The positions with shape ``(n_positions, coords_ndim)``.

        n_neighbors : int
            The number of nearest neighbors. Must be larger than 1.

        eps : float
            The approximation parameter of the k-d tree query.

        Returns
        -------
        distances, idx : 2D `~numpy.ndarray`
            The distances to the neighbors of each position in
            increasing order and the indices of those neighbors. The
            arrays have at least ``n_neighbors`` columns. The entries
            that are not used have an infinite distance.
        """
        # All of the data points are neighbors
        if self.n_coords <= n_neighbors:
            return self.kdtree.query(positions, k=n_neighbors, eps=eps)

        # Query one more neighbor than needed to find the positions
        # where it is at the same distance as the last nearest neighbor
        distances, idx = self.kdtree.query(positions, k=n_neighbors + 1,
                                           eps=eps)
        tied = distances[:, n_neighbors] == distances[:, n_neighbors - 1]
        distances = distances[:, :n_neighbors]
        idx = idx[:, :n_neighbors]
        if not np.any(tied):
            return distances, idx

        # Query more neighbors for those positions only, doubling the
        # number until the last one is farther than the last nearest
        # neighbor
        tied_positions = positions[tied]
        last_dist = distances[tied, -1:]
        n_query = n_neighbors + 1
        while True:
            n_query = min(2 * n_query, self.n_coords)
            tied_distances, tied_idx = self.kdtree.query(
                tied_positions, k=n_query, eps=eps)
            used = tied_distances <= last_dist
            if n_query == self.n_coords or not np.any(used[:, -1]):
                break

        n_used = int(np.max(np.sum(used, axis=1)))
        tied_distances[~used] = np.inf
        all_distances = np.full((len(positions), n_used), np.inf)
        all_idx = np.zeros((len(positions), n_used), dtype=idx.dtype)
        all_distances[:, :n_neighbors] = distances
        all_idx[:, :n_neighbors] = idx
        all_distances[tied] = tied_distances[:, :n_used]
        all_idx[tied] = tied_idx[:, :n_used]
        return all_distances, all_idx

    def _repr_str_params(self):
        params = ('coordinates', 'values', 'weights', 'leafsize')
        overrides = {'leafsize': self.kdtree.leafsize}
        return params, overrides

    def __repr__(self):
        params, overrides = self._repr_str_params()
        return make_repr(self, params, overrides=overrides)

    def __str__(self):
        params, overrides = self._repr_str_params()
        return make_str(self, params, overrides=overrides)

    @deprecated_renamed_argument('reg', 'regularization', '3.0',
                                 until='4.0')
    @deprecated_positional_kwargs(since='3.0', until='4.0',
                                  stacklevel=3)
    def __call__(self, positions, n_neighbors=8, eps=0.0, power=1.0,
                 regularization=0.0, conf_dist=1.0e-12, dtype=float):
        """
        Evaluate the interpolator at the given positions.

        Parameters
        ----------
        positions : float, 1D array_like, or NxM array_like
            Coordinates of the position(s) at which the interpolator
            should be evaluated. In general, it is expected that these
            coordinates are in a form of an NxM-like array where N is
            the number of points and M is the dimension of the
            coordinate space. When M=1 (1D space), ``positions`` may be
            a 1D array of N positions or a scalar for a single position.
            When M>1, a 1D array of length M is interpreted as a single
            position. ``positions`` may have at most 2 dimensions.

            .. warning::
                The dimensionality of ``positions`` must match the
                dimensionality of the ``coordinates`` used during the
                initialization of the interpolator.

        n_neighbors : int, optional
            The number of nearest neighbors to use during the
            interpolation. Fewer neighbors are used if there are fewer
            data points. If ``n_neighbors`` is larger than 1 and other
            data points are at exactly the same distance as the last
            of these neighbors, then all of them are also used. The
            result therefore does not depend on the order of the data
            points.

        eps : float, optional
            Set to use approximate nearest neighbors. The *k*-th
            neighbor is guaranteed to be no further than (1 + ``eps``)
            times the distance to the real *k*-th nearest neighbor. See
            `scipy.spatial.cKDTree.query` for further information.

        power : float, optional
            The power of the inverse distance used for the interpolation
            weights. See the Notes section of the class docstring for
            more details.

        regularization : float, optional
            The regularization parameter. It may be used to control the
            smoothness of the interpolator. See the Notes section of
            the class docstring for more details.

            .. deprecated:: 3.0
                The ``reg`` keyword is deprecated. Use
                ``regularization`` instead.

        conf_dist : float, optional
            The confusion distance at or below which the interpolator
            should use the value of the closest data point instead of
            attempting to interpolate. This is used to avoid
            singularities at the known data points, especially if
            ``regularization`` is 0.0. If `None` or nonpositive, the
            check is disabled.

        dtype : data-type, optional
            The data type of the output interpolated values. If `None`
            then the type will be inferred from the type of the
            ``values`` parameter used during the initialization of the
            interpolator. Ignored when ``n_neighbors=1``, in which
            case the values of the nearest data points are returned
            unchanged.

        Returns
        -------
        result : float or `~numpy.ndarray`
            The interpolated value(s). A scalar is returned when a
            single position is provided. Otherwise a 1D array is
            returned. NaN is returned where the total weight of the
            neighbors is zero.
        """
        n_neighbors = validate_int(n_neighbors, 'n_neighbors')

        if conf_dist is not None and conf_dist <= 0.0:
            conf_dist = None

        positions = np.asanyarray(positions)
        if positions.ndim == 0:
            # Assume we have a single 1D coordinate
            if self.coords_ndim != 1:
                msg = ('The dimensionality of the input position does '
                       'not match the dimensionality of the coordinates '
                       'used to initialize the interpolator.')
                raise ValueError(msg)
        elif positions.ndim == 1:
            # Assume we have a single point
            if self.coords_ndim not in (1, positions.shape[-1]):
                msg = ('The input position was provided as a 1D array, '
                       'but its length does not match the dimensionality '
                       'of the coordinates used to initialize the '
                       'interpolator.')
                raise ValueError(msg)
        elif positions.ndim != 2:
            msg = ('The input positions must be an array_like object '
                   'of dimensionality no larger than 2.')
            raise ValueError(msg)

        positions = np.reshape(positions, (-1, self.coords_ndim))
        n_positions = positions.shape[0]

        if n_neighbors == 1:
            _, idx = self.kdtree.query(positions, k=1, eps=eps)
            result = self.values[idx]
            return result[0] if n_positions == 1 else result

        distances, idx = self._query_neighbors(positions, n_neighbors, eps)

        if dtype is None:
            dtype = self.values.dtype

        # distances and idx have at least n_neighbors columns. Mask
        # for valid (finite) distances. Invalid entries arise when
        # n_neighbors exceeds the number of known data points and for
        # the columns that are used only for other positions.
        valid = np.isfinite(distances)

        # Replace nonfinite distances and out-of-bound indices with
        # safe values so that vectorized indexing and arithmetic do not
        # raise errors. The ``valid`` mask zeroes them out later.
        safe_distances = np.where(valid, distances, 1.0)
        safe_idx = np.where(valid, idx, 0)

        # Inverse distance weights: w_i = 1 / (d_i^power + reg) The
        # errstate context suppresses divide-by-zero warnings that occur
        # when a query point coincides with a data point (distance = 0
        # and reg = 0). These are handled by the conf_dist override.
        with np.errstate(invalid='ignore', divide='ignore'):
            weights = np.where(valid,
                               1.0 / (safe_distances ** power
                                      + regularization),
                               0.0)

            # Apply external (user-supplied) weights
            if self.weights is not None:
                weights *= np.where(valid, self.weights[safe_idx], 0.0)

            # Gather neighbor values and compute the weighted average
            neighbor_values = self.values[safe_idx]
            weights_tot = np.sum(weights, axis=1)
            weighted_sum = np.sum(weights * neighbor_values, axis=1)

            # Where total weight is positive, compute interpolation.
            # Otherwise return NaN (covers both the "no valid
            # neighbours" and "all-zero external weights" cases).
            interp_values = np.where(weights_tot > 0.0,
                                     weighted_sum / weights_tot,
                                     np.nan).astype(dtype)

        # Confusion-distance override. If the nearest neighbour is
        # closer than ``conf_dist``, return its value directly instead
        # of interpolating (avoids singularities when reg == 0).
        if conf_dist is not None:
            min_dist = distances[:, 0]
            confused = np.isfinite(min_dist) & (min_dist <= conf_dist)
            if np.any(confused):
                interp_values[confused] = self.values[
                    idx[confused, 0]
                ].astype(dtype)

        if n_positions == 1:
            return interp_values[0]

        return interp_values
