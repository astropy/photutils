# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for applying a minimum separation to (x, y) coordinates.
"""

import numpy as np
from scipy.spatial import cKDTree


def apply_separation(xycoords, min_separation, *, max_coords=None):
    """
    Apply a minimum separation to a set of (x, y) coordinates.

    For each group of coordinates separated by ``min_separation`` or
    less, the coordinate that appears first in ``xycoords`` is kept and
    its neighbors are removed.

    Parameters
    ----------
    xycoords : `~numpy.ndarray`
        The (x, y) coordinates with shape ``(N, 2)``.

    min_separation : float
        The minimum separation in pixels between coordinates.

    max_coords : int or `None`, optional
        The maximum number of coordinates to return. If `None`, all of
        the kept coordinates are returned.

    Returns
    -------
    xycoords : `~numpy.ndarray`
        The (x, y) coordinates with shape ``(M, 2)``, where ``M <= N``,
        after removing the points within the minimum separation of a
        kept point. If ``max_coords`` is given, only the first
        ``max_coords`` of these coordinates are returned.
    """
    # An unbalanced tree is much faster to build and gives the same
    # neighbors
    tree = cKDTree(xycoords, balanced_tree=False, compact_nodes=False)
    keep = np.ones(len(xycoords), dtype=bool)
    kept = []

    # Find the neighbors of only the kept coordinates. An array of all
    # the close pairs can need a lot of memory if min_separation is large
    # compared with the spacing of the coordinates.
    for i in range(len(xycoords)):
        if len(kept) == max_coords:
            break
        if keep[i]:
            kept.append(i)
            keep[tree.query_ball_point(xycoords[i], min_separation)] = False

    return xycoords[kept]
