# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for generating matplotlib colormaps.

This module requires matplotlib to be installed.
"""

import numpy as np

from photutils.utils._deprecation import (deprecated_positional_kwargs,
                                          deprecated_renamed_argument)
from photutils.utils._validation import validate_int

__all__ = ['make_random_cmap']


@deprecated_renamed_argument(['ncolors', 'seed'], ['n_colors', 'rng'],
                             ['3.0', '3.2'], until='4.0')
@deprecated_positional_kwargs(since='3.0', until='4.0',
                              stacklevel=3)
def make_random_cmap(n_colors=256, rng=None):
    """
    Make a matplotlib colormap consisting of (random) muted colors.

    A random colormap is very useful for plotting segmentation images.

    Parameters
    ----------
    n_colors : int, optional
        The number of colors in the colormap. The default is 256. Must
        be at least 1.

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

        .. deprecated:: 3.2
            The ``seed`` keyword is deprecated. Use ``rng`` instead.

    Returns
    -------
    cmap : `matplotlib.colors.ListedColormap`
        The matplotlib colormap with random colors in RGBA format.
    """
    n_colors = validate_int(n_colors, 'n_colors')

    # matplotlib is an optional dependency
    from matplotlib import colors

    rng = np.random.default_rng(rng)
    hue = rng.uniform(low=0.0, high=1.0, size=n_colors)
    sat = rng.uniform(low=0.2, high=0.7, size=n_colors)
    val = rng.uniform(low=0.5, high=1.0, size=n_colors)
    hsv = np.dstack((hue, sat, val))
    rgb = np.squeeze(colors.hsv_to_rgb(hsv))

    return colors.ListedColormap(colors.to_rgba_array(rgb))
