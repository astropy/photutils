# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the colormaps module.
"""

import pytest
from numpy.testing import assert_allclose

from photutils.utils._optional_deps import HAS_MATPLOTLIB
from photutils.utils.colormaps import make_random_cmap
from photutils.utils.exceptions import PhotutilsDeprecationWarning


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
def test_colormap():
    """
    Test make_random_cmap with default parameters.
    """
    n_colors = 100
    cmap = make_random_cmap(n_colors=n_colors, rng=0)
    assert len(cmap.colors) == n_colors
    assert cmap.colors.shape == (100, 4)
    assert_allclose(cmap.colors[0], [0.36951484, 0.42125961, 0.65984082, 1.0])


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
def test_colormap_n_colors_one():
    """
    Test make_random_cmap with n_colors=1.
    """
    cmap = make_random_cmap(n_colors=1, rng=0)
    assert len(cmap.colors) == 1
    assert cmap.colors.shape == (1, 4)


def test_colormap_n_colors_invalid():
    """
    Test make_random_cmap with invalid n_colors.
    """
    match = 'n_colors must be a positive integer'
    with pytest.raises(ValueError, match=match):
        make_random_cmap(n_colors=0)
    with pytest.raises(ValueError, match=match):
        make_random_cmap(n_colors=-1)
    match = 'n_colors must be an integer'
    with pytest.raises(TypeError, match=match):
        make_random_cmap(n_colors=2.0)


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
def test_colormap_ncolors_deprecated():
    """
    Test that using the deprecated ``ncolors`` keyword raises a
    deprecation warning.
    """
    match = "'ncolors' was deprecated"
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        cmap = make_random_cmap(ncolors=10, rng=0)
    assert len(cmap.colors) == 10


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
def test_colormap_seed_deprecated():
    """
    Test that using the deprecated ``seed`` keyword raises a deprecation
    warning and gives the same colormap as ``rng``.
    """
    match = "'seed' was deprecated in version 3.2"
    with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
        cmap = make_random_cmap(n_colors=10, seed=0)
    assert record[0].filename == __file__
    assert_allclose(cmap.colors, make_random_cmap(n_colors=10, rng=0).colors)
