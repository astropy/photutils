# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the finder module.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.convolution import convolve
from astropy.modeling.models import Gaussian2D
from astropy.utils.masked import Masked
from numpy.testing import assert_equal

from photutils.segmentation.finder import SourceFinder
from photutils.segmentation.flags import SEGMENTATION_FLAGS
from photutils.segmentation.utils import make_2dgaussian_kernel
from photutils.simulation._example_images import make_100gaussians_image
from photutils.utils.exceptions import (NoDetectionsWarning,
                                        PhotutilsDeprecationWarning)


class TestSourceFinder:
    data = make_100gaussians_image() - 5.0  # subtract background
    kernel = make_2dgaussian_kernel(3.0, size=5)
    convolved_data = convolve(data, kernel, normalize_kernel=True)
    threshold = 1.5 * 2.0
    n_pixels = 10

    def test_deblend(self):
        """
        Test deblend.
        """
        finder = SourceFinder(n_pixels=self.n_pixels)
        segm1 = finder(self.convolved_data, self.threshold)
        assert segm1.n_labels == 94

        segm2 = finder(self.convolved_data << u.uJy, self.threshold * u.uJy)
        assert segm2.n_labels == 94
        assert np.all(segm1.data == segm2.data)

    @pytest.mark.parametrize('masked_cls', [np.ma.MaskedArray, Masked])
    def test_masked_array(self, masked_cls):
        """
        Test that the mask of a masked array input is used.
        """
        mask = np.zeros(self.data.shape, dtype=bool)
        mask[:, :250] = True
        finder = SourceFinder(n_pixels=self.n_pixels)
        data_ma = masked_cls(self.convolved_data, mask=mask)
        segm1 = finder(data_ma, self.threshold)
        segm2 = finder(self.convolved_data, self.threshold, mask=mask)
        assert segm1.n_labels < 94
        assert_equal(segm1.data, segm2.data)

    @pytest.mark.parametrize('dtype', [int, float])
    def test_non_bool_mask(self, dtype):
        """
        Test that a nonboolean mask raises an error.
        """
        finder = SourceFinder(n_pixels=self.n_pixels)
        mask = np.zeros(self.data.shape, dtype=dtype)
        match = 'mask must be a boolean array'
        with pytest.raises(TypeError, match=match):
            finder(self.convolved_data, self.threshold, mask=mask)

    def test_invalid_units(self):
        """
        Test invalid units.
        """
        finder = SourceFinder(n_pixels=self.n_pixels)
        match = 'must all have the same units'
        with pytest.raises(ValueError, match=match):
            finder(self.convolved_data << u.uJy, self.threshold)
        with pytest.raises(ValueError, match=match):
            finder(self.convolved_data, self.threshold * u.uJy)
        with pytest.raises(ValueError, match=match):
            finder(self.convolved_data << u.uJy, self.threshold * u.m)

    def test_no_deblend(self):
        """
        Test no deblend.
        """
        finder = SourceFinder(n_pixels=self.n_pixels, deblend=False)
        segm = finder(self.convolved_data, self.threshold)
        assert segm.n_labels == 87

    def test_no_sources(self):
        """
        Test no sources.
        """
        finder = SourceFinder(n_pixels=self.n_pixels, deblend=True)

        match = 'No sources were found'
        with pytest.warns(NoDetectionsWarning, match=match):
            segm = finder(self.convolved_data, 1000)
        assert segm is None

    def test_n_pixels_tuple(self):
        """
        Test n_pixels tuple.
        """
        g1 = Gaussian2D(10, 35, 45, 5, 5)
        g2 = Gaussian2D(10, 50, 50, 5, 5)
        g3 = Gaussian2D(10, 66, 55, 5, 5)
        yy, xx = np.mgrid[0:101, 0:101]
        data = g1(xx, yy) + g2(xx, yy) + g3(xx, yy)

        sf1 = SourceFinder(n_pixels=200)
        segm1 = sf1(data, threshold=0.1)
        assert segm1.n_labels == 1

        sf2 = SourceFinder(n_pixels=(200, 5))
        segm2 = sf2(data, threshold=0.1)
        assert segm2.n_labels == 3

    def test_repr(self):
        """
        Test repr.
        """
        finder = SourceFinder(n_pixels=self.n_pixels, deblend=False)
        cls_repr = repr(finder)
        assert cls_repr.startswith(finder.__class__.__name__)


def test_finder_deprecations():
    finder = SourceFinder(n_pixels=10)
    match = 'attribute was deprecated'
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        _ = finder.npixels
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        _ = finder.nlevels

    # Each deprecated keyword emits exactly one warning
    for kwargs in ({'progress_bar': False}, {'n_processes': 2},
                   {'nproc': 2}):
        name = next(iter(kwargs))
        with pytest.warns(PhotutilsDeprecationWarning,
                          match=name) as record:
            SourceFinder(n_pixels=10, **kwargs)
        assert len(record) == 1


def test_finder_n_threads():
    """
    Test that SourceFinder n_threads produces results identical to
    the single-threaded computation.
    """
    yy, xx = np.mgrid[0:101, 0:101]
    data = (Gaussian2D(100, 50, 50, 5, 5)(xx, yy)
            + Gaussian2D(100, 35, 50, 5, 5)(xx, yy))
    expected = SourceFinder(n_pixels=5)(data, 10)
    finder = SourceFinder(n_pixels=5, n_threads=4)
    assert 'n_threads=4' in repr(finder)
    segm = finder(data, 10)
    assert_equal(segm.data, expected.data)


@pytest.mark.parametrize(('kwargs', 'error', 'match'), [
    ({'connectivity': 3}, ValueError, 'connectivity must be 4 or 8'),
    ({'n_levels': 0}, ValueError, 'n_levels must be a positive integer'),
    ({'n_levels': 2.5}, TypeError, 'n_levels must be an integer'),
    ({'contrast': 1.5}, ValueError, 'contrast must be'),
    ({'contrast_method': 'invalid'}, ValueError, 'contrast_method must be'),
    ({'mode': 'invalid'}, ValueError, 'mode must be'),
    ({'n_threads': 0}, ValueError, 'n_threads must be a positive integer'),
    ({'n_threads': True}, TypeError, 'n_threads must be an integer'),
])
def test_finder_invalid_kwargs(kwargs, error, match):
    """
    Test that invalid keyword values are rejected at construction.
    """
    with pytest.raises(error, match=match):
        SourceFinder(n_pixels=5, **kwargs)


@pytest.mark.parametrize('n_pixels', [0, -1, (5, 0)])
def test_finder_invalid_n_pixels(n_pixels):
    """
    Test that a nonpositive n_pixels is rejected at construction.
    """
    match = 'n_pixels must be >= 1'
    with pytest.raises(ValueError, match=match):
        SourceFinder(n_pixels=n_pixels)


@pytest.mark.parametrize('name', ['deblend', 'relabel'])
def test_finder_invalid_bool_kwargs(name):
    """
    Test that the boolean keywords must be booleans.
    """
    match = f"{name} must be a boolean, got 'yes'"
    with pytest.raises(TypeError, match=match):
        SourceFinder(n_pixels=5, **{name: 'yes'})
    assert SourceFinder(n_pixels=5, **{name: np.True_}) is not None


def test_finder_flags_passthrough():
    """
    Test that deblending provenance flags survive the SourceFinder
    pipeline.
    """
    yy, xx = np.mgrid[0:101, 0:101]
    data = (Gaussian2D(100, 50, 50, 5, 5)(xx, yy)
            + Gaussian2D(100, 35, 50, 5, 5)(xx, yy))
    finder = SourceFinder(n_pixels=5)
    segm = finder(data, 10)
    assert np.any(segm.flags & SEGMENTATION_FLAGS.DEBLENDED)
