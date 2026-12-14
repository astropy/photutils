# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the deblend module.
"""

import warnings
from unittest.mock import patch

import numpy as np
import pytest
from astropy.modeling.models import Gaussian2D
from astropy.utils.exceptions import AstropyUserWarning
from numpy.testing import assert_allclose, assert_equal
from scipy import ndimage as ndi

from photutils.segmentation import (SegmentationImage, deblend_sources,
                                    detect_sources)
from photutils.segmentation import deblend as deblend_module
from photutils.segmentation._deblend_markers import (deblend_markers_chunk,
                                                     deblend_source_stats)
from photutils.segmentation._deblend_reference import _SingleSourceDeblender
from photutils.segmentation._deblend_watershed import (apply_relabel_map,
                                                       deblend_contrast_chunk,
                                                       deblend_watershed,
                                                       find_present_labels,
                                                       write_deblended_labels)
from photutils.segmentation.deblend import (_ChunkResult, _compute_thresholds,
                                            _create_relabel_map,
                                            _DeblendParams,
                                            _relabel_consecutive)
from photutils.segmentation.flags import SEGMENTATION_FLAGS
from photutils.segmentation.utils import _make_binary_structure
from photutils.utils.exceptions import (DeblendWarning,
                                        PhotutilsDeprecationWarning)


class TestDeblendSources:
    @pytest.fixture(autouse=True)
    def setup(self):
        g1 = Gaussian2D(100, 50, 50, 5, 5)
        g2 = Gaussian2D(100, 35, 50, 5, 5)
        g3 = Gaussian2D(30, 70, 50, 5, 5)
        y, x = np.mgrid[0:100, 0:100]
        self.x = x
        self.y = y
        self.data = g1(x, y) + g2(x, y)
        self.data3 = self.data + g3(x, y)
        self.threshold = 10
        self.n_pixels = 5
        self.segm = detect_sources(self.data, self.threshold, self.n_pixels)
        self.segm3 = detect_sources(self.data3, self.threshold, self.n_pixels)

    @pytest.mark.parametrize('mode', ['exponential', 'linear', 'sinh'])
    def test_deblend_sources(self, mode):
        """
        Test deblend sources.
        """
        result = deblend_sources(self.data, self.segm, self.n_pixels,
                                 mode=mode)
        assert result.data.dtype == self.segm.data.dtype
        assert result.n_labels == 2
        assert result.n_labels == len(result.slices)
        mask1 = (result.data == 1)
        mask2 = (result.data == 2)
        assert_allclose(len(result.data[mask1]), len(result.data[mask2]))
        assert_allclose(np.sum(self.data[mask1]), np.sum(self.data[mask2]))
        assert_allclose(np.nonzero(self.segm), np.nonzero(result))
        assert_equal(result.parent_to_deblended_labels, {1: [1, 2]})

    def test_deblend_multiple_sources(self):
        """
        Test deblend multiple sources.
        """
        g4 = Gaussian2D(100, 50, 15, 5, 5)
        g5 = Gaussian2D(100, 35, 15, 5, 5)
        g6 = Gaussian2D(100, 50, 85, 5, 5)
        g7 = Gaussian2D(100, 35, 85, 5, 5)
        x = self.x
        y = self.y
        data = self.data + g4(x, y) + g5(x, y) + g6(x, y) + g7(x, y)
        segm = detect_sources(data, self.threshold, self.n_pixels)
        result = deblend_sources(data, segm, self.n_pixels)
        assert result.n_labels == 6
        assert result.n_labels == len(result.slices)
        assert result.areas[0] == result.areas[1]
        assert result.areas[0] == result.areas[2]
        assert result.areas[0] == result.areas[3]
        assert result.areas[0] == result.areas[4]
        assert result.areas[0] == result.areas[5]

    def test_deblend_multiple_sources_with_neighbor(self):
        """
        Test deblend multiple sources with neighbor.
        """
        g1 = Gaussian2D(100, 50, 50, 20, 5, theta=45)
        g2 = Gaussian2D(100, 35, 50, 5, 5)
        g3 = Gaussian2D(100, 60, 20, 5, 5)

        x = self.x
        y = self.y
        data = (g1 + g2 + g3)(x, y)
        segm = detect_sources(data, self.threshold, self.n_pixels)
        result = deblend_sources(data, segm, self.n_pixels)
        assert result.n_labels == 3

    def test_deblend_labels(self):
        """
        Test deblend labels.
        """
        g1 = Gaussian2D(100, 50, 50, 20, 5, theta=45)
        g2 = Gaussian2D(100, 35, 50, 5, 5)
        g3 = Gaussian2D(100, 60, 20, 5, 5)
        x = self.x
        y = self.y
        data = (g1 + g2 + g3)(x, y)
        segm = detect_sources(data, self.threshold, self.n_pixels)
        result = deblend_sources(data, segm, self.n_pixels, labels=1)
        assert result.n_labels == 2

    @pytest.mark.parametrize(('contrast', 'n_labels'),
                             [(0.001, 6), (0.017, 5), (0.06, 4), (0.1, 3),
                              (0.15, 2), (0.45, 1)])
    def test_deblend_contrast(self, contrast, n_labels):
        """
        Test deblend contrast.
        """
        y, x = np.mgrid[0:51, 0:151]
        y0 = 25
        data = (Gaussian2D(9.5, 16, y0, 5, 5)(x, y)
                + Gaussian2D(51, 30, y0, 3, 3)(x, y)
                + Gaussian2D(30, 42, y0, 5, 5)(x, y)
                + Gaussian2D(80, 66, y0, 8, 8)(x, y)
                + Gaussian2D(71, 88, y0, 8, 8)(x, y)
                + Gaussian2D(18, 119, y0, 7, 7)(x, y))

        n_pixels = 5
        segm = detect_sources(data, 1.0, n_pixels)
        segm2 = deblend_sources(data, segm, n_pixels, mode='linear',
                                n_levels=32, contrast=contrast)
        assert segm2.n_labels == n_labels

    def test_deblend_contrast_levels(self):
        """
        Test deblend contrast levels.

        Regression test for case where contrast=1.0.
        """
        y, x = np.mgrid[0:51, 0:151]
        y0 = 25
        data = (Gaussian2D(9.5, 16, y0, 5, 5)(x, y)
                + Gaussian2D(51, 30, y0, 3, 3)(x, y)
                + Gaussian2D(30, 42, y0, 5, 5)(x, y)
                + Gaussian2D(80, 66, y0, 8, 8)(x, y)
                + Gaussian2D(71, 88, y0, 8, 8)(x, y)
                + Gaussian2D(18, 119, y0, 7, 7)(x, y))

        n_pixels = 5
        segm = detect_sources(data, 1.0, n_pixels)
        for contrast in np.arange(1, 11) / 10.0:
            segm3 = deblend_sources(data, segm, n_pixels, mode='linear',
                                    n_levels=32, contrast=contrast)
            assert segm3.n_labels >= 1

    def test_deblend_connectivity(self):
        """
        Test deblend connectivity.
        """
        data = np.zeros((51, 51))
        data[15:36, 15:36] = 10.0
        data[14, 36] = 1.0
        data[13, 37] = 10
        data[14, 14] = 5.0
        data[13, 13] = 10.0
        data[36, 14] = 10.0
        data[37, 13] = 10.0
        data[36, 36] = 10.0
        data[37, 37] = 10.0

        segm = detect_sources(data, 0.1, 1, connectivity=4)
        assert segm.n_labels == 9
        segm2 = deblend_sources(data, segm, 1, mode='linear', connectivity=4)
        assert segm2.n_labels == 9

        segm = detect_sources(data, 0.1, 1, connectivity=8)
        assert segm.n_labels == 1
        segm2 = deblend_sources(data, segm, 1, mode='linear', connectivity=8)
        assert segm2.n_labels == 3

        match = 'Deblending failed for source'
        with pytest.raises(ValueError, match=match):
            deblend_sources(data, segm, 1, mode='linear', connectivity=4)

    def test_deblend_label_assignment(self):
        """
        Test to ensure newly-deblended labels are unique.
        """
        y, x = np.mgrid[0:201, 0:101]
        y0a = 35
        y1a = 60
        yshift = 100
        y0b = y0a + yshift
        y1b = y1a + yshift
        data = (Gaussian2D(80, 36, y0a, 8, 8)(x, y)
                + Gaussian2D(71, 58, y1a, 8, 8)(x, y)
                + Gaussian2D(30, 36, y1a, 7, 7)(x, y)
                + Gaussian2D(30, 58, y0a, 7, 7)(x, y)
                + Gaussian2D(80, 36, y0b, 8, 8)(x, y)
                + Gaussian2D(71, 58, y1b, 8, 8)(x, y)
                + Gaussian2D(30, 36, y1b, 7, 7)(x, y)
                + Gaussian2D(30, 58, y0b, 7, 7)(x, y))

        n_pixels = 5
        segm1 = detect_sources(data, 5.0, n_pixels)
        segm2 = deblend_sources(data, segm1, n_pixels, mode='linear',
                                n_levels=32, contrast=0.3)
        assert segm2.n_labels == 4

    @pytest.mark.parametrize('mode', ['exponential', 'linear'])
    def test_deblend_sources_norelabel(self, mode):
        """
        Test deblend sources norelabel.
        """
        result = deblend_sources(self.data, self.segm, self.n_pixels,
                                 mode=mode, relabel=False)
        assert result.n_labels == 2
        assert_equal(result.labels, [2, 3])
        assert_equal(result.parent_to_deblended_labels, {1: [2, 3]})
        assert (result.parent_to_deblended_labels[1].dtype
                == result.data.dtype)
        assert len(result.slices) <= result.max_label
        assert len(result.slices) == result.n_labels
        assert_allclose(np.nonzero(self.segm), np.nonzero(result))

    @pytest.mark.parametrize('mode', ['exponential', 'linear'])
    def test_deblend_three_sources(self, mode):
        """
        Test deblend three sources.
        """
        result = deblend_sources(self.data3, self.segm3, self.n_pixels,
                                 mode=mode)
        assert result.n_labels == 3
        assert_allclose(np.nonzero(self.segm3), np.nonzero(result))

    def test_segmentation_image(self):
        """
        Test segmentation image.
        """
        segm_wrong = np.ones((2, 2), dtype=int)  # ndarray
        match = 'segmentation_image must be a SegmentationImage'
        with pytest.raises(TypeError, match=match):
            deblend_sources(self.data, segm_wrong, self.n_pixels)

        segm_wrong = SegmentationImage(segm_wrong)  # wrong shape
        match = 'segmentation_image must have the same shape as data'
        with pytest.raises(ValueError, match=match):
            deblend_sources(self.data, segm_wrong, self.n_pixels)

    @pytest.mark.parametrize('relabel', [False, True])
    def test_contrast_one_relabel(self, relabel):
        """
        Test that contrast=1 (no deblending) honors the relabel keyword
        for nonconsecutive input labels.
        """
        segm = self.segm.copy()
        segm.reassign_label(1, 1000)
        result = deblend_sources(self.data, segm, self.n_pixels,
                                 contrast=1, relabel=relabel)
        expected = [1] if relabel else [1000]
        assert_equal(result.labels, expected)

    def test_contrast_one_fresh_image(self):
        """
        Test that contrast=1 (no deblending) returns an image without
        the info, flags, and deblended labels of an input image that
        was itself deblended.
        """
        data = self.data - 20
        match = 'The deblending mode of one or more source labels from the'
        with pytest.warns(DeblendWarning, match=match):
            segm = deblend_sources(data, self.segm, self.n_pixels)
        assert segm.info
        assert np.any(segm.flags)
        assert len(segm.deblended_labels) > 0

        result = deblend_sources(data, segm, self.n_pixels, contrast=1)
        assert_equal(result.data, segm.data)
        assert result.info == {}
        assert not np.any(result.flags)
        assert len(result.deblended_labels) == 0

    def test_contrast_one_invalid_labels(self):
        """
        Test that contrast=1 (no deblending) validates the labels
        keyword.
        """
        match = 'is invalid'
        with pytest.raises(ValueError, match=match):
            deblend_sources(self.data, self.segm, self.n_pixels,
                            contrast=1, labels=1000)

    def test_empty_segmentation_image(self):
        """
        Test that a segmentation image with no nonzero labels raises a
        ValueError.
        """
        segm = SegmentationImage(np.zeros(self.data.shape, dtype=int))
        match = 'segmentation_image must have at least one nonzero label'
        with pytest.raises(ValueError, match=match):
            deblend_sources(self.data, segm, self.n_pixels)

    @pytest.mark.parametrize(('n_pixels', 'error', 'match'), [
        (0, ValueError, 'n_pixels must be a positive integer'),
        (-5, ValueError, 'n_pixels must be a positive integer'),
        (2.0, TypeError, 'n_pixels must be an integer'),
        (2.5, TypeError, 'n_pixels must be an integer'),
        (True, TypeError, 'n_pixels must be an integer'),
    ])
    def test_invalid_n_pixels(self, n_pixels, error, match):
        """
        Test that invalid n_pixels values raise an error.
        """
        with pytest.raises(error, match=match):
            deblend_sources(self.data, self.segm, n_pixels)

    @pytest.mark.parametrize(('n_levels', 'error', 'match'), [
        (0, ValueError, 'n_levels must be a positive integer'),
        (-3, ValueError, 'n_levels must be a positive integer'),
        (2.0, TypeError, 'n_levels must be an integer'),
        (2.7, TypeError, 'n_levels must be an integer'),
        (True, TypeError, 'n_levels must be an integer'),
    ])
    def test_invalid_n_levels(self, n_levels, error, match):
        """
        Test that invalid n_levels values raise an error.
        """
        with pytest.raises(error, match=match):
            deblend_sources(self.data, self.segm, self.n_pixels,
                            n_levels=n_levels)

    @pytest.mark.parametrize('relabel', ['no', 0, None])
    def test_invalid_relabel(self, relabel):
        """
        Test that a non-bool relabel value raises a TypeError.
        """
        match = 'relabel must be a boolean'
        with pytest.raises(TypeError, match=match):
            deblend_sources(self.data, self.segm, self.n_pixels,
                            relabel=relabel)

    def test_invalid_contrast(self):
        """
        Test invalid contrast.
        """
        match = r'contrast must be (>= 0 and <= 1|a finite nonnegative number)'
        with pytest.raises(ValueError, match=match):
            deblend_sources(self.data, self.segm, self.n_pixels, contrast=-1)

    def test_invalid_mode(self):
        """
        Test invalid mode.
        """
        match = "mode must be 'exponential', 'linear', or 'sinh'"
        with pytest.raises(ValueError, match=match):
            deblend_sources(self.data, self.segm, self.n_pixels,
                            mode='invalid')

    def test_invalid_connectivity(self):
        """
        Test invalid connectivity.
        """
        match = 'Invalid connectivity'
        with pytest.raises(ValueError, match=match):
            deblend_sources(self.data, self.segm, self.n_pixels,
                            connectivity='invalid')

    def test_constant_source(self):
        """
        Test constant source.
        """
        data = self.data.copy()
        data[data.nonzero()] = 1.0
        result = deblend_sources(data, self.segm, self.n_pixels)
        assert_allclose(result, self.segm)

    def test_source_with_negval(self):
        """
        Test source with negval.
        """
        data = self.data.copy()
        data -= 20
        match = 'The deblending mode of one or more source labels from the'
        with pytest.warns(DeblendWarning, match=match):
            segm = deblend_sources(data, self.segm, self.n_pixels)
        assert list(segm.info) == ['non_positive_min_labels']
        assert_equal(segm.info['non_positive_min_labels'], [1])

    def test_flags_deblended(self):
        """
        Test that deblended children carry the deblended flag and
        nothing else when no mode fallback occurred.
        """
        result = deblend_sources(self.data, self.segm, self.n_pixels)
        assert_equal(result.flags,
                     np.full(result.n_labels,
                             SEGMENTATION_FLAGS.DEBLENDED))

    def test_flags_nonposmin_children(self):
        """
        Test that children of a parent whose mode fell back due to
        nonpositive minimum data values carry both the deblended and
        fallback flags.
        """
        data = self.data.copy()
        data -= 20
        match = 'The deblending mode of one or more source labels'
        with pytest.warns(DeblendWarning, match=match):
            segm = deblend_sources(data, self.segm, self.n_pixels)
        expected = (SEGMENTATION_FLAGS.DEBLENDED
                    | SEGMENTATION_FLAGS.DEBLEND_NON_POSITIVE_MIN)
        for label in segm.parent_to_deblended_labels[1]:
            idx = segm.get_index(label)
            assert segm.flags[idx] == expected

    def test_flags_detect_sources_zero(self):
        """
        Test that detect_sources output has all-zero flags.
        """
        assert_equal(self.segm.flags,
                     np.zeros(self.segm.n_labels, dtype=int))

    def test_source_zero_min(self):
        """
        Test source zero min.
        """
        data = self.data.copy()
        data -= data[self.segm.data > 0].min()
        match = 'The deblending mode of one or more source labels from the'
        with pytest.warns(DeblendWarning, match=match):
            segm = deblend_sources(data, self.segm, self.n_pixels)
        assert_equal(segm.info['non_positive_min_labels'], [1])

    def test_connectivity(self):
        """
        Test connectivity.

        Regression test for #341.
        """
        data = np.zeros((3, 3))
        data[0, 0] = 2
        data[1, 1] = 2
        data[2, 2] = 1
        segm = np.zeros(data.shape, dtype=int)
        segm[data.nonzero()] = 1
        segm = SegmentationImage(segm)
        data = data * 100.0
        segm_deblend = deblend_sources(data, segm, n_pixels=1, connectivity=8)
        assert segm_deblend.n_labels == 1
        match = 'Deblending failed for source'
        with pytest.raises(ValueError, match=match):
            deblend_sources(data, segm, n_pixels=1, connectivity=4)

    def test_data_nan(self):
        """
        Test that deblending occurs even if the data within a segment
        contains one or more NaNs.

        Regression test for #658.
        """
        data = self.data.copy()
        data[50, 50] = np.nan
        segm2 = deblend_sources(data, self.segm, 5)
        assert segm2.n_labels == 2
        # The NaN pixel is assigned to the source surrounding it
        assert segm2.data[50, 50] == segm2.data[50, 51] != 0

    @pytest.mark.parametrize('n_threads', [1, 2])
    def test_data_nan_basin_contrast(self, n_threads):
        """
        Test that a NaN pixel does not change which sources pass the
        basin contrast criterion.

        The NaN pixel is excluded from the flux of the source it is
        assigned to, so only the faint source that is below the
        contrast is removed.
        """
        kwargs = {'contrast': 0.2, 'contrast_method': 'basin',
                  'n_threads': n_threads}
        result = deblend_sources(self.data3, self.segm3, self.n_pixels,
                                 **kwargs)
        assert result.n_labels == 2

        # A NaN pixel at the peak of one of the bright sources
        data = self.data3.copy()
        data[50, 50] = np.nan
        result_nan = deblend_sources(data, self.segm3, self.n_pixels,
                                     **kwargs)
        assert_equal(result_nan.data, result.data)

    def test_watershed(self):
        """
        Test deblending a segment whose label exceeds 255.

        The watershed input mask must be a bool array rather than the
        label array, otherwise a label such as 512 breaks the watershed.
        """
        segm = self.segm.copy()
        segm.reassign_label(1, 512)
        result = deblend_sources(self.data, segm, self.n_pixels)
        assert result.n_labels == 2

    def test_nondetection(self):
        """
        Test for case where no sources are detected at one of the
        threshold levels.

        For this case, a `NoDetectionsWarning` should not be raised when
        deblending sources.
        """
        data = np.copy(self.data3)
        data[50, 50] = 1000.0
        data[50, 70] = 500.0
        self.segm = detect_sources(data, self.threshold, self.n_pixels)
        deblend_sources(data, self.segm, self.n_pixels)

    def test_nonconsecutive_labels(self):
        """
        Test nonconsecutive labels.
        """
        segm = self.segm.copy()
        segm.reassign_label(1, 1000)
        result = deblend_sources(self.data, segm, self.n_pixels)
        assert result.n_labels == 2

    def test_single_source_methods(self):
        """
        Test the multithreshold and make_markers methods of the
        _SingleSourceDeblender class.

        These methods are useful for debugging but are not currently
        used by the deblend_sources function.
        """
        data = self.data3
        segm = self.segm3
        n_pixels = 5
        footprint = np.ones((3, 3))
        deblend_params = _DeblendParams(n_pixels, footprint, 32, 0.001,
                                        'linear')
        single_debl = _SingleSourceDeblender(data, segm.data, 1,
                                             deblend_params)
        segms = single_debl.multithreshold()
        assert len(segms) == 32

        markers = single_debl.make_markers_per_level()
        assert len(markers) == 19

    def test_info_empty_without_warnings(self):
        """
        Test that the returned segmentation image always has an info
        attribute, which is an empty dict when no deblending warnings
        occurred.
        """
        result = deblend_sources(self.data, self.segm, self.n_pixels)
        assert result.info == {}

        # detect_sources output must also have an info attribute
        assert self.segm.info == {}

    @pytest.mark.parametrize('kwargs', [{'progress_bar': False},
                                        {'n_processes': 2}, {'nproc': 2}])
    def test_deprecated_keywords(self, kwargs):
        """
        Test that the progress_bar, n_processes, and nproc keywords
        each emit a single deprecation warning and have no effect on
        the results.
        """
        name = next(iter(kwargs))
        with pytest.warns(PhotutilsDeprecationWarning, match=name) as record:
            result = deblend_sources(self.data, self.segm,
                                     self.n_pixels, mode='linear',
                                     **kwargs)
        assert len(record) == 1
        assert result.n_labels == 2


def make_marker_test_image(kind):
    """
    Return an image containing a single connected source for the
    marker-path equivalence tests.

    Parameters
    ----------
    kind : {'blend', 'quantized', 'plateau'}
        The image type. 'blend' is a Gaussian envelope with compact
        peaks spanning a wide amplitude range, 'quantized' is the
        same image coarsely quantized (duplicate data values produce
        empty multithreshold levels), and 'plateau' contains flat
        stepped square annuli with two embedded peaks.

    Returns
    -------
    data : 2D `~numpy.ndarray`
        The image.
    """
    if kind == 'plateau':
        data = np.zeros((101, 101))
        data[10:90, 10:90] = 1.0
        data[30:70, 30:70] = 2.0
        data[35:45, 35:45] = 5.0
        data[55:65, 55:65] = 4.0
        return data

    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:151, 0:151]
    data = Gaussian2D(20, 75, 75, 40, 40)(x, y)
    amplitudes = np.geomspace(3.0, 100.0, 12)
    radii = 40 * np.sqrt(rng.uniform(0.0, 1.0, 12))
    angles = rng.uniform(0.0, 2.0 * np.pi, 12)
    for amplitude, radius, angle in zip(amplitudes, radii, angles,
                                        strict=True):
        xc = 75 + radius * np.cos(angle)
        yc = 75 + radius * np.sin(angle)
        data += Gaussian2D(amplitude, xc, yc, 2.5, 2.5)(x, y)
    if kind == 'quantized':
        data = np.round(data * 2.0) / 2.0
    return data


def normalize_markers(markers):
    """
    Relabel a marker image with consecutive raster-ordered labels.

    Parameters
    ----------
    markers : 2D int `~numpy.ndarray`
        The marker image.

    Returns
    -------
    result : 2D int `~numpy.ndarray`
        The relabeled marker image.
    """
    relabel_map = _create_relabel_map(markers)
    if relabel_map is not None:
        markers = relabel_map[markers]
    return markers


@pytest.mark.parametrize('kind', ['blend', 'quantized', 'plateau'])
@pytest.mark.parametrize('mode', ['exponential', 'linear', 'sinh'])
@pytest.mark.parametrize('connectivity', [8, 4])
def test_make_markers_matches_legacy(kind, mode, connectivity):
    """
    Test that make_markers produces the same markers as the legacy
    per-level path (the last image of the make_markers_per_level
    chain).

    The markers must contain the same regions with the same
    raster-scan label ordering, since the ordering determines the
    final deblended label assignment.
    """
    data = make_marker_test_image(kind)
    segm = detect_sources(data, 0.5, 5, connectivity=connectivity)
    footprint = _make_binary_structure(2, connectivity)
    n_seen = 0
    for label, slc in zip(segm.labels, segm.slices, strict=True):
        params = _DeblendParams(5, footprint, 32, 0.001, mode)
        deblender = _SingleSourceDeblender(data[slc], segm.data[slc],
                                           label, params)
        markers = deblender.make_markers()

        params = _DeblendParams(5, footprint, 32, 0.001, mode)
        deblender = _SingleSourceDeblender(data[slc], segm.data[slc],
                                           label, params)
        legacy = deblender.make_markers_per_level()
        legacy = None if legacy is None else legacy[-1]

        if markers is None or legacy is None:
            assert markers is None
            assert legacy is None
        else:
            n_seen += 1
            assert_equal(normalize_markers(markers),
                         normalize_markers(legacy))
    assert n_seen >= 1


class ReferenceHeap:
    """
    Binary min-heap on (value, age) that mirrors the compiled kernel.

    The heap compares only the value and the age, so ties between
    markers with equal image values (which all enter with age 0) are
    resolved by the heap layout. The reference must reproduce that
    layout to match the kernel pixel for pixel.
    """

    def __init__(self):
        self.items = []

    def less(self, a, b):
        """
        Compare two heap slots by (value, age).
        """
        value_a, age_a, _ = self.items[a]
        value_b, age_b, _ = self.items[b]
        if value_a != value_b:
            return value_a < value_b
        return age_a < age_b

    def push(self, value, age, index):
        """
        Push an item onto the heap.
        """
        items = self.items
        items.append((value, age, index))
        pos = len(items) - 1
        while pos > 0:
            parent = (pos - 1) // 2
            if not self.less(pos, parent):
                break
            items[pos], items[parent] = items[parent], items[pos]
            pos = parent

    def pop(self):
        """
        Pop the smallest item.
        """
        items = self.items
        result = items[0]
        last = items.pop()
        n_items = len(items)
        if n_items > 0:
            items[0] = last
            pos = 0
            while True:
                child = 2 * pos + 1
                if child >= n_items:
                    break
                if child + 1 < n_items and self.less(child + 1, child):
                    child += 1
                if not self.less(child, pos):
                    break
                items[pos], items[child] = items[child], items[pos]
                pos = child
        return result


def reference_watershed(image, markers, mask, connectivity):
    """
    Compute the marker-based watershed with a pure-Python flood.

    This is the priority-flood watershed (Soille 1990) with the same
    neighbor ordering, plateau cost, and queue-age tie-breaking as
    the compiled kernel. It was validated pixel for pixel against
    ``skimage.segmentation.watershed`` (scikit-image 0.26) over 1200
    randomized trials before scikit-image was dropped from the test
    dependencies.

    Parameters
    ----------
    image : 2D `~numpy.ndarray`
        The image to flood.

    markers : 2D int `~numpy.ndarray`
        The marker image. Zero means not a marker.

    mask : 2D bool `~numpy.ndarray`
        Only pixels where the mask is `True` are labeled.

    connectivity : {8, 4}
        The pixel connectivity.

    Returns
    -------
    output : 2D int `~numpy.ndarray`
        The labeled basins.
    """
    ny, nx = image.shape
    # Orthogonal neighbors before diagonal ones, each in raster order.
    offsets = [(-1, 0), (0, -1), (0, 1), (1, 0)]
    if connectivity == 8:
        offsets += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    output = markers.astype(np.int32, copy=True)
    heap = ReferenceHeap()
    for index in np.flatnonzero((output != 0) & mask):
        heap.push(float(image.flat[index]), 0, int(index))
    age = 0
    while heap.items:
        pop_value, _, index = heap.pop()
        y0, x0 = divmod(index, nx)
        for dy, dx in offsets:
            y = y0 + dy
            x = x0 + dx
            if y < 0 or y >= ny or x < 0 or x >= nx:
                continue
            if not mask[y, x] or output[y, x] != 0:
                continue
            age += 1
            output[y, x] = output[y0, x0]
            push_value = max(float(image[y, x]), pop_value)
            heap.push(push_value, age, y * nx + x)
    return output


@pytest.mark.parametrize('connectivity', [8, 4])
def test_watershed_matches_reference(connectivity):
    """
    Test that the deblending watershed kernel produces results identical
    to the pure-Python reference flood over randomized images, including
    integer-valued and constant images whose plateaus exercise the
    queue-age tie-breaking.
    """
    footprint = _make_binary_structure(2, connectivity)
    rng = np.random.default_rng(987)
    n_run = 0
    for trial in range(150):
        ny, nx = rng.integers(5, 35, 2)
        kind = trial % 4
        if kind == 0:
            image = rng.normal(0.0, 1.0, (ny, nx))
        elif kind == 1:
            image = rng.integers(0, 4, (ny, nx)).astype(float)
        elif kind == 2:
            image = np.zeros((ny, nx))
        else:
            image = np.round(rng.normal(0.0, 1.0, (ny, nx)), 1)
        mask = rng.random((ny, nx)) < 0.8
        indices = np.flatnonzero(mask)
        if indices.size < 4:
            continue
        seeds = np.zeros((ny, nx), dtype=bool)
        pick = rng.choice(indices, size=min(6, indices.size),
                          replace=False)
        seeds.ravel()[pick] = True
        markers = ndi.label(seeds,
                            structure=footprint)[0].astype(np.int32)
        expected = reference_watershed(image, markers, mask, connectivity)
        result = deblend_watershed(image, markers, mask, connectivity)
        assert_equal(result, expected)
        n_run += 1
    assert n_run > 100


def python_deblend_chunk(data, segm_data, driver_data,  # noqa: ARG001
                         driver_segm,  # noqa: ARG001
                         labels, slices, deblend_params):
    """
    Deblend a chunk of sources with the pure-Python reference path.

    This mirrors the compiled chunk driver used by deblend_sources,
    computing the markers and fallbacks per source in Python.

    Parameters
    ----------
    data, segm_data, driver_data, driver_segm : 2D `~numpy.ndarray`
        The (driver-compatible) data and segmentation arrays.

    labels : 1D `~numpy.ndarray`
        The labels of the sources in the chunk.

    slices : list of tuple of slice
        The bounding-box slices of the sources in the chunk.

    deblend_params : `_DeblendParams`
        The parameters for deblending the sources.

    Returns
    -------
    result : `_ChunkResult`
        The per-source deblended labels in the packed layout of the
        compiled chunk driver.
    """
    y0 = np.array([slc[0].start for slc in slices], dtype=np.int64)
    y1 = np.array([slc[0].stop for slc in slices], dtype=np.int64)
    x0 = np.array([slc[1].start for slc in slices], dtype=np.int64)
    x1 = np.array([slc[1].stop for slc in slices], dtype=np.int64)
    sizes = (y1 - y0) * (x1 - x0)
    offsets = np.zeros(len(labels) + 1, dtype=np.intp)
    np.cumsum(sizes, out=offsets[1:])
    packed = np.zeros(offsets[-1], dtype=np.int32)
    n_labels = np.zeros(len(labels), dtype=np.intp)
    nonposmin = np.zeros(len(labels), dtype=bool)
    n_markers_fallback = np.zeros(len(labels), dtype=bool)
    for index, (label, slc) in enumerate(zip(labels, slices,
                                             strict=True)):
        deblender = _SingleSourceDeblender(data[slc], segm_data[slc],
                                           label, deblend_params)
        deblended = deblender.deblend_source()
        nonposmin[index] = 'nonposmin' in deblender.warnings
        n_markers_fallback[index] = 'n_markers' in deblender.warnings
        if deblended is not None:
            n_labels[index] = deblended.max()
            packed[offsets[index]:offsets[index + 1]] = deblended.ravel()
    return _ChunkResult(n_labels=n_labels, packed=packed,
                        offsets=offsets, y0=y0, y1=y1, x0=x0, x1=x1,
                        nonposmin=nonposmin,
                        n_markers_fallback=n_markers_fallback)


@pytest.mark.thread_unsafe(reason='unittest.mock.patch affects all threads')
@pytest.mark.parametrize('contrast_method', ['basin', 'saddle'])
@pytest.mark.parametrize('dtype', ['float64', 'float32', '>f4', 'int32'])
@pytest.mark.parametrize('scene', ['blend', 'negmin', 'checkerboard',
                                   'gaussian', 'flat',
                                   'contrast-batch', 'contrast-single',
                                   'contrast-all', 'contrast-negmin',
                                   'neighbors', 'nan',
                                   'checkerboard-linear',
                                   'checkerboard-negmin'])
def test_chunk_driver_matches_python_path(dtype, scene, contrast_method):
    """
    Test that the compiled chunk driver and contrast loop produce
    results identical to the pure-Python per-source path, including
    the threshold computation, the mode fallbacks, the below-contrast
    marker removal, and the recorded warnings, for float64, float32, and
    integer data.

    The scenes cover deblending sources, the non-positive-minimum and
    too-many-markers mode fallbacks, a source that does not split,
    a constant source, and contrast values that trigger the batched
    removal, the one-at-a-time removal, the removal of all but one
    basin, and the removal path for sources with a negative minimum
    (which always removes one marker at a time), a scene of several
    segments with overlapping bounding boxes, NaN pixels within a
    segment, the checkerboard deblended in linear mode, which keeps
    all of its markers instead of falling back, and the checkerboard
    with a nonpositive minimum, which falls back to sinh and is then
    retried with linear levels, each with both contrast criteria.
    """
    contrast = 0.001
    mode = 'linear' if scene == 'checkerboard-linear' else 'exponential'
    if scene == 'blend':
        data = make_marker_test_image('blend')
        threshold, n_pixels = 0.5, 5
    elif scene == 'negmin':
        data = make_marker_test_image('blend') - 15.0
        threshold, n_pixels = -14.5, 5
    elif scene.startswith('contrast'):
        data, _ = make_multipeak_source()
        threshold, n_pixels = 0.5, 5
        contrast = {'contrast-batch': 0.15, 'contrast-single': 0.07,
                    'contrast-all': 0.35,
                    'contrast-negmin': 0.15}[scene]
        if scene == 'contrast-negmin':
            data = data - 5.0
            threshold = -4.5
    elif scene == 'gaussian':
        y, x = np.mgrid[0:51, 0:51]
        data = Gaussian2D(10, 25, 25, 5, 5)(x, y)
        threshold, n_pixels = 0.5, 5
    elif scene == 'flat':
        data = np.zeros((51, 51))
        data[20:40, 20:40] = 5.0
        threshold, n_pixels = 0.5, 5
    elif scene == 'neighbors':
        # Blended pairs whose bounding boxes contain other segments
        y, x = np.mgrid[0:121, 0:161]
        data = (Gaussian2D(100, 50, 60, 6, 6)(x, y)
                + Gaussian2D(90, 68, 60, 6, 6)(x, y)
                + Gaussian2D(60, 82, 40, 3, 3)(x, y)
                + Gaussian2D(80, 120, 70, 5, 5)(x, y)
                + Gaussian2D(70, 135, 70, 5, 5)(x, y)
                + Gaussian2D(50, 118, 95, 3, 3)(x, y))
        threshold, n_pixels = 5.0, 5
        contrast = 0.01
    elif scene == 'nan':
        if not np.issubdtype(np.dtype(dtype), np.floating):
            pytest.skip('NaN requires a floating-point dtype')
        data = make_marker_test_image('blend')
        threshold, n_pixels = 0.5, 5
    else:
        # The n_markers fallback checkerboard scene
        size = 51
        data1 = np.resize([0, 0, 1, 1], size)
        data1 = np.abs(data1 - np.atleast_2d(data1).T) + 2.0
        for i in range(size):
            if i % 2 == 0:
                data1[i, :] = 1
                data1[:, i] = 1
        data = np.zeros((101, 101))
        data[25:25 + size, 25:25 + size] = data1
        data[50:60, 50:60] = 10.0
        threshold, n_pixels = 0.01, 1

    data = data.astype(dtype)
    with warnings.catch_warnings():
        # The negmin scenes use a negative threshold on purpose.
        warnings.filterwarnings('ignore', 'threshold is negative',
                                AstropyUserWarning)
        segm = detect_sources(data, threshold, n_pixels)

    if scene == 'checkerboard-negmin':
        # A nonpositive minimum (sinh fallback) combined with too many
        # markers (linear retry), applied after the detection
        data = data - 2

    if scene == 'nan':
        # NaN pixels within the segment, set after the detection
        rng = np.random.default_rng(11)
        ys, xs = np.nonzero(segm.data > 0)
        pick = rng.choice(ys.size, size=40, replace=False)
        data[ys[pick], xs[pick]] = np.nan

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeblendWarning)
        result = deblend_sources(data, segm, n_pixels,
                                 contrast=contrast, mode=mode,
                                 contrast_method=contrast_method)
        with patch.object(deblend_module, '_deblend_sources_chunk',
                          python_deblend_chunk):
            expected = deblend_sources(data, segm, n_pixels,
                                       contrast=contrast, mode=mode,
                                       contrast_method=contrast_method)

    assert_equal(result.data, expected.data)
    assert result.info.keys() == expected.info.keys()
    for key in expected.info:
        assert_equal(result.info[key], expected.info[key])
    assert result._flags_map == expected._flags_map


def test_n_threads_identical():
    """
    Test that multithreaded deblending produces results identical to
    the single-threaded computation, including the mode-fallback
    warning, info, and flags, and when there are more threads than
    sources.
    """
    y, x = np.mgrid[0:101, 0:301]
    data = (Gaussian2D(100, 50, 50, 5, 5)(x, y)
            + Gaussian2D(100, 35, 50, 5, 5)(x, y)
            + Gaussian2D(80, 150, 50, 5, 5)(x, y)
            + Gaussian2D(60, 165, 50, 5, 5)(x, y)
            + Gaussian2D(50, 250, 50, 5, 5)(x, y))
    segm = detect_sources(data, 10, 5)
    assert segm.n_labels == 3
    data -= 20  # nonpositive minima trigger the mode fallback

    match = 'The deblending mode of one or more source labels'
    with pytest.warns(DeblendWarning, match=match):
        expected = deblend_sources(data, segm, 5)
    assert expected.n_labels == 5
    assert_equal(expected.info['non_positive_min_labels'], [1, 2, 3])
    for n_threads in (2, 3, 64):
        with pytest.warns(DeblendWarning, match=match) as record:
            result = deblend_sources(data, segm, 5, n_threads=n_threads)
        assert len(record) == 1
        assert_equal(result.data, expected.data)
        assert result._flags_map == expected._flags_map
        assert_equal(result.parent_to_deblended_labels,
                     expected.parent_to_deblended_labels)
        assert result.info.keys() == expected.info.keys()
        for key in expected.info:
            assert_equal(result.info[key], expected.info[key])


def test_n_threads_worker_error():
    """
    Test that an error raised while deblending a chunk in a worker
    thread propagates to the caller.
    """
    tile = np.zeros((51, 51))
    tile[15:36, 15:36] = 10.0
    tile[13, 13] = 10.0
    tile[14, 14] = 5.0
    tile[36, 36] = 10.0
    tile[37, 37] = 10.0
    data = np.zeros((51, 120))
    data[:, :51] = tile
    data[:, 60:111] = tile
    segm = detect_sources(data, 0.1, 1, connectivity=8)
    assert segm.n_labels == 2
    match = 'Deblending failed for source'
    with pytest.raises(ValueError, match=match):
        deblend_sources(data, segm, 1, mode='linear', connectivity=4,
                        n_threads=2)


@pytest.mark.parametrize(('n_threads', 'error', 'match'), [
    (0, ValueError, 'n_threads must be a positive integer'),
    (-1, ValueError, 'n_threads must be a positive integer'),
    (1.5, TypeError, 'n_threads must be an integer'),
    (True, TypeError, 'n_threads must be an integer'),
])
def test_n_threads_invalid(n_threads, error, match):
    """
    Test that invalid n_threads values raise an error.
    """
    data, segm = make_multipeak_source()
    with pytest.raises(error, match=match):
        deblend_sources(data, segm, 5, n_threads=n_threads)


def test_deblend_segm_dtype():
    """
    Test that deblending a segmentation image with a nonnative
    integer dtype gives the same result as the int32 one.
    """
    data, segm = make_multipeak_source()
    expected = deblend_sources(data, segm, 5)
    segm16 = SegmentationImage(segm.data.astype(np.int16))
    result = deblend_sources(data, segm16, 5)
    assert_equal(result.data, expected.data)


@pytest.mark.parametrize('dtype', [np.uint16, np.uint32, np.uint64])
def test_deblend_segm_unsigned_dtype(dtype):
    """
    Test that deblending a segmentation image with an unsigned integer
    dtype gives the same result as the int32 one and keeps the input
    dtype.
    """
    data, segm = make_multipeak_source()
    expected = deblend_sources(data, segm, 5)
    segm_unsigned = SegmentationImage(segm.data.astype(dtype))
    result = deblend_sources(data, segm_unsigned, 5)
    assert result.data.dtype == dtype
    assert_equal(result.data, expected.data)
    expected_map = expected._deblend_label_map
    assert result._deblend_label_map.keys() == expected_map.keys()
    for label, children in result._deblend_label_map.items():
        assert children.dtype == dtype
        assert_equal(children, expected_map[label])
    assert result._flags_map == expected._flags_map


def test_deblend_byte_order():
    """
    Test that nonnative byte order data and segmentation images give
    results identical to the native ones.
    """
    data, segm = make_multipeak_source()
    for dtype in ('f4', 'f8'):
        expected = deblend_sources(data.astype(f'<{dtype}'), segm, 5,
                                   contrast=0.01)
        result = deblend_sources(data.astype(f'>{dtype}'), segm, 5,
                                 contrast=0.01)
        assert_equal(result.data, expected.data)

    expected = deblend_sources(data, segm, 5, contrast=0.01)
    segm_be = SegmentationImage(segm.data.astype('>i4'))
    result = deblend_sources(data, segm_be, 5, contrast=0.01)
    assert_equal(result.data, expected.data)


@pytest.mark.parametrize('dtype', ['float64', 'float32', 'int32'])
@pytest.mark.parametrize('mode', ['exponential', 'linear', 'sinh'])
@pytest.mark.parametrize('n_levels', [1, 7, 32])
def test_compute_thresholds_matches_reference(dtype, mode, n_levels):
    """
    Test that the vectorized multithreshold levels are bitwise identical
    to the per-source levels of the reference implementation, including
    the exponential-mode fallback for nonpositive minima and the
    zero-step special case of np.linspace.
    """
    rng = np.random.default_rng(42)
    n_src = 60
    if dtype == 'int32':
        smin = rng.integers(-50, 50, n_src)
        smax = smin + rng.integers(1, 1000, n_src)
    else:
        smin = rng.uniform(-5.0, 5.0, n_src)
        smax = smin + 10.0 ** rng.uniform(-3.0, 3.0, n_src)
        # The subnormal range exercises the zero-step case. It is
        # skipped on platforms where array arithmetic flushes subnormals
        # to zero (e.g., float32 with ARMv7 NEON), which makes the range
        # degenerate.
        subnormal = np.full(16, np.finfo(dtype).smallest_subnormal,
                            dtype=dtype)
        if np.all(subnormal - np.zeros(16, dtype=dtype) > 0):
            smin[1] = 0.0
            smax[1] = subnormal[0]
    smin[0] = 0
    smin = smin.astype(dtype)
    smax = smax.astype(dtype)
    assert np.all(smax > smin)

    thresholds, nonposmin = _compute_thresholds(smin, smax, n_levels,
                                                mode)
    assert thresholds.shape == (n_src, n_levels)
    assert thresholds.dtype == np.float64
    assert thresholds.flags.c_contiguous

    params = _DeblendParams(1, np.ones((3, 3)), n_levels, 0.001, mode)
    segment = np.ones((1, 2), dtype=int)
    for i in range(n_src):
        data = np.array([[smin[i], smax[i]]], dtype=dtype)
        deblender = _SingleSourceDeblender(data, segment, 1, params)
        expected = np.asarray(deblender.compute_thresholds(),
                              dtype=np.float64)
        # Compare the bit patterns, not just the values
        assert_equal(thresholds[i].view(np.int64),
                     expected.view(np.int64))
        assert nonposmin[i] == ('nonposmin' in deblender.warnings)


@pytest.mark.parametrize('dtype', ['float64', 'float32', 'int32'])
def test_source_stats_matches_reference(dtype):
    """
    Test that the compiled per-source minimum, maximum, and flux are
    identical to the reference implementation, with NaN pixels
    excluded, and that the flux agrees with np.nansum.
    """
    data, segm = make_multipeak_source()
    data = data.astype(dtype)
    if dtype != 'int32':
        data[45:48, 40:43] = np.nan
    driver_data = np.ascontiguousarray(data, dtype=np.float64)
    labels = np.asarray(segm.labels, dtype=np.int64)
    slc = segm.slices[0]
    y0 = np.array([slc[0].start], dtype=np.int64)
    y1 = np.array([slc[0].stop], dtype=np.int64)
    x0 = np.array([slc[1].start], dtype=np.int64)
    x1 = np.array([slc[1].stop], dtype=np.int64)
    smin, smax, ssum = deblend_source_stats(driver_data, segm.data,
                                            labels, y0, y1, x0, x1)

    params = _DeblendParams(5, np.ones((3, 3)), 32, 0.001, 'linear')
    deblender = _SingleSourceDeblender(data[slc], segm.data[slc], 1,
                                       params)
    assert smin[0] == deblender.source_min
    assert smax[0] == deblender.source_max
    assert ssum[0] == deblender.source_sum
    values = data[segm.data == 1]
    assert_allclose(ssum[0], np.nansum(values, dtype=np.float64),
                    rtol=1e-12)


def make_packed_pair():
    """
    Return a two-source scene in the packed chunk layout.

    The first source is a blended pair that splits into two markers
    and the second is a single Gaussian that does not split.

    Returns
    -------
    data : 2D `~numpy.ndarray`
        The image.

    segm : `~photutils.segmentation.SegmentationImage`
        The segmentation image.

    bounds : tuple of 1D int64 `~numpy.ndarray`
        The ``(labels, y0, y1, x0, x1)`` arrays of the two sources.

    offsets : 1D intp `~numpy.ndarray`
        The packed region offsets, with one more entry than sources.
    """
    y, x = np.mgrid[0:61, 0:141]
    data = (Gaussian2D(100, 30, 30, 5, 5)(x, y)
            + Gaussian2D(100, 45, 30, 5, 5)(x, y)
            + Gaussian2D(50, 110, 30, 5, 5)(x, y))
    segm = detect_sources(data, 10, 5)
    assert segm.n_labels == 2
    labels = np.asarray(segm.labels, dtype=np.int64)
    y0 = np.array([slc[0].start for slc in segm.slices], dtype=np.int64)
    y1 = np.array([slc[0].stop for slc in segm.slices], dtype=np.int64)
    x0 = np.array([slc[1].start for slc in segm.slices], dtype=np.int64)
    x1 = np.array([slc[1].stop for slc in segm.slices], dtype=np.int64)
    sizes = (y1 - y0) * (x1 - x0)
    offsets = np.concatenate(([0], np.cumsum(sizes))).astype(np.intp)
    return data, segm, (labels, y0, y1, x0, x1), offsets


def run_packed_markers(data, segm, bounds, offsets, *, max_markers=-1):
    """
    Build the markers of a packed two-source scene.

    Returns
    -------
    packed : 1D int32 `~numpy.ndarray`
        The packed marker buffer.

    n_markers : 1D intp `~numpy.ndarray`
        The marker count of each source.

    stats : tuple of 1D float64 `~numpy.ndarray`
        The ``(source_min, source_max, source_sum)`` arrays.
    """
    labels, y0, y1, x0, x1 = bounds
    stats = deblend_source_stats(data, segm.data, labels, y0, y1, x0, x1)
    thresholds, _ = _compute_thresholds(stats[0], stats[1], 32,
                                        'exponential')
    packed = np.zeros(offsets[-1], dtype=np.int32)
    n_markers = deblend_markers_chunk(data, segm.data, labels, y0, y1, x0,
                                      x1, thresholds, packed, offsets[:-1],
                                      n_pixels=5, connectivity=8,
                                      max_markers=max_markers)
    return packed, n_markers, stats


@pytest.mark.parametrize('contrast', [0.001, 0.6])
def test_contrast_chunk_packed_buffer(contrast):
    """
    Test that the chunk contrast kernel relabels the packed region of a
    source that deblends with consecutive labels covering its segment,
    zeros the region of a source that collapses to one basin, and skips
    the sources with fewer than two markers.
    """
    data, segm, bounds, offsets = make_packed_pair()
    labels, y0, y1, x0, x1 = bounds
    packed, n_markers, (smin, _, ssum) = run_packed_markers(
        data, segm, bounds, offsets)
    assert_equal(n_markers, [2, 0])
    packed[offsets[1]:offsets[2]] = 7  # skipped regions are untouched

    n_labels = deblend_contrast_chunk(data, segm.data, labels, y0, y1, x0,
                                      x1, packed, offsets[:-1], n_markers,
                                      connectivity=8, contrast=contrast,
                                      source_sum=ssum, source_min=smin,
                                      apply_contrast=True)
    region0 = packed[offsets[0]:offsets[1]]
    segment0 = (segm.data[y0[0]:y1[0], x0[0]:x1[0]] == labels[0]).ravel()
    if contrast == 0.6:
        # Both basins hold about half the flux, so the fainter one is
        # removed and the source is left with a single basin
        assert_equal(n_labels, [1, 0])
        assert not region0.any()
    else:
        assert_equal(n_labels, [2, 0])
        assert_equal(np.unique(region0), [0, 1, 2])
        assert_equal(region0 > 0, segment0)
    assert_equal(packed[offsets[1]:offsets[2]], 7)


@pytest.mark.parametrize('dtype', [np.int32, np.int64])
def test_write_deblended_labels(dtype):
    """
    Test that the write-out kernel adds the per-source offset to the
    nonzero packed labels of the sources with two or more labels and
    leaves every other pixel and source untouched.
    """
    segm_out = np.full((4, 6), 9, dtype=dtype)
    y0 = np.array([0, 2], dtype=np.int64)
    y1 = np.array([2, 4], dtype=np.int64)
    x0 = np.array([1, 3], dtype=np.int64)
    x1 = np.array([4, 6], dtype=np.int64)
    region0 = np.array([[1, 0, 2],
                        [1, 2, 0]], dtype=np.int32)
    region1 = np.array([[1, 1, 1],
                        [0, 0, 1]], dtype=np.int32)
    packed = np.concatenate((region0.ravel(), region1.ravel()))
    starts = np.array([0, region0.size], dtype=np.intp)
    n_labels = np.array([2, 1], dtype=np.intp)
    label_offsets = np.array([10, 20], dtype=np.int64)

    write_deblended_labels(segm_out, packed, starts, y0, y1, x0, x1,
                           n_labels, label_offsets)
    expected = np.full((4, 6), 9, dtype=dtype)
    expected[0, 1] = 11
    expected[0, 3] = 12
    expected[1, 1] = 11
    expected[1, 2] = 12
    assert_equal(segm_out, expected)
    assert segm_out.dtype == dtype


@pytest.mark.parametrize('dtype', [np.int32, np.int64])
def test_relabel_kernels(dtype):
    """
    Test that the relabel kernels mark the labels that are present and
    rewrite the array in place through the relabeling map.
    """
    segm = np.array([[0, 5, 5, 0],
                     [9, 0, 2, 2],
                     [9, 9, 0, 5]], dtype=dtype)
    present = np.zeros(11, dtype=np.uint8)
    present[7] = 1  # the elements of absent labels are left unchanged
    find_present_labels(segm, present)
    assert_equal(np.flatnonzero(present), [0, 2, 5, 7, 9])

    relabel_map = np.zeros(11, dtype=np.int64)
    relabel_map[[2, 5, 9]] = [1, 2, 3]
    expected = relabel_map[segm]
    apply_relabel_map(segm, relabel_map)
    assert_equal(segm, expected)
    assert segm.dtype == dtype

    # empty arrays are accepted
    empty = np.zeros((0, 4), dtype=dtype)
    find_present_labels(empty, present)
    apply_relabel_map(empty, relabel_map)


@pytest.mark.parametrize('dtype', [np.int32, np.int64])
@pytest.mark.parametrize('value', [-1, 4])
def test_relabel_kernels_invalid_values(dtype, value):
    """
    Test that the relabel kernels raise an error for a label that
    cannot index the per-label array.
    """
    segm = np.array([[0, 1], [value, 3]], dtype=dtype)

    match = 'segm contains a value outside the range of present'
    with pytest.raises(ValueError, match=match):
        find_present_labels(segm, np.zeros(4, dtype=np.uint8))
    match = 'present must not be empty'
    with pytest.raises(ValueError, match=match):
        find_present_labels(segm, np.zeros(0, dtype=np.uint8))

    match = 'segm contains a value outside the range of relabel_map'
    with pytest.raises(ValueError, match=match):
        apply_relabel_map(segm, np.arange(4, dtype=np.int64))
    match = 'relabel_map must not be empty'
    with pytest.raises(ValueError, match=match):
        apply_relabel_map(segm, np.zeros(0, dtype=np.int64))


@pytest.mark.parametrize('dtype', [np.int32, np.int64])
@pytest.mark.parametrize('n_threads', [1, 2, 3, 8, 50])
def test_relabel_consecutive(dtype, n_threads):
    """
    Test that the in-place consecutive relabeling matches the NumPy
    relabeling map for any number of threads, including more threads
    than image rows.
    """
    rng = np.random.default_rng(0)
    labels = np.array([0, 0, 0, 3, 4, 17, 250, 251, 999])
    segm = rng.choice(labels, size=(31, 40)).astype(dtype)
    expected_map = _create_relabel_map(segm)
    expected = expected_map[segm]

    relabel_map = _relabel_consecutive(segm, 1200, n_threads)
    assert_equal(segm, expected)
    assert segm.dtype == dtype
    assert_equal(relabel_map[:1000], expected_map)
    assert_equal(relabel_map[1000:], 0)

    # Consecutive labels are left unchanged
    original = segm.copy()
    assert _relabel_consecutive(segm, 1200, n_threads) is None
    assert_equal(segm, original)

    # An array with no labels is left unchanged
    zeros = np.zeros((5, 4), dtype=dtype)
    assert _relabel_consecutive(zeros, 10, n_threads) is None
    assert_equal(zeros, 0)


@pytest.mark.parametrize('n_threads', [1, 4])
def test_relabel_nonconsecutive_input(n_threads):
    """
    Test that deblending relabels a segmentation image with
    nonconsecutive input labels identically to relabeling the
    nonrelabeled result.
    """
    data, segm = make_multipeak_source()
    segm_data = segm.data.copy()
    segm_data[segm_data > 0] = 1000
    segm_data[0:3, 0:3] = 40
    segm = SegmentationImage(segm_data)

    raw = deblend_sources(data, segm, 5, relabel=False,
                          n_threads=n_threads)
    result = deblend_sources(data, segm, 5, n_threads=n_threads)
    relabel_map = _create_relabel_map(raw.data)
    assert_equal(result.data, relabel_map[raw.data])
    assert result.is_consecutive
    assert result.data.dtype == segm_data.dtype
    result_map = result.parent_to_deblended_labels
    for parent, children in raw.parent_to_deblended_labels.items():
        assert_equal(result_map[parent], relabel_map[children])


@pytest.mark.parametrize('n_threads', [1, 4])
def test_relabel_large_labels(n_threads, monkeypatch):
    """
    Test that an image with labels too large for the compiled relabeling
    is relabeled with the sort-based method, giving the same result as
    the same image with small labels.
    """
    data, segm = make_multipeak_source()
    expected = deblend_sources(data, segm, 5, n_threads=n_threads)

    offset = 70000  # above the limit for an image of this size
    segm_data = np.where(segm.data > 0, segm.data + offset, 0)
    segm_large = SegmentationImage(segm_data)

    def fail(*args, **kwargs):  # noqa: ARG001
        msg = 'the compiled relabeling must not be used'
        raise AssertionError(msg)

    # The patch is undone at the end of each run so that the expected
    # result above is always computed with the compiled relabeling.
    with monkeypatch.context() as mp:
        mp.setattr(deblend_module, '_relabel_consecutive', fail)
        result = deblend_sources(data, segm_large, 5, n_threads=n_threads)
        assert_equal(result.data, expected.data)
        assert result.data.dtype == segm_data.dtype
        children = result.parent_to_deblended_labels[1 + offset]
        assert_equal(children, result.labels)
        assert children.dtype == segm_data.dtype

        raw = deblend_sources(data, segm_large, 5, relabel=False,
                              n_threads=n_threads)
        assert_equal(raw.labels,
                     offset + 1 + np.arange(1, raw.n_labels + 1))


def test_relabel_large_labels_no_deblending(monkeypatch):
    """
    Test the sort-based relabeling of an image whose labels are already
    consecutive because no source was deblended.

    Consecutive labels too large for the compiled relabeling need an
    image with millions of pixels, so the label limit is patched
    instead.
    """
    data = Gaussian2D(10, 15, 15, 3, 3)(*np.mgrid[0:31, 0:31])
    segm_data = np.zeros(data.shape, dtype=int)
    segm_data[5:26, 5:26] = 1
    segm = SegmentationImage(segm_data)

    monkeypatch.setattr(deblend_module, '_max_dense_label', lambda _: 0)
    result = deblend_sources(data, segm, 5, relabel=True)
    assert_equal(result.data, segm_data)
    assert result.parent_to_deblended_labels == {}


def test_chunk_kernels_validate_inputs():
    """
    Test that the chunk kernels reject per-source arrays with the wrong
    length and a packed buffer that is too small for the regions.
    """
    data, segm, bounds, offsets = make_packed_pair()
    labels, y0, y1, x0, x1 = bounds
    packed, n_markers, (smin, smax, ssum) = run_packed_markers(
        data, segm, bounds, offsets)
    thresholds, _ = _compute_thresholds(smin, smax, 32, 'exponential')
    starts = offsets[:-1]
    short = starts[:1]
    small = packed[:-1]
    n_labels = np.array([2, 0], dtype=np.intp)
    label_offsets = np.zeros(2, dtype=np.int64)
    segm_out = segm.data.copy()

    match_len = 'one entry per source'
    match_size = 'packed is too small'
    with pytest.raises(ValueError, match=match_len):
        deblend_markers_chunk(data, segm.data, labels, y0, y1, x0, x1,
                              thresholds, packed, short, n_pixels=5,
                              connectivity=8, max_markers=-1)
    with pytest.raises(ValueError, match=match_size):
        deblend_markers_chunk(data, segm.data, labels, y0, y1, x0, x1,
                              thresholds, small, starts, n_pixels=5,
                              connectivity=8, max_markers=-1)
    with pytest.raises(ValueError, match=match_len):
        deblend_contrast_chunk(data, segm.data, labels, y0, y1, x0, x1,
                               packed, short, n_markers, connectivity=8,
                               contrast=0.001, source_sum=ssum,
                               source_min=smin, apply_contrast=True)
    with pytest.raises(ValueError, match=match_size):
        deblend_contrast_chunk(data, segm.data, labels, y0, y1, x0, x1,
                               small, starts, n_markers, connectivity=8,
                               contrast=0.001, source_sum=ssum,
                               source_min=smin, apply_contrast=True)
    with pytest.raises(ValueError, match=match_len):
        write_deblended_labels(segm_out, packed, short, y0, y1, x0, x1,
                               n_labels, label_offsets)
    with pytest.raises(ValueError, match=match_size):
        write_deblended_labels(segm_out, small, starts, y0, y1, x0, x1,
                               n_labels, label_offsets)


def test_source_stats_all_nan():
    """
    Test that a segment without any finite pixel has NaN extrema and
    zero flux in both the compiled stats kernel and the reference
    implementation, and that deblend_sources leaves it unchanged.
    """
    data = np.full((3, 4), np.nan)
    segment = np.ones((3, 4), dtype=np.int32)
    labels = np.array([1], dtype=np.int64)
    smin, smax, ssum = deblend_source_stats(data, segment, labels,
                                            np.array([0], dtype=np.int64),
                                            np.array([3], dtype=np.int64),
                                            np.array([0], dtype=np.int64),
                                            np.array([4], dtype=np.int64))
    assert np.isnan(smin[0])
    assert np.isnan(smax[0])
    assert ssum[0] == 0.0

    params = _DeblendParams(1, np.ones((3, 3)), 32, 0.001, 'linear')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        deblender = _SingleSourceDeblender(data, segment, 1, params)
    assert np.isnan(deblender.source_min)
    assert np.isnan(deblender.source_max)
    assert deblender.source_sum == 0.0

    segm = SegmentationImage(segment)
    result = deblend_sources(data, segm, 1)
    assert_equal(result.data, segment)
    assert result.parent_to_deblended_labels == {}


def test_markers_chunk_packed_buffer():
    """
    Test that the marker kernel writes each source's markers into its
    packed region, leaves the regions of sources that do not split or
    that exceed max_markers at zero, and reports the marker counts.
    """
    data, segm, bounds, offsets = make_packed_pair()
    packed, n_markers, _ = run_packed_markers(data, segm, bounds, offsets)
    assert_equal(n_markers, [2, 0])
    region0 = packed[offsets[0]:offsets[1]]
    region1 = packed[offsets[1]:offsets[2]]
    assert_equal(np.unique(region0), [0, 1, 2])
    assert not region1.any()

    # A limit below the marker count leaves the region zero but still
    # reports the count
    packed, n_markers, _ = run_packed_markers(data, segm, bounds, offsets,
                                              max_markers=1)
    assert_equal(n_markers, [2, 0])
    assert not packed.any()


@pytest.mark.parametrize('dtype', ['float64', 'float32'])
@pytest.mark.parametrize('connectivity', [8, 4])
@pytest.mark.parametrize(
    ('scene', 'contrast'),
    [('multipeak', 0.0), ('multipeak', 0.001), ('multipeak', 0.01),
     ('multipeak', 0.1), ('hierarchical', 0.001),
     ('hierarchical', 0.05), ('negmin', 0.01), ('discrete', 0.01),
     ('discrete', 0.03), ('discrete', 0.05), ('quantized', 0.001),
     ('quantized', 0.01)])
def test_saddle_markers_match_reference(dtype, connectivity, scene,
                                        contrast):
    """
    Test that the compiled saddle-criterion marker selection matches
    the per-level reference implementation, including nested splits,
    dissolving below-contrast siblings, the sinh fallback for negative
    minima, both connectivities, float32 data, and data with empty
    threshold levels (discrete values and coarse quantization), where
    a branch must be evaluated at the level above its junction rather
    than at the top of its unchanged range of levels.
    """
    y, x = np.mgrid[0:101, 0:101]
    mode = 'exponential'
    if scene == 'hierarchical':
        data = (Gaussian2D(1.0, 50, 50, 30, 30)(x, y)
                + Gaussian2D(100, 35, 50, 3, 3)(x, y)
                + Gaussian2D(80, 45, 50, 3, 3)(x, y)
                + Gaussian2D(60, 70, 50, 3, 3)(x, y))
    elif scene == 'discrete':
        # A pedestal with two stepped blocks. Most of the linear levels
        # between the steps are empty
        data = np.zeros((41, 41))
        data[2:39, 2:39] = 1.0
        for cy, cx in ((12, 12), (28, 28)):
            data[cy - 2:cy + 3, cx - 2:cx + 3] = 6.0
            data[cy - 1:cy + 2, cx - 1:cx + 2] = 10.0
        mode = 'linear'
    elif scene == 'quantized':
        data = make_marker_test_image('quantized')
    else:
        data, _ = make_multipeak_source()
    threshold = 0.5
    if scene == 'negmin':
        data = data - 5.0
        threshold = -4.5
    data = data.astype(dtype)

    footprint = _make_binary_structure(2, connectivity)
    with warnings.catch_warnings():
        # The negmin scene uses a negative threshold on purpose
        warnings.filterwarnings('ignore', 'threshold is negative',
                                AstropyUserWarning)
        segm = detect_sources(data, threshold, 5,
                              connectivity=connectivity)

    slc = segm.slices[0]
    cutout = data[slc]

    params = _DeblendParams(5, footprint, 32, contrast, mode, 'saddle')
    deblender = _SingleSourceDeblender(cutout, segm.data[slc], 1,
                                       params)
    expected = deblender.make_markers()
    thresholds = deblender.compute_thresholds()

    y0 = np.array([slc[0].start], dtype=np.int64)
    y1 = np.array([slc[0].stop], dtype=np.int64)
    x0 = np.array([slc[1].start], dtype=np.int64)
    x1 = np.array([slc[1].stop], dtype=np.int64)
    thresholds_2d = np.ascontiguousarray(thresholds[None, :],
                                         dtype=np.float64)
    limit = deblender.contrast * float(deblender.source_sum)
    packed = np.zeros(cutout.size, dtype=np.int32)
    starts = np.zeros(1, dtype=np.intp)
    n_markers = deblend_markers_chunk(
        np.ascontiguousarray(data), segm.data,
        np.array([1], dtype=np.int64), y0, y1, x0, x1, thresholds_2d,
        packed, starts, n_pixels=5, connectivity=connectivity,
        max_markers=-1, saddle_limits=np.array([limit], dtype=np.float64))
    result = None
    if n_markers[0] >= 2:
        result = packed.reshape(cutout.shape)

    if expected is None or result is None:
        assert expected is None
        assert result is None
    else:
        assert_equal(result, expected)


def test_contrast_method_invalid():
    """
    Test that an invalid contrast_method raises a ValueError.
    """
    data, segm = make_multipeak_source()
    match = 'contrast_method must be None, .basin., or .saddle.'
    with pytest.raises(ValueError, match=match):
        deblend_sources(data, segm, 5, contrast_method='invalid')


def test_contrast_method_default():
    """
    Test that the default contrast_method of None currently resolves
    to the 'basin' method.
    """
    data, segm = make_multipeak_source()
    result_default = deblend_sources(data, segm, 5, contrast=0.1)
    result_basin = deblend_sources(data, segm, 5, contrast=0.1,
                                   contrast_method='basin')
    assert_equal(result_default.data, result_basin.data)


@pytest.mark.thread_unsafe(reason='unittest.mock.patch affects all threads')
def test_saddle_deblend():
    """
    Test deblending with the saddle contrast criterion through the
    public API, including a source that does not split, the parent
    label map, the deblended flags, and thread-count invariance.

    The label counts are regression pins for the multipeak scene (its
    watershed basin flux fractions are about 0.061, 0.062, 0.225, and
    0.652). The results are also compared with the pure-Python
    reference path.
    """
    y, x = np.mgrid[0:101, 0:181]
    data, _ = make_multipeak_source()
    image = np.zeros((101, 181))
    image[:, :101] = data
    image += Gaussian2D(10, 150, 50, 4, 4)(x, y)  # lone source
    segm = detect_sources(image, 0.5, 5)
    assert segm.n_labels == 2

    result = deblend_sources(image, segm, 5, contrast=0.001,
                             contrast_method='saddle')
    assert result.n_labels == 5
    assert_equal(result.parent_to_deblended_labels, {1: [2, 3, 4, 5]})
    assert np.count_nonzero(result.flags
                            & SEGMENTATION_FLAGS.DEBLENDED) == 4

    # Higher contrast drops the faint basins entirely (they cannot
    # combine and survive, as there is no removal iteration).
    result2 = deblend_sources(image, segm, 5, contrast=0.1,
                              contrast_method='saddle')
    assert result2.n_labels == 3

    result3 = deblend_sources(image, segm, 5, contrast=0.001,
                              contrast_method='saddle', n_threads=4)
    assert_equal(result3.data, result.data)

    with patch.object(deblend_module, '_deblend_sources_chunk',
                      python_deblend_chunk):
        expected = deblend_sources(image, segm, 5, contrast=0.001,
                                   contrast_method='saddle')
        expected2 = deblend_sources(image, segm, 5, contrast=0.1,
                                    contrast_method='saddle')
    assert_equal(result.data, expected.data)
    assert_equal(result2.data, expected2.data)


def test_nonposmin_fallback_sinh():
    """
    Test that the non-positive-minimum fallback uses sinh mode.

    The sinh spacing keeps the threshold levels concentrated near the
    source minimum, recovering a faint companion of a bright source that
    the linear spacing misses.
    """
    y, x = np.mgrid[0:61, 0:81]
    data = (Gaussian2D(1000, 36, 30, 1.7, 1.7)(x, y)
            + Gaussian2D(20, 44, 30, 1.7, 1.7)(x, y) - 1.2)
    with warnings.catch_warnings():
        # The negative threshold is the point of the test
        warnings.filterwarnings('ignore', 'threshold is negative',
                                AstropyUserWarning)
        segm = detect_sources(data, -0.2, 5)
    assert segm.n_labels == 1

    match = 'The deblending mode of one or more source labels'
    with pytest.warns(DeblendWarning, match=match):
        result = deblend_sources(data, segm, 5, mode='exponential',
                                 contrast=1e-6)
    assert result.n_labels == 2
    assert_equal(result.info['non_positive_min_labels'], [1])
    bit = SEGMENTATION_FLAGS.DEBLEND_NON_POSITIVE_MIN
    assert_equal(result.flags & bit, [bit, bit])

    # The linear mode does not recover this companion, so the sinh
    # fallback is a real sensitivity improvement over the previous
    # linear fallback.
    result_linear = deblend_sources(data, segm, 5, mode='linear',
                                    contrast=1e-6)
    assert result_linear.n_labels == 1


@pytest.mark.thread_unsafe(reason='unittest.mock.patch affects all threads')
def test_python_path_connectivity_mismatch():
    """
    Test that the pure-Python reference path raises the same error
    as the compiled contrast loop when the detection and deblending
    connectivities differ.
    """
    data = np.zeros((51, 51))
    data[15:36, 15:36] = 10.0
    data[14, 36] = 1.0
    data[13, 37] = 10
    data[14, 14] = 5.0
    data[13, 13] = 10.0
    data[36, 14] = 10.0
    data[37, 13] = 10.0
    data[36, 36] = 10.0
    data[37, 37] = 10.0
    segm = detect_sources(data, 0.1, 1, connectivity=8)
    match = 'Deblending failed for source'
    with (patch.object(deblend_module, '_deblend_sources_chunk',
                       python_deblend_chunk),
          pytest.raises(ValueError, match=match)):
        deblend_sources(data, segm, 1, mode='linear', connectivity=4)


def make_multipeak_source():
    """
    Return the image and segmentation image for a single connected
    source with peaks spanning a wide range of basin fluxes.

    The watershed basin flux fractions are approximately 0.061, 0.062,
    0.225, and 0.652, so the contrast keyword controls how many of the
    faintest basins fail the contrast criterion.

    Returns
    -------
    data : 2D `~numpy.ndarray`
        The image.

    segm : `~photutils.segmentation.SegmentationImage`
        The segmentation image containing a single label.
    """
    y, x = np.mgrid[0:101, 0:101]
    envelope = Gaussian2D(1.0, 50, 50, 30, 30)
    g_bright = Gaussian2D(100, 40, 50, 3, 3)
    g_medium = Gaussian2D(30, 68, 50, 3, 3)
    g_faint1 = Gaussian2D(3.0, 50, 30, 3, 3)
    g_faint2 = Gaussian2D(4.0, 50, 72, 3, 3)
    data = (envelope(x, y) + g_bright(x, y) + g_medium(x, y)
            + g_faint1(x, y) + g_faint2(x, y))
    segm = detect_sources(data, 0.5, 5)
    return data, segm


@pytest.mark.parametrize(('contrast', 'n_labels'),
                         [(0.0, 4), (0.07, 2), (0.15, 2), (0.35, 1)])
def test_contrast_removal(contrast, n_labels):
    """
    Test the below-contrast marker removal over a range of contrasts.

    The contrast=0.15 case removes the two faintest basins together
    (their total flux fraction is below both the contrast and the
    next-faintest basin flux), the contrast=0.07 case removes the same
    two basins one at a time (their total is above the contrast),
    and the contrast=0.35 case removes all but one basin so that no
    deblending occurs.
    """
    data, segm = make_multipeak_source()
    result = deblend_sources(data, segm, 5, contrast=contrast)
    assert result.n_labels == n_labels
    assert_equal(np.nonzero(segm.data), np.nonzero(result.data))
    if n_labels > 1:
        assert_equal(result.parent_to_deblended_labels,
                     {1: list(range(1, n_labels + 1))})
    else:
        assert_equal(result.parent_to_deblended_labels, {})


def test_n_markers_fallback():
    """
    Test that if there are too many markers, a warning is raised.
    """
    size = 51
    data1 = np.resize([0, 0, 1, 1], size)
    data1 = np.abs(data1 - np.atleast_2d(data1).T) + 2

    for i in range(size):
        if i % 2 == 0:
            data1[i, :] = 1
            data1[:, i] = 1

    data = np.zeros((101, 101))
    data[25:25 + size, 25:25 + size] = data1
    data[50:60, 50:60] = 10.0

    segm = detect_sources(data, 0.01, 10)
    match = 'The deblending mode of one or more source labels from the'
    with pytest.warns(DeblendWarning, match=match):
        segm2 = deblend_sources(data, segm, 1, mode='exponential')
    assert segm2.info['too_many_markers_labels'][0] == 1


def test_flags_n_markers_fallback():
    """
    Test that the n_markers fallback flag is set on the output
    sources produced from the affected input label.
    """
    size = 51
    data1 = np.resize([0, 0, 1, 1], size)
    data1 = np.abs(data1 - np.atleast_2d(data1).T) + 2

    for i in range(size):
        if i % 2 == 0:
            data1[i, :] = 1
            data1[:, i] = 1

    data = np.zeros((101, 101))
    data[25:25 + size, 25:25 + size] = data1
    data[50:60, 50:60] = 10.0

    segm = detect_sources(data, 0.01, 10)
    match = 'The deblending mode of one or more source labels'
    with pytest.warns(DeblendWarning, match=match):
        segm2 = deblend_sources(data, segm, 1, mode='exponential')

    bit = SEGMENTATION_FLAGS.DEBLEND_TOO_MANY_MARKERS
    flagged = segm2.labels[(segm2.flags & bit) > 0]
    assert len(flagged) > 0
    # Every flagged label traces back to input label 1
    if 1 in segm2.parent_to_deblended_labels:
        assert_equal(np.sort(flagged),
                     np.sort(segm2.parent_to_deblended_labels[1]))
    else:
        assert_equal(flagged, [1])


@pytest.mark.parametrize('relabel', [True, False])
def test_flags_fallback_without_deblending(relabel):
    """
    Test that a fallback parent that did not split still gets the
    fallback flag on its output label, with and without relabeling.
    """
    # Three well-separated, nondeblendable sources with a negative
    # minimum (to trigger the nonposmin fallback). The middle label is
    # removed after detection so the remaining input labels (1 and 3)
    # are nonconsecutive, exercising the relabel-map translation path
    # when relabel=True.
    g1 = Gaussian2D(100, 25, 25, 3, 3)
    g2 = Gaussian2D(100, 50, 50, 3, 3)
    g3 = Gaussian2D(100, 75, 75, 3, 3)
    yy, xx = np.mgrid[0:101, 0:101]
    data = g1(xx, yy) + g2(xx, yy) + g3(xx, yy) - 20.0

    segm = detect_sources(data + 20.0, 10, 5)
    assert_equal(segm.labels, [1, 2, 3])
    segm.remove_label(2, relabel=False)
    assert_equal(segm.labels, [1, 3])

    match = 'The deblending mode of one or more source labels'
    with pytest.warns(DeblendWarning, match=match):
        segm2 = deblend_sources(data, segm, 5,
                                relabel=relabel)

    bit = SEGMENTATION_FLAGS.DEBLEND_NON_POSITIVE_MIN
    # Both remaining sources fell back (both have negative minima).
    # Neither splits, so each output label carries the fallback bit
    # but not the deblended bit
    assert_equal(segm2.flags & bit, [bit] * segm2.n_labels)
    assert_equal(segm2.flags & SEGMENTATION_FLAGS.DEBLENDED,
                 [0] * segm2.n_labels)


def test_nonposmin_astropy_user_warning():
    """
    Test that the nonposmin warning is caught as an
    AstropyUserWarning, checking that DeblendWarning is a subclass of
    it so that existing warning filters continue to work.
    """
    g1 = Gaussian2D(100, 50, 50, 8, 8)
    g2 = Gaussian2D(100, 35, 50, 8, 8)
    yy, xx = np.mgrid[0:101, 0:101]
    data = g1(xx, yy) + g2(xx, yy) - 20  # negative values

    segm = detect_sources(data + 20, 10, 5)  # detect sources on positive data
    match = 'The deblending mode of one or more source labels from the'
    with pytest.warns(AstropyUserWarning, match=match):
        segm2 = deblend_sources(data, segm, 5)
    assert 'non_positive_min_labels' in segm2.info
    assert np.all(segm2.flags
                  & SEGMENTATION_FLAGS.DEBLEND_NON_POSITIVE_MIN)


@pytest.mark.thread_unsafe(reason='unittest.mock.patch affects all threads')
def test_n_markers_fallback_returns_none():
    """
    Test that deblend_source returns None when make_markers returns
    None on the linear-mode fallback (second attempt after >200
    markers).
    """
    # Create a source with varying data values so source_min != source_max
    data = np.ones((20, 20)) * 10.0
    data[5:15, 5:15] = 50.0
    data[8:12, 8:12] = 100.0  # peak in center
    segment = np.zeros((20, 20), dtype=int)
    segment[5:15, 5:15] = 1

    deblend_params = _DeblendParams(5, np.ones((3, 3)), 32, 0.001,
                                    'exponential')

    deblender = _SingleSourceDeblender(data, segment, 1, deblend_params)

    call_count = [0]

    def mock_make_markers():
        call_count[0] += 1
        if call_count[0] == 1:
            # First call: return markers with > 200 labels
            markers = np.zeros((20, 20), dtype=int)
            for i in range(201):
                r, c = divmod(i, 20)
                if r < 20 and c < 20:
                    markers[r, c] = i + 1
            return markers
        # Second call (linear fallback): return None
        return None

    with patch.object(deblender, 'make_markers', mock_make_markers):
        result = deblender.deblend_source()

    assert result is None


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('contrast_method', ['basin', 'saddle'])
@pytest.mark.parametrize('n_threads', [1, 2])
def test_read_only_inputs(dtype, contrast_method, n_threads):
    """
    Regression test that read-only (nonwritable) input arrays are
    accepted, are not modified, and give results identical to writable
    arrays.
    """
    data, segm = make_multipeak_source()
    data = data.astype(dtype)
    segm_data = segm.data.copy()
    arrays = (data, segm_data)
    originals = [arr.copy() for arr in arrays]

    def compute():
        return deblend_sources(data, SegmentationImage(segm_data), 5,
                               contrast=0.01,
                               contrast_method=contrast_method,
                               n_threads=n_threads).data

    expected = compute()
    assert expected.max() > 1
    for arr in arrays:
        arr.setflags(write=False)
    result = compute()

    assert_equal(result, expected)
    for arr, original in zip(arrays, originals, strict=True):
        assert_equal(arr, original)


@pytest.mark.parametrize('relabel', [True, False])
def test_huge_labels(relabel):
    """
    Regression test that an image with huge label values is deblended
    with memory set by the number of labels, giving the same segments
    as the same image with ordinary labels.
    """
    data, segm = make_multipeak_source()
    offset = 2**40
    huge = np.where(segm.data > 0, segm.data.astype(np.int64) + offset, 0)
    segm_huge = SegmentationImage(huge)

    expected = deblend_sources(data, segm, 5, relabel=relabel)
    result = deblend_sources(data, segm_huge, 5, relabel=relabel)
    assert result.n_labels == expected.n_labels > 1
    assert_equal(result.areas, expected.areas)
    assert result.slices == expected.slices
    if relabel:
        assert_equal(result.data, expected.data)
    else:
        assert_equal(result.labels,
                     expected.labels.astype(np.int64) + offset)
    children = result.parent_to_deblended_labels[1 + offset]
    assert_equal(children, result.labels)
    assert_equal(result.flags, expected.flags)


@pytest.mark.parametrize('dtype', ['>i4', '>i8', '>u8'])
@pytest.mark.parametrize('offset', [0, 10**6])
@pytest.mark.parametrize('relabel', [True, False])
def test_non_native_byte_order(dtype, offset, relabel):
    """
    Test that a segmentation image with a nonnative byte order, such
    as one read from a FITS file, is deblended to an image with the
    same dtype, for small and large labels.
    """
    data, segm = make_multipeak_source()
    dtype = np.dtype(dtype)
    segm_data = np.where(segm.data > 0, segm.data.astype(np.int64) + offset,
                         0).astype(dtype)

    expected = deblend_sources(data, segm, 5, relabel=relabel)
    result = deblend_sources(data, SegmentationImage(segm_data), 5,
                             relabel=relabel)
    assert result.data.dtype == dtype
    assert result.data.dtype.byteorder == dtype.byteorder
    assert result.labels.dtype.byteorder == dtype.byteorder
    assert result.n_labels == expected.n_labels > 1
    assert_equal(result.areas, expected.areas)
    assert result.slices == expected.slices
