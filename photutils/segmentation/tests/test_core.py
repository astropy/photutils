# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the core module.
"""

import sys
import threading
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property, partial
from unittest.mock import PropertyMock, patch

import numpy as np
import pytest
from astropy.utils.exceptions import AstropyUserWarning
from astropy.utils.masked import Masked
from numpy.testing import assert_allclose, assert_equal
from scipy.ndimage import find_objects

import photutils.segmentation.core as segm_core
from photutils.aperture import BoundingBox
from photutils.segmentation._label_stats import label_stats
from photutils.segmentation.core import Segment, SegmentationImage
from photutils.segmentation.deblend import deblend_sources
from photutils.segmentation.detect import detect_sources
from photutils.utils import circular_footprint, make_random_cmap
from photutils.utils._optional_deps import (HAS_MATPLOTLIB, HAS_RASTERIO,
                                            HAS_REGIONS, HAS_SHAPELY)
from photutils.utils.exceptions import PhotutilsDeprecationWarning


@pytest.fixture
def segm_data():
    """
    Reusable 6x6 segmentation data array.
    """
    return np.array([[1, 1, 0, 0, 4, 4],
                     [0, 0, 0, 0, 0, 4],
                     [0, 0, 3, 3, 0, 0],
                     [7, 0, 0, 0, 0, 5],
                     [7, 7, 0, 5, 5, 5],
                     [7, 7, 0, 0, 5, 5]])


class TestSegmentationImage:
    @pytest.fixture(autouse=True)
    def setup(self, segm_data):
        self.data = segm_data
        self.segm = SegmentationImage(self.data)

    def test_array(self):
        """
        Test array.
        """
        assert_allclose(self.segm.data, self.segm.__array__())

    def test_array_copy(self):
        """
        Test the copy and dtype keywords of __array__.
        """
        segm = SegmentationImage(self.data.copy())
        assert np.asarray(segm) is segm.data
        assert np.shares_memory(np.array(segm, copy=False), segm.data)
        assert np.shares_memory(np.array(segm, copy=None), segm.data)

        for arr in (np.array(segm), np.array(segm, copy=True)):
            assert not np.shares_memory(arr, segm.data)
            assert_equal(arr, segm.data)

        arr = np.asarray(segm, dtype=float)
        assert arr.dtype == float
        assert_equal(arr, segm.data)

    def test_copy(self):
        """
        Test copy.
        """
        segm = SegmentationImage(self.data.copy())
        segm2 = segm.copy()
        assert segm.data is not segm2.data
        assert segm.labels is not segm2.labels
        segm.data[0, 0] = 100.0
        assert segm.data[0, 0] != segm2.data[0, 0]

    def test_slicing(self):
        """
        Test slicing.
        """
        segm2 = self.segm[1:5, 2:5]
        assert segm2.shape == (4, 3)
        assert_equal(segm2.labels, [3, 5])
        assert segm2.data.sum() == 16

        match = 'is not a valid 2D slice object'
        with pytest.raises(TypeError, match=match):
            self.segm[1]
        with pytest.raises(TypeError, match=match):
            self.segm[1:10]

        match = 'The sliced result is empty'
        with pytest.raises(ValueError, match=match):
            self.segm[1:1, 2:4]
        with pytest.raises(ValueError, match=match):
            self.segm[5:2, 0:3]

    def test_data_all_zeros(self):
        """
        Test data all zeros.
        """
        data = np.zeros((5, 5), dtype=int)
        segm = SegmentationImage(data)
        assert segm.max_label == 0
        assert not segm.is_consecutive
        assert segm.cmap is None
        match = 'Cannot relabel a segmentation image with no nonzero labels'
        with pytest.warns(AstropyUserWarning, match=match):
            segm.relabel_consecutive()

    def test_data_reassignment(self):
        """
        Test data reassignment.
        """
        segm = SegmentationImage(self.data.copy())
        segm.data = self.data[0:3, :].copy()
        assert_equal(segm.labels, [1, 3, 4])

    def test_labels_and_areas_seeded_together(self):
        """
        Test that assigning data seeds both labels and areas from a
        single pass, without computing either on demand.
        """
        segm = SegmentationImage(self.data.copy())
        assert 'labels' in segm.__dict__
        assert 'areas' in segm.__dict__
        assert_equal(segm.labels, [1, 3, 4, 5, 7])
        assert_equal(segm.areas, [2, 2, 3, 6, 5])

    def test_areas_computed_when_not_seeded(self):
        """
        Test that areas fall back to on-demand computation when they
        are not seeded, and match the seeded values.
        """
        segm = SegmentationImage(self.data.copy())
        expected = segm.areas.copy()

        segm2 = SegmentationImage._from_data(self.data.copy())
        assert 'areas' not in segm2.__dict__
        assert_equal(segm2.areas, expected)
        assert 'areas' in segm2.__dict__  # now cached

    def test_labels_independent_of_slices_access(self):
        """
        Test that labels do not depend on whether slices have been
        accessed.
        """
        segm1 = SegmentationImage(self.data.copy())
        segm2 = SegmentationImage._from_data(self.data.copy())
        _ = segm2.slices
        assert_equal(segm1.labels, segm2.labels)

    def test_remove_masked_labels_partial_overlap(self):
        """
        Test remove_masked_labels for both partial_overlap settings.
        """
        mask = np.zeros(self.data.shape, dtype=bool)
        mask[0, :] = True

        segm = SegmentationImage(self.data.copy())
        segm.remove_masked_labels(mask, partial_overlap=True)
        # Labels 1 and 4 both touch the masked first row
        assert_equal(segm.labels, [3, 5, 7])

        segm = SegmentationImage(self.data.copy())
        segm.remove_masked_labels(mask, partial_overlap=False)
        # Label 4 extends beyond the mask, so it is kept
        assert_equal(segm.labels, [3, 4, 5, 7])

    def test_data_setter_validation(self):
        """
        Test that the data setter validates reassigned arrays.
        """
        segm = SegmentationImage(self.data.copy())

        match = 'Input data must be a numpy array'
        with pytest.raises(TypeError, match=match):
            segm.data = [[1, 1], [0, 1]]

    def test_non_2d_data(self):
        """
        Test that non-2D input is accepted and the derived properties
        work, but that the bbox attribute requires a 2D array.
        """
        segm = SegmentationImage(np.array([0, 1, 1, 0, 2, 2, 2]))
        assert_equal(segm.labels, [1, 2])
        assert_equal(segm.areas, [2, 3])
        assert segm.slices == [(slice(1, 3),), (slice(4, 7),)]

        match = "The 'bbox' attribute requires a 2D segmentation image"
        with pytest.raises(ValueError, match=match):
            _ = segm.bbox

    def test_zero_size_data(self):
        """
        Test that a zero-size 2D array is still accepted.

        This guards the negative-value check against raising a numpy
        reduction error on an empty array.
        """
        segm = SegmentationImage(np.zeros((0, 0), dtype=int))
        assert segm.n_labels == 0
        assert_equal(segm.labels, [])
        assert_equal(segm.areas, [])

    def test_relabel_consecutive_carries_areas(self):
        """
        Test that relabel_consecutive carries labels, areas, and
        slices across without recomputing them.
        """
        segm = SegmentationImage(self.data.copy())
        old_areas = segm.areas.copy()
        _ = segm.slices

        segm.relabel_consecutive()

        assert_equal(segm.labels, np.arange(len(old_areas)) + 1)
        assert 'areas' in segm.__dict__
        assert_equal(segm.areas, old_areas)

    def test_reassign_labels_areas_recomputed(self):
        """
        Test that reassign_labels leaves areas correct after labels
        are merged.
        """
        segm = SegmentationImage(self.data.copy())
        segm.reassign_label(label=3, new_label=1)
        expected = np.unique(segm.data[segm.data != 0],
                             return_counts=True)[1]
        assert_equal(segm.areas, expected)

    def test_data_attribute_is_write_protected(self):
        """
        Test that _data cannot be assigned directly, which would leave
        the derived properties stale.
        """
        segm = SegmentationImage(self.data.copy())
        match = 'Direct assignment to _data is not allowed'
        with pytest.raises(AttributeError, match=match):
            segm._data = np.zeros((3, 3), dtype=int)

    def test_get_slice_matches_slices(self):
        """
        Test that _get_slice returns the same slice as indexing into
        the slices list by label index.
        """
        segm = SegmentationImage(self.data.copy())
        for label in segm.labels:
            idx = segm.get_index(label)
            assert segm._get_slice(label) == segm.slices[idx]

    def test_label_stats_called_once(self, monkeypatch):
        """
        Test that the labels, areas, and bounding slices are measured by
        a single pass over the array, even when the slices and the
        per-label segments are used.
        """
        calls = []
        original = segm_core.label_stats

        def counting_label_stats(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(segm_core, 'label_stats', counting_label_stats)

        segm = SegmentationImage(self.data.copy())
        _ = segm.labels, segm.areas, segm.slices
        _ = segm.get_segment(int(segm.labels[0]))
        assert len(calls) == 1

    def test_get_index_and_get_indices_agree(self):
        """
        Test that get_index and get_indices return the same result for
        both scalar and array inputs.
        """
        segm = SegmentationImage(self.data.copy())
        labels = segm.labels

        assert_equal(segm.get_indices(labels), segm.get_index(labels))
        assert segm.get_indices(labels[0]) == segm.get_index(labels[0])
        assert np.ndim(segm.get_indices(labels[0])) == 0

    def test_relabeling_preserves_info(self):
        """
        Test that relabeling keeps the auxiliary info dictionary.

        Relabeling is an in-place change, not a data reassignment, so
        the deblending provenance stored in info still applies.
        """
        for relabel in (lambda s: s.relabel_consecutive(),
                        lambda s: s.reassign_label(label=3, new_label=1)):
            segm = SegmentationImage(self.data.copy())
            segm.info['non_positive_min_labels'] = np.array([3, 5])
            relabel(segm)
            assert_equal(segm.info['non_positive_min_labels'], [3, 5])

        # Reassigning data does reset info
        segm = SegmentationImage(self.data.copy())
        segm.info['non_positive_min_labels'] = np.array([3, 5])
        segm.data = self.data.copy()
        assert segm.info == {}

    def test_set_data_seeds_derived_state(self):
        """
        Test that _set_data seeds the derived cached properties and
        resets the mutable attributes.
        """
        segm = SegmentationImage(self.data.copy())
        segm.info['key'] = 'value'

        data2 = np.array([[2, 2, 0], [0, 0, 5], [5, 5, 0]])
        labels = np.array([2, 5])
        areas = np.array([2, 3])
        slices = [(slice(0, 1), slice(0, 2)), (slice(1, 3), slice(0, 3))]
        segm._set_data(data2, labels=labels, areas=areas, slices=slices)

        assert_equal(segm.data, data2)
        assert_equal(segm.labels, labels)
        assert_equal(segm.areas, areas)
        assert segm.slices == slices
        assert segm.info == {}
        assert segm._deblend_label_map == {}

        # preserve_info keeps the info dictionary
        segm.info['key'] = 'value'
        segm._set_data(data2, preserve_info=True)
        assert segm.info == {'key': 'value'}

    def test_set_data_without_seeds(self):
        """
        Test that _set_data computes the derived properties on demand
        when they are not supplied.
        """
        segm = SegmentationImage(self.data.copy())
        data2 = np.array([[2, 2, 0], [0, 0, 5], [5, 5, 0]])
        segm._set_data(data2)

        assert_equal(segm.labels, [2, 5])
        assert_equal(segm.areas, [2, 3])
        assert len(segm.slices) == 2

    def test_info(self):
        """
        Test that the info attribute always exists and is reset when the
        data attribute is reassigned.
        """
        segm = SegmentationImage(self.data.copy())
        assert segm.info == {}

        segm.info['key'] = 'value'
        segm.data = self.data[0:3, :].copy()
        assert segm.info == {}

    def test_flags_default(self):
        """
        Test that the flags property exists and is all zeros for a
        user-constructed segmentation image.
        """
        segm = SegmentationImage(self.data.copy())
        assert_equal(segm.flags, np.zeros(segm.n_labels, dtype=int))

    def test_flags_reset_on_data_reassignment(self):
        """
        Test that per-label flags are reset when the data attribute is
        reassigned.
        """
        segm = SegmentationImage(self.data.copy())
        segm._flags_map = {1: 3}
        segm.data = self.data.copy()
        assert segm._flags_map == {}
        assert_equal(segm.flags, np.zeros(segm.n_labels, dtype=int))

    def test_flags_order_matches_labels(self):
        """
        Test that the flags array is aligned with the labels array.
        """
        segm = SegmentationImage(self.data.copy())
        segm._flags_map = {3: 8, 1: 2}
        expected = [2 if label == 1 else 8 if label == 3 else 0
                    for label in segm.labels]
        assert_equal(segm.flags, expected)

    def test_flags_relabel_consecutive(self):
        """
        Test that per-label flags follow their labels through
        consecutive relabeling.
        """
        segm = SegmentationImage(self.data.copy())
        old_labels = segm.labels.copy()
        segm._flags_map = {int(old_labels[-1]): 4}
        segm.relabel_consecutive()
        assert segm._flags_map == {segm.n_labels: 4}

    def test_flags_reassign_labels_merge(self):
        """
        Test that merging labels combines their flags with bitwise OR
        and that removed labels drop their flags.
        """
        segm = SegmentationImage(self.data.copy())
        labels = segm.labels
        segm._flags_map = {int(labels[0]): 1, int(labels[1]): 2}
        segm.reassign_labels(labels[:2], int(labels[1]))
        assert segm._flags_map == {int(labels[1]): 3}

    def test_flags_remove_labels(self):
        """
        Test that removing a label drops its flags entry.
        """
        segm = SegmentationImage(self.data.copy())
        labels = segm.labels
        segm._flags_map = {int(labels[0]): 1, int(labels[1]): 2}
        segm.remove_labels(labels[0])
        assert segm._flags_map == {int(labels[1]): 2}

    def test_flags_copy(self):
        """
        Test that copying a segmentation image copies the flags mapping
        without sharing state.
        """
        segm = SegmentationImage(self.data.copy())
        segm._flags_map = {1: 1}
        segm2 = segm.copy()
        assert segm2._flags_map == {1: 1}
        segm2._flags_map[1] = 2
        assert segm._flags_map == {1: 1}

    def test_flags_not_settable(self):
        """
        Test that the flags property cannot be assigned.
        """
        segm = SegmentationImage(self.data.copy())
        match = 'has no setter|can.t set attribute|object attribute'
        with pytest.raises(AttributeError, match=match):
            segm.flags = np.zeros(segm.n_labels, dtype=int)

    def test_flags_empty_labels(self):
        """
        Test that the flags array has an integer dtype and zero length
        for a segmentation image with no labels.
        """
        segm = SegmentationImage(self.data.copy())
        segm.remove_labels(segm.labels)
        assert segm.n_labels == 0
        assert segm.flags.dtype.kind == 'i'
        assert len(segm.flags) == 0

    def test_invalid_data(self):
        """
        Test invalid data.
        """
        # Is float dtype
        data = np.zeros((3, 3), dtype=float)
        match = 'data must have integer type'
        with pytest.raises(TypeError, match=match):
            SegmentationImage(data)

        # Contains a negative value
        data = np.arange(-1, 8).reshape(3, 3).astype(int)
        match = 'The segmentation image cannot contain negative integers'
        with pytest.raises(ValueError, match=match):
            SegmentationImage(data)

        # Is not ndarray
        data = [[1, 1], [0, 1]]
        match = 'Input data must be a numpy array'
        with pytest.raises(TypeError, match=match):
            SegmentationImage(data)

    @pytest.mark.parametrize('masked_cls', [np.ma.MaskedArray, Masked])
    def test_masked_array_data(self, masked_cls):
        """
        Test that masked array data raise an error.
        """
        data = masked_cls([[1, 1], [0, 1]],
                          mask=[[False, True], [False, False]])
        match = 'Input data must not be a masked array'
        with pytest.raises(TypeError, match=match):
            SegmentationImage(data)

    @pytest.mark.parametrize('label', [0, -1, 2])
    def test_invalid_label(self, label):
        """
        Test invalid label.
        """
        match = 'is invalid'
        with pytest.raises(ValueError, match=match):
            self.segm.check_label(label)
        with pytest.raises(ValueError, match=match):
            self.segm.check_labels(label)

    def test_invalid_label_array(self):
        """
        Test invalid label array.

        The message must show plain integers, not numpy scalar reprs.
        """
        match = r'labels \[-1, 0, 2\] are invalid'
        with pytest.raises(ValueError, match=match):
            self.segm.check_labels([0, -1, 2])

    def test_data_masked(self):
        """
        Test data_masked.
        """
        assert isinstance(self.segm.data_masked, np.ma.MaskedArray)
        assert np.ma.count(self.segm.data_masked) == 18
        assert np.ma.count_masked(self.segm.data_masked) == 18

    @pytest.mark.thread_unsafe(reason='rasterio is not thread-safe')
    def test_segments(self):
        """
        Test segments.
        """
        assert isinstance(self.segm.segments[0], Segment)
        assert_allclose(self.segm.segments[0].data,
                        self.segm.segments[0].__array__())

        assert (self.segm.segments[0].data_masked.shape
                == self.segm.segments[0].data.shape)
        assert (self.segm.segments[0].data_masked.filled(0.0).sum()
                == self.segm.segments[0].data.sum())

        label = 4
        idx = self.segm.get_index(label)
        assert self.segm.segments[idx].label == label
        assert self.segm.segments[idx].area == self.segm.areas[idx]
        assert self.segm.segments[idx].slices == self.segm.slices[idx]
        assert self.segm.segments[idx].bbox == self.segm.bbox[idx]

    def test_repr_str(self):
        """
        Test the one-line repr and the multiline str.
        """
        expected = '<SegmentationImage(shape=(6, 6), n_labels=5)>'
        assert repr(self.segm) == expected

        expected = ('<photutils.segmentation.SegmentationImage>\n'
                    'shape: (6, 6)\n'
                    'n_labels: 5\n'
                    'labels: [1 3 4 5 7]')
        assert str(self.segm) == expected

    @pytest.mark.thread_unsafe(reason='rasterio is not thread-safe')
    def test_segment_repr_str(self):
        """
        Test the one-line repr and the multiline str of a segment.
        """
        segment = self.segm.segments[0]
        assert repr(segment) == '<Segment(label=1, area=2)>'

        expected = ('<photutils.segmentation.Segment>\n'
                    'label: 1\n'
                    'slices: (slice(0, 1, None), slice(0, 2, None))\n'
                    'area: 2')
        assert str(segment) == expected

    @pytest.mark.skipif(not HAS_RASTERIO, reason='rasterio is required')
    @pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
    def test_segment_repr_svg_with_polygon(self):
        """
        Test _repr_svg_ returns SVG string when polygon is present.
        """
        segment = self.segm.segments[0]
        assert segment.polygon is not None
        svg = segment._repr_svg_()
        assert svg is not None
        assert isinstance(svg, str)

    @pytest.mark.thread_unsafe(reason='rasterio is not thread-safe')
    def test_segment_repr_svg_without_polygon(self):
        """
        Test _repr_svg_ returns None when polygon is None.
        """
        segment = self.segm.segments[0]
        # Create a Segment without a polygon
        seg_no_poly = Segment(self.segm.data, segment.label,
                              segment.slices, segment.bbox,
                              segment.area, polygon=None)
        assert seg_no_poly._repr_svg_() is None

    @pytest.mark.thread_unsafe(reason='rasterio is not thread-safe')
    def test_segment_array(self):
        """
        Test that Segment.__array__ returns the correct labeled cutout.
        """
        segment = self.segm.segments[0]  # label=1
        arr = segment.__array__()
        assert arr.shape == segment.data.shape
        assert_allclose(arr, segment.data)
        # Only the label and 0 should appear
        assert set(np.unique(arr)) <= {0, segment.label}

    @pytest.mark.thread_unsafe(reason='rasterio is not thread-safe')
    def test_segment_array_copy(self):
        """
        Test the copy and dtype keywords of Segment.__array__.
        """
        segment = self.segm.segments[0]
        assert np.asarray(segment) is segment.data
        assert np.shares_memory(np.array(segment, copy=False), segment.data)
        assert np.shares_memory(np.array(segment, copy=None), segment.data)

        for arr in (np.array(segment), np.array(segment, copy=True)):
            assert not np.shares_memory(arr, segment.data)
            assert_equal(arr, segment.data)

        arr = np.asarray(segment, dtype=float)
        assert arr.dtype == float
        assert_equal(arr, segment.data)

    @pytest.mark.thread_unsafe(reason='rasterio is not thread-safe')
    def test_segment_data(self):
        """
        Test segment data.
        """
        assert_allclose(self.segm.segments[3].data.shape, (3, 3))
        assert_allclose(np.unique(self.segm.segments[3].data), [0, 5])

    @pytest.mark.thread_unsafe(reason='rasterio is not thread-safe')
    def test_segment_make_cutout(self):
        """
        Test segment make cutout.
        """
        cutout = self.segm.segments[3].make_cutout(self.data,
                                                   masked_array=False)
        assert not np.ma.is_masked(cutout)
        assert_allclose(cutout.shape, (3, 3))

        cutout = self.segm.segments[3].make_cutout(self.data,
                                                   masked_array=True)
        assert np.ma.is_masked(cutout)
        assert_allclose(cutout.shape, (3, 3))

    @pytest.mark.thread_unsafe(reason='rasterio is not thread-safe')
    def test_segment_make_cutout_input(self):
        """
        Test segment make cutout input.
        """
        match = 'data must have the same shape as the segmentation array'
        with pytest.raises(ValueError, match=match):
            self.segm.segments[0].make_cutout(np.ones((3, 3)))

    @pytest.mark.thread_unsafe(reason='rasterio is not thread-safe')
    def test_segment_no_full_array_reference(self):
        """
        Test that Segment stores only a cutout copy, not a reference
        to the full segmentation array.
        """
        large = np.zeros((1000, 1000), dtype=np.int32)
        large[10:20, 10:20] = 1
        segm = SegmentationImage(large)
        segment = segm.segments[0]

        # The cutout should be much smaller than the full array
        assert segment._segment_data_cutout.shape == (10, 10)
        assert segment._segment_data_shape == (1000, 1000)

        # Delete the SegmentationImage. The segment should not keep
        # the full array alive
        full_refcount = sys.getrefcount(large)
        del segm
        assert sys.getrefcount(large) < full_refcount

    def test_shape(self):
        """
        Test that the shape cached property returns the correct shape.
        """
        assert self.segm.shape == (6, 6)

    def test_cached_properties_class_attribute(self):
        """
        Test that _cached_properties is a class attribute that is set
        when the class is created, including for subclasses.
        """
        names = SegmentationImage._cached_properties
        segm = SegmentationImage(self.data.copy())
        assert segm._cached_properties is names
        assert '_cached_properties' not in segm.__dict__
        assert 'areas' in names
        assert 'value' not in names
        assert CustomSegm._cached_properties == tuple(sorted(
            (*names, 'value')))

    def test_labels(self):
        """
        Test labels.
        """
        assert_allclose(self.segm.labels, [1, 3, 4, 5, 7])

    def test_n_labels(self):
        """
        Test n_labels.
        """
        assert self.segm.n_labels == 5

    def test_max_label(self):
        """
        Test max label.
        """
        assert self.segm.max_label == 7

    def test_get_index_invalid(self):
        """
        Test get_index with an invalid label.
        """
        match = 'is invalid'
        with pytest.raises(ValueError, match=match):
            self.segm.get_index(999)
        with pytest.raises(ValueError, match=match):
            self.segm.get_index(0)

    def test_get_indices_invalid(self):
        """
        Test get_indices with invalid labels.
        """
        match = 'is invalid'
        with pytest.raises(ValueError, match=match):
            self.segm.get_indices([1, 999])

        match = 'are invalid'
        with pytest.raises(ValueError, match=match):
            self.segm.get_indices([999, 888])

    def test_areas(self):
        """
        Test areas.
        """
        expected = np.array([2, 2, 3, 6, 5])
        assert_allclose(self.segm.areas, expected)

        assert (self.segm.get_area(1)
                == self.segm.areas[self.segm.get_index(1)])
        assert_allclose(self.segm.get_areas(self.segm.labels),
                        self.segm.areas)

    def test_background_area(self):
        """
        Test background area.
        """
        assert self.segm.background_area == 18

    def test_is_consecutive(self):
        """
        Test is consecutive.
        """
        assert not self.segm.is_consecutive

        data = np.array([[2, 2, 0], [0, 3, 3], [0, 0, 4]], dtype=np.int32)
        segm = SegmentationImage(data)
        dtype = segm.data.dtype
        assert not segm.is_consecutive  # does not start with label=1

        segm.relabel_consecutive(start_label=1)
        assert segm.is_consecutive
        assert segm.data.dtype == dtype

    def test_missing_labels(self):
        """
        Test missing labels.
        """
        assert_allclose(self.segm.missing_labels, [2, 6])

    def test_missing_labels_dtype(self):
        """
        Test that missing_labels dtype matches the segmentation image
        label dtype.
        """
        assert self.segm.missing_labels.dtype == self.segm.labels.dtype

    def test_missing_labels_empty(self):
        """
        Test that missing_labels dtype matches the segmentation image
        label dtype when there are no labels.
        """
        segm = SegmentationImage(np.zeros((5, 5), dtype=np.int32))
        assert_equal(segm.missing_labels, [])
        assert segm.missing_labels.dtype == segm.data.dtype

        segm = SegmentationImage(np.zeros((5, 5), dtype=int))
        assert_equal(segm.missing_labels, [])
        assert segm.missing_labels.dtype == segm.data.dtype

    def test_check_labels(self):
        """
        Test check labels.
        """
        match = 'is invalid'
        with pytest.raises(ValueError, match=match):
            self.segm.check_label(2)
        with pytest.raises(ValueError, match=match):
            self.segm.check_labels([2])

        match = 'are invalid'
        with pytest.raises(ValueError, match=match):
            self.segm.check_labels([2, 6])

    @pytest.mark.parametrize(('label', 'expected'), [
        (1, (0, 1, 0, 2)),
        (3, (2, 3, 2, 4)),
        (4, (0, 2, 4, 6)),
        (5, (3, 6, 3, 6)),
        (7, (3, 6, 0, 2)),
    ])
    def test_bbox_values(self, label, expected):
        """
        Test that bbox returns correct bounding box coordinates for
        each label.
        """
        idx = self.segm.get_index(label)
        bbox = self.segm.bbox[idx]
        assert isinstance(bbox, BoundingBox)
        assert (bbox.iymin, bbox.iymax, bbox.ixmin, bbox.ixmax) == expected

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_reset_cmap(self):
        """
        Test reset cmap.
        """
        segm = self.segm.copy()
        cmap = segm.cmap.copy()
        segm.reset_cmap(rng=123)
        assert not np.array_equal(cmap.colors, segm.cmap.colors)

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_make_cmap(self):
        """
        Test make cmap.
        """
        cmap = self.segm.make_cmap()
        assert len(cmap.colors) == (self.segm.max_label + 1)
        assert_allclose(cmap.colors[0], [0, 0, 0, 1])

        assert_allclose(self.segm.cmap.colors,
                        self.segm.make_cmap(background_color='#000000ff',
                                            rng=0).colors)

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_cmap_seed_deprecated(self):
        """
        Test that the deprecated ``seed`` keyword of make_cmap and
        reset_cmap raises a deprecation warning.
        """
        match = "'seed' was deprecated in version 3.2"
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            cmap = self.segm.make_cmap(seed=0)
        assert record[0].filename == __file__
        assert_allclose(cmap.colors, self.segm.cmap.colors)

        segm = self.segm.copy()
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            segm.reset_cmap(seed=0)
        assert record[0].filename == __file__
        assert_allclose(segm.cmap.colors, self.segm.cmap.colors)

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    @pytest.mark.parametrize(('color', 'alpha'), [('#00000000', 0.0),
                                                  ('#00000040', 64 / 255),
                                                  ('#00000080', 128 / 255),
                                                  ('#000000C0', 192 / 255),
                                                  ('#000000FF', 1.0)])
    def test_make_cmap_alpha(self, color, alpha):
        """
        Test make cmap alpha.
        """
        cmap = self.segm.make_cmap(background_color=color)
        assert_allclose(cmap.colors[0], (0, 0, 0, alpha))

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_make_cmap_no_background_color(self):
        """
        Test that make_cmap keeps the first random color when
        background_color is None.
        """
        cmap = self.segm.make_cmap(background_color=None, rng=0)
        expected = make_random_cmap(n_colors=self.segm.max_label + 1, rng=0)
        assert_allclose(cmap.colors, expected.colors)

    def test_reassign_labels(self):
        """
        Test reassign labels.
        """
        segm = SegmentationImage(self.data.copy())
        segm.reassign_labels(labels=[1, 7], new_label=2)
        ref_data = np.array([[2, 2, 0, 0, 4, 4],
                             [0, 0, 0, 0, 0, 4],
                             [0, 0, 3, 3, 0, 0],
                             [2, 0, 0, 0, 0, 5],
                             [2, 2, 0, 5, 5, 5],
                             [2, 2, 0, 0, 5, 5]])
        assert_allclose(segm.data, ref_data)
        assert segm.n_labels == len(segm.slices) - segm.slices.count(None)

    @pytest.mark.parametrize('start_label', [1, 5])
    def test_relabel_consecutive(self, start_label):
        """
        Test relabel consecutive.
        """
        segm = SegmentationImage(self.data.copy())
        ref_data = np.array([[1, 1, 0, 0, 3, 3],
                             [0, 0, 0, 0, 0, 3],
                             [0, 0, 2, 2, 0, 0],
                             [5, 0, 0, 0, 0, 4],
                             [5, 5, 0, 4, 4, 4],
                             [5, 5, 0, 0, 4, 4]])
        ref_data[ref_data != 0] += (start_label - 1)
        segm.relabel_consecutive(start_label=start_label)
        assert_allclose(segm.data, ref_data)

        # relabel_consecutive should do nothing if already consecutive
        segm.relabel_consecutive(start_label=start_label)
        assert_allclose(segm.data, ref_data)
        assert segm.n_labels == len(segm.slices) - segm.slices.count(None)

        # Test slices caching
        segm = SegmentationImage(self.data.copy())
        slc1 = segm.slices
        segm.relabel_consecutive()
        assert slc1 == segm.slices

    @pytest.mark.parametrize('start_label', [0, -1])
    def test_relabel_consecutive_start_invalid(self, start_label):
        """
        Test relabel consecutive start invalid.
        """
        segm = SegmentationImage(self.data.copy())
        match = 'start_label must be a positive integer'
        with pytest.raises(ValueError, match=match):
            segm.relabel_consecutive(start_label=start_label)

    @pytest.mark.parametrize('start_label', [2.0, 2.5, np.nan, True])
    def test_relabel_consecutive_start_type(self, start_label):
        """
        Test that a non-integer start label raises an error and leaves
        the image unchanged.
        """
        segm = SegmentationImage(self.data.copy())
        match = 'start_label must be an integer'
        with pytest.raises(TypeError, match=match):
            segm.relabel_consecutive(start_label=start_label)
        assert_equal(segm.data, self.data)

    def test_keep_labels(self):
        """
        Test keep labels.
        """
        ref_data = np.array([[0, 0, 0, 0, 0, 0],
                             [0, 0, 0, 0, 0, 0],
                             [0, 0, 3, 3, 0, 0],
                             [0, 0, 0, 0, 0, 5],
                             [0, 0, 0, 5, 5, 5],
                             [0, 0, 0, 0, 5, 5]])
        segm = SegmentationImage(self.data.copy())
        segm.keep_labels([5, 3])
        assert_allclose(segm.data, ref_data)

    def test_keep_labels_relabel(self):
        """
        Test keep labels relabel.
        """
        ref_data = np.array([[0, 0, 0, 0, 0, 0],
                             [0, 0, 0, 0, 0, 0],
                             [0, 0, 1, 1, 0, 0],
                             [0, 0, 0, 0, 0, 2],
                             [0, 0, 0, 2, 2, 2],
                             [0, 0, 0, 0, 2, 2]])
        segm = SegmentationImage(self.data.copy())
        segm.keep_labels([5, 3], relabel=True)
        assert_allclose(segm.data, ref_data)

    def test_remove_labels(self):
        """
        Test remove labels.
        """
        ref_data = np.array([[1, 1, 0, 0, 4, 4],
                             [0, 0, 0, 0, 0, 4],
                             [0, 0, 0, 0, 0, 0],
                             [7, 0, 0, 0, 0, 0],
                             [7, 7, 0, 0, 0, 0],
                             [7, 7, 0, 0, 0, 0]])
        segm = SegmentationImage(self.data.copy())
        segm.remove_labels(labels=[5, 3])
        assert_allclose(segm.data, ref_data)

        dtype = np.int32
        data2 = ref_data.copy().astype(dtype)
        segm2 = SegmentationImage(data2)
        segm2.remove_label(1)
        assert segm2.data.dtype == dtype

    def test_remove_labels_relabel(self):
        """
        Test remove labels relabel.
        """
        ref_data = np.array([[1, 1, 0, 0, 2, 2],
                             [0, 0, 0, 0, 0, 2],
                             [0, 0, 0, 0, 0, 0],
                             [3, 0, 0, 0, 0, 0],
                             [3, 3, 0, 0, 0, 0],
                             [3, 3, 0, 0, 0, 0]])
        segm = SegmentationImage(self.data.copy())
        segm.remove_labels(labels=[5, 3], relabel=True)
        assert_allclose(segm.data, ref_data)

    def test_remove_border_labels(self):
        """
        Test remove border labels.
        """
        ref_data = np.array([[0, 0, 0, 0, 0, 0],
                             [0, 0, 0, 0, 0, 0],
                             [0, 0, 3, 3, 0, 0],
                             [0, 0, 0, 0, 0, 0],
                             [0, 0, 0, 0, 0, 0],
                             [0, 0, 0, 0, 0, 0]])
        segm = SegmentationImage(self.data.copy())
        segm.remove_border_labels(border=1)
        assert_allclose(segm.data, ref_data)

    def test_remove_border_labels_large_border(self):
        """
        Test that remove_border_labels raises for a border that covers
        the array.
        """
        segm = SegmentationImage(self.data.copy())
        match = 'border must be smaller than half the array size'
        with pytest.raises(ValueError, match=match):
            segm.remove_border_labels(border=3)

    @pytest.mark.parametrize('border', [0, -1])
    def test_remove_border_labels_nonpositive_border(self, border):
        """
        Test that remove_border_labels raises for a nonpositive
        border instead of removing every label.
        """
        segm = SegmentationImage(self.data.copy())
        match = 'border must be a positive integer'
        with pytest.raises(ValueError, match=match):
            segm.remove_border_labels(border=border)

    @pytest.mark.parametrize('border', [1.0, 1.5, np.nan, True])
    def test_remove_border_labels_border_type(self, border):
        """
        Test that remove_border_labels raises for a non-integer
        border.
        """
        segm = SegmentationImage(self.data.copy())
        match = 'border must be an integer'
        with pytest.raises(TypeError, match=match):
            segm.remove_border_labels(border=border)

    def test_remove_border_labels_border_width_deprecated(self):
        """
        Test that the deprecated ``border_width`` keyword raises a
        deprecation warning.
        """
        expected = SegmentationImage(self.data.copy())
        expected.remove_border_labels(border=1, partial_overlap=False)
        segm = SegmentationImage(self.data.copy())
        match = "'border_width' was deprecated in version 3.2"
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            segm.remove_border_labels(border_width=1, partial_overlap=False)
        assert len(record) == 1
        assert record[0].filename == __file__
        assert_equal(segm.data, expected.data)

        # The first argument can still be positional
        segm = SegmentationImage(self.data.copy())
        segm.remove_border_labels(1, partial_overlap=False)
        assert_equal(segm.data, expected.data)

    def test_remove_border_labels_no_remaining_segments(self):
        """
        Test remove border labels no remaining segments.
        """
        alt_data = self.data.copy()
        alt_data[alt_data == 3] = 0
        segm = SegmentationImage(alt_data)
        segm.remove_border_labels(border=1, relabel=True)
        assert segm.n_labels == 0

    def test_remove_masked_labels(self):
        """
        Test remove masked labels.
        """
        ref_data = np.array([[0, 0, 0, 0, 0, 0],
                             [0, 0, 0, 0, 0, 0],
                             [0, 0, 3, 3, 0, 0],
                             [7, 0, 0, 0, 0, 5],
                             [7, 7, 0, 5, 5, 5],
                             [7, 7, 0, 0, 5, 5]])
        segm = SegmentationImage(self.data.copy())
        mask = np.zeros(segm.data.shape, dtype=bool)
        mask[0, :] = True
        segm.remove_masked_labels(mask)
        assert_allclose(segm.data, ref_data)

    def test_remove_masked_labels_without_partial_overlap(self):
        """
        Test remove masked labels without partial overlap.
        """
        ref_data = np.array([[0, 0, 0, 0, 4, 4],
                             [0, 0, 0, 0, 0, 4],
                             [0, 0, 3, 3, 0, 0],
                             [7, 0, 0, 0, 0, 5],
                             [7, 7, 0, 5, 5, 5],
                             [7, 7, 0, 0, 5, 5]])
        segm = SegmentationImage(self.data.copy())
        mask = np.zeros(segm.data.shape, dtype=bool)
        mask[0, :] = True
        segm.remove_masked_labels(mask, partial_overlap=False)
        assert_allclose(segm.data, ref_data)

    def test_remove_masked_segments_mask_shape(self):
        """
        Test remove masked segments mask shape.
        """
        segm = SegmentationImage(np.ones((5, 5), dtype=int))
        mask = np.zeros((3, 3), dtype=bool)
        match = 'mask must have the same shape as the segmentation array'
        with pytest.raises(ValueError, match=match):
            segm.remove_masked_labels(mask)

        match = 'mask must not be None'
        with pytest.raises(ValueError, match=match):
            segm.remove_masked_labels(None)

    @pytest.mark.parametrize('partial_overlap', [True, False])
    def test_remove_masked_labels_list_mask(self, partial_overlap):
        """
        Test that a list of bools is used as a boolean mask.
        """
        bool_mask = np.zeros(self.data.shape, dtype=bool)
        bool_mask[2:, 3:] = True
        ref = SegmentationImage(self.data.copy())
        ref.remove_masked_labels(bool_mask, partial_overlap=partial_overlap)

        segm = SegmentationImage(self.data.copy())
        segm.remove_masked_labels(bool_mask.tolist(),
                                  partial_overlap=partial_overlap)
        assert_equal(segm.data, ref.data)
        expected = [1, 4, 7] if partial_overlap else [1, 3, 4, 7]
        assert_equal(segm.labels, expected)

    @pytest.mark.parametrize('as_list', [False, True])
    def test_remove_masked_labels_non_bool_mask(self, as_list):
        """
        Test that a nonboolean mask raises an error.
        """
        mask = np.zeros(self.data.shape, dtype=int)
        if as_list:
            mask = mask.tolist()
        segm = SegmentationImage(self.data.copy())
        match = 'mask must be a boolean array'
        with pytest.raises(TypeError, match=match):
            segm.remove_masked_labels(mask)

    @pytest.mark.parametrize('method', ['reassign_labels', 'remove_labels',
                                        'keep_label', 'keep_labels',
                                        'remove_border_labels',
                                        'remove_masked_labels'])
    def test_relabel_nothing_removed(self, method):
        """
        Test that relabel=True relabels the image consecutively when
        no label is reassigned or removed.
        """
        if method == 'keep_label':
            data = self.data * (self.data == 7)
        else:
            data = np.zeros((8, 8), dtype=int)
            data[1:7, 1:7] = self.data
        segm = SegmentationImage(data)
        labels = segm.labels
        ref = segm.copy()
        ref.relabel_consecutive()

        if method == 'reassign_labels':
            segm.reassign_labels([], 99, relabel=True)
        elif method == 'remove_labels':
            segm.remove_labels([], relabel=True)
        elif method == 'keep_label':
            segm.keep_label(7, relabel=True)
        elif method == 'keep_labels':
            segm.keep_labels(labels, relabel=True)
        elif method == 'remove_border_labels':
            segm.remove_border_labels(1, relabel=True)
        else:
            mask = np.zeros(data.shape, dtype=bool)
            segm.remove_masked_labels(mask, relabel=True)

        assert_equal(segm.labels, np.arange(len(labels)) + 1)
        assert_equal(segm.data, ref.data)

    @pytest.mark.parametrize('method', ['reassign_labels', 'remove_labels',
                                        'keep_labels',
                                        'remove_border_labels',
                                        'remove_masked_labels'])
    def test_relabel_no_labels(self, method):
        """
        Test that relabel=True on an image with no labels leaves it
        unchanged without a warning.
        """
        segm = SegmentationImage(np.zeros((6, 6), dtype=int))
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            if method == 'reassign_labels':
                segm.reassign_labels([], 99, relabel=True)
            elif method == 'remove_labels':
                segm.remove_labels([], relabel=True)
            elif method == 'keep_labels':
                segm.keep_labels([], relabel=True)
            elif method == 'remove_border_labels':
                segm.remove_border_labels(1, relabel=True)
            else:
                mask = np.ones(segm.shape, dtype=bool)
                segm.remove_masked_labels(mask, relabel=True)
        assert segm.n_labels == 0
        assert_equal(segm.data, 0)

    @pytest.mark.parametrize(('new_label', 'error', 'match'), [
        (-1, ValueError, 'new_label must be a nonnegative integer'),
        (2.0, TypeError, 'new_label must be an integer'),
        (2.5, TypeError, 'new_label must be an integer'),
        (np.nan, TypeError, 'new_label must be an integer'),
        (True, TypeError, 'new_label must be an integer'),
        ('a', TypeError, 'new_label must be an integer'),
        ([1, 2], TypeError, 'new_label must be an integer'),
        (None, TypeError, 'new_label must be an integer'),
    ])
    def test_reassign_labels_invalid_new_label(self, new_label, error,
                                               match):
        """
        Test that a negative or noninteger new label raises an error
        and leaves the image unchanged.
        """
        segm = SegmentationImage(self.data.copy())
        with pytest.raises(error, match=match):
            segm.reassign_label(1, new_label)
        with pytest.raises(error, match=match):
            segm.reassign_labels([1, 3], new_label, relabel=True)
        assert_equal(segm.data, self.data)

    @pytest.mark.parametrize(('dtype', 'new_label'),
                             [(np.uint8, 256), (np.int16, 2**15),
                              (np.int64, 2**63)])
    def test_reassign_labels_new_label_dtype(self, dtype, new_label):
        """
        Test that a new label that the dtype of the segmentation array
        cannot hold raises an error, and that the largest value it can
        hold is accepted.
        """
        segm = SegmentationImage(self.data.astype(dtype))
        match = 'cannot be represented'
        with pytest.raises(ValueError, match=match):
            segm.reassign_label(1, new_label)
        with pytest.raises(ValueError, match=match):
            segm.reassign_labels([1, 3], new_label)
        assert_equal(segm.data, self.data)

        segm.reassign_label(1, new_label - 1)
        assert segm.data.dtype == dtype
        assert segm.max_label == new_label - 1

    def test_reassign_labels_integer_valued_new_label(self):
        """
        Test that zero and NumPy integers are valid new labels.
        """
        segm = SegmentationImage(self.data.copy())
        segm.reassign_label(1, np.int16(9))
        segm.reassign_label(3, np.uint8(11))
        segm.reassign_label(4, 0)
        assert_equal(segm.labels, [5, 7, 9, 11])

    def test_make_source_mask(self):
        """
        Test make source mask.
        """
        segm_array = np.zeros((7, 7)).astype(int)
        segm_array[3, 3] = 1
        segm = SegmentationImage(segm_array)
        mask = segm.make_source_mask()
        assert_equal(mask, segm_array.astype(bool))

        mask = segm.make_source_mask(size=3)
        expected1 = np.array([[0, 0, 0, 0, 0, 0, 0],
                              [0, 0, 0, 0, 0, 0, 0],
                              [0, 0, 1, 1, 1, 0, 0],
                              [0, 0, 1, 1, 1, 0, 0],
                              [0, 0, 1, 1, 1, 0, 0],
                              [0, 0, 0, 0, 0, 0, 0],
                              [0, 0, 0, 0, 0, 0, 0]])
        assert_equal(mask.astype(int), expected1)

        mask = segm.make_source_mask(footprint=np.ones((3, 3)))
        assert_equal(mask.astype(int), expected1)

        footprint = circular_footprint(radius=3)
        mask = segm.make_source_mask(footprint=footprint)
        expected2 = np.array([[0, 0, 0, 1, 0, 0, 0],
                              [0, 1, 1, 1, 1, 1, 0],
                              [0, 1, 1, 1, 1, 1, 0],
                              [1, 1, 1, 1, 1, 1, 1],
                              [0, 1, 1, 1, 1, 1, 0],
                              [0, 1, 1, 1, 1, 1, 0],
                              [0, 0, 0, 1, 0, 0, 0]])
        assert_equal(mask.astype(int), expected2)

        mask = segm.make_source_mask(footprint=np.ones((3, 3)), size=5)
        assert_equal(mask, expected1)

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_imshow(self):
        """
        Test imshow.
        """
        # matplotlib is an optional dependency
        from matplotlib.image import AxesImage

        axim = self.segm.imshow(figsize=(5, 5))
        assert isinstance(axim, AxesImage)

        axim, _ = self.segm.imshow_map(figsize=(5, 5))
        assert isinstance(axim, AxesImage)

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_imshow_input_ax_cmap(self):
        """
        Test imshow and imshow_map with an input axes and colormap.
        """
        # matplotlib is an optional dependency
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        axim = self.segm.imshow(ax=ax, cmap='viridis')
        assert axim.axes is ax
        assert axim.get_cmap().name == 'viridis'

        axim, _ = self.segm.imshow_map(ax=ax, cmap='viridis')
        assert axim.axes is ax
        assert axim.get_cmap().name == 'viridis'
        plt.close(fig)

    @pytest.mark.skipif(not HAS_RASTERIO, reason='rasterio is required')
    @pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
    def test_polygons(self):
        """
        Test polygons.
        """
        # shapely is an optional dependency
        from shapely import Polygon

        polygons = self.segm.polygons
        assert len(polygons) == self.segm.n_labels
        assert isinstance(polygons[0], Polygon)

        data = np.zeros((5, 5), dtype=int)
        data[2, 2] = 10
        segm = SegmentationImage(data)
        polygons = segm.polygons
        assert len(polygons) == 1
        verts = np.array(polygons[0].exterior.coords)
        expected_verts = np.array([[1.5, 1.5], [1.5, 2.5], [2.5, 2.5],
                                   [2.5, 1.5], [1.5, 1.5]])
        assert_equal(verts, expected_verts)

    @pytest.mark.skipif(not HAS_RASTERIO, reason='rasterio is required')
    @pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
    def test_polygon_hole(self):

        """
        Test polygon hole.
        """
        data = np.zeros((11, 11), dtype=int)
        data[3:8, 3:8] = 10
        data[5, 5] = 0  # hole
        segm = SegmentationImage(data)
        polygons = segm.polygons
        assert len(polygons) == 1
        verts = np.array(polygons[0].exterior.coords)
        expected_verts = np.array([[2.5, 2.5], [2.5, 7.5], [7.5, 7.5],
                                   [7.5, 2.5], [2.5, 2.5]])
        assert_equal(verts, expected_verts)

    @pytest.mark.skipif(not HAS_RASTERIO, reason='rasterio is required')
    @pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
    @pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
    def test_regions(self):
        """
        Test regions.
        """
        # regions is an optional dependency
        from regions import PolygonPixelRegion, Regions

        regions = self.segm.to_regions()

        assert isinstance(regions, Regions)
        assert isinstance(regions[0], PolygonPixelRegion)
        assert len(regions) == self.segm.n_labels

        segm = self.segm.copy()
        segm.reassign_labels(labels=4, new_label=1)
        regions = segm.to_regions(group=True)
        assert isinstance(regions, list)
        assert isinstance(regions[0], Regions)
        assert isinstance(regions[1], PolygonPixelRegion)

        data = np.zeros((5, 5), dtype=int)
        data[2, 2] = 10
        segm = SegmentationImage(data)
        regions = segm.to_regions()
        assert len(regions) == 1
        verts = regions[0].vertices
        expected_xverts = np.array([1.5, 1.5, 2.5, 2.5])
        expected_yverts = np.array([1.5, 2.5, 2.5, 1.5])
        assert_equal(verts.x, expected_xverts)
        assert_equal(verts.y, expected_yverts)

    @pytest.mark.skipif(not HAS_RASTERIO, reason='rasterio is required')
    @pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_patches(self):
        """
        Test patches.
        """
        # matplotlib is an optional dependency
        from matplotlib.patches import PathPatch

        patches = self.segm.to_patches(edgecolor='blue')
        assert isinstance(patches[0], PathPatch)
        assert patches[0].get_edgecolor() == (0, 0, 1, 1)

        scale = 2.0
        patches2 = self.segm.to_patches(scale=scale)
        v1 = patches[0].get_verts()
        v2 = patches2[0].get_verts()
        v3 = scale * (v1 + 0.5) - 0.5
        assert_allclose(v2, v3)

        patches = self.segm.plot_patches(edgecolor='red')
        assert isinstance(patches[0], PathPatch)
        assert patches[0].get_edgecolor() == (1, 0, 0, 1)

        patches = self.segm.plot_patches(labels=1)
        assert len(patches) == 1
        assert isinstance(patches, list)
        assert isinstance(patches[0], PathPatch)

        patches = self.segm.plot_patches(labels=(4, 7))
        assert len(patches) == 2
        assert isinstance(patches, list)
        assert isinstance(patches[0], PathPatch)

    @pytest.mark.skipif(not HAS_RASTERIO, reason='rasterio is required')
    @pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    @pytest.mark.parametrize('scale', [1.0, 2.0, 3.5])
    def test_patches_origin_slice(self, scale):
        """
        Test that the patches of a slice data[y0:y1, x0:x1] match those
        of the full image with origin=(scale * x0, scale * y0).
        """
        data = np.zeros((10, 12), dtype=int)
        data[3:6, 4:8] = 1
        data[5:8, 6:7] = 1
        segm = SegmentationImage(data)
        y0, x0 = 2, 3
        segm_slice = SegmentationImage(data[y0:9, x0:10])

        origin = (scale * x0, scale * y0)
        verts = segm.to_patches(origin=origin, scale=scale)[0].get_verts()
        verts_slice = segm_slice.to_patches(scale=scale)[0].get_verts()
        assert_allclose(verts, verts_slice)

        patch = segm.get_patch(1, origin=origin, scale=scale)
        assert_allclose(patch.get_verts(), verts_slice)

    @pytest.mark.parametrize('origin', [5, (1, 2, 3), (np.nan, 0)])
    def test_patches_invalid_origin(self, origin):
        match = 'origin must contain'
        with pytest.raises(ValueError, match=match):
            self.segm.to_patches(origin=origin)
        with pytest.raises(ValueError, match=match):
            self.segm.get_patches(1, origin=origin)

    @pytest.mark.parametrize('scale', [0.0, -1.0, np.nan, np.inf])
    def test_patches_invalid_scale(self, scale):
        match = 'scale must be a finite positive number'
        with pytest.raises(ValueError, match=match):
            self.segm.to_patches(scale=scale)
        with pytest.raises(ValueError, match=match):
            self.segm.get_patches(1, scale=scale)

    @pytest.mark.parametrize('scale', [np.array([2.0, 1.0]), '2', True])
    def test_patches_scale_type(self, scale):
        match = 'scale must be a real number'
        with pytest.raises(TypeError, match=match):
            self.segm.to_patches(scale=scale)
        with pytest.raises(TypeError, match=match):
            self.segm.get_patches(1, scale=scale)

    @pytest.mark.skipif(not HAS_RASTERIO, reason='rasterio is required')
    @pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    @pytest.mark.parametrize('labels', [None, 3, (4, 7)])
    def test_plot_patches_returns_added_patches(self, labels):
        """
        Test that plot_patches returns the patches that were added to
        the axes.
        """
        # matplotlib is an optional dependency
        import matplotlib.pyplot as plt

        _, ax = plt.subplots()
        patches = self.segm.plot_patches(ax=ax, labels=labels)
        assert isinstance(patches, list)
        assert len(patches) == len(ax.patches)
        for plotted, ax_patch in zip(patches, ax.patches, strict=True):
            assert plotted is ax_patch
        plt.close(ax.figure)

    @pytest.mark.skipif(not HAS_RASTERIO, reason='rasterio is required')
    @pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
    @pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_patches_corners(self):
        """
        Test that patches are generated for "invalid" Shapely polygons.

        This occurs when two pixels within a segment intersect only at a
        corner.
        """
        data = np.zeros((10, 10), dtype=np.uint32)
        data[5, 5] = 1
        data[4, 4] = 1
        data[3, 3] = 1
        segm = SegmentationImage(data)
        assert segm.n_labels == 1
        assert len(segm.segments) == 1
        assert len(segm.polygons) == 1
        assert len(segm.to_patches()) == 1
        assert len(segm.to_regions()) == 1

    @pytest.mark.skipif(not HAS_RASTERIO, reason='rasterio is required')
    @pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
    @pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_polygons_complex(self):
        """
        Test polygons, patches, and regions for segments that have holes
        and/or are noncontiguous.
        """
        # matplotlib, regions, and shapely are optional dependencies
        from matplotlib.patches import PathPatch
        from regions import PolygonPixelRegion, Regions
        from shapely import MultiPolygon, Polygon

        image = np.zeros((150, 150), dtype=np.uint32)

        # Polygon with one hole
        image[10:90, 10:90] = 1
        image[30:70, 30:70] = 0

        # Simple Polygon
        image[15:25, 110:140] = 2
        image[25:55, 110:120] = 2

        # MultiPolygon
        image[100:120, 20:40] = 3
        image[105:120, 45:55] = 3
        image[114:130, 60:80] = 3

        # Single polygon with multiple holes
        image[85:145, 95:145] = 4
        image[105:115, 105:115] = 0
        image[125:135, 125:138] = 0
        image[120:125, 100:120] = 0

        # Simple Polygon
        image[5, 125:145] = 5

        segm = SegmentationImage(image)

        polygons = segm.polygons
        assert len(polygons) == 5
        for polygon in polygons:
            assert isinstance(polygon, (Polygon, MultiPolygon))
        assert isinstance(polygons[2], MultiPolygon)

        segments = segm.segments
        assert len(segments) == 5
        assert isinstance(segments[0], Segment)

        patches = segm.to_patches()
        assert len(patches) == 5
        for patch_ in patches:
            assert isinstance(patch_, PathPatch)

        regions = segm.to_regions()
        assert len(regions) == 7
        assert isinstance(regions, Regions)
        for region in regions:
            assert isinstance(region, PolygonPixelRegion)

        regions = segm.to_regions(group=True)
        assert len(regions) == 5
        assert isinstance(regions, list)
        for region in regions:
            assert isinstance(region, (Regions, PolygonPixelRegion))
        assert isinstance(regions[2], Regions)

        # Combine all segments into a single segment.
        # Now have multipolygon objects, some with holes
        segm.reassign_labels(segm.labels, new_label=4)
        polygons = segm.polygons
        assert len(polygons) == 1
        assert isinstance(polygons[0], MultiPolygon)
        segments = segm.segments
        assert len(segments) == 1
        patches = segm.to_patches()
        assert len(patches) == 1
        assert isinstance(patches[0], PathPatch)
        regions = segm.to_regions()
        assert len(regions) == 7
        assert isinstance(regions, Regions)
        assert isinstance(regions[0], PolygonPixelRegion)
        regions = segm.to_regions(group=True)
        assert len(regions) == 1
        assert isinstance(regions, list)
        assert isinstance(regions[0], Regions)
        assert len(regions[0]) == 7

    def test_deblended_labels(self):
        """
        Test deblended labels.
        """
        data = np.array([[1, 1, 0, 0, 4, 4],
                         [0, 0, 0, 0, 0, 4],
                         [0, 0, 7, 8, 0, 0],
                         [6, 0, 0, 0, 0, 5],
                         [6, 6, 0, 5, 5, 5],
                         [6, 6, 0, 0, 5, 5]])
        segm = SegmentationImage(data)

        segm0 = segm.copy()
        assert segm0._deblend_label_map == {}
        assert segm0.deblended_labels.size == 0
        assert segm0.deblended_label_to_parent == {}
        assert segm0.parent_to_deblended_labels == {}

        deblend_map = {2: np.array([5, 6]), 3: np.array([7, 8])}
        segm._deblend_label_map = deblend_map
        assert_equal(segm._deblend_label_map, deblend_map)
        assert_equal(segm.deblended_labels, [5, 6, 7, 8])
        assert segm.deblended_label_to_parent == {5: 2, 6: 2, 7: 3, 8: 3}
        assert segm.parent_to_deblended_labels == deblend_map

        segm2 = segm.copy()
        segm2.relabel_consecutive()
        deblend_map = {2: [3, 4], 3: [5, 6]}
        assert_equal(segm2._deblend_label_map, deblend_map)
        assert_equal(segm2.deblended_labels, [3, 4, 5, 6])
        assert segm2.deblended_label_to_parent == {3: 2, 4: 2, 5: 3, 6: 3}
        assert_equal(segm2.parent_to_deblended_labels, deblend_map)

        segm3 = segm.copy()
        segm3.relabel_consecutive(start_label=10)
        deblend_map = {2: [12, 13], 3: [14, 15]}
        assert_equal(segm3._deblend_label_map, deblend_map)
        assert_equal(segm3.deblended_labels, [12, 13, 14, 15])
        assert segm3.deblended_label_to_parent == {12: 2, 13: 2, 14: 3, 15: 3}
        assert_equal(segm3.parent_to_deblended_labels, deblend_map)

        segm4 = segm.copy()
        segm4.reassign_label(5, 50)
        segm4.reassign_label(7, 70)
        deblend_map = {2: [50, 6], 3: [70, 8]}
        assert_equal(segm4._deblend_label_map, deblend_map)
        assert_equal(segm4.deblended_labels, [6, 8, 50, 70])
        assert segm4.deblended_label_to_parent == {50: 2, 6: 2, 70: 3, 8: 3}
        assert_equal(segm4.parent_to_deblended_labels, deblend_map)

        segm5 = segm.copy()
        segm5.reassign_label(5, 50, relabel=True)
        deblend_map = {2: [6, 3], 3: [4, 5]}
        assert_equal(segm5._deblend_label_map, deblend_map)
        assert_equal(segm5.deblended_labels, [3, 4, 5, 6])
        assert segm5.deblended_label_to_parent == {6: 2, 3: 2, 4: 3, 5: 3}
        assert_equal(segm5.parent_to_deblended_labels, deblend_map)


@pytest.fixture
def deblended_segm():
    """
    A deblended segmentation image of three blended Gaussian sources
    and one isolated source.

    The blend is label 1 in the detection image and labels 2, 3, and 4
    in the deblended image. The isolated source is label 1 in the
    deblended image.
    """
    yy, xx = np.mgrid[0:25, 0:60]
    data = np.zeros(yy.shape)
    for x0 in (10, 17, 24, 45):
        data += 100.0 * np.exp(-((xx - x0)**2 + (yy - 12)**2) / 8.0)
    segm = detect_sources(data, 1.0, n_pixels=5)
    return deblend_sources(data, segm, n_pixels=5)


class TestDeblendMapsAfterRelabel:
    """
    Tests for the deblended label maps after labels are removed or
    merged.
    """

    def test_fixture(self, deblended_segm):
        """
        Test the deblended label maps of the fixture.
        """
        segm = deblended_segm
        assert_equal(segm.labels, [1, 2, 3, 4])
        assert_equal(segm.deblended_labels, [2, 3, 4])
        assert segm.deblended_label_to_parent == {2: 1, 3: 1, 4: 1}
        assert list(segm.parent_to_deblended_labels) == [1]
        assert_equal(segm.parent_to_deblended_labels[1], [2, 3, 4])

    @pytest.mark.parametrize('relabel', [False, True])
    def test_remove_child(self, deblended_segm, relabel):
        """
        Test that a removed deblended label is dropped from the maps.
        """
        segm = deblended_segm.copy()
        segm.remove_label(2, relabel=relabel)
        children = [2, 3] if relabel else [3, 4]
        assert_equal(segm.deblended_labels, children)
        assert segm.deblended_label_to_parent == dict.fromkeys(children, 1)
        assert list(segm.parent_to_deblended_labels) == [1]
        assert_equal(segm.parent_to_deblended_labels[1], children)
        assert np.all(np.isin(segm.deblended_labels, segm.labels))

    def test_remove_all_children(self, deblended_segm):
        """
        Test that a parent with no deblended labels left is dropped
        from the maps.
        """
        segm = deblended_segm.copy()
        segm.remove_labels([2, 3, 4])
        assert_equal(segm.labels, [1])
        assert segm.deblended_labels.size == 0
        assert segm.deblended_label_to_parent == {}
        assert segm.parent_to_deblended_labels == {}

    def test_merge_children_of_two_parents(self):
        """
        Test that a label merged from the deblended labels of two
        parents is kept under both parents and is listed once in the
        deblended labels.
        """
        yy, xx = np.mgrid[0:60, 0:40]
        data = np.zeros(yy.shape)
        for x0, y0 in ((10, 12), (17, 12), (10, 45), (17, 45)):
            data += 100.0 * np.exp(-((xx - x0)**2 + (yy - y0)**2) / 8.0)
        segm = detect_sources(data, 1.0, n_pixels=5)
        segm = deblend_sources(data, segm, n_pixels=5)
        assert_equal(segm.deblended_labels, [1, 2, 3, 4])
        assert list(segm.parent_to_deblended_labels) == [1, 2]

        segm.reassign_labels([2, 3], 2)
        assert_equal(segm.labels, [1, 2, 4])
        assert_equal(segm.deblended_labels, [1, 2, 4])
        assert_equal(segm.parent_to_deblended_labels[1], [1, 2])
        assert_equal(segm.parent_to_deblended_labels[2], [2, 4])
        assert segm.deblended_label_to_parent == {1: 1, 2: 2, 4: 2}

    def test_keep_non_deblended(self, deblended_segm):
        """
        Test that the maps are empty when only a label that was not
        deblended is kept.
        """
        segm = deblended_segm.copy()
        segm.keep_label(1, relabel=True)
        assert segm.deblended_labels.size == 0
        assert segm.deblended_label_to_parent == {}
        assert segm.parent_to_deblended_labels == {}

    def test_merge_children(self, deblended_segm):
        """
        Test that merged deblended labels appear once in the maps.
        """
        segm = deblended_segm.copy()
        segm.reassign_labels([2, 3], 4)
        assert_equal(segm.labels, [1, 4])
        assert_equal(segm.deblended_labels, [4])
        assert segm.deblended_label_to_parent == {4: 1}
        assert_equal(segm.parent_to_deblended_labels[1], [4])

    def test_merge_children_keeps_order(self, deblended_segm):
        """
        Test that the deblended labels of a parent keep their order
        when two of them are merged.
        """
        segm = deblended_segm.copy()
        segm.reassign_labels([2, 4], 9)
        assert_equal(segm.parent_to_deblended_labels[1], [9, 3])
        assert_equal(segm.deblended_labels, [3, 9])
        assert segm.deblended_label_to_parent == {9: 1, 3: 1}


class CustomSegm(SegmentationImage):
    @cached_property
    def value(self):
        return np.median(self.data)


def test_subclass(segm_data):
    """
    Test that cached properties are reset in SegmentationImage
    subclasses.
    """
    segm = CustomSegm(segm_data)
    _ = segm.slices, segm.labels, segm.value, segm.areas

    data2 = np.array([[10, 10, 0, 40],
                      [0, 0, 0, 40],
                      [70, 70, 0, 0],
                      [70, 70, 0, 1]])
    segm.data = data2
    # Only _data, labels, areas, _label_stats, _deblend_label_map,
    # _flags_map, and info remain
    assert len(segm.__dict__) == 7
    assert_equal(segm.areas, [1, 2, 2, 4])


def test_segments_no_rasterio(segm_data, monkeypatch):
    """
    Test that segments property works without rasterio/shapely by
    creating Segment objects without polygon info.
    """
    monkeypatch.setattr(segm_core, 'HAS_RASTERIO', False)

    segm = SegmentationImage(segm_data)
    segments = segm.segments
    assert len(segments) == segm.n_labels
    assert isinstance(segments[0], Segment)
    # Without rasterio, segments should not have polygon attribute set
    assert segments[0].polygon is None


def test_reassign_labels_empty(segm_data):
    """
    Test reassign_labels with an empty labels array returns early.
    """
    segm = SegmentationImage(segm_data.copy())
    original = segm.data.copy()
    segm.reassign_labels(labels=[], new_label=99)
    assert_equal(segm.data, original)


def test_keep_label(segm_data):
    """
    Test that keep_label delegates to keep_labels correctly.
    """
    segm = SegmentationImage(segm_data.copy())
    segm.keep_label(3, relabel=True)
    assert segm.n_labels == 1
    assert_equal(segm.labels, [1])
    # Only label 3 (now relabeled to 1) should remain
    assert segm.data[2, 2] == 1
    assert segm.data[0, 0] == 0


@pytest.mark.skipif(not HAS_RASTERIO, reason='rasterio is required')
@pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
def test_geojson_polygons_int64_dtype():
    """
    Test _geojson_polygons with int64 dtype data that fits in int32.
    """
    data = np.array([[0, 0, 0],
                     [0, 1, 0],
                     [0, 0, 0]], dtype=np.int64)
    segm = SegmentationImage(data)
    polygons = segm._geojson_polygons
    assert 1 in polygons
    assert len(polygons[1]) >= 1


@pytest.mark.skipif(not HAS_RASTERIO, reason='rasterio is required')
@pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
def test_geojson_polygons_int64_out_of_range():
    """
    Test _geojson_polygons raises ValueError when int64 values exceed
    int32 range.
    """
    data = np.array([[0, 0, 0],
                     [0, np.iinfo(np.int32).max + 1, 0],
                     [0, 0, 0]], dtype=np.int64)
    segm = SegmentationImage._from_data(data)
    match = 'values outside the safe np.int32 range'
    with pytest.raises(ValueError, match=match):
        _ = segm._geojson_polygons


@pytest.mark.skipif(not HAS_RASTERIO, reason='rasterio is required')
@pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
def test_geojson_polygons_label_mismatch():
    """
    Test _geojson_polygons raises ValueError when polygon labels don't
    match segmentation labels.
    """
    data = np.array([[0, 0, 0],
                     [0, 1, 0],
                     [0, 0, 0]], dtype=np.int32)
    segm = SegmentationImage(data)

    # Mock rasterio.features.shapes to return a wrong label
    def fake_shapes(_data, **_kwargs):
        # shapely is an optional dependency
        from shapely import Polygon
        from shapely.geometry import mapping

        poly = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        yield mapping(poly), 999  # wrong label

    with patch('rasterio.features.shapes', fake_shapes):
        match = 'labels do not match'
        with pytest.raises(ValueError, match=match):
            _ = segm._geojson_polygons


@pytest.mark.thread_unsafe(reason='unittest.mock.patch affects all threads')
@pytest.mark.skipif(not HAS_RASTERIO, reason='rasterio is required')
@pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
def test_polygons_empty_geopolys():
    """
    Test polygons property raises ValueError when _geojson_polygons
    returns an empty polygon list for a label.
    """
    data = np.array([[0, 0, 0],
                     [0, 1, 0],
                     [0, 0, 0]], dtype=np.int32)
    segm = SegmentationImage(data)

    # Mock _geojson_polygons to return a dict with an empty list
    empty_dict = defaultdict(list)
    empty_dict[1] = []  # label 1 has no polygons

    with patch.object(type(segm), '_geojson_polygons',
                      new_callable=PropertyMock, return_value=empty_dict):
        match = 'Could not create a polygon for label'
        with pytest.raises(ValueError, match=match):
            _ = segm.polygons


@pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
@pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
def test_convert_shapely_to_pathpatch_empty():
    """
    Test _convert_shapely_to_pathpatch returns None for empty geometry.
    """
    # shapely is an optional dependency
    from shapely import Point

    data = np.array([[0, 0, 0],
                     [0, 1, 0],
                     [0, 0, 0]], dtype=np.int32)
    segm = SegmentationImage(data)

    # An empty geometry
    empty_geom = Point()  # empty point
    result = segm._convert_shapely_to_pathpatch(empty_geom)
    assert result is None


@pytest.mark.thread_unsafe(reason='unittest.mock.patch affects all threads')
@pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
@pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
def test_convert_shapely_to_pathpatch_empty_geom_collection():
    """
    Test _convert_shapely_to_pathpatch returns None for a non-Polygon
    geometry type that yields no polygons (empty all_vertices).
    """
    # shapely is an optional dependency
    from shapely import GeometryCollection

    data = np.array([[0, 0, 0],
                     [0, 1, 0],
                     [0, 0, 0]], dtype=np.int32)
    segm = SegmentationImage(data)

    # A GeometryCollection that is not empty according to the
    # is_empty attribute but contains no polygon geometries.
    # We use a mock to make is_empty=False but geoms=[]
    geom = GeometryCollection()
    with patch.object(type(geom), 'is_empty',
                      new_callable=PropertyMock, return_value=False):
        result = segm._convert_shapely_to_pathpatch(geom)
    assert result is None


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
def test_imshow_map_too_many_labels():
    """
    Test imshow_map warns when there are more labels than max_labels.
    """
    # Create segmentation with many labels
    data = np.arange(1, 31, dtype=int).reshape(5, 6)
    segm = SegmentationImage(data)

    match = 'The colorbar was not plotted'
    with pytest.warns(AstropyUserWarning, match=match):
        _im, cbar_info = segm.imshow_map(max_labels=5)
    assert cbar_info is None


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
def test_imshow_map_max_labels_excludes_background(segm_data):
    """
    Test that the background value is not counted against max_labels.
    """
    segm = SegmentationImage(segm_data)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        _im, cbar_info = segm.imshow_map(max_labels=segm.n_labels)
    assert cbar_info is not None
    assert_equal(cbar_info[2], [0, 1, 3, 4, 5, 7])

    match = 'The colorbar was not plotted'
    with pytest.warns(AstropyUserWarning, match=match):
        _im, cbar_info = segm.imshow_map(max_labels=segm.n_labels - 1)
    assert cbar_info is None


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
def test_imshow_map_no_labels():
    """
    Test that imshow_map displays an image with no labels and returns
    no colorbar information.
    """
    # matplotlib is an optional dependency
    from matplotlib.image import AxesImage

    segm = SegmentationImage(np.zeros((4, 5), dtype=int))
    im, cbar_info = segm.imshow_map()
    assert isinstance(im, AxesImage)
    assert cbar_info is None
    assert_equal(np.asarray(im.get_array()), segm.data)
    assert len(im.axes.figure.axes) == 1


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
def test_imshow_map_cbar_labelsize(segm_data):
    """
    Test imshow_map with cbar_labelsize parameter.
    """
    segm = SegmentationImage(segm_data)
    _im, cbar_info = segm.imshow_map(cbar_labelsize=8)
    assert cbar_info is not None

    _cbar, ticks, labels = cbar_info
    assert_equal(labels, [0, 1, 3, 4, 5, 7])
    assert_equal(ticks, np.arange(len(labels)))


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
def test_imshow_map_no_background():
    """
    Test imshow_map colorbar labels for a segmentation image with no
    background (zero) pixels.

    Regression test for a bug where 0 was unconditionally prepended to
    the colorbar tick labels, shifting every label by one position when
    the segmentation image contained no background pixels.
    """
    data = np.array([[1, 1, 2, 2],
                     [1, 1, 2, 2],
                     [5, 5, 9, 9],
                     [5, 5, 9, 9]])
    segm = SegmentationImage(data)
    im, cbar_info = segm.imshow_map()
    assert cbar_info is not None

    _cbar, ticks, labels = cbar_info
    assert_equal(labels, [1, 2, 5, 9])
    assert_equal(ticks, np.arange(len(labels)))
    assert np.max(np.asarray(im.get_array())) == len(labels) - 1


class TestGetLabelMapping:
    """
    Tests for the get_label_mapping method.
    """

    @pytest.fixture(autouse=True)
    def setup(self, segm_data):
        self.parent = SegmentationImage(segm_data)
        # A deblend-like version of segm_data with the identical
        # nonzero footprint. Label 5 is split into labels 8 and 9,
        # and label 7 is split into labels 10 and 11.
        child_data = np.array([[1, 1, 0, 0, 4, 4],
                               [0, 0, 0, 0, 0, 4],
                               [0, 0, 3, 3, 0, 0],
                               [10, 0, 0, 0, 0, 8],
                               [10, 10, 0, 8, 8, 9],
                               [10, 11, 0, 0, 9, 9]])
        self.child = SegmentationImage(child_data)

    def test_basic(self):
        """
        Test the full parent-to-child mapping.
        """
        mapping = self.parent.get_label_mapping(self.child)
        expected = {1: [1], 3: [3], 4: [4], 5: [8, 9], 7: [10, 11]}
        assert list(mapping.keys()) == list(expected.keys())
        for label, child_labels in expected.items():
            assert_equal(mapping[label], child_labels)

    def test_key_and_value_types(self):
        """
        Test that the keys are Python ints and the values are sorted
        arrays with the dtype of the other segmentation image.
        """
        mapping = self.parent.get_label_mapping(self.child)
        assert all(isinstance(key, int) for key in mapping)
        for value in mapping.values():
            assert isinstance(value, np.ndarray)
            assert value.dtype == self.child.data.dtype
            assert_equal(value, np.sort(value))

    def test_identity(self):
        """
        Test that mapping a segmentation image to itself maps every
        label to itself.
        """
        mapping = self.parent.get_label_mapping(self.parent)
        for label, mapped in mapping.items():
            assert_equal(mapped, [label])

    def test_inverse(self):
        """
        Test the child-to-parent mapping.
        """
        mapping = self.child.get_label_mapping(self.parent)
        expected = {1: [1], 3: [3], 4: [4], 8: [5], 9: [5], 10: [7],
                    11: [7]}
        assert list(mapping.keys()) == list(expected.keys())
        for label, parent_labels in expected.items():
            assert_equal(mapping[label], parent_labels)

    def test_labels_scalar(self):
        """
        Test mapping a single scalar label.
        """
        mapping = self.parent.get_label_mapping(self.child, labels=5)
        assert list(mapping.keys()) == [5]
        assert_equal(mapping[5], [8, 9])

    def test_labels_subset(self):
        """
        Test that a labels subset preserves the input label order.
        """
        mapping = self.parent.get_label_mapping(self.child, labels=[7, 1])
        assert list(mapping.keys()) == [7, 1]
        assert_equal(mapping[7], [10, 11])
        assert_equal(mapping[1], [1])

    def test_labels_empty(self):
        """
        Test that an empty labels list returns an empty dict.
        """
        assert self.parent.get_label_mapping(self.child, labels=[]) == {}

    def test_labels_invalid(self):
        """
        Test that invalid labels raise a ValueError.
        """
        match = r'label \[2\] is invalid'
        with pytest.raises(ValueError, match=match):
            self.parent.get_label_mapping(self.child, labels=2)

    def test_labels_positional(self):
        """
        Test that labels cannot be passed as a positional argument.
        """
        match = 'positional argument'
        with pytest.raises(TypeError, match=match):
            self.parent.get_label_mapping(self.child, [5])

    def test_other_invalid_type(self):
        """
        Test that a non-SegmentationImage other raises a TypeError.
        """
        match = 'other must be a SegmentationImage instance'
        with pytest.raises(TypeError, match=match):
            self.parent.get_label_mapping(self.child.data)

    def test_other_shape_mismatch(self):
        """
        Test that a shape mismatch raises a ValueError.
        """
        segm = SegmentationImage(np.array([[1, 1], [0, 2]]))
        match = 'other must have the same shape as this segmentation image'
        with pytest.raises(ValueError, match=match):
            self.parent.get_label_mapping(segm)

    def test_all_zeros(self):
        """
        Test that a segmentation image with no labels returns an empty
        dict.
        """
        segm = SegmentationImage(np.zeros((6, 6), dtype=int))
        assert segm.get_label_mapping(self.child) == {}

    def test_other_all_zeros(self):
        """
        Test that every label maps to the background when the other
        segmentation image is all zeros.
        """
        segm = SegmentationImage(np.zeros((6, 6), dtype=int))
        mapping = self.parent.get_label_mapping(segm)
        assert list(mapping.keys()) == [1, 3, 4, 5, 7]
        for mapped in mapping.values():
            assert_equal(mapped, [0])

    def test_footprint_mismatch(self):
        """
        Test that zero appears in the mapped labels where the other
        segmentation image has background pixels within a labeled
        region.
        """
        child_data = self.child.data.copy()
        child_data[0, 0] = 0
        child = SegmentationImage(child_data)
        mapping = self.parent.get_label_mapping(child)
        assert_equal(mapping[1], [0, 1])

    @pytest.mark.parametrize(('dtype', 'offset'),
                             [(np.int64, 2**32), (np.int64, 2**62),
                              (np.uint64, 2**63)])
    def test_large_labels(self, dtype, offset):
        """
        Test the mapping for label values of 2**31 or more, whose
        packed (parent, child) keys do not fit in an int64.
        """
        parent_data = self.parent.data.astype(dtype)
        parent_data[parent_data > 3] += dtype(offset)
        child_data = self.child.data.astype(dtype)
        child_data[child_data > 2] += dtype(offset + 100)
        child_data[0, 0] = 0
        parent = SegmentationImage(parent_data)
        child = SegmentationImage(child_data)

        expected = {}
        for label in parent.labels:
            expected[int(label)] = np.unique(child_data[parent_data == label])

        mapping = parent.get_label_mapping(child)
        assert list(mapping) == list(expected)
        for label, children in mapping.items():
            assert isinstance(label, int)
            assert children.dtype == dtype
            assert_equal(children, expected[label])

        label = int(parent.labels[-1])
        mapping = parent.get_label_mapping(child, labels=label)
        assert list(mapping) == [label]
        assert_equal(mapping[label], expected[label])


@pytest.mark.thread_unsafe(reason='rasterio is not thread-safe')
class TestGetSegment:
    """
    Tests for get_segment and get_segments methods.
    """

    @pytest.fixture(autouse=True)
    def setup(self, segm_data):
        self.data = segm_data
        self.segm = SegmentationImage(self.data)

    def test_get_segment_basic(self):
        """
        Test that get_segment returns a valid Segment for each label.
        """
        for label in self.segm.labels:
            seg = self.segm.get_segment(label)
            assert isinstance(seg, Segment)
            assert seg.label == label

    def test_get_segment_matches_segments(self):
        """
        Test that get_segment returns the same data as indexing into the
        segments property.
        """
        for idx, label in enumerate(self.segm.labels):
            seg_new = self.segm.get_segment(label)
            seg_old = self.segm.segments[idx]
            assert seg_new.label == seg_old.label
            assert seg_new.slices == seg_old.slices
            assert seg_new.area == seg_old.area
            assert seg_new.bbox == seg_old.bbox
            assert_equal(seg_new.data, seg_old.data)

    def test_get_segment_invalid_label(self):
        """
        Test that get_segment raises ValueError for an invalid label.
        """
        match = 'is invalid'
        with pytest.raises(ValueError, match=match):
            self.segm.get_segment(99)
        with pytest.raises(ValueError, match=match):
            self.segm.get_segment(0)

    @pytest.mark.skipif(not HAS_RASTERIO, reason='rasterio is required')
    @pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
    def test_get_segment_polygon_matches(self):
        """
        Test that get_segment produces the same polygon as the
        segments property.
        """
        for idx, label in enumerate(self.segm.labels):
            seg_new = self.segm.get_segment(label)
            seg_old = self.segm.segments[idx]
            assert seg_new.polygon is not None
            assert seg_new.polygon.equals(seg_old.polygon)

    @pytest.mark.skipif(not HAS_RASTERIO, reason='rasterio is required')
    @pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
    def test_get_segment_polygon_multipolygon(self):
        """
        Test that get_segment returns a MultiPolygon for a
        noncontiguous segment.
        """
        # shapely is an optional dependency
        from shapely import MultiPolygon

        data = np.zeros((10, 10), dtype=int)
        data[1:3, 1:3] = 1
        data[7:9, 7:9] = 1
        segm = SegmentationImage(data)
        seg = segm.get_segment(1)
        assert isinstance(seg.polygon, MultiPolygon)

    def test_get_segment_no_rasterio(self, monkeypatch):
        """
        Test that get_segment returns polygon=None without
        rasterio/shapely.
        """
        monkeypatch.setattr(segm_core, 'HAS_RASTERIO', False)

        segm = SegmentationImage(self.data.copy())
        seg = segm.get_segment(1)
        assert isinstance(seg, Segment)
        assert seg.polygon is None

    def test_get_segments_basic(self):
        """
        Test that get_segments returns a list of Segments in the
        correct order.
        """
        labels = [7, 3, 1]
        segs = self.segm.get_segments(labels)
        assert len(segs) == 3
        assert [s.label for s in segs] == labels

    def test_get_segments_single_label(self):
        """
        Test that get_segments works with a scalar label.
        """
        segs = self.segm.get_segments(5)
        assert len(segs) == 1
        assert segs[0].label == 5

    def test_get_segments_invalid_label(self):
        """
        Test that get_segments raises ValueError for invalid labels.
        """
        match = 'is invalid'
        with pytest.raises(ValueError, match=match):
            self.segm.get_segments(99)

        match = 'are invalid'
        with pytest.raises(ValueError, match=match):
            self.segm.get_segments([1, 99, 200])

    def test_get_segment_multiple_labels(self):
        """
        Test that get_segment raises TypeError for multiple labels.
        """
        match = 'label must be a scalar value'
        with pytest.raises(TypeError, match=match):
            self.segm.get_segment([1, 3])
        with pytest.raises(TypeError, match=match):
            self.segm.get_segment(np.array([1, 3]))

    @pytest.mark.skipif(not HAS_RASTERIO, reason='rasterio is required')
    @pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
    def test_get_segment_polygon_empty_geopolys(self):
        """
        Test that _make_polygon_for_label returns None when rasterio
        returns no polygons for the target label.
        """
        def fake_shapes(_data, **_kwargs):
            # Return no polygons at all
            return iter([])

        with patch('rasterio.features.shapes', fake_shapes):
            seg = self.segm.get_segment(1)
        assert seg.polygon is None

    def test_get_segments_matches_segments(self):
        """
        Test that get_segments results match the segments property.
        """
        labels = list(self.segm.labels)
        segs = self.segm.get_segments(labels)
        for seg_new, seg_old in zip(segs, self.segm.segments, strict=True):
            assert seg_new.label == seg_old.label
            assert seg_new.slices == seg_old.slices
            assert seg_new.area == seg_old.area
            assert seg_new.bbox == seg_old.bbox

    def test_get_segments_label_dtype(self):
        """
        Test that segment label dtype matches the segmentation image
        label dtype.
        """
        labels = [1, 5]
        segs = self.segm.get_segments(labels)
        expected_dtype = self.segm.labels.dtype
        for seg in segs:
            assert seg.label.dtype == expected_dtype


@pytest.mark.skipif(not HAS_RASTERIO, reason='rasterio is required')
@pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
class TestGetPolygon:
    """
    Tests for get_polygon and get_polygons methods.
    """

    @pytest.fixture(autouse=True)
    def setup(self, segm_data):
        self.data = segm_data
        self.segm = SegmentationImage(self.data)

    def test_get_polygon_basic(self):
        """
        Test that get_polygon returns a Shapely geometry for each label.
        """
        # shapely is an optional dependency
        from shapely import MultiPolygon, Polygon

        for label in self.segm.labels:
            poly = self.segm.get_polygon(label)
            assert isinstance(poly, (Polygon, MultiPolygon))

    def test_get_polygon_matches_polygons(self):
        """
        Test that get_polygon matches the polygons property.
        """
        for idx, label in enumerate(self.segm.labels):
            poly_new = self.segm.get_polygon(label)
            poly_old = self.segm.polygons[idx]
            assert poly_new.equals(poly_old)

    def test_get_polygon_invalid_label(self):
        """
        Test that get_polygon raises ValueError for an invalid label.
        """
        match = 'is invalid'
        with pytest.raises(ValueError, match=match):
            self.segm.get_polygon(99)

    def test_get_polygon_multiple_labels(self):
        """
        Test that get_polygon raises TypeError for nonscalar input.
        """
        match = 'label must be a scalar value'
        with pytest.raises(TypeError, match=match):
            self.segm.get_polygon([1, 3])

    def test_get_polygon_no_rasterio(self, monkeypatch):
        """
        Test that get_polygon returns None without rasterio/shapely.
        """
        monkeypatch.setattr(segm_core, 'HAS_RASTERIO', False)
        segm = SegmentationImage(self.data.copy())
        assert segm.get_polygon(1) is None

    def test_get_polygons_basic(self):
        """
        Test that get_polygons returns a list in the correct order.
        """
        # shapely is an optional dependency
        from shapely import MultiPolygon, Polygon

        labels = [7, 3, 1]
        polys = self.segm.get_polygons(labels)
        assert len(polys) == 3
        for poly in polys:
            assert isinstance(poly, (Polygon, MultiPolygon))

    def test_get_polygons_matches_polygons(self):
        """
        Test that get_polygons results match the polygons property.
        """
        labels = list(self.segm.labels)
        polys_new = self.segm.get_polygons(labels)
        polys_old = self.segm.polygons
        for p_new, p_old in zip(polys_new, polys_old, strict=True):
            assert p_new.equals(p_old)

    def test_get_polygons_invalid_label(self):
        """
        Test that get_polygons raises ValueError for invalid labels.
        """
        match = 'is invalid'
        with pytest.raises(ValueError, match=match):
            self.segm.get_polygons(99)

    def test_get_polygon_empty_geopolys(self):
        """
        Test that get_polygon returns None when rasterio yields no
        polygons.
        """
        def fake_shapes(_data, **_kwargs):
            return iter([])

        with patch('rasterio.features.shapes', fake_shapes):
            poly = self.segm.get_polygon(1)
        assert poly is None

    def test_make_polygon_none_slice(self):
        """
        Test that _make_polygon returns None when slc is None.
        """
        assert self.segm._make_polygon(99, None) is None


@pytest.mark.skipif(not HAS_RASTERIO, reason='rasterio is required')
@pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
@pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
class TestGetPatch:
    """
    Tests for get_patch and get_patches methods.
    """

    @pytest.fixture(autouse=True)
    def setup(self, segm_data):
        self.data = segm_data
        self.segm = SegmentationImage(self.data)

    def test_get_patch_basic(self):
        """
        Test that get_patch returns a PathPatch for each label.
        """
        # matplotlib is an optional dependency
        from matplotlib.patches import PathPatch

        for label in self.segm.labels:
            p = self.segm.get_patch(label)
            assert isinstance(p, PathPatch)

    def test_get_patch_kwargs(self):
        """
        Test that get_patch passes kwargs to PathPatch.
        """
        p = self.segm.get_patch(1, edgecolor='red', facecolor='blue')
        assert p.get_edgecolor()[0] == pytest.approx(1.0)  # red channel
        assert p.get_facecolor()[2] == pytest.approx(1.0)  # blue channel

    def test_get_patch_invalid_label(self):
        """
        Test that get_patch raises ValueError for an invalid label.
        """
        match = 'is invalid'
        with pytest.raises(ValueError, match=match):
            self.segm.get_patch(99)

    def test_get_patch_multiple_labels(self):
        """
        Test that get_patch raises TypeError for nonscalar input.
        """
        match = 'label must be a scalar value'
        with pytest.raises(TypeError, match=match):
            self.segm.get_patch([1, 3])

    def test_get_patches_basic(self):
        """
        Test that get_patches returns a list in the correct order.
        """
        # matplotlib is an optional dependency
        from matplotlib.patches import PathPatch

        labels = [7, 3, 1]
        patches = self.segm.get_patches(labels)
        assert len(patches) == 3
        for p in patches:
            assert isinstance(p, PathPatch)

    def test_get_patches_matches_to_patches(self):
        """
        Test that get_patches results have the same path vertices as
        to_patches for the same labels.
        """
        labels = list(self.segm.labels)
        patches_new = self.segm.get_patches(labels)
        patches_old = self.segm.to_patches()
        for p_new, p_old in zip(patches_new, patches_old, strict=True):
            assert_equal(p_new.get_path().vertices, p_old.get_path().vertices)

    def test_get_patches_invalid_label(self):
        """
        Test that get_patches raises ValueError for invalid labels.
        """
        match = 'is invalid'
        with pytest.raises(ValueError, match=match):
            self.segm.get_patches(99)


@pytest.mark.skipif(not HAS_RASTERIO, reason='rasterio is required')
@pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
class TestLabelAboveInt32:
    """
    Tests for the single-label polygon, patch, and region methods with
    a label above the int32 range.
    """

    @pytest.fixture(autouse=True)
    def setup(self, segm_data):
        self.label = 2**40
        data = segm_data.astype(np.int64)
        data[data == 7] = self.label
        self.segm = SegmentationImage(data)
        self.ref = SegmentationImage(segm_data)

    def test_get_polygon(self):
        """
        Test that get_polygon and get_polygons return the polygon.
        """
        ref_poly = self.ref.get_polygon(7)
        assert self.segm.get_polygon(self.label).equals(ref_poly)
        polygons = self.segm.get_polygons([1, self.label])
        assert polygons[0].equals(self.ref.get_polygon(1))
        assert polygons[1].equals(ref_poly)

    def test_get_segment(self):
        """
        Test that get_segment returns a segment with its polygon.
        """
        segment = self.segm.get_segment(self.label)
        assert segment.polygon.equals(self.ref.get_polygon(7))

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_get_patch(self):
        """
        Test that get_patch and get_patches return the patch.
        """
        ref_verts = self.ref.get_patch(7).get_verts()
        assert_allclose(self.segm.get_patch(self.label).get_verts(),
                        ref_verts)
        patches = self.segm.get_patches([1, self.label])
        assert_allclose(patches[1].get_verts(), ref_verts)

    @pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
    def test_get_region(self):
        """
        Test that get_region and get_regions return the region.
        """
        ref_region = self.ref.get_region(7)
        region = self.segm.get_region(self.label)
        assert_allclose(region.vertices.xy, ref_region.vertices.xy)
        assert region.meta['label'] == self.label
        regions = self.segm.get_regions([1, self.label])
        assert_allclose(regions[1].vertices.xy, ref_region.vertices.xy)


@pytest.mark.parametrize('missing', ['HAS_RASTERIO', 'HAS_SHAPELY'])
class TestMissingPolygonDependency:
    """
    Tests for the single-label patch and region methods when rasterio
    or shapely is not installed.
    """

    @pytest.fixture(autouse=True)
    def setup(self, segm_data, monkeypatch, missing):
        monkeypatch.setattr(segm_core, missing, False)
        self.segm = SegmentationImage(segm_data)

    def test_get_patch(self):
        """
        Test that get_patch returns None.
        """
        assert self.segm.get_patch(1) is None

    def test_get_patches(self):
        """
        Test that get_patches returns a list of None.
        """
        assert self.segm.get_patches([1, 3]) == [None, None]
        assert self.segm.get_patches(5) == [None]

    def test_get_region(self):
        """
        Test that get_region returns None.
        """
        assert self.segm.get_region(1) is None

    def test_get_regions(self):
        """
        Test that get_regions returns a list of None.
        """
        assert self.segm.get_regions([1, 3]) == [None, None]
        assert self.segm.get_regions(5) == [None]


@pytest.mark.skipif(not HAS_RASTERIO, reason='rasterio is required')
@pytest.mark.skipif(not HAS_SHAPELY, reason='shapely is required')
@pytest.mark.skipif(not HAS_REGIONS, reason='regions is required')
class TestGetRegion:
    """
    Tests for get_region and get_regions methods.
    """

    @pytest.fixture(autouse=True)
    def setup(self, segm_data):
        self.data = segm_data
        self.segm = SegmentationImage(self.data)

    def test_get_region_basic(self):
        """
        Test that get_region returns a PolygonPixelRegion for each label.
        """
        # regions is an optional dependency
        from regions import PolygonPixelRegion

        for label in self.segm.labels:
            region = self.segm.get_region(label)
            assert isinstance(region, PolygonPixelRegion)
            assert region.meta['label'] == label

    def test_get_region_matches_to_regions(self):
        """
        Test that get_region matches the to_regions output.
        """
        old_regions = self.segm.to_regions()
        label_to_old = {}
        for r in old_regions:
            lbl = r.meta['label']
            label_to_old.setdefault(lbl, r)

        for label in self.segm.labels:
            r_new = self.segm.get_region(label)
            r_old = label_to_old[label]
            assert_equal(r_new.vertices.x, r_old.vertices.x)
            assert_equal(r_new.vertices.y, r_old.vertices.y)

    def test_get_region_invalid_label(self):
        """
        Test that get_region raises ValueError for an invalid label.
        """
        match = 'is invalid'
        with pytest.raises(ValueError, match=match):
            self.segm.get_region(99)

    def test_get_region_multiple_labels(self):
        """
        Test that get_region raises TypeError for nonscalar input.
        """
        match = 'label must be a scalar value'
        with pytest.raises(TypeError, match=match):
            self.segm.get_region([1, 3])

    def test_get_region_multipolygon(self):
        """
        Test that get_region returns a Regions object for a
        noncontiguous (MultiPolygon) segment.
        """
        # regions is an optional dependency
        from regions import Regions

        data = np.zeros((10, 10), dtype=int)
        data[1:3, 1:3] = 1
        data[7:9, 7:9] = 1
        segm = SegmentationImage(data)
        region = segm.get_region(1)
        assert isinstance(region, Regions)

    def test_get_regions_basic(self):
        """
        Test that get_regions returns a list in the correct order.
        """
        # regions is an optional dependency
        from regions import PolygonPixelRegion

        labels = [7, 3, 1]
        regions = self.segm.get_regions(labels)
        assert len(regions) == 3
        for region, label in zip(regions, labels, strict=True):
            assert isinstance(region, PolygonPixelRegion)
            assert region.meta['label'] == label

    def test_get_regions_invalid_label(self):
        """
        Test that get_regions raises ValueError for invalid labels.
        """
        match = 'is invalid'
        with pytest.raises(ValueError, match=match):
            self.segm.get_regions(99)

    def test_to_regions_visual_kwargs(self):
        """
        Test that to_regions passes visual kwargs to the regions.
        """
        # regions is an optional dependency
        from regions import PolygonPixelRegion

        regions = self.segm.to_regions(edgecolor='red', linewidth=2)
        for region in regions:
            assert isinstance(region, PolygonPixelRegion)
            assert region.visual['edgecolor'] == 'red'
            assert region.visual['linewidth'] == 2

    def test_get_region_visual_kwargs(self):
        """
        Test that get_region passes visual kwargs to the region.
        """
        region = self.segm.get_region(1, edgecolor='blue', linewidth=3)
        assert region.visual['edgecolor'] == 'blue'
        assert region.visual['linewidth'] == 3

    def test_get_regions_visual_kwargs(self):
        """
        Test that get_regions passes visual kwargs to the regions.
        """
        regions = self.segm.get_regions([1, 3], color='green')
        for region in regions:
            assert region.visual['color'] == 'green'

    def test_to_regions_no_visual_kwargs(self):
        """
        Test that to_regions with no kwargs has no visual attributes.
        """
        regions = self.segm.to_regions()
        for region in regions:
            assert not region.visual


class TestThreadSafety:
    """
    Thread-safety tests for the SegmentationImage class.
    """

    @pytest.fixture(autouse=True)
    def setup(self, segm_data):
        self.data = segm_data

    def test_concurrent_cached_property_access(self):
        """
        Test concurrent first access of cached properties on a shared
        segmentation image.

        cached_property does not lock, so concurrent first accesses may
        run a getter more than once, but every thread must see values
        identical to the serial computation.
        """
        expected = SegmentationImage(self.data.copy())
        segm = SegmentationImage(self.data.copy())

        n_threads = 8
        barrier = threading.Barrier(n_threads)

        def worker(_):
            barrier.wait()
            return (segm.labels, segm.areas, segm.slices,
                    segm.missing_labels)

        with ThreadPoolExecutor(max_workers=n_threads) as executor:
            results = list(executor.map(worker, range(n_threads)))

        for labels, areas, slices, missing_labels in results:
            assert_equal(labels, expected.labels)
            assert_equal(areas, expected.areas)
            assert slices == expected.slices
            assert_equal(missing_labels, expected.missing_labels)

    def test_concurrent_copy_and_property_access(self):
        """
        Regression test that a shared segmentation image can be copied
        while other threads read its cached properties.

        A deep copy iterates the instance dict. On a free-threaded build
        this raised "dictionary changed size during iteration" when
        another thread added a cached property at the same time.
        """
        names = ('labels', 'areas', 'missing_labels', 'max_label',
                 'n_labels', 'is_consecutive', 'background_area', 'shape')
        expected_segm = SegmentationImage(self.data.copy())
        expected = {name: getattr(expected_segm, name) for name in names}

        n_threads = 8
        for _ in range(50):
            segm = SegmentationImage(self.data.copy())
            barrier = threading.Barrier(n_threads)

            def worker(start, *, segm=segm, barrier=barrier):
                barrier.wait()
                result = []
                for name in names[start:] + names[:start]:
                    _ = getattr(segm, name)
                    result.append((name, getattr(segm.copy(), name)))
                return result

            with ThreadPoolExecutor(max_workers=n_threads) as executor:
                results = list(executor.map(worker, range(n_threads)))

            for result in results:
                for name, value in result:
                    assert_equal(value, expected[name])

    def test_concurrent_cached_properties_introspection(self):
        """
        Test concurrent access of _cached_properties on instances of a
        fresh subclass.

        The names are found when the class is created, so the threads
        only read them.
        """
        class FreshSegm(SegmentationImage):
            pass

        segms = [FreshSegm(self.data.copy()) for _ in range(8)]

        n_threads = len(segms)
        barrier = threading.Barrier(n_threads)

        def worker(segm):
            barrier.wait()
            return segm._cached_properties

        with ThreadPoolExecutor(max_workers=n_threads) as executor:
            results = list(executor.map(worker, segms))

        assert all(result == results[0] for result in results)
        assert 'areas' in results[0]


@pytest.mark.thread_unsafe(reason='rasterio is not thread-safe')
def test_segment_deprecations(segm_data):
    segment_map = SegmentationImage(segm_data)
    segments = segment_map.segments
    match = 'attribute was deprecated'
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        _ = segments[0].data_ma


def _make_label_array():
    """
    Make a segmentation array with nonconsecutive labels, labels that
    touch every edge, a label split into two regions, and a label that
    surrounds another.
    """
    data = np.zeros((40, 50), dtype=int)
    data[0:3, 0:4] = 7
    data[37:40, 46:50] = 7  # second region of label 7
    data[10:20, 10:25] = 3
    data[13:16, 14:18] = 90  # inside label 3
    data[30, 5:45] = 12
    data[5:35, 49] = 120
    data[22, 30] = 1
    return data


@pytest.mark.parametrize('dtype', ['i1', 'u1', 'i2', 'u2', 'i4', 'u4', 'i8',
                                   'u8', '>i4', '>i8'])
@pytest.mark.parametrize('layout', ['C', 'F', 'strided', 'read-only'])
def test_label_stats_matches_numpy(dtype, layout):
    """
    Test that the labels, areas, and slices of a segmentation image
    are identical to those of numpy.unique and scipy find_objects for
    every integer dtype and memory layout, both for a validated and a
    prevalidated array.
    """
    data = _make_label_array().astype(dtype)
    if layout == 'F':
        data = np.asfortranarray(data)
    elif layout == 'strided':
        data = np.repeat(np.repeat(data, 2, axis=0), 2, axis=1)[::2, ::2]
    elif layout == 'read-only':
        data.setflags(write=False)

    labels, areas = np.unique(data[data != 0], return_counts=True)
    slices = [slc for slc in find_objects(data) if slc is not None]

    for segm in (SegmentationImage(data),
                 SegmentationImage._from_data(data)):
        assert_equal(segm.labels, labels)
        assert segm.labels.dtype == labels.dtype
        assert_equal(segm.areas, areas)
        assert segm.areas.dtype == areas.dtype
        assert segm.slices == slices
        for slc in segm.slices:
            for item in slc:
                assert type(item.start) is int
                assert type(item.stop) is int
                assert item.step is None


@pytest.mark.parametrize('dtype', [np.int32, np.int64])
def test_label_stats_kernel(dtype):
    """
    Test the per-label counts and bounding boxes of the kernel, and
    that it declines arrays with negative or too-large labels.
    """
    data = _make_label_array().astype(dtype)
    vmin, vmax, counts, ymin, ymax, xmin, xmax = label_stats(data, 1000)
    assert (vmin, vmax) == (0, 120)
    assert_equal(counts, np.bincount(data.ravel(), minlength=121)
                 * (np.arange(121) > 0))
    for label, slc in enumerate(find_objects(data), start=1):
        if slc is None:
            assert counts[label] == 0
            continue
        assert (ymin[label], ymax[label] + 1) == (slc[0].start, slc[0].stop)
        assert (xmin[label], xmax[label] + 1) == (slc[1].start, slc[1].stop)

    # A label equal to the limit
    result = label_stats(data, 120)
    assert result[:2] == (0, 120)
    assert_equal(result[2], counts)
    for item, expected in zip(result[3:], (ymin, ymax, xmin, xmax),
                              strict=True):
        assert_equal(item[counts > 0], expected[counts > 0])

    # A label above the limit
    result = label_stats(data, 119)
    assert result[:2] == (0, 120)
    assert all(item is None for item in result[2:])

    # A negative value
    data[0, 10] = -4
    result = label_stats(data, 1000)
    assert result[:2] == (-4, 120)
    assert all(item is None for item in result[2:])

    # A zero-size array
    result = label_stats(np.zeros((0, 5), dtype=dtype), 1000)
    assert result[:2] == (0, 0)
    assert all(item is None for item in result[2:])


def test_label_stats_fallback():
    """
    Test that arrays the kernel does not measure directly (very large
    labels, unsigned 64-bit labels, and arrays that are not 2D) give
    the same labels, areas, and slices.
    """
    data = _make_label_array()
    labels, areas = np.unique(data[data != 0], return_counts=True)
    slices = [slc for slc in find_objects(data) if slc is not None]

    # A label above the limit of the kernel
    large = data.astype(np.int32)
    large[large == 120] = 70000
    segm = SegmentationImage(large)
    assert_equal(segm.labels, [1, 3, 7, 12, 90, 70000])
    assert segm.labels.dtype == np.int32
    assert_equal(segm.areas, areas)
    assert segm.slices == [slc for slc in find_objects(large)
                           if slc is not None]

    # Unsigned 64-bit labels, including one above the int64 range
    data_u8 = data.astype(np.uint64)
    segm = SegmentationImage(data_u8)
    assert_equal(segm.labels, labels)
    assert segm.labels.dtype == np.uint64
    assert_equal(segm.areas, areas)
    assert segm.slices == slices
    data_u8[data_u8 == 120] = 2**64 - 1
    segm = SegmentationImage(data_u8)
    assert segm.labels[-1] == 2**64 - 1
    assert_equal(segm.areas, areas)
    assert segm.slices == slices

    # A 3D array
    cube = np.stack((data, data, np.zeros_like(data)))
    segm = SegmentationImage(cube)
    assert segm._label_stats[2] is None
    assert_equal(segm.labels, labels)
    assert_equal(segm.areas, 2 * areas)
    assert segm.slices == [slc for slc in find_objects(cube)
                           if slc is not None]

    # An array with no labels
    segm = SegmentationImage(np.zeros((4, 5), dtype=int))
    assert segm.n_labels == 0
    assert len(segm.areas) == 0
    assert segm.slices == []


@pytest.mark.parametrize('dtype', [np.int32, np.int64, np.uint64])
@pytest.mark.parametrize('shape', [(0, 5), (5, 0), (0, 0), (0, 4, 5)])
def test_zero_size_array(dtype, shape):
    """
    Regression test that a zero-size segmentation array has no labels,
    areas, or slices.

    scipy find_objects raises an error for a zero-size array.
    """
    data = np.zeros(shape, dtype=dtype)
    for segm in (SegmentationImage(data),
                 SegmentationImage._from_data(data)):
        assert segm.n_labels == 0
        assert len(segm.areas) == 0
        assert segm.slices == []


def test_label_stats_uint64_small_labels(monkeypatch):
    """
    Test that an unsigned 64-bit array whose labels fit in the per-label
    arrays is measured directly by the kernel, without first being
    mapped to consecutive labels.
    """
    calls = []
    original = segm_core.label_stats

    def recording_label_stats(segm, max_label_limit):
        calls.append((segm.dtype, max_label_limit))
        return original(segm, max_label_limit)

    monkeypatch.setattr(segm_core, 'label_stats', recording_label_stats)

    data = _make_label_array()
    expected = SegmentationImage(data)
    calls.clear()

    segm = SegmentationImage(data.astype(np.uint64))
    assert calls == [(np.dtype(np.int64), 65536)]
    assert_equal(segm.labels, expected.labels)
    assert segm.labels.dtype == np.uint64
    assert_equal(segm.areas, expected.areas)
    assert segm.slices == expected.slices

    # A zero-size array has no maximum value
    segm = SegmentationImage._from_data(np.zeros((0, 5), dtype=np.uint64))
    assert segm.n_labels == 0
    assert len(segm.areas) == 0

    # Other arrays are cast to the smallest kernel dtype that holds them
    for dtype, kernel_dtype in (('u2', np.int32), ('>i4', np.int32),
                                ('u4', np.int64), ('>i8', np.int64)):
        calls.clear()
        segm = SegmentationImage(data.astype(dtype))
        assert calls == [(np.dtype(kernel_dtype), 65536)]
        assert_equal(segm.labels, expected.labels)


def _make_huge_label_pair(dtype):
    """
    Return a segmentation image with ordinary labels and one with the
    same segments but with labels near 2**40, in the same order.
    """
    data = _make_label_array()
    huge = data.astype(dtype)
    for label in np.unique(data[data != 0]):
        huge[data == label] = 2**40 + 1000 * int(label)
    return SegmentationImage(data), SegmentationImage(huge)


@pytest.mark.thread_unsafe(reason='rasterio is not thread-safe')
@pytest.mark.parametrize('dtype', [np.int64, np.uint64])
def test_huge_labels(dtype):
    """
    Regression test that the slices of an image with huge label values
    are measured with memory set by the number of labels.

    scipy find_objects allocates one entry for every label value up to
    the maximum, so it runs out of memory for such labels.
    """
    # The label order is kept, so the slices order is unchanged
    expected, segm_huge = _make_huge_label_pair(dtype)
    huge = segm_huge.data

    for segm in (SegmentationImage(huge),
                 SegmentationImage._from_data(huge)):
        assert_equal(segm.labels,
                     2**40 + 1000 * expected.labels.astype(np.int64))
        assert segm.labels.dtype == dtype
        assert_equal(segm.areas, expected.areas)
        assert segm.slices == expected.slices
        assert type(segm.slices[0][0].start) is int
        assert [bbox.shape for bbox in segm.bbox] == [
            bbox.shape for bbox in expected.bbox]
        segment = segm.get_segment(int(segm.labels[1]))
        assert segment.area == expected.areas[1]


@pytest.mark.parametrize('dtype', [np.int32, np.int64, np.uint64])
@pytest.mark.parametrize('layout', ['C', 'F', 'strided', 'read-only'])
def test_large_labels_layout(dtype, layout):
    """
    Test that an array whose labels are mapped to consecutive labels
    before it is measured gives the labels, areas, and slices of the
    same array with small labels, for every memory layout.
    """
    data = _make_label_array()
    expected = SegmentationImage(data)
    offset = 10**6
    large = np.where(data > 0, data + offset, 0).astype(dtype)
    if layout == 'F':
        large = np.asfortranarray(large)
    elif layout == 'strided':
        large = np.repeat(np.repeat(large, 2, axis=0), 2, axis=1)[::2, ::2]
    elif layout == 'read-only':
        large.setflags(write=False)

    for segm in (SegmentationImage(large),
                 SegmentationImage._from_data(large)):
        assert_equal(segm.labels, expected.labels + offset)
        assert segm.labels.dtype == dtype
        assert_equal(segm.areas, expected.areas)
        assert segm.areas.dtype == expected.areas.dtype
        assert segm.slices == expected.slices


@pytest.mark.parametrize('dtype', [np.int64, np.uint64])
def test_huge_labels_relabel(dtype):
    """
    Regression test that the relabeling methods work for an image with
    huge label values, with memory set by the number of labels.

    The relabeling maps were arrays with one element for every label
    value up to the maximum, so they ran out of memory for such labels.
    """
    ref, segm = _make_huge_label_pair(dtype)
    ref_labels = ref.labels
    labels = segm.labels

    segm.relabel_consecutive()
    ref.relabel_consecutive()
    assert_equal(segm.data, ref.data)
    assert segm.data.dtype == dtype
    assert segm.slices == ref.slices

    ref, segm = _make_huge_label_pair(dtype)
    segm.relabel_consecutive(start_label=2**41)
    assert_equal(segm.labels,
                 2**41 + np.arange(len(labels), dtype=np.int64))
    assert_equal(segm.areas, ref.areas)

    for relabel in (False, True):
        ref, segm = _make_huge_label_pair(dtype)
        segm.reassign_labels(labels[[1, 2]], new_label=int(labels[0]),
                             relabel=relabel)
        ref.reassign_labels(ref_labels[[1, 2]], new_label=int(ref_labels[0]),
                            relabel=relabel)
        assert_equal(segm.data != 0, ref.data != 0)
        assert_equal(segm.areas, ref.areas)
        if relabel:
            assert_equal(segm.data, ref.data)
        else:
            assert_equal(segm.labels, labels[[0, 3, 4, 5]])

        ref, segm = _make_huge_label_pair(dtype)
        segm.remove_labels(labels[::2], relabel=relabel)
        ref.remove_labels(ref_labels[::2], relabel=relabel)
        assert_equal(segm.areas, ref.areas)
        assert_equal(segm.labels,
                     ref.labels if relabel else labels[1::2])

        ref, segm = _make_huge_label_pair(dtype)
        segm.keep_labels(labels[::2], relabel=relabel)
        ref.keep_labels(ref_labels[::2], relabel=relabel)
        assert_equal(segm.areas, ref.areas)
        assert_equal(segm.labels, ref.labels if relabel else labels[::2])


# The offsets of the labels of _make_label_array that fit in each dtype
_RELABEL_DTYPE_OFFSETS = [
    (dtype, offset)
    for dtype in ('i2', 'u4', 'i8', 'u8', '>i2', '>i4', '>u4', '>i8', '>u8')
    for offset in (0, 10000, 10**6, 2**40)
    if offset + 120 <= np.iinfo(dtype).max]


@pytest.mark.parametrize(('dtype', 'offset'), _RELABEL_DTYPE_OFFSETS)
def test_relabel_preserves_dtype(dtype, offset):
    """
    Test that the relabeling methods keep the dtype of the segmentation
    array, including its byte order, both for labels that are relabeled
    with an array indexed by the label value and for larger labels.
    """
    dtype = np.dtype(dtype)
    data = _make_label_array()
    ref_labels = SegmentationImage(data).labels
    data = np.where(data > 0, data.astype(np.int64) + offset,
                    0).astype(dtype)
    labels = SegmentationImage(data).labels
    assert labels.dtype == dtype

    def relabel_consecutive(segm, ref):
        segm.relabel_consecutive()
        ref.relabel_consecutive()

    def relabel_consecutive_start(segm, ref):
        segm.relabel_consecutive(start_label=5)
        ref.relabel_consecutive(start_label=5)

    def reassign_labels(segm, ref, relabel):
        segm.reassign_labels(labels[[1, 2]], new_label=int(labels[0]),
                             relabel=relabel)
        ref.reassign_labels(ref_labels[[1, 2]],
                            new_label=int(ref_labels[0]), relabel=relabel)

    def keep_labels(segm, ref, relabel):
        segm.keep_labels(labels[::2], relabel=relabel)
        ref.keep_labels(ref_labels[::2], relabel=relabel)

    def remove_labels(segm, ref, relabel):
        segm.remove_labels(labels[::2], relabel=relabel)
        ref.remove_labels(ref_labels[::2], relabel=relabel)

    funcs = [relabel_consecutive, relabel_consecutive_start]
    for func in (reassign_labels, keep_labels, remove_labels):
        funcs.extend([partial(func, relabel=False),
                      partial(func, relabel=True)])

    for func in funcs:
        segm = SegmentationImage(data.copy())
        ref = SegmentationImage(_make_label_array())
        func(segm, ref)
        assert segm.data.dtype == dtype
        assert segm.data.dtype.byteorder == dtype.byteorder
        assert segm.labels.dtype == dtype
        assert segm.labels.dtype.byteorder == dtype.byteorder
        assert_equal(segm.data != 0, ref.data != 0)
        assert_equal(segm.areas, ref.areas)
        assert segm.slices == ref.slices


def test_huge_labels_relabel_maps():
    """
    Test that relabeling an image with huge label values translates the
    deblending label map and the per-label flags.
    """
    ref, segm = _make_huge_label_pair(np.int64)
    labels = segm.labels
    segm._deblend_label_map = {5: labels[[1, 4]]}
    segm._flags_map = {int(labels[1]): 1, int(labels[4]): 3,
                       int(labels[5]): 4}
    segm.relabel_consecutive()
    assert_equal(segm._deblend_label_map[5], [2, 5])
    assert segm._flags_map == {2: 1, 5: 3, 6: 4}
    ref.relabel_consecutive()
    assert_equal(segm.data, ref.data)


@pytest.mark.parametrize('dtype', [np.int32, np.int64, np.uint64])
def test_sparse_relabel_map(dtype):
    """
    Test that the sparse relabeling map returns the same values as the
    dense array for labels, and zero for every other value.
    """
    labels = np.array([3, 4, 17, 250, 60000], dtype=dtype)
    new_labels = np.array([9, 1, 0, 7, 2], dtype=dtype)
    dense = segm_core._make_relabel_map(labels, new_labels, 10**7)
    assert isinstance(dense, np.ndarray)
    sparse = segm_core._SparseRelabelMap(labels, new_labels)

    index = np.array([[0, 3, 4], [17, 250, 60000], [5, 1, 59999]],
                     dtype=dtype)
    result = sparse[index]
    assert_equal(result, dense[index])
    assert result.dtype == dtype
    assert result.shape == index.shape
    for label in (0, 3, 250, 60000, 2):
        assert int(sparse[label]) == int(dense[label])
    assert int(sparse[60001]) == 0
    assert_equal(sparse[labels.astype(np.int64)], new_labels)

    # A small array with large labels gets the sparse map
    sparse = segm_core._make_relabel_map(labels + 2**20, new_labels, 100)
    assert isinstance(sparse, segm_core._SparseRelabelMap)
    assert_equal(sparse[labels + 2**20], new_labels)


def test_label_stats_reset_on_reassignment():
    """
    Test that the slices follow the data when it is reassigned or
    relabeled.
    """
    data = _make_label_array()
    segm = SegmentationImage(data)
    _ = segm.slices

    data2 = np.zeros_like(data)
    data2[5:9, 6:11] = 4
    segm.data = data2
    assert_equal(segm.labels, [4])
    assert segm.slices == [(slice(5, 9), slice(6, 11))]

    segm = SegmentationImage(data)
    expected = SegmentationImage(data).slices
    segm.relabel_consecutive()
    assert segm.slices == expected
    segm.remove_label(1)
    assert segm.slices == [slc for slc in find_objects(segm.data)
                           if slc is not None]
