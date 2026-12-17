# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the catalog module.
"""

import threading
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import cached_property
from io import StringIO
from unittest.mock import patch

import astropy.units as u
import numpy as np
import pytest
from astropy.convolution import convolve
from astropy.coordinates import SkyCoord
from astropy.modeling.models import Gaussian2D
from astropy.table import QTable
from astropy.utils.masked import Masked
from astropy.wcs import WCS
from numpy.testing import assert_allclose, assert_equal

import photutils
from photutils.aperture import (BoundingBox, CircularAperture,
                                EllipticalAperture, aperture_photometry)
from photutils.background import Background2D, MedianBackground
from photutils.centroids import centroid_quadratic
from photutils.segmentation import catalog as catalog_module
from photutils.segmentation.catalog import SourceCatalog
from photutils.segmentation.core import SegmentationImage
from photutils.segmentation.deblend import deblend_sources
from photutils.segmentation.detect import detect_sources
from photutils.segmentation.finder import SourceFinder
from photutils.segmentation.flags import SEGMENTATION_FLAGS
from photutils.segmentation.tests._batch_scene import make_batch_scene
from photutils.segmentation.utils import make_2dgaussian_kernel
from photutils.simulation import make_gaussian_noise, make_gwcs, make_wcs
from photutils.tests.helpers import make_100gaussians_image
from photutils.utils._optional_deps import HAS_GWCS, HAS_MATPLOTLIB
from photutils.utils._wcs_helpers import compute_pixel_to_sky_jacobians
from photutils.utils.cutouts import CutoutImage
from photutils.utils.exceptions import PhotutilsDeprecationWarning
from photutils.utils.tests.wcs_test_helpers import INVALID_WCS_PARAMS
from photutils.utils.wcs import pixel_to_sky_covariance


@pytest.fixture
def single_source_catalog():
    """
    A single-source SourceCatalog from a Gaussian on a 51x51 grid.

    Returns ``(data, segm, cat)``.
    """
    yy, xx = np.mgrid[0:51, 0:51]
    g1 = Gaussian2D(100, 25, 25, 5, 5)
    data = g1(xx, yy)
    segm = detect_sources(data, 10.0, n_pixels=5)
    cat = SourceCatalog(data, segm)
    return data, segm, cat


@pytest.fixture
def gauss_101_data():
    """
    A single-source Gaussian on a 101x101 grid.

    Returns ``(data, segm)``.
    """
    yy, xx = np.mgrid[0:101, 0:101]
    g1 = Gaussian2D(100, 50, 50, 5, 5)
    data = g1(xx, yy)
    segm = detect_sources(data, 10.0, n_pixels=5)
    return data, segm


@pytest.fixture
def gauss_101_catalog(gauss_101_data):
    """
    A single-source SourceCatalog from a Gaussian on a 101x101 grid.

    Returns ``(data, segm, cat)``.
    """
    data, segm = gauss_101_data
    cat = SourceCatalog(data, segm)
    return data, segm, cat


@pytest.fixture
def centroid_win_data():
    """
    Two-source data on a 21x21 grid for centroid_win tests.

    Returns ``(data, segment_map, convolved_data)``.
    """
    g1 = Gaussian2D(1621, 6.29, 10.95, 1.55, 1.29, 0.296706)
    g2 = Gaussian2D(3596, 13.81, 8.29, 1.44, 1.27, 0.628319)
    m = g1 + g2
    yy, xx = np.mgrid[0:21, 0:21]
    data = m(xx, yy)
    noise = make_gaussian_noise(data.shape, mean=0, sigma=65.0, rng=123)
    data += noise

    kernel = make_2dgaussian_kernel(3.0, size=5)
    convolved_data = convolve(data, kernel)
    n_pixels = 10
    finder = SourceFinder(n_pixels=n_pixels)
    threshold = 107.9
    segment_map = finder(convolved_data, threshold)
    return data, segment_map, convolved_data


class TestSourceCatalog:
    @pytest.fixture(autouse=True)
    def setup(self):
        xcen = 51.0
        ycen = 52.7
        major_sigma = 8.0
        minor_sigma = 3.0
        theta = np.pi / 6.0
        g1 = Gaussian2D(111.0, xcen, ycen, major_sigma, minor_sigma,
                        theta=theta)
        g2 = Gaussian2D(50, 20, 80, 5.1, 4.5)
        g3 = Gaussian2D(70, 75, 18, 9.2, 4.5)
        g4 = Gaussian2D(111.0, 11.1, 12.2, major_sigma, minor_sigma,
                        theta=theta)
        g5 = Gaussian2D(81.0, 61, 42.7, major_sigma, minor_sigma, theta=theta)
        g6 = Gaussian2D(107.0, 75, 61, major_sigma, minor_sigma, theta=-theta)
        g7 = Gaussian2D(107.0, 90, 90, 4, 2, theta=-theta)

        yy, xx = np.mgrid[0:101, 0:101]
        self.data = (g1(xx, yy) + g2(xx, yy) + g3(xx, yy) + g4(xx, yy)
                     + g5(xx, yy) + g6(xx, yy) + g7(xx, yy))
        threshold = 27.0
        self.segm = detect_sources(self.data, threshold, n_pixels=5)
        self.error = make_gaussian_noise(self.data.shape, mean=0, sigma=2.0,
                                         rng=123)
        self.background = np.ones(self.data.shape) * 5.1
        self.mask = np.zeros(self.data.shape, dtype=bool)
        self.mask[0:30, 0:30] = True

        self.wcs = make_wcs(self.data.shape, position_angle=60 * u.deg)
        # Set up the WCS once, before any test threads copy it. Before
        # astropy 8.1 (astropy PR 19862), copying a WCS rewrites its
        # undefined parameters in place, which corrupts concurrent copies
        # while the parameters used by the transforms are still unset.
        self.wcs.wcs.set()
        self.cat = SourceCatalog(self.data, self.segm, error=self.error,
                                 background=self.background, mask=self.mask,
                                 wcs=self.wcs, local_bkg_width=24)
        unit = u.nJy
        self.unit = unit
        self.cat_units = SourceCatalog(self.data << unit, self.segm,
                                       error=self.error << unit,
                                       background=self.background << unit,
                                       mask=self.mask, wcs=self.wcs,
                                       local_bkg_width=24)

    @pytest.mark.parametrize('with_units', [True, False])
    def test_catalog(self, with_units):
        """
        Test catalog.
        """
        if with_units:
            cat1 = self.cat_units.copy()
            cat2 = self.cat_units.copy()
        else:
            cat1 = self.cat.copy()
            cat2 = self.cat.copy()

        props = cat1.properties

        # Add custom properties
        cat1.circular_photometry(5.0, name='circ5')
        cat1.kron_photometry((2.5, 1.4), name='kron2')
        cat1.flux_radius(0.5, name='r_hl')
        segment_snr = cat1.segment_flux / cat1.segment_flux_err
        cat1.add_property('segment_snr', segment_snr)
        props = list(props)
        props.extend(cat1.custom_properties)

        idx = 1  # no NaN values

        # Evaluate (cache) catalog properties before slice
        obj = cat1[idx]
        for prop in props:
            assert_equal(getattr(cat1, prop)[idx], getattr(obj, prop))

        # Slice catalog before evaluating catalog properties
        obj = cat2[idx]
        obj.circular_photometry(5.0, name='circ5')
        obj.kron_photometry((2.5, 1.4), name='kron2')
        obj.flux_radius(0.5, name='r_hl')
        segment_snr = obj.segment_flux / obj.segment_flux_err
        obj.add_property('segment_snr', segment_snr)
        for prop in props:
            assert_equal(getattr(obj, prop), getattr(cat1, prop)[idx])

        match = 'Both units and masked cannot be True'
        with pytest.raises(ValueError, match=match):
            cat1._prepare_cutouts(cat1._segmentation_image_cutouts, units=True,
                                  masked=True)

    @pytest.mark.parametrize('with_units', [True, False])
    def test_catalog_detection_catalog(self, with_units):
        """
        Test aperture-based properties with an input detection catalog.
        """
        error = 2.0 * self.error
        data2 = self.data + error

        if with_units:
            cat1 = self.cat_units.copy()
            cat2 = SourceCatalog(data2 << self.unit, self.segm,
                                 error=error << self.unit,
                                 background=self.background << self.unit,
                                 mask=self.mask, wcs=self.wcs,
                                 local_bkg_width=24,
                                 detection_catalog=None)
            cat3 = SourceCatalog(data2 << self.unit, self.segm,
                                 error=error << self.unit,
                                 background=self.background << self.unit,
                                 mask=self.mask, wcs=self.wcs,
                                 local_bkg_width=24,
                                 detection_catalog=cat1)
        else:
            cat1 = self.cat.copy()
            cat2 = SourceCatalog(data2, self.segm, error=error,
                                 background=self.background, mask=self.mask,
                                 wcs=self.wcs, local_bkg_width=24,
                                 detection_catalog=None)
            cat3 = SourceCatalog(data2, self.segm, error=error,
                                 background=self.background, mask=self.mask,
                                 wcs=self.wcs, local_bkg_width=24,
                                 detection_catalog=cat1)

        assert_equal(cat1.kron_radius, cat3.kron_radius)
        # Assert not equal
        match = 'Arrays are not equal'
        with pytest.raises(AssertionError, match=match):
            assert_equal(cat1.kron_radius, cat2.kron_radius)
        with pytest.raises(AssertionError, match=match):
            assert_equal(cat2.kron_flux, cat3.kron_flux)
        with pytest.raises(AssertionError, match=match):
            assert_equal(cat2.kron_flux_err, cat3.kron_flux_err)
        with pytest.raises(AssertionError, match=match):
            assert_equal(cat1.kron_flux, cat3.kron_flux)
        with pytest.raises(AssertionError, match=match):
            assert_equal(cat1.kron_flux_err, cat3.kron_flux_err)

        flux1, flux_err1 = cat1.circular_photometry(1.0)
        flux2, flux_err2 = cat2.circular_photometry(1.0)
        flux3, flux_err3 = cat3.circular_photometry(1.0)
        with pytest.raises(AssertionError, match=match):
            assert_equal(flux2, flux3)
        with pytest.raises(AssertionError, match=match):
            assert_equal(flux_err2, flux_err3)
        with pytest.raises(AssertionError, match=match):
            assert_equal(flux1, flux2)
        with pytest.raises(AssertionError, match=match):
            assert_equal(flux_err1, flux_err2)

        flux1, flux_err1 = cat1.kron_photometry((2.5, 1.4))
        flux2, flux_err2 = cat2.kron_photometry((2.5, 1.4))
        flux3, flux_err3 = cat3.kron_photometry((2.5, 1.4))
        with pytest.raises(AssertionError, match=match):
            assert_equal(flux2, flux3)
        with pytest.raises(AssertionError, match=match):
            assert_equal(flux_err2, flux_err3)
        with pytest.raises(AssertionError, match=match):
            assert_equal(flux1, flux2)
        with pytest.raises(AssertionError, match=match):
            assert_equal(flux_err1, flux_err2)

        radius1 = cat1.flux_radius(0.5)
        radius2 = cat2.flux_radius(0.5)
        radius3 = cat3.flux_radius(0.5)
        with pytest.raises(AssertionError, match=match):
            assert_equal(radius2, radius3)
        with pytest.raises(AssertionError, match=match):
            assert_equal(radius1, radius2)

        cat4 = cat3[0:1]
        assert len(cat4.kron_radius) == 1

    def test_minimal_catalog(self):
        """
        Test minimal catalog.
        """
        cat = SourceCatalog(self.data, self.segm)
        obj = cat[4]
        props = ('background_cutout', 'background_cutout_masked',
                 'error_cutout', 'error_cutout_masked')
        for prop in props:
            assert getattr(obj, prop) is None

        arr_props = ('_background_cutouts', '_error_cutouts')
        for prop in arr_props:
            assert getattr(obj, prop)[0] is None

        props = ('background_mean', 'background_sum', 'background_centroid',
                 'segment_flux_err', 'kron_flux_err')
        for prop in props:
            assert np.isnan(getattr(obj, prop))

        assert obj.local_background_aperture is None
        assert obj.local_background == 0.0

    @pytest.mark.parametrize('name', ['eccentricity', 'elongation',
                                      'ellipticity'])
    def test_dimensionless_ratio_properties(self, name):
        """
        Test that the dimensionless shape ratios are plain arrays that
        still answer the Quantity attributes with a deprecation
        warning.
        """
        cat = self.cat
        value = getattr(cat, name)
        assert isinstance(value, np.ndarray)
        assert not isinstance(value, u.Quantity)
        assert value.shape == (len(cat),)
        semimajor = cat.semimajor_axis.value
        semiminor = cat.semiminor_axis.value
        expected = {'eccentricity': np.sqrt(1 - (semiminor / semimajor)**2),
                    'elongation': semimajor / semiminor,
                    'ellipticity': 1 - semiminor / semimajor}[name]
        assert np.any(np.isfinite(value))
        assert_allclose(value, expected)

        match = f"The '{name}' property is a plain array.*'value'"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            assert_equal(value.value, np.asarray(value))
        match = f"The '{name}' property is a plain array.*'to_value'"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            assert_equal(value.to_value(), np.asarray(value))

        # Arithmetic with a Quantity does not emit the warning
        assert (cat.semimajor_axis / value).unit == u.pix

        # A scalar catalog and a sliced catalog keep the attributes
        scalar = getattr(cat[1], name)
        assert np.ndim(scalar) == 0
        assert float(scalar) == value[1]
        sliced = getattr(cat[1:3], name)
        assert_equal(np.asarray(sliced), np.asarray(value[1:3]))
        match = f"The '{name}' property is a plain array.*'value'"
        for obj in (scalar, sliced):
            with pytest.warns(PhotutilsDeprecationWarning, match=match):
                assert np.all(obj.value == np.asarray(obj))

        # The table column is a dimensionless Quantity until 4.0
        for obj in (cat, cat[1]):
            tbl = obj.to_table(columns=['label', name])
            assert isinstance(tbl[name], u.Quantity)
            assert tbl[name].unit == u.dimensionless_unscaled
            assert_equal(tbl[name].value,
                         np.atleast_1d(np.asarray(getattr(obj, name))))

    def test_dimensionless_ratio_custom_properties(self):
        """
        Test the table columns of custom properties that are derived
        from a dimensionless shape ratio.

        A float result is a dimensionless Quantity column until 4.0,
        as it was when the ratio was a Quantity. A boolean or integer
        result is a plain column that keeps its dtype.
        """
        cat = SourceCatalog(self.data, self.segm)
        ellipticity = cat.ellipticity
        cat.add_property('axis_ratio', 1 - ellipticity)
        cat.add_property('is_round', ellipticity < 0.3)
        cat.add_property('rank', np.argsort(ellipticity))
        cat.add_property('rounded', np.round(ellipticity, 2))
        tbl = cat.to_table(columns=['label', 'axis_ratio', 'is_round',
                                    'rank', 'rounded'])

        assert isinstance(tbl['axis_ratio'], u.Quantity)
        assert tbl['axis_ratio'].unit == u.dimensionless_unscaled
        assert_equal(tbl['axis_ratio'].value, 1 - np.asarray(ellipticity))

        assert not isinstance(tbl['is_round'], u.Quantity)
        assert tbl['is_round'].dtype == bool
        assert_equal(tbl['is_round'], np.asarray(ellipticity) < 0.3)

        assert not isinstance(tbl['rank'], u.Quantity)
        assert tbl['rank'].dtype.kind == 'i'
        assert_equal(tbl['rank'], np.argsort(np.asarray(ellipticity)))

        assert isinstance(tbl['rounded'], u.Quantity)
        assert tbl['rounded'].unit == u.dimensionless_unscaled
        assert_equal(tbl['rounded'].value,
                     np.round(np.asarray(ellipticity), 2))

    def test_unavailable_list_properties(self):
        """
        Test that the properties that are lists when they are available
        are lists of `None` when they are not.
        """
        cat = SourceCatalog(self.data, self.segm)
        props = ('background_cutout', 'background_cutout_masked',
                 'error_cutout', 'error_cutout_masked',
                 'local_background_aperture')
        for prop in props:
            assert isinstance(getattr(self.cat, prop), list)
            value = getattr(cat, prop)
            assert isinstance(value, list)
            assert value == [None] * len(cat)
            assert getattr(cat[1:3], prop) == [None, None]
            assert getattr(cat[[4, 0, 2]], prop) == [None, None, None]
            assert getattr(cat[2], prop) is None

    def test_slicing(self):
        """
        Test slicing.
        """
        self.cat.to_table()  # evaluate and cache several properties

        obj1 = self.cat[0]
        assert obj1.n_labels == 1
        obj1b = self.cat.select_label(1)
        assert obj1b.n_labels == 1

        obj2 = self.cat[0:1]
        assert obj2.n_labels == 1
        assert len(obj2) == 1

        obj3 = self.cat[0:3]
        obj3b = self.cat.select_labels((1, 2, 3))
        assert_equal(obj3.label, obj3b.label)
        obj4 = self.cat[[0, 1, 2]]
        assert obj3.n_labels == 3
        assert obj3b.n_labels == 3
        assert obj4.n_labels == 3
        assert len(obj3) == 3
        assert len(obj4) == 3

        obj5 = self.cat[[3, 2, 1]]
        labels = [4, 3, 2]
        obj5b = self.cat.select_labels(labels)
        assert_equal(obj5.label, obj5b.label)
        assert obj5.n_labels == 3
        assert len(obj5) == 3
        assert_equal(obj5.label, labels)

        # Test select_labels when labels are not sorted
        obj5 = self.cat[[3, 2, 1]]
        labels2 = (3, 4)
        obj5b = obj5.select_labels(labels2)
        assert_equal(obj5b.label, labels2)

        obj6 = obj5[0]
        assert obj6.label == labels[0]

        mask = self.cat.label > 3
        obj7 = self.cat[mask]
        assert obj7.n_labels == 4
        assert len(obj7) == 4

        obj1 = self.cat[0]
        match = "A scalar 'SourceCatalog' object cannot be indexed"
        with pytest.raises(TypeError, match=match):
            obj2 = obj1[0]

        match = 'is invalid'
        with pytest.raises(ValueError, match=match):
            self.cat.select_label(1000)
        with pytest.raises(ValueError, match=match):
            self.cat.select_labels([1, 2, 1000])

    @pytest.mark.parametrize('cached', ['moments', 'moments_central',
                                        'cutout_centroid', 'centroid',
                                        'covariance_eigvals',
                                        'data_cutout_masked', 'x_centroid',
                                        'semimajor_axis', 'kron_radius',
                                        'centroid_win', 'centroid_quad',
                                        'min_value_index'])
    def test_scalar_slice_after_cached_dependency(self, cached):
        """
        Test that per-source properties are computed correctly for a
        scalar catalog obtained by slicing a multisource catalog when
        only some properties were cached on the parent before slicing.

        The ``_array`` accessor is used internally by several properties
        to index along the source axis. A per-source array can be stored
        either with its leading length-1 axis intact (freshly computed
        for a scalar catalog) or with that axis removed (a multisource
        value cached on the parent and then sliced). If ``_array`` does
        not normalize both cases, moment-derived properties such as
        ``cutout_centroid`` raise an ``IndexError`` (or return wrong
        values) when a dependency was cached on the parent but the
        dependent property was not.

        This parametrizes over the dependencies that feed other
        properties through ``_array``, caches exactly one of them on
        the parent, slices to a scalar, and checks that every property
        matches the same scalar computed from scratch.
        """
        kwargs = {'error': self.error, 'background': self.background,
                  'mask': self.mask, 'wcs': self.wcs, 'local_bkg_width': 24}

        # Source index 1 has no NaN values (see ``test_catalog``), which
        # avoids NaN-vs-NaN comparison artifacts for properties such as
        # ``sky_centroid``.
        idx = 1

        # Reference scalar catalog that recomputes every property from
        # scratch (nothing cached on the parent before slicing).
        ref = SourceCatalog(self.data, self.segm, **kwargs)[idx]

        # Cache exactly one dependency on the parent, then slice.
        parent = SourceCatalog(self.data, self.segm, **kwargs)
        _ = getattr(parent, cached)
        scalar = parent[idx]

        for prop in ref.properties:
            assert_equal(getattr(scalar, prop), getattr(ref, prop))

    def test_iter(self):
        """
        Test that the catalog is iterable.
        """
        labels = [obj.label for obj in self.cat]
        assert len(labels) == len(self.cat)

    def test_table(self):
        """
        Test that the catalog can be converted to an Astropy Table.
        """
        columns = ['label', 'x_centroid', 'y_centroid']
        tbl = self.cat.to_table(columns=columns)
        assert len(tbl) == 7
        assert tbl.colnames == columns

        tbl = self.cat.to_table(columns=self.cat.default_columns)
        for col in tbl.columns:
            assert isinstance(col, str)
            assert not isinstance(col, np.str_)

        tbl = self.cat.to_table(columns='label')
        for col in tbl.columns:
            assert isinstance(col, str)
            assert not isinstance(col, np.str_)

    @pytest.mark.parametrize('columns', ['invalid',
                                         'kron_params',
                                         ['_mask', '_slices']])
    def test_invalid_column(self, columns):
        match = 'Invalid column name'
        with pytest.raises(ValueError, match=match):
            self.cat.to_table(columns=columns)

    def test_deprecated_inertia_tensor(self):
        """
        Test that the ``inertia_tensor`` attribute is deprecated and
        keeps its ``(y, x)`` order and its table column.
        """
        cat = self.cat
        match = 'deprecated in version 3.1'
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            tensor = cat.inertia_tensor
        assert 'inertia_tensor' not in cat.properties
        mu = cat.moments_central
        assert tensor.unit == u.pix**2
        assert_allclose(tensor[:, 0, 0].value, mu[:, 0, 2])
        assert_allclose(tensor[:, 1, 1].value, mu[:, 2, 0])
        assert_allclose(tensor[:, 0, 1].value, -mu[:, 1, 1])
        assert_allclose(tensor[:, 1, 0].value, -mu[:, 1, 1])

        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            tbl = cat.to_table(columns=['inertia_tensor'])
        assert_allclose(tbl['inertia_tensor'], tensor)

        # A scalar instance returns a single (2, 2) tensor
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            assert cat[0].inertia_tensor.shape == (2, 2)

    def test_deprecated_column(self):
        """
        Regression test to ensure that deprecated column names are still
        accepted by ``to_table``, not rejected by the new column-name
        validation.
        """
        match = "'xcentroid' attribute was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            tbl = self.cat.to_table(columns='xcentroid')
        assert tbl.colnames == ['x_centroid']

    def test_invalid_inputs(self):
        """
        Test invalid inputs.
        """
        segm = SegmentationImage(np.zeros(self.data.shape, dtype=int))
        match = 'segmentation_image must have at least one nonzero label'
        with pytest.raises(ValueError, match=match):
            SourceCatalog(self.data, segm)

        # Test 1D arrays
        img1d = np.arange(4)
        segm = SegmentationImage(img1d)
        match = 'data must be a 2D array'
        with pytest.raises(ValueError, match=match):
            SourceCatalog(img1d, segm)

        wrong_shape = np.ones((3, 3), dtype=int)
        match = 'segmentation_image must have the same shape as data'
        with pytest.raises(ValueError, match=match):
            SourceCatalog(wrong_shape, self.segm)

        match = 'error must have the same shape as data'
        with pytest.raises(ValueError, match=match):
            SourceCatalog(self.data, self.segm, error=wrong_shape)

        match = 'background must have the same shape as data'
        with pytest.raises(ValueError, match=match):
            SourceCatalog(self.data, self.segm, background=wrong_shape)

        match = 'background must be a 2D array'
        with pytest.raises(ValueError, match=match):
            SourceCatalog(self.data, self.segm, background=5.1)

        match = 'mask must have the same shape as data'
        with pytest.raises(ValueError, match=match):
            SourceCatalog(self.data, self.segm,
                          mask=wrong_shape.astype(bool))

        segm = SegmentationImage(wrong_shape)
        match = 'segmentation_image must have the same shape as data'
        with pytest.raises(ValueError, match=match):
            SourceCatalog(self.data, segm)

        match = 'segmentation_image must be a SegmentationImage'
        with pytest.raises(TypeError, match=match):
            SourceCatalog(self.data, wrong_shape)

        obj = SourceCatalog(self.data, self.segm)[0]
        match = "Scalar 'SourceCatalog' object has no len()"
        with pytest.raises(TypeError, match=match):
            len(obj)

        match = 'local_bkg_width must be a nonnegative integer'
        with pytest.raises(ValueError, match=match):
            SourceCatalog(self.data, self.segm, local_bkg_width=-1)
        match = 'local_bkg_width must be an integer'
        for local_bkg_width in (3.0, 3.4, True):
            with pytest.raises(TypeError, match=match):
                SourceCatalog(self.data, self.segm,
                              local_bkg_width=local_bkg_width)

        aperture_mask_method = 'invalid'
        match = "aperture_mask_method must be 'none', 'mask', or 'correct'"
        with pytest.raises(ValueError, match=match):
            SourceCatalog(self.data, self.segm,
                          aperture_mask_method=aperture_mask_method)

        kron_params = (0.0, 1.0)
        match = r'kron_params\[0\] must be a finite positive number'
        with pytest.raises(ValueError, match=match):
            SourceCatalog(self.data, self.segm, kron_params=kron_params)
        kron_params = (-2.5, 0.0)
        with pytest.raises(ValueError, match=match):
            SourceCatalog(self.data, self.segm, kron_params=kron_params)

        kron_params = (2.5, 0.0)
        match = r'kron_params\[1\] must be a finite positive number'
        with pytest.raises(ValueError, match=match):
            SourceCatalog(self.data, self.segm, kron_params=kron_params)
        kron_params = (2.5, -4.0)
        with pytest.raises(ValueError, match=match):
            SourceCatalog(self.data, self.segm, kron_params=kron_params)

        kron_params = (2.5, 1.4, -2.0)
        match = r'kron_params\[2\] must be a finite nonnegative number'
        with pytest.raises(ValueError, match=match):
            SourceCatalog(self.data, self.segm, kron_params=kron_params)

    def test_invalid_units(self):
        """
        Test invalid units.
        """
        unit = u.uJy
        wrong_unit = u.km

        match = 'must all have the same units'
        with pytest.raises(ValueError, match=match):
            SourceCatalog(self.data << unit, self.segm,
                          error=self.error << wrong_unit)

        with pytest.raises(ValueError, match=match):
            SourceCatalog(self.data << unit, self.segm,
                          background=self.background << wrong_unit)

        # All array inputs must have the same unit
        with pytest.raises(ValueError, match=match):
            SourceCatalog(self.data << unit, self.segm, error=self.error)

        with pytest.raises(ValueError, match=match):
            SourceCatalog(self.data, self.segm,
                          background=self.background << unit)

    def test_wcs(self):
        """
        Test wcs.
        """
        mywcs = make_wcs(self.data.shape, position_angle=60 * u.deg)
        cat = SourceCatalog(self.data, self.segm, wcs=mywcs)
        obj = cat[0]
        assert obj.sky_centroid is not None
        assert obj.sky_centroid_icrs is not None
        assert obj.sky_centroid_win is not None
        assert obj.sky_bbox_ll is not None
        assert obj.sky_bbox_ul is not None
        assert obj.sky_bbox_lr is not None
        assert obj.sky_bbox_ur is not None

    @pytest.mark.skipif(not HAS_GWCS, reason='gwcs is required')
    def test_gwcs(self):
        """
        Test gwcs.
        """
        mywcs = make_gwcs(self.data.shape, position_angle=60 * u.deg)
        cat = SourceCatalog(self.data, self.segm, wcs=mywcs)
        obj = cat[1]
        assert obj.sky_centroid is not None
        assert obj.sky_centroid_icrs is not None
        assert obj.sky_centroid_win is not None
        assert obj.sky_bbox_ll is not None
        assert obj.sky_bbox_ul is not None
        assert obj.sky_bbox_lr is not None
        assert obj.sky_bbox_ur is not None

    @pytest.mark.parametrize(('bad_wcs', 'error', 'match'),
                             INVALID_WCS_PARAMS, indirect=['bad_wcs'])
    def test_invalid_wcs(self, bad_wcs, error, match):
        """
        Test that an invalid WCS is deprecated and ignored.
        """
        expected = SourceCatalog(self.data, self.segm).x_centroid
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            cat = SourceCatalog(self.data, self.segm, wcs=bad_wcs)
        assert record[0].filename == __file__
        message = str(record[0].message)
        assert (f'deprecated in version 3.2 and will raise a '
                f'{error.__name__} in version 4.0') in message
        assert_allclose(cat.x_centroid, expected)
        assert cat.wcs is None
        assert set(cat.sky_centroid) == {None}

    def test_nowcs(self):
        """
        Test nowcs.
        """
        cat = SourceCatalog(self.data, self.segm, wcs=None)
        obj = cat[2]
        assert obj.sky_centroid is None
        assert obj.sky_centroid_icrs is None
        assert obj.sky_centroid_win is None
        assert obj.sky_bbox_ll is None
        assert obj.sky_bbox_ul is None
        assert obj.sky_bbox_lr is None
        assert obj.sky_bbox_ur is None

    def test_to_table(self):
        """
        Test to table.
        """
        cat = SourceCatalog(self.data, self.segm)
        assert len(cat) == 7
        tbl = cat.to_table()
        assert isinstance(tbl, QTable)
        assert len(tbl) == 7
        obj = cat[0]
        assert obj.n_labels == 1
        tbl = obj.to_table()
        assert len(tbl) == 1

    def test_masks(self):
        """
        Test masks, including automatic masking of all nonfinite (e.g.,
        NaN, inf) values in the data array.
        """
        data = np.copy(self.data)
        error = np.copy(self.error)
        background = np.copy(self.background)
        data[:, 55] = np.nan
        data[16, :] = np.inf
        error[:, 55] = np.nan
        error[16, :] = np.inf
        background[:, 55] = np.nan
        background[16, :] = np.inf

        cat = SourceCatalog(data, self.segm, error=error,
                            background=background, mask=self.mask)

        props = ('x_centroid', 'y_centroid', 'area', 'orientation',
                 'segment_flux', 'segment_flux_err', 'kron_flux',
                 'kron_flux_err', 'background_mean')
        obj = cat[0]
        for prop in props:
            assert np.isnan(getattr(obj, prop))
        objs = cat[1:]
        for prop in props:
            assert np.all(np.isfinite(getattr(objs, prop)))

        # Test that mask=None is the same as mask=np.ma.nomask
        cat1 = SourceCatalog(data, self.segm, mask=None)
        cat2 = SourceCatalog(data, self.segm, mask=np.ma.nomask)
        assert cat1[0].x_centroid == cat2[0].x_centroid

    @pytest.mark.parametrize('masked_cls', [np.ma.MaskedArray, Masked])
    def test_masked_array(self, masked_cls):
        """
        Test that the masks of masked array data and convolved_data
        inputs are used and combined with the input mask.
        """
        columns = ('x_centroid', 'y_centroid', 'area', 'segment_flux',
                   'segment_flux_err', 'kron_flux', 'fwhm')
        mask2 = np.zeros(self.data.shape, dtype=bool)
        mask2[45:55, 45:60] = True
        data_ma = masked_cls(self.data, mask=self.mask)

        tbl0 = SourceCatalog(self.data, self.segm, error=self.error,
                             mask=self.mask).to_table(columns=columns)
        tbl1 = SourceCatalog(data_ma, self.segm,
                             error=self.error).to_table(columns=columns)
        tbl_nomask = SourceCatalog(self.data, self.segm,
                                   error=self.error).to_table(columns=columns)
        assert not np.allclose(tbl1['segment_flux'],
                               tbl_nomask['segment_flux'], equal_nan=True)
        for col in columns:
            assert_allclose(tbl1[col], tbl0[col], equal_nan=True)

        tbl0 = SourceCatalog(self.data, self.segm, error=self.error,
                             mask=self.mask | mask2).to_table(columns=columns)
        tbl1 = SourceCatalog(data_ma, self.segm, error=self.error,
                             mask=mask2).to_table(columns=columns)
        tbl2 = SourceCatalog(self.data, self.segm, convolved_data=data_ma,
                             error=self.error, mask=mask2)
        tbl2 = tbl2.to_table(columns=columns)
        for col in columns:
            assert_allclose(tbl1[col], tbl0[col], equal_nan=True)
            assert_allclose(tbl2[col], tbl0[col], equal_nan=True)

    def test_repr_str(self):
        """
        Test repr str.
        """
        cat = SourceCatalog(self.data, self.segm)
        assert repr(cat) == '<SourceCatalog(n_labels=7)>'
        expected = ('<photutils.segmentation.SourceCatalog>\n'
                    'n_labels: 7\n'
                    'labels: [1 2 3 4 5 6 7]')
        assert str(cat) == expected

        assert repr(cat[0]) == '<SourceCatalog(n_labels=1)>'
        expected = ('<photutils.segmentation.SourceCatalog>\n'
                    'n_labels: 1\n'
                    'labels: [1]')
        assert str(cat[0]) == expected

    def test_detection_catalog(self):
        """
        Test detection catalog.
        """
        data2 = self.data - 5
        cat1 = SourceCatalog(data2, self.segm)
        cat2 = SourceCatalog(data2, self.segm, detection_catalog=self.cat)
        assert len(cat2.kron_aperture) == len(cat2)
        assert not np.array_equal(cat1.kron_radius, cat2.kron_radius)
        assert not np.array_equal(cat1.kron_flux, cat2.kron_flux)
        assert_allclose(cat2.kron_radius, self.cat.kron_radius)
        assert not np.array_equal(cat2.kron_flux, self.cat.kron_flux)

        with pytest.raises(TypeError):
            SourceCatalog(data2, self.segm, detection_catalog=np.arange(4))

        segm = self.segm.copy()
        segm.remove_labels((6, 7))
        cat = SourceCatalog(self.data, segm)

        match = ('detection_catalog must have same'
                 ' segmentation_image as the input')
        with pytest.raises(ValueError, match=match):
            SourceCatalog(self.data, self.segm, detection_catalog=cat)

    def test_moments_completely_masked(self):
        """
        Test that the raw and central moments of a completely masked
        source are NaN, like its other measurements.
        """
        label = self.segm.labels[1]
        mask = self.segm.data == label
        cat = SourceCatalog(self.data, self.segm, error=self.error,
                            mask=mask)
        assert cat.flags[1] & SEGMENTATION_FLAGS.ALL_MASKED
        others = np.arange(len(cat)) != 1
        for name in ('moments', 'moments_central'):
            value = getattr(cat, name)
            assert value.shape == (len(cat), 4, 4)
            assert np.all(np.isnan(value[1]))
            assert np.all(np.isfinite(value[others]))
            scalar = getattr(cat[1], name)
            assert scalar.shape == (4, 4)
            assert np.all(np.isnan(scalar))

        # The properties derived from the moments are unchanged
        assert np.all(np.isnan(cat.centroid[1]))
        assert np.all(np.isnan(cat.centroid_err[1]))
        assert np.all(np.isnan(cat.covariance[1]))
        assert np.all(np.isfinite(cat.centroid[others]))
        assert np.all(np.isfinite(cat.centroid_err[others]))
        flags = cat[1].decode_flags()[label]
        assert 'all_masked' in flags
        assert 'undefined_shape' in flags

    def test_moments_nonfinite_data_finite_convolved_data(self):
        """
        Test that the moments of a source whose data are all nonfinite
        are NaN, also where its convolved data are finite.

        The moments are summed over the convolved data, which are
        finite where a convolution interpolated over the nonfinite
        data.
        """
        data = self.data.copy()
        data[self.segm.data == self.segm.labels[1]] = np.nan
        cat = SourceCatalog(data, self.segm, convolved_data=self.data)
        assert cat.flags[1] & SEGMENTATION_FLAGS.ALL_MASKED
        others = np.arange(len(cat)) != 1
        for name in ('moments', 'moments_central', 'centroid'):
            value = getattr(cat, name)
            assert np.all(np.isnan(value[1]))
            assert np.all(np.isfinite(value[others]))

    def test_segment_flux_area(self):
        """
        Test that segment_flux_area is the area of the unmasked pixels
        that are summed in segment_flux.
        """
        labels = self.segm.labels
        mask = self.segm.data == labels[1]
        ys, xs = np.nonzero(self.segm.data == labels[2])
        mask[ys[::2], xs[::2]] = True
        data = self.data.copy()
        ys, xs = np.nonzero(self.segm.data == labels[3])
        data[ys[0], xs[0]] = np.nan
        cat = SourceCatalog(data, self.segm, mask=mask)

        area = cat.segment_flux_area
        assert isinstance(area, u.Quantity)
        assert area.unit == u.pix**2
        assert area.shape == (len(cat),)
        expected = np.array([
            np.count_nonzero((self.segm.data == label) & ~mask
                             & np.isfinite(data))
            for label in labels], dtype=float)
        expected[1] = np.nan
        assert_equal(area.value, expected)
        assert cat.flags[1] & SEGMENTATION_FLAGS.ALL_MASKED
        assert np.isnan(cat.segment_flux[1])
        assert area[2] < cat.segment_area[2]
        assert area[3] == cat.segment_area[3] - 1 * u.pix**2

        # Without a detection catalog it is the same as area
        assert_equal(area, cat.area)

        # The mean surface brightness over the unmasked pixels
        mean = cat.segment_flux / area
        assert mean.unit == u.pix**-2
        index = np.nonzero((self.segm.data == labels[2]) & ~mask)
        assert_allclose(mean[2].value, data[index].mean())

        assert_equal(cat[2].segment_flux_area, area[2])
        assert_equal(cat[1:4].segment_flux_area, area[1:4])
        assert 'segment_flux_area' in cat.properties
        tbl = cat.to_table(columns=['label', 'segment_flux_area'])
        assert tbl['segment_flux_area'].unit == u.pix**2
        assert 'segment_flux_area' not in cat.to_table().colnames

    def test_segment_flux_area_detection_catalog(self):
        """
        Test that segment_flux_area uses the mask of the catalog when
        a detection catalog is input, unlike area.
        """
        labels = self.segm.labels
        detcat = SourceCatalog(self.data, self.segm)
        mask = self.segm.data == labels[1]
        ys, xs = np.nonzero(self.segm.data == labels[2])
        mask[ys[::2], xs[::2]] = True
        cat = SourceCatalog(2 * self.data, self.segm, mask=mask,
                            detection_catalog=detcat)
        own = SourceCatalog(2 * self.data, self.segm, mask=mask)

        assert_equal(cat.segment_flux_area, own.segment_flux_area)
        assert_equal(cat.area, detcat.area)
        assert np.isnan(cat.segment_flux_area[1])
        assert cat.segment_flux_area[2] < cat.area[2]

        # The mean surface brightness uses the pixels that were summed
        mean = cat.segment_flux / cat.segment_flux_area
        index = np.nonzero((self.segm.data == labels[2]) & ~mask)
        assert_allclose(mean[2].value, 2 * self.data[index].mean())
        biased = cat.segment_flux / cat.area
        assert biased[2] < 0.6 * mean[2]

    def test_detection_catalog_gini(self):
        """
        Test that gini is measured on the data and mask of the catalog
        when a detection catalog is input.

        The Gini coefficient describes the distribution of the pixel
        values, so it is not a property of the detection image.
        """
        detcat = SourceCatalog(self.data, self.segm)
        data2 = self.data**2
        labels = self.segm.labels
        mask = self.segm.data == labels[1]
        ys, xs = np.nonzero(self.segm.data == labels[2])
        mask[ys[::2], xs[::2]] = True
        cat = SourceCatalog(data2, self.segm, mask=mask,
                            detection_catalog=detcat)
        own = SourceCatalog(data2, self.segm, mask=mask)

        assert_equal(cat.gini, own.gini)
        assert np.isnan(cat.gini[1])
        finite = np.isfinite(cat.gini)
        assert np.count_nonzero(finite) == len(cat) - 1
        assert np.all(cat.gini[finite] != detcat.gini[finite])
        assert_equal(cat[2].gini, own.gini[2])

    def test_detection_catalog_segment_flux_localbkg(self):
        """
        Test that the segment_flux local-background subtraction uses
        the measurement catalog's unmasked pixel count when a detection
        catalog with a different mask is input.

        Regression test for a bug where the local background was
        multiplied by the detection catalog's "area" property, which
        counts pixels that are masked (and thus not summed) in the
        measurement catalog.
        """
        yy, xx = np.mgrid[0:101, 0:101]
        g1 = Gaussian2D(100, 50, 50, 5, 5)
        data = g1(xx, yy)
        segm = detect_sources(data, 10.0, n_pixels=5)
        mask = np.zeros(data.shape, dtype=bool)
        mask[48:52, 48:52] = True

        det_cat = SourceCatalog(data, segm, local_bkg_width=4)
        meas_cat = SourceCatalog(data + 3.0, segm, mask=mask,
                                 local_bkg_width=4,
                                 detection_catalog=det_cat)

        # The detection-catalog area includes the masked pixels
        values = meas_cat._data_values.values[0]
        n_pixels = len(values)
        assert meas_cat.area.value[0] > n_pixels

        localbkg = meas_cat._local_background[0]
        expected = np.sum(values) - n_pixels * localbkg
        assert_allclose(meas_cat.segment_flux[0], expected)

    def test_kron_minradius(self):
        """
        Test kron minradius.
        """
        kron_params = (2.5, 2.5)
        cat = SourceCatalog(self.data, self.segm, mask=self.mask,
                            aperture_mask_method='none',
                            kron_params=kron_params)
        assert cat.kron_aperture[0] is None
        assert np.isnan(cat.kron_radius[0])
        kronrad = cat.kron_radius.value
        kronrad = kronrad[~np.isnan(kronrad)]
        assert np.min(kronrad) == kron_params[1]
        assert isinstance(cat.kron_aperture[2], EllipticalAperture)
        assert isinstance(cat.kron_aperture[4], EllipticalAperture)
        assert isinstance(cat.kron_params, tuple)

    def test_kron_masking(self):
        """
        Test kron masking.
        """
        aperture_mask_method = 'none'
        cat1 = SourceCatalog(self.data, self.segm,
                             aperture_mask_method=aperture_mask_method)
        aperture_mask_method = 'mask'
        cat2 = SourceCatalog(self.data, self.segm,
                             aperture_mask_method=aperture_mask_method)
        aperture_mask_method = 'correct'
        cat3 = SourceCatalog(self.data, self.segm,
                             aperture_mask_method=aperture_mask_method)
        idx = 2  # source with close neighbors
        assert cat1[idx].kron_flux > cat2[idx].kron_flux
        assert cat3[idx].kron_flux > cat2[idx].kron_flux
        assert cat1[idx].kron_flux > cat3[idx].kron_flux

    def test_kron_negative(self):
        """
        Test kron negative.
        """
        cat = SourceCatalog(self.data - 10, self.segm)
        assert_allclose(cat.kron_radius.value, cat.kron_params[1])

    def test_kron_radius_measured_negative(self):
        """
        Test that the measured Kron radius is NaN when the Kron sums
        are not positive, while the minimum Kron radius is applied.
        """
        cat = SourceCatalog(self.data - 10, self.segm)
        assert np.all(np.isnan(cat.kron_radius_measured))
        assert_equal(cat.kron_radius.value, cat.kron_params[1])

    def test_kron_radius_measured_detection_catalog(self):
        """
        Test that the measured Kron radius comes from the detection
        catalog.
        """
        cat = SourceCatalog(self.data * 2.0 + 1.0, self.segm,
                            detection_catalog=self.cat)
        assert_equal(cat.kron_radius_measured,
                     self.cat.kron_radius_measured)

    def test_kron_radius_measured_scalar(self):
        """
        Test the measured Kron radius of a scalar catalog.
        """
        obj = self.cat[1]
        assert obj.kron_radius_measured.isscalar
        assert obj.kron_radius_measured == self.cat.kron_radius_measured[1]

    def test_kron_photometry(self):
        """
        Test kron photometry.
        """
        cat = self.cat.copy()
        flux0, flux_err0 = cat.kron_photometry((2.5, 1.4))
        assert_allclose(flux0, cat.kron_flux)
        assert_allclose(flux_err0, cat.kron_flux_err)

        flux1, flux_err1 = cat.kron_photometry((1.0, 1.4), name='kron1')
        flux2, flux_err2 = cat.kron_photometry((2.0, 1.4), name='kron2')
        assert_allclose(flux1, cat.kron1_flux)
        assert_allclose(flux_err1, cat.kron1_flux_err)
        assert_allclose(flux2, cat.kron2_flux)
        assert_allclose(flux_err2, cat.kron2_flux_err)

        assert np.all((flux2 > flux1) | (np.isnan(flux2) & np.isnan(flux1)))
        assert np.all((flux_err2 > flux_err1)
                      | (np.isnan(flux_err2) & np.isnan(flux_err1)))

        # Test different min Kron radius
        flux3, flux_err3 = cat.kron_photometry((2.5, 2.5))
        assert np.all((flux3 > flux0) | (np.isnan(flux3) & np.isnan(flux0)))
        assert np.all((flux_err3 > flux_err0)
                      | (np.isnan(flux_err3) & np.isnan(flux_err0)))

        obj = cat[1]
        flux1, flux_err1 = obj.kron_photometry((1.0, 1.4), name='kron0')
        assert np.isscalar(flux1)
        assert np.isscalar(flux_err1)
        assert_allclose(flux1, obj.kron0_flux)
        assert_allclose(flux_err1, obj.kron0_flux_err)

        cat = SourceCatalog(self.data, self.segm)
        _, flux_err = cat.kron_photometry((2.0, 1.4))
        assert np.all(np.isnan(flux_err))

        match = 'kron_params must be 1D'
        with pytest.raises(ValueError, match=match):
            cat.kron_photometry(2.5)

        match = r'kron_params\[0\] must be a finite positive number'
        with pytest.raises(ValueError, match=match):
            cat.kron_photometry((0.0, 1.4))

        match = r'kron_params\[1\] must be a finite positive number'
        with pytest.raises(ValueError, match=match):
            cat.kron_photometry((2.5, 0.0))
        with pytest.raises(ValueError, match=match):
            cat.kron_photometry((2.5, 0.0, 1.5))

    def test_circular_photometry(self):
        """
        Test circular photometry.
        """
        cat = self.cat.copy()
        flux1, flux_err1 = cat.circular_photometry(1.0, name='circ1')
        flux2, flux_err2 = cat.circular_photometry(5.0, name='circ5')
        assert_allclose(flux1, cat.circ1_flux)
        assert_allclose(flux_err1, cat.circ1_flux_err)
        assert_allclose(flux2, cat.circ5_flux)
        assert_allclose(flux_err2, cat.circ5_flux_err)

        assert np.all((flux2 > flux1) | (np.isnan(flux2) & np.isnan(flux1)))
        assert np.all((flux_err2 > flux_err1)
                      | (np.isnan(flux_err2) & np.isnan(flux_err1)))

        obj = cat[1]
        assert obj.isscalar
        flux1, flux_err1 = obj.circular_photometry(1.0, name='circ0')
        assert np.isscalar(flux1)
        assert np.isscalar(flux_err1)
        assert_allclose(flux1, obj.circ0_flux)
        assert_allclose(flux_err1, obj.circ0_flux_err)

        cat = SourceCatalog(self.data, self.segm)
        _, flux_err = cat.circular_photometry(1.0)
        assert np.all(np.isnan(flux_err))

        # With "center" mode, tiny apertures that do not overlap any
        # center should return NaN
        cat2 = cat.copy()
        cat2._set_semode()  # sets "center" mode
        flux1, flux_err1 = cat2.circular_photometry(0.1)
        assert np.all(np.isnan(flux1[2:4]))
        assert np.all(np.isnan(flux_err1[2:4]))

        match = 'radius must be a finite positive number'
        for radius in (0.0, -1.0, np.nan, np.inf):
            with pytest.raises(ValueError, match=match):
                cat.circular_photometry(radius)
        match = 'radius must be a real number'
        with pytest.raises(TypeError, match=match):
            cat.circular_photometry(radius=True)
        match = 'radius must be > 0'
        with pytest.raises(ValueError, match=match):
            cat.make_circular_apertures(0.0)
        with pytest.raises(ValueError, match=match):
            cat.make_circular_apertures(-1.0)

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_plots(self):
        """
        Test plots.
        """
        # matplotlib is an optional dependency
        from matplotlib.patches import Patch

        patches = self.cat.plot_circular_apertures(5.0)
        assert isinstance(patches, list)
        for patch_ in patches:
            assert isinstance(patch_, Patch)

        patches = self.cat.plot_kron_apertures()
        assert isinstance(patches, list)
        for patch_ in patches:
            assert isinstance(patch_, Patch)

        patches2 = self.cat.plot_kron_apertures(kron_params=(2.0, 1.2))
        assert isinstance(patches2, list)
        for patch_ in patches2:
            assert isinstance(patch_, Patch)

        # Test scalar
        obj = self.cat[1]
        patch1 = obj.plot_kron_apertures()
        assert isinstance(patch1, Patch)
        patch2 = obj.plot_kron_apertures(kron_params=(2.0, 1.2))
        assert isinstance(patch2, Patch)

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_plot_origin(self):
        """
        Test that the plot methods shift the apertures by -origin.
        """
        origin = (10.5, -3.0)
        cat = self.cat[1]
        patch = cat.plot_circular_apertures(5.0)
        patch_shifted = cat.plot_circular_apertures(5.0, origin=origin)
        assert_allclose(patch_shifted.center,
                        np.array(patch.center) - origin)

        patch = cat.plot_kron_apertures()
        patch_shifted = cat.plot_kron_apertures(origin=origin)
        assert_allclose(patch_shifted.center,
                        np.array(patch.center) - origin)

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    @pytest.mark.parametrize('method', ['plot_circular_apertures',
                                        'plot_kron_apertures',
                                        'plot_adaptive_apertures'])
    def test_plot_returns_drawn_patches(self, method):
        """
        Test that the plot methods return the patches drawn on the axes.
        """
        # matplotlib is an optional dependency
        from matplotlib import pyplot as plt

        _, ax = plt.subplots()
        args = (5.0,) if method == 'plot_circular_apertures' else ()
        patches = getattr(self.cat, method)(*args, ax=ax)
        assert len(patches) > 0
        assert len(patches) == len(ax.patches)
        for patch_ in patches:
            assert patch_.axes is ax

    @pytest.mark.parametrize('method', ['plot_circular_apertures',
                                        'plot_kron_apertures',
                                        'plot_adaptive_apertures'])
    def test_plot_invalid_origin(self, method):
        """
        Test that the plot methods raise an error for an invalid origin.
        """
        func = getattr(self.cat, method)
        args = (5.0,) if method == 'plot_circular_apertures' else ()
        match = 'origin must contain exactly two values'
        with pytest.raises(ValueError, match=match):
            func(*args, origin=(1, 2, 3))
        match = 'origin must contain real numbers'
        with pytest.raises(TypeError, match=match):
            func(*args, origin=(1, 2) * u.pix)

    def test_flux_radius_cache(self):
        """
        Test that flux_radius caches results and reuses them on repeated
        calls with the same flux_radius value.
        """
        cat = SourceCatalog(self.data, self.segm)

        # Cache must start empty
        assert cat._flux_radius_cache == {}

        # First call computes and stores in cache
        r1 = cat.flux_radius(0.5)
        assert 0.5 in cat._flux_radius_cache
        assert r1 is cat._flux_radius_cache[0.5]

        # Second call returns the identical cached object
        r2 = cat.flux_radius(0.5)
        assert r2 is r1

        # Different flux_radius values are cached independently
        r3 = cat.flux_radius(0.3)
        assert 0.3 in cat._flux_radius_cache
        assert np.all(r1.value >= r3.value)

        # Test "name"= still works on a cache hit and stores the
        # attribute
        cat2 = SourceCatalog(self.data, self.segm)
        cat2.flux_radius(0.5)  # populate cache
        cat2.flux_radius(0.5, name='r_hl')  # cache hit with name
        assert hasattr(cat2, 'r_hl')
        assert_allclose(cat2.r_hl, cat2._flux_radius_cache[0.5])

    def test_flux_radius_cache_getitem(self):
        """
        Test that sliced SourceCatalog objects preserve the flux_radius
        cache and produce correct results.
        """
        cat = SourceCatalog(self.data, self.segm)

        # Sliced object without a populated parent cache has an empty
        # cache
        obj = cat[1]
        assert obj._flux_radius_cache == {}

        # Populate the parent cache with two flux_radius values
        r_parent_05 = cat.flux_radius(0.5)
        r_parent_03 = cat.flux_radius(0.3)
        assert 0.5 in cat._flux_radius_cache
        assert 0.3 in cat._flux_radius_cache

        # Scalar slice preserves the cache, with the cached values kept
        # as length-1 arrays (the same shape a scalar catalog stores
        # when it computes flux_radius itself).
        obj = cat[1]
        assert 0.5 in obj._flux_radius_cache
        assert 0.3 in obj._flux_radius_cache
        assert obj._flux_radius_cache[0.5].shape == (1,)
        r_sliced = obj.flux_radius(0.5)
        assert r_sliced.isscalar
        assert_allclose(r_sliced.value, r_parent_05[1].value)
        obj.flux_radius(0.5, name='r_hl')
        assert obj.r_hl.isscalar
        assert_allclose(obj.r_hl.value, r_parent_05[1].value)
        r_sliced_03 = obj.flux_radius(0.3)
        assert_allclose(r_sliced_03.value, r_parent_03[1].value)

        # Range slice preserves the cache
        sub = cat[1:3]
        assert 0.5 in sub._flux_radius_cache
        assert 0.3 in sub._flux_radius_cache
        r_sub = sub.flux_radius(0.5)
        assert_allclose(r_sub.value, r_parent_05[1:3].value)

        # Fancy index slice preserves the cache
        sub2 = cat[[0, 2]]
        assert 0.5 in sub2._flux_radius_cache
        r_sub2 = sub2.flux_radius(0.5)
        assert_allclose(r_sub2.value, r_parent_05[[0, 2]].value)

        # Boolean mask slice preserves the cache
        mask = np.array([True, False, True, False, True, False, True])
        sub3 = cat[mask]
        assert 0.5 in sub3._flux_radius_cache
        r_sub3 = sub3.flux_radius(0.5)
        assert_allclose(r_sub3.value, r_parent_05[mask].value)

        # Modifying the parent cache does not affect the sliced cache
        cat.flux_radius(0.7)
        assert 0.7 not in obj._flux_radius_cache

    def test_flux_radius(self):
        """
        Test flux_radius.
        """
        cat = self.cat.copy()
        radius1 = cat.flux_radius(0.1, name='flux_radius_r1')
        radius2 = cat.flux_radius(0.5, name='flux_radius_r5')
        assert_allclose(radius1, cat.flux_radius_r1)
        assert_allclose(radius2, cat.flux_radius_r5)
        assert np.all((radius2 > radius1)
                      | (np.isnan(radius2) & np.isnan(radius1)))

        cat = SourceCatalog(self.data, self.segm)
        obj = cat[1]
        radius = obj.flux_radius(0.5)
        assert radius.isscalar  # Quantity radius - can't use np.isscalar
        assert_allclose(radius.value, 7.899648)

        match = r'fraction must be a number in the range \(0, 1\]'
        with pytest.raises(ValueError, match=match):
            radius = cat.flux_radius(0)
        with pytest.raises(ValueError, match=match):
            radius = cat.flux_radius(-1)

        cat = SourceCatalog(self.data - 50.0, self.segm, error=self.error,
                            background=self.background, mask=self.mask,
                            wcs=self.wcs, local_bkg_width=24)
        radius_hl = cat.flux_radius(0.5)
        assert np.isnan(radius_hl[0])

    def test_cutout_units(self):
        """
        Test cutout units.
        """
        obj = self.cat_units[0]
        quantities = (obj.data_cutout, obj.error_cutout,
                      obj.background_cutout)
        ndarray = (obj.segment_cutout, obj.segment_cutout_masked,
                   obj.data_cutout_masked, obj.error_cutout_masked,
                   obj.background_cutout_masked)
        for arr in quantities:
            assert isinstance(arr, u.Quantity)
        for arr in ndarray:
            assert not isinstance(arr, u.Quantity)

    @pytest.mark.parametrize('scalar', [True, False])
    def test_custom_properties(self, scalar):
        """
        Test custom properties.
        """
        cat = SourceCatalog(self.data, self.segm)
        if scalar:
            cat = cat[1]

        segment_snr = cat.segment_flux / cat.segment_flux_err

        match = 'cannot be set because it is a built-in attribute'
        with pytest.raises(ValueError, match=match):
            # Built-in attribute
            cat.add_property('_data', segment_snr)
        with pytest.raises(ValueError, match=match):
            # Built-in property
            cat.add_property('label', segment_snr)
        with pytest.raises(ValueError, match=match):
            # Built-in cached property
            cat.add_property('area', segment_snr)
        with pytest.raises(ValueError, match=match):
            # Built-in method, which must raise even with overwrite=True
            cat.add_property('to_table', segment_snr, overwrite=True)

        cat.add_property('segment_snr', segment_snr)

        match = 'already exists as an attribute'
        with pytest.raises(ValueError, match=match):
            # Already exists
            cat.add_property('segment_snr', segment_snr)

        cat.add_property('segment_snr', 2.0 * segment_snr,
                         overwrite=True)
        assert len(cat.custom_properties) == 1
        assert_equal(cat.segment_snr, 2.0 * segment_snr)

        match = 'is not a defined property'
        with pytest.raises(ValueError, match=match):
            cat.remove_property('invalid')

        cat.remove_property(cat.custom_properties)
        assert len(cat.custom_properties) == 0

        cat.add_property('segment_snr', segment_snr)
        cat.add_property('segment_snr2', segment_snr)
        cat.add_property('segment_snr3', segment_snr)
        assert len(cat.custom_properties) == 3

        cat.remove_properties(cat.custom_properties)
        assert len(cat.custom_properties) == 0

        cat.add_property('segment_snr', segment_snr)
        new_name = 'segment_snr0'
        cat.rename_property('segment_snr', new_name)
        assert new_name in cat.custom_properties

        # Key in custom_properties, but not a defined attribute
        cat._custom_properties.append('invalid')
        match = 'already exists in the custom_properties attribute'
        with pytest.raises(ValueError, match=match):
            cat.add_property('invalid', segment_snr)
        cat._custom_properties.remove('invalid')

        assert cat._has_len([1, 2, 3])
        assert not cat._has_len('test_string')

        cat.add_property('segment_snr4', segment_snr, overwrite=True)
        cat.add_property('segment_snr4', segment_snr, overwrite=True)

    def test_sliced_catalog_state_isolation(self):
        """
        Test that a sliced catalog does not share mutable state with its
        parent catalog.

        Regression test for a bug where ``__getitem__`` copied the
        ``_custom_properties`` list (and other mutable containers) by
        reference, so adding a custom property to a slice polluted the
        parent's ``custom_properties`` list, breaking ``add_property``
        and ``to_table`` on the parent for that name.
        """
        cat = SourceCatalog(self.data, self.segm)
        obj = cat[0]
        obj.add_property('foo', 1.0)
        assert 'foo' in obj.custom_properties
        assert 'foo' not in cat.custom_properties

        # The parent must still be able to add and use the same name
        cat.add_property('foo', np.arange(cat.n_labels))
        tbl = cat.to_table(columns='foo')
        assert_equal(tbl['foo'], np.arange(cat.n_labels))

        # Parent additions must not leak into existing slices
        cat.add_property('bar', np.arange(cat.n_labels))
        assert 'bar' not in obj.custom_properties

        # Other mutable containers must also be isolated
        obj.meta['extra'] = 1
        assert 'extra' not in cat.meta
        obj.default_columns.append('foo')
        assert 'foo' not in cat.default_columns
        obj._aperture_mask_kwargs['circ']['method'] = 'center'
        assert cat._aperture_mask_kwargs['circ']['method'] == 'exact'

    def test_custom_properties_invalid(self):
        """
        Test custom properties invalid.
        """
        cat = SourceCatalog(self.data, self.segm)
        match = 'value must have the same number of elements as the catalog'
        with pytest.raises(ValueError, match=match):
            cat.add_property('invalid', 1.0)
        with pytest.raises(ValueError, match=match):
            cat.add_property('invalid', (1.0, 2.0))

        obj = cat[1]
        with pytest.raises(ValueError, match=match):
            obj.add_property('invalid', (1.0, 2.0))

        val = np.arange(2) << u.km
        with pytest.raises(ValueError, match=match):
            obj.add_property('invalid', val)

        coord = SkyCoord([42, 43], [44, 45], unit='deg')
        with pytest.raises(ValueError, match=match):
            obj.add_property('invalid', coord)

    def test_properties(self):
        """
        Test properties.
        """
        attrs = ('label', 'labels', 'slices', 'x_centroid',
                 'segment_flux', 'kron_flux')
        for attr in attrs:
            assert attr in self.cat.properties

    def test_cached_properties_class_attribute(self):
        """
        Test that _cached_properties is a class attribute that is set
        when the class is created, including for subclasses.
        """
        class CustomCatalog(SourceCatalog):
            @cached_property
            def custom(self):
                return 1

        names = SourceCatalog._cached_properties
        cat = SourceCatalog(self.data, self.segm)
        assert cat._cached_properties is names
        assert '_cached_properties' not in cat.__dict__
        assert 'area' in names
        assert 'custom' not in names
        assert CustomCatalog._cached_properties == tuple(sorted(
            (*names, 'custom')))

    def test_copy(self):
        """
        Test copy.
        """
        cat = SourceCatalog(self.data, self.segm)
        cat2 = cat.copy()
        _ = cat.kron_flux
        assert 'kron_flux' not in cat2.__dict__
        tbl = cat2.to_table()
        assert len(tbl) == 7

    def test_deepcopy_shares_batch_cache_with_slices(self):
        """
        Test that a deep copy of a catalog and one of its slices keeps
        the full-image working-array cache shared between them.
        """
        cat = SourceCatalog(self.data, self.segm)
        _ = cat.to_table()
        sub = cat[1:3]
        assert sub._batch_arrays_cache is cat._batch_arrays_cache

        cat2, sub2 = deepcopy([cat, sub])
        assert sub2._batch_arrays_cache is cat2._batch_arrays_cache
        assert cat2._batch_arrays_cache is not cat._batch_arrays_cache
        assert (cat2._batch_arrays_cache.keys()
                == cat._batch_arrays_cache.keys())

    def test_data_dtype(self):
        """
        Test that input ``data`` with int dtype does not raise
        UFuncTypeError due to subtraction of float array from int
        array.
        """
        data = np.zeros((25, 25), dtype=np.uint16)
        data[8:16, 8:16] = 10
        segmdata = np.zeros((25, 25), dtype=int)
        segmdata[8:16, 8:16] = 1
        segm = SegmentationImage(segmdata)
        cat = SourceCatalog(data, segm, local_bkg_width=3)
        assert cat.min_value == 10
        assert cat.max_value == 10

    def test_make_circular_apertures(self):
        """
        Test make circular apertures.
        """
        radius = 10
        aper = self.cat.make_circular_apertures(radius)
        assert len(aper) == len(self.cat)
        assert isinstance(aper[1], CircularAperture)
        assert aper[1].r == radius

        obj = self.cat[1]
        aper = obj.make_circular_apertures(radius)
        assert isinstance(aper, CircularAperture)
        assert aper.r == radius

    def test_make_circular_apertures_detection_catalog_masked(self):
        """
        Test that make_circular_apertures returns the apertures of the
        detection catalog for sources that are completely masked in the
        catalog.

        The apertures are centered on the centroids of the detection
        catalog, so the mask of the catalog does not remove them. The
        circular photometry of such a source is still NaN.
        """
        radius = 5.0
        detcat = SourceCatalog(self.data, self.segm)
        mask = self.segm.data == self.segm.labels[1]
        cat = SourceCatalog(self.data, self.segm, mask=mask,
                            detection_catalog=detcat)
        assert cat.flags[1] & SEGMENTATION_FLAGS.ALL_MASKED
        assert not detcat.flags[1] & SEGMENTATION_FLAGS.ALL_MASKED

        apertures = cat.make_circular_apertures(radius)
        expected = detcat.make_circular_apertures(radius)
        assert len(apertures) == len(expected)
        for aperture, aperture_det in zip(apertures, expected, strict=True):
            assert isinstance(aperture_det, CircularAperture)
            assert isinstance(aperture, CircularAperture)
            assert_equal(aperture.positions, aperture_det.positions)
            assert aperture.r == aperture_det.r
        assert isinstance(cat[1].make_circular_apertures(radius),
                          CircularAperture)

        flux, flux_err = cat.circular_photometry(radius)
        assert np.isnan(flux[1])
        assert np.isnan(flux_err[1])
        assert np.all(np.isfinite(np.delete(flux, 1)))

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_plot_circular_apertures_detection_catalog_masked(self):
        """
        Test that plot_circular_apertures plots the apertures of
        sources that are completely masked in the catalog, but not in
        the detection catalog.
        """
        detcat = SourceCatalog(self.data, self.segm)
        mask = self.segm.data == self.segm.labels[1]
        cat = SourceCatalog(self.data, self.segm, mask=mask,
                            detection_catalog=detcat)
        patches = cat.plot_circular_apertures(5.0)
        assert len(patches) == len(cat)

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_plot_kron_apertures_detection_catalog_masked(self):
        """
        Test that plot_kron_apertures plots the apertures of sources
        that are completely masked in the catalog, but not in the
        detection catalog, also with input kron_params.
        """
        detcat = SourceCatalog(self.data, self.segm)
        mask = self.segm.data == self.segm.labels[1]
        cat = SourceCatalog(self.data, self.segm, mask=mask,
                            detection_catalog=detcat)
        for kron_params in (None, (2.0, 1.4)):
            patches = cat.plot_kron_apertures(kron_params=kron_params)
            assert len(patches) == len(cat)

    def test_detection_catalog_masked_source(self):
        """
        Test that a source that is completely masked in the detection
        catalog has no apertures, cutout, or aperture photometry,
        also where it is not masked in the catalog.
        """
        mask = self.segm.data == self.segm.labels[1]
        detcat = SourceCatalog(self.data, self.segm, mask=mask)
        cat = SourceCatalog(self.data, self.segm,
                            detection_catalog=detcat)
        assert detcat.flags[1] & SEGMENTATION_FLAGS.ALL_MASKED
        assert not cat.flags[1] & SEGMENTATION_FLAGS.ALL_MASKED

        results = (cat.make_circular_apertures(5.0),
                   cat.make_kron_apertures(),
                   cat.make_kron_apertures(kron_params=(2.0, 1.4)),
                   cat.make_cutouts((11, 11)))
        for result in results:
            assert len(result) == len(cat)
            assert result[1] is None
            assert all(item is not None
                       for item in result[:1] + result[2:])

        flux, _ = cat.circular_photometry(5.0)
        assert np.isnan(flux[1])
        assert np.all(np.isfinite(np.delete(flux, 1)))
        assert np.isnan(cat.kron_flux[1])

    def test_make_kron_apertures(self):
        """
        Test make kron apertures.
        """
        aper = self.cat.make_kron_apertures()
        assert len(aper) == len(self.cat)
        assert isinstance(aper[1], EllipticalAperture)

        aper2 = self.cat.make_kron_apertures(kron_params=(2.0, 1.4))
        assert len(aper2) == len(self.cat)

        obj = self.cat[1]
        aper = obj.make_kron_apertures()
        assert isinstance(aper, EllipticalAperture)

    def test_sky_bbox_corners(self):
        """
        Test that the sky bounding box vertices are at the outer pixel
        corners of the bounding box.
        """
        cat = self.cat
        xmin = cat.bbox_xmin - 0.5
        xmax = cat.bbox_xmax + 0.5
        ymin = cat.bbox_ymin - 0.5
        ymax = cat.bbox_ymax + 0.5
        corners = {'ll': (xmin, ymin), 'ul': (xmin, ymax),
                   'lr': (xmax, ymin), 'ur': (xmax, ymax)}
        for name, (xpos, ypos) in corners.items():
            expected = self.wcs.pixel_to_world(xpos, ypos)
            skycoord = getattr(cat, f'sky_bbox_{name}')
            assert_allclose(skycoord.separation(expected).arcsec, 0.0,
                            atol=1.0e-8)

    def test_select_labels_sliced(self):
        """
        Test that select_label and select_labels on a sliced catalog
        use the labels of the sliced catalog.
        """
        cat = self.cat[[0, 2, 4]]
        assert_equal(cat.labels, (1, 3, 5))
        assert cat.select_label(3).label == 3
        assert_equal(cat.select_labels((5, 1)).labels, (5, 1))

        # Labels 2 and 7 are in the segmentation image, but not in the
        # sliced catalog
        match = r'label \[2\] is invalid \(not in this catalog\)'
        with pytest.raises(ValueError, match=match):
            cat.select_label(2)
        match = r'labels \[2, 7\] are invalid \(not in this catalog\)'
        with pytest.raises(ValueError, match=match):
            cat.select_labels((1, 7, 2))

    def test_rename_property_invalid(self):
        """
        Test that renaming a name that is not a user-defined property
        raises an error and leaves the catalog unchanged.
        """
        cat = SourceCatalog(self.data, self.segm)
        cat.add_property('prop1', np.arange(len(cat)))
        for name in ('area', 'not_a_property'):
            match = f'{name} is not a defined property'
            with pytest.raises(ValueError, match=match):
                cat.rename_property(name, 'new_prop')
            assert cat.custom_properties == ['prop1']
            assert 'new_prop' not in cat.__dict__

    @pytest.mark.parametrize('cat_kron_params', [(2.5, 1.4, 0.0),
                                                 (2.5, 1.4)])
    def test_make_kron_apertures_min_circ_radius(self, cat_kron_params):
        """
        Test that make_kron_apertures uses the minimum circular radius
        of the input kron_params.
        """
        cat = SourceCatalog(self.data, self.segm,
                            kron_params=cat_kron_params,
                            aperture_mask_method='none')
        kron_params = (2.5, 1.4, 20.0)
        apertures = cat.make_kron_apertures(kron_params=kron_params)
        circular = np.array([isinstance(aperture, CircularAperture)
                             for aperture in apertures])
        assert 0 < np.count_nonzero(circular) < len(cat)
        for aperture in np.array(apertures, dtype=object)[circular]:
            assert aperture.r == 20.0

        # The apertures are those used by kron_photometry
        kron_flux, _ = cat.kron_photometry(kron_params)
        flux = []
        for aperture in apertures:
            aperture_mask = aperture.to_mask(method='exact')
            weights = aperture_mask.to_image(self.data.shape)
            flux.append(np.sum(weights * self.data))
        assert_allclose(kron_flux, flux)

        # The Kron apertures of the catalog, which have no minimum
        # circular radius, are unchanged
        for aperture in cat.kron_aperture:
            assert isinstance(aperture, EllipticalAperture)

    def test_make_kron_apertures_detection_catalog_masked(self):
        """
        Test that make_kron_apertures with input kron_params returns
        the apertures of the detection catalog for sources that are
        completely masked in the catalog.

        The Kron apertures are defined by the detection catalog, so
        the mask of the catalog does not remove them.
        """
        kron_params = (2.0, 1.4)
        detcat = SourceCatalog(self.data, self.segm)
        mask = self.segm.data == self.segm.labels[1]
        cat = SourceCatalog(self.data, self.segm, mask=mask,
                            detection_catalog=detcat)
        assert cat.flags[1] & SEGMENTATION_FLAGS.ALL_MASKED
        assert not detcat.flags[1] & SEGMENTATION_FLAGS.ALL_MASKED

        for params in (None, kron_params):
            apertures = cat.make_kron_apertures(kron_params=params)
            expected = detcat.make_kron_apertures(kron_params=params)
            assert len(apertures) == len(expected)
            for aperture, aperture_det in zip(apertures, expected,
                                              strict=True):
                assert isinstance(aperture_det, EllipticalAperture)
                assert isinstance(aperture, EllipticalAperture)
                assert_equal(aperture.positions, aperture_det.positions)
                assert aperture.a == aperture_det.a
                assert aperture.b == aperture_det.b
                assert aperture.theta == aperture_det.theta

    def test_make_kron_apertures_invalid(self):
        """
        Test that make_kron_apertures and plot_kron_apertures validate
        the input kron_params.
        """
        match = r'kron_params\[0\] must be a finite positive number'
        with pytest.raises(ValueError, match=match):
            self.cat.make_kron_apertures(kron_params=(-2.5, 1.4))
        with pytest.raises(ValueError, match=match):
            self.cat.plot_kron_apertures(kron_params=(-2.5, 1.4))
        match = 'kron_params must have 2 or 3 elements'
        with pytest.raises(ValueError, match=match):
            self.cat.make_kron_apertures(kron_params=(2.5,))
        with pytest.raises(ValueError, match=match):
            self.cat.plot_kron_apertures(kron_params=(2.5,))

    def test_flux_radius_detection_catalog(self):
        """
        Test that flux_radius with a detection catalog encloses the
        fraction of the Kron flux measured in the catalog data.
        """
        # The measurement image has narrower sources and a pedestal
        yy, xx = np.mgrid[0:101, 0:101]
        data2 = (Gaussian2D(300.0, 51.0, 52.7, 5.0, 2.0,
                            theta=np.pi / 6.0)(xx, yy)
                 + Gaussian2D(90.0, 20, 80, 3.0, 2.5)(xx, yy)
                 + Gaussian2D(150.0, 75, 18, 5.5, 3.0)(xx, yy)
                 + Gaussian2D(200.0, 90, 90, 2.5, 1.5,
                              theta=-np.pi / 6.0)(xx, yy) + 3.0)
        detcat = SourceCatalog(self.data, self.segm, local_bkg_width=24)
        det_radius = detcat.flux_radius(0.5).copy()
        det_centroid_win = detcat.centroid_win.copy()
        cat = SourceCatalog(data2, self.segm, local_bkg_width=10,
                            detection_catalog=detcat)

        fraction = 0.5
        radius = cat.flux_radius(fraction)
        labels = (1, 2, 6, 7)  # the sources in the measurement image
        idx = np.searchsorted(cat.labels, labels)
        assert np.all(np.isfinite(radius[idx]))
        assert np.all(np.abs(radius[idx] - det_radius[idx]) > 0.3 * u.pix)

        # The radius encloses the fraction of the Kron flux of the
        # catalog, measured in the catalog data with the catalog local
        # background at the detection catalog centroid
        for i in idx:
            flux, _ = cat.circular_photometry(radius[i].value)
            assert_allclose(flux[i], fraction * cat.kron_flux[i],
                            rtol=1.0e-5)

        # A catalog sliced before the measurement gives the same radius
        cat2 = SourceCatalog(data2, self.segm, local_bkg_width=10,
                             detection_catalog=detcat)
        assert_equal(cat2[idx[1]].flux_radius(fraction), radius[idx[1]])

        # The windowed centroid is that of the detection catalog, which
        # uses the half-light radius of the detection catalog
        assert_equal(detcat.flux_radius(0.5), det_radius)
        assert_equal(cat.centroid_win, det_centroid_win)

    def test_local_background_aperture_detection_catalog(self):
        """
        Test that local_background_aperture uses the local_bkg_width of
        the catalog instead of that of the detection catalog.
        """
        detcat = SourceCatalog(self.data, self.segm, local_bkg_width=24)
        cat = SourceCatalog(self.data, self.segm, local_bkg_width=10,
                            detection_catalog=detcat)
        for aperture, det_aperture in zip(cat.local_background_aperture,
                                          detcat.local_background_aperture,
                                          strict=True):
            assert_allclose(aperture.w_out - aperture.w_in, 20.0)
            assert_allclose(aperture.h_out - aperture.h_in, 20.0)
            assert aperture.w_in == det_aperture.w_in
            assert_allclose(det_aperture.w_out - det_aperture.w_in, 48.0)

        cat = SourceCatalog(self.data, self.segm, local_bkg_width=0,
                            detection_catalog=detcat)
        assert cat.local_background_aperture[0] is None
        assert_equal(cat.local_background, 0.0)

    def test_boolean_mask_not_copied(self):
        """
        Test that a boolean mask is used without a copy.
        """
        cat = SourceCatalog(self.data, self.segm, mask=self.mask)
        assert cat._mask is self.mask

    @pytest.mark.parametrize('dtype', [int, np.uint8, float])
    def test_non_boolean_mask(self, dtype):
        """
        Test that a nonboolean mask raises an error.
        """
        match = 'mask must be a boolean array'
        with pytest.raises(TypeError, match=match):
            SourceCatalog(self.data, self.segm, mask=self.mask.astype(dtype))

    def test_make_cutouts_detection_catalog_masked(self):
        """
        Test that make_cutouts returns the cutouts of sources that are
        completely masked in the catalog, but not in the detection
        catalog.

        The cutouts are centered on the centroids of the detection
        catalog, so the mask of the catalog does not remove them.
        """
        shape = (11, 11)
        detcat = SourceCatalog(self.data, self.segm)
        mask = self.segm.data == self.segm.labels[1]
        cat = SourceCatalog(self.data, self.segm, mask=mask,
                            detection_catalog=detcat)
        assert cat.flags[1] & SEGMENTATION_FLAGS.ALL_MASKED

        for array in (None, np.ones(self.data.shape)):
            cutouts = cat.make_cutouts(shape, array=array)
            expected = detcat.make_cutouts(shape, array=array)
            assert len(cutouts) == len(expected)
            for cutout, cutout_det in zip(cutouts, expected, strict=True):
                assert isinstance(cutout_det, CutoutImage)
                assert isinstance(cutout, CutoutImage)
                assert cutout.bbox_original == cutout_det.bbox_original
                assert_equal(cutout.data, cutout_det.data)
        assert isinstance(cat[1].make_cutouts(shape), CutoutImage)

    def test_make_cutouts(self):
        """
        Test make cutouts.
        """
        data = make_100gaussians_image()
        bkg_estimator = MedianBackground()
        bkg = Background2D(data, (50, 50), filter_size=(3, 3),
                           bkg_estimator=bkg_estimator)
        data -= bkg.background  # subtract the background
        threshold = 1.5 * bkg.background_rms
        kernel = make_2dgaussian_kernel(3.0, size=5)
        convolved_data = convolve(data, kernel)
        n_pixels = 10
        finder = SourceFinder(n_pixels=n_pixels)
        segment_map = finder(convolved_data, threshold)
        cat = SourceCatalog(data, segment_map, convolved_data=convolved_data)

        shape = (100, 100)

        match = "mode must be 'partial' or 'trim'"
        with pytest.raises(ValueError, match=match):
            cat.make_cutouts(shape, mode='strict')

        cutouts = cat.make_cutouts(shape, mode='trim')
        assert cutouts[0].data.shape != shape
        assert_equal(cutouts[0].xyorigin, np.array((0, 0)))
        assert (cutouts[0].bbox_original
                == BoundingBox(ixmin=0, ixmax=67, iymin=0, iymax=55))

        cutouts = cat.make_cutouts(shape, mode='partial')
        assert_equal(cutouts[0].xyorigin, np.array((-33, -45)))
        assert (cutouts[0].bbox_original
                == BoundingBox(ixmin=0, ixmax=67, iymin=0, iymax=55))

        assert len(cutouts) == len(cat)
        assert isinstance(cutouts[1], CutoutImage)
        for cutout in cutouts:
            assert cutout.data.shape == shape

        # Test making cutouts from an input image
        image = np.ones(data.shape)
        cutouts = cat.make_cutouts(shape, array=image, mode='partial')
        for cutout in cutouts:
            assert np.all(cutout.data[np.isfinite(cutout.data)] == 1)
            assert cutout.data.shape == shape

        match = 'array must have the same shape as data'
        with pytest.raises(ValueError, match=match):
            cat.make_cutouts(shape, array=np.ones((3, 3)), mode='partial')

        obj = cat[1]
        cut = obj.make_cutouts(shape)
        assert isinstance(cut, CutoutImage)
        assert cut.data.shape == shape

        cutouts = cat.make_cutouts(shape, mode='partial', fill_value=-100)
        assert cutouts[0].data[0, 0] == -100

        # Cutout will be None if source is completely masked
        cutouts = self.cat.make_cutouts(shape)
        assert cutouts[0] is None

    # Remove this marker once the minimum required astropy version
    # includes the fix for this race (astropy PR 20668).
    @pytest.mark.thread_unsafe(
        reason='reading ECSV is not thread-safe in astropy')
    def test_meta(self):
        """
        Test meta.
        """
        meta = self.cat.meta
        attrs = ['local_bkg_width', 'aperture_mask_method',
                 'kron_params']
        for attr in attrs:
            assert attr in meta

        deprecated_attrs = {
            'localbkg_width': 'local_bkg_width',
            'apermask_method': 'aperture_mask_method',
        }
        for old_name, new_name in deprecated_attrs.items():
            assert old_name in meta
            assert meta[old_name] == meta[new_name]

        tbl = self.cat.to_table()
        assert tbl.meta == self.cat.meta

        out = StringIO()
        tbl.write(out, format='ascii.ecsv')
        tbl2 = QTable.read(out.getvalue(), format='ascii.ecsv')
        # Check order of meta keys
        assert list(tbl2.meta.keys()) == list(tbl.meta.keys())

    def test_meta_deprecated_kwargs(self):
        """
        Test meta aliases for deprecated keyword names.
        """
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            cat = SourceCatalog(self.data, self.segm, error=self.error,
                                background=self.background, mask=self.mask,
                                wcs=self.wcs, localbkg_width=24,
                                apermask_method='mask')

        assert len(record) == 2
        messages = [str(item.message) for item in record]
        assert any('localbkg_width' in message for message in messages)
        assert any('apermask_method' in message for message in messages)
        assert cat.meta['localbkg_width'] == cat.meta['local_bkg_width']
        assert cat.meta['apermask_method'] == cat.meta['aperture_mask_method']

    def test_meta_future_column_names(self, monkeypatch):
        """
        Test meta with future_column_names enabled.
        """
        monkeypatch.setattr(photutils, 'future_column_names', True)

        with pytest.warns(PhotutilsDeprecationWarning) as record:
            cat = SourceCatalog(self.data, self.segm, error=self.error,
                                background=self.background, mask=self.mask,
                                wcs=self.wcs, localbkg_width=24,
                                apermask_method='mask')

        assert len(record) == 2
        meta = cat.meta
        attrs = ['local_bkg_width', 'aperture_mask_method', 'kron_params']
        for attr in attrs:
            assert attr in meta

        assert 'localbkg_width' not in meta
        assert 'apermask_method' not in meta

        tbl = cat.to_table()
        assert tbl.meta == meta

    def test_semode(self):
        """
        Test semode.
        """
        self.cat._set_semode()
        tbl = self.cat.to_table()
        assert len(tbl) == 7

    def test_tiny_sources(self):
        """
        Test tiny sources.
        """
        data = np.zeros((11, 11))
        data[5, 5] = 1.0
        data[8, 8] = 1.0
        segm = detect_sources(data, 0.1, 1)
        data[8, 8] = 0
        cat = SourceCatalog(data, segm)
        assert_allclose(cat[0].covariance,
                        [(1 / 12, 0), (0, 1 / 12)] * u.pix**2)
        assert_allclose(cat[1].covariance,
                        [(np.nan, np.nan), (np.nan, np.nan)] * u.pix**2)
        assert_allclose(cat.fwhm, [0.67977799, np.nan] * u.pix)


class TestSourceCatalogFlags:
    """
    Tests for the SourceCatalog flags property.
    """

    @pytest.fixture(autouse=True)
    def setup(self):
        yy, xx = np.mgrid[0:51, 0:51]
        # Interior source and edge-touching source
        interior = Gaussian2D(100, 25, 25, 3, 3)(xx, yy)
        edge = Gaussian2D(100, 2, 40, 3, 3)(xx, yy)
        self.data = interior + edge
        self.segm = detect_sources(self.data, 10, 5)
        assert self.segm.n_labels == 2

    def test_flags_zero(self):
        """
        Test that flags are zero for clean interior sources.
        """
        cat = SourceCatalog(self.data, self.segm)
        interior_idx = np.argmax(cat.bbox_xmin > 0)
        assert cat.flags[interior_idx] == 0

    def test_edge_touch(self):
        """
        Test the edge_touch flag for a source segment touching the image
        boundary.
        """
        cat = SourceCatalog(self.data, self.segm)
        edge_bits = cat.flags & SEGMENTATION_FLAGS.EDGE_TOUCH
        assert np.count_nonzero(edge_bits) == 1

    def test_masked_pixels(self):
        """
        Test the masked_pixels flag for input-masked pixels within the
        source segment.
        """
        mask = np.zeros(self.data.shape, dtype=bool)
        mask[25, 25] = True  # inside the interior source
        cat = SourceCatalog(self.data, self.segm, mask=mask)
        idx = np.argmax(cat.bbox_xmin > 0)
        assert cat.flags[idx] & SEGMENTATION_FLAGS.MASKED_PIXELS
        other = 1 - idx
        assert not (cat.flags[other]
                    & SEGMENTATION_FLAGS.MASKED_PIXELS)

    def test_non_finite_data(self):
        """
        Test the non_finite_data flag.
        """
        data = self.data.copy()
        data[25, 25] = np.nan
        cat = SourceCatalog(data, self.segm)
        idx = np.argmax(cat.bbox_xmin > 0)
        assert cat.flags[idx] & SEGMENTATION_FLAGS.NON_FINITE_DATA
        other = 1 - idx
        assert not (cat.flags[other]
                    & SEGMENTATION_FLAGS.NON_FINITE_DATA)

    def test_non_finite_error(self):
        """
        Test the non_finite_error flag.
        """
        error = np.ones(self.data.shape)
        error[25, 25] = np.inf
        cat = SourceCatalog(self.data, self.segm, error=error)
        idx = np.argmax(cat.bbox_xmin > 0)
        assert cat.flags[idx] & SEGMENTATION_FLAGS.NON_FINITE_ERROR
        other = 1 - idx
        assert not (cat.flags[other]
                    & SEGMENTATION_FLAGS.NON_FINITE_ERROR)

    def test_masked_non_finite_pixel(self):
        """
        Test that a pixel that is both input-masked and nonfinite
        sets the masked_pixels, non_finite_data, and non_finite_error
        flags together.
        """
        data = self.data.copy()
        data[25, 25] = np.nan
        error = np.ones(self.data.shape)
        error[25, 25] = np.nan
        mask = np.zeros(self.data.shape, dtype=bool)
        mask[25, 25] = True
        cat = SourceCatalog(data, self.segm, error=error, mask=mask)
        idx = np.argmax(cat.bbox_xmin > 0)
        expected = (SEGMENTATION_FLAGS.MASKED_PIXELS
                    | SEGMENTATION_FLAGS.NON_FINITE_DATA
                    | SEGMENTATION_FLAGS.NON_FINITE_ERROR)
        assert cat.flags[idx] & expected == expected
        other = 1 - idx
        assert not (cat.flags[other] & expected)

        # The flags are sliced with the catalog
        assert cat[idx].flags & expected == expected

    def test_all_masked(self):
        """
        Test the all_masked flag when every segment pixel is masked.
        """
        mask = np.zeros(self.data.shape, dtype=bool)
        mask[self.segm.data == self.segm.labels[0]] = True
        cat = SourceCatalog(self.data, self.segm, mask=mask)
        assert cat.flags[0] & SEGMENTATION_FLAGS.ALL_MASKED

    def test_undefined_shape(self):
        """
        Test the undefined_shape flag for a source with nonpositive
        net flux.
        """
        data = np.zeros((11, 11))
        data[3:8, 3:8] = -1.0
        segm_data = np.zeros((11, 11), dtype=int)
        segm_data[3:8, 3:8] = 1
        cat = SourceCatalog(data, SegmentationImage(segm_data))
        assert cat.flags[0] & SEGMENTATION_FLAGS.UNDEFINED_SHAPE

    def test_undefined_shape_not_set(self):
        """
        Test that undefined_shape is not set for a normal source.
        """
        cat = SourceCatalog(self.data, self.segm)
        assert not np.any(cat.flags
                          & SEGMENTATION_FLAGS.UNDEFINED_SHAPE)

    def test_singular_covariance(self):
        """
        Test the singular_covariance flag for a one-pixel-wide source.
        """
        data = np.zeros((11, 11))
        data[5, 2:9] = 10.0
        segm_data = np.zeros((11, 11), dtype=int)
        segm_data[5, 2:9] = 1
        cat = SourceCatalog(data, SegmentationImage(segm_data))
        assert cat.flags[0] & SEGMENTATION_FLAGS.SINGULAR_COVARIANCE

    def test_singular_covariance_elongated(self):
        """
        Test the singular_covariance flag for an elongated source that
        is unresolved along only its minor axis.

        The covariance determinant of such a source exceeds
        ``(1/12)**2``, so it is flagged only by the minor-axis variance
        test. The minor-axis variance is raised to the 1/12 single-pixel
        floor while the resolved major axis and the orientation are
        unchanged.
        """
        data = np.zeros((11, 11))
        data[4, 2:9] = 0.04
        data[5, 2:9] = 1.0
        data[6, 2:9] = 0.04
        segm_data = np.zeros((11, 11), dtype=int)
        segm_data[4:7, 2:9] = 1
        cat = SourceCatalog(data, SegmentationImage(segm_data))
        assert cat.flags[0] & SEGMENTATION_FLAGS.SINGULAR_COVARIANCE

        # The raw variances are 4 along x (seven pixels of equal flux)
        # and 0.08 / 1.08 along y, which is below 1/12.
        assert_allclose(cat.semiminor_axis.value[0], np.sqrt(1 / 12))
        assert_allclose(cat.semimajor_axis.value[0], 2.0)
        assert_allclose(cat.orientation.value[0], 0.0, atol=1e-12)
        assert_allclose(cat.covariance.value[0],
                        [[4.0, 0.0], [0.0, 1 / 12]], atol=1e-12)

    @pytest.mark.parametrize(('step', 'angle'),
                             [((1, 1), 45.0), ((3, 1), 18.434948822922),
                              ((3, 2), 33.690067525980)])
    def test_singular_covariance_tilted_line(self, step, angle):
        """
        Test a tilted line that is one pixel wide.

        Its covariance matrix has rank 1, so its determinant is zero
        apart from rounding, which can make it slightly negative. The
        shape must be regularized and not set to NaN.
        """
        step_x, step_y = step
        data = np.zeros((41, 41))
        segm_data = np.zeros(data.shape, dtype=int)
        for i in range(6):
            data[5 + i * step_y, 5 + i * step_x] = 1.0 + i
            segm_data[5 + i * step_y, 5 + i * step_x] = 1
        cat = SourceCatalog(data, SegmentationImage(segm_data))
        assert cat.flags[0] & SEGMENTATION_FLAGS.SINGULAR_COVARIANCE
        assert_allclose(cat.semiminor_axis.value[0], np.sqrt(1 / 12))
        assert cat.semimajor_axis.value[0] > 1.0
        assert_allclose(cat.orientation.value[0], angle)

    def test_singular_covariance_isotropic(self):
        """
        Test a tilted source that is unresolved along both axes.

        Both variances are raised to the 1/12 floor, so the source is
        isotropic and its orientation is exactly zero.
        """
        data = np.zeros((11, 11))
        data[5, 5] = 97.0
        data[6, 6] = 3.0
        segm_data = np.zeros(data.shape, dtype=int)
        segm_data[5, 5] = 1
        segm_data[6, 6] = 1
        cat = SourceCatalog(data, SegmentationImage(segm_data))
        assert cat.flags[0] & SEGMENTATION_FLAGS.SINGULAR_COVARIANCE
        assert_equal(cat.covariance.value[0], np.eye(2) / 12)
        assert cat.orientation.value[0] == 0.0
        assert cat.eccentricity[0] == 0.0

    def test_singular_covariance_not_set(self):
        """
        Test that singular_covariance is not set for a well-resolved
        source.
        """
        cat = SourceCatalog(self.data, self.segm)
        assert not np.any(cat.flags
                          & SEGMENTATION_FLAGS.SINGULAR_COVARIANCE)

    def test_centroid_fallbacks_fully_masked(self):
        """
        Test that a fully-masked source reports both centroid fallbacks
        (windowed centroid NaN, quadratic centroid NaN).
        """
        mask = np.zeros(self.data.shape, dtype=bool)
        mask[self.segm.data == self.segm.labels[0]] = True
        cat = SourceCatalog(self.data, self.segm, mask=mask)
        assert np.all(np.isnan(cat.centroid_quad[0]))
        assert cat.centroid_win_fallback[0]
        assert cat.centroid_quad_fallback[0]

    def test_centroid_fallbacks_fully_masked_small(self):
        """
        Test that a fully-masked source smaller than the 3x3 quadratic
        fit box reports both centroid fallbacks.
        """
        data = np.zeros((21, 21))
        data[5:7, 5:7] = 10.0
        segm_data = np.zeros((21, 21), dtype=int)
        segm_data[5:7, 5:7] = 1
        mask = segm_data.astype(bool)
        cat = SourceCatalog(data, SegmentationImage(segm_data),
                            mask=mask)
        assert cat.centroid_win_fallback
        assert cat.centroid_quad_fallback

    def test_centroid_fallbacks_not_set(self):
        """
        Test that the centroid fallbacks are not set for clean resolved
        sources, and that computing the flags does not compute the
        windowed or quadratic centroids.
        """
        cat = SourceCatalog(self.data, self.segm)
        cat.flags  # noqa: B018
        assert '_centroid_win_results' not in cat.__dict__
        assert '_centroid_quad_results' not in cat.__dict__
        assert not np.any(cat.centroid_win_fallback)
        assert not np.any(cat.centroid_quad_fallback)

    def test_centroid_quad_fallback(self):
        """
        Test that centroid_quad_fallback marks the isophotal
        substitutions, whose values are finite.
        """
        data = np.zeros((30, 30))
        segm_data = np.zeros((30, 30), dtype=int)
        # Peak on the segment edge (the isophotal centroid is
        # returned)
        data[2:7, 2:7] = 1.0 + np.arange(5)
        segm_data[2:7, 2:7] = 1
        # A saddle without a maximum (the isophotal centroid is
        # returned)
        yy, xx = np.mgrid[-2:3, -2:3]
        data[12:17, 12:17] = 10.0 + xx**2 - yy**2 + 0.1 * (xx == 0)
        segm_data[12:17, 12:17] = 2
        # A well-sampled peak (the fit is used)
        y, x = np.mgrid[0:30, 0:30]
        data += 10 * np.exp(-((x - 23.3)**2 + (y - 23.6)**2) / 4.0)
        segm_data[20:27, 20:27] = 3
        cat = SourceCatalog(data, SegmentationImage(segm_data))

        assert_equal(cat.centroid_quad_fallback, [True, True, False])
        assert np.all(np.isfinite(cat.centroid_quad))
        assert_equal(cat.centroid_quad[0], cat.centroid[0])
        assert not np.array_equal(cat.centroid_quad[0], [6.0, 2.0])
        assert_allclose(cat.centroid_quad[2], [23.3, 23.6], atol=0.05)

    def test_kron_partial_overlap(self):
        """
        Test the kron_partial_overlap flag when the Kron aperture
        extends beyond the image while the segment does not.
        """
        yy, xx = np.mgrid[0:41, 0:41]
        data = Gaussian2D(100, 6, 20, 3, 3)(xx, yy)
        segm = detect_sources(data, 25, 5)  # compact segment
        cat = SourceCatalog(data, segm)
        assert not (cat.flags[0] & SEGMENTATION_FLAGS.EDGE_TOUCH)
        assert (cat.flags[0]
                & SEGMENTATION_FLAGS.KRON_PARTIAL_OVERLAP)

    def test_kron_partial_overlap_not_set(self):
        """
        Test that kron_partial_overlap is not set for a source whose
        Kron aperture is completely inside the image.
        """
        cat = SourceCatalog(self.data, self.segm)
        idx = np.argmax(cat.bbox_xmin > 0)
        assert not (cat.flags[idx]
                    & SEGMENTATION_FLAGS.KRON_PARTIAL_OVERLAP)

    @staticmethod
    def _make_deblended_pair():
        """
        Make the data and deblended segmentation image for a pair of
        overlapping sources.
        """
        yy, xx = np.mgrid[0:61, 0:61]
        data = (Gaussian2D(100, 25, 30, 4, 4)(xx, yy)
                + Gaussian2D(100, 38, 30, 4, 4)(xx, yy))
        segm = detect_sources(data, 10, 5)
        return data, deblend_sources(data, segm, 5)

    def test_kron_neighbor_pixels(self):
        """
        Test the kron_neighbor_pixels flag when a neighbor segment falls
        within the Kron aperture.
        """
        data, segm = self._make_deblended_pair()
        cat = SourceCatalog(data, segm, aperture_mask_method='correct')
        assert np.all(cat.flags
                      & SEGMENTATION_FLAGS.KRON_NEIGHBOR_PIXELS)

    def test_kron_uncorrected_pixels(self):
        """
        Test the kron_uncorrected_pixels flag for neighbor pixels within
        the Kron aperture that could not be replaced by a mirrored
        value.
        """
        data, segm = self._make_deblended_pair()
        cat = SourceCatalog(data, segm, aperture_mask_method='correct')
        assert np.all(cat.flags
                      & SEGMENTATION_FLAGS.KRON_UNCORRECTED_PIXELS)

        # Neighboring sources are neither masked nor corrected
        cat2 = SourceCatalog(data, segm, aperture_mask_method='none')
        bits = (SEGMENTATION_FLAGS.KRON_NEIGHBOR_PIXELS
                | SEGMENTATION_FLAGS.KRON_UNCORRECTED_PIXELS)
        assert not np.any(cat2.flags & bits)

        # Neighboring sources are masked, not corrected, so no pixels
        # are left uncorrected
        cat3 = SourceCatalog(data, segm, aperture_mask_method='mask')
        assert np.all(cat3.flags
                      & SEGMENTATION_FLAGS.KRON_NEIGHBOR_PIXELS)
        assert not np.any(cat3.flags
                          & SEGMENTATION_FLAGS.KRON_UNCORRECTED_PIXELS)

    def test_kron_neighbor_pixels_not_set(self):
        """
        Test that kron_neighbor_pixels is not set when the Kron aperture
        contains no neighboring source pixels.
        """
        cat = SourceCatalog(self.data, self.segm)
        assert not np.any(cat.flags
                          & SEGMENTATION_FLAGS.KRON_NEIGHBOR_PIXELS)

    def test_kron_masked_pixels(self):
        """
        Test the kron_masked_pixels flag for a masked pixel inside the
        Kron aperture but outside the segment.
        """
        cat0 = SourceCatalog(self.data, self.segm)
        interior_idx = np.argmax(cat0.bbox_xmin > 0)
        # Mask a pixel just outside the segment bbox, inside the
        # Kron aperture of the interior source
        x_out = int(cat0.bbox_xmax[interior_idx]) + 1
        y_cen = int(cat0.bbox_ymin[interior_idx]
                    + cat0.bbox_ymax[interior_idx]) // 2
        mask = np.zeros(self.data.shape, dtype=bool)
        mask[y_cen, x_out] = True
        cat = SourceCatalog(self.data, self.segm, mask=mask)
        assert (cat.flags[interior_idx]
                & SEGMENTATION_FLAGS.KRON_MASKED_PIXELS)
        assert not (cat.flags[interior_idx]
                    & SEGMENTATION_FLAGS.MASKED_PIXELS)
        assert not (cat.flags[interior_idx]
                    & SEGMENTATION_FLAGS.KRON_NON_FINITE_DATA)

    def test_kron_non_finite_data(self):
        """
        Test the kron_non_finite_data flag for a nonfinite pixel inside
        the Kron aperture but outside the segment.
        """
        cat0 = SourceCatalog(self.data, self.segm)
        interior_idx = np.argmax(cat0.bbox_xmin > 0)
        x_out = int(cat0.bbox_xmax[interior_idx]) + 1
        y_cen = int(cat0.bbox_ymin[interior_idx]
                    + cat0.bbox_ymax[interior_idx]) // 2
        data = self.data.copy()
        data[y_cen, x_out] = np.nan
        cat = SourceCatalog(data, self.segm)
        flags = cat.flags[interior_idx]
        assert flags & SEGMENTATION_FLAGS.KRON_NON_FINITE_DATA
        assert not flags & SEGMENTATION_FLAGS.KRON_MASKED_PIXELS
        assert not flags & SEGMENTATION_FLAGS.NON_FINITE_DATA

    def test_local_bkg_too_few_pixels(self):
        """
        Test the local_bkg_too_few_pixels flag, including that it is
        not set without a local background and that slicing keeps it.
        """
        data = np.zeros((31, 31))
        data[4:7, 4:7] = 100.0
        data[20:23, 20:23] = 100.0
        segm_data = np.zeros(data.shape, dtype=int)
        segm_data[4:7, 4:7] = 1
        segm_data[20:23, 20:23] = 2
        segm = SegmentationImage(segm_data)
        # Mask everything around the first source except its segment
        # and inner rectangle, leaving no usable annulus pixels
        mask = np.zeros(data.shape, dtype=bool)
        mask[:12, :12] = True
        mask[3:8, 3:8] = False
        bit = SEGMENTATION_FLAGS.LOCAL_BKG_TOO_FEW_PIXELS

        cat = SourceCatalog(data, segm, mask=mask)
        assert not np.any(cat.flags & bit)

        cat = SourceCatalog(data, segm, mask=mask, local_bkg_width=2)
        assert_equal((cat.flags & bit) > 0, [True, False])
        assert_equal(cat.local_background, [0.0, 0.0])

        # Slicing before and after the flags are computed
        cat = SourceCatalog(data, segm, mask=mask, local_bkg_width=2)
        assert cat[0].flags & bit
        assert not cat[1].flags & bit
        cat.flags  # noqa: B018
        assert cat[0].flags & bit
        assert_equal((cat[[1, 0]].flags & bit) > 0, [False, True])

    def test_kron_non_finite_error(self):
        """
        Test the kron_non_finite_error flag for a nonfinite error value
        inside the Kron aperture but outside the segment.
        """
        cat0 = SourceCatalog(self.data, self.segm)
        interior_idx = np.argmax(cat0.bbox_xmin > 0)
        x_out = int(cat0.bbox_xmax[interior_idx]) + 1
        y_cen = int(cat0.bbox_ymin[interior_idx]
                    + cat0.bbox_ymax[interior_idx]) // 2
        error = np.ones(self.data.shape)
        cat = SourceCatalog(self.data, self.segm, error=error)
        assert not np.any(cat.flags
                          & SEGMENTATION_FLAGS.KRON_NON_FINITE_ERROR)

        error[y_cen, x_out] = np.nan
        cat = SourceCatalog(self.data, self.segm, error=error)
        flags = cat.flags[interior_idx]
        assert flags & SEGMENTATION_FLAGS.KRON_NON_FINITE_ERROR
        assert not flags & SEGMENTATION_FLAGS.NON_FINITE_ERROR
        assert np.isfinite(cat.kron_flux[interior_idx])
        assert np.isnan(cat.kron_flux_err[interior_idx])

    def test_kron_undefined(self):
        """
        Test the kron_undefined flag for a fully-masked source (whose
        Kron aperture is undefined).
        """
        mask = np.zeros(self.data.shape, dtype=bool)
        mask[self.segm.data == self.segm.labels[0]] = True
        cat = SourceCatalog(self.data, self.segm, mask=mask)
        assert cat.kron_aperture[0] is None
        assert cat.flags[0] & SEGMENTATION_FLAGS.KRON_UNDEFINED

    @pytest.mark.parametrize('local_bkg_width', [0, 5])
    def test_kron_undefined_detection_catalog(self, local_bkg_width):
        """
        Test the kron_undefined flag for a source that is fully masked
        in the catalog, but not in its detection catalog.
        """
        mask = np.zeros(self.data.shape, dtype=bool)
        mask[self.segm.data == self.segm.labels[0]] = True
        error = np.ones(self.data.shape)
        detcat = SourceCatalog(self.data, self.segm)
        cat = SourceCatalog(self.data, self.segm, error=error, mask=mask,
                            local_bkg_width=local_bkg_width,
                            detection_catalog=detcat)
        assert cat.kron_aperture[0] is not None
        assert np.isnan(cat.kron_flux[0])
        assert np.isnan(cat.kron_flux_err[0])
        flags = cat.flags[0]
        assert flags & SEGMENTATION_FLAGS.ALL_MASKED
        assert flags & SEGMENTATION_FLAGS.KRON_UNDEFINED
        assert not flags & SEGMENTATION_FLAGS.KRON_NON_FINITE_DATA
        names = cat.decode_flags()[cat.labels[0]]
        assert names == ['masked_pixels', 'all_masked', 'kron_undefined']

        # The other source is measured
        assert np.isfinite(cat.kron_flux[1])
        assert np.isfinite(cat.kron_flux_err[1])
        assert not cat.flags[1] & SEGMENTATION_FLAGS.KRON_UNDEFINED

    @pytest.mark.thread_unsafe(
        reason='unittest.mock.patch affects all threads')
    @pytest.mark.parametrize('circular', [False, True])
    def test_kron_undefined_oversized(self, circular):
        """
        Test the kron_undefined flag when the Kron photometry is skipped
        because the aperture is too large.
        """
        if circular:
            # A huge minimum circular radius makes every Kron aperture
            # the circle of that radius
            cat = SourceCatalog(self.data, self.segm,
                                kron_params=(2.5, 1.4, 2000.0))
            assert np.all(cat.kron_radius.value == 0)
            assert np.all(cat.flags & SEGMENTATION_FLAGS.KRON_UNDEFINED)
        else:
            # A huge semimajor axis with a normal Kron radius makes a
            # huge Kron ellipse
            cat = SourceCatalog(self.data, self.segm)
            huge = np.full(cat.n_labels, 2000.0) << u.pix
            kron_radius = np.full(cat.n_labels, 1.5)
            with (patch.object(type(cat), 'semimajor_axis',
                               new_callable=lambda: property(
                                   lambda _self: huge)),
                  patch.object(type(cat), 'semiminor_axis',
                               new_callable=lambda: property(
                                   lambda _self: huge)),
                  patch.object(type(cat), '_measured_kron_radius',
                               new_callable=lambda: property(
                                   lambda _self: kron_radius))):
                assert np.all(cat.flags
                              & SEGMENTATION_FLAGS.KRON_UNDEFINED)

    def test_kron_no_overlap(self):
        """
        Test the kron_no_overlap flag when the Kron aperture is
        completely outside the data array.
        """
        cat = SourceCatalog(self.data, self.segm)
        _ = cat.kron_radius  # measure the Kron radii before moving
        cat.__dict__['x_centroid'] = np.full(cat.n_labels, -1000.0)
        cat.__dict__['y_centroid'] = np.full(cat.n_labels, -1000.0)
        assert np.all(cat.flags & SEGMENTATION_FLAGS.KRON_NO_OVERLAP)

    def test_kron_no_overlap_zero_weights(self):
        """
        Test the kron_no_overlap flag when the Kron aperture bounding
        box overlaps the data, but no pixel within the data has a
        nonzero aperture weight.
        """
        # A minimum circular radius of 11 makes every Kron aperture a
        # circle of that radius, then centered at (-11.5, -11.5) its
        # bounding box reaches the first data column, but no pixel
        # center lies within the circle
        cat = SourceCatalog(self.data, self.segm,
                            kron_params=(2.5, 1.4, 11.0))
        assert np.all(cat.kron_radius.value == 0)
        cat.__dict__['x_centroid'] = np.full(cat.n_labels, -11.5)
        cat.__dict__['y_centroid'] = np.full(cat.n_labels, -11.5)
        assert np.all(np.isnan(cat.kron_flux))
        assert np.all(cat.flags & SEGMENTATION_FLAGS.KRON_NO_OVERLAP)
        assert not np.any(cat.flags
                          & SEGMENTATION_FLAGS.KRON_PARTIAL_OVERLAP)

    def test_kron_minimum_radius(self):
        """
        Test the kron_minimum_radius flag when the measured Kron radius
        is clipped to the kron_params minimum.
        """
        # A large minimum unscaled Kron radius forces clipping for
        # every source
        cat = SourceCatalog(self.data, self.segm,
                            kron_params=(2.5, 5.9, 0.0))
        assert np.all(cat.flags
                      & SEGMENTATION_FLAGS.KRON_MINIMUM_RADIUS)

        # The default minimum is not triggered by these resolved
        # sources. The measured unscaled Kron radii are approximately
        # [1.4318, 1.4058] against the default minimum of 1.4, a margin
        # of about 0.006 for the smaller value. A future failure here
        # likely indicates a fixture-tolerance drift rather than a flag
        # regression.
        cat2 = SourceCatalog(self.data, self.segm)
        assert not np.any(cat2.flags
                          & SEGMENTATION_FLAGS.KRON_MINIMUM_RADIUS)

    def test_kron_minimum_circular_radius(self):
        """
        Test the kron_minimum_radius flag when the minimum circular
        aperture is used (kron_radius set to zero).
        """
        # A large minimum circular radius forces the circular fallback
        # for every source
        cat = SourceCatalog(self.data, self.segm,
                            kron_params=(2.5, 1.4, 50.0))
        assert_equal(cat.kron_radius.value, np.zeros(2))
        assert np.all(cat.flags
                      & SEGMENTATION_FLAGS.KRON_MINIMUM_RADIUS)

    def test_kron_minimum_radius_detection_catalog(self):
        """
        Test that the kron_minimum_radius flag follows the kron_params
        of the detection catalog, which measures the Kron radii.

        A detection catalog overrides the input ``kron_params``, so
        the minimum radius of the detection catalog is the one that is
        applied.
        """
        # The detection catalog does not apply its minimum, even though
        # the measured radii are below the requested minimum.
        detcat = SourceCatalog(self.data, self.segm,
                               kron_params=(2.5, 1.4))
        cat = SourceCatalog(self.data, self.segm,
                            kron_params=(2.5, 5.9),
                            detection_catalog=detcat)
        assert cat.kron_params == detcat.kron_params
        assert not np.any(cat.flags
                          & SEGMENTATION_FLAGS.KRON_MINIMUM_RADIUS)

        # The detection catalog applies its minimum to every source
        detcat2 = SourceCatalog(self.data, self.segm,
                                kron_params=(2.5, 5.9))
        cat2 = SourceCatalog(self.data, self.segm,
                             kron_params=(2.5, 1.4),
                             detection_catalog=detcat2)
        assert cat2.kron_params == detcat2.kron_params
        assert np.all(cat2.flags
                      & SEGMENTATION_FLAGS.KRON_MINIMUM_RADIUS)

    def test_kron_minimum_radius_two_element_params(self):
        """
        Test the kron_minimum_radius flag with a two-element kron_params
        (no minimum circular radius).
        """
        cat = SourceCatalog(self.data, self.segm,
                            kron_params=(2.5, 5.9))
        assert np.all(cat.flags
                      & SEGMENTATION_FLAGS.KRON_MINIMUM_RADIUS)

    def test_provenance_from_deblending(self):
        """
        Test that deblending provenance flags propagate into the catalog
        flags.
        """
        yy, xx = np.mgrid[0:101, 0:101]
        data = (Gaussian2D(100, 50, 50, 5, 5)(xx, yy)
                + Gaussian2D(100, 35, 50, 5, 5)(xx, yy))
        segm = detect_sources(data, 10, 5)
        segm2 = deblend_sources(data, segm, 5)
        cat = SourceCatalog(data, segm2)
        assert np.all(cat.flags & SEGMENTATION_FLAGS.DEBLENDED)

    def test_flags_in_table(self):
        """
        Test that flags is a default table column with int values.
        """
        cat = SourceCatalog(self.data, self.segm)
        tbl = cat.to_table()
        assert 'flags' in tbl.colnames
        assert np.issubdtype(tbl['flags'].dtype, np.integer)

    def test_flags_slicing(self):
        """
        Test that flags slice consistently with the catalog.
        """
        cat = SourceCatalog(self.data, self.segm)
        flags = cat.flags
        assert cat[1:].flags[0] == flags[1]

    def test_flags_scalar_fresh(self):
        """
        Test that a scalar catalog sliced before the parent catalog's
        flags are cached computes a flags value that matches the parent
        catalog's flags.
        """
        cat = SourceCatalog(self.data, self.segm)
        scalar_cat = cat[0]  # slice before flags is accessed/cached
        assert scalar_cat.flags == cat.flags[0]

    def test_flags_scalar_cached(self):
        """
        Test that a scalar catalog sliced after the parent catalog's
        flags are already cached carries the matching flags value.
        """
        cat = SourceCatalog(self.data, self.segm)
        flags = cat.flags  # cache flags on the parent catalog
        scalar_cat = cat[0]  # slice after flags is cached
        assert scalar_cat.flags == flags[0]

    def test_flags_docstring_lists_all_flags(self):
        """
        Test that the flags docstring documents every flag name.
        """
        doc = SourceCatalog.flags.func.__doc__
        for name in SEGMENTATION_FLAGS.names:
            assert name in doc

    def test_decode_flags(self):
        """
        Test that decode_flags returns a dictionary mapping each
        source label to its active flag names.
        """
        cat = SourceCatalog(self.data, self.segm)
        decoded = cat.decode_flags()
        interior_idx = np.argmax(cat.bbox_xmin > 0)
        interior_label = cat.labels[interior_idx]
        edge_label = cat.labels[1 - interior_idx]
        assert list(decoded) == list(cat.labels)
        assert all(type(key) is int for key in decoded)
        assert decoded[interior_label] == []
        assert decoded[edge_label] == ['edge_touch',
                                       'kron_partial_overlap']

    def test_decode_flags_bit_values(self):
        """
        Test that decode_flags returns bit values when requested.
        """
        cat = SourceCatalog(self.data, self.segm)
        decoded = cat.decode_flags(return_bit_values=True)
        interior_idx = np.argmax(cat.bbox_xmin > 0)
        interior_label = cat.labels[interior_idx]
        edge_label = cat.labels[1 - interior_idx]
        assert decoded[interior_label] == []
        assert decoded[edge_label] == [
            SEGMENTATION_FLAGS.EDGE_TOUCH,
            SEGMENTATION_FLAGS.KRON_PARTIAL_OVERLAP]

    def test_decode_flags_scalar(self):
        """
        Test that decode_flags on a scalar catalog returns a
        single-entry dictionary keyed by the source label.
        """
        cat = SourceCatalog(self.data, self.segm)
        interior_idx = int(np.argmax(cat.bbox_xmin > 0))
        scalar_cat = cat[1 - interior_idx]
        edge_label = int(cat.labels[1 - interior_idx])
        assert scalar_cat.decode_flags() == {
            edge_label: ['edge_touch', 'kron_partial_overlap']}

    def test_decode_flags_keyword_only(self):
        """
        Test that return_bit_values must be passed as a keyword.
        """
        cat = SourceCatalog(self.data, self.segm)
        match = 'takes 1 positional argument but 2 were given'
        with pytest.raises(TypeError, match=match):
            cat.decode_flags(1)


class TestThreadSafety:
    """
    Thread-safety tests for the SourceCatalog class.
    """

    @pytest.fixture(autouse=True)
    def setup(self):
        yy, xx = np.mgrid[0:101, 0:101]
        g1 = Gaussian2D(100, 50, 50, 5, 5)
        g2 = Gaussian2D(80, 30, 30, 4, 4)
        g3 = Gaussian2D(60, 70, 30, 3, 3)
        self.data = g1(xx, yy) + g2(xx, yy) + g3(xx, yy)
        self.segm = detect_sources(self.data, 10.0, n_pixels=5)

    @pytest.mark.parametrize('n_threads', [1, 4])
    def test_concurrent_cached_property_access(self, n_threads):
        """
        Test concurrent first access of cached properties on a shared
        catalog, with and without the catalog's own n_threads chunking
        (whose thread pools then run inside the caller's threads).

        cached_property does not lock, so concurrent first accesses may
        run a getter more than once, but every thread must see values
        identical to the serial computation.
        """
        expected = SourceCatalog(self.data, self.segm)
        cat = SourceCatalog(self.data, self.segm, n_threads=n_threads)

        n_threads = 8
        barrier = threading.Barrier(n_threads)

        def worker(_):
            barrier.wait()
            return (cat.segment_flux, cat.centroid, cat.kron_flux)

        with ThreadPoolExecutor(max_workers=n_threads) as executor:
            results = list(executor.map(worker, range(n_threads)))

        for segment_flux, centroid, kron_flux in results:
            assert_equal(segment_flux, expected.segment_flux)
            assert_equal(centroid, expected.centroid)
            assert_equal(kron_flux, expected.kron_flux)

    @pytest.mark.parametrize('n_threads', [1, 4])
    def test_concurrent_flux_radius(self, n_threads):
        """
        Test concurrent first flux_radius calls on a shared catalog,
        with and without the catalog's own n_threads chunking of the
        preparation and the solve.

        The _flux_radius_cache dict uses an unlocked check-then-set, so
        concurrent first calls may compute more than once, but every
        thread must see values identical to the serial computation.
        """
        expected = SourceCatalog(self.data, self.segm).flux_radius(0.5)
        cat = SourceCatalog(self.data, self.segm, n_threads=n_threads)

        n_threads = 8
        barrier = threading.Barrier(n_threads)

        def worker(_):
            barrier.wait()
            return cat.flux_radius(0.5)

        with ThreadPoolExecutor(max_workers=n_threads) as executor:
            results = list(executor.map(worker, range(n_threads)))

        for radius in results:
            assert_allclose(radius.value, expected.value)

    def test_concurrent_slice_add_property(self):
        """
        Test that threads slicing a shared catalog and adding custom
        properties to their own slices do not interfere with each other
        or with the parent catalog.
        """
        cat = SourceCatalog(self.data, self.segm)

        n_threads = 8
        barrier = threading.Barrier(n_threads)

        def worker(index):
            barrier.wait()
            obj = cat[index % cat.n_labels]
            obj.add_property(f'prop{index}', float(index))
            return obj

        with ThreadPoolExecutor(max_workers=n_threads) as executor:
            results = list(executor.map(worker, range(n_threads)))

        assert cat.custom_properties == []
        for index, obj in enumerate(results):
            assert obj.custom_properties == [f'prop{index}']
            assert getattr(obj, f'prop{index}') == float(index)

    def test_concurrent_slice_and_property_access(self):
        """
        Regression test that a shared catalog can be sliced while other
        threads read its properties and call flux_radius.

        Slicing collects the cached properties that were already
        calculated from the instance dict and copies the flux_radius
        cache. On a free-threaded build this raised "dictionary changed
        size during iteration" when another thread added a cached
        property at the same time.
        """
        names = ('segment_flux', 'centroid', 'kron_flux', 'area',
                 'semimajor_axis', 'orientation', 'fwhm', 'gini',
                 'perimeter', 'max_value', 'centroid_win', 'centroid_quad',
                 'covariance', 'moments_central', 'kron_radius', 'flags')
        expected_cat = SourceCatalog(self.data, self.segm)
        expected = {name: np.asarray(getattr(expected_cat, name))
                    for name in names}
        fractions = np.linspace(0.2, 0.8, len(names))
        expected_radius = [expected_cat.flux_radius(fraction).value
                           for fraction in fractions]

        n_threads = 8
        for _ in range(30):
            cat = SourceCatalog(self.data, self.segm)
            barrier = threading.Barrier(n_threads)

            def worker(start, *, cat=cat, barrier=barrier):
                barrier.wait()
                result = []
                for i in range(start, start + len(names)):
                    i %= len(names)
                    name = names[i]
                    _ = getattr(cat, name)
                    _ = cat.flux_radius(fractions[i])
                    obj = cat[1:3]
                    result.append((i, np.asarray(getattr(obj, name)),
                                   obj.flux_radius(fractions[i]).value))
                return result

            with ThreadPoolExecutor(max_workers=n_threads) as executor:
                results = list(executor.map(worker,
                                            range(0, 2 * n_threads, 2)))

            for result in results:
                for i, value, radius in result:
                    assert_equal(value, expected[names[i]][1:3])
                    assert_equal(radius, expected_radius[i][1:3])

    def test_concurrent_copy_and_property_access(self):
        """
        Regression test that a shared catalog can be copied while other
        threads read its properties and call flux_radius.

        A deep copy iterates the instance dict and the flux_radius and
        batch-array caches. On a free-threaded build this raised
        "dictionary changed size during iteration" when another thread
        added a cached property or a cache entry at the same time.
        """
        names = ('segment_flux', 'centroid', 'kron_flux', 'area',
                 'semimajor_axis', 'orientation', 'fwhm', 'gini',
                 'perimeter', 'max_value', 'centroid_win', 'centroid_quad',
                 'covariance', 'moments_central', 'kron_radius', 'flags')
        expected_cat = SourceCatalog(self.data, self.segm)
        expected = {name: np.asarray(getattr(expected_cat, name))
                    for name in names}
        fractions = np.linspace(0.2, 0.8, len(names))
        expected_radius = [expected_cat.flux_radius(fraction).value
                           for fraction in fractions]

        n_threads = 8
        for _ in range(30):
            cat = SourceCatalog(self.data, self.segm)
            barrier = threading.Barrier(n_threads)

            def worker(start, *, cat=cat, barrier=barrier):
                barrier.wait()
                result = []
                for i in range(start, start + len(names)):
                    i %= len(names)
                    name = names[i]
                    _ = getattr(cat, name)
                    _ = cat.flux_radius(fractions[i])
                    obj = cat.copy()
                    result.append((i, np.asarray(getattr(obj, name)),
                                   obj.flux_radius(fractions[i]).value))
                return result

            with ThreadPoolExecutor(max_workers=n_threads) as executor:
                results = list(executor.map(worker,
                                            range(0, 2 * n_threads, 2)))

            for result in results:
                for i, value, radius in result:
                    assert_equal(value, expected[names[i]])
                    assert_equal(radius, expected_radius[i])


def test_kron_params():
    """
    Test kron params.
    """
    data = make_100gaussians_image()
    bkg_estimator = MedianBackground()
    bkg = Background2D(data, (50, 50), filter_size=(3, 3),
                       bkg_estimator=bkg_estimator)
    data -= bkg.background  # subtract the background

    threshold = 1.5 * bkg.background_rms

    kernel = make_2dgaussian_kernel(3.0, size=5)
    convolved_data = convolve(data, kernel)

    n_pixels = 10
    finder = SourceFinder(n_pixels=n_pixels)
    segm = finder(convolved_data, threshold)

    minrad = 1.4
    kron_params = (2.5, minrad, 0.0)
    cat = SourceCatalog(data, segm, convolved_data=convolved_data,
                        kron_params=kron_params)
    assert cat.kron_radius.value.min() == minrad
    assert_allclose(cat.kron_flux.min(), 367.234861)
    rh = cat.flux_radius(0.5)
    assert_allclose(rh.value.min(), 1.616257, rtol=1e-6)

    # The measured Kron radius is not clipped to the minimum
    measured = cat.kron_radius_measured
    assert measured.unit == u.pix
    assert_allclose(measured.value.min(), 0.634105, rtol=1e-6)
    clipped = measured.value < minrad
    assert np.count_nonzero(clipped) == 53
    assert_equal(cat.kron_radius.value[clipped], minrad)
    assert_equal(cat.kron_radius[~clipped], measured[~clipped])

    minrad = 1.2
    kron_params = (2.5, minrad, 0.0)
    cat = SourceCatalog(data, segm, convolved_data=convolved_data,
                        kron_params=kron_params)
    assert cat.kron_radius.value.min() == minrad
    assert_allclose(cat.kron_flux.min(), 367.234861)
    rh = cat.flux_radius(0.5)
    assert_allclose(rh.value.min(), 1.638748, rtol=1e-6)

    minrad = 0.2
    kron_params = (2.5, minrad, 0.0)
    cat = SourceCatalog(data, segm, convolved_data=convolved_data,
                        kron_params=kron_params)
    assert_allclose(cat.kron_radius.value.min(), 0.634105, rtol=1e-6)
    assert_allclose(cat.kron_flux.min(), 367.234861)
    rh = cat.flux_radius(0.5)
    assert_allclose(rh.value.min(), 1.619101, rtol=1e-6)

    # The measured Kron radius does not depend on the minimum values
    for kron_params in ((2.5, 1.4, 0.0), (2.5, 1.4, 7.0)):
        cat2 = SourceCatalog(data, segm, convolved_data=convolved_data,
                             kron_params=kron_params)
        assert_equal(cat2.kron_radius_measured, cat.kron_radius)

    kron_params = (2.5, 1.4, 7.0)
    cat = SourceCatalog(data, segm, convolved_data=convolved_data,
                        kron_params=kron_params)
    assert cat.kron_radius.value.min() == 0.0
    assert_allclose(cat.kron_flux.min(), 367.234861)
    rh = cat.flux_radius(0.5)
    assert_allclose(rh.value.min(), 1.591110, rtol=1e-6)
    # The sources with a Kron radius of 0 have a circular aperture
    is_circular = [isinstance(aper, CircularAperture)
                   for aper in cat.kron_aperture]
    assert_equal(is_circular, cat.kron_radius.value == 0)


def test_centroid_win(centroid_win_data):
    """
    Test centroid win.
    """
    data, segment_map, convolved_data = centroid_win_data
    cat = SourceCatalog(data, segment_map, convolved_data=convolved_data,
                        aperture_mask_method='none')

    assert cat.x_centroid[0] != cat.x_centroid_win[0]
    assert cat.y_centroid[0] != cat.y_centroid_win[0]
    # centroid_win moved beyond 1-sigma ellipse and was reset to
    # isophotal centroid
    assert cat.x_centroid[1] == cat.x_centroid_win[1]
    assert cat.y_centroid[1] == cat.y_centroid_win[1]

    # Only the reset source reports the fallback
    assert_equal(cat.centroid_win_fallback, [False, True])


def test_centroid_win_migrate():
    """
    Test that when the windowed centroid moves the aperture completely
    off the image the isophotal centroid is returned.
    """
    g1 = Gaussian2D(1621, 76.29, 185.95, 1.55, 1.29, 0.296706)
    g2 = Gaussian2D(3596, 83.81, 182.29, 1.44, 1.27, 0.628319)
    m = g1 + g2
    yy, xx = np.mgrid[0:256, 0:256]
    data = m(xx, yy)
    noise = make_gaussian_noise(data.shape, mean=0, sigma=65.0, rng=123)
    data += noise
    segm = detect_sources(data, 98.0, n_pixels=5)
    cat = SourceCatalog(data, segm)

    indices = (0, 3, 14, 30)
    for idx in indices:
        assert_equal(cat.centroid_win[idx], cat.centroid[idx])
        # The windowed centroid diverged off the image (a nonellipse
        # fallback condition), so the fallback is reported
        assert cat.centroid_win_fallback[idx]


def test_background_centroid_coordinate_order():
    """
    Test that the background_centroid property correctly passes (y, x)
    coordinates to map_coordinates.
    """
    yy, xx = np.mgrid[0:101, 0:101]
    # Background varies only along y (rows)
    background = yy.astype(float)

    g1 = Gaussian2D(200, 50, 25, 5, 5)
    g2 = Gaussian2D(200, 50, 75, 5, 5)
    data = g1(xx, yy) + g2(xx, yy)
    segm = detect_sources(data, 30.0, n_pixels=5)

    cat = SourceCatalog(data, segm, background=background)
    bkg_cen = cat.background_centroid

    # The expected value at each centroid is approximately y_centroid
    # (since background = y)
    for i in range(cat.n_labels):
        xcen = cat.x_centroid[i]
        ycen = cat.y_centroid[i]
        if np.isfinite(xcen) and np.isfinite(ycen):
            # The interpolated background at the centroid should be
            # close to ycen (not xcen)
            assert_allclose(bkg_cen[i], ycen, atol=0.5)
            # If x != y, the wrong order would give a value close to
            # xcen instead
            if abs(xcen - ycen) > 5:
                assert abs(bkg_cen[i] - xcen) > 2


def test_aperture_mask_method_none():
    """
    Test that circular_photometry with aperture_mask_method='none' does not
    mask neighboring sources.
    """
    yy, xx = np.mgrid[0:101, 0:101]
    # Two overlapping sources
    g1 = Gaussian2D(200, 40, 50, 8, 8)
    g2 = Gaussian2D(200, 60, 50, 8, 8)
    data = g1(xx, yy) + g2(xx, yy)
    segm = detect_sources(data, 20.0, n_pixels=5)

    cat_none = SourceCatalog(data, segm, aperture_mask_method='none')
    cat_mask = SourceCatalog(data, segm, aperture_mask_method='mask')

    # Use a large aperture that overlaps both sources
    flux_none, _ = cat_none.circular_photometry(20.0)
    flux_mask, _ = cat_mask.circular_photometry(20.0)

    # 'none' should include neighbor flux, so should be >= 'mask'
    for i in range(cat_none.n_labels):
        if np.isfinite(flux_none[i]) and np.isfinite(flux_mask[i]):
            assert flux_none[i] >= flux_mask[i]


def test_flux_radius_nan_fallback():
    """
    Test that flux_radius returns NaN when no root can be found (e.g.,
    when the source has all-negative Kron flux within the search bracket
    or zero Kron flux).
    """
    # Create a source with negative total flux by subtracting a large
    # constant. The Kron flux will be zero/negative, causing flux_radius
    # to return NaN.
    yy, xx = np.mgrid[0:51, 0:51]
    g1 = Gaussian2D(10, 25, 25, 3, 3)
    data = g1(xx, yy) - 50.0  # all negative
    segm_data = np.zeros((51, 51), dtype=int)
    segm_data[20:31, 20:31] = 1
    segm = SegmentationImage(segm_data)

    cat = SourceCatalog(data, segm)
    radius = cat.flux_radius(0.5)
    # Should be NaN since there's no meaningful flux
    assert np.isnan(radius.value)


def test_reduce_negative_data():
    """
    Test that the packed per-source reductions give correct results for
    min_value, max_value, and segment_flux when data contains negative
    pixel values.
    """
    yy, xx = np.mgrid[0:101, 0:101]
    g1 = Gaussian2D(100, 30, 30, 5, 5)
    g2 = Gaussian2D(80, 70, 70, 4, 4)
    data = g1(xx, yy) + g2(xx, yy) - 20.0  # shift so many pixels negative
    segm = detect_sources(data, 0.5, n_pixels=5)

    cat = SourceCatalog(data, segm)
    for i in range(cat.n_labels):
        obj = cat[i]
        vals = obj._data_values.values[0]
        expected_min = np.min(vals) - obj._local_background
        expected_max = np.max(vals) - obj._local_background
        expected_flux = np.sum(vals) - obj._local_background * len(vals)
        assert_allclose(obj.min_value, expected_min)
        assert_allclose(obj.max_value, expected_max)
        assert_allclose(obj.segment_flux, expected_flux)


def test_make_cutouts_trim_mode():
    """
    Test that make_cutouts with mode='trim' returns cutouts that are
    correctly trimmed when they extend beyond the array boundary.
    """
    yy, xx = np.mgrid[0:101, 0:101]
    # Source near the edge
    g1 = Gaussian2D(100, 5, 5, 3, 3)
    # Source in the center
    g2 = Gaussian2D(100, 50, 50, 3, 3)
    data = g1(xx, yy) + g2(xx, yy)
    segm = detect_sources(data, 10, n_pixels=5)

    cat = SourceCatalog(data, segm)
    shape = (40, 40)
    cutouts = cat.make_cutouts(shape, mode='trim')

    for cutout in cutouts:
        if cutout is None:
            continue
        # Trim mode: cutout shape should be <= requested shape
        assert cutout.data.shape[0] <= shape[0]
        assert cutout.data.shape[1] <= shape[1]
        assert isinstance(cutout, CutoutImage)

    # At least one near-edge source should be trimmed (smaller than
    # shape)
    shapes = [c.data.shape for c in cutouts if c is not None]
    assert any(s != shape for s in shapes)

    # Center source should be full size
    assert any(s == shape for s in shapes)


def test_progress_bar_deprecated():
    """
    Test that the progress_bar keyword is deprecated and has no effect.
    """
    yy, xx = np.mgrid[0:101, 0:101]
    data = Gaussian2D(100, 50, 50, 5, 5)(xx, yy)
    segm = detect_sources(data, 10.0, n_pixels=5)
    match = "'progress_bar' was deprecated"
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        cat = SourceCatalog(data, segm, progress_bar=True)
    assert cat.progress_bar
    cat2 = SourceCatalog(data, segm)
    assert not cat2.progress_bar
    assert_allclose(cat.centroid_win, cat2.centroid_win)
    assert_allclose(cat.flux_radius(0.5), cat2.flux_radius(0.5))


def test_negative_covariance_eigvals(single_source_catalog):
    """
    Test that negative eigenvalues in the covariance matrix are
    replaced with NaN.
    """
    _data, _segm, cat = single_source_catalog

    # A covariance matrix with eigenvalues 3 and -1
    covar = np.array([[[1.0, 2.0], [2.0, 1.0]]])
    cat.__dict__['_covariance'] = covar
    eigvals = cat.covariance_eigvals
    assert np.all(np.isnan(eigvals.value))


def test_invalid_covariance_flag(single_source_catalog):
    """
    Test that a raw covariance matrix that is not positive semidefinite
    sets the undefined_shape flag, not the singular_covariance flag,
    and gives a NaN covariance.
    """
    data, segm, cat = single_source_catalog
    assert not cat.flags[0] & SEGMENTATION_FLAGS.UNDEFINED_SHAPE

    cat = SourceCatalog(data, segm)
    # A covariance matrix with eigenvalues 3 and -1
    cat.__dict__['_raw_covariance'] = np.array([[[1.0, 2.0], [2.0, 1.0]]])
    assert cat.flags[0] & SEGMENTATION_FLAGS.UNDEFINED_SHAPE
    assert not cat.flags[0] & SEGMENTATION_FLAGS.SINGULAR_COVARIANCE
    assert np.all(np.isnan(cat.covariance))


def test_partially_finite_covariance_eigvals(centroid_win_data):
    """
    Test that a covariance matrix with any nonfinite element gives NaN
    eigenvalues, while wholly finite matrices are unaffected.
    """
    data, segm, _convolved_data = centroid_win_data
    cat = SourceCatalog(data, segm)
    expected = cat.covariance_eigvals.value

    covar = cat._covariance.copy()
    covar[0, 0, 1] = np.nan
    cat.__dict__['_covariance'] = covar
    del cat.__dict__['covariance_eigvals']
    eigvals = cat.covariance_eigvals.value

    assert np.all(np.isnan(eigvals[0]))
    assert_allclose(eigvals[1:], expected[1:])


def test_local_background_few_pixels():
    """
    Test that _local_background returns 0 when fewer than 10 unmasked
    pixels are available in the local background annulus.
    """
    # Create a tiny image where the background annulus will have very
    # few unmasked pixels
    data = np.zeros((11, 11))
    data[4:7, 4:7] = 100.0
    segm_data = np.zeros((11, 11), dtype=int)
    segm_data[4:7, 4:7] = 1
    segm = SegmentationImage(segm_data)

    # Use a large mask that leaves fewer than 10 pixels in the annulus
    mask = np.ones((11, 11), dtype=bool)
    # Unmask only the source and a thin border
    mask[3:8, 3:8] = False

    cat = SourceCatalog(data, segm, mask=mask, local_bkg_width=2)
    bkg = cat._local_background
    assert bkg[0] == 0.0


def test_validate_kron_params_wrong_element_count():
    """
    Test that _validate_kron_params raises ValueError for wrong number
    of elements.
    """
    match = 'kron_params must have 2 or 3 elements'
    with pytest.raises(ValueError, match=match):
        SourceCatalog._validate_kron_params([2.5, 1.4, 0.0, 99.0])

    with pytest.raises(ValueError, match=match):
        SourceCatalog._validate_kron_params([2.5])


def test_error_values_without_error(single_source_catalog):
    """
    Test that _error_values is None when error is None.
    """
    _data, _segm, cat = single_source_catalog
    assert cat._error_values is None


def test_background_values_without_background(single_source_catalog):
    """
    Test that _background_values is None when background is None.
    """
    _data, _segm, cat = single_source_catalog
    assert cat._background_values is None


def test_sky_centroid_quad_with_wcs(single_source_catalog):
    """
    Test that sky_centroid_quad returns a coordinate when wcs is
    provided.
    """
    data, segm, _cat = single_source_catalog
    wcs = make_wcs(data.shape, position_angle=60 * u.deg)
    cat = SourceCatalog(data, segm, wcs=wcs)
    sky_quad = cat.sky_centroid_quad
    assert sky_quad is not None


def test_sky_centroid_quad_no_wcs(single_source_catalog):
    """
    Test that sky_centroid_quad returns None when wcs is not provided.
    """
    _data, _segm, cat = single_source_catalog
    sky_quad = cat.sky_centroid_quad
    # Single source returns scalar None (from _null_objects)
    assert sky_quad is None or np.all(sky_quad == np.array(None))


def test_centroid_quad_edge_cases():
    """
    Test cutout_centroid_quad edge cases.
    """
    # Small cutout (< 3x3) triggers NaN fallback
    data = np.zeros((10, 10))
    segm_data = np.zeros((10, 10), dtype=int)
    data[0, 4:6] = [5.0, 3.0]
    segm_data[0, 4:6] = 1
    data[5, 5] = 100.0
    segm_data[4:7, 4:7] = 2
    segm = SegmentationImage(segm_data)
    cat = SourceCatalog(data, segm)
    cquad = cat.cutout_centroid_quad
    assert cquad.shape == (2, 2)
    assert np.all(np.isfinite(cquad))

    # Checkerboard pattern triggers det <= 0 or c20 > 0
    data3 = np.zeros((7, 7))
    data3[3, 3] = 10.0
    data3[2, 2] = 9.0
    data3[4, 4] = 9.0
    data3[2, 4] = 9.0
    data3[4, 2] = 9.0
    data3[3, 2] = 1.0
    data3[3, 4] = 1.0
    data3[2, 3] = 1.0
    data3[4, 3] = 1.0
    segm_data3 = np.zeros((7, 7), dtype=int)
    segm_data3[1:6, 1:6] = 1
    segm3 = SegmentationImage(segm_data3)
    cat3 = SourceCatalog(data3, segm3)
    cquad3 = cat3.cutout_centroid_quad
    assert np.all(np.isfinite(cquad3))

    # Quadratic max falls outside cutout bounds.
    # Use a 3x3 segment so cutout is exactly 3x3 (xidx0=0, yidx0=0), and
    # the relative quadratic max falls outside [0, 2].
    data4 = np.zeros((7, 7))
    box4 = np.array([[7.45, 9.68, 3.26],
                     [3.70, 10.67, 1.89],
                     [1.30, 4.76, 2.27]])
    data4[2:5, 2:5] = box4
    segm_data4 = np.zeros((7, 7), dtype=int)
    segm_data4[2:5, 2:5] = 1
    segm4 = SegmentationImage(segm_data4)
    cat4 = SourceCatalog(data4, segm4)
    cquad4 = cat4.cutout_centroid_quad
    assert np.all(np.isfinite(cquad4))


@pytest.mark.thread_unsafe(reason='unittest.mock.patch affects all threads')
def test_kron_radius_max(gauss_101_catalog):
    """
    Test that measured kron_radius values exceeding the measurement
    aperture scale (6.0) are set to NaN.

    This flags unphysical Kron radii caused by near-cancellation in the
    denominator of the Kron formula (e.g., due to outlier pixels or
    noise).
    """
    data, segm, cat = gauss_101_catalog

    # The measured kron radius should be reasonable (<= 6.0)
    assert cat.kron_radius.value <= 6.0

    # Artificially test the NaN by patching _measured_kron_radius to
    # return a huge value
    with patch.object(type(cat), '_measured_kron_radius',
                      new_callable=lambda: property(
                          lambda _self: np.array([100.0]))):
        cat2 = SourceCatalog(data, segm)
        assert np.isnan(cat2.kron_radius.value)

        # The measured value is reported as is
        assert cat2.kron_radius_measured.value == 100.0

        # Downstream properties should also be NaN / None
        assert cat2.kron_aperture[0] is None
        assert np.isnan(cat2.kron_flux[0])
        assert np.isnan(cat2.flux_radius(0.5).value[0])


@pytest.mark.thread_unsafe(reason='unittest.mock.patch affects all threads')
def test_kron_photometry_oom_guard(gauss_101_catalog):
    """
    Test that _calc_kron_photometry returns NaN when the Kron aperture
    is too large (OOM guard), does not overlap the data, or has no
    contributing pixels.
    """
    data, segm, cat = gauss_101_catalog

    # A huge semimajor axis with a normal Kron radius makes a huge
    # Kron ellipse that exceeds the max_size check
    huge = np.array([2000.0]) << u.pix
    kron_radius = np.array([1.5])
    with (patch.object(type(cat), 'semimajor_axis',
                       new_callable=lambda: property(lambda _self: huge)),
          patch.object(type(cat), 'semiminor_axis',
                       new_callable=lambda: property(lambda _self: huge)),
          patch.object(type(cat), '_measured_kron_radius',
                       new_callable=lambda: property(
                           lambda _self: kron_radius))):
        assert np.all(np.isnan(cat.kron_flux))

    # A huge minimum circular radius makes a huge circular aperture
    # that exceeds the max_size check
    cat2 = SourceCatalog(data, segm, kron_params=(2.5, 1.4, 2000.0))
    assert np.all(cat2.kron_radius.value == 0)
    assert np.all(np.isnan(cat2.kron_flux))

    # An aperture completely off-image has no overlap
    cat3 = SourceCatalog(data, segm)
    _ = cat3.kron_radius  # measure the Kron radius before moving
    cat3.__dict__['x_centroid'] = np.array([-1000.0])
    cat3.__dict__['y_centroid'] = np.array([-1000.0])
    assert np.all(np.isnan(cat3.kron_flux))

    # An aperture whose pixels are all masked has no contributing
    # pixels, giving NaN flux and flux error
    error = np.ones_like(data)
    mask = np.zeros(data.shape, dtype=bool)
    mask[:40, :40] = True
    cat4 = SourceCatalog(data, segm, error=error, mask=mask)
    _ = cat4.kron_radius  # measure the Kron radius before moving
    cat4.__dict__['x_centroid'] = np.array([10.0])
    cat4.__dict__['y_centroid'] = np.array([10.0])
    assert np.all(np.isnan(cat4.kron_flux))
    assert np.all(np.isnan(cat4.kron_flux_err))


@pytest.mark.thread_unsafe(reason='unittest.mock.patch affects all threads')
def test_flux_radius_cache_not_mutated_by_centroid_win(gauss_101_data):
    """
    Test that calling centroid_win before flux_radius does not corrupt
    the flux_radius cache.

    ``centroid_win`` calls ``flux_radius(0.5)`` internally and then
    modifies the returned half-light radius array in place (replacing
    NaN with a minimum radius). This must not mutate the cached
    ``flux_radius`` Quantity.

    Regression test for a bug where ``.value`` returned a view of the
    cached Quantity's internal array, causing in-place modification.
    """
    data, segm = gauss_101_data
    cat = SourceCatalog(data, segm)

    # Patch _measured_kron_radius to return a value > 6.0 so that
    # kron_radius is NaN, which makes flux_radius return NaN
    with patch.object(type(cat), '_measured_kron_radius',
                      new_callable=lambda: property(
                          lambda _self: np.array([100.0]))):
        cat2 = SourceCatalog(data, segm)
        assert np.isnan(cat2.kron_radius.value[0])

        # Call centroid_win first (it internally calls flux_radius(0.5))
        _ = cat2.centroid_win

        # flux_radius(0.5) must still return NaN, not 0.5
        result = cat2.flux_radius(0.5)
        assert np.all(np.isnan(result.value))


@pytest.mark.thread_unsafe(reason='unittest.mock.patch affects all threads')
def test_centroid_win_nan_when_flux_radius_nan(gauss_101_data):
    """
    Test that centroid_win returns NaN when flux_radius(0.5) is NaN
    (e.g., because kron_radius is NaN).
    """
    data, segm = gauss_101_data

    # Patch _measured_kron_radius to return a value > 6.0 so that
    # kron_radius is NaN, which makes flux_radius return NaN
    with patch.object(type(SourceCatalog(data, segm)),
                      '_measured_kron_radius',
                      new_callable=lambda: property(
                          lambda _self: np.array([100.0]))):
        cat = SourceCatalog(data, segm)
        assert np.isnan(cat.kron_radius.value[0])
        assert np.isnan(cat.flux_radius(0.5).value[0])

        cwin = cat.centroid_win
        assert np.all(np.isnan(cwin))


def assert_allclose_per_source(actual, desired, rtol):
    """
    Assert that two per-source arrays agree to within ``rtol``.

    The tolerance is relative to each value and also to the largest
    finite magnitude of the same source (the first axis), because
    elements that are analytically zero (e.g., the first-order central
    moments) are rounding residuals of much larger terms of that
    source.
    """
    actual = np.asarray(actual, dtype=float)
    desired = np.asarray(desired, dtype=float)
    finite = np.where(np.isfinite(desired), np.abs(desired), 0.0)
    axes = tuple(range(1, desired.ndim))
    scale = finite.max(axis=axes, keepdims=True) if axes else finite
    scale = np.where(scale > 0, scale, 1.0)
    assert_allclose(actual / scale, desired / scale, rtol=rtol, atol=rtol,
                    equal_nan=True)


@pytest.fixture
def float32_catalog_inputs():
    """
    Float32 data, error, and convolved data with three sources on a
    256x256 grid.

    Returns ``(data, segm, error, convolved_data)``.
    """
    yy, xx = np.mgrid[0:256, 0:256]
    data = (Gaussian2D(100, 60, 60, 4, 4)(xx, yy)
            + Gaussian2D(80, 180, 90, 5, 3)(xx, yy)
            + Gaussian2D(60, 120, 200, 3, 3)(xx, yy)).astype(np.float32)
    error = np.full(data.shape, 0.5, dtype=np.float32)
    kernel = make_2dgaussian_kernel(2.0, size=5)
    convolved_data = convolve(data, kernel).astype(np.float32)
    segm = detect_sources(convolved_data, 5.0, n_pixels=5)
    return data, segm, error, convolved_data


@pytest.mark.thread_unsafe(reason='tracemalloc traces all threads')
def test_release_cache_frees_memory(float32_catalog_inputs):
    """
    Test that release_cache frees the full-image working arrays,
    including when a sliced catalog is still alive.
    """
    data, segm, error, convolved_data = float32_catalog_inputs
    # With a float64 error array, the float32 data and convolved data
    # are copied to float64 so that all of the images have the same
    # dtype.
    cat = SourceCatalog(data, segm, error=error.astype(np.float64),
                        convolved_data=convolved_data)

    tracemalloc.start()
    try:
        # The float64 data and convolved data working copies and the
        # mask plane are built on first use.
        _ = cat.centroid
        _ = cat.segment_flux_err
        sub = cat[0:2]
        _ = sub.kron_flux
        used = tracemalloc.get_traced_memory()[0]
        cat.release_cache()
        freed = used - tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()

    assert freed >= 2 * data.size * 8
    assert sub.n_labels == 2


def test_release_cache_results_unchanged(float32_catalog_inputs):
    """
    Test that properties computed before and after release_cache match
    those of a catalog whose cache was never released.
    """
    data, segm, error, convolved_data = float32_catalog_inputs
    kwargs = {'error': error, 'convolved_data': convolved_data}
    cat_ref = SourceCatalog(data, segm, **kwargs)
    cat = SourceCatalog(data, segm, **kwargs)

    centroid = cat.centroid
    assert cat.release_cache() is None
    assert_equal(cat.centroid, centroid)

    # New properties rebuild the working arrays on demand
    assert_equal(cat.centroid, cat_ref.centroid)
    assert_equal(cat.segment_flux_err, cat_ref.segment_flux_err)
    assert_equal(cat.kron_flux, cat_ref.kron_flux)

    # Releasing a catalog that has nothing cached is allowed
    cat.release_cache()
    cat.release_cache()
    assert_equal(cat.kron_flux_err, cat_ref.kron_flux_err)


class TestInputDtypes:
    """
    Tests that the compiled code reads float32 and float64 images and
    int32 and intp segmentation images directly, with the same
    results.

    All calculations are performed in float64, so float32 inputs give
    the same results as the same values input as float64, up to
    floating-point rounding. The compiler may fuse multiply-add
    operations differently in the float32 and float64 specializations
    of the compiled code, which changes some results by one ulp on some
    platforms (e.g., GCC on aarch64).
    """

    # The relative tolerance for float32 versus float64 inputs (a few
    # ulps)
    rtol = 1e-13

    @classmethod
    def assert_properties_close(cls, props, props_ref):
        """
        Assert that the numeric properties agree to within ``rtol`` for
        floating-point values and exactly otherwise.

        See `assert_allclose_per_source` for the tolerance.
        """
        assert props.keys() == props_ref.keys()
        for name, expected in props_ref.items():
            value = props[name]
            if expected.dtype.kind == 'f':
                try:
                    assert_allclose_per_source(value, expected, cls.rtol)
                except AssertionError as exc:
                    msg = f'{name} differs'
                    raise AssertionError(msg) from exc
            else:
                assert_equal(value, expected, err_msg=name)

    @staticmethod
    def make_inputs(*, size=200):
        """
        Make float64 data, error, background, and convolved data arrays
        and a segmentation image.
        """
        rng = np.random.default_rng(1)
        yy, xx = np.mgrid[0:size, 0:size]
        data = rng.normal(0.0, 1.0, (size, size))
        for _ in range(12):
            xcen, ycen = rng.uniform(15, size - 15, 2)
            xsig, ysig = rng.uniform(1.5, 4.0, 2)
            data += Gaussian2D(rng.uniform(50, 200), xcen, ycen, xsig, ysig,
                               rng.uniform(0, np.pi))(xx, yy)
        data[5, 5] = np.nan
        error = rng.uniform(0.8, 1.2, data.shape)
        background = rng.uniform(4.9, 5.1, data.shape)
        kernel = make_2dgaussian_kernel(2.0, size=5)
        convolved_data = convolve(data, kernel)
        segm = detect_sources(convolved_data, 5.0, n_pixels=10)
        return data, error, background, convolved_data, segm

    @staticmethod
    def numeric_properties(cat):
        """
        Return a dict of the per-source numeric property arrays.
        """
        results = {}
        for name in cat.properties:
            value = getattr(cat, name)
            if isinstance(value, u.Quantity):
                value = value.value
            if isinstance(value, np.ndarray) and value.dtype.kind in 'fiub':
                results[name] = value
        return results

    @pytest.mark.parametrize('segm_dtype',
                             [np.int16, np.int32, '>i4',
                              pytest.param(np.intp, id='intp')])
    @pytest.mark.parametrize('dtype', [np.float32, np.float64])
    def test_identical_results(self, dtype, segm_dtype):
        """
        Test that the results do not depend on the input dtypes.

        The float32 values are exactly representable as float64, so the
        results must agree with those for the same values input as
        float64 to within rounding.
        """
        data, error, background, convolved_data, segm = self.make_inputs()
        data = data.astype(np.float32)
        error = error.astype(np.float32)
        background = background.astype(np.float32)
        convolved_data = convolved_data.astype(np.float32)

        cat_ref = SourceCatalog(
            data.astype(float), SegmentationImage(segm.data.astype(np.intp)),
            error=error.astype(float), background=background.astype(float),
            convolved_data=convolved_data.astype(float))
        cat = SourceCatalog(
            data.astype(dtype),
            SegmentationImage(segm.data.astype(segm_dtype)),
            error=error.astype(dtype), background=background.astype(dtype),
            convolved_data=convolved_data.astype(dtype))

        props_ref = self.numeric_properties(cat_ref)
        props = self.numeric_properties(cat)
        assert len(props) > 60
        self.assert_properties_close(props, props_ref)
        assert_allclose(cat.flux_radius(0.5).value,
                        cat_ref.flux_radius(0.5).value, rtol=self.rtol,
                        atol=0, equal_nan=True)

    def test_mixed_dtypes(self):
        """
        Test float32 data with float64 error and convolved data,
        noncontiguous float32 inputs, and Quantity inputs.
        """
        data, error, _, convolved_data, segm = self.make_inputs()
        data32 = data.astype(np.float32)
        cat_ref = SourceCatalog(data32.astype(float), segm, error=error,
                                convolved_data=convolved_data)
        props_ref = self.numeric_properties(cat_ref)

        cat1 = SourceCatalog(data32, segm, error=error,
                             convolved_data=convolved_data)
        data_fortran = np.asfortranarray(data32)
        assert not data_fortran.flags.c_contiguous
        cat2 = SourceCatalog(data_fortran, segm, error=error,
                             convolved_data=convolved_data)
        cat3 = SourceCatalog(data32 << u.Jy, segm, error=error << u.Jy,
                             convolved_data=convolved_data << u.Jy)
        # Big-endian float32 (e.g., from a FITS file) and float16 values
        # are exactly representable in native float32
        conv32 = convolved_data.astype(np.float32)
        cat_ref2 = SourceCatalog(data32.astype(float), segm,
                                 error=error.astype(np.float16).astype(float),
                                 convolved_data=conv32.astype(float))
        cat4 = SourceCatalog(data32.astype('>f4'), segm,
                             error=error.astype(np.float16),
                             convolved_data=conv32.astype('>f4'))
        self.assert_properties_close(self.numeric_properties(cat4),
                                     self.numeric_properties(cat_ref2))

        for cat in (cat1, cat2, cat3):
            self.assert_properties_close(self.numeric_properties(cat),
                                         props_ref)

    @pytest.mark.thread_unsafe(reason='tracemalloc traces all threads')
    def test_float32_inputs_not_copied(self):
        """
        Test that C-contiguous float32 inputs and an int32 segmentation
        image are used without making full-image float64 copies.
        """
        data, error, _, convolved_data, segm = self.make_inputs(size=512)
        data = data.astype(np.float32)
        error = error.astype(np.float32)
        convolved_data = convolved_data.astype(np.float32)
        segm = SegmentationImage(segm.data.astype(np.int32))
        cat = SourceCatalog(data, segm, error=error,
                            convolved_data=convolved_data)

        tracemalloc.start()
        try:
            start = tracemalloc.get_traced_memory()[0]
            tbl = cat.to_table()
            _ = cat.centroid_win
            _ = cat.centroid_quad
            _ = cat.flux_radius(0.5)
            current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert len(tbl) == cat.n_labels
        # A float64 copy of one image needs 8 bytes per pixel. Only the
        # uint8 mask plane (1 byte per pixel) is kept. The temporary
        # images used for the flags need about 7 bytes per pixel.
        assert current - start < 2 * data.size
        assert peak - start < 8 * data.size

    @pytest.mark.thread_unsafe(reason='tracemalloc traces all threads')
    def test_big_endian_segmentation_image(self):
        """
        Test that a big-endian int32 segmentation image (e.g., read from
        a FITS file) is converted to a native int32 copy, not an intp
        copy.
        """
        data, _, _, _, segm = self.make_inputs(size=512)
        data = data.astype(np.float32)
        segm = SegmentationImage(segm.data.astype('>i4'))
        cat = SourceCatalog(data, segm)

        tracemalloc.start()
        try:
            start = tracemalloc.get_traced_memory()[0]
            _ = cat.segment_flux
            current = tracemalloc.get_traced_memory()[0]
        finally:
            tracemalloc.stop()

        # The native int32 copy needs 4 bytes per pixel and the mask
        # plane 1 byte per pixel. An intp copy would need 8 bytes per
        # pixel.
        assert current - start < 6 * data.size


@pytest.mark.thread_unsafe(reason='unittest.mock.patch affects all threads')
def test_centroid_win_oom_guard(gauss_101_catalog):
    """
    Test that centroid_win returns NaN for sources whose half-light
    radius would require an aperture larger than max_aper_size.
    """
    _data, _segm, cat = gauss_101_catalog

    # Provide a huge half-light radius so the aperture bbox exceeds
    # max_aper_size (max(data.size, 1_000_000) = 1_000_000).
    huge_radius = np.array([200.0]) * u.pix
    with patch.object(type(cat), 'flux_radius', return_value=huge_radius):
        cwin = cat.centroid_win
    # OOM guard should force NaN, which then resets to isophotal
    # centroid (because nan_hl is False)
    assert_allclose(cwin[:, 0], cat.x_centroid)
    assert_allclose(cwin[:, 1], cat.y_centroid)


def test_centroid_win_aperture_mask_mask(centroid_win_data):
    """
    Test centroid_win with aperture_mask_method='mask' to cover the
    ``data_mask = data_mask | segm_mask`` branch.
    """
    data, segment_map, convolved_data = centroid_win_data
    cat = SourceCatalog(data, segment_map, convolved_data=convolved_data,
                        aperture_mask_method='mask')

    # Verify it runs without error and returns finite values for at
    # least the first source
    cwin = cat.centroid_win
    assert cwin.shape == (len(cat), 2)
    assert np.isfinite(cwin[0, 0])


def test_make_scalar(single_source_catalog):
    """
    Test the scalar collapse of method results. A length-1 sequence
    is collapsed for a scalar catalog, a longer sequence is returned
    unchanged, and a multisource catalog never collapses.
    """
    _data, _segm, cat = single_source_catalog
    assert not cat.isscalar
    obj = cat[0]
    assert obj.isscalar

    assert obj._make_scalar([7.0]) == 7.0
    assert obj._make_scalar(np.array([3.0]) << u.pix) == 3.0 * u.pix

    # A sequence that is not length-1 is returned unchanged
    value = [5.0, 6.0]
    assert obj._make_scalar(value) is value

    # A multisource catalog never collapses
    assert cat._make_scalar([7.0]) == [7.0]


@pytest.mark.thread_unsafe(reason='unittest.mock.patch affects all threads')
def test_flux_radius_optimizer_args_oom_guard(gauss_101_catalog):
    """
    Test that _flux_radius_optimizer_args gives a zero pixel count (and
    thus a NaN flux radius) for sources whose max-radius aperture bbox
    exceeds max_aper_size.
    """
    data, segm, cat = gauss_101_catalog

    # Cache kron_photometry normally, then patch
    # _max_circular_kron_radius to return a huge radius that triggers
    # the OOM guard
    _ = cat._kron_photometry
    huge = np.array([2000.0])
    with patch.object(type(cat), '_max_circular_kron_radius',
                      new_callable=lambda: property(lambda _self: huge)):
        cat2 = SourceCatalog(data, segm)
        cat2.__dict__['_kron_photometry'] = cat._kron_photometry
        cat2.__dict__['_max_circular_kron_radius'] = huge
        assert np.all(np.isnan(cat2.flux_radius(0.5)))


def test_flux_radius_optimizer_args_off_image(gauss_101_catalog):
    """
    Test that _flux_radius_optimizer_args gives a zero pixel count (and
    thus a NaN flux radius) for sources whose max-radius aperture bbox
    doesn't overlap the data.
    """
    _data, _segm, cat = gauss_101_catalog

    # Cache kron_photometry, then move the centroid way off-image
    _ = cat._kron_photometry
    off = np.array([500.0])
    cat.__dict__['x_centroid'] = off
    cat.__dict__['y_centroid'] = off
    assert np.all(np.isnan(cat.flux_radius(0.5)))


def test_flux_radius_optimizer_args_center_method(gauss_101_catalog):
    """
    Test _flux_radius_optimizer_args with method='center' to cover the
    center-method branch in the method translation logic.
    """
    _data, _segm, cat = gauss_101_catalog
    cat._aperture_mask_kwargs['flux_radius'] = {'method': 'center'}
    r50 = cat.flux_radius(0.5)
    assert np.isfinite(r50.value[0])


def test_flux_radius_optimizer_args_subpixel_method(gauss_101_catalog):
    """
    Test _flux_optimizer_args with method='subpixel' to cover the
    subpixel-method branch in the method translation logic.
    """
    _data, _segm, cat = gauss_101_catalog
    cat._aperture_mask_kwargs['flux_radius'] = {'method': 'subpixel',
                                                'subpixels': 5}
    r50 = cat.flux_radius(0.5)
    assert np.isfinite(r50.value[0])


@pytest.mark.thread_unsafe(reason='unittest.mock.patch affects all threads')
def test_measured_kron_radius_oom_guard(gauss_101_catalog):
    """
    Test that _measured_kron_radius returns NaN for sources whose
    aperture bounding box exceeds max_size (OOM guard).
    """
    _data, _segm, cat = gauss_101_catalog

    # Patch semimajor_axis to a huge value so the bbox triggers OOM
    huge = np.array([1e6]) << u.pix
    with patch.object(type(cat), 'semimajor_axis',
                      new_callable=lambda: property(lambda _self: huge)):
        assert np.all(np.isnan(cat.kron_radius.value))


def test_measured_kron_radius_off_image(gauss_101_catalog):
    """
    Test that _measured_kron_radius returns NaN for sources whose
    aperture bounding box doesn't overlap the data.
    """
    _data, _segm, cat = gauss_101_catalog

    # Move the centroid off the image
    cat.__dict__['x_centroid'] = np.array([5000.0])
    cat.__dict__['y_centroid'] = np.array([5000.0])
    assert np.all(np.isnan(cat.kron_radius.value))


@pytest.mark.thread_unsafe(reason='unittest.mock.patch affects all threads')
def test_measured_kron_radius_circular_fallback(gauss_101_data):
    """
    Test _measured_kron_radius with the circular aperture fallback when
    semimajor/semiminor sigma are zero (kron_params[2] > 0).
    """
    data, segm = gauss_101_data
    cat = SourceCatalog(data, segm, kron_params=(2.5, 1.4, 5.0))

    # Force semimajor/semiminor to zero to trigger circular fallback.
    # Also patch ellipse_cxx/ellipse_cxy/ellipse_cyy to valid values
    # since the real ones depend on covariance eigenvalues.
    zero = np.array([0.0]) << u.pix
    cxx_val = np.array([1.0]) / (u.pix * u.pix)
    cyy_val = np.array([1.0]) / (u.pix * u.pix)
    cxy_val = np.array([0.0]) / (u.pix * u.pix)
    with (patch.object(type(cat), 'semimajor_axis',
                       new_callable=lambda: property(lambda _self: zero)),
          patch.object(type(cat), 'semiminor_axis',
                       new_callable=lambda: property(lambda _self: zero)),
          patch.object(type(cat), 'ellipse_cxx',
                       new_callable=lambda: property(lambda _self: cxx_val)),
          patch.object(type(cat), 'ellipse_cyy',
                       new_callable=lambda: property(lambda _self: cyy_val)),
          patch.object(type(cat), 'ellipse_cxy',
                       new_callable=lambda: property(lambda _self: cxy_val))):
        kr = cat._measured_kron_radius
        assert np.isfinite(kr[0])


@pytest.mark.thread_unsafe(reason='unittest.mock.patch affects all threads')
def test_measured_kron_radius_circular_no_min_radius(gauss_101_data):
    """
    Test _measured_kron_radius returns NaN for the circular fallback
    when kron_params has only 2 elements (no minimum circular radius).
    """
    data, segm = gauss_101_data
    cat = SourceCatalog(data, segm, kron_params=(2.5, 1.4))

    zero = np.array([0.0]) << u.pix
    cxx_val = np.array([1.0]) / (u.pix * u.pix)
    cyy_val = np.array([1.0]) / (u.pix * u.pix)
    cxy_val = np.array([0.0]) / (u.pix * u.pix)
    with (patch.object(type(cat), 'semimajor_axis',
                       new_callable=lambda: property(lambda _self: zero)),
          patch.object(type(cat), 'semiminor_axis',
                       new_callable=lambda: property(lambda _self: zero)),
          patch.object(type(cat), 'ellipse_cxx',
                       new_callable=lambda: property(lambda _self: cxx_val)),
          patch.object(type(cat), 'ellipse_cyy',
                       new_callable=lambda: property(lambda _self: cyy_val)),
          patch.object(type(cat), 'ellipse_cxy',
                       new_callable=lambda: property(lambda _self: cxy_val))):
        kr = cat._measured_kron_radius
        assert np.all(np.isnan(kr))


def test_centroid_win_err():
    """
    Test that centroid_win_err returns finite 1-sigma position
    errors when an error array is provided.
    """
    g1 = Gaussian2D(1621, 6.29, 10.95, 1.55, 1.29, 0.296706)
    g2 = Gaussian2D(3596, 13.81, 8.29, 1.44, 1.27, 0.628319)
    m = g1 + g2
    yy, xx = np.mgrid[0:21, 0:21]
    data = m(xx, yy)
    noise = make_gaussian_noise(data.shape, mean=0, sigma=65.0, rng=123)
    data += noise

    error = np.full(data.shape, 65.0)
    kernel = make_2dgaussian_kernel(3.0, size=5)
    convolved_data = convolve(data, kernel)
    n_pixels = 10
    finder = SourceFinder(n_pixels=n_pixels)
    threshold = 107.9
    segment_map = finder(convolved_data, threshold)
    cat = SourceCatalog(data, segment_map, convolved_data=convolved_data,
                        error=error, aperture_mask_method='none')

    errors = cat.centroid_win_err
    assert errors.shape == (cat.n_labels, 2)
    # Source 0 converged, so errors should be finite and positive
    assert np.all(np.isfinite(errors[0]))
    assert np.all(errors[0] > 0)
    # Source 1 fell back to the isophotal centroid, so its errors
    # are the isophotal centroid errors
    assert_allclose(cat.centroid_win[1], cat.centroid[1])
    assert_allclose(errors[1], cat.centroid_err[1])


def test_centroid_win_err_no_error():
    """
    Test that centroid_win_err returns NaN when no error array is
    provided.
    """
    g1 = Gaussian2D(1621, 6.29, 10.95, 1.55, 1.29, 0.296706)
    yy, xx = np.mgrid[0:21, 0:21]
    data = g1(xx, yy)

    kernel = make_2dgaussian_kernel(3.0, size=5)
    convolved_data = convolve(data, kernel)
    n_pixels = 10
    segment_map = detect_sources(convolved_data, 50.0, n_pixels)
    cat = SourceCatalog(data, segment_map, convolved_data=convolved_data,
                        aperture_mask_method='none')

    errors = cat.centroid_win_err
    # No error array provided, so errors should be NaN
    assert np.all(np.isnan(errors))


def test_centroid_win_err_scalar():
    """
    Test that centroid_win_err works for scalar (single-source) case.
    """
    g1 = Gaussian2D(1621, 10.0, 10.0, 2.0, 2.0)
    yy, xx = np.mgrid[0:21, 0:21]
    data = g1(xx, yy)
    error = np.full(data.shape, 50.0)

    kernel = make_2dgaussian_kernel(3.0, size=5)
    convolved_data = convolve(data, kernel)
    n_pixels = 10
    segment_map = detect_sources(convolved_data, 50.0, n_pixels)
    cat = SourceCatalog(data, segment_map, convolved_data=convolved_data,
                        error=error, aperture_mask_method='none')

    single = cat[0]
    # Public properties collapse to a single (x, y) pair for a
    # scalar catalog
    errors = single.centroid_win_err
    assert errors.shape == (2,)
    assert np.all(np.isfinite(errors))
    assert np.all(errors > 0)
    assert single.x_centroid_win_err == errors[0]
    assert single.y_centroid_win_err == errors[1]


def test_centroid_win_err_sliced():
    """
    Test that centroid_win_err works on a sliced catalog after
    centroid_win was computed on the parent catalog (regression test
    for a side-effect attribute that was not propagated by slicing).
    """
    g1 = Gaussian2D(1621, 6.29, 10.95, 1.55, 1.29, 0.296706)
    g2 = Gaussian2D(3596, 13.81, 8.29, 1.44, 1.27, 0.628319)
    m = g1 + g2
    yy, xx = np.mgrid[0:21, 0:21]
    data = m(xx, yy)
    noise = make_gaussian_noise(data.shape, mean=0, sigma=65.0, rng=123)
    data += noise

    error = np.full(data.shape, 65.0)
    kernel = make_2dgaussian_kernel(3.0, size=5)
    convolved_data = convolve(data, kernel)
    finder = SourceFinder(n_pixels=10)
    segment_map = finder(convolved_data, 107.9)
    cat = SourceCatalog(data, segment_map, convolved_data=convolved_data,
                        error=error, aperture_mask_method='none')

    # Compute centroid_win on the parent before slicing
    _ = cat.centroid_win
    errors = cat.centroid_win_err
    single = cat[0]
    assert_allclose(single.centroid_win_err, errors[0])
    sub = cat[[1, 0]]
    assert_allclose(sub.centroid_win_err, errors[[1, 0]])


def test_centroid_win_err_peak_pixel_error():
    """
    Test centroid_win_err for a source where nonzero error is limited
    to a single pixel, which makes the propagated error covariance
    nearly singular.

    The pixel-size (1/12) variance term is added to both variances, so
    the errors are finite and nonzero. The source and the errors are
    symmetric, so the two errors are equal.
    """
    data = np.zeros((21, 21))
    data[10, 10] = 10000.0
    data[10, 11] = 50.0
    data[11, 10] = 50.0
    data[10, 9] = 50.0
    data[9, 10] = 50.0

    # Nonzero error only at center pixel, where the propagated
    # position error terms vanish
    error = np.zeros(data.shape)
    error[10, 10] = 10000.0
    segment_data = np.zeros(data.shape, dtype=int)
    segment_data[9:12, 9:12] = 1
    segment_map = SegmentationImage(segment_data)

    convolved_data = data.copy()
    cat = SourceCatalog(data, segment_map, convolved_data=convolved_data,
                        error=error, aperture_mask_method='none')

    errors = np.ravel(cat.centroid_win_err)
    assert np.all(np.isfinite(errors))
    assert np.all(errors > 0)
    assert_allclose(errors[0], errors[1])


def test_array_scalar_catalog():
    """
    Test that ``_array`` restores the source axis of the scalar float
    values of a scalar catalog as an array, with and without a
    detection catalog.
    """
    yy, xx = np.mgrid[0:25, 0:25]
    data = Gaussian2D(100.0, 12.2, 12.6, 2.5, 1.5, 0.7)(xx, yy)
    error = np.full(data.shape, 3.0)
    segment_map = detect_sources(data, 1.0, n_pixels=5)
    cat = SourceCatalog(data, segment_map, error=error)
    cat_det = SourceCatalog(2.0 * data, segment_map, error=error,
                            detection_catalog=cat)

    for scalar in (cat[0], cat_det[0]):
        for name in ('x_centroid_err', 'centroid_err_covariance_xy'):
            value = scalar._array(name)
            assert isinstance(value, np.ndarray)
            assert value.shape == (1,)
            assert value[0] == getattr(scalar, name)

        # Objects that are not numbers are wrapped in a list
        assert scalar._array('sky_centroid') == [None]


def test_centroid_win_err_covariance():
    """
    Test the windowed pixel error covariance. It is symmetric for
    every source, near-zero off-diagonal for a circular source with
    uniform errors, and consistent with centroid_win_err.
    """
    yy, xx = np.mgrid[0:31, 0:31]
    data = Gaussian2D(500.0, 15.2, 15.6, 2.5, 2.5)(xx, yy)
    error = np.full(data.shape, 5.0)
    segment_map = detect_sources(data, 10.0, n_pixels=10)
    cat = SourceCatalog(data, segment_map, convolved_data=data,
                        error=error, aperture_mask_method='none')

    cov = cat.centroid_win_err_covariance
    assert cov.shape == (1, 2, 2)
    assert_allclose(cov[0, 0, 1], cov[0, 1, 0])
    # Circular source, uniform errors: negligible x-y covariance
    assert abs(cov[0, 0, 1]) < 1e-3 * np.sqrt(cov[0, 0, 0]
                                              * cov[0, 1, 1])
    # Errors are the sqrt of the diagonal
    assert_allclose(cat.centroid_win_err[0],
                    np.sqrt((cov[0, 0, 0], cov[0, 1, 1])))


def test_centroid_win_err_covariance_fallback():
    """
    Test that fallback sources use the full isophotal covariance.
    """
    g1 = Gaussian2D(1621, 6.29, 10.95, 1.55, 1.29, 0.296706)
    g2 = Gaussian2D(3596, 13.81, 8.29, 1.44, 1.27, 0.628319)
    yy, xx = np.mgrid[0:21, 0:21]
    data = (g1 + g2)(xx, yy)
    data += make_gaussian_noise(data.shape, mean=0, sigma=65.0, rng=123)
    error = np.full(data.shape, 65.0)
    kernel = make_2dgaussian_kernel(3.0, size=5)
    convolved_data = convolve(data, kernel)
    finder = SourceFinder(n_pixels=10)
    segment_map = finder(convolved_data, 107.9)
    cat = SourceCatalog(data, segment_map,
                        convolved_data=convolved_data, error=error,
                        aperture_mask_method='none')

    # Source 1 falls back to the isophotal centroid (pinned by the
    # existing test_centroid_win_err test)
    assert_allclose(cat.centroid_win[1], cat.centroid[1])
    assert_allclose(cat.centroid_win_err_covariance[1],
                    cat.centroid_err_covariance[1])


def test_centroid_win_err_covariance_xy():
    """
    Test the windowed scalar x-y error covariance against the matrix
    property and the to_table column.
    """
    yy, xx = np.mgrid[0:31, 0:31]
    data = Gaussian2D(500.0, 15.2, 15.6, 2.5, 2.0, 0.3)(xx, yy)
    error = np.full(data.shape, 5.0)
    segment_map = detect_sources(data, 10.0, n_pixels=10)
    cat = SourceCatalog(data, segment_map, convolved_data=data,
                        error=error, aperture_mask_method='none')

    cov = cat.centroid_win_err_covariance
    cov_xy = cat.centroid_win_err_covariance_xy
    assert cov_xy.shape == (1,)
    assert_allclose(cov_xy, cov[:, 0, 1])
    assert cov_xy[0] != 0.0

    single = cat[0]
    assert single.centroid_win_err_covariance.shape == (2, 2)
    assert single.centroid_win_err_covariance_xy == cov_xy[0]

    columns = ['label', 'centroid_win_err_covariance_xy']
    tbl = cat.to_table(columns=columns)
    assert tbl.colnames == columns
    assert_allclose(tbl['centroid_win_err_covariance_xy'], cov_xy)


def test_centroid_err():
    """
    Test that centroid_err returns finite 1-sigma position errors
    when an error array is provided.
    """
    g1 = Gaussian2D(1621, 6.29, 10.95, 1.55, 1.29, 0.296706)
    g2 = Gaussian2D(3596, 13.81, 8.29, 1.44, 1.27, 0.628319)
    m = g1 + g2
    yy, xx = np.mgrid[0:21, 0:21]
    data = m(xx, yy)

    error = np.full(data.shape, 65.0)
    kernel = make_2dgaussian_kernel(3.0, size=5)
    convolved_data = convolve(data, kernel)
    n_pixels = 10
    finder = SourceFinder(n_pixels=n_pixels)
    threshold = 107.9
    segment_map = finder(convolved_data, threshold)
    cat = SourceCatalog(data, segment_map, convolved_data=convolved_data,
                        error=error, aperture_mask_method='none')

    errors = cat.centroid_err
    assert errors.shape == (cat.n_labels, 2)
    # Both sources should have finite, positive errors
    assert np.all(np.isfinite(errors))
    assert np.all(errors > 0)
    # Errors should be small relative to pixel scale for bright sources
    assert np.all(errors < 1.0)


def test_centroid_err_no_error():
    """
    Test that centroid_err returns NaN when no error array is
    provided.
    """
    g1 = Gaussian2D(1621, 10.0, 10.0, 2.0, 2.0)
    yy, xx = np.mgrid[0:21, 0:21]
    data = g1(xx, yy)

    kernel = make_2dgaussian_kernel(3.0, size=5)
    convolved_data = convolve(data, kernel)
    n_pixels = 10
    segment_map = detect_sources(convolved_data, 50.0, n_pixels)
    cat = SourceCatalog(data, segment_map, convolved_data=convolved_data,
                        aperture_mask_method='none')

    errors = cat.centroid_err
    assert np.all(np.isnan(errors))


def test_centroid_err_scalar():
    """
    Test that centroid_err works for a scalar (single-source) case.
    """
    g1 = Gaussian2D(1621, 10.0, 10.0, 2.0, 2.0)
    yy, xx = np.mgrid[0:21, 0:21]
    data = g1(xx, yy)
    error = np.full(data.shape, 50.0)

    kernel = make_2dgaussian_kernel(3.0, size=5)
    convolved_data = convolve(data, kernel)
    n_pixels = 10
    segment_map = detect_sources(convolved_data, 50.0, n_pixels)
    cat = SourceCatalog(data, segment_map, convolved_data=convolved_data,
                        error=error, aperture_mask_method='none')

    single = cat[0]
    # Public properties collapse to a single (x, y) pair for a
    # scalar catalog
    errors = single.centroid_err
    assert errors.shape == (2,)
    assert np.all(np.isfinite(errors))
    assert np.all(errors > 0)
    assert single.x_centroid_err == errors[0]
    assert single.y_centroid_err == errors[1]


def test_centroid_err_singularity():
    """
    Test that the singularity correction in centroid_err is applied to
    a point-like source.

    The error is nonzero only at the centroid pixel, so the propagated
    error covariance is zero apart from rounding. Both error variances
    are raised to the floor ``sum(sigma**2) / (12 F**2)``, which is
    1/12 here because the error equals the flux.
    """
    data = np.zeros((11, 11))
    data[5, 5] = 10000.0
    data[5, 6] = 1e-10  # tiny asymmetry to shift centroid

    error = np.zeros(data.shape)
    error[5, 5] = 10000.0
    segment_data = np.zeros(data.shape, dtype=int)
    segment_data[4:7, 4:7] = 1
    segment_map = SegmentationImage(segment_data)

    convolved_data = data.copy()
    cat = SourceCatalog(data, segment_map, convolved_data=convolved_data,
                        error=error, aperture_mask_method='none')

    assert cat.flags & SEGMENTATION_FLAGS.SINGULAR_COVARIANCE
    assert_allclose(np.ravel(cat.centroid_err), np.sqrt(1 / 12))


def test_centroid_err_thin_source():
    """
    Test that the singularity correction in centroid_err is applied to
    a thin source that is unresolved along only its minor axis.

    The shape covariance determinant of this source exceeds
    ``(1/12)**2`` because of its long major axis. The pixel errors are
    concentrated in the bright row, so the error covariance matrix is
    nearly singular along ``y``. Only the error along ``y`` is raised to
    the floor. The error along the resolved x-axis is unchanged.
    """
    data = np.zeros((15, 25))
    data[7, 5:20] = 99.5
    data[8, 5:20] = 0.5
    error = np.full(data.shape, 1.0e-3)
    error[7, :] = 1.0
    segment_data = np.zeros(data.shape, dtype=int)
    segment_data[7:9, 5:20] = 1
    cat = SourceCatalog(data, SegmentationImage(segment_data), error=error)

    assert cat.flags & SEGMENTATION_FLAGS.SINGULAR_COVARIANCE
    flux = np.sum(data)
    err_sum_norm = np.sum(error[7:9, 5:20]**2) / (12.0 * flux**2)
    x_err, y_err = np.ravel(cat.centroid_err)
    assert_allclose(y_err, np.sqrt(err_sum_norm))

    # The x centroid is at the center of the 15-pixel rows, so the sum
    # of (x - x_centroid)**2 over one row is 280
    x_var = 280.0 * (1.0 + 1.0e-6) / flux**2
    assert_allclose(x_err, np.sqrt(x_var))


def test_centroid_err_resolved_source_singular_error():
    """
    Test that the singularity correction in centroid_err depends on the
    error covariance and not on the source shape.

    The source is well resolved, but the error is nonzero only in the
    row of the centroid. The propagated error covariance is singular
    along ``y``, so the error along ``y`` is raised to the floor. The
    error along ``x`` is unchanged.
    """
    yy, xx = np.mgrid[:21, :21]
    data = 100.0 * np.exp(-((xx - 10)**2 + (yy - 10)**2) / (2 * 2.0**2))
    error = np.zeros(data.shape)
    error[10, :] = 1.0
    segment_data = (data > 1.0).astype(int)
    cat = SourceCatalog(data, SegmentationImage(segment_data), error=error)

    assert not cat.flags & SEGMENTATION_FLAGS.SINGULAR_COVARIANCE
    segment = segment_data.astype(bool)
    flux = np.sum(data[segment])
    err_sum = np.sum(error[segment]**2)
    x_offsets = xx[10][segment[10]] - 10.0
    x_err, y_err = np.ravel(cat.centroid_err)
    assert_allclose(y_err, np.sqrt(err_sum / (12.0 * flux**2)))
    assert_allclose(x_err, np.sqrt(np.sum(x_offsets**2) / flux**2))


def test_centroid_err_tilted_line():
    """
    Test the singularity correction for a tilted line that is one pixel
    wide, which changes the off-diagonal error covariance term.

    The propagated error covariance has rank 1 along the line. With a
    uniform flux ``f`` and error ``sigma`` on nine pixels, its elements
    are all ``60 sigma**2 / F**2``, where 60 is the sum of the squared
    pixel offsets and ``F = 9 f``. The error variance across the line
    is raised from zero to the floor ``9 sigma**2 / (12 F**2)``, and the
    error variance along the line is unchanged.
    """
    flux_pix = 10.0
    sigma = 2.0
    data = np.zeros((15, 15))
    error = np.zeros(data.shape)
    segment_data = np.zeros(data.shape, dtype=int)
    for i in range(9):
        data[3 + i, 3 + i] = flux_pix
        error[3 + i, 3 + i] = sigma
        segment_data[3 + i, 3 + i] = 1
    cat = SourceCatalog(data, SegmentationImage(segment_data), error=error)

    scale = sigma**2 / (9 * flux_pix)**2
    floor = 9.0 / 12.0
    expected = scale * np.array([[60.0 + floor / 2, 60.0 - floor / 2],
                                 [60.0 - floor / 2, 60.0 + floor / 2]])
    cov = cat.centroid_err_covariance[0]
    assert_allclose(cov, expected)
    assert_allclose(np.linalg.eigvalsh(cov), scale * np.array([floor, 120.0]))
    assert_allclose(np.ravel(cat.centroid_err),
                    np.sqrt(scale * (60.0 + floor / 2)))


def test_centroid_err_formula():
    """
    Test that centroid_err matches the analytic error-propagation
    formula, Var(x_c) = sum(sigma_i^2 * (x_i - x_c)^2) / F^2, for a
    nonsingular source (this is also the SourceExtractor and SEP
    formula).
    """
    yy, xx = np.mgrid[0:25, 0:25]
    data = Gaussian2D(100.0, 12.2, 12.6, 2.5, 2.5)(xx, yy)
    error = np.full(data.shape, 3.0)

    segment_data = np.zeros(data.shape, dtype=int)
    segment_data[6:20, 6:20] = 1
    segment_map = SegmentationImage(segment_data)
    cat = SourceCatalog(data, segment_map, convolved_data=data,
                        error=error, aperture_mask_method='none')

    mask = segment_data == 1
    flux = np.sum(data[mask])
    xcen = np.sum(data[mask] * xx[mask]) / flux
    ycen = np.sum(data[mask] * yy[mask]) / flux
    var_x = np.sum(error[mask]**2 * (xx[mask] - xcen)**2) / flux**2
    var_y = np.sum(error[mask]**2 * (yy[mask] - ycen)**2) / flux**2

    errors = cat.centroid_err
    assert_allclose(cat.centroid[0], (xcen, ycen))
    assert_allclose(errors[0], np.sqrt((var_x, var_y)))


def test_centroid_err_zero_flux():
    """
    Test that centroid_err returns NaN when the convolved data
    total flux is zero within the segment (total_flux <= 0 branch).
    """
    data = np.ones((11, 11))
    # convolved_data has zero flux in the segment region
    convolved_data = np.zeros((11, 11))
    error = np.full(data.shape, 10.0)

    segment_data = np.zeros(data.shape, dtype=int)
    segment_data[4:7, 4:7] = 1
    segment_map = SegmentationImage(segment_data)

    cat = SourceCatalog(data, segment_map, convolved_data=convolved_data,
                        error=error, aperture_mask_method='none')

    errors = cat.centroid_err
    assert np.all(np.isnan(errors))


def test_centroid_err_columns():
    """
    Test the x/y centroid error properties and their use as to_table
    columns.
    """
    g1 = Gaussian2D(1621, 6.29, 10.95, 1.55, 1.29, 0.296706)
    g2 = Gaussian2D(3596, 13.81, 8.29, 1.44, 1.27, 0.628319)
    m = g1 + g2
    yy, xx = np.mgrid[0:21, 0:21]
    data = m(xx, yy)

    error = np.full(data.shape, 65.0)
    kernel = make_2dgaussian_kernel(3.0, size=5)
    convolved_data = convolve(data, kernel)
    finder = SourceFinder(n_pixels=10)
    segment_map = finder(convolved_data, 107.9)
    cat = SourceCatalog(data, segment_map, convolved_data=convolved_data,
                        error=error, aperture_mask_method='none')

    assert_allclose(cat.x_centroid_err, cat.centroid_err[:, 0])
    assert_allclose(cat.y_centroid_err, cat.centroid_err[:, 1])
    assert_allclose(cat.x_centroid_win_err, cat.centroid_win_err[:, 0])
    assert_allclose(cat.y_centroid_win_err, cat.centroid_win_err[:, 1])

    columns = ['label', 'x_centroid_err', 'y_centroid_err',
               'x_centroid_win_err', 'y_centroid_win_err']
    tbl = cat.to_table(columns=columns)
    assert tbl.colnames == columns
    assert_allclose(tbl['x_centroid_err'], cat.x_centroid_err)
    assert_allclose(tbl['y_centroid_win_err'], cat.y_centroid_win_err)


def test_centroid_err_covariance():
    """
    Test that the isophotal pixel error covariance matches the analytic
    formulas, including the off-diagonal term cov = sum(sigma^2 * (x -
    xc) * (y - yc)) / F^2.
    """
    yy, xx = np.mgrid[0:25, 0:25]
    data = Gaussian2D(100.0, 12.2, 12.6, 2.5, 1.5, 0.7)(xx, yy)
    error = np.full(data.shape, 3.0)

    segment_data = np.zeros(data.shape, dtype=int)
    segment_data[4:22, 4:22] = 1
    segment_map = SegmentationImage(segment_data)
    cat = SourceCatalog(data, segment_map, convolved_data=data,
                        error=error, aperture_mask_method='none')

    cov = cat.centroid_err_covariance
    assert cov.shape == (1, 2, 2)
    assert_allclose(cov[0, 0, 1], cov[0, 1, 0])

    mask = segment_data == 1
    flux = np.sum(data[mask])
    xcen = np.sum(data[mask] * xx[mask]) / flux
    ycen = np.sum(data[mask] * yy[mask]) / flux
    var_x = np.sum(error[mask]**2 * (xx[mask] - xcen)**2) / flux**2
    var_y = np.sum(error[mask]**2 * (yy[mask] - ycen)**2) / flux**2
    cov_xy = np.sum(error[mask]**2 * (xx[mask] - xcen)
                    * (yy[mask] - ycen)) / flux**2
    assert_allclose(cov[0], [[var_x, cov_xy], [cov_xy, var_y]])

    # The public property is the sqrt of the diagonal
    assert_allclose(cat.centroid_err[0], np.sqrt((var_x, var_y)))


def test_centroid_err_covariance_no_error():
    """
    Test that the covariance is NaN when error is not input.
    """
    data = np.ones((11, 11))
    data[5, 5] = 10.0
    segment_data = np.zeros(data.shape, dtype=int)
    segment_data[4:7, 4:7] = 1
    segment_map = SegmentationImage(segment_data)
    cat = SourceCatalog(data, segment_map, convolved_data=data,
                        aperture_mask_method='none')
    assert np.all(np.isnan(cat.centroid_err_covariance))


def test_centroid_err_covariance_xy():
    """
    Test the scalar x-y error covariance against the matrix property,
    the scalar-catalog collapse, and the to_table column.
    """
    yy, xx = np.mgrid[0:25, 0:25]
    data = Gaussian2D(100.0, 12.2, 12.6, 2.5, 1.5, 0.7)(xx, yy)
    error = np.full(data.shape, 3.0)

    segment_data = np.zeros(data.shape, dtype=int)
    segment_data[4:22, 4:22] = 1
    segment_map = SegmentationImage(segment_data)
    cat = SourceCatalog(data, segment_map, convolved_data=data,
                        error=error, aperture_mask_method='none')

    cov = cat.centroid_err_covariance
    cov_xy = cat.centroid_err_covariance_xy
    assert cov_xy.shape == (1,)
    assert_allclose(cov_xy, cov[:, 0, 1])
    assert cov_xy[0] != 0.0

    single = cat[0]
    assert single.centroid_err_covariance.shape == (2, 2)
    assert single.centroid_err_covariance_xy == cov_xy[0]

    columns = ['label', 'centroid_err_covariance_xy']
    tbl = cat.to_table(columns=columns)
    assert tbl.colnames == columns
    assert_allclose(tbl['centroid_err_covariance_xy'], cov_xy)


def _quad_peak(box):
    """
    Solve for the peak of a quadratic fit to a 3x3 box.

    This is an independent implementation (via lstsq) used to
    numerically validate the centroid_quad error propagation.
    """
    yy, xx = np.mgrid[0:3, 0:3]
    design = np.column_stack([np.ones(9), xx.ravel(), yy.ravel(),
                              (xx * yy).ravel(), (xx**2).ravel(),
                              (yy**2).ravel()])
    c = np.linalg.lstsq(design, box.ravel(), rcond=None)[0]
    det = 4.0 * c[4] * c[5] - c[3]**2
    xm = (c[2] * c[3] - 2.0 * c[5] * c[1]) / det
    ym = (c[1] * c[3] - 2.0 * c[4] * c[2]) / det
    return np.array([xm, ym])


def test_centroid_quad_err():
    """
    Test that centroid_quad_err matches a numerical-Jacobian error
    propagation through the quadratic peak fit.
    """
    yy, xx = np.mgrid[0:25, 0:25]
    data = Gaussian2D(100.0, 12.2, 12.6, 2.0, 1.5, 0.5)(xx, yy)
    rng = np.random.default_rng(42)
    error = rng.uniform(1.0, 3.0, data.shape)

    segment_data = np.zeros(data.shape, dtype=int)
    segment_data[6:20, 6:20] = 1
    segment_map = SegmentationImage(segment_data)
    cat = SourceCatalog(data, segment_map, convolved_data=data,
                        error=error, aperture_mask_method='none')

    # The peak pixel is at (12, 13) and the 3x3 fit box lies fully
    # within the segment, so no masked pixels are involved
    yidx, xidx = 13, 12
    box = data[yidx - 1:yidx + 2, xidx - 1:xidx + 2].copy()
    box_err = error[yidx - 1:yidx + 2, xidx - 1:xidx + 2].ravel()

    eps = 1e-6
    jacobian = np.zeros((2, 9))
    for i in range(9):
        box_p = box.ravel().copy()
        box_p[i] += eps
        box_m = box.ravel().copy()
        box_m[i] -= eps
        jacobian[:, i] = (_quad_peak(box_p) - _quad_peak(box_m)) / (2 * eps)
    var_expected = np.sum(jacobian**2 * box_err**2, axis=1)

    errors = cat.centroid_quad_err
    assert errors.shape == (1, 2)
    assert_allclose(errors[0], np.sqrt(var_expected), rtol=1e-6)
    assert_allclose(cat.x_centroid_quad_err, errors[:, 0])
    assert_allclose(cat.y_centroid_quad_err, errors[:, 1])


def test_centroid_quad_err_no_error():
    """
    Test that centroid_quad_err is NaN when no error array is input.
    """
    yy, xx = np.mgrid[0:25, 0:25]
    data = Gaussian2D(100.0, 12.2, 12.6, 2.0, 2.0)(xx, yy)
    segment_data = np.zeros(data.shape, dtype=int)
    segment_data[6:20, 6:20] = 1
    segment_map = SegmentationImage(segment_data)
    cat = SourceCatalog(data, segment_map, convolved_data=data,
                        aperture_mask_method='none')
    assert np.all(np.isfinite(cat.centroid_quad))
    assert np.all(np.isnan(cat.centroid_quad_err))


def test_centroid_quad_err_fallback():
    """
    Test that sources where the quadratic centroid fell back to the
    isophotal centroid have the isophotal centroid errors.
    """
    # A 2x2 segment is too small for the 3x3 quadratic fit, so the
    # centroid falls back to the isophotal centroid
    data = np.ones((11, 11))
    data[5, 5] = 10.0
    error = np.full(data.shape, 1.0)
    segment_data = np.zeros(data.shape, dtype=int)
    segment_data[5:7, 5:7] = 1
    segment_map = SegmentationImage(segment_data)
    cat = SourceCatalog(data, segment_map, convolved_data=data,
                        error=error, aperture_mask_method='none')

    assert_allclose(cat.centroid_quad, cat.centroid)
    assert_allclose(cat.centroid_quad_err, cat.centroid_err)


def test_centroid_quad_peak_at_edge():
    """
    Test that a source whose maximum value is at the edge of the
    cutout has the isophotal centroid and its errors.
    """
    # Monotonic gradient: the maximum is at the segment cutout edge
    yy, xx = np.mgrid[0:11, 0:11]
    data = (xx + yy).astype(float)
    error = np.full(data.shape, 1.0)
    segment_data = np.zeros(data.shape, dtype=int)
    segment_data[3:8, 3:8] = 1
    segment_map = SegmentationImage(segment_data)
    cat = SourceCatalog(data, segment_map, convolved_data=data,
                        error=error, aperture_mask_method='none')

    assert cat.centroid_quad_fallback
    assert_equal(cat.centroid_quad, cat.centroid)
    assert_equal(cat.cutout_centroid_quad, cat.cutout_centroid)
    assert np.all(np.isfinite(cat.centroid_quad_err))
    assert_equal(cat.centroid_quad_err, cat.centroid_err)
    assert_equal(cat.centroid_quad_err_covariance,
                 cat.centroid_err_covariance)


def test_centroid_quad_err_columns():
    """
    Test the quadratic centroid error properties as to_table columns
    and the scalar-catalog collapse.
    """
    g1 = Gaussian2D(1621, 6.29, 10.95, 1.55, 1.29, 0.296706)
    g2 = Gaussian2D(3596, 13.81, 8.29, 1.44, 1.27, 0.628319)
    yy, xx = np.mgrid[0:21, 0:21]
    data = (g1 + g2)(xx, yy)
    error = np.full(data.shape, 65.0)
    kernel = make_2dgaussian_kernel(3.0, size=5)
    convolved_data = convolve(data, kernel)
    finder = SourceFinder(n_pixels=10)
    segment_map = finder(convolved_data, 107.9)
    cat = SourceCatalog(data, segment_map, convolved_data=convolved_data,
                        error=error, aperture_mask_method='none')

    columns = ['label', 'x_centroid_quad_err', 'y_centroid_quad_err']
    tbl = cat.to_table(columns=columns)
    assert tbl.colnames == columns
    assert_allclose(tbl['x_centroid_quad_err'], cat.x_centroid_quad_err)

    single = cat[0]
    errors = single.centroid_quad_err
    assert errors.shape == (2,)
    assert single.x_centroid_quad_err == errors[0]
    assert single.y_centroid_quad_err == errors[1]


def test_centroid_quad_err_covariance():
    """
    Test the quadratic-centroid error covariance against a
    numerical-Jacobian propagation (cov = sum(Jx * Jy * sigma^2)).
    """
    yy, xx = np.mgrid[0:25, 0:25]
    data = Gaussian2D(100.0, 12.2, 12.6, 2.0, 1.5, 0.5)(xx, yy)
    rng = np.random.default_rng(42)
    error = rng.uniform(1.0, 3.0, data.shape)

    segment_data = np.zeros(data.shape, dtype=int)
    segment_data[6:20, 6:20] = 1
    segment_map = SegmentationImage(segment_data)
    cat = SourceCatalog(data, segment_map, convolved_data=data,
                        error=error, aperture_mask_method='none')

    cov = cat.centroid_quad_err_covariance
    assert cov.shape == (1, 2, 2)
    assert_allclose(cov[0, 0, 1], cov[0, 1, 0])

    # Numerical Jacobian over the 3x3 box around the peak pixel
    # (12, 13), reusing the independent _quad_peak helper defined
    # earlier in this test module
    yidx, xidx = 13, 12
    box = data[yidx - 1:yidx + 2, xidx - 1:xidx + 2]
    box_err = error[yidx - 1:yidx + 2, xidx - 1:xidx + 2].ravel()
    eps = 1e-6
    jacobian = np.zeros((2, 9))
    for i in range(9):
        bp = box.ravel().copy()
        bp[i] += eps
        bm = box.ravel().copy()
        bm[i] -= eps
        jacobian[:, i] = (_quad_peak(bp) - _quad_peak(bm)) / (2 * eps)
    var_expected = np.sum(jacobian**2 * box_err**2, axis=1)
    cov_expected = np.sum(jacobian[0] * jacobian[1] * box_err**2)
    assert_allclose(cov[0],
                    [[var_expected[0], cov_expected],
                     [cov_expected, var_expected[1]]], rtol=1e-6)


def test_centroid_quad_err_covariance_fallback():
    """
    Test that quad fallback sources use the isophotal covariance.
    """
    data = np.ones((11, 11))
    data[5, 5] = 10.0
    error = np.full(data.shape, 1.0)
    segment_data = np.zeros(data.shape, dtype=int)
    segment_data[5:7, 5:7] = 1
    segment_map = SegmentationImage(segment_data)
    cat = SourceCatalog(data, segment_map, convolved_data=data,
                        error=error, aperture_mask_method='none')
    assert_allclose(cat.centroid_quad, cat.centroid)
    assert_allclose(cat.centroid_quad_err_covariance,
                    cat.centroid_err_covariance)


def test_centroid_quad_err_covariance_xy():
    """
    Test the quadratic scalar x-y error covariance against the matrix
    property and the to_table column.
    """
    yy, xx = np.mgrid[0:25, 0:25]
    data = Gaussian2D(100.0, 12.2, 12.6, 2.0, 1.5, 0.5)(xx, yy)
    rng = np.random.default_rng(42)
    error = rng.uniform(1.0, 3.0, data.shape)

    segment_data = np.zeros(data.shape, dtype=int)
    segment_data[6:20, 6:20] = 1
    segment_map = SegmentationImage(segment_data)
    cat = SourceCatalog(data, segment_map, convolved_data=data,
                        error=error, aperture_mask_method='none')

    cov = cat.centroid_quad_err_covariance
    cov_xy = cat.centroid_quad_err_covariance_xy
    assert cov_xy.shape == (1,)
    assert_allclose(cov_xy, cov[:, 0, 1])
    assert cov_xy[0] != 0.0

    single = cat[0]
    assert single.centroid_quad_err_covariance.shape == (2, 2)
    assert single.centroid_quad_err_covariance_xy == cov_xy[0]

    columns = ['label', 'centroid_quad_err_covariance_xy']
    tbl = cat.to_table(columns=columns)
    assert tbl.colnames == columns
    assert_allclose(tbl['centroid_quad_err_covariance_xy'], cov_xy)


def test_sky_covariance():
    """
    Test the pixel-to-sky error covariance transport against a
    hand-rotated covariance for a rotated TAN WCS.
    """
    theta_deg = 30.0
    scale = 0.25  # arcsec / pixel
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crpix = [10.0, 10.0]
    wcs.wcs.crval = [150.0, 30.0]
    theta = np.deg2rad(theta_deg)
    cd = (scale / 3600.0) * np.array([[-np.cos(theta), np.sin(theta)],
                                      [np.sin(theta), np.cos(theta)]])
    wcs.wcs.cd = cd

    data = np.zeros((21, 21))
    data[9:12, 9:12] = 10.0
    segment_map = SegmentationImage((data > 0).astype(int))
    cat = SourceCatalog(data, segment_map, wcs=wcs)

    pix_cov = np.array([[[0.04, 0.01], [0.01, 0.09]]])
    xycen = np.array([[10.0, 10.0]])
    sky_cov_out = cat._sky_covariance(pix_cov, xycen)
    assert sky_cov_out.unit == u.arcsec**2

    # Reference: compare against the vectorized Jacobian helper
    # directly (transport identity), and check the isotropic invariant
    # trace(sky_cov) = scale^2 * trace(pix_cov)
    jac = compute_pixel_to_sky_jacobians(wcs, xycen[:, 0],
                                         xycen[:, 1])
    sky_cov = jac[0] @ pix_cov[0] @ jac[0].T
    assert_allclose(sky_cov_out.to_value('arcsec2')[0], sky_cov)
    assert_allclose(np.trace(sky_cov),
                    scale**2 * np.trace(pix_cov[0]), rtol=1e-3)

    # NaN positions give NaN covariances
    xycen_nan = np.array([[np.nan, np.nan]])
    sky_cov_nan = cat._sky_covariance(pix_cov, xycen_nan)
    assert np.all(np.isnan(sky_cov_nan.value))


def test_sky_centroid_err():
    """
    Test the sky centroid error properties for all three centroid
    flavors: shapes, units, axis views, and consistency with the pixel
    errors for an axis-aligned WCS at dec=0.
    """
    scale = 0.5  # arcsec / pixel
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crpix = [15.0, 15.0]
    wcs.wcs.crval = [150.0, 0.0]
    wcs.wcs.cd = (scale / 3600.0) * np.array([[-1.0, 0.0],
                                              [0.0, 1.0]])

    yy, xx = np.mgrid[0:31, 0:31]
    data = Gaussian2D(500.0, 15.2, 15.6, 2.5, 2.0, 0.3)(xx, yy)
    error = np.full(data.shape, 5.0)
    segment_map = detect_sources(data, 10.0, n_pixels=10)
    cat = SourceCatalog(data, segment_map, convolved_data=data,
                        error=error, wcs=wcs,
                        aperture_mask_method='none')

    for prefix, pix_err in (('sky_centroid', cat.centroid_err),
                            ('sky_centroid_win',
                             cat.centroid_win_err),
                            ('sky_centroid_quad',
                             cat.centroid_quad_err)):
        sky_err = getattr(cat, f'{prefix}_err')
        assert sky_err.unit == u.arcsec
        assert sky_err.shape == (1, 2)
        # Axis-aligned WCS at dec=0: sky error = scale * pixel error
        assert_allclose(sky_err.to_value('arcsec')[0],
                        scale * pix_err[0], rtol=1e-3)
        assert_allclose(getattr(cat, f'{prefix}_lon_err'),
                        sky_err[:, 0])
        assert_allclose(getattr(cat, f'{prefix}_lat_err'),
                        sky_err[:, 1])


@pytest.mark.parametrize('wcs_type', [
    'fits',
    pytest.param('gwcs', marks=pytest.mark.skipif(
        not HAS_GWCS, reason='gwcs is required'))])
@pytest.mark.parametrize('prefix', ['centroid', 'centroid_win',
                                    'centroid_quad'])
def test_sky_centroid_err_matches_pixel_to_sky_covariance(prefix, wcs_type):
    """
    Test that the sky centroid error covariance matrices and errors
    match those from the public `pixel_to_sky_covariance` function
    for the same centroids and pixel error covariance matrices.

    The WCS is rotated, so the x and y errors mix on the sky and the
    comparison also checks that the x-y error covariance is used. The
    gwcs bounding box excludes a border of the image, so the matrices
    of the sources outside it must be NaN in both.
    """
    data = make_100gaussians_image()
    if wcs_type == 'fits':
        wcs = make_wcs(data.shape, position_angle=60 * u.deg)
    else:
        wcs = make_gwcs(data.shape, position_angle=60 * u.deg)
        ny, nx = data.shape
        wcs.bounding_box = ((9.5, nx - 10.5), (9.5, ny - 10.5))
    error = np.full(data.shape, 2.0)
    segment_map = detect_sources(data, 15.0, n_pixels=10)
    cat = SourceCatalog(data, segment_map, error=error, wcs=wcs)

    xycen = getattr(cat, prefix)
    pix_cov = getattr(cat, f'{prefix}_err_covariance')
    x_err = np.sqrt(pix_cov[:, 0, 0])
    y_err = np.sqrt(pix_cov[:, 1, 1])
    xy_cov = pix_cov[:, 0, 1]

    # The sources must have correlated x and y errors for the test to
    # check that the covariance is used.
    finite = np.isfinite(xy_cov)
    assert np.count_nonzero(finite) > 10
    assert np.any(np.abs(xy_cov[finite])
                  > 0.1 * x_err[finite] * y_err[finite])

    expected = pixel_to_sky_covariance(wcs, xycen[:, 0], xycen[:, 1],
                                       pix_cov)
    sky_cov = getattr(cat, f'sky_{prefix}_err_covariance')

    # The absolute tolerance allows for the rounding of off-diagonal
    # elements that are much smaller than the variances.
    expected_values = expected.to_value(u.arcsec**2)
    atol = 1e-12 * np.nanmax(expected_values)
    assert_allclose(sky_cov.to_value(u.arcsec**2), expected_values,
                    rtol=1e-12, atol=atol)
    sky_err = getattr(cat, f'sky_{prefix}_err')
    expected_err = np.sqrt(expected[:, (0, 1), (0, 1)])
    assert_allclose(sky_err.to_value(u.arcsec),
                    expected_err.to_value(u.arcsec), rtol=1e-12)

    if wcs_type == 'gwcs':
        outside = ~np.isfinite(wcs.pixel_to_world_values(xycen[:, 0],
                                                         xycen[:, 1])[0])
        assert np.any(outside)
        assert np.all(np.isnan(sky_err[outside]))
        assert np.all(np.isfinite(sky_err[~outside & finite]))


@pytest.fixture
def gwcs_bounding_box_catalog():
    """
    A catalog with a gwcs whose bounding box excludes a border of the
    image, so that some sources have centroids outside of it.
    """
    data = make_100gaussians_image()
    wcs = make_gwcs(data.shape, position_angle=60 * u.deg)
    ny, nx = data.shape
    wcs.bounding_box = ((9.5, nx - 10.5), (9.5, ny - 10.5))
    error = np.full(data.shape, 2.0)
    segment_map = detect_sources(data, 15.0, n_pixels=10)
    return SourceCatalog(data, segment_map, error=error, wcs=wcs)


@pytest.mark.skipif(not HAS_GWCS, reason='gwcs is required')
@pytest.mark.parametrize('prefix', ['centroid', 'centroid_win',
                                    'centroid_quad', 'centroid_adaptive'])
def test_sky_centroid_err_gwcs_bounding_box(gwcs_bounding_box_catalog,
                                            prefix):
    """
    Test that the sky centroid errors are NaN for a centroid outside the
    bounding box of a gwcs, where the sky centroid is also NaN.
    """
    cat = gwcs_bounding_box_catalog
    xycen = getattr(cat, prefix)
    pix_cov = getattr(cat, f'{prefix}_err_covariance')
    finite = (np.all(np.isfinite(xycen), axis=1)
              & np.all(np.isfinite(pix_cov), axis=(1, 2)))
    outside = finite & np.isnan(getattr(cat, f'sky_{prefix}').ra.deg)
    inside = finite & ~outside
    assert np.any(outside)
    assert np.any(inside)

    sky_err = getattr(cat, f'sky_{prefix}_err')
    sky_cov = getattr(cat, f'sky_{prefix}_err_covariance')
    assert np.all(np.isnan(sky_err[outside]))
    assert np.all(np.isnan(sky_cov[outside]))
    assert np.all(np.isfinite(sky_err[inside]))
    assert np.all(np.isfinite(sky_cov[inside]))


@pytest.mark.skipif(not HAS_GWCS, reason='gwcs is required')
@pytest.mark.parametrize('suffix', ['', '_adaptive'])
def test_sky_orientation_gwcs_bounding_box(gwcs_bounding_box_catalog,
                                           suffix):
    """
    Test that the sky orientation is NaN for a centroid outside the
    bounding box of a gwcs, where the sky centroid is also NaN.
    """
    cat = gwcs_bounding_box_catalog
    orientation = getattr(cat, f'orientation{suffix}')
    sky_centroid = getattr(cat, f'sky_centroid{suffix}')
    finite = np.isfinite(orientation)
    outside = finite & np.isnan(sky_centroid.ra.deg)
    inside = finite & ~outside
    assert np.any(outside)
    assert np.any(inside)

    sky_orientation = getattr(cat, f'sky_orientation{suffix}')
    assert np.all(np.isnan(sky_orientation[outside]))
    assert np.all(np.isfinite(sky_orientation[inside]))


def test_sky_centroid_err_no_wcs():
    """
    Test that the sky error properties are None without a wcs.
    """
    data = np.zeros((11, 11))
    data[4:7, 4:7] = 10.0
    segment_map = SegmentationImage((data > 0).astype(int))
    error = np.ones(data.shape)
    cat = SourceCatalog(data, segment_map, error=error)

    names = []
    for prefix in ('sky_centroid', 'sky_centroid_win',
                   'sky_centroid_quad'):
        names.extend([f'{prefix}_err', f'{prefix}_lon_err',
                      f'{prefix}_lat_err', f'{prefix}_err_covariance',
                      f'{prefix}_err_covariance_lon_lat'])
    for name in names:
        # A length-1 (nonscalar) catalog returns an array of None
        value = getattr(cat, name)
        assert np.all(value == np.array(None))
        # A scalar catalog collapses to a single None
        assert getattr(cat[0], name) is None


def test_sky_centroid_err_columns():
    """
    Test sky error columns in to_table and the scalar collapse.
    """
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crpix = [15.0, 15.0]
    wcs.wcs.crval = [150.0, 20.0]
    wcs.wcs.cd = (0.5 / 3600.0) * np.array([[-1.0, 0.0],
                                            [0.0, 1.0]])

    yy, xx = np.mgrid[0:31, 0:31]
    data = Gaussian2D(500.0, 15.2, 15.6, 2.5, 2.5)(xx, yy)
    error = np.full(data.shape, 5.0)
    segment_map = detect_sources(data, 10.0, n_pixels=10)
    cat = SourceCatalog(data, segment_map, convolved_data=data,
                        error=error, wcs=wcs,
                        aperture_mask_method='none')

    columns = ['label', 'sky_centroid_lon_err', 'sky_centroid_lat_err']
    tbl = cat.to_table(columns=columns)
    assert tbl.colnames == columns
    assert tbl['sky_centroid_lon_err'].unit == u.arcsec

    single = cat[0]
    sky_err = single.sky_centroid_err
    assert sky_err.shape == (2,)
    assert single.sky_centroid_lon_err == sky_err[0]


def test_sky_centroid_err_covariance():
    """
    Test the sky centroid error covariance properties for a rotated
    WCS, for the isophotal, windowed, and quadratic centroids.

    A rotation and a uniform pixel scale keep the eigenvalues of the
    covariance, scaled by the square of the pixel scale.
    """
    scale = 0.25
    wcs = _make_rotated_tan_wcs(-1, 30.0, scale=scale)
    yy, xx = np.mgrid[0:31, 0:31]
    data = Gaussian2D(500.0, 15.2, 15.6, 3.0, 1.5, 0.0)(xx, yy)
    error = np.full(data.shape, 5.0)
    segment_map = detect_sources(data, 10.0, n_pixels=10)
    cat = SourceCatalog(data, segment_map, convolved_data=data,
                        error=error, wcs=wcs, aperture_mask_method='none')

    for prefix in ('centroid', 'centroid_win', 'centroid_quad'):
        pix_cov = getattr(cat, f'{prefix}_err_covariance')
        xycen = getattr(cat, prefix)
        sky_cov = getattr(cat, f'sky_{prefix}_err_covariance')
        assert sky_cov.unit == u.arcsec**2
        assert sky_cov.shape == (1, 2, 2)

        jac = compute_pixel_to_sky_jacobians(wcs, xycen[:, 0],
                                             xycen[:, 1])
        expected = jac[0] @ pix_cov[0] @ jac[0].T
        assert_allclose(sky_cov.to_value('arcsec2')[0], expected)
        assert_allclose(np.linalg.eigvalsh(sky_cov.value[0]),
                        scale**2 * np.linalg.eigvalsh(pix_cov[0]),
                        rtol=1e-3)

        lon_lat = getattr(cat, f'sky_{prefix}_err_covariance_lon_lat')
        assert lon_lat.unit == u.arcsec**2
        assert_allclose(lon_lat, sky_cov[:, 0, 1])

        # The rotation correlates the anisotropic errors of an
        # axis-aligned source. The windowed errors of this source are
        # isotropic, so the rotation does not correlate them.
        if prefix != 'centroid_win':
            pix_rho = pix_cov[0, 0, 1] / np.sqrt(pix_cov[0, 0, 0]
                                                 * pix_cov[0, 1, 1])
            sky_rho = lon_lat[0] / np.sqrt(sky_cov[0, 0, 0]
                                           * sky_cov[0, 1, 1])
            assert abs(sky_rho) > abs(pix_rho) + 0.3

        sky_err = getattr(cat, f'sky_{prefix}_err')
        assert_allclose(sky_err**2, np.diagonal(sky_cov, axis1=1,
                                                axis2=2))

    single = cat[0]
    assert single.sky_centroid_err_covariance.shape == (2, 2)
    assert (single.sky_centroid_err_covariance_lon_lat
            == cat.sky_centroid_err_covariance_lon_lat[0])

    columns = ['label', 'sky_centroid_err_covariance_lon_lat']
    tbl = cat.to_table(columns=columns)
    assert tbl.colnames == columns
    assert tbl['sky_centroid_err_covariance_lon_lat'].unit == u.arcsec**2


def test_sky_centroid_err_covariance_no_error():
    """
    Test that the sky centroid error covariance properties are NaN
    when a wcs is input without an error array.
    """
    wcs = _make_rotated_tan_wcs(-1, 30.0)
    yy, xx = np.mgrid[0:31, 0:31]
    data = Gaussian2D(500.0, 15.2, 15.6, 3.0, 1.5, 0.0)(xx, yy)
    segment_map = detect_sources(data, 10.0, n_pixels=10)
    cat = SourceCatalog(data, segment_map, convolved_data=data, wcs=wcs,
                        aperture_mask_method='none')

    for prefix in ('sky_centroid', 'sky_centroid_win',
                   'sky_centroid_quad'):
        for name in (f'{prefix}_err_covariance',
                     f'{prefix}_err_covariance_lon_lat'):
            value = getattr(cat, name)
            assert value.unit == u.arcsec**2
            assert np.all(np.isnan(value))


def test_centroid_err_covariance_detcat():
    """
    Test that the pixel and sky centroid error covariance properties
    are those of the detection catalog.
    """
    wcs = _make_rotated_tan_wcs(-1, 30.0)
    yy, xx = np.mgrid[0:31, 0:31]
    data = Gaussian2D(500.0, 15.2, 15.6, 3.0, 1.5, 0.5)(xx, yy)
    error = np.full(data.shape, 5.0)
    segment_map = detect_sources(data, 10.0, n_pixels=10)
    cat_det = SourceCatalog(data, segment_map, convolved_data=data,
                            error=error, wcs=wcs,
                            aperture_mask_method='none')
    cat = SourceCatalog(2.0 * data, segment_map, convolved_data=data,
                        error=3.0 * error, wcs=wcs,
                        detection_catalog=cat_det,
                        aperture_mask_method='none')

    for prefix in ('centroid', 'centroid_win', 'centroid_quad'):
        for name in (f'{prefix}_err_covariance',
                     f'{prefix}_err_covariance_xy',
                     f'sky_{prefix}_err_covariance',
                     f'sky_{prefix}_err_covariance_lon_lat'):
            assert getattr(cat, name) is getattr(cat_det, name)


def test_sky_centroid_err_galactic():
    """
    Test that the sky centroid errors are along the longitude and
    latitude directions of a Galactic wcs.

    The wcs has no rotation, so the Galactic longitude and latitude
    errors are the x and y errors scaled by the pixel scale. The
    longitude increases toward -x, which flips the sign of the
    covariance.
    """
    scale = 0.25
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['GLON-TAN', 'GLAT-TAN']
    wcs.wcs.crpix = [16.0, 16.0]
    wcs.wcs.crval = [0.0, 0.0]
    wcs.wcs.cdelt = [-scale / 3600.0, scale / 3600.0]

    yy, xx = np.mgrid[0:31, 0:31]
    data = Gaussian2D(500.0, 15.2, 15.6, 3.0, 1.5, 0.5)(xx, yy)
    error = np.full(data.shape, 5.0)
    segment_map = detect_sources(data, 10.0, n_pixels=10)
    cat = SourceCatalog(data, segment_map, convolved_data=data,
                        error=error, wcs=wcs, aperture_mask_method='none')
    assert cat.sky_centroid.frame.name == 'galactic'

    pix_cov = cat.centroid_err_covariance[0]
    assert_allclose(cat.sky_centroid_lon_err.to_value(u.arcsec),
                    scale * cat.x_centroid_err, rtol=1e-4)
    assert_allclose(cat.sky_centroid_lat_err.to_value(u.arcsec),
                    scale * cat.y_centroid_err, rtol=1e-4)
    assert_allclose(cat.sky_centroid_err_covariance_lon_lat.to_value(
        u.arcsec**2), -scale**2 * pix_cov[0, 1], rtol=1e-4)


@pytest.mark.parametrize('prefix', ['sky_centroid', 'sky_centroid_win',
                                    'sky_centroid_quad'])
@pytest.mark.parametrize(('old', 'new'), [('ra', 'lon'), ('dec', 'lat')])
def test_sky_centroid_err_deprecated_names(prefix, old, new):
    """
    Test that the deprecated Right Ascension and Declination error
    names return the longitude and latitude errors and are accepted as
    table column names.
    """
    wcs = _make_rotated_tan_wcs(-1, 30.0)
    yy, xx = np.mgrid[0:31, 0:31]
    data = Gaussian2D(500.0, 15.2, 15.6, 3.0, 1.5, 0.0)(xx, yy)
    error = np.full(data.shape, 5.0)
    segment_map = detect_sources(data, 10.0, n_pixels=10)
    cat = SourceCatalog(data, segment_map, convolved_data=data,
                        error=error, wcs=wcs, aperture_mask_method='none')

    old_name = f'{prefix}_{old}_err'
    new_name = f'{prefix}_{new}_err'
    match = (f"'{old_name}' attribute was deprecated in version 3.2. "
             f"Use '{new_name}' instead")
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        value = getattr(cat, old_name)
    assert_equal(value, getattr(cat, new_name))

    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        tbl = cat.to_table(columns=['label', old_name])
    assert tbl.colnames == ['label', new_name]
    assert_equal(tbl[new_name], getattr(cat, new_name))


def _make_rotated_tan_wcs(parity, rotation_deg, *, scale=0.25,
                          crpix=(15.0, 15.0), crval=(150.0, 20.0)):
    """
    Make a TAN WCS whose CD matrix is a rotation of an axis-aligned
    frame with the given parity.

    With ``parity=-1`` and no rotation, +x points West and +y points
    North (the standard "North up, East left" orientation). With
    ``parity=1`` the x-axis is flipped so that +x points East.
    """
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crpix = crpix
    wcs.wcs.crval = crval
    phi = np.deg2rad(rotation_deg)
    rotation = np.array([[np.cos(phi), -np.sin(phi)],
                         [np.sin(phi), np.cos(phi)]])
    wcs.wcs.cd = (scale / 3600.0) * rotation @ np.diag([parity, 1.0])
    return wcs


def _elongated_source_catalog(theta_deg, wcs):
    """
    Make a single-source catalog of an elongated Gaussian centered near
    the WCS reference pixel.
    """
    yy, xx = np.mgrid[0:31, 0:31]
    theta = np.deg2rad(theta_deg)
    data = Gaussian2D(500.0, 15.2, 15.6, 3.0, 1.5, theta)(xx, yy)
    segment_map = detect_sources(data, 10.0, n_pixels=10)
    return SourceCatalog(data, segment_map, convolved_data=data, wcs=wcs,
                         aperture_mask_method='none')


def _wrap_m90_p90(angle_deg):
    """
    Wrap angles in degrees to the range (-90, 90].
    """
    return -((-angle_deg + 90.0) % 180.0) + 90.0


@pytest.mark.parametrize('theta_deg', [-60.0, 10.0, 45.0, 80.0])
@pytest.mark.parametrize(('parity', 'rotation_deg'),
                         [(-1, 0.0), (1, 0.0), (-1, 30.0), (-1, -75.0),
                          (1, 120.0)])
def test_sky_orientation(theta_deg, parity, rotation_deg):
    """
    Test the sky orientation against the pixel orientation mapped
    through the CD matrix.

    Near the reference pixel of a TAN projection the local Jacobian is
    the CD matrix, so the sky position angle of the pixel major-axis
    direction is known in closed form.
    """
    wcs = _make_rotated_tan_wcs(parity, rotation_deg)
    cat = _elongated_source_catalog(theta_deg, wcs)

    sky_orient = cat.sky_orientation
    assert sky_orient.unit == u.deg
    assert sky_orient.shape == (1,)
    assert np.all(sky_orient > -90 * u.deg)
    assert np.all(sky_orient <= 90 * u.deg)

    # The major-axis direction on the sky is the CD matrix (columns x
    # and y, rows xi=East and eta=North) applied to the pixel direction.
    # The position angle is measured from North toward East.
    pix_orient = np.deg2rad(cat.orientation.to_value(u.deg)[0])
    pix_dir = np.array([np.cos(pix_orient), np.sin(pix_orient)])
    xi, eta = wcs.wcs.cd @ pix_dir
    expected = _wrap_m90_p90(np.rad2deg(np.arctan2(xi, eta)))
    assert_allclose(sky_orient.to_value(u.deg)[0], expected, atol=1e-4)

    # A scalar catalog collapses to a scalar Quantity
    single = cat[0]
    assert single.sky_orientation.shape == ()
    assert_allclose(single.sky_orientation, sky_orient[0])


def test_sky_orientation_north_up_east_left():
    """
    Test the closed-form relation for the standard North-up, East-left
    orientation, where the position angle is the pixel orientation minus
    90 degrees.
    """
    wcs = _make_rotated_tan_wcs(-1, 0.0)
    cat = _elongated_source_catalog(30.0, wcs)
    expected = _wrap_m90_p90(cat.orientation.to_value(u.deg) - 90.0)
    assert_allclose(cat.sky_orientation.to_value(u.deg), expected, atol=1e-4)

    # A flipped parity (East right) mirrors the position angle
    wcs_flip = _make_rotated_tan_wcs(1, 0.0)
    cat_flip = _elongated_source_catalog(30.0, wcs_flip)
    expected_flip = _wrap_m90_p90(90.0
                                  - cat_flip.orientation.to_value(u.deg))
    assert_allclose(cat_flip.sky_orientation.to_value(u.deg), expected_flip,
                    atol=1e-4)


@pytest.mark.parametrize('dec_pole', [90.0, -90.0])
@pytest.mark.parametrize('ra_ref', [0.0, 37.0, 270.0])
@pytest.mark.parametrize(('parity', 'rotation_deg'),
                         [(-1, 0.0), (1, 0.0), (-1, 30.0), (1, 120.0)])
def test_sky_orientation_at_pole(dec_pole, ra_ref, parity, rotation_deg):
    """
    Test the sky orientation of a source whose centroid lies on a
    celestial pole.

    North is geometrically undefined at the pole. The position angle
    is measured from the meridian of the right ascension that the WCS
    reports for the centroid, so it must be finite and consistent with
    ``sky_centroid``. That right ascension is arbitrary because any
    roundoff in the centroid changes it, so the expected value is built
    from the reported one.
    """
    # The zero-indexed pixel (15, 15) is the center of the 31 x 31
    # array and maps exactly to the pole.
    wcs = _make_rotated_tan_wcs(parity, rotation_deg, crpix=(16.0, 16.0),
                                crval=(ra_ref, dec_pole))
    yy, xx = np.mgrid[0:31, 0:31]
    theta = np.deg2rad(25.0)
    data = Gaussian2D(500.0, 15.0, 15.0, 3.0, 1.5, theta)(xx, yy)
    segment_map = detect_sources(data, 10.0, n_pixels=10)
    cat = SourceCatalog(data, segment_map, convolved_data=data, wcs=wcs,
                        aperture_mask_method='none')
    assert_allclose(cat.centroid, [[15.0, 15.0]], atol=1e-10)
    sky_centroid = cat.sky_centroid[0]
    assert_allclose(sky_centroid.dec.deg, dec_pole, atol=1e-10)

    sky_orient = cat.sky_orientation.to_value(u.deg)[0]
    assert np.isfinite(sky_orient)
    assert -90.0 < sky_orient <= 90.0

    # The meridians through the pole of a TAN projection centered on the
    # pole are straight lines in the pixel plane. The pixel direction of
    # North along the reported meridian is the offset to a point on that
    # meridian one arcsec from the pole.
    dec_offset = dec_pole - np.sign(dec_pole) / 3600.0
    x_north, y_north = wcs.world_to_pixel_values(sky_centroid.ra.deg,
                                                 dec_offset)
    north_angle = np.arctan2(15.0 - y_north, 15.0 - x_north)

    # East is 90 degrees counterclockwise from North in the pixel plane
    # for the standard parity and clockwise for the flipped parity.
    pix_orient = np.deg2rad(cat.orientation.to_value(u.deg)[0])
    expected = _wrap_m90_p90(np.rad2deg(-parity
                                        * (pix_orient - north_angle)))
    diff = _wrap_m90_p90(sky_orient - expected)
    assert_allclose(diff, 0.0, atol=1e-4)


def test_sky_orientation_nan():
    """
    Test that a source with an undefined shape has a NaN sky orientation
    while the other sources are finite.
    """
    wcs = _make_rotated_tan_wcs(-1, 0.0)
    yy, xx = np.mgrid[0:31, 0:31]
    data = (Gaussian2D(500.0, 8.0, 8.0, 3.0, 1.5, 0.5)(xx, yy)
            + Gaussian2D(500.0, 22.0, 22.0, 3.0, 1.5, 0.5)(xx, yy))
    segment_map = detect_sources(data, 10.0, n_pixels=10)
    assert segment_map.n_labels == 2
    mask = segment_map.data == 1
    cat = SourceCatalog(data, segment_map, convolved_data=data, wcs=wcs,
                        mask=mask, aperture_mask_method='none')

    sky_orient = cat.sky_orientation.to_value(u.deg)
    assert np.isnan(cat.orientation[0])
    assert np.isnan(sky_orient[0])
    assert np.isfinite(sky_orient[1])


def test_sky_orientation_no_wcs():
    """
    Test that sky_orientation is None without a wcs.
    """
    cat = _elongated_source_catalog(30.0, None)
    assert np.all(cat.sky_orientation == np.array(None))
    assert cat[0].sky_orientation is None


def test_sky_orientation_column():
    """
    Test the sky_orientation column in to_table.
    """
    wcs = _make_rotated_tan_wcs(-1, 0.0)
    cat = _elongated_source_catalog(30.0, wcs)
    columns = ['label', 'orientation', 'sky_orientation']
    tbl = cat.to_table(columns=columns)
    assert tbl.colnames == columns
    assert tbl['sky_orientation'].unit == u.deg
    assert_allclose(tbl['sky_orientation'], cat.sky_orientation)


class TestPartialPixelErrorWeights:
    """
    Tests that aperture flux errors weight the pixel variances by the
    squared overlap fractions.

    The reported flux is sum(w * data) over the aperture pixels, where
    ``w`` is the pixel overlap fraction. With independent pixel errors,
    its variance is sum(w**2 * sigma**2), so boundary pixels must
    contribute their variance weighted by the squared fraction.
    """

    @staticmethod
    def _expected_error(aperture, error):
        """
        Compute sqrt(sum(w**2 * sigma**2)) from the exact aperture mask.
        """
        apermask = aperture.to_mask(method='exact')
        slc_large, slc_small = apermask.get_overlap_slices(error.shape)
        weights = apermask.data[slc_small]
        return np.sqrt(np.sum(weights**2 * error[slc_large] ** 2))

    @pytest.fixture(name='catalog')
    def fixture_catalog(self):
        """
        A single-source catalog with a nonuniform error array.
        """
        yy, xx = np.mgrid[0:41, 0:41]
        gmodel = Gaussian2D(100.0, 20.0, 20.0, 2.5, 2.5)
        data = gmodel(xx, yy)
        segm_data = (data > 1.0).astype(int)
        segm = SegmentationImage(segm_data)
        rng = np.random.default_rng(seed=789)
        error = rng.uniform(0.5, 1.5, data.shape)
        return SourceCatalog(data, segm, error=error)

    def test_circular_photometry_error(self, catalog):
        radius = 5.0
        _, flux_err = catalog.circular_photometry(radius)
        aperture = catalog.make_circular_apertures(radius)[0]
        expected = self._expected_error(aperture, catalog._error)
        assert_allclose(flux_err, expected)

    def test_kron_flux_err(self, catalog):
        aperture = catalog.kron_aperture[0]
        expected = self._expected_error(aperture, catalog._error)
        assert_allclose(catalog.kron_flux_err, expected)


@pytest.fixture
def many_source_inputs():
    """
    Multisource inputs for the n_threads tests.

    Returns ``(data, segm, error, mask)``.
    """
    data = make_100gaussians_image() - 5.0  # subtract the background
    segm = detect_sources(data, 9.0, n_pixels=5)
    error = make_gaussian_noise(data.shape, mean=0, sigma=2.0, rng=0)
    error = np.abs(error) + 1.0
    mask = np.zeros(data.shape, dtype=bool)
    mask[0:40, 0:60] = True
    return data, segm, error, mask


def _assert_same_value(value, expected):
    """
    Assert that two catalog property values are identical, for arrays,
    Quantity, SkyCoord, and lists of per-source arrays.
    """
    if isinstance(value, SkyCoord):
        assert_equal(value.ra.deg, expected.ra.deg)
        assert_equal(value.dec.deg, expected.dec.deg)
    elif isinstance(value, u.Quantity):
        assert value.unit == expected.unit
        assert_equal(value.value, expected.value)
    elif isinstance(value, list):
        assert len(value) == len(expected)
        for item, ref in zip(value, expected, strict=True):
            assert_equal(item, ref)
    else:
        assert_equal(value, expected)


class TestNThreads:
    """
    Tests for the n_threads keyword.
    """

    @pytest.mark.parametrize('n_threads', [2, 8])
    @pytest.mark.parametrize('aperture_mask_method',
                             ['correct', 'mask', 'none'])
    @pytest.mark.parametrize('with_error', [True, False])
    def test_identical_results(self, many_source_inputs, n_threads,
                               aperture_mask_method, with_error):
        """
        Test that every property and measurement is identical for any
        number of threads, for both circular and elliptical Kron
        apertures, with and without an error array.
        """
        data, segm, error, mask = many_source_inputs
        kwargs = {'mask': mask, 'local_bkg_width': 10,
                  'aperture_mask_method': aperture_mask_method,
                  'kron_params': (2.5, 1.4, 5.0),
                  'background': np.full(data.shape, 0.1),
                  'wcs': make_wcs(data.shape, position_angle=60 * u.deg)}
        if with_error:
            kwargs['error'] = error
        cat1 = SourceCatalog(data, segm, **kwargs)
        cat2 = SourceCatalog(data, segm, n_threads=n_threads, **kwargs)
        assert cat1.n_threads == 1
        assert cat2.n_threads == n_threads
        assert segm.n_labels > n_threads

        # The minimum circular radius makes some apertures circular
        n_circ = sum(isinstance(aper, CircularAperture)
                     for aper in cat1.kron_aperture)
        assert 0 < n_circ < segm.n_labels

        for name in cat1.properties:
            _assert_same_value(getattr(cat2, name), getattr(cat1, name))

        _assert_same_value(cat2.kron_photometry((2.0, 1.0)),
                           cat1.kron_photometry((2.0, 1.0)))
        _assert_same_value(cat2.circular_photometry(3.0),
                           cat1.circular_photometry(3.0))
        _assert_same_value(cat2.flux_radius(0.5), cat1.flux_radius(0.5))
        _assert_same_value(cat2.flux_radius(0.9), cat1.flux_radius(0.9))

    def test_n_threads_exceeds_sources(self, many_source_inputs):
        """
        Test that n_threads larger than the number of sources gives
        the same results.
        """
        data, segm, error, _ = many_source_inputs
        cat1 = SourceCatalog(data, segm, error=error)
        cat2 = SourceCatalog(data, segm, error=error,
                             n_threads=10 * segm.n_labels)
        assert_equal(cat2.kron_flux, cat1.kron_flux)
        assert_equal(cat2.kron_flux_err, cat1.kron_flux_err)

    def test_scalar_catalog(self, many_source_inputs):
        """
        Test that a scalar (single-source) catalog with n_threads > 1
        gives the same results as the parent catalog.
        """
        data, segm, error, _ = many_source_inputs
        cat = SourceCatalog(data, segm, error=error, n_threads=4)
        obj = cat[3]
        assert obj.n_threads == 4
        assert obj.isscalar
        assert_equal(obj.kron_radius, cat.kron_radius[3])
        assert_equal(obj.kron_flux, cat.kron_flux[3])
        assert_equal(obj.kron_photometry((2.0, 1.0))[0],
                     cat.kron_photometry((2.0, 1.0))[0][3])

    def test_sliced_catalog_new_fraction(self, many_source_inputs):
        """
        Test that a multisource slice of a threaded catalog computes
        a flux radius for a new fraction identically to the parent.

        Slicing drops the packed flux-radius inputs, so the slice
        recomputes them (chunked over its own sources) on the first
        call for a fraction that the parent had not cached, while the
        parent's cached fractions are carried over.
        """
        data, segm, error, _ = many_source_inputs
        cat1 = SourceCatalog(data, segm, error=error)
        cat2 = SourceCatalog(data, segm, error=error, n_threads=4)
        cat1.flux_radius(0.5)
        cat2.flux_radius(0.5)

        index = slice(2, segm.n_labels - 3)
        sub1 = cat1[index]
        sub2 = cat2[index]
        assert '_flux_radius_optimizer_args' not in sub2.__dict__
        assert_equal(sub2.flux_radius(0.5), cat1.flux_radius(0.5)[index])
        assert '_flux_radius_optimizer_args' not in sub2.__dict__

        # A new fraction recomputes the packed inputs on the slice
        assert_equal(sub2.flux_radius(0.3), sub1.flux_radius(0.3))
        assert_equal(sub2.flux_radius(0.3), cat1.flux_radius(0.3)[index])
        assert '_flux_radius_optimizer_args' in sub2.__dict__

    def test_indexing_preserves_n_threads(self, many_source_inputs):
        """
        Test that slicing and copying a catalog preserve n_threads.
        """
        data, segm, _, _ = many_source_inputs
        cat = SourceCatalog(data, segm, n_threads=4)
        assert cat[1:].n_threads == 4
        assert cat[[0, 2]].n_threads == 4
        assert cat[0].n_threads == 4
        assert cat.copy().n_threads == 4

    def test_invalid_n_threads(self, many_source_inputs):
        """
        Test that an error is raised if n_threads is not a positive
        integer.
        """
        data, segm, _, _ = many_source_inputs
        match = 'n_threads must be a positive integer'
        for n_threads in (0, -1):
            with pytest.raises(ValueError, match=match):
                SourceCatalog(data, segm, n_threads=n_threads)
        match = 'n_threads must be an integer'
        for n_threads in (2.0, 2.5, True, np.True_):
            with pytest.raises(TypeError, match=match):
                SourceCatalog(data, segm, n_threads=n_threads)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('local_bkg_width', [0, 8])
def test_read_only_inputs(dtype, local_bkg_width):
    """
    Regression test that read-only (nonwritable) input arrays are
    accepted, are not modified, and give results identical to writable
    arrays.
    """
    scene = make_batch_scene()
    data = scene['data'].astype(dtype)
    error = scene['error'].astype(dtype)
    mask = scene['mask']
    segm_data = scene['segm'].data.copy()
    background = np.full(data.shape, 0.5, dtype=dtype)
    arrays = (data, error, mask, segm_data, background)
    originals = [arr.copy() for arr in arrays]

    def compute():
        cat = SourceCatalog(data, SegmentationImage(segm_data), error=error,
                            mask=mask, background=background,
                            local_bkg_width=local_bkg_width)
        result = {}
        for name in cat.properties:
            if name.startswith('sky'):
                continue
            value = getattr(cat, name)
            if isinstance(value, (np.ndarray, u.Quantity)):
                result[name] = np.asarray(value)
        result['flux_radius'] = np.asarray(cat.flux_radius(0.5))
        result['circular'] = np.asarray(cat.circular_photometry(5.0))
        result['kron'] = np.asarray(cat.kron_photometry((2.0, 1.2, 0.0)))
        return result

    expected = compute()
    for arr in arrays:
        arr.setflags(write=False)
    result = compute()

    assert len(expected) > 50
    for name, value in expected.items():
        assert_equal(result[name], value)
    for arr, original in zip(arrays, originals, strict=True):
        assert_equal(arr, original)


def test_moments_non_finite_data():
    """
    Test that a pixel with a nonfinite data value and a finite
    convolved_data value is included in the centroid and shape
    properties, and that it is excluded if it is also masked.
    """
    yy, xx = np.mgrid[0:25, 0:25]
    data = Gaussian2D(100.0, 12.2, 12.6, 2.0, 1.5, 0.5)(xx, yy)
    kernel = make_2dgaussian_kernel(3.0, size=5)
    convolved_data = convolve(data, kernel)
    error = np.full(data.shape, 2.0)
    segment_data = np.zeros(data.shape, dtype=int)
    segment_data[6:20, 6:20] = 1
    segment_map = SegmentationImage(segment_data)
    mask = np.zeros(data.shape, dtype=bool)
    mask[14, 15] = True
    data_nan = data.copy()
    data_nan[mask] = np.nan

    kwargs = {'convolved_data': convolved_data, 'error': error}
    cat = SourceCatalog(data, segment_map, **kwargs)
    cat_mask = SourceCatalog(data, segment_map, mask=mask, **kwargs)
    cat_nan = SourceCatalog(data_nan, segment_map, **kwargs)
    cat_nan_mask = SourceCatalog(data_nan, segment_map,
                                 mask=~np.isfinite(data_nan), **kwargs)

    # The convolved_data value of the pixel is used
    moment_props = ('moments', 'moments_central', 'centroid', 'covariance',
                    'semimajor_axis', 'semiminor_axis', 'orientation',
                    'fwhm')
    for prop in moment_props:
        assert_equal(getattr(cat_nan, prop), getattr(cat, prop))
    assert not np.allclose(cat_nan.centroid, cat_mask.centroid, rtol=1.0e-4)

    # The pixel does not contribute to the centroid errors, and it is
    # excluded from the properties measured from the data
    assert np.all(cat_nan.centroid_err < cat.centroid_err)
    assert_equal(cat_nan.centroid_quad, cat_mask.centroid_quad)

    # Masking the pixel excludes it from all of the properties
    for prop in (*moment_props, 'centroid_err', 'centroid_quad'):
        assert_equal(getattr(cat_nan_mask, prop), getattr(cat_mask, prop))


def _masked_quad_inputs():
    """
    Make the inputs for the masked-pixel quadratic centroid tests.

    The source peak pixel is at ``(x, y) = (12, 13)``. The pixel at
    ``(13, 14)``, a corner of the 3x3 fit box, is outside of the source
    segment.

    Returns ``(data, error, segment_map)``.
    """
    yy, xx = np.mgrid[0:25, 0:25]
    data = Gaussian2D(100.0, 12.2, 12.6, 2.0, 1.5, 0.5)(xx, yy)
    rng = np.random.default_rng(42)
    error = rng.uniform(1.0, 3.0, data.shape)
    segment_data = np.zeros(data.shape, dtype=int)
    segment_data[6:20, 6:20] = 1
    segment_data[14, 13] = 0
    return data, error, SegmentationImage(segment_data)


@pytest.mark.parametrize('bad_value', ['mask', 'nan'])
@pytest.mark.parametrize('bad_pixels', [((12, 11),), ((13, 13),),
                                        ((12, 11), (14, 12)),
                                        ((12, 11), (14, 11), (14, 12))])
def test_centroid_quad_masked_pixels(bad_pixels, bad_value):
    """
    Test that masked and nonfinite pixels in the 3x3 box are left out
    of the quadratic centroid fit and of its error propagation, and that
    an unmasked box pixel outside of the source segment is fit with its
    data value.
    """
    data, error, segment_map = _masked_quad_inputs()
    bad = np.zeros(data.shape, dtype=bool)
    for (yidx, xidx) in bad_pixels:
        bad[yidx, xidx] = True
    if bad_value == 'mask':
        cat = SourceCatalog(data, segment_map, error=error, mask=bad)
    else:
        data = data.copy()
        data[bad] = np.nan
        cat = SourceCatalog(data, segment_map, error=error)
    assert not cat.centroid_quad_fallback[0]

    # The reference is centroid_quadratic on the data cutout with the
    # bad pixels masked
    slc = cat.slices[0]
    assert segment_map.data[14, 13] == 0
    cutout = data[slc]
    cutout_mask = bad[slc]

    def reference(values):
        return centroid_quadratic(values, mask=cutout_mask, fit_boxsize=3)

    assert_allclose(cat.cutout_centroid_quad[0], reference(cutout),
                    rtol=1.0e-10)

    # The errors are propagated with a numerical Jacobian over the
    # fitted pixels. The masked pixels have no variance.
    eps = 1.0e-6
    var_expected = np.zeros(2)
    for yidx in range(12, 15):
        for xidx in range(11, 14):
            idx = (yidx - slc[0].start, xidx - slc[1].start)
            if cutout_mask[idx]:
                continue
            cutout_p = cutout.copy()
            cutout_p[idx] += eps
            cutout_m = cutout.copy()
            cutout_m[idx] -= eps
            jacobian = (reference(cutout_p) - reference(cutout_m)) / (2 * eps)
            var_expected += jacobian**2 * error[yidx, xidx]**2
    assert_allclose(cat.centroid_quad_err[0], np.sqrt(var_expected),
                    rtol=1.0e-6)


def test_centroid_quad_outside_segment():
    """
    Test that the unmasked pixels of the 3x3 box that are outside of
    the source segment, including a pixel of a neighboring source, are
    fit with their data values.
    """
    data, error, segment_map = _masked_quad_inputs()
    segment_data = segment_map.data.copy()
    segment_data[12, 11] = 2
    cat = SourceCatalog(data, SegmentationImage(segment_data), error=error)
    assert not cat.centroid_quad_fallback[0]

    slc = cat.slices[0]
    expected = centroid_quadratic(data[slc], fit_boxsize=3)
    assert_allclose(cat.cutout_centroid_quad[0], expected, rtol=1.0e-10)

    zero_filled = np.where(segment_data[slc] == 1, data[slc], 0.0)
    biased = centroid_quadratic(zero_filled, fit_boxsize=3)
    assert not np.allclose(expected, biased, rtol=1.0e-3)


@pytest.mark.parametrize('bad_pixels', [
    # Only 5 pixels are left in the box
    ((12, 11), (12, 13), (14, 11), (13, 11)),
    # The 6 remaining pixels are in two rows (a rank-deficient fit)
    ((12, 11), (12, 12), (12, 13)),
    # The 6 remaining pixels are in two columns
    ((12, 11), (13, 11), (14, 11))])
def test_centroid_quad_masked_pixels_fallback(bad_pixels):
    """
    Test that the quadratic centroid falls back to the isophotal
    centroid if too few pixels are left in the 3x3 box to fit the
    quadratic polynomial.
    """
    data, error, segment_map = _masked_quad_inputs()
    mask = np.zeros(data.shape, dtype=bool)
    for (yidx, xidx) in bad_pixels:
        mask[yidx, xidx] = True
    cat = SourceCatalog(data, segment_map, error=error, mask=mask)
    assert cat.centroid_quad_fallback[0]
    assert_equal(cat.centroid_quad, cat.centroid)
    assert_equal(cat.centroid_quad_err, cat.centroid_err)
    assert np.all(np.isfinite(cat.centroid_quad_err))


def test_centroid_quad_masked_pixels_sliced():
    """
    Test that a sliced catalog reproduces the quadratic centroids of
    the parent catalog for sources with and without masked pixels in
    the 3x3 box.
    """
    yy, xx = np.mgrid[0:25, 0:75]
    data = (Gaussian2D(100.0, 12.2, 12.6, 2.0, 1.5, 0.5)(xx, yy)
            + Gaussian2D(80.0, 37.4, 12.3, 1.5, 2.0, 0.2)(xx, yy)
            + Gaussian2D(90.0, 62.7, 11.8, 1.8, 1.8)(xx, yy))
    error = np.full(data.shape, 2.0)
    segment_data = np.zeros(data.shape, dtype=int)
    segment_data[6:20, 6:20] = 1
    segment_data[6:20, 31:45] = 2
    segment_data[6:20, 56:70] = 3
    segment_map = SegmentationImage(segment_data)
    mask = np.zeros(data.shape, dtype=bool)
    mask[12, 11] = True
    mask[13, 62] = True
    mask[11:14, 62] = True

    cat = SourceCatalog(data, segment_map, error=error, mask=mask)
    assert_equal(cat.centroid_quad_fallback, [False, False, True])
    for i in range(len(cat)):
        cat2 = SourceCatalog(data, segment_map, error=error, mask=mask)
        obj = cat2[i]
        assert_equal(obj.centroid_quad, cat.centroid_quad[i])
        assert_equal(obj.centroid_quad_err, cat.centroid_quad_err[i])
        assert obj.centroid_quad_fallback == cat.centroid_quad_fallback[i]


def test_default_columns_deprecated():
    """
    Test that the deprecated module-level DEFAULT_COLUMNS constant
    returns a copy of the 3.0 default to_table() columns, which did not
    include the flags column.
    """
    data = np.zeros((10, 10))
    data[2:5, 2:5] = 1.0
    cat = SourceCatalog(data, SegmentationImage((data > 0).astype(int)))

    match = 'DEFAULT_COLUMNS was deprecated in version 3.1'
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        columns = catalog_module.DEFAULT_COLUMNS
    assert 'flags' not in columns
    assert columns == [column for column in cat.default_columns
                       if column != 'flags']
    assert cat.to_table(columns=columns).colnames == columns

    columns.append('foo')
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        assert 'foo' not in catalog_module.DEFAULT_COLUMNS
    assert 'foo' not in cat.default_columns

    match = 'has no attribute'
    with pytest.raises(AttributeError, match=match):
        _ = catalog_module.NOT_AN_ATTRIBUTE


@pytest.fixture
def centroid_choice_inputs():
    """
    Two noisy Gaussian sources whose isophotal, windowed, quadratic,
    and adaptive centroids all differ.
    """
    yy, xx = np.mgrid[0:61, 0:61]
    data = (100 * np.exp(-((xx - 20.3)**2 + (yy - 20.6)**2) / 8.0)
            + 60 * np.exp(-((xx - 40.7)**2 + (yy - 39.2)**2) / 18.0))
    data += np.random.default_rng(0).normal(0, 0.5, data.shape)
    error = np.full(data.shape, 0.5)
    segm = detect_sources(data, 3.0, n_pixels=5)
    return data, error, segm


CENTROID_CHOICES = (('windowed', 'centroid_win'),
                    ('quadratic', 'centroid_quad'),
                    ('adaptive', 'centroid_adaptive'))


def test_circular_photometry_centroid_default(centroid_choice_inputs):
    """
    Test that centroid='isophotal' is the default and that it does
    not compute the other centroids.
    """
    data, error, segm = centroid_choice_inputs
    cat = SourceCatalog(data, segm, error=error)
    flux0, flux_err0 = cat.circular_photometry(2.0)
    flux1, flux_err1 = cat.circular_photometry(2.0, centroid='isophotal')
    assert_equal(flux1, flux0)
    assert_equal(flux_err1, flux_err0)
    assert '_centroid_win_results' not in cat.__dict__
    assert '_centroid_quad_results' not in cat.__dict__
    assert '_adaptive_moments_results' not in cat.__dict__


@pytest.mark.parametrize(('centroid', 'prop'), CENTROID_CHOICES)
def test_circular_photometry_centroid(centroid_choice_inputs, centroid,
                                      prop):
    """
    Test that circular_photometry is centered on the selected
    centroid.
    """
    data, error, segm = centroid_choice_inputs
    cat = SourceCatalog(data, segm, error=error,
                        aperture_mask_method='none')
    assert segm.n_labels == 2
    flux, flux_err = cat.circular_photometry(2.0, centroid=centroid,
                                             name='circ')
    aper = CircularAperture(getattr(cat, prop), 2.0)
    tbl = aperture_photometry(data, aper, error=error)
    assert_allclose(flux, tbl['aperture_sum'], rtol=1e-12)
    assert_allclose(flux_err, tbl['aperture_sum_err'], rtol=1e-12)
    assert_equal(cat.circ_flux, flux)
    assert_equal(cat.circ_flux_err, flux_err)

    flux_iso, _ = cat.circular_photometry(2.0)
    assert not np.any(np.isclose(flux, flux_iso, rtol=1e-7))

    # A scalar catalog returns scalars
    flux1, flux_err1 = cat[1].circular_photometry(2.0, centroid=centroid)
    assert np.isscalar(flux1)
    assert_equal(flux1, flux[1])
    assert_equal(flux_err1, flux_err[1])

    # Multithreaded results are identical
    cat2 = SourceCatalog(data, segm, error=error,
                         aperture_mask_method='none', n_threads=2)
    flux2, flux_err2 = cat2.circular_photometry(2.0, centroid=centroid)
    assert_equal(flux2, flux)
    assert_equal(flux_err2, flux_err)


@pytest.mark.parametrize('centroid', ['windowed', 'quadratic',
                                      'adaptive'])
def test_circular_photometry_centroid_isolation(centroid_choice_inputs,
                                                centroid):
    """
    Test that a call with a non-default centroid changes no other
    result.
    """
    data, error, segm = centroid_choice_inputs
    wcs = make_wcs(data.shape, position_angle=60 * u.deg)
    ref = SourceCatalog(data, segm, error=error, wcs=wcs)
    cat = SourceCatalog(data, segm, error=error, wcs=wcs)
    cat.circular_photometry(2.0, centroid=centroid)
    cat.make_circular_apertures(2.0, centroid=centroid)

    # Every centroid and Kron property
    names = [name for name in ref.properties
             if 'centroid' in name or 'kron' in name]
    for name in ('centroid', 'centroid_win', 'centroid_quad',
                 'centroid_adaptive', 'centroid_win_fallback',
                 'sky_centroid_quad', 'kron_flux', 'kron_flux_err',
                 'kron_radius', 'kron_aperture'):
        assert name in names
    for name in names:
        value = getattr(cat, name)
        expected = getattr(ref, name)
        if isinstance(value, SkyCoord):
            assert np.all(value == expected)
        else:
            assert_equal(value, expected)

    assert_equal(cat.flux_radius(0.5), ref.flux_radius(0.5))
    assert_equal(cat.circular_photometry(2.0), ref.circular_photometry(2.0))
    assert_equal(cat.make_circular_apertures(2.0),
                 ref.make_circular_apertures(2.0))


@pytest.mark.parametrize('centroid', ['windowed', 'quadratic',
                                      'adaptive'])
def test_circular_photometry_centroid_units_and_mask(
        centroid_choice_inputs, centroid):
    """
    Test that a non-default centroid keeps the data unit and gives
    NaN for a completely masked source.
    """
    data, error, segm = centroid_choice_inputs
    mask = segm.data == 1
    cat = SourceCatalog(data << u.Jy, segm, error=error << u.Jy,
                        mask=mask)
    flux, flux_err = cat.circular_photometry(2.0, centroid=centroid)
    assert flux.unit == u.Jy
    assert flux_err.unit == u.Jy
    assert np.isnan(flux[0])
    assert np.isfinite(flux[1])


@pytest.mark.parametrize(('centroid', 'prop'),
                         [('windowed', 'centroid_win'),
                          ('adaptive', 'centroid_adaptive')])
def test_circular_photometry_centroid_nonfinite_fallback(centroid, prop):
    """
    Test that the isophotal centroid is used where the selected
    centroid is not finite.
    """
    # The data are zero inside the Kron aperture, so the Kron flux is
    # zero and the half-light radius and the windowed centroid are NaN.
    # The adaptive moments fit also fails, so the adaptive centroid is
    # NaN. The isophotal centroid, from the convolved data, is finite.
    # A single bright pixel on the edge of a large circular aperture
    # makes the flux depend on the position of the aperture.
    yy, xx = np.mgrid[0:61, 0:61]
    conv = 100 * np.exp(-((xx - 30.2)**2 + (yy - 30.4)**2) / 8.0)
    segm = detect_sources(conv, 3.0, n_pixels=5)
    data = np.zeros(conv.shape)
    data[30, 42] = 1.0
    cat = SourceCatalog(data, segm, convolved_data=conv)
    assert np.all(np.isfinite(cat.centroid))
    assert np.all(np.isnan(getattr(cat, prop)))

    radius = 12.0
    flux, _ = cat.circular_photometry(radius, centroid=centroid)
    aper = CircularAperture(cat.centroid, radius)
    expected = aperture_photometry(data, aper)['aperture_sum']
    assert 0.1 < expected[0] < 0.9
    assert_allclose(flux, expected, rtol=1e-12)
    assert_equal(flux, cat.circular_photometry(radius)[0])

    apers = cat.make_circular_apertures(radius, centroid=centroid)
    assert_equal(apers[0].positions, cat.centroid[0])


def test_circular_photometry_centroid_quadratic_fallback():
    """
    Test that the isophotal centroid is used where the quadratic
    centroid fell back to it.
    """
    # Monotonic gradient: the maximum is at the segment cutout edge
    yy, xx = np.mgrid[0:11, 0:11]
    data = (xx + yy).astype(float)
    segment_data = np.zeros(data.shape, dtype=int)
    segment_data[3:8, 3:8] = 1
    cat = SourceCatalog(data, SegmentationImage(segment_data),
                        convolved_data=data, error=np.ones(data.shape),
                        aperture_mask_method='none')
    assert cat.centroid_quad_fallback
    flux, flux_err = cat.circular_photometry(2.0, centroid='quadratic')
    flux_iso, flux_err_iso = cat.circular_photometry(2.0)
    assert np.isfinite(flux)
    assert_equal(flux, flux_iso)
    assert_equal(flux_err, flux_err_iso)


def test_circular_photometry_centroid_correct_mirror():
    """
    Test that the 'correct' method mirrors neighbor pixels across the
    selected center.
    """
    # The target is symmetric about (20, 20), but its segment is only
    # the left half, so its isophotal centroid is near x = 18.4. A
    # neighbor block lies inside the aperture. Mirroring the block
    # across the windowed center restores the symmetric target.
    yy, xx = np.mgrid[0:61, 0:61]
    gauss = 100 * np.exp(-((xx - 20.0)**2 + (yy - 20.0)**2) / 12.5)
    data = gauss.copy()
    segm_data = np.zeros(data.shape, dtype=int)
    segm_data[((xx - 20)**2 + (yy - 20)**2 <= 36) & (xx <= 20)] = 1
    block = (xx >= 23) & (xx <= 24) & (yy >= 19) & (yy <= 21)
    segm_data[block] = 2
    data[block] = 500.0
    cat = SourceCatalog(data, SegmentationImage(segm_data),
                        aperture_mask_method='correct')
    assert cat.centroid[0, 0] < 19.0
    assert_allclose(cat.centroid_win[0], [20.0, 20.0], atol=1e-4)

    flux, _ = cat.circular_photometry(5.0, centroid='windowed')
    aper = CircularAperture(cat.centroid_win[0], 5.0)
    expected = aperture_photometry(gauss, aper)['aperture_sum'][0]
    assert_allclose(flux[0], expected, rtol=1e-12)
    flux_iso, _ = cat.circular_photometry(5.0)
    assert not np.isclose(flux_iso[0], expected, rtol=1e-3)


@pytest.fixture
def centroid_choice_second_band(centroid_choice_inputs):
    """
    A second image of the same sources with different noise, so that
    its own centroids differ from those of the first image.
    """
    data, _, _ = centroid_choice_inputs
    rng = np.random.default_rng(1)
    return 2.0 * data + rng.normal(0, 1.0, data.shape)


@pytest.mark.parametrize(('centroid', 'prop'), CENTROID_CHOICES)
def test_circular_photometry_centroid_detection_catalog(
        centroid_choice_inputs, centroid_choice_second_band, centroid,
        prop):
    """
    Test that the selected centroid is that of the detection catalog.
    """
    data, error, segm = centroid_choice_inputs
    data2 = centroid_choice_second_band
    detcat = SourceCatalog(data, segm, error=error,
                           aperture_mask_method='none')
    cat = SourceCatalog(data2, segm, error=error,
                        detection_catalog=detcat)
    flux, _ = cat.circular_photometry(2.0, centroid=centroid)
    aper = CircularAperture(getattr(detcat, prop), 2.0)
    tbl = aperture_photometry(data2, aper)
    assert_allclose(flux, tbl['aperture_sum'], rtol=1e-12)

    # The second image has different centroids of its own
    own = SourceCatalog(data2, segm, error=error,
                        aperture_mask_method='none')
    assert not np.any(np.isclose(getattr(own, prop), getattr(detcat, prop),
                                 atol=1e-6))
    flux_own, _ = own.circular_photometry(2.0, centroid=centroid)
    assert not np.any(np.isclose(flux, flux_own, rtol=1e-9))


@pytest.mark.parametrize(('centroid', 'prop'), CENTROID_CHOICES)
def test_circular_centroid_scalar_before_cache(centroid_choice_inputs,
                                               centroid, prop):
    """
    Test a single-source catalog that is sliced before any property is
    computed.
    """
    data, error, segm = centroid_choice_inputs
    full = SourceCatalog(data, segm, error=error)
    flux, flux_err = full.circular_photometry(2.0, centroid=centroid)

    obj = SourceCatalog(data, segm, error=error)[1]
    assert obj.isscalar
    flux1, flux_err1 = obj.circular_photometry(2.0, centroid=centroid)
    assert np.isscalar(flux1)
    assert_equal(flux1, flux[1])
    assert_equal(flux_err1, flux_err[1])

    obj = SourceCatalog(data, segm, error=error)[1]
    aper = obj.make_circular_apertures(2.0, centroid=centroid)
    assert isinstance(aper, CircularAperture)
    assert_equal(aper.positions, getattr(full, prop)[1])


@pytest.mark.parametrize('method', [
    'circular_photometry',
    'make_circular_apertures',
    pytest.param('plot_circular_apertures',
                 marks=pytest.mark.skipif(not HAS_MATPLOTLIB,
                                          reason='matplotlib is required')),
])
@pytest.mark.parametrize('centroid', ['Windowed', 'win', 'peak', None,
                                      ['windowed'], np.array([[20.0, 20.0]])],
                         ids=['case', 'suffix', 'unknown', 'none', 'list',
                              'positions'])
def test_circular_centroid_invalid(centroid_choice_inputs, method,
                                   centroid):
    """
    Test that an invalid centroid raises an error in each circular
    aperture method.
    """
    data, error, segm = centroid_choice_inputs
    cat = SourceCatalog(data, segm, error=error)
    match = ("centroid must be 'isophotal', 'windowed', 'quadratic', or "
             "'adaptive'")
    with pytest.raises(ValueError, match=match):
        getattr(cat, method)(2.0, centroid=centroid)


@pytest.mark.parametrize(('centroid', 'prop'), CENTROID_CHOICES)
def test_make_circular_apertures_centroid(centroid_choice_inputs,
                                          centroid, prop):
    """
    Test that the circular apertures are placed on the selected
    centroid.
    """
    data, error, segm = centroid_choice_inputs
    cat = SourceCatalog(data, segm, error=error)
    radii = np.array([2.0, 3.5])
    apers = cat.make_circular_apertures(radii, centroid=centroid)
    xycen = getattr(cat, prop)
    for aper, xy, radius in zip(apers, xycen, radii, strict=True):
        assert_equal(aper.positions, xy)
        assert aper.r == radius
    assert not np.array_equal(apers[0].positions, cat.centroid[0])

    apers_iso = cat.make_circular_apertures(2.0, centroid='isophotal')
    assert_equal(apers_iso[0].positions, cat.centroid[0])
    assert_equal(cat.make_circular_apertures(2.0)[0].positions,
                 cat.centroid[0])

    # A scalar catalog returns one aperture
    aper = cat[1].make_circular_apertures(2.0, centroid=centroid)
    assert isinstance(aper, CircularAperture)
    assert_equal(aper.positions, xycen[1])


@pytest.mark.parametrize('centroid', ['windowed', 'quadratic',
                                      'adaptive'])
def test_make_circular_apertures_centroid_masked(centroid_choice_inputs,
                                                 centroid):
    """
    Test that a completely masked source has no aperture for a
    non-default centroid, also with a detection catalog.
    """
    data, error, segm = centroid_choice_inputs
    mask = segm.data == 1
    cat = SourceCatalog(data, segm, error=error, mask=mask)
    apers = cat.make_circular_apertures(2.0, centroid=centroid)
    assert apers[0] is None
    assert isinstance(apers[1], CircularAperture)

    detcat = SourceCatalog(data, segm, error=error)
    cat2 = SourceCatalog(2.0 * data, segm, detection_catalog=detcat)
    apers2 = cat2.make_circular_apertures(2.0, centroid=centroid)
    prop = dict(CENTROID_CHOICES)[centroid]
    assert_equal(apers2[1].positions, getattr(detcat, prop)[1])


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
def test_plot_circular_apertures_centroid(centroid_choice_inputs):
    """
    Test that the plotted apertures are placed on the selected
    centroid.
    """
    data, error, segm = centroid_choice_inputs
    cat = SourceCatalog(data, segm, error=error)
    patches = cat.plot_circular_apertures(2.0, centroid='windowed',
                                          color='red')
    assert len(patches) == 2
    for patch_, xy in zip(patches, cat.centroid_win, strict=True):
        assert_allclose(patch_.center, xy)


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
@pytest.mark.parametrize(('centroid', 'prop'), CENTROID_CHOICES)
def test_plot_circular_apertures_centroid_detection_catalog(
        centroid_choice_inputs, centroid_choice_second_band, centroid,
        prop):
    """
    Test that the plotted apertures are placed on the selected
    centroid of the detection catalog.
    """
    data, error, segm = centroid_choice_inputs
    detcat = SourceCatalog(data, segm, error=error)
    cat = SourceCatalog(centroid_choice_second_band, segm,
                        detection_catalog=detcat)
    patches = cat.plot_circular_apertures(2.0, centroid=centroid)
    assert len(patches) == 2
    for patch_, xy in zip(patches, getattr(detcat, prop), strict=True):
        assert_equal(patch_.center, xy)
    assert not np.array_equal(patches[0].center, detcat.centroid[0])


@pytest.fixture
def blended_pair_inputs():
    """
    Two overlapping Gaussian sources whose segments touch, so that the
    Kron and circular apertures of each source include pixels of its
    neighbor.
    """
    yy, xx = np.mgrid[0:61, 0:81]
    model = (100 * np.exp(-((xx - 32.3)**2 + (yy - 30.6)**2) / 18.0)
             + 60 * np.exp(-((xx - 46.7)**2 + (yy - 29.2)**2) / 32.0))
    data = model + np.random.default_rng(0).normal(0, 0.5, model.shape)
    error = np.full(data.shape, 0.5)
    segm_data = np.zeros(data.shape, dtype=int)
    segm_data[model > 2.0] = 1
    segm_data[(segm_data == 1) & (xx >= 39)] = 2
    return data, error, SegmentationImage(segm_data)


MASK_METHODS = ('correct', 'mask', 'none')
PHOT_METHODS = ('kron_photometry', 'circular_photometry')


def run_photometry(cat, method, **kwargs):
    """
    Run Kron photometry with the catalog's ``kron_params`` or circular
    photometry with a radius of 10 pixels.
    """
    if method == 'kron_photometry':
        return cat.kron_photometry(cat.kron_params, **kwargs)
    return cat.circular_photometry(10.0, **kwargs)


@pytest.mark.parametrize('method', PHOT_METHODS)
@pytest.mark.parametrize('mask_method', MASK_METHODS)
def test_photometry_aperture_mask_method_default(blended_pair_inputs,
                                                 method, mask_method):
    """
    Test that aperture_mask_method=None and the catalog's own value
    both give the photometry of the catalog's aperture_mask_method.
    """
    data, error, segm = blended_pair_inputs
    cat = SourceCatalog(data, segm, error=error,
                        aperture_mask_method=mask_method)
    flux0, flux_err0 = run_photometry(cat, method)
    for value in (None, mask_method):
        flux, flux_err = run_photometry(cat, method,
                                        aperture_mask_method=value)
        assert_equal(flux, flux0)
        assert_equal(flux_err, flux_err0)


@pytest.mark.parametrize('method', PHOT_METHODS)
def test_photometry_aperture_mask_method_neighbor_flux(blended_pair_inputs,
                                                       method):
    """
    Test that the 'none' method includes the flux of the neighboring
    source, which 'mask' excludes and 'correct' replaces.
    """
    data, error, segm = blended_pair_inputs
    cat = SourceCatalog(data, segm, error=error)
    fluxes = {mask_method: run_photometry(
        cat, method, aperture_mask_method=mask_method)[0]
        for mask_method in MASK_METHODS}
    assert np.all(fluxes['none'] > fluxes['correct'])
    assert np.all(fluxes['correct'] > fluxes['mask'])


@pytest.mark.parametrize('cat_method', MASK_METHODS)
@pytest.mark.parametrize('call_method', MASK_METHODS)
def test_circular_photometry_aperture_mask_method(blended_pair_inputs,
                                                  cat_method, call_method):
    """
    Test that circular_photometry with a per-call aperture_mask_method
    matches a catalog created with that aperture_mask_method.
    """
    data, error, segm = blended_pair_inputs
    cat = SourceCatalog(data, segm, error=error,
                        aperture_mask_method=cat_method)
    ref = SourceCatalog(data, segm, error=error,
                        aperture_mask_method=call_method)
    flux, flux_err = cat.circular_photometry(
        10.0, aperture_mask_method=call_method)
    flux_ref, flux_err_ref = ref.circular_photometry(10.0)
    assert_equal(flux, flux_ref)
    assert_equal(flux_err, flux_err_ref)
    assert cat.aperture_mask_method == cat_method


@pytest.mark.parametrize('cat_method', MASK_METHODS)
@pytest.mark.parametrize('call_method', MASK_METHODS)
def test_kron_photometry_aperture_mask_method(blended_pair_inputs,
                                              cat_method, call_method):
    """
    Test that kron_photometry with a per-call aperture_mask_method
    sums the pixels selected by that method within the catalog's Kron
    apertures.
    """
    data, error, segm = blended_pair_inputs
    cat = SourceCatalog(data, segm, error=error,
                        aperture_mask_method=cat_method)
    flux, flux_err = cat.kron_photometry(cat.kron_params,
                                         aperture_mask_method=call_method)

    # The reference changes the catalog attribute after its Kron
    # apertures are cached
    ref = SourceCatalog(data, segm, error=error,
                        aperture_mask_method=cat_method)
    _ = ref.kron_aperture
    ref.aperture_mask_method = call_method
    flux_ref, flux_err_ref = ref.kron_photometry(ref.kron_params)
    assert_equal(flux, flux_ref)
    assert_equal(flux_err, flux_err_ref)

    if call_method == 'correct':
        return
    for i, (label, aper) in enumerate(zip(cat.labels, cat.kron_aperture,
                                          strict=True)):
        mask = None
        if call_method == 'mask':
            mask = (segm.data != 0) & (segm.data != label)
        tbl = aperture_photometry(data, aper, error=error, mask=mask)
        assert_allclose(flux[i], tbl['aperture_sum'][0], rtol=1e-12)
        assert_allclose(flux_err[i], tbl['aperture_sum_err'][0],
                        rtol=1e-12)


@pytest.mark.parametrize('method', PHOT_METHODS)
def test_photometry_aperture_mask_method_catalog_unchanged(
        blended_pair_inputs, method):
    """
    Test that a per-call aperture_mask_method, used before any other
    property is computed, does not change the catalog's properties.
    """
    data, error, segm = blended_pair_inputs
    cat = SourceCatalog(data, segm, error=error,
                        aperture_mask_method='mask')
    run_photometry(cat, method, aperture_mask_method='none')
    assert cat.aperture_mask_method == 'mask'

    ref = SourceCatalog(data, segm, error=error,
                        aperture_mask_method='mask')
    for attr in ('kron_radius', 'kron_flux', 'kron_flux_err',
                 'centroid_win'):
        assert_equal(getattr(cat, attr), getattr(ref, attr))
    assert_equal(cat.flux_radius(0.5), ref.flux_radius(0.5))
    assert_equal(run_photometry(cat, method), run_photometry(ref, method))


@pytest.mark.parametrize('method', PHOT_METHODS)
def test_photometry_aperture_mask_method_invalid(blended_pair_inputs,
                                                 method):
    """
    Test that an invalid aperture_mask_method raises an error.
    """
    data, error, segm = blended_pair_inputs
    cat = SourceCatalog(data, segm, error=error)
    match = "aperture_mask_method must be 'none', 'mask', or 'correct'"
    with pytest.raises(ValueError, match=match):
        run_photometry(cat, method, aperture_mask_method='blank')


@pytest.mark.parametrize('call_method', ['none', 'mask'])
def test_photometry_aperture_mask_method_detection_catalog(
        blended_pair_inputs, call_method):
    """
    Test that a per-call aperture_mask_method applies to the photometry
    of a catalog with a detection catalog, whose apertures are used.
    """
    data, error, segm = blended_pair_inputs
    rng = np.random.default_rng(1)
    data2 = 2.0 * data + rng.normal(0, 1.0, data.shape)
    detcat = SourceCatalog(data, segm, error=error)
    cat = SourceCatalog(data2, segm, error=error, detection_catalog=detcat)
    kron_flux, _ = cat.kron_photometry(cat.kron_params,
                                       aperture_mask_method=call_method)
    circ_flux, _ = cat.circular_photometry(
        10.0, aperture_mask_method=call_method)
    assert cat.aperture_mask_method == 'correct'

    for i, label in enumerate(segm.labels):
        mask = None
        if call_method == 'mask':
            mask = (segm.data != 0) & (segm.data != label)
        kron = aperture_photometry(data2, detcat.kron_aperture[i],
                                   mask=mask)
        aper = CircularAperture(detcat.centroid[i], 10.0)
        circ = aperture_photometry(data2, aper, mask=mask)
        assert_allclose(kron_flux[i], kron['aperture_sum'][0], rtol=1e-12)
        assert_allclose(circ_flux[i], circ['aperture_sum'][0], rtol=1e-12)
