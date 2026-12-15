# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the background_2d module.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.nddata import CCDData, NDData
from astropy.stats import SigmaClip, biweight_location, biweight_scale
from astropy.utils.exceptions import AstropyUserWarning
from astropy.utils.masked import Masked
from numpy.testing import assert_allclose, assert_equal

from photutils.background import (Background2D, BiweightLocationBackground,
                                  BiweightScaleBackgroundRMS,
                                  BkgZoomInterpolator, MADStdBackgroundRMS,
                                  MeanBackground, MedianBackground,
                                  MMMBackground, ModeEstimatorBackground,
                                  SExtractorBackground, StdBackgroundRMS)
from photutils.utils._optional_deps import HAS_MATPLOTLIB
from photutils.utils.exceptions import PhotutilsDeprecationWarning


@pytest.fixture
def test_data():
    """
    Create test data for Background2D tests.
    """
    return np.ones((100, 100))


@pytest.fixture
def bkg_rms(test_data):
    """
    Expected background RMS for test data.
    """
    return np.zeros(test_data.shape)


@pytest.fixture
def bkg_mesh():
    """
    Expected background mesh for test data.
    """
    return np.ones((4, 4))


@pytest.fixture
def bkg_rms_mesh():
    """
    Expected background RMS mesh for test data.
    """
    return np.zeros((4, 4))


@pytest.fixture(params=['quantity', 'nddata_with_unit', 'ccddata'])
def nddata_variant(request, test_data):
    """
    Create different variants of input data with units for testing.
    """
    if request.param == 'quantity':
        return test_data << u.ct
    if request.param == 'nddata_with_unit':
        return NDData(test_data, unit=u.ct)
    return CCDData(test_data, unit=u.ct)


@pytest.fixture
def nddata_no_unit(test_data):
    """
    Create NDData without units for testing.
    """
    return NDData(test_data, unit=None)


class TestBackground2D:
    """
    Test the Background2D class.
    """
    @pytest.mark.parametrize('filter_size', [(1, 1), (3, 3)])
    def test_background(self, filter_size, test_data, bkg_rms, bkg_mesh,
                        bkg_rms_mesh):
        """
        Test with different filter sizes.
        """
        bkg = Background2D(test_data, (25, 25), filter_size=filter_size)
        assert_allclose(bkg.background, test_data)
        assert_allclose(bkg.background_rms, bkg_rms)
        assert_allclose(bkg.background_mesh, bkg_mesh)
        assert_allclose(bkg.background_rms_mesh, bkg_rms_mesh)
        assert bkg.background_median == 1.0
        assert bkg.background_rms_median == 0.0
        assert bkg.n_pixels_mesh.shape == (4, 4)
        assert bkg.n_pixels_map.shape == test_data.shape

    @pytest.mark.parametrize('box_size', [(25, 25), (23, 22)])
    @pytest.mark.parametrize('dtype', ['int', 'int32', 'float32'])
    def test_background_dtype(self, box_size, dtype, test_data, bkg_rms):
        """
        Test that the output background and RMS have the same dtype as
        the input data, or are floating point if the input is integer.
        """
        filter_size = 3
        data2 = test_data.copy().astype(dtype)
        bkg = Background2D(data2, box_size, filter_size=filter_size)
        if data2.dtype.kind == 'f':
            assert bkg.background.dtype == data2.dtype
            assert bkg.background_rms.dtype == data2.dtype
            assert bkg.background_mesh.dtype == data2.dtype
            assert bkg.background_rms_mesh.dtype == data2.dtype
        else:
            assert np.issubdtype(bkg.background.dtype, np.floating)
            assert np.issubdtype(bkg.background_rms.dtype, np.floating)
            assert np.issubdtype(bkg.background_mesh.dtype, np.floating)
            assert np.issubdtype(bkg.background_rms_mesh.dtype,
                                 np.floating)
        assert bkg.n_pixels_map.dtype == int
        assert bkg.n_pixels_mesh.dtype == int
        assert_allclose(bkg.background, data2)
        assert_allclose(bkg.background_rms, bkg_rms)
        assert bkg.background_median == 1.0
        assert bkg.background_rms_median == 0.0
        assert bkg.n_pixels_map.shape == test_data.shape

    def test_background_nddata(self, test_data, bkg_rms, bkg_mesh,
                               bkg_rms_mesh, nddata_variant,
                               nddata_no_unit):
        """
        Test with NDData and CCDData, and also test units.
        """
        bkg = Background2D(nddata_variant, (25, 25), filter_size=3)
        assert isinstance(bkg.background, u.Quantity)
        assert isinstance(bkg.background_rms, u.Quantity)
        assert isinstance(bkg.background_median, u.Quantity)
        assert isinstance(bkg.background_rms_median, u.Quantity)

        bkg = Background2D(nddata_no_unit, (25, 25), filter_size=3)
        assert_allclose(bkg.background, test_data)
        assert_allclose(bkg.background_rms, bkg_rms)
        assert_allclose(bkg.background_mesh, bkg_mesh)
        assert_allclose(bkg.background_rms_mesh, bkg_rms_mesh)
        assert bkg.background_median == 1.0
        assert bkg.background_rms_median == 0.0

    def test_background_rect(self):
        """
        Regression test for interpolators with nonsquare input data.
        """
        data = np.arange(12).reshape(3, 4)
        rms = np.zeros((3, 4))
        bkg = Background2D(data, (1, 1), filter_size=1)
        assert_allclose(bkg.background, data, atol=0.005)
        assert_allclose(bkg.background_rms, rms)
        assert_allclose(bkg.background_mesh, data)
        assert_allclose(bkg.background_rms_mesh, rms)
        assert bkg.background_median == 5.5
        assert bkg.background_rms_median == 0.0

    def test_background_nonconstant_data(self, test_data, bkg_mesh):
        """
        Test on nonconstant data to ensure that the background mesh
        is computed correctly and that the background is properly
        interpolated.
        """
        data = np.copy(test_data)
        data[25:50, 50:75] = 10.0
        bkg_low_res = np.copy(bkg_mesh)
        bkg_low_res[1, 2] = 10.0
        bkg1 = Background2D(data, (25, 25), filter_size=(1, 1))
        assert_allclose(bkg1.background_mesh, bkg_low_res)
        assert bkg1.background.shape == data.shape

        rng = np.random.default_rng(0)
        data = rng.normal(1.0, 0.1, (121, 289))
        mask = np.zeros(data.shape, dtype=bool)
        mask[50:100, 50:100] = True
        bkg = Background2D(data, (25, 25), mask=mask)
        assert np.mean(bkg.background) < 1.0
        assert np.mean(bkg.background_rms) < 1.0
        assert bkg.background_median < 1.0
        assert bkg.background_rms_median < 0.1
        assert bkg.n_pixels_mesh.shape == (5, 12)
        assert bkg.n_pixels_map.shape == data.shape

    def test_bkg_estimator_not_mutated(self, test_data):
        """
        Test that user-supplied estimator objects are not mutated.

        Background2D silences sigma clipping on the internal copy of the
        estimators. The original objects passed by the caller must be
        left unchanged.
        """
        sigclip = SigmaClip(sigma=3.0)
        bkg_est = MeanBackground(sigma_clip=sigclip)
        bkgrms_est = MedianBackground(sigma_clip=sigclip)

        # Remember the sigma_clip values before the call
        assert bkg_est.sigma_clip is sigclip
        assert bkgrms_est.sigma_clip is sigclip

        Background2D(test_data, (25, 25), bkg_estimator=bkg_est,
                     bkg_rms_estimator=bkgrms_est)

        # Check that original sigma_clip values are unchanged after the
        # call
        assert bkg_est.sigma_clip is sigclip
        assert bkgrms_est.sigma_clip is sigclip

    def test_filter_threshold_rms_mesh_before_mesh(self):
        """
        Test that accessing background_rms_mesh before background_mesh
        gives sensible results when filter_threshold is set.
        """
        data = np.ones((100, 100))
        data[25:50, 50:75] = 10.0
        bkg = Background2D(data, (25, 25), filter_size=(3, 3),
                           filter_threshold=9.0)

        # Access rms_mesh first, then the regular mesh
        rms_mesh = bkg.background_rms_mesh
        mesh = bkg.background_mesh
        assert rms_mesh.shape == (4, 4)
        assert mesh.shape == (4, 4)

        # Both should still give sensible results
        assert_allclose(mesh[1, 2], 1.0, atol=0.01)

    def test_rms_mesh_before_mesh_no_filter_threshold(self):
        """
        Test that accessing background_rms_mesh before background_mesh
        works when filter_threshold is None (the default).
        """
        data = np.ones((101, 101))
        coverage_mask = np.zeros(data.shape, dtype=bool)
        coverage_mask[50:, 50:] = True
        bkg = Background2D(data, 50, coverage_mask=coverage_mask)

        # Access rms_mesh first, then the regular mesh
        rms_mesh = bkg.background_rms_mesh
        mesh = bkg.background_mesh
        assert rms_mesh.shape == mesh.shape

    @pytest.mark.parametrize('filter_threshold', [None, 9.0])
    def test_mesh_access_order_independent(self, filter_threshold):
        """
        Test that the background_mesh and background_rms_mesh values do
        not depend on the order in which they are first accessed, with
        and without filter_threshold.
        """
        data = np.ones((100, 100))
        data[25:50, 50:75] = 10.0

        bkg1 = Background2D(data, (25, 25), filter_size=(3, 3),
                            filter_threshold=filter_threshold)
        mesh1 = bkg1.background_mesh
        rms_mesh1 = bkg1.background_rms_mesh

        bkg2 = Background2D(data, (25, 25), filter_size=(3, 3),
                            filter_threshold=filter_threshold)
        rms_mesh2 = bkg2.background_rms_mesh
        mesh2 = bkg2.background_mesh

        assert_allclose(mesh1, mesh2)
        assert_allclose(rms_mesh1, rms_mesh2)

    @pytest.mark.parametrize('n_threads', [2, 8])
    def test_n_threads(self, n_threads):
        """
        Test that multithreaded box statistics give identical results
        to the single-threaded computation.

        The data shape is not an integer multiple of the box size, so
        the extra row, column, and corner boxes are also exercised.
        """
        rng = np.random.default_rng(0)
        data = rng.normal(1.0, 0.5, (121, 289))
        data[50:60, 50:60] = 1000.0
        mask = np.zeros(data.shape, dtype=bool)
        mask[50:60, 50:60] = True

        bkg1 = Background2D(data, (25, 25), mask=mask)
        bkg2 = Background2D(data, (25, 25), mask=mask, n_threads=n_threads)
        assert bkg2.n_threads == n_threads
        assert_equal(bkg1.background_mesh, bkg2.background_mesh)
        assert_equal(bkg1.background_rms_mesh, bkg2.background_rms_mesh)
        assert_equal(bkg1.n_pixels_mesh, bkg2.n_pixels_mesh)
        # The multithreaded full-size interpolation is identical up to
        # floating-point rounding
        assert_allclose(bkg1.background, bkg2.background, rtol=1e-10)
        assert_allclose(bkg1.background_rms, bkg2.background_rms,
                        rtol=1e-10)

    def test_n_threads_no_sigma_clip(self):
        """
        Test multithreading with sigma clipping disabled.
        """
        rng = np.random.default_rng(0)
        data = rng.normal(1.0, 0.5, (100, 100))
        bkg1 = Background2D(data, (25, 25), sigma_clip=None)
        bkg2 = Background2D(data, (25, 25), sigma_clip=None, n_threads=4)
        assert_equal(bkg1.background_mesh, bkg2.background_mesh)
        assert_equal(bkg1.background_rms_mesh, bkg2.background_rms_mesh)

    def test_n_threads_single_box_row(self):
        """
        Test that n_threads larger than the number of box rows falls
        back to a single-chunk (serial) computation.
        """
        data = np.ones((25, 100))
        bkg = Background2D(data, (25, 25), n_threads=8)
        assert bkg.background_mesh.shape == (1, 4)
        assert_allclose(bkg.background, data)

    def test_invalid_n_threads(self, test_data):
        """
        Test that an error is raised if n_threads is not a positive
        integer.
        """
        match = 'n_threads must be a positive integer'
        for n_threads in (0, -1):
            with pytest.raises(ValueError, match=match):
                Background2D(test_data, (25, 25), n_threads=n_threads)
        match = 'n_threads must be an integer'
        for n_threads in (2.0, 2.5, True, np.True_):
            with pytest.raises(TypeError, match=match):
                Background2D(test_data, (25, 25), n_threads=n_threads)

    def test_no_sigma_clipping(self, test_data):
        """
        Test bkg_estimator inputs without sigma clipping.
        """
        data = np.copy(test_data)
        data[10, 10] = 100.0
        bkg1 = Background2D(data, (25, 25), filter_size=(1, 1),
                            bkg_estimator=MeanBackground())
        bkg2 = Background2D(data, (25, 25), filter_size=(1, 1),
                            sigma_clip=None, bkg_estimator=MeanBackground())

        assert bkg2.background_mesh[0, 0] > bkg1.background_mesh[0, 0]

    def test_function_estimators(self, test_data):
        """
        Test with user-defined functions for bkg_estimator and
        bkg_rms_estimator.
        """
        def bkg_func(data, *, axis=None):
            return np.nanmean(data, axis=axis)

        def bkgrms_func(data, *, axis=None):
            return np.nanstd(data, axis=axis)

        bkg = Background2D(test_data, (25, 25), filter_size=(1, 1),
                           sigma_clip=None, bkg_estimator=bkg_func,
                           bkg_rms_estimator=bkgrms_func)
        assert_allclose(bkg.background, test_data)
        assert_allclose(bkg.background_rms, np.zeros(test_data.shape))

    def test_integer_input_background_not_truncated(self):
        """
        Test that the background is not truncated when the input data is
        integer type.
        """
        data = np.array([[1, 2], [1, 2]], dtype=int)
        bkg = Background2D(data, (2, 2), filter_size=(1, 1),
                           sigma_clip=None, bkg_estimator=MeanBackground())
        assert_allclose(bkg.background_mesh, [[1.5]])
        assert_allclose(bkg.background, np.full(data.shape, 1.5))
        assert np.issubdtype(bkg.background.dtype, np.floating)

    def test_excluded_boxes_flip(self):
        """
        Test that flipping the image flips the meshes when excluded
        boxes are interpolated from equidistant neighboring boxes.
        """
        rng = np.random.default_rng(0)
        data = rng.normal(10.0, 2.0, (150, 150))
        mask = np.zeros(data.shape, dtype=bool)
        box_mask = rng.random((15, 15)) < 0.3
        mask[np.kron(box_mask, np.ones((10, 10), dtype=bool))] = True

        bkg = Background2D(data, 10, mask=mask)
        bkg_flip = Background2D(data[:, ::-1], 10, mask=mask[:, ::-1])
        assert np.any(mask)
        assert_allclose(bkg_flip.background_mesh[:, ::-1],
                        bkg.background_mesh, rtol=1e-12)
        assert_allclose(bkg_flip.background_rms_mesh[:, ::-1],
                        bkg.background_rms_mesh, rtol=1e-12)

    def test_resizing(self):
        """
        Test that the background mesh is resized correctly when the
        input data dimensions are not integer multiples of the box size.
        """
        shape1 = (128, 256)
        shape2 = (129, 256)
        box_size = (16, 16)
        data1 = np.ones(shape1)
        data2 = np.ones(shape2)
        bkg1 = Background2D(data1, box_size)
        bkg2 = Background2D(data2, box_size)
        assert bkg1.background_mesh.shape == (8, 16)
        assert bkg2.background_mesh.shape == (9, 16)
        assert bkg1.background.shape == shape1
        assert bkg2.background.shape == shape2

    @pytest.mark.parametrize('box_size', ([(25, 25), (23, 22)]))
    def test_background_mask(self, box_size, test_data, bkg_rms):
        """
        Test with an input mask with different box sizes.

        Note that box_size=(23, 22) tests the resizing of the image and
        mask.
        """
        data = np.copy(test_data)
        data[25:50, 25:50] = 100.0
        mask = np.zeros(test_data.shape, dtype=bool)
        mask[25:50, 25:50] = True
        bkg = Background2D(data, box_size, filter_size=(1, 1), mask=mask,
                           bkg_estimator=MeanBackground())
        assert_allclose(bkg.background, test_data, rtol=2.0e-5)
        assert_allclose(bkg.background_rms, bkg_rms)

    def test_mask(self, test_data):
        """
        Test with an input mask.
        """
        data = np.copy(test_data)
        data[25:50, 25:50] = 100.0
        mask = np.zeros(test_data.shape, dtype=bool)
        mask[25:50, 25:50] = True
        bkg1 = Background2D(data, (25, 25), filter_size=(1, 1), mask=None,
                            bkg_estimator=MeanBackground())
        assert np.all(bkg1.n_pixels_map == 625)
        assert np.all(bkg1.n_pixels_mesh == 625)
        assert bkg1.background.shape == data.shape
        assert_allclose(bkg1.background_mesh[0, 0], 1.0)
        assert_allclose(bkg1.background_mesh[1, 1], 100.0)
        assert np.all(bkg1.background_rms_mesh == 0.0)

        bkg2 = Background2D(data, (25, 25), filter_size=(1, 1), mask=mask,
                            bkg_estimator=MeanBackground())

        ngoodpix = test_data.size - 625
        assert np.count_nonzero(bkg2.n_pixels_map == 625) == ngoodpix
        assert np.count_nonzero(bkg2.n_pixels_mesh == 625) == 15
        assert bkg2.background.shape == data.shape
        assert_allclose(bkg2.background_mesh, 1.0)
        assert np.all(bkg2.background_rms_mesh == 0.0)

    @pytest.mark.parametrize(('data_unit', 'fill_value', 'expected'), [
        (u.Jy, 5000.0 * u.mJy, 5.0),
        (u.Jy, 5.0 * u.Jy, 5.0),
        (u.Jy, np.float32(5.0), 5.0),
        (u.Jy, np.nan * u.Jy, np.nan),
        (None, 5.0 * u.one, 5.0),
    ])
    def test_fill_value_quantity(self, test_data, data_unit, fill_value,
                                 expected):
        """
        Test that a Quantity fill_value is converted to the units of the
        data.
        """
        mask = np.zeros(test_data.shape, dtype=bool)
        mask[:50, :50] = True
        data = test_data if data_unit is None else test_data * data_unit
        bkg = Background2D(data, (25, 25), coverage_mask=mask,
                           fill_value=fill_value)
        if isinstance(fill_value, u.Quantity):
            assert bkg.fill_value is fill_value
        else:
            assert bkg.fill_value == fill_value
            assert type(bkg.fill_value) is float

        background = bkg.background
        background_rms = bkg.background_rms
        if data_unit is not None:
            background = background.to_value(data_unit)
            background_rms = background_rms.to_value(data_unit)
        assert_equal(background[:50, :50], expected)
        assert_equal(background_rms[:50, :50], expected)

    def test_fill_value_set_after_init(self, test_data):
        """
        Test that a fill_value assigned after the class is created is
        used (and converted to the data units) for the output maps.
        """
        mask = np.zeros(test_data.shape, dtype=bool)
        mask[:50, :50] = True
        bkg = Background2D(test_data * u.Jy, (25, 25), coverage_mask=mask)
        bkg.fill_value = 3000.0 * u.mJy
        assert_equal(bkg.background[:50, :50].to_value(u.Jy), 3.0)
        assert_equal(bkg.background_rms[:50, :50].to_value(u.Jy), 3.0)

        bkg = Background2D(test_data * u.Jy, (25, 25), coverage_mask=mask)
        bkg.fill_value = 'a'
        match = 'fill_value must be a real number or a scalar Quantity'
        with pytest.raises(TypeError, match=match):
            _ = bkg.background

    @pytest.mark.parametrize(('data_unit', 'fill_value'), [
        (u.Jy, 5.0 * u.m),
        (None, 5.0 * u.Jy),
    ])
    def test_fill_value_incompatible_units(self, test_data, data_unit,
                                           fill_value):
        data = test_data if data_unit is None else test_data * data_unit
        match = ('fill_value must have units that can be converted to the '
                 'data units')
        with pytest.raises(ValueError, match=match):
            Background2D(data, (25, 25), fill_value=fill_value)

    @pytest.mark.parametrize('fill_value', ['a', [1.0, 2.0], None,
                                            [1.0, 2.0] * u.Jy])
    def test_fill_value_invalid_type(self, test_data, fill_value):
        match = 'fill_value must be a real number or a scalar Quantity'
        with pytest.raises(TypeError, match=match):
            Background2D(test_data * u.Jy, (25, 25), fill_value=fill_value)

    @pytest.mark.parametrize('fill_value', [0.0, np.nan, -1.0])
    def test_coverage_mask(self, fill_value, test_data):
        """
        Test with an input coverage mask.
        """
        data = np.copy(test_data)
        data[:50, :50] = np.nan
        mask = np.isnan(data)

        bkg1 = Background2D(data, (25, 25), filter_size=(1, 1),
                            coverage_mask=mask, fill_value=fill_value,
                            bkg_estimator=MeanBackground())
        assert_equal(bkg1.background[:50, :50], fill_value)
        assert_equal(bkg1.background_rms[:50, :50], fill_value)

        # Test that combined mask and coverage_mask gives the same
        # results. The input masks cover all of the nonfinite values,
        # so no warning should be issued.
        mask = np.zeros(test_data.shape, dtype=bool)
        coverage_mask = np.zeros(test_data.shape, dtype=bool)
        mask[:50, :25] = True
        coverage_mask[:50, 25:50] = True
        bkg2 = Background2D(data, (25, 25), filter_size=(1, 1), mask=mask,
                            coverage_mask=coverage_mask, fill_value=0.0,
                            bkg_estimator=MeanBackground())
        assert_allclose(bkg1.background_mesh, bkg2.background_mesh)
        assert_allclose(bkg1.background_rms_mesh, bkg2.background_rms_mesh)

    def test_mask_nonfinite(self, test_data):
        """
        Test that nonfinite values in the input data are masked and a
        warning is issued.
        """
        data = test_data.copy()
        data[0, 0:50] = np.nan
        match = 'Input data contains nonfinite values'
        with pytest.warns(AstropyUserWarning, match=match):
            bkg = Background2D(data, (25, 25), filter_size=(1, 1))
        assert_allclose(bkg.background, test_data, rtol=1e-5)

        # A warning is also issued when an input mask is given that
        # does not cover the nonfinite values
        mask = np.zeros(test_data.shape, dtype=bool)
        mask[60:70, 60:70] = True
        with pytest.warns(AstropyUserWarning, match=match):
            bkg = Background2D(data, (25, 25), filter_size=(1, 1),
                               mask=mask)
        assert_allclose(bkg.background, test_data, rtol=1e-5)

    def test_mask_with_already_masked_nans(self, test_data):
        """
        Test masked invalid values.

        These tests should not issue a warning.
        """
        data = test_data.copy()
        data[50, 25:50] = np.nan
        mask = np.isnan(data)

        bkg = Background2D(data, (25, 25), filter_size=(1, 1), mask=mask)
        assert_allclose(bkg.background, test_data, rtol=1e-5)

        bkg = Background2D(data, (25, 25), filter_size=(1, 1),
                           coverage_mask=mask)
        assert bkg.background.shape == data.shape

        mask = np.zeros(data.shape, dtype=bool)
        coverage_mask = np.zeros(data.shape, dtype=bool)
        mask[50, 25:30] = True
        coverage_mask[50, 30:50] = True
        bkg = Background2D(data, (25, 25), filter_size=(1, 1), mask=mask,
                           coverage_mask=coverage_mask)
        assert bkg.background.shape == data.shape

    def test_masked_array(self, test_data):
        """
        Test that masked arrays are handled correctly.
        """
        data = test_data.copy()
        data[0, 0:50] = True
        mask = np.zeros(test_data.shape, dtype=bool)
        mask[0, 0:50] = True
        data_ma1 = np.ma.MaskedArray(test_data, mask=mask)
        data_ma2 = np.ma.MaskedArray(data, mask=mask)

        bkg1 = Background2D(data, (25, 25), filter_size=(1, 1))
        bkg2 = Background2D(data_ma1, (25, 25), filter_size=(1, 1))
        bkg3 = Background2D(data_ma2, (25, 25), filter_size=(1, 1))
        assert_allclose(bkg1.background, bkg2.background, rtol=1e-5)
        assert_allclose(bkg2.background, bkg3.background, rtol=1e-5)

    def test_completely_masked(self, test_data):
        """
        Test that an error is raised if all pixels are masked.
        """
        mask = np.ones(test_data.shape, dtype=bool)
        match = 'All input pixels are masked. Cannot compute a background.'
        with pytest.raises(ValueError, match=match):
            Background2D(test_data, (25, 25), mask=mask)
        with pytest.raises(ValueError, match=match):
            Background2D(test_data, (25, 25), coverage_mask=mask)

        mask = np.zeros(test_data.shape, dtype=bool)
        coverage_mask = np.zeros(test_data.shape, dtype=bool)
        mask[:, 0:40] = True
        coverage_mask[:, 40:] = True
        with pytest.raises(ValueError, match=match):
            Background2D(test_data, (25, 25), mask=mask,
                         coverage_mask=coverage_mask)

        data = test_data.copy()
        data[:] = np.nan
        match = r'Input data contains all nonfinite \(NaN or infinity\)'
        with pytest.raises(ValueError, match=match):
            Background2D(data, (25, 25))

    def test_zero_padding(self, test_data, bkg_rms):
        """
        Test case where padding is added only on one axis.
        """
        bkg = Background2D(test_data, (25, 22), filter_size=(1, 1))
        assert_allclose(bkg.background, test_data, rtol=1e-5)
        assert_allclose(bkg.background_rms, bkg_rms)
        assert bkg.background_median == 1.0
        assert bkg.background_rms_median == 0.0

        bkg = Background2D(test_data, (22, 25), filter_size=(1, 1))
        assert_allclose(bkg.background, test_data, rtol=1e-5)
        assert_allclose(bkg.background_rms, bkg_rms)
        assert bkg.background_median == 1.0
        assert bkg.background_rms_median == 0.0

    def test_exclude_percentile(self, test_data):
        """
        Test that the exclude_percentile parameter excludes the correct
        pixels.
        """
        data = np.copy(test_data)
        data[0:50, 0:50] = np.nan
        match = 'Input data contains nonfinite values'
        with pytest.warns(AstropyUserWarning, match=match):
            bkg = Background2D(data, (25, 25), filter_size=(1, 1),
                               exclude_percentile=100.0)
        assert_equal(bkg.n_pixels_mesh[0:2, 0:2], np.zeros((2, 2)))
        assert bkg.n_pixels_mesh[-1, -1] == 625

        data = np.ones((111, 121))
        bkg = Background2D(data, box_size=10, exclude_percentile=100)
        assert_allclose(bkg.background_mesh, np.ones((12, 13)))

        data[:] = np.nan
        data[0, 0] = 1.0
        match1 = 'Input data contains nonfinite values'
        match2 = r'All boxes contain .* unmasked or finite pixels'
        ctx1 = pytest.warns(AstropyUserWarning, match=match1)
        ctx2 = pytest.raises(ValueError, match=match2)
        with ctx1, ctx2:
            Background2D(data, (10, 10))

    def test_exclude_percentile_zero(self, test_data):
        """
        Test that exclude_percentile=0 keeps fully unmasked boxes and
        excludes boxes with any masked pixels.
        """
        bkg = Background2D(test_data, (25, 25), filter_size=(1, 1),
                           sigma_clip=None, exclude_percentile=0)
        assert_allclose(bkg.background_mesh, np.ones((4, 4)))

        # A box with a single masked pixel is excluded. Its mesh value
        # is then interpolated from the other (unit-valued) boxes.
        data = np.copy(test_data)
        data[0:25, 0:25] = 5.0
        mask = np.zeros(data.shape, dtype=bool)
        mask[0, 0] = True
        bkg = Background2D(data, (25, 25), filter_size=(1, 1),
                           sigma_clip=None, mask=mask, exclude_percentile=0)
        assert_allclose(bkg.background_mesh[0, 0], 1.0)

        # The same box is included when exclude_percentile=100
        bkg = Background2D(data, (25, 25), filter_size=(1, 1),
                           sigma_clip=None, mask=mask,
                           exclude_percentile=100)
        assert_allclose(bkg.background_mesh[0, 0], 5.0)

    def test_exclude_percentile_boundary(self):
        """
        Test that a box with exactly exclude_percentile percent masked
        pixels is included.

        Only boxes with more than exclude_percentile percent masked
        pixels are excluded.
        """
        data = np.ones((10, 10))
        data[0, 0:10] = 5.0
        mask = np.zeros(data.shape, dtype=bool)
        mask[0, 0:10] = True  # Exactly 10% of the single box
        bkg = Background2D(data, (10, 10), filter_size=(1, 1),
                           sigma_clip=None, mask=mask,
                           exclude_percentile=10.0)
        assert_allclose(bkg.background_mesh, [[1.0]])
        assert bkg.n_pixels_mesh[0, 0] == 90

        # More than 10% masked excludes the only box
        mask[1, 0] = True
        match = 'All boxes contain fewer than'
        with pytest.raises(ValueError, match=match):
            Background2D(data, (10, 10), filter_size=(1, 1),
                         sigma_clip=None, mask=mask,
                         exclude_percentile=10.0)

    def test_exclude_percentile_boundary_rounding(self):
        """
        Test that a box with exactly exclude_percentile percent masked
        pixels is included for every integer percentage.

        For a 100-pixel box, ``(1 - p / 100) * 100`` rounds slightly
        above the exact number of unmasked pixels for some ``p`` (e.g.,
        41), which would exclude the box.
        """
        data = np.ones((10, 10))
        for percent in range(1, 100):
            mask = np.zeros(data.size, dtype=bool)
            mask[:percent] = True
            bkg = Background2D(data, (10, 10), filter_size=(1, 1),
                               sigma_clip=None,
                               mask=mask.reshape(data.shape),
                               exclude_percentile=float(percent))
            assert bkg.n_pixels_mesh[0, 0] == 100 - percent

    def test_filter_threshold(self, test_data, bkg_mesh):
        """
        Test that the filter_threshold parameter filters the correct
        pixels.
        """
        data = np.copy(test_data)
        data[25:50, 50:75] = 10.0
        bkg = Background2D(data, (25, 25), filter_size=(3, 3),
                           filter_threshold=9.0)
        assert_allclose(bkg.background, test_data)
        assert_allclose(bkg.background_mesh, bkg_mesh)
        bkg2 = Background2D(data, (25, 25), filter_size=(3, 3),
                            filter_threshold=11.0)  # No filtering
        assert bkg2.background_mesh[1, 2] == 10

    def test_filter_threshold_high(self, test_data, bkg_mesh):
        """
        Test that the filter_threshold parameter does not filter any
        pixels when it is set too high.
        """
        data = np.copy(test_data)
        data[25:50, 50:75] = 10.0
        ref_data = np.copy(bkg_mesh)
        ref_data[1, 2] = 10.0
        bkg = Background2D(data, (25, 25), filter_size=(3, 3),
                           filter_threshold=100.0)
        assert_allclose(bkg.background_mesh, ref_data)

    def test_filter_threshold_nofilter(self, test_data, bkg_mesh):
        """
        Test that the filter_threshold does not filter any pixels when
        the filter_size is (1, 1).
        """
        data = np.copy(test_data)
        data[25:50, 50:75] = 10.0
        ref_data = np.copy(bkg_mesh)
        ref_data[1, 2] = 10.0
        b = Background2D(data, (25, 25), filter_size=(1, 1),
                         filter_threshold=1.0)
        assert_allclose(b.background_mesh, ref_data)

    def test_scalar_sizes(self, test_data):
        """
        Test that scalar box_size and filter_size are correctly
        converted to tuples.
        """
        bkg1 = Background2D(test_data, (25, 25), filter_size=(3, 3))
        bkg2 = Background2D(test_data, 25, filter_size=3)
        assert_allclose(bkg1.background, bkg2.background)
        assert_allclose(bkg1.background_rms, bkg2.background_rms)

    def test_invalid_box_size(self, test_data):
        """
        Test that an error is raised if box_size has an invalid number
        of elements.
        """
        match = 'box_size must have 1 or 2 elements'
        with pytest.raises(ValueError, match=match):
            Background2D(test_data, (5, 5, 3))

    def test_invalid_filter_size(self, test_data):
        """
        Test that an error is raised if filter_size has an invalid
        number of elements.
        """
        match = 'filter_size must have 1 or 2 elements'
        with pytest.raises(ValueError, match=match):
            Background2D(test_data, (5, 5), filter_size=(3, 3, 3))

    def test_invalid_filter_threshold(self, test_data):
        """
        Test that an error is raised if filter_threshold is NaN or not a
        real number.
        """
        match = 'filter_threshold must not be NaN'
        with pytest.raises(ValueError, match=match):
            Background2D(test_data, (25, 25), filter_threshold=np.nan)

        match = 'filter_threshold must be a real number or a scalar Quantity'
        for value in ('a', [1.0, 2.0], [1.0, 2.0] * u.dimensionless_unscaled):
            with pytest.raises(TypeError, match=match):
                Background2D(test_data, (25, 25), filter_threshold=value)

        match = 'filter_threshold must not be NaN'
        with pytest.raises(ValueError, match=match):
            Background2D(test_data * u.Jy, (25, 25),
                         filter_threshold=np.nan * u.Jy)

        bkg = Background2D(test_data, (25, 25), filter_threshold=-np.inf)
        assert bkg.filter_threshold == -np.inf

        for value in (1, np.float32(1.5), np.array(2.0)):
            bkg = Background2D(test_data, (25, 25), filter_threshold=value)
            assert bkg.filter_threshold == value
            assert type(bkg.filter_threshold) is float

    def test_filter_threshold_quantity(self, test_data):
        """
        Test that a Quantity filter_threshold is converted to the units
        of the data.
        """
        data = np.copy(test_data)
        data[25:50, 50:75] = 10.0
        kwargs = {'box_size': (25, 25), 'filter_size': (3, 3)}
        expected = Background2D(data, filter_threshold=9.0, **kwargs)
        assert expected.background_mesh[1, 2] < 10.0

        bkg = Background2D(data * u.Jy, filter_threshold=9.0 * u.Jy, **kwargs)
        assert bkg.filter_threshold == 9.0 * u.Jy
        assert_allclose(bkg.background_mesh.to_value(u.Jy),
                        expected.background_mesh)

        bkg = Background2D(data * u.Jy, filter_threshold=9000.0 * u.mJy,
                           **kwargs)
        assert_allclose(bkg.background_mesh.to_value(u.Jy),
                        expected.background_mesh)

        # A plain number is in the units of the data
        bkg = Background2D(data * u.Jy, filter_threshold=np.float32(9.0),
                           **kwargs)
        assert type(bkg.filter_threshold) is float
        assert_allclose(bkg.background_mesh.to_value(u.Jy),
                        expected.background_mesh)

        # A dimensionless Quantity is valid for data without units
        bkg = Background2D(data, filter_threshold=9.0 * u.one, **kwargs)
        assert_allclose(bkg.background_mesh, expected.background_mesh)

        # The threshold is converted, so 9 mJy is below every box
        bkg = Background2D(data * u.Jy, filter_threshold=9.0 * u.mJy,
                           **kwargs)
        unfiltered = Background2D(data, **kwargs)
        assert_allclose(bkg.background_mesh.to_value(u.Jy),
                        unfiltered.background_mesh)

    @pytest.mark.parametrize(('data_unit', 'threshold'), [
        (u.Jy, 9.0 * u.m),
        (None, 9.0 * u.Jy),
    ])
    def test_filter_threshold_incompatible_units(self, test_data, data_unit,
                                                 threshold):
        data = test_data if data_unit is None else test_data * data_unit
        match = ('filter_threshold must have units that can be converted '
                 'to the data units')
        with pytest.raises(ValueError, match=match):
            Background2D(data, (25, 25), filter_threshold=threshold)

    def test_invalid_exclude_percentile(self, test_data):
        """
        Test that an error is raised if exclude_percentile is outside the
        range [0, 100].
        """
        match = r'exclude_percentile must be a number in the range \[0, 100\]'
        for exclude_percentile in (-1, np.nan):
            with pytest.raises(ValueError, match=match):
                Background2D(test_data, (5, 5),
                             exclude_percentile=exclude_percentile)
        match = r'exclude_percentile must be a number in the range \[0, 100\]'
        with pytest.raises(ValueError, match=match):
            Background2D(test_data, (5, 5), exclude_percentile=101)
        match = 'exclude_percentile must be a real number'
        with pytest.raises(TypeError, match=match):
            Background2D(test_data, (5, 5), exclude_percentile=True)

    def test_mask_nomask(self, test_data):
        """
        Test that mask and coverage_mask can be set to np.ma.nomask and
        that the background is computed correctly.
        """
        bkg = Background2D(test_data, (25, 25), filter_size=(1, 1),
                           mask=np.ma.nomask)
        assert not bkg._has_mask

        bkg = Background2D(test_data, (25, 25), filter_size=(1, 1),
                           coverage_mask=np.ma.nomask)
        assert bkg.coverage_mask is None

    def test_invalid_mask(self, test_data):
        """
        Test that an error is raised if the mask has an invalid shape or
        number of dimensions.
        """
        match = 'mask must have the same shape as data'
        with pytest.raises(ValueError, match=match):
            Background2D(test_data, (25, 25), filter_size=(1, 1),
                         mask=np.zeros((2, 2), dtype=bool))

        match = 'mask must be a 2D array'
        with pytest.raises(ValueError, match=match):
            Background2D(test_data, (25, 25), filter_size=(1, 1),
                         mask=np.zeros((2, 2, 2), dtype=bool))

    def test_invalid_coverage_mask(self, test_data):
        """
        Test that an error is raised if the coverage_mask has an invalid
        shape or number of dimensions.
        """
        match = 'coverage_mask must have the same shape as data'
        with pytest.raises(ValueError, match=match):
            Background2D(test_data, (25, 25), filter_size=(1, 1),
                         coverage_mask=np.zeros((2, 2), dtype=bool))

        match = 'coverage_mask must be a 2D array'
        with pytest.raises(ValueError, match=match):
            Background2D(test_data, (25, 25), filter_size=(1, 1),
                         coverage_mask=np.zeros((2, 2, 2), dtype=bool))

    @pytest.mark.parametrize('name', ['mask', 'coverage_mask'])
    @pytest.mark.parametrize('dtype', [float, int])
    def test_invalid_mask_dtype(self, name, dtype, test_data):
        """
        Test that an error is raised if the mask or coverage_mask is
        not a boolean array.
        """
        mask = np.zeros(test_data.shape, dtype=dtype)
        match = f'{name} must be a boolean array'
        with pytest.raises(TypeError, match=match):
            Background2D(test_data, (25, 25), **{name: mask})

    @pytest.mark.parametrize('nddata_class', [NDData, CCDData])
    def test_nddata_mask(self, nddata_class):
        """
        Test that the mask of NDData input is respected and combined
        with the input mask.
        """
        data_values = np.ones((100, 100))
        data_values[0:25, 0:25] = 1e6
        data_values[25:50, 25:50] = 1e6
        data_mask = np.zeros(data_values.shape, dtype=bool)
        data_mask[0:25, 0:25] = True
        kwargs = {'unit': u.ct} if nddata_class is CCDData else {}
        data = nddata_class(data_values, mask=data_mask, **kwargs)

        mask = np.zeros(data_values.shape, dtype=bool)
        mask[25:50, 25:50] = True
        bkg = Background2D(data, (25, 25), filter_size=(1, 1), mask=mask)
        assert_allclose(np.asarray(bkg.background_mesh), 1.0)
        assert bkg.n_pixels_mesh[0, 0] == 0
        assert bkg.n_pixels_mesh[1, 1] == 0

        # NDData without a mask
        data = nddata_class(np.ones((100, 100)), **kwargs)
        bkg = Background2D(data, (25, 25), filter_size=(1, 1))
        assert bkg.n_pixels_mesh[0, 0] == 625

    @pytest.mark.parametrize('dtype', [int, float])
    def test_nddata_non_bool_mask(self, dtype):
        """
        Test that a nonboolean mask of NDData input raises an error.
        """
        data = NDData(np.ones((100, 100)),
                      mask=np.zeros((100, 100), dtype=dtype))
        match = 'mask must be a boolean array'
        with pytest.raises(TypeError, match=match):
            Background2D(data, (25, 25))

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_plot_meshes(self, test_data):
        """
        Test the plot_meshes method.

        This test should run without any errors, but there is no return
        value.
        """
        bkg = Background2D(test_data, (25, 25))
        bkg.plot_meshes(outlines=True)

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_plot_meshes_input_ax_no_outlines(self, test_data):
        """
        Test the plot_meshes method with an input axes and no box
        outlines.
        """
        # matplotlib is an optional dependency
        import matplotlib.pyplot as plt

        bkg = Background2D(test_data, (25, 25))
        fig, ax = plt.subplots()
        bkg.plot_meshes(ax=ax, outlines=False)
        assert len(ax.collections) == 1
        assert not ax.patches
        plt.close(fig)

    def test_repr(self):
        """
        Test the __repr__ method.
        """
        data = np.ones((300, 500))
        bkg = Background2D(data, (74, 99))
        cls_repr = repr(bkg)
        assert cls_repr.startswith(f'{bkg.__class__.__name__}')

        mask = np.zeros(data.shape, dtype=bool)
        mask[0:10, 0:10] = True
        bkg = Background2D(data, (74, 99), mask=mask)
        cls_repr = repr(bkg)
        assert cls_repr.startswith(f'{bkg.__class__.__name__}')
        assert 'mask' in cls_repr

        bkg = Background2D(data, (74, 99), coverage_mask=mask)
        cls_repr = repr(bkg)
        assert cls_repr.startswith(f'{bkg.__class__.__name__}')
        assert 'coverage_mask' in cls_repr

        bkg = Background2D(data * u.Jy, (74, 99), mask=mask)
        expected = ('Background2D(data=<array; shape=(300, 500), unit=Jy>, '
                    'box_size=[74, 99], mask=<array; shape=(300, 500)>,')
        assert repr(bkg).startswith(expected)

    def test_str(self):
        """
        Test the __str__ method.
        """
        data = np.ones((300, 500))
        bkg = Background2D(data, (74, 99))
        cls_str = str(bkg)
        assert cls_str.startswith('<photutils.background.Background2D>')

    def test_masks(self):
        """
        Test that the input data is not modified when a mask is applied
        and that the same background is computed whether the nonfinite
        values are masked or set to NaN.
        """
        arr = np.arange(25.0).reshape(5, 5)
        arr_orig = arr.copy()
        mask = np.zeros(arr.shape, dtype=bool)
        mask[0, 0] = True
        mask[-1, 0] = True
        mask[-1, -1] = True
        mask[0, -1] = True

        box_size = (2, 2)
        exclude_percentile = 100
        filter_size = 1
        bkg_estimator = MeanBackground()
        bkg1 = Background2D(arr, box_size, mask=mask,
                            exclude_percentile=exclude_percentile,
                            filter_size=filter_size,
                            bkg_estimator=bkg_estimator)
        bkgimg1 = bkg1.background
        assert_equal(arr, arr_orig)

        arr2 = arr.copy()
        arr2[mask] = np.nan
        arr3 = arr2.copy()
        match = 'Input data contains nonfinite values'
        with pytest.warns(AstropyUserWarning, match=match):
            bkg2 = Background2D(arr2, box_size, mask=None,
                                exclude_percentile=exclude_percentile,
                                filter_size=filter_size,
                                bkg_estimator=bkg_estimator)
        bkgimg2 = bkg2.background
        assert_equal(arr2, arr3)

        assert_allclose(bkgimg1, bkgimg2)

    @pytest.mark.parametrize('bkg_est', [MeanBackground(),
                                         SExtractorBackground()])
    def test_large_boxsize(self, bkg_est):
        """
        Test that when boxsize is the same as the image size that the
        input data is unchanged and that the background mesh is a single
        value equal to the background estimator applied to the entire
        image.
        """
        shape = (103, 107)
        data = np.ones(shape)
        data[50:55, 50:55] = 1000.0
        data[20:25, 20:25] = 1000.0
        box_size = data.shape
        filter_size = (3, 3)
        data_orig = data.copy()
        bkg = Background2D(data, box_size, filter_size=filter_size,
                           bkg_estimator=bkg_est)
        bkgim = bkg.background
        assert bkgim.shape == shape
        assert_equal(data, data_orig)

    def test_interpolator_keyword_deprecation(self, test_data):
        """
        Test that the interpolator keyword is deprecated.
        """
        match = 'BkgZoomInterpolator was deprecated in version 3.0'
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            interp = BkgZoomInterpolator()

        match = "'interpolator' was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            bkg = Background2D(test_data, (25, 25), interpolator=interp)

        assert_allclose(bkg.background, test_data)
        expected = ('interpolator=BkgZoomInterpolator(order=3, '
                    "mode='reflect', cval=0.0, clip=True))")
        assert repr(bkg).endswith(expected)

        bkg = Background2D(test_data, (25, 25))  # Should not raise
        assert_allclose(bkg.background, test_data)

        # The default interpolator is not shown because the keyword is
        # deprecated.
        assert 'interpolator' not in repr(bkg)
        assert 'interpolator' not in str(bkg)

    def test_background_box_size_one(self, test_data):
        """
        Test that when box_size is (1, 1) the background is equal to the
        input data.
        """
        bkg = Background2D(test_data, (1, 1), filter_size=(1, 1))
        assert_allclose(bkg.background, test_data, rtol=1e-5)

    def test_background_prime_dimensions(self):
        """
        Test with prime-number dimensions.
        """
        data = np.ones((97, 101))  # Prime dimensions
        bkg = Background2D(data, (10, 10))
        assert bkg.background.shape == data.shape
        assert_allclose(bkg.background, data, rtol=1e-5)

    def test_background_box_size_larger_than_image(self):
        """
        Test when box_size exceeds image dimensions.
        """
        data = np.ones((50, 60))
        bkg = Background2D(data, (100, 100))
        assert bkg.background.shape == data.shape
        # With box size larger than image, should get single mesh value
        assert bkg.background_mesh.shape == (1, 1)

        # Test with one box dimension larger than image
        bkg = Background2D(data, (100, 30))
        assert bkg.background.shape == data.shape
        assert bkg.background_mesh.shape == (1, 2)

        bkg = Background2D(data, (25, 100))
        assert bkg.background.shape == data.shape
        assert bkg.background_mesh.shape == (2, 1)

    def test_background_mesh_properties(self, test_data):
        """
        Test that the background mesh properties are consistent with the
        input data and box size.
        """
        bkg = Background2D(test_data, (25, 25))

        assert bkg.background_mesh.shape[0] * 25 >= test_data.shape[0]
        assert bkg.background_mesh.shape[1] * 25 >= test_data.shape[1]
        assert_allclose(bkg.background_median,
                        np.median(bkg.background_mesh))
        assert_allclose(bkg.background_rms_median,
                        np.median(bkg.background_rms_mesh))

    def test_input_data_not_mutated(self, test_data):
        """
        Test that the input data array is not modified by Background2D
        for various combinations of mask, coverage_mask, and box sizes
        that require padding.
        """
        # Basic case: no mask, no coverage_mask
        data = test_data.copy()
        data_orig = data.copy()
        Background2D(data, (25, 25))
        assert_equal(data, data_orig)

        # No mask, no coverage_mask, box_size same as image shape
        data = test_data.copy()
        data_orig = data.copy()
        Background2D(data, data.shape)
        assert_equal(data, data_orig)

        # With mask, box_size same as image shape
        data = test_data.copy()
        data_orig = data.copy()
        mask = np.zeros(data.shape, dtype=bool)
        mask[10:20, 10:20] = True
        Background2D(data, data.shape, mask=mask)
        assert_equal(data, data_orig)

        # With coverage_mask, box_size same as image shape
        data = test_data.copy()
        data_orig = data.copy()
        mask = np.zeros(data.shape, dtype=bool)
        mask[10:20, 10:20] = True
        Background2D(data, data.shape, coverage_mask=mask)
        assert_equal(data, data_orig)

        # With outliers in the data (exercises sigma-clipping path)
        data = test_data.copy()
        data[10, 10] = 1000.0
        data_orig = data.copy()
        Background2D(data, (25, 25))
        assert_equal(data, data_orig)

        # With mask
        data = test_data.copy()
        data_orig = data.copy()
        mask = np.zeros(data.shape, dtype=bool)
        mask[10:20, 10:20] = True
        Background2D(data, (25, 25), mask=mask)
        assert_equal(data, data_orig)

        # With coverage_mask
        data = test_data.copy()
        data_orig = data.copy()
        coverage_mask = np.zeros(data.shape, dtype=bool)
        coverage_mask[50:, 50:] = True
        Background2D(data, (25, 25), coverage_mask=coverage_mask)
        assert_equal(data, data_orig)

        # With both mask and coverage_mask
        data = test_data.copy()
        data_orig = data.copy()
        mask = np.zeros(data.shape, dtype=bool)
        mask[10:20, 10:20] = True
        coverage_mask = np.zeros(data.shape, dtype=bool)
        coverage_mask[50:, 50:] = True
        Background2D(data, (25, 25), mask=mask, coverage_mask=coverage_mask)
        assert_equal(data, data_orig)

        # With box size that requires padding (not an integer multiple)
        data = test_data.copy()
        data_orig = data.copy()
        Background2D(data, (23, 22))  # 100 / 23 and 100 / 22 are not integers
        assert_equal(data, data_orig)

        # Padding with mask
        data = test_data.copy()
        data_orig = data.copy()
        mask = np.zeros(data.shape, dtype=bool)
        mask[5:15, 5:15] = True
        Background2D(data, (23, 22), mask=mask)
        assert_equal(data, data_orig)

        # Padding with coverage_mask
        data = test_data.copy()
        data_orig = data.copy()
        coverage_mask = np.zeros(data.shape, dtype=bool)
        coverage_mask[60:, 60:] = True
        Background2D(data, (23, 22), coverage_mask=coverage_mask)
        assert_equal(data, data_orig)

    def test_input_masked_array_not_mutated(self, test_data):
        """
        Test that a masked-array input is not modified by Background2D.
        """
        data_values = test_data.copy()
        mask = np.zeros(data_values.shape, dtype=bool)
        mask[10:20, 10:20] = True
        data_ma = np.ma.MaskedArray(data_values, mask=mask)
        data_values_orig = data_values.copy()
        mask_orig = mask.copy()

        Background2D(data_ma, (25, 25))

        assert_equal(data_ma.data, data_values_orig)
        assert_equal(data_ma.mask, mask_orig)

        # Box size requiring padding
        data_ma2 = np.ma.MaskedArray(data_values.copy(), mask=mask.copy())
        Background2D(data_ma2, (23, 22))
        assert_equal(data_ma2.data, data_values_orig)
        assert_equal(data_ma2.mask, mask_orig)


def test_deprecations(test_data):
    data = test_data.copy()
    bkg = Background2D(data, (25, 25))
    match = 'was deprecated'
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        assert bkg.npixels_mesh.shape == (4, 4)
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        assert bkg.npixels_map.shape == data.shape


def _make_sigma_clip_biweight(*, cenfunc='biweight', stdfunc='biweight',
                              **kwargs):
    """
    Create a SigmaClip instance using the 'biweight' cenfunc/stdfunc
    string options, emulating them on astropy versions that do not
    support these options.
    """

    def nanbiloc(data, *, axis=None):
        return biweight_location(data, axis=axis, ignore_nan=True)

    def nanbiscale(data, *, axis=None):
        return biweight_scale(data, axis=axis, ignore_nan=True)

    try:
        return SigmaClip(cenfunc=cenfunc, stdfunc=stdfunc, **kwargs)
    except ValueError:
        init_cenfunc = 'median' if cenfunc == 'biweight' else cenfunc
        init_stdfunc = 'std' if stdfunc == 'biweight' else stdfunc
        sigma_clip = SigmaClip(cenfunc=init_cenfunc, stdfunc=init_stdfunc,
                               **kwargs)
        sigma_clip.cenfunc = cenfunc
        sigma_clip.stdfunc = stdfunc
        if cenfunc == 'biweight':
            sigma_clip._cenfunc_parsed = nanbiloc
        if stdfunc == 'biweight':
            sigma_clip._stdfunc_parsed = nanbiscale
        return sigma_clip


def _make_generic_background2d(monkeypatch, *args, **kwargs):
    """
    Create a Background2D instance that uses the generic (nonfused)
    box-statistics path.
    """
    monkeypatch.setattr(Background2D, '_make_box_stats_spec',
                        lambda _self: None)
    bkg = Background2D(*args, **kwargs)
    monkeypatch.undo()
    assert bkg._box_stats_spec is None
    return bkg


class TestFastBoxStatistics:
    """
    Tests for the fused sigma-clipping and box-statistics fast path.

    The fast path must produce the same results as the generic path
    based on `astropy.stats.SigmaClip` and the estimator callables.
    """

    @classmethod
    def setup_class(cls):
        rng = np.random.default_rng(0)
        # Shape that is not an integer multiple of the box size, so
        # the extra row, column, and corner boxes are also exercised
        data = rng.normal(1.0, 0.5, (121, 289))
        data[10:40, 10:40] += 100.0  # outliers to clip
        data[50:75, 50:75] = 7.0  # constant boxes (zero std)
        data[0:25, 250:275] = rng.exponential(10.0, (25, 25))  # skewed
        mask = np.zeros(data.shape, dtype=bool)
        mask[80:105, 80:105] = True  # fully masked box
        mask[0:10, 25:50] = True  # partially masked boxes
        cls.data = data
        cls.mask = mask

    def _compare_paths(self, monkeypatch, *, data=None, **kwargs):
        """
        Compare the fast and generic box-statistics paths.
        """
        if data is None:
            data = self.data
        kwargs = {'filter_size': (1, 1), 'exclude_percentile': 100.0,
                  'mask': self.mask[:data.shape[0], :data.shape[1]],
                  **kwargs}
        bkg_fast = Background2D(data, (25, 25), **kwargs)
        assert bkg_fast._box_stats_spec is not None
        bkg_generic = _make_generic_background2d(monkeypatch, data,
                                                 (25, 25), **kwargs)
        assert_allclose(bkg_fast.background_mesh,
                        bkg_generic.background_mesh, rtol=1e-10)
        assert_allclose(bkg_fast.background_rms_mesh,
                        bkg_generic.background_rms_mesh, rtol=1e-10)
        assert_equal(bkg_fast.n_pixels_mesh, bkg_generic.n_pixels_mesh)

    @pytest.mark.parametrize('bkg_estimator', [
        MeanBackground(), MedianBackground(),
        ModeEstimatorBackground(median_factor=2.5, mean_factor=1.5),
        MMMBackground(), SExtractorBackground(),
        BiweightLocationBackground()])
    @pytest.mark.parametrize('rms_estimator', [StdBackgroundRMS(),
                                               MADStdBackgroundRMS(),
                                               BiweightScaleBackgroundRMS()])
    def test_estimators_match_generic(self, bkg_estimator, rms_estimator,
                                      monkeypatch):
        """
        Test that all supported estimator combinations match the
        generic path.
        """
        self._compare_paths(monkeypatch, bkg_estimator=bkg_estimator,
                            bkg_rms_estimator=rms_estimator)

    @pytest.mark.parametrize('bkg_estimator', [
        BiweightLocationBackground(c=5.0),
        BiweightLocationBackground(M=2.0)])
    @pytest.mark.parametrize('rms_estimator', [
        BiweightScaleBackgroundRMS(c=8.0),
        BiweightScaleBackgroundRMS(M=2.0)])
    def test_biweight_variants_match_generic(self, bkg_estimator,
                                             rms_estimator, monkeypatch):
        """
        Test that the biweight estimators with nondefault tuning
        constants and scalar location anchors match the generic path.

        The test data include constant boxes, for which the biweight
        statistics are defined by the location anchor (zero MAD).
        The data are trimmed to an integer number of boxes because
        the generic path raises an ``AttributeError`` for a float
        ``M`` anchor when a corner box is computed (an astropy
        ``biweight_location`` bug for scalar ``M`` with ``axis=None``).
        The fast path handles it.
        """
        self._compare_paths(monkeypatch, data=self.data[:100, :275],
                            bkg_estimator=bkg_estimator,
                            bkg_rms_estimator=rms_estimator)

    @pytest.mark.parametrize(('cenfunc', 'stdfunc'), [
        ('biweight', 'biweight'),
        ('biweight', 'std'),
        ('median', 'biweight')])
    def test_biweight_sigma_clip_matches_generic(self, cenfunc, stdfunc,
                                                 monkeypatch):
        """
        Test that the SigmaClip 'biweight' cenfunc/stdfunc string
        options are supported by the fused kernel and match the generic
        path (astropy's Python clipping code paths).
        """
        sigma_clip = _make_sigma_clip_biweight(cenfunc=cenfunc,
                                               stdfunc=stdfunc,
                                               sigma=2.0, maxiters=5)
        self._compare_paths(monkeypatch, sigma_clip=sigma_clip)

    def test_biweight_final_bounds_survivors(self):
        """
        Test that the fused kernel's biweight clipping keeps every value
        within the final bounds, including a value dropped in an earlier
        iteration.

        The value 4 is dropped in the second iteration (upper bound
        3.87) and is within the final bounds (upper bound 4.14).
        """
        values = np.array([-2, 1, -2, 1, -5, 1, 1, -6, -3, -3, 2, -4, -2,
                           -3, -2, -1, 6, 2, 4, 2, 0, 1, 1, 3], dtype=float)
        kept = values
        n_dropped = 1
        while n_dropped:
            center = biweight_location(kept)
            scale = biweight_scale(kept)
            lower = center - 1.5 * scale
            upper = center + 1.5 * scale
            survivors = kept[(kept >= lower) & (kept <= upper)]
            n_dropped = kept.size - survivors.size
            kept = survivors
        expected = values[(values >= lower) & (values <= upper)]
        assert 4.0 not in kept
        assert 4.0 in expected

        sigma_clip = _make_sigma_clip_biweight(sigma=1.5, maxiters=20)
        bkg = Background2D(values.reshape(4, 6), (4, 6), filter_size=1,
                           sigma_clip=sigma_clip,
                           bkg_estimator=MeanBackground(sigma_clip=None),
                           exclude_percentile=100.0)
        assert bkg._box_stats_spec is not None
        assert_equal(bkg.n_pixels_mesh, [[expected.size]])
        assert_allclose(bkg.background_mesh, [[np.mean(expected)]],
                        rtol=1e-12)

    def test_biweight_nonfinite_m_falls_back(self, test_data):
        """
        Test that a nonfinite biweight location anchor (M) falls back
        to the generic path, where the all-NaN result raises an error,
        rather than silently computing median-anchored values.
        """
        bkg_estimator = BiweightLocationBackground(M=np.nan)
        match = 'All boxes contain fewer than'
        with pytest.raises(ValueError, match=match):
            Background2D(test_data, (25, 25), bkg_estimator=bkg_estimator)

    @pytest.mark.parametrize('sigma_clip', [
        None,
        SigmaClip(sigma=2.0, maxiters=5),
        SigmaClip(sigma_lower=2.0, sigma_upper=4.0, maxiters=None),
        SigmaClip(sigma=3.0, maxiters=10, cenfunc='mean'),
        SigmaClip(sigma=3.0, maxiters=10, stdfunc='mad_std'),
        SigmaClip(sigma=2.5, maxiters=1)])
    def test_sigma_clip_variants_match_generic(self, sigma_clip,
                                               monkeypatch):
        """
        Test that all supported sigma_clip variants match the generic
        path.
        """
        self._compare_paths(monkeypatch, sigma_clip=sigma_clip)

    @pytest.mark.parametrize('box_size', [(5, 5), (4, 4), (5, 4)])
    @pytest.mark.parametrize('sigma_clip', [
        SigmaClip(sigma=2.0, maxiters=None, stdfunc='mad_std'),
        _make_sigma_clip_biweight(sigma=2.0, maxiters=5)])
    def test_mad_boxes_match_generic(self, box_size, sigma_clip,
                                     monkeypatch):
        """
        Test that the MAD-based sigma clipping and the MAD standard
        deviation RMS estimator match the generic path for boxes with
        odd and even numbers of surviving pixels.

        The data are skewed and rounded so that the absolute deviations
        about the box medians contain many ties and the numbers of
        pixels below and above the median are very unequal. A random
        mask varies the pixel count from box to box.
        """
        rng = np.random.default_rng(1)
        data = np.round(rng.exponential(2.0, (40, 60)), 1)
        mask = rng.random(data.shape) < 0.2
        kwargs = {'filter_size': (1, 1), 'exclude_percentile': 100.0,
                  'mask': mask, 'sigma_clip': sigma_clip,
                  'bkg_estimator': MedianBackground(),
                  'bkg_rms_estimator': MADStdBackgroundRMS()}
        bkg_fast = Background2D(data, box_size, **kwargs)
        assert bkg_fast._box_stats_spec is not None
        bkg_generic = _make_generic_background2d(monkeypatch, data,
                                                 box_size, **kwargs)
        n_pixels = bkg_fast.n_pixels_mesh
        assert np.any(n_pixels % 2 == 0)
        assert np.any(n_pixels % 2 == 1)
        assert_equal(n_pixels, bkg_generic.n_pixels_mesh)
        assert_allclose(bkg_fast.background_mesh,
                        bkg_generic.background_mesh, rtol=1e-10)
        assert_allclose(bkg_fast.background_rms_mesh,
                        bkg_generic.background_rms_mesh, rtol=1e-10)

    def test_fast_path_used_by_default(self, test_data):
        """
        Test that the fast path is used with the default inputs.
        """
        bkg = Background2D(test_data, (25, 25))
        spec = bkg._box_stats_spec
        assert spec is not None
        assert spec.bkg_kind == 'sextractor'
        assert spec.rms_kind == 'std'
        assert spec.do_clip

    def test_invalid_sigma_clip(self, test_data):
        """
        Test that a sigma_clip that is not a SigmaClip instance raises
        an error if it is not callable.
        """
        match = 'sigma_clip must be an astropy SigmaClip instance or None'
        with pytest.raises(TypeError, match=match):
            Background2D(test_data, (25, 25), sigma_clip=3.0)

    def test_callable_sigma_clip_deprecated(self, test_data):
        """
        Test that a callable sigma_clip that is not a SigmaClip instance
        is deprecated but still used.
        """

        class NoClip:
            def __call__(self, data, **_kwargs):
                return np.asarray(data)

        match = ('A callable that is not a SigmaClip instance is '
                 'deprecated')
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            bkg = Background2D(test_data, (25, 25), sigma_clip=NoClip())
        assert record[0].filename == __file__
        assert bkg._box_stats_spec is None
        assert np.all(np.isfinite(bkg.background_mesh))

        bkg2 = Background2D(test_data, (25, 25), sigma_clip=None)
        assert_allclose(bkg.background, bkg2.background)

    def test_unsupported_inputs_fall_back(self, test_data):
        """
        Test that unsupported sigma_clip and estimator inputs fall back
        to the generic path and still produce finite results.
        """

        class MySExtractorBackground(SExtractorBackground):
            pass

        def bkg_func(data, *, axis=None):
            return np.nanmean(data, axis=axis)

        def rms_func(data, *, axis=None):
            return np.nanstd(data, axis=axis)

        # An array M must have the shape of the box grid
        m_array = np.ones((4, 4))

        unsupported = [
            {'sigma_clip': SigmaClip(cenfunc=np.nanmedian)},
            {'sigma_clip': SigmaClip(stdfunc=np.nanstd)},
            {'sigma_clip': SigmaClip(grow=1.0)},
            {'bkg_estimator': MySExtractorBackground()},
            {'bkg_estimator': bkg_func},
            {'bkg_estimator':
                BiweightLocationBackground(M=m_array)},
            {'bkg_rms_estimator': rms_func},
            {'bkg_rms_estimator':
                BiweightScaleBackgroundRMS(M=m_array)},
        ]
        for kwargs in unsupported:
            bkg = Background2D(test_data, (25, 25), **kwargs)
            assert bkg._box_stats_spec is None
            assert np.all(np.isfinite(bkg.background_mesh))

    def test_degenerate_clip_masks_all(self, monkeypatch):
        """
        Test the degenerate case where sigma clipping converges to an
        empty set.

        Every value in the box is clipped, so the box has no surviving
        pixels and its mesh value is filled by interpolation. This
        matches astropy's corrected behavior (astropy/astropy#20393).
        Older astropy versions instead kept every value in this case,
        so the generic path is only compared when the installed astropy
        agrees.
        """
        data = np.ones((2, 4))
        data[0:2, 2:4] = [[0.0, 0.0], [100.0, 100.0]]
        sigma_clip = SigmaClip(sigma=0.1, maxiters=10)
        kwargs = {'box_size': (2, 2), 'filter_size': (1, 1),
                  'exclude_percentile': 100.0, 'sigma_clip': sigma_clip}

        bkg_fast = Background2D(data, **kwargs)
        assert bkg_fast._box_stats_spec is not None
        assert_equal(bkg_fast.n_pixels_mesh, [[4, 0]])
        assert_allclose(bkg_fast.background_mesh, 1.0)

        # Older astropy versions (<8.0.2) emit a numpy RuntimeWarning
        # for the NaN bound comparisons in this degenerate case.
        with np.errstate(invalid='ignore'):
            clipped = sigma_clip(data[:, 2:4].ravel(), axis=0, masked=True)
        if not np.all(clipped.mask):
            pytest.skip('installed astropy keeps all values when sigma '
                        'clipping rejects every value')

        bkg_generic = _make_generic_background2d(monkeypatch, data,
                                                 **kwargs)
        assert_equal(bkg_fast.n_pixels_mesh, bkg_generic.n_pixels_mesh)
        assert_allclose(bkg_fast.background_mesh,
                        bkg_generic.background_mesh, rtol=1e-10)

    def test_float32_matches_generic(self, monkeypatch):
        """
        Test that float32 input uses the fast path, preserves the
        dtype, and matches the generic path.
        """
        data = self.data.astype(np.float32)
        bkg_fast = Background2D(data, (25, 25), filter_size=(1, 1),
                                exclude_percentile=100.0)
        assert bkg_fast._box_stats_spec is not None
        assert bkg_fast.background_mesh.dtype == np.float32
        bkg_generic = _make_generic_background2d(
            monkeypatch, data, (25, 25), filter_size=(1, 1),
            exclude_percentile=100.0)
        assert bkg_generic.background_mesh.dtype == np.float32
        assert_allclose(bkg_fast.background_mesh,
                        bkg_generic.background_mesh, rtol=2e-6)
        assert_allclose(bkg_fast.background_rms_mesh,
                        bkg_generic.background_rms_mesh, rtol=1e-3,
                        atol=1e-5)

    def test_n_threads_fast_path(self):
        """
        Test that the multithreaded fast path gives identical results
        to the single-threaded fast path.
        """
        bkg1 = Background2D(self.data, (25, 25), mask=self.mask,
                            exclude_percentile=100.0)
        bkg2 = Background2D(self.data, (25, 25), mask=self.mask,
                            exclude_percentile=100.0, n_threads=4)
        assert_equal(bkg1.background_mesh, bkg2.background_mesh)
        assert_equal(bkg1.background_rms_mesh, bkg2.background_rms_mesh)
        assert_equal(bkg1.n_pixels_mesh, bkg2.n_pixels_mesh)

    @pytest.mark.parametrize('masked_cls', [np.ma.MaskedArray, Masked])
    def test_masked_array_data_mask(self, masked_cls):
        """
        Test that the mask of masked-array input data is respected
        and combined with the input mask.
        """
        data_values = np.ones((100, 100))
        data_values[0:25, 0:25] = 1e6
        data_values[25:50, 25:50] = 1e6
        data_mask = np.zeros(data_values.shape, dtype=bool)
        data_mask[0:25, 0:25] = True
        data_ma = masked_cls(data_values, mask=data_mask)

        # Without an input mask, the data mask alone is used
        mask = np.zeros(data_values.shape, dtype=bool)
        mask[25:50, 25:50] = True
        bkg = Background2D(data_ma, (25, 25), filter_size=(1, 1),
                           mask=mask)
        assert_allclose(bkg.background_mesh, 1.0)
        assert bkg.n_pixels_mesh[0, 0] == 0
        assert bkg.n_pixels_mesh[1, 1] == 0
        assert ', mask=<array; shape=(100, 100)>,' in repr(bkg)

    @pytest.mark.parametrize('masked_cls', [np.ma.MaskedArray, Masked])
    @pytest.mark.parametrize('empty_mask', [False, True])
    def test_masked_array_no_masked_values(self, masked_cls, empty_mask):
        """
        Test that masked-array input data with no masked values, created
        without a mask or with an all-False mask, has no mask.
        """
        kwargs = {}
        if empty_mask:
            kwargs['mask'] = np.zeros((100, 100), dtype=bool)
        data = masked_cls(np.ones((100, 100)), **kwargs)
        bkg = Background2D(data, (25, 25), filter_size=(1, 1))
        assert_allclose(bkg.background_mesh, 1.0)
        assert ', mask=None,' in repr(bkg)

    def test_masked_quantity(self, test_data):
        """
        Test that a masked Quantity input gives the same background as
        the equivalent Quantity and mask inputs.
        """
        data = test_data.copy()
        mask = np.zeros(data.shape, dtype=bool)
        mask[0:20, 0:30] = True
        data[mask] = 1.0e6
        data <<= u.Jy
        bkg0 = Background2D(data, (25, 25), filter_size=(1, 1), mask=mask)
        bkg1 = Background2D(Masked(data, mask=mask), (25, 25),
                            filter_size=(1, 1))
        assert bkg1.background.unit == u.Jy
        assert_allclose(bkg1.background, bkg0.background)
        assert_allclose(bkg1.background_rms, bkg0.background_rms)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('bkg_estimator', 'bkg_rms_estimator'),
                         [(MedianBackground(), StdBackgroundRMS()),
                          (SExtractorBackground(), MADStdBackgroundRMS()),
                          (BiweightLocationBackground(),
                           BiweightScaleBackgroundRMS())])
def test_read_only_inputs(dtype, bkg_estimator, bkg_rms_estimator):
    """
    Regression test that read-only (nonwritable) input arrays are
    accepted, are not modified, and give results identical to writable
    arrays.
    """
    rng = np.random.default_rng(0)
    data = rng.normal(10.0, 1.0, (100, 100)).astype(dtype)
    mask = np.zeros(data.shape, dtype=bool)
    mask[10:20, 30:40] = True
    coverage_mask = np.zeros(data.shape, dtype=bool)
    coverage_mask[:, :5] = True
    arrays = (data, mask, coverage_mask)
    originals = [arr.copy() for arr in arrays]

    def compute():
        bkg = Background2D(data, (25, 25), mask=mask,
                           coverage_mask=coverage_mask,
                           bkg_estimator=bkg_estimator,
                           bkg_rms_estimator=bkg_rms_estimator)
        return (bkg.background, bkg.background_rms, bkg.background_mesh,
                bkg.background_rms_mesh)

    expected = compute()
    for arr in arrays:
        arr.setflags(write=False)
    result = compute()

    for res, exp in zip(result, expected, strict=True):
        assert_equal(res, exp)
    for arr, original in zip(arrays, originals, strict=True):
        assert_equal(arr, original)
