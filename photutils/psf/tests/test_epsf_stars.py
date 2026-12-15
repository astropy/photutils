# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the epsf_stars module.
"""

import copy
import warnings
from multiprocessing.reduction import ForkingPickler

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.nddata import (InverseVariance, NDData, StdDevUncertainty,
                            UnknownUncertainty, VarianceUncertainty)
from astropy.table import MaskedColumn, QTable, Table
from astropy.utils.exceptions import AstropyUserWarning
from astropy.utils.masked import Masked
from astropy.wcs import WCS
from astropy.wcs.wcsapi import SlicedLowLevelWCS
from numpy.testing import assert_allclose, assert_array_equal

from photutils.centroids import centroid_com
from photutils.detection import DAOStarFinder, find_peaks
from photutils.psf import PSFPhotometry, make_psf_model_image
from photutils.psf.epsf_stars import (EPSFStar, EPSFStars, LinkedEPSFStar,
                                      _compute_mean_sky_coordinate,
                                      _create_weights_cutout,
                                      _prepare_uncertainty_info, extract_stars)
from photutils.psf.functional_models import CircularGaussianPRF
from photutils.psf.image_models import ImagePSF
from photutils.utils.exceptions import PhotutilsDeprecationWarning
from photutils.utils.tests.thread_test_helpers import check_concurrent_deepcopy
from photutils.utils.tests.wcs_test_helpers import (INVALID_NDDATA_WCS_PARAMS,
                                                    INVALID_WCS_PARAMS,
                                                    make_cube_wcs)


@pytest.fixture
def offcenter_star_data():
    """
    Create an image of a single star that is not centered on a pixel.
    """
    model = CircularGaussianPRF(flux=1000, x_0=25.2, y_0=24.7, fwhm=3.0)
    yy, xx = np.mgrid[:51, :51]
    return model(xx, yy)


@pytest.fixture
def epsf_test_data():
    """
    Create a simulated image for testing.
    """
    fwhm = 2.7
    psf_model = CircularGaussianPRF(flux=1, fwhm=fwhm)
    model_shape = (9, 9)
    n_sources = 100
    shape = (750, 750)
    data, true_params = make_psf_model_image(shape, psf_model, n_sources,
                                             model_shape=model_shape,
                                             flux=(500, 700),
                                             min_separation=25,
                                             border_size=25, seed=0)

    nddata = NDData(data)
    init_stars = Table()
    init_stars['x'] = true_params['x_0'].astype(int)
    init_stars['y'] = true_params['y_0'].astype(int)

    return {
        'fwhm': fwhm,
        'data': data,
        'nddata': nddata,
        'init_stars': init_stars,
    }


@pytest.fixture
def simple_wcs():
    """
    Create a simple WCS for testing.
    """
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [25, 25]
    wcs.wcs.crval = [0, 0]
    wcs.wcs.cdelt = [1, 1]
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    return wcs


@pytest.fixture
def simple_data():
    """
    Create simple 50x50 array of ones for testing.
    """
    return np.ones((50, 50))


@pytest.fixture
def simple_nddata(simple_data):
    """
    Create simple NDData object for testing.
    """
    return NDData(simple_data)


@pytest.fixture
def simple_table():
    """
    Create simple table with single star at center.
    """
    return Table({'x': [25], 'y': [25]})


@pytest.fixture
def stars_table():
    """
    Create table with multiple star positions.
    """
    table = Table()
    table['x'] = [15, 15, 35, 35]
    table['y'] = [15, 35, 40, 10]
    return table


@pytest.fixture
def stars_data(stars_table):
    """
    Create image data with stars using CircularGaussianPRF model.
    """
    yy, xx = np.mgrid[0:51, 0:55]
    data = np.zeros(xx.shape)
    model = CircularGaussianPRF(fwhm=3.5)
    for xi, yi in zip(stars_table['x'], stars_table['y'], strict=True):
        data += model.evaluate(xx, yy, 100, xi, yi, 3.5)
    return data


@pytest.fixture
def stars_nddata(stars_data):
    """
    Create NDData object with star data.
    """
    return NDData(data=stars_data)


def test_compute_mean_sky_coordinate():
    """
    Test spherical coordinate averaging.
    """
    delta = 0.5 / 3600.0  # 0.5 arcsec in degrees
    ra = 10.0
    dec = 30.0
    coords = np.array([
        [ra - delta, dec - delta],
        [ra + delta, dec - delta],
        [ra - delta, dec + delta],
        [ra + delta, dec + delta],
    ])
    mean_lon, mean_lat = _compute_mean_sky_coordinate(coords)
    assert_allclose(mean_lon, ra)
    assert_allclose(mean_lat, dec)


def test_compute_mean_sky_coordinate_edge_cases():
    """
    Test mean sky coordinate calculation edge cases.
    """
    # Test coordinates near poles
    coords = np.array([
        [0.0, 89.0],
        [90.0, 89.0],
        [180.0, 89.0],
        [270.0, 89.0],
    ])
    # Mean latitude should be close to 89 - relax tolerance for edge case
    _, mean_lat = _compute_mean_sky_coordinate(coords)
    assert abs(mean_lat - 89.0) < 1.1

    # Test with single coordinate
    single_coord = np.array([[45.0, 30.0]])
    mean_lon, mean_lat = _compute_mean_sky_coordinate(single_coord)
    assert abs(mean_lon - 45.0) < 1e-10
    assert abs(mean_lat - 30.0) < 1e-10


def test_prepare_uncertainty_info():
    """
    Test uncertainty info preparation.
    """
    # Test with no uncertainty
    data = NDData(np.ones((5, 5)))
    info = _prepare_uncertainty_info(data)
    assert info['type'] == 'none'

    # Test with weight-like uncertainty by creating custom uncertainty
    class WeightsUncertainty(StdDevUncertainty):
        @property
        def uncertainty_type(self):
            return 'weights'

    weights = np.ones((5, 5)) * 2
    data.uncertainty = WeightsUncertainty(weights)

    info = _prepare_uncertainty_info(data)
    assert info['type'] == 'weights'
    assert_array_equal(info['array'], weights)


def test_prepare_uncertainty_info_variants():
    """
    Test uncertainty preparation for different uncertainty types.
    """
    # Test standard deviation uncertainty
    data = NDData(np.ones((5, 5)))
    data.uncertainty = StdDevUncertainty(np.ones((5, 5)) * 0.1)

    info = _prepare_uncertainty_info(data)
    assert info['type'] == 'uncertainty'
    assert_allclose(info['array'], np.ones((5, 5)) * 0.1)

    # Test variance uncertainty (converted to standard deviation)
    data.uncertainty = VarianceUncertainty(np.ones((5, 5)) * 0.04)
    info = _prepare_uncertainty_info(data)
    assert info['type'] == 'uncertainty'
    assert_allclose(info['array'], np.ones((5, 5)) * 0.2)


def test_prepare_uncertainty_info_no_represent_as():
    """
    Test uncertainty preparation for a duck-typed uncertainty that
    cannot be converted to a standard deviation.
    """
    class PlainUncertainty:
        uncertainty_type = 'std'

        def __init__(self, array):
            self.array = array

    data = NDData(np.ones((5, 5)))
    data.uncertainty = PlainUncertainty(np.ones((5, 5)) * 0.5)

    info = _prepare_uncertainty_info(data)
    assert info['type'] == 'uncertainty'
    assert_allclose(info['array'], np.ones((5, 5)) * 0.5)


def test_create_weights_cutout():
    """
    Test weights cutout creation.
    """
    # Test with no uncertainty
    info = {'type': 'none'}
    slices = (slice(1, 4), slice(1, 4))  # 3x3 cutout
    mask = None

    weights, has_nonfinite = _create_weights_cutout(info, mask, slices)
    assert weights.shape == (3, 3)
    assert_array_equal(weights, np.ones((3, 3)))
    assert not has_nonfinite

    # Test with mask
    full_mask = np.zeros((5, 5), dtype=bool)
    full_mask[2, 2] = True  # Mask center of cutout

    weights, has_nonfinite = _create_weights_cutout(info, full_mask, slices)
    assert weights[1, 1] == 0.0  # Should be masked
    assert not has_nonfinite


def test_create_weights_cutout_with_uncertainty():
    """
    Test weights cutout creation with uncertainty.
    """
    # Create uncertainty info with a standard deviation array
    info = {
        'type': 'uncertainty',
        'array': np.ones((5, 5)) * 0.1,
    }

    slices = (slice(1, 4), slice(1, 4))
    mask = None

    weights, has_nonfinite = _create_weights_cutout(info, mask, slices)
    assert weights.shape == (3, 3)
    # Should be inverse of uncertainty values (1/0.1 = 10)
    assert_allclose(weights, np.ones((3, 3)) * 10)
    assert not has_nonfinite


def test_create_weights_cutout_non_finite_warning():
    """
    Test detection of nonfinite weights.
    """
    # Create weights with nonfinite values
    bad_weights = np.ones((5, 5))
    bad_weights[2, 2] = np.inf

    info = {
        'type': 'weights',
        'array': bad_weights,
    }

    slices = (slice(1, 4), slice(1, 4))
    mask = None

    # Function should return has_nonfinite=True (warning is now
    # emitted by caller)
    weights, has_nonfinite = _create_weights_cutout(info, mask, slices)
    assert has_nonfinite
    # Nonfinite value should be set to zero
    assert weights[1, 1] == 0.0


class TestEPSFStar:
    """
    Tests for EPSFStar class functionality.
    """

    def test_basic_initialization(self):
        """
        Test basic EPSFStar initialization.
        """
        data = np.ones((11, 11))
        star = EPSFStar(data)

        assert star.data.shape == (11, 11)
        assert star.cutout_center is not None
        assert star.weights.shape == data.shape
        assert star.flux > 0

    @pytest.mark.parametrize(('bad_wcs', 'error', 'match'),
                             INVALID_WCS_PARAMS, indirect=['bad_wcs'])
    def test_invalid_wcs_large(self, bad_wcs, error, match):
        """
        Test that an invalid wcs_large is deprecated and ignored.
        """
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            star = EPSFStar(np.ones((11, 11)), wcs_large=bad_wcs)
        assert record[0].filename == __file__
        message = str(record[0].message)
        assert message.startswith('wcs_large ')
        assert (f'An invalid wcs_large input was deprecated in version 3.2 '
                f'and will raise a {error.__name__} in version 4.0') in message
        assert star.wcs_large is None

    def test_low_level_wcs_large(self):
        """
        Test that a wcs_large with only the low-level WCS interface is
        accepted.
        """
        wcs = SlicedLowLevelWCS(make_cube_wcs(), 0)
        star = EPSFStar(np.ones((11, 11)), wcs_large=wcs)
        assert star.wcs_large is wcs

    def test_explicit_flux(self):
        """
        Test EPSFStar initialization with explicit flux value.
        """
        data = np.ones((5, 5))
        explicit_flux = 100.0
        star = EPSFStar(data, flux=explicit_flux)

        # Flux should be the explicitly provided value
        assert star.flux == explicit_flux

    def test_invalid_data_input(self):
        """
        Test EPSFStar initialization with invalid data.
        """
        # Test 1D data
        match = 'data must be a 2D array'
        with pytest.raises(ValueError, match=match):
            EPSFStar(np.ones(10))

        # Test 3D data
        with pytest.raises(ValueError, match=match):
            EPSFStar(np.ones((5, 5, 5)))

        # Test empty data
        match = 'Input data cannot be empty'
        with pytest.raises(ValueError, match=match):
            EPSFStar(np.array([]).reshape(0, 0))

    def test_weights_validation(self):
        """
        Test weight validation in EPSFStar.
        """
        data = np.ones((5, 5))

        # Test mismatched weights shape
        wrong_weights = np.ones((3, 3))
        match = 'weights must have the same shape as data'
        with pytest.raises(ValueError, match=match):
            EPSFStar(data, weights=wrong_weights)

        # Test nonfinite weights (should generate warning)
        bad_weights = np.ones((5, 5))
        bad_weights[2, 2] = np.inf
        bad_weights[1, 1] = np.nan

        match = 'Nonfinite weight values'
        with pytest.warns(AstropyUserWarning, match=match):
            star = EPSFStar(data, weights=bad_weights)

        # Check that nonfinite weights were set to zero
        assert star.weights[2, 2] == 0.0
        assert star.weights[1, 1] == 0.0

    def test_invalid_data_handling(self):
        """
        Test handling of invalid pixel values.
        """
        data = np.ones((5, 5))
        data[1, 1] = np.nan
        data[2, 2] = np.inf
        data[3, 3] = np.nan
        data[4, 4] = np.inf

        match = 'Input data contains nonfinite values'
        with pytest.warns(AstropyUserWarning, match=match):
            star = EPSFStar(data)

        # Should mask invalid pixels
        assert star.mask[1, 1]
        assert star.mask[2, 2]
        assert star.mask[3, 3]
        assert star.mask[4, 4]
        assert star.weights[1, 1] == 0.0
        assert star.weights[2, 2] == 0.0
        assert star.weights[3, 3] == 0.0
        assert star.weights[4, 4] == 0.0

    def test_invalid_data_zero_weight_no_warning(self):
        """
        Test that nonfinite data values with zero weight are masked
        without a warning.
        """
        data = np.ones((5, 5))
        data[1, 1] = np.nan
        data[2, 2] = np.inf
        weights = np.ones((5, 5))
        weights[1, 1] = 0.0
        weights[2, 2] = 0.0

        star = EPSFStar(data, weights=weights)
        assert star.mask[1, 1]
        assert star.mask[2, 2]
        assert star.weights[1, 1] == 0.0
        assert star.weights[2, 2] == 0.0
        assert np.count_nonzero(star.mask) == 2

    def test_cutout_center_validation(self):
        """
        Test cutout_center validation.
        """
        data = np.ones((5, 5))
        star = EPSFStar(data)

        # Test invalid shape
        match = 'cutout_center must have exactly two elements'
        with pytest.raises(ValueError, match=match):
            star.cutout_center = [1, 2, 3]

        # Test nonfinite values
        match = 'must be finite'
        with pytest.raises(ValueError, match=match):
            star.cutout_center = [np.nan, 2.0]

        # Test bounds warnings (should warn but not raise)
        match = 'outside the cutout bounds'
        with pytest.warns(AstropyUserWarning, match=match):
            star.cutout_center = [-1, 2]  # Outside bounds

    def test_origin_validation(self):
        """
        Test origin parameter validation.
        """
        data = np.ones((5, 5))

        # Test invalid origin shape
        match = 'Origin must have exactly 2 elements'
        with pytest.raises(ValueError, match=match):
            EPSFStar(data, origin=[1, 2, 3])

        # Test nonfinite origin
        match = 'Origin coordinates must be finite'
        with pytest.raises(ValueError, match=match):
            EPSFStar(data, origin=[np.inf, 2])

        # Test scalar origin
        match = 'Origin must have exactly 2 elements'
        with pytest.raises(ValueError, match=match):
            EPSFStar(data, origin=5)

    def test_quantity_data_rejected(self):
        """
        Test that Quantity data inputs raise a clear TypeError.
        """
        data = np.ones((5, 5)) * u.Jy
        match = 'Quantity inputs are not supported'
        with pytest.raises(TypeError, match=match):
            EPSFStar(data)

    def test_estimate_flux_masked_data(self):
        """
        Test flux estimation with masked data.
        """
        data = np.ones((5, 5)) * 10

        # Create weights that mask some pixels
        weights = np.ones((5, 5))
        weights[1:3, 1:3] = 0  # Mask central 2x2 region

        star = EPSFStar(data, weights=weights)

        # Flux should be estimated via interpolation
        assert star.flux > 0
        # Should be close to total flux despite masking
        assert star.flux == pytest.approx(250, rel=0.1)  # 5*5*10 = 250

    def test_data_shape_validation(self):
        """
        Test EPSFStar validation for various data shapes.
        """
        # Test zero-dimension data - this actually triggers "empty"
        # error
        match = 'Input data cannot be empty'
        with pytest.raises(ValueError, match=match):
            EPSFStar(np.zeros((0, 5)))
        with pytest.raises(ValueError, match=match):
            EPSFStar(np.zeros((5, 0)))

    def test_flux_estimation_failure(self):
        """
        Test flux estimation behavior with all masked data.
        """
        # Create data with all masked pixels - this should raise
        # ValueError because the star cutout is completely masked
        data = np.ones((5, 5))
        weights = np.zeros((5, 5))  # All masked data

        # This should raise ValueError because all data is masked
        match = 'Star cutout is completely masked. No valid data available'
        with pytest.raises(ValueError, match=match):
            EPSFStar(data, weights=weights)

    def test_completely_masked_star(self):
        """
        Test that completely masked stars are properly rejected.
        """
        # Create star data with all weights zero (completely masked)
        data = np.ones((7, 7)) * 100.0
        weights = np.zeros((7, 7))

        # Should raise ValueError with appropriate message
        match = 'Star cutout is completely masked. No valid data available'
        with pytest.raises(ValueError, match=match):
            EPSFStar(data, weights=weights)

    def test_negative_flux_allowed(self):
        """
        Test that negative flux is allowed for valid sources.

        Negative flux can occur legitimately with background
        oversubtraction or similar effects.
        """
        # Create data with negative net flux
        data = np.ones((5, 5)) * -10.0
        star = EPSFStar(data, flux=-50.0)

        # Should not raise an error
        assert star.flux == -50.0

        # Also test with estimated flux
        star2 = EPSFStar(data)
        assert star2.flux == -250.0  # sum of 25 pixels * -10

    def test_all_zero_data_warning(self):
        """
        Test that all-zero data emits a warning when EPSFStar is called
        directly, but flag is set for extract_stars to handle.

        All-zero unmasked data is unusual and likely indicates a problem,
        but it's not technically invalid, so we allow star creation.
        """
        data = np.zeros((5, 5))

        # EPSFStar should emit warning when called directly
        match = 'All unmasked data values in star cutout are zero'
        with pytest.warns(AstropyUserWarning, match=match):
            star = EPSFStar(data)

        # Star should be created with flux=0 and flag set
        assert star.flux == 0.0
        assert hasattr(star, '_has_all_zero_data')
        assert star._has_all_zero_data is True

    def test_array_method(self):
        """
        Test the __array__ method.
        """
        data = np.random.default_rng(42).random((5, 5))
        star = EPSFStar(data)

        # Test that __array__ returns the data
        star_array = star.__array__()
        assert_array_equal(star_array, data)

    def test_array_copy_false(self):
        """
        Test that np.array(star, copy=False) works without warnings
        (NumPy 2 __array__ signature) and that np.array(star) returns
        a copy.
        """
        data = np.random.default_rng(42).random((5, 5))
        star = EPSFStar(data)

        arr = np.array(star, copy=False)
        assert_array_equal(arr, data)

        arr = np.array(star)
        arr[0, 0] = -100.0
        assert star.data[0, 0] != -100.0

    def test_array_copy_keyword(self):
        """
        Test that array conversion copies the data only when a copy is
        requested or required.
        """
        data = np.random.default_rng(42).random((5, 5))
        star = EPSFStar(data)

        assert np.asarray(star) is star.data
        assert np.shares_memory(np.array(star, copy=None), star.data)
        assert np.shares_memory(np.array(star, copy=False), star.data)
        assert not np.shares_memory(np.array(star, copy=True), star.data)

        arr = np.asarray(star, dtype=np.float32)
        assert arr.dtype == np.float32
        assert not np.shares_memory(arr, star.data)

        match = 'Unable to avoid copy'
        with pytest.raises(ValueError, match=match):
            np.array(star, dtype=np.float32, copy=False)

    def test_properties(self):
        """
        Test star properties.
        """
        data = np.ones((7, 9))
        origin = (10, 20)
        star = EPSFStar(data, origin=origin)

        # Test shape property
        assert star.shape == (7, 9)

        # Test center property (different from cutout_center)
        expected_center = star.cutout_center + np.array(origin)
        assert_array_equal(star.center, expected_center)

        # Test slices property
        expected_slices = (slice(20, 27), slice(10, 19))
        assert star.slices == expected_slices

        # Test bbox property
        bbox = star.bbox
        assert bbox.ixmin == 10
        assert bbox.ixmax == 19
        assert bbox.iymin == 20
        assert bbox.iymax == 27

    def test_slices_bbox_rectangular_roundtrip(self):
        """
        Regression test that slices/bbox are correct for nonsquare
        cutouts. Indexing the parent image with star.slices must
        return the cutout.
        """
        img = np.arange(60 * 80, dtype=float).reshape(60, 80)
        stars = extract_stars(NDData(img),
                              Table({'x': [40.0], 'y': [30.0]}),
                              size=(11, 15))
        star = stars[0]
        assert star.data.shape == (11, 15)
        assert_array_equal(img[star.slices], star.data)

    def test_flux_update_invalidates_normalization(self):
        """
        Regression test that updating flux (including on a shallow
        copy, as the ePSF builder does) refreshes the cached
        normalized data values.
        """
        star = EPSFStar(np.ones((5, 5)))
        norm = star._data_values_normalized.copy()
        star2 = copy.copy(star)
        star2.flux = star.flux * 2
        assert_allclose(star2._data_values_normalized, norm / 2)
        star.flux = star.flux * 4
        assert_allclose(star._data_values_normalized, norm / 4)

    def test_flux_estimation_interpolation_fallback(self):
        """
        Test flux estimation with interpolation fallbacks.
        """
        data = np.ones((5, 5)) * 10
        weights = np.ones((5, 5))
        weights[2, 2] = 0  # Mask center pixel

        star = EPSFStar(data, weights=weights)

        # Should estimate flux using interpolation
        # Flux should be close to total despite masked pixel
        assert star.flux == pytest.approx(250, rel=0.1)

    def test_register_epsf(self):
        """
        Test ePSF registration and scaling.
        """
        data = np.ones((11, 11))
        star = EPSFStar(data)

        # Create a simple ePSF model
        epsf_data = np.zeros((5, 5))
        epsf_data[2, 2] = 1  # Central peak
        epsf = ImagePSF(epsf_data)

        # Register the ePSF
        registered = star.register_epsf(epsf)

        assert registered.shape == data.shape
        assert isinstance(registered, np.ndarray)

    def test_private_properties(self):
        """
        Test private properties.
        """
        data = np.random.default_rng(42).random((5, 5))
        weights = np.ones((5, 5))
        weights[1, 1] = 0  # Mask one pixel
        star = EPSFStar(data, weights=weights)

        # Test _xyidx_centered
        x_centered, y_centered = star._xyidx_centered
        assert len(x_centered) == len(y_centered)
        assert len(x_centered) == np.sum(~star.mask)

        # Verify centering is correct
        yidx, xidx = np.indices(data.shape)
        expected_x = xidx[~star.mask].ravel() - star.cutout_center[0]
        expected_y = yidx[~star.mask].ravel() - star.cutout_center[1]
        assert_array_equal(x_centered, expected_x)
        assert_array_equal(y_centered, expected_y)

        # Test normalized data values
        expected_values = data[~star.mask].ravel()
        normalized = star._data_values_normalized
        expected_normalized = expected_values / star.flux
        assert_allclose(normalized, expected_normalized)

    def test_flux_estimation_exception_handling(self):
        """
        Test flux estimation exception handling when estimate_flux returns
        invalid values.
        """
        # Test with data that results in zero flux - this is now ALLOWED
        # since zero flux is a valid (though not useful) value
        data = np.zeros((3, 3))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', AstropyUserWarning)
            star = EPSFStar(data)
        assert star.flux == 0.0  # Zero flux is allowed

        # Test that completely invalid (NaN) data is rejected
        # (NaN data gets masked, then completely masked raises error)
        data_nan = np.full((3, 3), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', AstropyUserWarning)
            match = 'Star cutout is completely masked'
            with pytest.raises(ValueError, match=match):
                EPSFStar(data_nan)

    def test_cutout_center_out_of_bounds_y(self):
        """
        Test cutout_center validation for y-coordinate out of bounds.
        """
        data = np.ones((5, 5))
        star = EPSFStar(data)

        # Test y-coordinate outside bounds
        match = 'y-coordinate .* is outside the cutout bounds'
        with pytest.warns(AstropyUserWarning, match=match):
            star.cutout_center = (2.0, -1.0)  # y < 0

        # Test y-coordinate at upper bound
        with pytest.warns(AstropyUserWarning, match=match):
            star.cutout_center = (2.0, 6.0)  # y >= shape[0]

    def test_empty_data_validation(self):
        """
        Test empty data validation.
        """
        data = np.array([[]])  # Empty 2D array
        match = 'Input data cannot be empty'
        with pytest.raises(ValueError, match=match):
            EPSFStar(data)

    def test_residual_image(self):
        """
        Test to ensure ``compute_residual_image`` gives correct
        residuals.
        """
        size = 100
        yy, xx, = np.mgrid[0:size + 1, 0:size + 1] / 4
        gmodel = CircularGaussianPRF().evaluate(xx, yy, 1, 12.5, 12.5, 2.5)
        epsf = ImagePSF(gmodel, oversampling=4)
        _size = 25
        data = np.zeros((_size, _size))
        _yy, _xx, = np.mgrid[0:_size, 0:_size]
        data += epsf.evaluate(x=_xx, y=_yy, flux=16, x_0=12, y_0=12)
        tbl = Table()
        tbl['x'] = [12]
        tbl['y'] = [12]
        stars = extract_stars(NDData(data), tbl, size=23)
        residual = stars[0].compute_residual_image(epsf)
        # The star flux is the sum of the cutout, which can differ from
        # the input flux by rounding, so the residual is not exactly
        # zero on every platform.
        assert_allclose(residual, 0.0, atol=1e-12)


class TestEPSFStars:
    """
    Tests for EPSFStars collection class functionality.
    """

    def test_initialization_variants(self):
        """
        Test different initialization methods.
        """
        data1 = np.ones((5, 5))
        data2 = np.ones((7, 7))
        star1 = EPSFStar(data1)
        star2 = EPSFStar(data2)

        # Test single star initialization
        stars_single = EPSFStars(star1)
        assert len(stars_single) == 1

        # Test list initialization
        stars_list = EPSFStars([star1, star2])
        assert len(stars_list) == 2

        # Test invalid initialization
        match = 'stars_list must be a list of EPSFStar'
        with pytest.raises(TypeError, match=match):
            EPSFStars('invalid')

        # Test list with invalid element types
        with pytest.raises(TypeError, match=match):
            EPSFStars([star1, 'not_a_star'])

    def test_indexing_operations(self):
        """
        Test indexing and slicing operations.
        """
        stars = [EPSFStar(np.ones((5, 5))) for _ in range(3)]
        stars_obj = EPSFStars(stars)

        # Test getitem
        first = stars_obj[0]
        assert isinstance(first, EPSFStars)
        assert len(first) == 1

        # Test delitem
        del stars_obj[1]
        assert len(stars_obj) == 2

        # Test iteration
        count = 0
        for star in stars_obj:
            count += 1
            assert isinstance(star, EPSFStar)
        assert count == 2

    def test_delitem_invalidates_caches(self):
        """
        Regression test that deleting a star invalidates the cached
        star counts and flat star list.
        """
        stars = [EPSFStar(np.ones((5, 5))) for _ in range(3)]
        stars_obj = EPSFStars(stars)

        # Populate the cached properties
        assert stars_obj.n_stars == 3
        assert stars_obj.n_all_stars == 3
        assert len(stars_obj.all_stars) == 3

        del stars_obj[0]
        assert stars_obj.n_stars == len(stars_obj)
        assert stars_obj.n_all_stars == len(stars_obj)
        assert len(stars_obj.all_stars) == len(stars_obj)

    def test_pickle_operations(self):
        """
        Test pickle state management.
        """
        stars = [EPSFStar(np.ones((5, 5))) for _ in range(2)]
        stars_obj = EPSFStars(stars)

        # Test getstate/setstate
        state = stars_obj.__getstate__()
        new_obj = EPSFStars([])
        new_obj.__setstate__(state)
        assert len(new_obj) == len(stars_obj)

    def test_attribute_access(self):
        """
        Test dynamic attribute access.
        """
        data1 = np.ones((5, 5))
        data2 = np.ones((7, 7)) * 2
        stars = EPSFStars([EPSFStar(data1), EPSFStar(data2)])

        # Test accessing cutout_center attribute
        centers = stars.cutout_center
        assert len(centers) == 2
        assert centers.shape == (2, 2)

        # Test accessing flux attribute
        fluxes = stars.flux
        assert len(fluxes) == 2

        # Test accessing _excluded_from_fit attribute
        excluded = stars._excluded_from_fit
        assert len(excluded) == 2
        assert not any(excluded)  # Should all be False initially

    def test_flat_attributes(self):
        """
        Test flat attribute access methods.
        """
        stars = [EPSFStar(np.ones((5, 5))) for _ in range(2)]
        stars_obj = EPSFStars(stars)

        # Test cutout_center_flat
        centers_flat = stars_obj.cutout_center_flat
        assert centers_flat.shape == (2, 2)

        # Test center_flat
        centers_flat = stars_obj.center_flat
        assert centers_flat.shape == (2, 2)

    def test_star_counting(self):
        """
        Test star counting properties.
        """
        stars = [EPSFStar(np.ones((5, 5))) for _ in range(3)]
        stars_obj = EPSFStars(stars)

        # Test counting properties
        assert stars_obj.n_stars == 3
        assert stars_obj.n_all_stars == 3
        assert stars_obj.n_good_stars == 3

        # Test all_stars and all_good_stars properties
        all_stars = stars_obj.all_stars
        assert len(all_stars) == 3

        good_stars = stars_obj.all_good_stars
        assert len(good_stars) == 3

        # Mark one star as excluded
        stars[1]._excluded_from_fit = True
        assert stars_obj.n_good_stars == 2

    def test_repr(self, simple_wcs):
        """
        Test the repr of a star, a linked star, and a list of stars.
        """
        star = EPSFStar(np.ones((5, 7)), flux=10.0, origin=(20, 30),
                        id_label=3)
        expected = ('<EPSFStar(id_label=3, center=[23.0, 32.0], '
                    'flux=10.0, shape=(5, 7))>')
        assert repr(star) == expected

        linked_star1 = EPSFStar(np.ones((7, 7)), wcs_large=simple_wcs)
        linked_star2 = EPSFStar(np.ones((9, 9)), wcs_large=simple_wcs)
        linked = LinkedEPSFStar([linked_star1, linked_star2])
        expected = '<LinkedEPSFStar(n_stars=2, n_good_stars=2)>'
        assert repr(linked) == expected

        stars = EPSFStars([star, linked])
        expected = '<EPSFStars(n_stars=2, n_all_stars=3, n_good_stars=3)>'
        assert repr(stars) == expected

    def test_shape_attribute(self):
        """
        Test accessing shape attribute through EPSFStars.
        """
        stars = [EPSFStar(np.ones((5, 5))), EPSFStar(np.ones((7, 9)))]
        stars_obj = EPSFStars(stars)

        # Access individual star shapes through the container
        shapes = stars_obj.shape
        assert len(shapes) == 2
        assert shapes[0] == (5, 5)
        assert shapes[1] == (7, 9)

    def test_pickleable(self):
        """
        Verify that EPSFStars can be successfully pickled/unpickled for
        multiprocessing.
        """
        data = np.random.default_rng(42).random((5, 5))
        stars = EPSFStars([EPSFStar(data)])
        unpickled = ForkingPickler.loads(ForkingPickler.dumps(stars))
        assert len(unpickled) == 1
        assert_array_equal(unpickled[0].data, data)

    def test_getattr_with_linked_stars(self, simple_wcs):
        """
        Regression test that attribute delegation works for a mix of
        EPSFStar and multistar LinkedEPSFStar objects (ragged
        per-star values return an object array).
        """
        star = EPSFStar(np.ones((5, 5)))
        linked_star1 = EPSFStar(np.ones((7, 7)), wcs_large=simple_wcs)
        linked_star2 = EPSFStar(np.ones((9, 9)), wcs_large=simple_wcs)
        linked = LinkedEPSFStar([linked_star1, linked_star2])
        stars = EPSFStars([star, linked])

        centers = stars.cutout_center
        assert len(centers) == 2
        assert_array_equal(centers[0], star.cutout_center)
        assert_array_equal(centers[1], linked.cutout_center)

        fluxes = stars.flux
        assert len(fluxes) == 2
        assert fluxes[0] == star.flux
        assert_array_equal(fluxes[1], linked.flux)

        excluded = stars._excluded_from_fit
        assert len(excluded) == 2
        assert not excluded[0]
        assert_array_equal(excluded[1], [False, False])

    def test_cutout_center_flat_with_linked_stars(self, simple_wcs):
        """
        Test cutout_center_flat property with LinkedEPSFStar objects.
        """
        # Create regular stars
        star1 = EPSFStar(np.ones((5, 5)))
        star2 = EPSFStar(np.ones((7, 7)))

        # Create linked stars
        linked_star1 = EPSFStar(np.ones((6, 6)), wcs_large=simple_wcs)
        linked_star2 = EPSFStar(np.ones((8, 8)), wcs_large=simple_wcs)
        linked = LinkedEPSFStar([linked_star1, linked_star2])

        # Create EPSFStars collection with mix of regular and linked stars
        stars = EPSFStars([star1, linked, star2])

        # Test cutout_center_flat property
        centers_flat = stars.cutout_center_flat
        # Should have 4 centers: star1, linked_star1, linked_star2, star2
        assert len(centers_flat) == 4
        assert centers_flat.shape == (4, 2)

    def test_all_stars_with_linked_stars(self, simple_wcs):
        """
        Test all_stars property with LinkedEPSFStar objects.
        """
        # Create regular stars
        star1 = EPSFStar(np.ones((5, 5)))
        star2 = EPSFStar(np.ones((7, 7)))

        # Create linked stars
        linked_star1 = EPSFStar(np.ones((6, 6)), wcs_large=simple_wcs)
        linked_star2 = EPSFStar(np.ones((8, 8)), wcs_large=simple_wcs)
        linked = LinkedEPSFStar([linked_star1, linked_star2])

        # Create EPSFStars collection with mix of regular and linked
        # stars
        stars = EPSFStars([star1, linked, star2])

        # Test all_stars property
        all_stars_list = stars.all_stars
        # Should have 4 stars total: star1, linked_star1, linked_star2,
        # star2
        assert len(all_stars_list) == 4

        # Verify they are all EPSFStar instances
        for star in all_stars_list:
            assert isinstance(star, EPSFStar)


class TestLinkedEPSFStar:
    """
    Tests for LinkedEPSFStar functionality.
    """

    def test_initialization_validation(self):
        """
        Test LinkedEPSFStar initialization validation.
        """
        # Test with non-EPSFStar objects
        match = 'stars_list must contain only EPSFStar objects'
        with pytest.raises(TypeError, match=match):
            LinkedEPSFStar(['not_a_star', 'also_not_a_star'])

        # Test with EPSFStar without WCS
        star_no_wcs = EPSFStar(np.ones((5, 5)))
        match = 'Each EPSFStar object must have a valid wcs_large attribute'
        with pytest.raises(ValueError, match=match):
            LinkedEPSFStar([star_no_wcs])

    def test_constraint_no_good_stars(self, simple_wcs):
        """
        Test constraining centers with no good stars.
        """
        star1 = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs)
        star2 = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs)

        # Mark both as excluded
        star1._excluded_from_fit = True
        star2._excluded_from_fit = True

        linked = LinkedEPSFStar([star1, star2])

        # Should warn about no good stars
        match = 'have all been excluded'
        with pytest.warns(AstropyUserWarning, match=match):
            linked.constrain_centers()

    def test_constraint_single_star(self, simple_wcs):
        """
        Test constraining centers with single star (no-op).
        """
        star = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs)
        linked = LinkedEPSFStar([star])

        # Should do nothing for single star
        original_center = star.cutout_center.copy()
        linked.constrain_centers()
        assert_array_equal(star.cutout_center, original_center)

    def test_all_excluded_property(self, simple_wcs):
        """
        Test the all_excluded property.
        """
        star1 = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs)
        star2 = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs)
        linked = LinkedEPSFStar([star1, star2])

        # Initially, no stars are excluded
        assert not linked.all_excluded

        # Exclude one star
        star1._excluded_from_fit = True
        assert not linked.all_excluded

        # Exclude both stars
        star2._excluded_from_fit = True
        assert linked.all_excluded

    def test_constrain_centers_with_good_stars(self, simple_wcs):
        """
        Test constrain_centers method with good stars.
        """
        # Create multiple stars with different positions (within bounds)
        star1 = EPSFStar(np.ones((7, 7)), wcs_large=simple_wcs,
                         cutout_center=(3.1, 3.1), origin=(20, 20))
        star2 = EPSFStar(np.ones((7, 7)), wcs_large=simple_wcs,
                         cutout_center=(2.9, 2.9), origin=(20, 20))
        star3 = EPSFStar(np.ones((7, 7)), wcs_large=simple_wcs,
                         cutout_center=(3.0, 3.2), origin=(20, 20))

        # Make sure none are excluded
        star1._excluded_from_fit = False
        star2._excluded_from_fit = False
        star3._excluded_from_fit = False

        linked = LinkedEPSFStar([star1, star2, star3])

        # Test constrain_centers (should execute without error)
        linked.constrain_centers()

    @pytest.mark.parametrize('ctype', [('RA---TAN', 'DEC--TAN'),
                                       ('DEC--TAN', 'RA---TAN')])
    def test_constrain_centers_wcs_axis_order(self, ctype):
        """
        Test that constrain_centers handles a WCS whose latitude axis
        comes first.
        """
        wcs = WCS(naxis=2)
        wcs.wcs.crpix = [25, 25]
        wcs.wcs.crval = [200, 30] if ctype[0].startswith('RA') else [30, 200]
        wcs.wcs.cdelt = [0.01, 0.01]
        wcs.wcs.ctype = ctype

        centers = np.array([(3.1, 3.1), (2.9, 2.9), (3.0, 3.2)])
        stars = [EPSFStar(np.ones((7, 7)), wcs_large=wcs,
                          cutout_center=center, origin=(20, 20))
                 for center in centers]
        linked = LinkedEPSFStar(stars)
        linked.constrain_centers()

        expected = np.mean(centers, axis=0)
        for star in stars:
            assert_allclose(star.cutout_center, expected, atol=1e-4)

    def test_constrain_centers_with_some_excluded_stars(self, simple_wcs):
        """
        Test constrain_centers with some excluded stars.
        """
        star1 = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs)
        star2 = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs)
        star3 = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs)

        # Exclude some stars but not all
        star1._excluded_from_fit = True  # Excluded
        star2._excluded_from_fit = False  # Good
        star3._excluded_from_fit = False  # Good

        linked = LinkedEPSFStar([star1, star2, star3])

        # This should process only the good stars. It should not raise
        # warnings since there are good stars
        linked.constrain_centers()

    def test_constrain_all_excluded(self, simple_wcs):
        """
        Test constrain_centers when all stars excluded.
        """
        star1 = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs)
        star2 = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs)

        # Exclude all stars
        star1._excluded_from_fit = True
        star2._excluded_from_fit = True

        linked = LinkedEPSFStar([star1, star2])

        # Should trigger early return and emit warning
        match = 'Cannot constrain centers'
        with pytest.warns(AstropyUserWarning, match=match):
            linked.constrain_centers()

    def test_constrain_fluxes(self, simple_wcs):
        """
        Test that constrain_fluxes sets the fluxes of the good linked
        stars to their mean and leaves excluded stars unchanged.
        """
        star1 = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs, flux=10.0)
        star2 = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs, flux=20.0)
        star3 = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs, flux=90.0)
        star3._excluded_from_fit = True
        linked = LinkedEPSFStar([star1, star2, star3])

        linked.constrain_fluxes()
        assert star1.flux == 15.0
        assert star2.flux == 15.0
        assert star3.flux == 90.0

    def test_constrain_fluxes_single_star(self, simple_wcs):
        """
        Test that constrain_fluxes is a no-op for a single star.
        """
        star = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs, flux=10.0)
        linked = LinkedEPSFStar([star])
        linked.constrain_fluxes()
        assert star.flux == 10.0

    def test_constrain_fluxes_all_excluded(self, simple_wcs):
        """
        Test that constrain_fluxes warns and does nothing when all
        stars are excluded.
        """
        star1 = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs, flux=10.0)
        star2 = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs, flux=20.0)
        star1._excluded_from_fit = True
        star2._excluded_from_fit = True
        linked = LinkedEPSFStar([star1, star2])

        match = 'Cannot constrain fluxes'
        with pytest.warns(AstropyUserWarning, match=match):
            linked.constrain_fluxes()
        assert star1.flux == 10.0
        assert star2.flux == 20.0

    def test_len_getitem_iter(self, simple_wcs):
        """
        Test __len__, __getitem__, and __iter__ methods.
        """
        star1 = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs)
        star2 = EPSFStar(np.ones((7, 7)), wcs_large=simple_wcs)
        linked = LinkedEPSFStar([star1, star2])

        # Test __len__
        assert len(linked) == 2

        # Test __getitem__
        assert linked[0] is star1
        assert linked[1] is star2

        # Test __iter__
        stars_list = list(linked)
        assert len(stars_list) == 2
        assert stars_list[0] is star1
        assert stars_list[1] is star2

    def test_getattr_delegation(self, simple_wcs):
        """
        Test __getattr__ delegation for various attributes.
        """
        star1 = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs)
        star2 = EPSFStar(np.ones((7, 7)), wcs_large=simple_wcs)
        linked = LinkedEPSFStar([star1, star2])

        # Test accessing flux attribute (should be array)
        fluxes = linked.flux
        assert len(fluxes) == 2
        assert fluxes[0] == star1.flux
        assert fluxes[1] == star2.flux

        # Test accessing cutout_center (should be array)
        centers = linked.cutout_center
        assert centers.shape == (2, 2)

        # Test accessing center (should be array)
        centers = linked.center
        assert centers.shape == (2, 2)

    def test_getattr_list_attribute(self, simple_wcs):
        """
        Test that delegated attributes other than the centers and
        fluxes are returned as a list.
        """
        star1 = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs)
        star2 = EPSFStar(np.ones((7, 7)), wcs_large=simple_wcs)
        linked = LinkedEPSFStar([star1, star2])

        origins = linked.origin
        assert isinstance(origins, list)
        assert len(origins) == 2

    def test_getattr_single_star(self, simple_wcs):
        """
        Test __getattr__ with single star (returns scalar not array).
        """
        star = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs)
        linked = LinkedEPSFStar([star])

        # With single star, should return single value not array
        flux = linked.flux
        assert flux == star.flux
        assert not isinstance(flux, np.ndarray)

    def test_excluded_from_fit_delegation(self, simple_wcs):
        """
        Regression test that _excluded_from_fit returns a per-star
        array instead of raising AttributeError.
        """
        star1 = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs)
        star2 = EPSFStar(np.ones((7, 7)), wcs_large=simple_wcs)
        linked = LinkedEPSFStar([star1, star2])

        excluded = linked._excluded_from_fit
        assert_array_equal(excluded, [False, False])

        star2._excluded_from_fit = True
        excluded = linked._excluded_from_fit
        assert_array_equal(excluded, [False, True])

    def test_getattr_private_attribute_error(self, simple_wcs):
        """
        Test that accessing nonexistent private attributes raises
        error.
        """
        star = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs)
        linked = LinkedEPSFStar([star])

        # Accessing nonexistent private attribute should raise
        match = "'LinkedEPSFStar' object has no attribute"
        with pytest.raises(AttributeError, match=match):
            _ = linked._nonexistent_attribute

    def test_pickle_operations(self, simple_wcs):
        """
        Test __getstate__ and __setstate__ for pickling.
        """
        star1 = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs)
        star2 = EPSFStar(np.ones((7, 7)), wcs_large=simple_wcs)
        linked = LinkedEPSFStar([star1, star2])

        # Test getstate/setstate
        state = linked.__getstate__()
        new_linked = LinkedEPSFStar([EPSFStar(np.ones((3, 3)),
                                              wcs_large=simple_wcs)])
        new_linked.__setstate__(state)
        assert len(new_linked) == 2

    def test_flat_properties(self, simple_wcs):
        """
        Test cutout_center_flat and center_flat properties.
        """
        star1 = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs,
                         origin=(10, 20))
        star2 = EPSFStar(np.ones((7, 7)), wcs_large=simple_wcs,
                         origin=(30, 40))
        linked = LinkedEPSFStar([star1, star2])

        # Test cutout_center_flat
        centers_flat = linked.cutout_center_flat
        assert centers_flat.shape == (2, 2)
        assert_array_equal(centers_flat[0], star1.cutout_center)
        assert_array_equal(centers_flat[1], star2.cutout_center)

        # Test center_flat
        centers = linked.center_flat
        assert centers.shape == (2, 2)
        assert_array_equal(centers[0], star1.center)
        assert_array_equal(centers[1], star2.center)

    def test_counting_properties(self, simple_wcs):
        """
        Test n_stars, n_all_stars, and n_good_stars properties.
        """
        star1 = EPSFStar(np.ones((5, 5)), wcs_large=simple_wcs)
        star2 = EPSFStar(np.ones((7, 7)), wcs_large=simple_wcs)
        star3 = EPSFStar(np.ones((6, 6)), wcs_large=simple_wcs)
        linked = LinkedEPSFStar([star1, star2, star3])

        # Test n_stars and n_all_stars (should be same for
        # LinkedEPSFStar)
        assert linked.n_stars == 3
        assert linked.n_all_stars == 3

        # Test n_good_stars
        assert linked.n_good_stars == 3

        # Exclude one star
        star2._excluded_from_fit = True
        assert linked.n_good_stars == 2


class TestExtractStars:
    """
    Tests for extract_stars function.
    """

    def test_extract_stars(self, stars_nddata, stars_table):
        """
        Test basic star extraction functionality.
        """
        size = 11
        stars = extract_stars(stars_nddata, stars_table, size=size)
        assert len(stars) == 4
        assert isinstance(stars, EPSFStars)
        assert isinstance(stars[0], EPSFStars)
        assert stars[0].data.shape == (size, size)
        assert stars.n_stars == stars.n_all_stars
        assert stars.n_stars == stars.n_good_stars
        assert stars.center.shape == (len(stars), 2)

    def test_extract_stars_inputs(self, stars_nddata, stars_table):
        """
        Test extract_stars input validation.
        """
        match = 'All catalog elements must be Table objects'
        with pytest.raises(TypeError, match=match):
            extract_stars(stars_nddata, [(1, 1), (2, 2), (3, 3)])

        match = 'number of catalogs must match the number of input images'
        with pytest.raises(ValueError, match=match):
            extract_stars(stars_nddata, [stars_table, stars_table])

        match = "the catalog must have a 'skycoord' column"
        with pytest.raises(ValueError, match=match):
            extract_stars([stars_nddata, stars_nddata], stars_table)

    def test_array_input(self, stars_data, stars_nddata, stars_table):
        """
        Test that a plain array gives the same stars as NDData.
        """
        stars = extract_stars(stars_data, stars_table, size=11)
        expected = extract_stars(stars_nddata, stars_table, size=11)
        assert len(stars) == len(expected) == 4
        for star, expected_star in zip(stars, expected, strict=True):
            assert_array_equal(star.data, expected_star.data)
            assert_array_equal(star.weights, np.ones((11, 11)))
            assert star.flux == expected_star.flux
            assert_array_equal(star.center, expected_star.center)
            assert star.wcs_large is None

    def test_array_list_input(self, stars_data, stars_nddata, stars_table):
        """
        Test a list of arrays and a list mixing arrays and NDData.
        """
        catalogs = [stars_table, stars_table]
        stars = extract_stars([stars_data, stars_data], catalogs, size=11)
        assert len(stars) == 8

        stars = extract_stars([stars_data, stars_nddata], catalogs, size=11)
        assert len(stars) == 8
        assert_array_equal(stars[0].data, stars[4].data)

    def test_masked_array_input(self, stars_data, stars_table):
        """
        Test that the mask of a masked array zeros the star weights.
        """
        mask = np.zeros(stars_data.shape, dtype=bool)
        mask[15, 15] = True
        data = np.ma.array(stars_data, mask=mask)
        stars = extract_stars(data, stars_table, size=11)
        assert stars[0].weights[5, 5] == 0
        assert np.count_nonzero(stars[0].weights == 0) == 1
        assert_array_equal(stars[1].weights, np.ones((11, 11)))

    @pytest.mark.parametrize('dtype', [int, float])
    def test_non_bool_nddata_mask(self, stars_data, stars_table, dtype):
        """
        Test that a nonboolean NDData mask raises an error.
        """
        mask = np.zeros(stars_data.shape, dtype=dtype)
        mask[15, 15] = 1
        match = 'mask must be a boolean array'
        with pytest.raises(TypeError, match=match):
            extract_stars(NDData(stars_data, mask=mask), stars_table,
                          size=11)

    def test_unmasked_masked_array_input(self, stars_data, stars_table):
        """
        Test a masked array that has no masked values.
        """
        stars = extract_stars(np.ma.array(stars_data), stars_table, size=11)
        assert len(stars) == 4
        assert_array_equal(stars[0].weights, np.ones((11, 11)))

    def test_quantity_input(self, stars_data, stars_table):
        """
        Test that the unit of a Quantity array is ignored.
        """
        stars = extract_stars(stars_data * u.Jy, stars_table, size=11)
        expected = extract_stars(stars_data, stars_table, size=11)
        assert not isinstance(stars[0].data, u.Quantity)
        assert_array_equal(stars[0].data, expected[0].data)

    def test_array_input_invalid(self, simple_data, simple_table):
        """
        Test invalid array inputs.
        """
        match = 'All input images must be 2D'
        with pytest.raises(ValueError, match=match):
            extract_stars(np.ones(3), simple_table)
        with pytest.raises(ValueError, match=match):
            extract_stars(np.ones((2, 50, 50)), simple_table)

        # A nested list is not interpreted as a 2D image
        match = 'All data elements must be 2D arrays or NDData objects'
        with pytest.raises(TypeError, match=match):
            extract_stars(simple_data.tolist(), simple_table)

        skycoord_table = Table()
        skycoord_table['skycoord'] = [SkyCoord(0, 0, unit='deg')]
        match = 'must be an NDData object with a wcs attribute'
        with pytest.raises(ValueError, match=match):
            extract_stars(simple_data, skycoord_table)
        with pytest.raises(ValueError, match=match):
            extract_stars([simple_data, simple_data], skycoord_table)

    def test_empty_catalog(self, simple_nddata):
        """
        Test extraction with empty catalog.
        """
        empty_table = Table()
        empty_table['x'] = []
        empty_table['y'] = []

        match = 'is empty'
        with pytest.warns(AstropyUserWarning, match=match):
            stars = extract_stars(simple_nddata, empty_table)
        assert len(stars) == 0

    def test_stars_outside_image(self, simple_nddata):
        """
        Test extraction with stars outside image bounds.
        """
        table = Table()
        table['x'] = [-10, 100]  # Outside image bounds
        table['y'] = [25, 25]

        match = '2 star cutout\\(s\\) were not extracted'
        with pytest.warns(AstropyUserWarning, match=match):
            stars = extract_stars(simple_nddata, table, size=11)
        assert len(stars) == 0

    def test_star_cutout_ends_at_image_edge(self, simple_nddata):
        """
        Test extraction with a star whose cutout ends exactly at the
        lower edge of the image.

        Regression test for the array-valued ``size`` being compared to
        a tuple in ``overlap_slices``.
        """
        table = Table()
        table['x'] = [-6, 25]
        table['y'] = [25, -6]

        match = '2 star cutout\\(s\\) were not extracted'
        with pytest.warns(AstropyUserWarning, match=match):
            stars = extract_stars(simple_nddata, table, size=11)
        assert len(stars) == 0

    def test_invalid_input_types(self, simple_nddata):
        """
        Test extraction with invalid input types.
        """
        table = Table()
        table['x'] = [25]
        table['y'] = [25]

        # Test invalid data type
        match = 'data must be a 2D array, an NDData object, or a list'
        with pytest.raises(TypeError, match=match):
            extract_stars('not_nddata', table)

        # Test invalid catalog type
        match = 'must be a single Table object'
        with pytest.raises(TypeError, match=match):
            extract_stars(simple_nddata, 'not_table')

    def test_coordinate_validation(self, simple_nddata):
        """
        Test coordinate system validation.
        """
        table = Table()
        table['x'] = [25]
        table['y'] = [25]

        # Test missing skycoord for multiple images
        match = "must have a 'skycoord' column"
        with pytest.raises(ValueError, match=match):
            extract_stars([simple_nddata, simple_nddata], table)

        # Test missing coordinate columns
        bad_table = Table()
        bad_table['flux'] = [100]  # No x, y, or skycoord

        match = "must have either 'x' and 'y' columns or a 'skycoord' column"
        with pytest.raises(ValueError, match=match):
            extract_stars(simple_nddata, bad_table)

    def test_data_validation(self, simple_table):
        """
        Test data input validation.
        """
        # Test invalid data types in list
        match = 'All data elements must be 2D arrays or NDData objects'
        with pytest.raises(TypeError, match=match):
            extract_stars(['not_nddata'], simple_table)

        # Test NDData with no data array
        empty_nddata = NDData(np.array([]))  # Provide empty array
        match = 'All input images must be 2D'
        with pytest.raises(ValueError, match=match):
            extract_stars(empty_nddata, simple_table)

        # Test NDData with wrong dimensions
        nddata_1d = NDData(np.ones(50))
        with pytest.raises(ValueError, match=match):
            extract_stars(nddata_1d, simple_table)

    def test_catalog_validation(self, simple_nddata):
        """
        Test catalog input validation.
        """
        # Test invalid catalog types in list
        match = 'All catalog elements must be Table objects'
        with pytest.raises(TypeError, match=match):
            extract_stars(simple_nddata, ['not_table'])

    def test_coordinate_system_validation(self, simple_nddata):
        """
        Test coordinate system validation for complex cases.
        """
        # Test skycoord-only catalog without WCS
        skycoord_table = Table()
        skycoord_table['skycoord'] = [SkyCoord(0, 0, unit='deg')]

        match = 'must be an NDData object with a wcs attribute'
        with pytest.raises(ValueError, match=match):
            extract_stars(simple_nddata, skycoord_table)

        # Test multiple catalogs with mismatched count
        table1 = Table({'x': [25], 'y': [25]})
        table2 = Table({'x': [25], 'y': [25]})
        match = 'number of catalogs must match the number of input images'
        with pytest.raises(ValueError, match=match):
            extract_stars(simple_nddata, [table1, table2])

    def test_extract_stars_skycoord_and_wcs(self, simple_data, simple_wcs):
        """
        Test extract_stars with skycoord input and WCS.
        """
        nddata_with_wcs = NDData(simple_data)
        nddata_with_wcs.wcs = simple_wcs

        table = Table()
        table['skycoord'] = [SkyCoord(0, 0, unit='deg')]

        stars = extract_stars(nddata_with_wcs, table, size=(11, 11))

        # The WCS reference pixel (1-based crpix [25, 25]) maps the
        # (0, 0) sky position to the 0-based pixel position (24, 24)
        assert len(stars) == 1
        assert_allclose(stars[0].center, (24, 24))

    @pytest.mark.parametrize(('bad_wcs', 'error', 'match'),
                             INVALID_NDDATA_WCS_PARAMS, indirect=['bad_wcs'])
    def test_extract_stars_invalid_wcs(self, simple_data, bad_wcs, error,
                                       match):
        """
        Test that an invalid NDData WCS is rejected when the catalog
        gives sky coordinates, and that it is deprecated and ignored
        when the catalog gives pixel coordinates.
        """
        nddata = NDData(simple_data, wcs=bad_wcs)
        table = Table()
        table['skycoord'] = [SkyCoord(0, 0, unit='deg')]
        with pytest.raises(error, match=match):
            extract_stars(nddata, table, size=11)
        with pytest.raises(error, match=match):
            extract_stars([nddata, nddata], table, size=11)

        table = Table({'x': [25.0], 'y': [25.0]})
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            stars = extract_stars(nddata, table, size=11)
        assert record[0].filename == __file__
        assert len(stars) == 1
        assert stars[0].wcs_large is None

        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            stars = extract_stars([NDData(simple_data), nddata],
                                  [table, table], size=11)
        assert len(stars) == 2

    def test_extract_stars_pixel_catalog_keeps_wcs(self, simple_data,
                                                   simple_wcs):
        """
        Test that a valid NDData WCS is kept as the wcs_large of stars
        extracted at pixel positions.
        """
        nddata = NDData(simple_data, wcs=simple_wcs)
        table = Table({'x': [25.0], 'y': [25.0]})
        stars = extract_stars(nddata, table, size=11)
        assert len(stars) == 1
        assert stars[0].wcs_large is nddata.wcs

    def test_extract_stars_size_validation_coverage(self, simple_nddata):
        """
        Test size validation paths in extract_stars.
        """
        table = Table({'x': [25], 'y': [25]})

        # Test various size configurations to hit validation paths.
        # This should exercise the as_pair validation.
        stars = extract_stars(simple_nddata, table, size=11)
        assert len(stars) == 1

        # Test tuple size
        stars = extract_stars(simple_nddata, table, size=(11, 13))
        assert len(stars) == 1
        assert stars[0].data.shape == (11, 13)

    def test_extract_stars_coordinate_conversion_paths(self,
                                                       simple_data,
                                                       simple_wcs):
        """
        Test coordinate conversion paths in extract_stars.
        """
        nddata_with_wcs = NDData(simple_data)
        nddata_with_wcs.wcs = simple_wcs

        # Test with both x,y and skycoord present (should prefer x,y)
        table = Table()
        table['x'] = [25.0]
        table['y'] = [25.0]
        table['skycoord'] = [SkyCoord(0, 0, unit='deg')]

        stars = extract_stars(nddata_with_wcs, table, size=11)
        assert len(stars) == 1

    def test_extract_stars_id_handling(self, simple_nddata):
        """
        Test ID handling in extract_stars.
        """
        # Test with explicit IDs
        table = Table()
        table['x'] = [25, 30]
        table['y'] = [25, 30]
        table['id'] = ['star_a', 'star_b']

        stars = extract_stars(simple_nddata, table, size=11)
        assert len(stars) == 2
        assert stars[0].id_label == 'star_a'
        assert stars[1].id_label == 'star_b'

        # Test without IDs (should auto-generate)
        table_no_id = Table()
        table_no_id['x'] = [25, 30]
        table_no_id['y'] = [25, 30]

        stars = extract_stars(simple_nddata, table_no_id, size=11)
        assert len(stars) == 2
        assert stars[0].id_label == 1  # Auto-generated starting from 1
        assert stars[1].id_label == 2

    def test_extract_linked_stars_multiple_images(self, simple_wcs):
        """
        Test extracting linked stars from multiple images with single
        catalog.
        """
        # Create two images with WCS
        data1 = np.ones((50, 50)) * 10
        data2 = np.ones((50, 50)) * 20
        nddata1 = NDData(data1)
        nddata1.wcs = simple_wcs
        nddata2 = NDData(data2)
        nddata2.wcs = simple_wcs

        # Create catalog with skycoord at center of image
        table = Table()
        table['skycoord'] = [SkyCoord(0, 0, unit='deg')]

        # Extract linked stars (suppress warnings to avoid pytest error)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', AstropyUserWarning)
            stars = extract_stars([nddata1, nddata2], table, size=11)

        # Should have 1 linked star containing 2 EPSFStar objects
        assert len(stars) == 1
        assert isinstance(stars._data[0], LinkedEPSFStar)
        assert len(stars._data[0]) == 2

    def test_extract_unlinked_stars_multiple_catalogs(self):
        """
        Test extracting stars with multiple catalogs (no linking).
        """
        # Create two images
        data1 = np.ones((50, 50)) * 10
        data2 = np.ones((50, 50)) * 20
        nddata1 = NDData(data1)
        nddata2 = NDData(data2)

        # Create two catalogs with different stars
        table1 = Table({'x': [25], 'y': [25]})
        table2 = Table({'x': [30], 'y': [30]})

        # Extract stars
        stars = extract_stars([nddata1, nddata2], [table1, table2], size=11)

        # Should have 2 separate (not linked) stars
        assert len(stars) == 2
        assert all(isinstance(s, EPSFStar) for s in stars._data)

    def test_extract_linked_stars_partial_extraction(self, simple_wcs):
        """
        Test linked star extraction where star is valid in one image but
        not another (edge case).
        """
        # Create two images - second one is smaller so star near edge
        # won't be extractable
        data1 = np.ones((50, 50)) * 10
        data2 = np.ones((20, 20)) * 20  # Smaller image
        nddata1 = NDData(data1)
        nddata1.wcs = simple_wcs
        nddata2 = NDData(data2)
        nddata2.wcs = simple_wcs

        # Create catalog with star at position that's valid in first
        # but not second
        table = Table()
        table['skycoord'] = [SkyCoord(0, 0, unit='deg')]  # Center

        match = '1 star cutout\\(s\\) were not extracted'
        with pytest.warns(AstropyUserWarning, match=match):
            stars = extract_stars([nddata1, nddata2], table, size=11)

        # The second image star is outside bounds so only 1 is extracted
        assert len(stars) == 1

    def test_extract_stars_flux_column(self):
        """
        Test that a catalog flux column is used for the star fluxes.
        """
        data = np.ones((50, 50))
        catalog = Table({'x': [25.0], 'y': [25.0], 'flux': [12345.0]})
        stars = extract_stars(NDData(data), catalog, size=11)
        assert stars[0].flux == 12345.0

    def test_extract_stars_no_flux_column(self):
        """
        Test that star fluxes are estimated from the cutout data when
        the catalog has no flux column.
        """
        data = np.ones((50, 50))
        catalog = Table({'x': [25.0], 'y': [25.0]})
        stars = extract_stars(NDData(data), catalog, size=11)
        assert_allclose(stars[0].flux, 121.0)

    @pytest.mark.parametrize('suffix', ['_fit', 'fit', '_centroid',
                                        'centroid', '_center', 'center',
                                        '_cen', 'cen', '_pos', 'pos', '_0',
                                        '0', '_init', 'init', '_peak'])
    def test_position_column_names(self, stars_nddata, stars_table, suffix):
        """
        Test that alternative position column names give the same stars
        as the ``x`` and ``y`` columns.
        """
        expected = extract_stars(stars_nddata, stars_table, size=11)
        catalog = stars_table.copy()
        catalog.rename_columns(['x', 'y'], [f'x{suffix}', f'y{suffix}'])
        stars = extract_stars(stars_nddata, catalog, size=11)
        assert_allclose(stars.center, expected.center)

    def test_position_column_priority(self, simple_nddata):
        """
        Test the priority order of the position column names.
        """
        catalog = Table({'x_peak': [20], 'y_peak': [20]})
        stars = extract_stars(simple_nddata, catalog, size=11)
        assert_allclose(stars.center, [20, 20])

        catalog['x_centroid'] = [25.0]
        catalog['y_centroid'] = [26.0]
        stars = extract_stars(simple_nddata, catalog, size=11)
        assert_allclose(stars.center, [25, 26])

        catalog['x'] = [15.0]
        catalog['y'] = [16.0]
        stars = extract_stars(simple_nddata, catalog, size=11)
        assert_allclose(stars.center, [15, 16])

        catalog['x_init'] = [28.0]
        catalog['y_init'] = [29.0]
        stars = extract_stars(simple_nddata, catalog, size=11)
        assert_allclose(stars.center, [28, 29])

        catalog['x_fit'] = [30.0]
        catalog['y_fit'] = [31.0]
        stars = extract_stars(simple_nddata, catalog, size=11)
        assert_allclose(stars.center, [30, 31])

    def test_nonfinite_fit_position_not_extracted(self, simple_nddata):
        """
        Test that a star with a nonfinite fitted position is not
        extracted at its initial position.
        """
        catalog = Table({'x_init': [20.0, 30.0], 'y_init': [20.0, 30.0],
                         'x_fit': [20.5, np.nan], 'y_fit': [20.5, np.nan]})
        match = '1 star\\(s\\) were not extracted'
        with pytest.warns(AstropyUserWarning, match=match):
            stars = extract_stars(simple_nddata, catalog, size=11)
        assert len(stars) == 1
        assert_allclose(stars.center, [20.5, 20.5])

    @pytest.mark.parametrize('masked_col', ['x_centroid', 'y_centroid'])
    def test_masked_position_not_extracted(self, simple_nddata, masked_col):
        """
        Test that a star with a masked position is not extracted.
        """
        catalog = Table({'x_centroid': [20.0, 30.0],
                         'y_centroid': [20.0, 30.0]})
        catalog[masked_col] = MaskedColumn(catalog[masked_col],
                                           mask=[False, True])
        match = 'positions were masked or not finite'
        with pytest.warns(AstropyUserWarning, match=match):
            stars = extract_stars(simple_nddata, catalog, size=11)
        assert len(stars) == 1
        assert_allclose(stars.center, [20, 20])

    def test_masked_quantity_position_not_extracted(self, simple_nddata):
        """
        Test that a star with a masked position is not extracted when
        the position column is a masked `~astropy.units.Quantity`.
        """
        xpos = Masked([20.0, 30.0] * u.pix, mask=[False, True])
        catalog = QTable({'x': xpos, 'y': [20.0, 30.0] * u.pix})
        match = 'positions were masked or not finite'
        with pytest.warns(AstropyUserWarning, match=match):
            stars = extract_stars(simple_nddata, catalog, size=11)
        assert len(stars) == 1
        assert_allclose(stars.center, [20, 20])

    def test_masked_flux_not_extracted(self, simple_nddata):
        """
        Test that a star with a masked catalog flux is not extracted.
        """
        flux = MaskedColumn([100.0, 200.0], mask=[False, True])
        catalog = Table({'x': [20.0, 30.0], 'y': [20.0, 30.0], 'flux': flux})
        match = 'flux values were masked or not finite'
        with pytest.warns(AstropyUserWarning, match=match):
            stars = extract_stars(simple_nddata, catalog, size=11)
        assert len(stars) == 1
        assert_allclose(stars[0].flux, 100.0)

    def test_position_columns_must_match(self, simple_nddata):
        """
        Test that x and y columns from different conventions are not
        combined.
        """
        catalog = Table({'x_centroid': [25.0], 'y_peak': [25]})
        match = "must have either 'x' and 'y' columns or a 'skycoord' column"
        with pytest.raises(ValueError, match=match):
            extract_stars(simple_nddata, catalog)

    def test_skycoord_used_before_alternative_names(self, simple_wcs):
        """
        Test that a ``skycoord`` column takes precedence over
        alternative position column names.
        """
        nddata = NDData(np.ones((50, 50)), wcs=simple_wcs)
        skycoord = simple_wcs.pixel_to_world([20.0], [30.0])
        catalog = Table({'skycoord': skycoord, 'x_centroid': [25.0],
                         'y_centroid': [25.0]})
        stars = extract_stars(nddata, catalog, size=11)
        assert_allclose(stars.center, [20, 30], atol=1e-6)

    def test_skycoord_limits_pixel_columns(self, simple_wcs):
        """
        Test that only the ``x`` and ``y`` columns are read as pixel
        positions when the catalog has a ``skycoord`` column.
        """
        nddata = NDData(np.ones((50, 50)), wcs=simple_wcs)
        skycoord = simple_wcs.pixel_to_world([20.0], [30.0])
        catalog = Table({'skycoord': skycoord, 'x_fit': [25.0],
                         'y_fit': [25.0], 'x': [15.0], 'y': [16.0]})
        stars = extract_stars(nddata, catalog, size=11)
        assert_allclose(stars.center, [15, 16])

        catalog.remove_column('skycoord')
        stars = extract_stars(nddata, catalog, size=11)
        assert_allclose(stars.center, [25, 25])

    def test_skycoord_with_alternative_names_no_wcs(self, simple_wcs):
        """
        Test that alternative position column names are not used in
        place of a ``skycoord`` column when the image has no WCS.
        """
        skycoord = simple_wcs.pixel_to_world([20.0], [30.0])
        catalog = Table({'skycoord': skycoord, 'x_centroid': [25.0],
                         'y_centroid': [25.0]})
        match = 'Other pixel position columns are not used'
        with pytest.raises(ValueError, match=match):
            extract_stars(np.ones((50, 50)), catalog, size=11)

    def test_alternative_names_multiple_catalogs(self, simple_nddata):
        """
        Test alternative position column names with a separate catalog
        for each image.
        """
        catalog1 = Table({'x_centroid': [25.0], 'y_centroid': [25.0]})
        catalog2 = Table({'x_peak': [20], 'y_peak': [30]})
        stars = extract_stars([simple_nddata, simple_nddata],
                              [catalog1, catalog2], size=11)
        assert_allclose(stars.center, [[25, 25], [20, 30]])

    def test_alternative_names_single_catalog_multiple_images(
            self, simple_nddata):
        """
        Test that a single catalog with multiple images still requires a
        ``skycoord`` column.
        """
        catalog = Table({'x_centroid': [25.0], 'y_centroid': [25.0]})
        match = "the catalog must have a 'skycoord' column"
        with pytest.raises(ValueError, match=match):
            extract_stars([simple_nddata, simple_nddata], catalog)

    def test_finder_tables(self, offcenter_star_data):
        """
        Test that source tables from the star finders can be input
        directly.
        """
        data = offcenter_star_data
        finder_table = DAOStarFinder(threshold=1.0, fwhm=3.0).find_stars(data)
        stars = extract_stars(data, finder_table, size=11)
        assert_allclose(stars.center, [finder_table['x_centroid'][0],
                                       finder_table['y_centroid'][0]])
        assert_allclose(stars[0].flux, finder_table['flux'][0])

        peaks_table = find_peaks(data, threshold=1.0)
        stars = extract_stars(data, peaks_table, size=11)
        assert_allclose(stars.center, [25, 25])

    def test_find_peaks_centroid_table(self, offcenter_star_data):
        """
        Test that the centroid columns of a ``find_peaks`` table take
        priority over its peak columns.
        """
        data = offcenter_star_data
        peaks_table = find_peaks(data, threshold=1.0,
                                 centroid_func=centroid_com)
        assert peaks_table['x_centroid'][0] != peaks_table['x_peak'][0]
        stars = extract_stars(data, peaks_table, size=11)
        assert_allclose(stars.center, [peaks_table['x_centroid'][0],
                                       peaks_table['y_centroid'][0]])

    def test_psf_photometry_table(self, offcenter_star_data):
        """
        Test that the fitted positions of a PSF photometry results
        table take priority over its initial positions.
        """
        data = offcenter_star_data
        psfphot = PSFPhotometry(CircularGaussianPRF(fwhm=3.0), (7, 7),
                                aperture_radius=5)
        init_params = Table({'x': [25.0], 'y': [25.0]})
        results = psfphot(data, init_params=init_params)
        assert_allclose(results['x_init'], 25.0)
        stars = extract_stars(data, results, size=11)
        assert_allclose(stars.center, [25.2, 24.7], atol=1e-4)

    def test_extract_stars_flux_estimation_failure(self):
        """
        Test that EPSFStar creation failure emits warning for completely
        masked stars.
        """
        # Create data with explicit zero weights (completely masked)
        data = np.ones((50, 50)) * 100.0
        nddata = NDData(data)
        # Use zero uncertainty which causes infinite weights,
        # which are then set to zero (completely masked)
        uncertainty = StdDevUncertainty(np.zeros((50, 50)))
        nddata.uncertainty = uncertainty

        table = Table({'x': [25], 'y': [25]})

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            stars = extract_stars(nddata, table, size=11)
            # Should warn about failed EPSFStar creation
            warning_messages = [str(warning.message) for warning in w]
            assert any('Failed to create EPSFStar' in msg
                       for msg in warning_messages)
            # Should NOT have duplicate warnings about completely masked
            masked_warnings = [msg for msg in warning_messages
                               if 'completely masked' in msg]
            # Should only have one warning per failed star
            assert len(masked_warnings) == 1

        # No valid stars should be extracted
        assert len(stars) == 0

    def test_extract_stars_completely_masked(self):
        """
        Test extract_stars with completely masked cutouts.
        """
        # Create data with zeros and zero weights
        data = np.zeros((50, 50))
        uncertainty = StdDevUncertainty(np.zeros((50, 50)))
        nddata = NDData(data, uncertainty=uncertainty)

        table = Table({'x': [25, 30, 35], 'y': [25, 30, 35]})

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            stars = extract_stars(nddata, table, size=11)

            # Check warnings
            warning_messages = [str(warning.message) for warning in w]

            # Should have one warning about nonfinite weights
            nonfinite_warnings = [msg for msg in warning_messages
                                  if 'nonfinite weight values' in msg]
            assert len(nonfinite_warnings) == 1

            # Should have warnings about failed EPSFStar creation
            failed_warnings = [msg for msg in warning_messages
                               if 'Failed to create EPSFStar' in msg]
            assert len(failed_warnings) == 3  # One per star

            # Each warning should mention completely masked
            for msg in failed_warnings:
                assert 'completely masked' in msg

        # No valid stars should be extracted
        assert len(stars) == 0

    def test_extract_stars_nonfinite_weights_warning(self):
        """
        Test that nonfinite weights in uncertainty emit warning.
        """
        data = np.ones((50, 50)) * 100
        nddata = NDData(data)

        # Create uncertainty with nonfinite values
        uncertainty = np.ones((50, 50)) * 0.1
        uncertainty[20:30, 20:30] = 0  # Will cause 1/0 = inf in weights
        nddata.uncertainty = StdDevUncertainty(uncertainty)

        table = Table({'x': [25], 'y': [25]})

        match = 'nonfinite weight values'
        with pytest.warns(AstropyUserWarning, match=match):
            stars = extract_stars(nddata, table, size=11)

        # Star should still be extracted (nonfinite weights set to 0)
        assert len(stars) == 1

    def test_extract_stars_weights_input_not_modified(self):
        """
        Regression test that extract_stars does not modify a
        user-supplied float weights uncertainty array when masking is
        applied, and that masked pixels get zero weight in the star.
        """
        class WeightsUncertainty(StdDevUncertainty):
            @property
            def uncertainty_type(self):
                return 'weights'

        data = np.ones((50, 50))
        weights = np.ones((50, 50))
        weights_orig = weights.copy()
        mask = np.zeros((50, 50), dtype=bool)
        mask[25, 25] = True
        nddata = NDData(data, uncertainty=WeightsUncertainty(weights),
                        mask=mask)

        table = Table({'x': [25.0], 'y': [25.0]})
        stars = extract_stars(nddata, table, size=11)

        assert len(stars) == 1
        # The masked pixel has zero weight in the star cutout
        assert stars[0].weights[5, 5] == 0.0
        # The user's weights array is unchanged
        assert_array_equal(weights, weights_orig)

    def test_extract_stars_nonfinite_positions(self, simple_nddata):
        """
        Regression test that nonfinite source positions are skipped
        with a warning instead of raising an error.
        """
        table = Table({'x': [25.0, np.nan], 'y': [25.0, 30.0]})

        match = 'positions were masked or not finite'
        with pytest.warns(AstropyUserWarning, match=match):
            stars = extract_stars(simple_nddata, table, size=11)

        assert len(stars) == 1
        assert_allclose(stars[0].center, (25, 25))

    def test_extract_stars_all_zero_data_warnings(self):
        """
        Test that extract_stars emits individual warnings for stars with
        all-zero data, including their positions.
        """
        # Create an all-zero image
        data = np.zeros((50, 50))
        nddata = NDData(data)

        # Create a table with 3 stars
        table = Table({'x': [10.5, 25.0, 40.8], 'y': [15.2, 30.0, 35.6]})

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            stars = extract_stars(nddata, table, size=11)

            # Should have 3 warnings about all-zero data
            warning_messages = [str(warning.message) for warning in w]
            zero_warnings = [
                msg for msg in warning_messages
                if 'all unmasked data values equal to zero' in msg]
            assert len(zero_warnings) == 3

            # Check that each warning includes the star position
            assert any('10.5' in msg and '15.2' in msg
                       for msg in zero_warnings)
            assert any('25.0' in msg and '30.0' in msg
                       for msg in zero_warnings)
            assert any('40.8' in msg and '35.6' in msg
                       for msg in zero_warnings)

        # All stars should still be extracted with flux=0
        assert len(stars) == 3
        for star in stars:
            assert star.flux == 0.0

    def test_validate_single_catalog_multiple_images_no_wcs(self):
        """
        Test validation error when single catalog with multiple images
        but images lack WCS.
        """
        # Create two images without WCS
        data1 = np.ones((50, 50))
        data2 = np.ones((50, 50))
        nddata1 = NDData(data1)
        nddata2 = NDData(data2)

        # Create catalog with skycoord
        table = Table()
        table['skycoord'] = [SkyCoord(0, 0, unit='deg')]

        # Should raise because images don't have WCS
        match = 'must be an NDData object with a wcs attribute'
        with pytest.raises(ValueError, match=match):
            extract_stars([nddata1, nddata2], table, size=11)

    def test_validate_skycoord_only_catalog_no_wcs(self):
        """
        Test validation when catalog has only skycoord but NDData lacks
        WCS.
        """
        # Create NDData without WCS
        nddata = NDData(np.ones((50, 50)))

        # Create catalog with only skycoord (no x, y columns)
        table = Table()
        table['skycoord'] = [SkyCoord(0, 0, unit='deg')]

        # Should raise because NDData does not have WCS
        match = 'must be an NDData object with a wcs attribute'
        with pytest.raises(ValueError, match=match):
            extract_stars(nddata, table, size=11)

    def test_validate_multiple_catalogs_mixed_wcs(self, simple_wcs):
        """
        Test validation with multiple catalogs where each catalog
        pairs with a usable image.

        A missing WCS is allowed on an image whose catalog has pixel
        coordinates. A skycoord-only catalog requires a WCS only on
        its corresponding image.
        """
        nddata1 = NDData(np.ones((50, 50)))
        # nddata1 intentionally has no WCS
        nddata2 = NDData(np.ones((50, 50)))
        nddata2.wcs = simple_wcs  # Second image has WCS

        # First catalog has x,y (does not need WCS), second has only
        # skycoord
        table1 = Table({'x': [25], 'y': [25]})
        table2 = Table()
        table2['skycoord'] = [SkyCoord(0, 0, unit='deg')]

        # Each catalog pairs with a usable image, so extraction
        # succeeds
        stars = extract_stars([nddata1, nddata2], [table1, table2],
                              size=11)
        assert len(stars) == 2

        # A skycoord-only catalog paired with an image lacking a WCS
        # raises an error
        match = 'the corresponding image must be an NDData object'
        with pytest.raises(ValueError, match=match):
            extract_stars([nddata1, nddata2], [table2, table1], size=11)

    def test_extract_stars_uncertainties(self, epsf_test_data):
        """
        Test extract_stars with various uncertainty types.
        """
        rng = np.random.default_rng(seed=0)
        shape = epsf_test_data['nddata'].data.shape
        error = np.abs(rng.normal(loc=0, scale=1, size=shape))
        uncertainty1 = StdDevUncertainty(error)
        uncertainty2 = uncertainty1.represent_as(VarianceUncertainty)
        uncertainty3 = uncertainty1.represent_as(InverseVariance)
        ndd1 = NDData(epsf_test_data['nddata'].data, uncertainty=uncertainty1)
        ndd2 = NDData(epsf_test_data['nddata'].data, uncertainty=uncertainty2)
        ndd3 = NDData(epsf_test_data['nddata'].data, uncertainty=uncertainty3)

        size = 25
        ndd_inputs = (ndd1, ndd2, ndd3)

        outputs = [extract_stars(ndd_input, epsf_test_data['init_stars'],
                                 size=size) for ndd_input in ndd_inputs]

        for stars in outputs:
            assert len(stars) == len(epsf_test_data['init_stars'])
            assert isinstance(stars, EPSFStars)
            assert isinstance(stars[0], EPSFStars)
            assert stars[0].data.shape == (size, size)
            assert stars[0].weights.shape == (size, size)

        assert_allclose(outputs[0].weights, outputs[1].weights)
        assert_allclose(outputs[0].weights, outputs[2].weights)

    def test_extract_stars_unknown_uncertainty(self, epsf_test_data):
        """
        Test that an uncertainty of unknown type is treated as a
        standard deviation.
        """
        rng = np.random.default_rng(seed=0)
        data = epsf_test_data['nddata'].data
        error = rng.uniform(0.5, 2.0, size=data.shape)
        ndd1 = NDData(data, uncertainty=StdDevUncertainty(error))
        ndd2 = NDData(data, uncertainty=UnknownUncertainty(error))

        init = epsf_test_data['init_stars']
        stars1 = extract_stars(ndd1, init, size=25)
        stars2 = extract_stars(ndd2, init, size=25)
        assert_allclose(stars2.weights, stars1.weights)

    def test_extract_stars_nonfinite_weights(self, epsf_test_data):
        """
        Test extract_stars with sparse zero uncertainty values that create
        nonfinite weights at specific locations. The stars should still
        be extracted successfully, with only the expected warning about
        nonfinite weights being set to zero.
        """
        shape = epsf_test_data['nddata'].data.shape
        init = epsf_test_data['init_stars']

        # Create an uncertainty array with mostly valid (nonzero) values,
        # but include some zero uncertainty values at specific locations
        # within the star cutout regions to trigger nonfinite weights
        uncertainty_data = np.ones(shape)
        for i in range(min(3, len(init))):
            x_pix = int(init['x'][i])
            y_pix = int(init['y'][i])
            # Set a small region around the star center to zero uncertainty
            uncertainty_data[y_pix - 2:y_pix + 3, x_pix - 2:x_pix + 3] = 0.0

        uncertainty = StdDevUncertainty(uncertainty_data)
        ndd = NDData(epsf_test_data['nddata'].data, uncertainty=uncertainty)
        size = 25

        # Should only get the nonfinite weights warning. Stars should
        # still be extracted successfully
        match = 'nonfinite weight values'
        with pytest.warns(AstropyUserWarning, match=match):
            stars = extract_stars(ndd, init[0:3], size=size)

        # All 3 stars should be successfully extracted
        assert len(stars) == 3
        for i in range(3):
            assert stars[i] is not None
            assert stars[i].data.shape == (size, size)

    def test_extract_stars_all_zero_uncertainty(self, epsf_test_data):
        """
        Test extract_stars with all-zero uncertainty values.

        When all uncertainty values are zero, all weights become infinite
        and are then set to zero, resulting in fully-masked cutouts. This
        causes flux estimation to fail because there is no valid data.
        """
        shape = epsf_test_data['nddata'].data.shape

        uncertainty = StdDevUncertainty(np.zeros(shape))
        ndd = NDData(epsf_test_data['nddata'].data, uncertainty=uncertainty)
        size = 25

        # With all-zero uncertainty, stars will fail with completely
        # masked errors because all weights are set to zero (fully
        # masked data).
        match1 = 'Star cutout is completely masked'
        match2 = 'nonfinite weight values'
        with (pytest.warns(AstropyUserWarning, match=match1),
              pytest.warns(AstropyUserWarning, match=match2)):
            stars = extract_stars(ndd,
                                  epsf_test_data['init_stars'][0:3],
                                  size=size)

        # All stars should fail (None) because they are completely masked
        assert len(stars) == 0


def test_star_nonfinite_flux_raises():
    """
    Regression test that a nonfinite flux raises a clear error
    instead of crashing later deep inside the ePSF fitter.
    """
    match = 'flux must be a finite value'
    with pytest.raises(ValueError, match=match):
        EPSFStar(np.ones((5, 5)), flux=np.nan)
    star = EPSFStar(np.ones((5, 5)))
    with pytest.raises(ValueError, match=match):
        star.flux = np.inf


def test_extract_stars_nonfinite_flux_column():
    """
    Regression test that nonfinite catalog flux values are skipped
    with a warning, like nonfinite positions.
    """
    data = np.ones((50, 50))
    catalog = Table({'x': [25.0, 10.0], 'y': [25.0, 10.0],
                     'flux': [100.0, np.nan]})
    match = 'flux values were masked or not finite'
    with pytest.warns(AstropyUserWarning, match=match):
        stars = extract_stars(NDData(data), catalog, size=11)
    assert len(stars) == 1
    assert stars[0].flux == 100.0


def test_zero_flux_star_normalization_no_warning():
    """
    Regression test that normalizing a zero-flux star does not leak a
    RuntimeWarning during ePSF building.
    """
    match = 'All unmasked data values in star cutout are zero'
    with pytest.warns(AstropyUserWarning, match=match):
        star = EPSFStar(np.zeros((5, 5)))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        values = star._data_values_normalized
    assert np.all(np.isnan(values))


@pytest.mark.parametrize('masked_cls', [np.ma.MaskedArray, Masked])
def test_masked_array_data_raises(masked_cls):
    data = masked_cls(np.ones((5, 5)), mask=np.zeros((5, 5), dtype=bool))
    match = 'Masked array inputs are not supported'
    with pytest.raises(TypeError, match=match):
        EPSFStar(data)


def test_non_integral_origin_raises():
    match = 'origin must have integer values'
    with pytest.raises(ValueError, match=match):
        EPSFStar(np.ones((5, 5)), origin=(1.7, 2.3))
    star = EPSFStar(np.ones((5, 5)), origin=(1.0, 2.0))
    assert_array_equal(star.origin, [1, 2])


def test_container_getattr_private_and_empty():
    """
    Regression test that EPSFStars matches LinkedEPSFStar in not
    delegating private attributes (except _excluded_from_fit) and
    that empty containers raise AttributeError.
    """
    star = EPSFStar(np.ones((5, 5)))
    stars = EPSFStars([star])
    assert_array_equal(stars._excluded_from_fit, [False])
    with pytest.raises(AttributeError):
        stars._fit_error_status  # noqa: B018
    empty = EPSFStars([])
    match = ("'EPSFStars' object is empty and has no attribute "
             "'cutout_center'")
    with pytest.raises(AttributeError, match=match):
        empty.cutout_center  # noqa: B018


def test_epsfstars_array_conversion():
    """
    Regression test that a single-star EPSFStars container (e.g., from
    indexing) converts to the 2D star cutout, so that it can be passed
    directly to matplotlib's imshow, and that a multistar container
    stacks the cutouts along the first axis.
    """
    data1 = np.arange(25.0).reshape(5, 5)
    data2 = data1 * 2.0
    stars = EPSFStars([EPSFStar(data1), EPSFStar(data2)])

    single = np.asarray(stars[0])
    assert single.shape == (5, 5)
    assert_array_equal(single, data1)
    assert np.shares_memory(single, data1)

    stacked = np.asarray(stars)
    assert stacked.shape == (2, 5, 5)
    assert_array_equal(stacked[1], data2)

    # dtype and copy keywords are honored
    assert np.asarray(stars[0], dtype=np.float32).dtype == np.float32
    arr = np.array(stars[0], copy=True)
    arr[0, 0] = -99.0
    assert stars[0].data[0, 0] == 0.0


@pytest.mark.parametrize('container', [False, True])
def test_concurrent_deepcopy(container):
    """
    Regression test that a shared EPSFStar or EPSFStars object can be
    deep copied while other threads compute its cached properties.
    """
    data = np.random.default_rng(0).random((11, 11))

    def make_obj():
        stars = [EPSFStar(data.copy(), cutout_center=(5.0, 5.0),
                          origin=(10 * i, 0)) for i in range(3)]
        return EPSFStars(stars) if container else stars[0]

    check_concurrent_deepcopy(make_obj)
