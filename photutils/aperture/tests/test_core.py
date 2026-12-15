# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the core module.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from numpy.testing import assert_allclose

from photutils.aperture import (AperturePhotometry, CircularAnnulus,
                                CircularAperture, EllipticalAnnulus,
                                EllipticalAperture, PolygonAperture,
                                RectangularAnnulus, RectangularAperture,
                                SkyCircularAperture, SkyEllipticalAnnulus,
                                SkyEllipticalAperture, SkyRectangularAnnulus,
                                SkyRectangularAperture)
from photutils.aperture.core import (_aperture_metadata,
                                     _update_method_subpixels_docstring)
from photutils.utils.exceptions import PhotutilsDeprecationWarning

POSITIONS = [(5, 5), (10, 10), (15, 15)]
SCALAR_POS = (5, 5)
SCALAR_POS_20 = (20.0, 20.0)
TRIANGLE_OFFSETS = [(0.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]
SQUARE_OFFSETS = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]

# Apertures with a ``theta`` rotation angle, with the size parameters
# needed to construct them. The annuli pass their inner axis explicitly
# so that no parameter is derived from another at construction, letting
# the mutation tests below vary a single parameter in isolation.
ROTATABLE_PIXEL_APERTURES = [
    (EllipticalAperture, {'a': 6.0, 'b': 2.0}),
    (EllipticalAnnulus, {'a_in': 3.0, 'a_out': 6.0, 'b_in': 1.5,
                         'b_out': 4.0}),
    (RectangularAperture, {'w': 9.0, 'h': 3.0}),
    (RectangularAnnulus, {'w_in': 4.0, 'w_out': 9.0, 'h_in': 2.0,
                          'h_out': 6.0}),
]
ROTATABLE_SKY_APERTURES = [
    (SkyEllipticalAperture, {'a': 6.0 * u.arcsec, 'b': 2.0 * u.arcsec}),
    (SkyEllipticalAnnulus, {'a_in': 3.0 * u.arcsec, 'a_out': 6.0 * u.arcsec,
                            'b_out': 4.0 * u.arcsec}),
    (SkyRectangularAperture, {'w': 9.0 * u.arcsec, 'h': 3.0 * u.arcsec}),
    (SkyRectangularAnnulus, {'w_in': 4.0 * u.arcsec, 'w_out': 9.0 * u.arcsec,
                             'h_out': 6.0 * u.arcsec}),
]


class _CachedMaskAperture(CircularAperture):
    """
    A CircularAperture that caches and reuses its aperture mask, so that
    any in-place modification of the mask data is observable.
    """

    def to_mask(self, *, method='exact', subpixels=5):
        """
        Return the cached aperture mask, computing it if needed.
        """
        if '_mask_cache' not in self.__dict__:
            self.__dict__['_mask_cache'] = super().to_mask(
                method=method, subpixels=subpixels)
        return self.__dict__['_mask_cache']


class RaisesOnCompare:
    """
    Helper object that raises TypeError on any != comparison, used to
    exercise the except-TypeError branch in Aperture.__eq__.
    """

    def __ne__(self, other):
        """
        Raise TypeError unconditionally.
        """
        msg = 'incompatible types'
        raise TypeError(msg)


class TestAperture:
    """
    Tests for branches of the Aperture base class not covered elsewhere.
    """

    def test_eq_different_class(self):
        """
        Test that __eq__ returns False when compared to a different
        class (exercises the isinstance early-return branch).
        """
        aper1 = CircularAperture(SCALAR_POS, r=3)
        aper2 = EllipticalAperture(SCALAR_POS, a=3, b=2, theta=0)
        assert aper1 != aper2

    def test_eq_different_params(self):
        """
        Test that __eq__ returns False when the two instances have
        different _params tuples (exercises the params-mismatch branch).
        """
        aper1 = CircularAperture(SCALAR_POS, r=3)
        aper2 = CircularAperture(SCALAR_POS, r=3)
        # Inject an extended _params tuple at the instance level so that
        # isinstance passes (both CircularAperture instances, same type so
        # Python does not invoke subclass reflection) while the params
        # check diverges, hitting the mismatch return at line 104.
        aper2.__dict__['_params'] = (*CircularAperture._params, 'extra')
        assert aper1 != aper2

    def test_eq_comparison_type_error(self):
        """
        Test that __eq__ returns False (rather than propagating the
        exception) when the position comparison raises TypeError.
        """
        aper1 = CircularAperture(SCALAR_POS, r=3)
        aper2 = CircularAperture(SCALAR_POS, r=3)
        # Bypass the descriptor and inject a position object that raises
        # TypeError on != comparison, mimicking incompatible SkyCoords.
        aper1.__dict__['positions'] = RaisesOnCompare()
        aper2.__dict__['positions'] = RaisesOnCompare()
        assert aper1 != aper2

    def test_eq_polygons_different_vertex_counts(self):
        """
        Test that __eq__ returns False (rather than propagating the
        broadcasting ValueError) for polygons with different numbers of
        vertices.
        """
        aper1 = PolygonAperture(SCALAR_POS, TRIANGLE_OFFSETS)
        aper2 = PolygonAperture(SCALAR_POS, SQUARE_OFFSETS)
        assert aper1 != aper2
        assert aper2 != aper1
        assert not aper1 == aper2  # noqa: SIM201

    def test_eq_polygons_different_vertex_counts_containment(self):
        """
        Test that container operations that rely on __eq__ work for
        polygons with different numbers of vertices.
        """
        aper1 = PolygonAperture(SCALAR_POS, TRIANGLE_OFFSETS)
        aper2 = PolygonAperture(SCALAR_POS, SQUARE_OFFSETS)
        apertures = [aper2, aper1]
        assert aper1 in apertures
        apertures.remove(aper1)
        assert apertures == [aper2]

    def test_eq_different_position_counts(self):
        """
        Test that __eq__ returns False (rather than propagating the
        broadcasting ValueError) for apertures with different numbers of
        positions.
        """
        aper1 = CircularAperture(POSITIONS, r=3)
        aper2 = CircularAperture(POSITIONS[:2], r=3)
        assert aper1 != aper2


class TestPixelAperture:
    """
    Tests for branches of the PixelAperture class not covered elsewhere.
    """

    def test_to_mask_invalid_method(self):
        """
        Test that to_mask raises ValueError for an unrecognised
        method string (exercises the invalid-method branch in
        _translate_mask_method).
        """
        aper = CircularAperture(SCALAR_POS, r=3)
        match = "mask method must be 'center', 'subpixel', or 'exact'"
        with pytest.raises(ValueError, match=match):
            aper.to_mask(method='invalid')

    def test_bbox_multi_position(self):
        """
        Test that the bbox property returns a list for a multiposition
        aperture (exercises the nonscalar branch).
        """
        aper = CircularAperture(POSITIONS, r=3)
        bbox = aper.bbox
        assert isinstance(bbox, list)
        assert len(bbox) == len(POSITIONS)

    @pytest.mark.parametrize('subpixels', [True, False])
    def test_to_mask_bool_subpixels(self, subpixels):
        """
        Test that a bool subpixels value is rejected. bool is a subclass
        of int, so True would otherwise be silently used as subpixels=1.
        """
        aper = CircularAperture(SCALAR_POS, r=3)
        match = 'subpixels must be an integer'
        with pytest.raises(TypeError, match=match):
            aper.to_mask(method='subpixel', subpixels=subpixels)

    def test_area_overlap_does_not_modify_mask(self):
        """
        Test that area_overlap does not modify the data of the aperture
        mask it is given, which it would if a cached mask were reused.
        """
        data = np.ones((25, 25))
        mask = np.zeros(data.shape, dtype=bool)
        mask[12, 12] = True

        aper = _CachedMaskAperture((12, 12), r=5)
        expected = aper.to_mask().data.copy()
        area = aper.area_overlap(data, mask=mask)

        assert_allclose(aper.to_mask().data, expected)
        # The masked pixel is still excluded from the area
        assert_allclose(area, aper.area_overlap(data) - 1.0)


class TestPixelAperturePhotometry:
    """
    Tests for error-handling branches of PixelAperture._photometry.
    """

    def setup_method(self):
        """
        Set up a simple scalar aperture and matching data array.
        """
        self.aper = CircularAperture(SCALAR_POS, r=3)
        self.data = np.ones((20, 20))

    def test_photometry_1d_data_error(self):
        """
        Test that photometry raises ValueError when data is not a
        2D array.
        """
        match = 'data must be a 2D array'
        with pytest.raises(ValueError, match=match):
            self.aper._photometry(np.ones(20))

    def test_photometry_error_shape_mismatch(self):
        """
        Test that photometry raises ValueError when the error array
        does not match the data shape.
        """
        match = 'error must have the same shape as data'
        with pytest.raises(ValueError, match=match):
            self.aper._photometry(self.data, error=np.ones((5, 5)))

    def test_photometry_unit_mismatch_error(self):
        """
        Test that photometry raises ValueError when data and error
        have different units.
        """
        match = 'they both must have the same units'
        with pytest.raises(ValueError, match=match):
            self.aper._photometry(
                self.data * u.Jy,
                error=self.data * u.ct,
            )

    def test_photometry_basic(self):
        """
        Test that photometry returns the expected flux for a uniform
        data array with no error input, and that the returned error
        array has the same length as the flux array, filled with NaN.
        """
        result = self.aper._photometry(self.data)
        assert_allclose(result.flux, np.pi * 9, rtol=1e-3)
        assert len(result.flux_err) == len(result.flux)
        assert_allclose(result.flux_err, np.nan)

    def test_photometry_area_matches_area_overlap(self):
        """
        Test that the result area matches area_overlap for a simple
        nonmasked, fully-overlapping aperture.
        """
        result = self.aper._photometry(self.data)
        expected = self.aper.area_overlap(self.data)
        assert result.area.unit == u.pix**2
        assert_allclose(result.area.value, expected)

    def test_photometry_area_no_overlap_nan(self):
        """
        Test that the result area is NaN for an aperture with no overlap
        with the data.
        """
        aper = CircularAperture((-50, -50), r=3)
        result = aper._photometry(self.data)
        assert np.isnan(result.area.value).all()

    def test_photometry_area_units(self):
        """
        Test that the result area always has units of pix**2 regardless
        of whether the data/error are Quantity or plain arrays.
        """
        result = self.aper._photometry(self.data)
        assert result.area.unit == u.pix**2

        result_q = self.aper._photometry(self.data * u.Jy,
                                         error=self.data * u.Jy)
        assert result_q.area.unit == u.pix**2
        assert_allclose(result.area.value, result_q.area.value,
                        equal_nan=True)

    def test_photometry_area_batch_vs_mask_path(self):
        """
        Test that the batch and mask code paths produce identical area
        values.
        """
        aper = CircularAperture(POSITIONS, r=5.5)
        mask = np.zeros(self.data.shape, dtype=bool)
        mask[5, 5] = True

        batch = aper._batch_photometry(self.data, error=None, mask=mask,
                                       method='exact', subpixels=5)
        assert batch is not None
        legacy = aper._mask_photometry(self.data, error=None, mask=mask,
                                       method='exact', subpixels=5)
        # Areas are the third element of each result
        assert_allclose(batch[2], legacy[2], rtol=1e-12, equal_nan=True)

    def test_do_photometry_deprecated(self):
        """
        Test that the deprecated do_photometry method emits a
        deprecation warning and returns a plain (flux, flux_err)
        2-tuple matching the private photometry engine.
        """
        error = np.full(self.data.shape, 0.1)
        expected = self.aper._photometry(self.data, error=error)
        match = r'Use AperturePhotometry instead'
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            result = self.aper.do_photometry(self.data, error=error)
        assert len(result) == 2
        flux, flux_err = result
        assert_allclose(flux, expected.flux)
        assert_allclose(flux_err, expected.flux_err)


class TestApertureParameterMutation:
    """
    Tests that reassigning an aperture parameter after construction
    gives results identical to a freshly constructed aperture.
    """

    @staticmethod
    def _assert_same_geometry(aper, expected):
        assert_allclose(aper._xy_extents, expected._xy_extents)
        assert aper.bbox == expected.bbox
        assert_allclose(aper.to_mask().data, expected.to_mask().data)
        assert_allclose(aper.area, expected.area)

        data = np.arange(41 * 41, dtype=float).reshape((41, 41))
        assert_allclose(AperturePhotometry(data, aper).flux,
                        AperturePhotometry(data, expected).flux)

    @pytest.mark.parametrize(('aperture_class', 'params'),
                             ROTATABLE_PIXEL_APERTURES)
    def test_theta_reassignment(self, aperture_class, params):
        """
        Test that reassigning theta invalidates all of the cached
        geometry, including the rotation angle in radians.
        """
        theta = 0.7
        aper = aperture_class(SCALAR_POS_20, theta=0.0, **params)
        # Cache the cached properties derived from the original theta
        aper.to_mask()
        aper.theta = theta

        expected = aperture_class(SCALAR_POS_20, theta=theta, **params)
        assert aper._theta_rad == expected._theta_rad
        self._assert_same_geometry(aper, expected)

    @pytest.mark.parametrize(('aperture_class', 'params'),
                             ROTATABLE_PIXEL_APERTURES)
    def test_size_reassignment(self, aperture_class, params):
        """
        Test that reassigning a size parameter invalidates all of the
        cached geometry.
        """
        name, value = next(iter(params.items()))
        aper = aperture_class(SCALAR_POS_20, theta=0.3, **params)
        aper.to_mask()
        setattr(aper, name, value * 0.5)

        expected = aperture_class(SCALAR_POS_20, theta=0.3,
                                  **{**params, name: value * 0.5})
        self._assert_same_geometry(aper, expected)

    @pytest.mark.parametrize(('aperture_class', 'params'),
                             ROTATABLE_PIXEL_APERTURES)
    def test_positions_reassignment(self, aperture_class, params):
        """
        Test that reassigning positions invalidates all of the cached
        geometry.
        """
        aper = aperture_class(SCALAR_POS_20, theta=0.3, **params)
        aper.to_mask()
        aper.positions = (23.0, 17.0)

        expected = aperture_class((23.0, 17.0), theta=0.3, **params)
        self._assert_same_geometry(aper, expected)

    @pytest.mark.parametrize(('aperture_class', 'params'),
                             ROTATABLE_SKY_APERTURES)
    def test_sky_theta_reassignment(self, aperture_class, params, tan_wcs):
        """
        Test that reassigning theta on a sky aperture invalidates the
        cached rotation angle in radians.
        """
        theta = 35.0 * u.deg
        position = SkyCoord(ra=10.0, dec=30.0, unit='deg')
        aper = aperture_class(position, theta=0.0 * u.deg, **params)
        # Cache the cached properties derived from the original theta
        aper.to_pixel(tan_wcs)
        aper.theta = theta

        expected = aperture_class(position, theta=theta, **params)
        assert aper._theta_rad == expected._theta_rad
        assert aper.to_pixel(tan_wcs) == expected.to_pixel(tan_wcs)

    def test_concurrent_first_reassignment(self):
        """
        Test that the first parameter reassignments of instances of a
        new aperture class are safe when made concurrently from multiple
        threads.

        Each reassignment resets the cached properties named by the
        class. A new class is used for each round so that no per-class
        state is left over from earlier rounds or tests.
        """
        n_threads = 8

        def reassign(aper, barrier):
            barrier.wait()
            aper.r = 4.0
            return aper.r

        for i in range(200):
            aperture_class = type(f'CircularAperture{i}',
                                  (CircularAperture,), {})
            apertures = [aperture_class(SCALAR_POS_20, r=3.0)
                         for _ in range(n_threads)]
            barrier = threading.Barrier(n_threads)
            with ThreadPoolExecutor(max_workers=n_threads) as executor:
                results = list(executor.map(reassign, apertures,
                                            [barrier] * n_threads))
            assert results == [4.0] * n_threads


class TestApertureReprStr:
    """
    Tests for __repr__ and __str__ of various aperture types.
    """

    def test_repr_scalar(self):
        """
        Test __repr__ for a scalar CircularAperture.
        """
        aper = CircularAperture(SCALAR_POS, r=np.float64(3))
        assert repr(aper) == 'CircularAperture([5., 5.], r=3.0)'

    def test_repr_multi(self):
        """
        Test that the rows of the positions are aligned in __repr__.
        """
        aper = CircularAnnulus(POSITIONS, r_in=3, r_out=5)
        expected = ('CircularAnnulus([[ 5.,  5.],\n'
                    '                 [10., 10.],\n'
                    '                 [15., 15.]], r_in=3.0, r_out=5.0)')
        assert repr(aper) == expected

    def test_repr_quantity(self):
        """
        Test __repr__ for an angle Quantity.
        """
        aper = EllipticalAperture(SCALAR_POS, a=3, b=2, theta=30 * u.deg)
        expected = 'EllipticalAperture([5., 5.], a=3.0, b=2.0, theta=30.0 deg)'
        assert repr(aper) == expected

    def test_str_scalar(self):
        """
        Test __str__ for a scalar CircularAperture.
        """
        aper = CircularAperture(SCALAR_POS, r=3)
        expected = ('<photutils.aperture.CircularAperture>\n'
                    'positions: [5., 5.]\n'
                    'r: 3.0')
        assert str(aper) == expected

    def test_str_multi(self):
        """
        Test that the rows of the positions are aligned in __str__.
        """
        aper = CircularAperture(POSITIONS, r=3)
        expected = ('<photutils.aperture.CircularAperture>\n'
                    'positions: [[ 5.,  5.],\n'
                    '            [10., 10.],\n'
                    '            [15., 15.]]\n'
                    'r: 3.0')
        assert str(aper) == expected

    def test_repr_sky(self):
        """
        Test __repr__ for a SkyCircularAperture.
        """
        pos = SkyCoord(ra=10, dec=20, unit='deg')
        aper = SkyCircularAperture(pos, r=1.0 * u.arcsec)
        expected = ('SkyCircularAperture(<SkyCoord (ICRS): (ra, dec) in deg\n'
                    '    (10., 20.)>, r=1.0 arcsec)')
        assert repr(aper) == expected

    def test_repr_unset(self):
        """
        Test that an aperture whose parameters are not set has no such
        attributes and can still be shown.
        """
        aper = CircularAperture.__new__(CircularAperture)
        assert not hasattr(aper, 'r')
        with pytest.raises(AttributeError, match="no attribute 'positions'"):
            _ = aper.positions
        assert repr(aper) == 'CircularAperture(<unset>, r=<unset>)'
        expected = ('<photutils.aperture.CircularAperture>\n'
                    'positions: <unset>\n'
                    'r: <unset>')
        assert str(aper) == expected


class TestApertureIteration:
    """
    Tests for __iter__ and __len__ of Aperture objects.
    """

    def test_iter(self):
        """
        Test that iterating over a multiposition aperture yields
        scalar apertures.
        """
        aper = CircularAperture(POSITIONS, r=3)
        items = list(aper)
        assert len(items) == len(POSITIONS)
        for item in items:
            assert item.isscalar

    def test_copy(self):
        """
        Test that copy creates a deep copy with independent data.
        """
        aper = CircularAperture(POSITIONS, r=3)
        aper_copy = aper.copy()
        assert aper == aper_copy
        aper_copy.r = 5.0
        assert aper != aper_copy
        assert aper.r == 3.0

    def test_copy_sky(self):
        """
        Test that copy works for SkyAperture objects.
        """
        pos = SkyCoord(ra=[10, 20], dec=[30, 40], unit='deg')
        aper = SkyCircularAperture(pos, r=1.0 * u.arcsec)
        aper_copy = aper.copy()
        assert aper == aper_copy

    def test_concurrent_deepcopy(self):
        """
        Regression test that a shared aperture can be deep copied while
        other threads read its cached properties.

        A deep copy iterates the instance dict. On a free-threaded build
        this raised "dictionary changed size during iteration" when
        another thread added a cached property at the same time.
        """
        positions = np.random.default_rng(0).uniform(20, 80, (30, 2))
        n_threads = 8
        for _ in range(50):
            aper = CircularAperture(positions, r=5.0)
            names = aper._cached_properties
            barrier = threading.Barrier(n_threads)

            def worker(start, *, aper=aper, names=names, barrier=barrier):
                barrier.wait()
                copies = []
                for name in names[start:] + names[:start]:
                    _ = getattr(aper, name)
                    copies.append(deepcopy(aper))
                return copies

            with ThreadPoolExecutor(max_workers=n_threads) as executor:
                results = list(executor.map(worker, range(n_threads)))
            for copies in results:
                assert all(aper_copy == aper for aper_copy in copies)


class TestApertureMetadata:
    """
    Tests for the _aperture_metadata helper function.
    """

    def test_metadata_keys(self):
        """
        Test that _aperture_metadata returns the expected keys.
        """
        aper = CircularAperture(SCALAR_POS, r=3)
        meta = _aperture_metadata(aper)
        assert 'aperture' in meta
        assert meta['aperture'] == 'CircularAperture'
        assert 'aperture_r' in meta
        assert meta['aperture_r'] == 3.0

    def test_metadata_with_index(self):
        """
        Test that _aperture_metadata uses the index in keys.
        """
        aper = CircularAperture(SCALAR_POS, r=3)
        meta = _aperture_metadata(aper, index='_0')
        assert 'aperture_0' in meta
        assert meta['aperture_0'] == 'CircularAperture'
        assert 'aperture_0_r' in meta

    def test_metadata_class_name_not_repeated(self):
        """
        Test that aperture class name key is set exactly once.
        """
        aper = EllipticalAperture(SCALAR_POS, a=5, b=3, theta=0)
        meta = _aperture_metadata(aper)
        assert meta['aperture'] == 'EllipticalAperture'
        assert 'aperture_a' in meta
        assert 'aperture_b' in meta
        assert 'aperture_theta' in meta


class TestMethodSubpixelsDocstring:
    """
    Tests for the _update_method_subpixels_docstring decorator.
    """

    def test_insert_descriptions(self):
        """
        Test that the placeholder is replaced by the method and
        subpixels descriptions.
        """
        @_update_method_subpixels_docstring
        def func():
            """
            Summary.

            Parameters
            ----------
            <method_subpixels_descriptions>
            """

        doc = func.__doc__
        assert '<method_subpixels_descriptions>' not in doc
        assert "method : {'exact', 'center', 'subpixel'}, optional" in doc
        assert 'subpixels : int, optional' in doc

    def test_indentation_preserved(self):
        """
        Test that the inserted text is indented to match the
        placeholder.

        The docstring is assigned manually to avoid the compile-time
        docstring dedenting introduced in Python 3.13.
        """
        def func():
            pass

        func.__doc__ = ('Summary.\n\n'
                        '        Parameters\n'
                        '        ----------\n'
                        '        <method_subpixels_descriptions>\n')
        _update_method_subpixels_docstring(func)

        lines = func.__doc__.splitlines()
        method_line = next(line for line in lines
                           if line.lstrip().startswith('method :'))
        assert method_line.startswith('        method :')
        subpixels_line = next(line for line in lines
                              if line.lstrip().startswith('subpixels :'))
        assert subpixels_line.startswith('        subpixels :')

    def test_no_placeholder_noop(self):
        """
        Test that the decorator is a no-op if no placeholder is present.

        The docstring is assigned manually to avoid the compile-time
        docstring dedenting introduced in Python 3.13.
        """
        def func():
            pass

        docstring = '\n        Summary with no placeholder.\n        '
        func.__doc__ = docstring

        assert _update_method_subpixels_docstring(func) is func
        assert func.__doc__ == docstring

    def test_none_docstring_noop(self):
        """
        Test that the decorator is a no-op if no docstring exists.
        """
        @_update_method_subpixels_docstring
        def func():
            pass

        assert func.__doc__ is None

    def test_class_docstring(self):
        """
        Test that the decorator also updates a class docstring.
        """
        @_update_method_subpixels_docstring
        class Example:
            """
            Summary.

            Parameters
            ----------
            <method_subpixels_descriptions>
            """

        assert '<method_subpixels_descriptions>' not in Example.__doc__
        assert 'subpixels : int, optional' in Example.__doc__

    def test_method_bullets_placeholder(self):
        """
        Test that the method-bullets placeholder is replaced by only the
        method bullet list, without the method header or the subpixels
        description.
        """
        @_update_method_subpixels_docstring
        def func():
            """
            Summary.

            Parameters
            ----------
            <method_bullets>
            """

        doc = func.__doc__
        assert '<method_bullets>' not in doc
        assert "* ``'exact'`` (default):" in doc
        assert "* ``'center'``:" in doc
        assert "* ``'subpixel'``:" in doc
        assert "method : {'exact', 'center', 'subpixel'}, optional" not in doc
        assert 'subpixels : int, optional' not in doc

    def test_subpixels_description_placeholder(self):
        """
        Test that the subpixels-description placeholder is replaced by
        only the subpixels parameter description.
        """
        @_update_method_subpixels_docstring
        def func():
            """
            Summary.

            Parameters
            ----------
            <subpixels_description>
            """

        doc = func.__doc__
        assert '<subpixels_description>' not in doc
        assert 'subpixels : int, optional' in doc
        assert "method : {'exact', 'center', 'subpixel'}, optional" not in doc
        assert "* ``'exact'`` (default):" not in doc
