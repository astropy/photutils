# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the geometry module.
"""

import copy
import pickle  # nosec B403

import astropy.units as u
import numpy as np
import pytest
from astropy import log
from astropy.coordinates import Angle
from astropy.modeling.models import Gaussian2D
from numpy.testing import assert_allclose
from scipy.integrate import quad

from photutils.aperture import EllipticalAperture
from photutils.datasets import make_noise_image
from photutils.isophote.geometry import EllipseGeometry, _format_repr_value
from photutils.isophote.tests.helpers import (make_test_image,
                                              record_deprecation_warnings)

# Numbers without units, as Python and NumPy floats and integers
NUMBERS = [0.5, 1, np.float32(0.5), np.float64(0.5), np.int64(1)]
NUMBER_IDS = ['float', 'int', 'float32', 'float64', 'int64']


class TestEllipseGeometry:
    """
    Test the attributes and representation of a geometry.
    """

    @pytest.mark.parametrize(('value', 'expected'), [
        (256.0, '256.0'),
        (np.float64(0.25405541098942225), '0.254055'),
        (29.282000000000007, '29.282'),
        (-1.0e-10, '-1e-10'),
        (123456789.0, '1.23457e+08'),
        (np.nan, 'nan'),
        (np.inf, 'inf'),
        (np.int64(44), '44'),
        (True, 'True'),
        (np.False_, 'False'),
        (None, 'None'),
        (40.0 * u.deg, '40.0 deg'),
        (179.16365970229916 * u.deg, '179.164 deg'),
        ('bilinear', "'bilinear'"),
    ])
    def test_format_repr_value(self, value, expected):
        """
        Test that the repr and str values round floats to 6 significant
        digits and keep a decimal point for whole numbers.
        """
        assert _format_repr_value(value) == expected

    def test_repr_str(self):
        """
        Test the repr and str of an EllipseGeometry.
        """
        geometry = EllipseGeometry(np.float64(256.0), 255.5, 20.0,
                                   0.25405541098942225, 40.0 * u.deg, step=0.2,
                                   fix_center=True)
        expected = ('<EllipseGeometry(x_center=256.0, y_center=255.5, '
                    'sma=20.0, ellipticity=0.254055, orientation=40.0 deg, '
                    'step=0.2, linear_growth=False, fix_center=True, '
                    'fix_orientation=False, fix_ellipticity=False)>')
        assert repr(geometry) == expected

        expected = ('<photutils.isophote.geometry.EllipseGeometry>\n'
                    'x_center: 256.0\n'
                    'y_center: 255.5\n'
                    'sma: 20.0\n'
                    'ellipticity: 0.254055\n'
                    'orientation: 40.0 deg\n'
                    'step: 0.2\n'
                    'linear_growth: False\n'
                    'fix_center: True\n'
                    'fix_orientation: False\n'
                    'fix_ellipticity: False')
        assert str(geometry) == expected

    def test_fix_flags(self):
        geometry = EllipseGeometry(50.0, 50.0, 10.0, 0.3, 0.5 * u.rad,
                                   fix_orientation=True)
        assert geometry.fix_center is False
        assert geometry.fix_orientation is True
        assert geometry.fix_ellipticity is False
        geometry._fix = np.array([True, True, False, True])
        assert geometry.fix_center is True
        assert geometry.fix_orientation is False
        assert geometry.fix_ellipticity is True

        # The center is fixed only if both of its coordinates are fixed.
        geometry._fix = np.array([True, False, False, False])
        assert geometry.fix_center is False

    def test_to_aperture(self):
        geometry = EllipseGeometry(x_center=75.0, y_center=60.0, sma=20.0,
                                   ellipticity=0.25,
                                   orientation=30.0 * u.deg)
        aperture = geometry.to_aperture()
        assert isinstance(aperture, EllipticalAperture)
        assert_allclose(aperture.positions, (75.0, 60.0))
        assert aperture.a == 20.0
        assert aperture.b == 15.0
        assert_allclose(aperture.theta.to_value(u.deg), 30.0)

    @pytest.mark.parametrize(('sma', 'ellipticity'), [(0.0, 0.2), (20.0, 1.0)])
    def test_to_aperture_invalid(self, sma, ellipticity):
        geometry = EllipseGeometry(x_center=75.0, y_center=60.0, sma=sma,
                                   ellipticity=ellipticity,
                                   orientation=30.0 * u.deg)
        match = 'positive semimajor axis length and an ellipticity smaller'
        with pytest.raises(ValueError, match=match):
            geometry.to_aperture()

    @pytest.mark.parametrize('sma', [-1.0, np.nan, np.inf])
    def test_invalid_sma(self, sma):
        match = 'sma must be finite and nonnegative'
        with pytest.raises(ValueError, match=match):
            EllipseGeometry(x_center=75.0, y_center=60.0, sma=sma,
                            ellipticity=0.2, orientation=30.0 * u.deg)


class TestOrientation:
    """
    Test that the ``orientation`` of a geometry is an angular quantity.
    """

    @pytest.mark.parametrize('value', [30.0 * u.deg, (np.pi / 6) * u.rad,
                                       Angle(30.0, 'deg')])
    def test_keyword_quantity(self, value):
        records, geometry = record_deprecation_warnings(
            lambda: EllipseGeometry(50.0, 50.0, 10.0, 0.3,
                                    orientation=value))
        assert records == []
        assert_allclose(geometry._orientation_rad, np.pi / 6)
        assert isinstance(geometry.orientation, u.Quantity)
        assert geometry.orientation.unit == u.deg
        assert_allclose(geometry.orientation.value, 30.0)

    @pytest.mark.parametrize('value', [30.0 * u.deg, Angle(30.0, 'deg')])
    def test_positional_quantity(self, value):
        records, geometry = record_deprecation_warnings(
            lambda: EllipseGeometry(50.0, 50.0, 10.0, 0.3, value))
        assert records == []
        assert_allclose(geometry._orientation_rad, np.pi / 6)

    @pytest.mark.parametrize('value', NUMBERS, ids=NUMBER_IDS)
    def test_keyword_number(self, value):
        match = 'orientation must be an angular Quantity, e.g., 30 \\* u.deg'
        with pytest.raises(TypeError, match=match):
            EllipseGeometry(50.0, 50.0, 10.0, 0.3, orientation=value)

    @pytest.mark.parametrize(('args', 'kwargs'),
                             [((), {'orientation': 30.0 * u.m}),
                              ((30.0 * u.m,), {})])
    def test_non_angular_unit(self, args, kwargs):
        """
        Test that an orientation with a non-angular unit is rejected,
        whether it is input by keyword or by position.
        """
        with pytest.raises(u.UnitsError):
            EllipseGeometry(50.0, 50.0, 10.0, 0.3, *args, **kwargs)

    def test_set_orientation_quantity(self):
        geometry = EllipseGeometry(50.0, 50.0, 10.0, 0.3, 0.5 * u.rad)
        geometry.orientation = 30.0 * u.deg
        assert_allclose(geometry._orientation_rad, np.pi / 6)
        geometry.orientation = Angle(0.25, 'rad')
        assert geometry._orientation_rad == 0.25

    @pytest.mark.parametrize('value', NUMBERS, ids=NUMBER_IDS)
    def test_set_orientation_number(self, value):
        geometry = EllipseGeometry(50.0, 50.0, 10.0, 0.3, 0.5 * u.rad)
        match = 'orientation must be an angular Quantity, e.g., 30 \\* u.deg'
        with pytest.raises(TypeError, match=match):
            geometry.orientation = value
        assert geometry._orientation_rad == 0.5

    def test_set_orientation_non_angular_unit(self):
        geometry = EllipseGeometry(50.0, 50.0, 10.0, 0.3, 0.5 * u.rad)
        with pytest.raises(u.UnitsError):
            geometry.orientation = 30.0 * u.m
        assert geometry._orientation_rad == 0.5

    def test_orientation_attribute(self):
        geometry = EllipseGeometry(50.0, 50.0, 10.0, 0.3, 30.0 * u.deg)
        assert isinstance(geometry.orientation, u.Quantity)
        assert geometry.orientation.unit == u.deg
        assert_allclose(geometry.orientation.value, 30.0)

    def test_copy_and_pickle(self):
        geometry = EllipseGeometry(50.0, 50.0, 10.0, 0.3, 0.5 * u.rad,
                                   step=0.2, fix_center=True)

        def clones():
            return (copy.copy(geometry), copy.deepcopy(geometry),
                    pickle.loads(  # noqa: S301
                        pickle.dumps(geometry)))  # nosec B301

        records, result = record_deprecation_warnings(clones)
        assert records == []
        for clone in result:
            assert clone._orientation_rad == 0.5
            assert clone.ellipticity == 0.3
            assert clone.step == 0.2
            assert clone.fix_center


class TestPolarCoordinates:
    """
    Test the conversion to polar coordinates and the ellipse radius.
    """

    def test_to_polar(self):
        # Trivial case of a circle centered in (0.0, 0.0)
        geometry = EllipseGeometry(0.0, 0.0, 100.0, 0.0, 0.0 * u.rad, step=0.2,
                                   linear_growth=False)

        r, p = geometry.to_polar(100.0, 0.0)
        assert_allclose(r, 100.0, atol=0.1)
        assert_allclose(p, 0.0, atol=0.0001)

        r, p = geometry.to_polar(0.0, 100.0)
        assert_allclose(r, 100.0, atol=0.1)
        assert_allclose(p, np.pi / 2.0, atol=0.0001)

        # Vector with length 100.0 at 45 deg angle
        r, p = geometry.to_polar(70.71, 70.71)
        assert_allclose(r, 100.0, atol=0.1)
        assert_allclose(p, np.pi / 4.0, atol=0.0001)

        # Position angle tilted 45 deg from X-axis
        geometry = EllipseGeometry(0.0, 0.0, 100.0, 0.0, (np.pi / 4.0) * u.rad,
                                   step=0.2, linear_growth=False)

        r, p = geometry.to_polar(100.0, 0.0)
        assert_allclose(r, 100.0, atol=0.1)
        assert_allclose(p, np.pi * 7.0 / 4.0, atol=0.0001)

        r, p = geometry.to_polar(0.0, 100.0)
        assert_allclose(r, 100.0, atol=0.1)
        assert_allclose(p, np.pi / 4.0, atol=0.0001)

        # Vector with length 100.0 at 45 deg angle
        r, p = geometry.to_polar(70.71, 70.71)
        assert_allclose(r, 100.0, atol=0.1)
        assert_allclose(p, np.pi * 2.0, atol=0.0001)

    def test_to_polar_integer_input(self):
        """
        Test that integer coordinates and centers do not truncate the
        polar radii.
        """
        geometry = EllipseGeometry(0, 0, 10.0, 0.3, 0.5 * u.rad)
        x = np.array([[1, 2], [3, 4]])
        y = np.array([[1, 1], [2, 2]])
        radius, angle = geometry.to_polar(x, y)
        expected = EllipseGeometry(0.0, 0.0, 10.0, 0.3, 0.5 * u.rad).to_polar(
            x.astype(float), y.astype(float))
        assert_allclose(radius, expected[0])
        assert_allclose(angle, expected[1])

    @pytest.mark.parametrize('pa', [0.3, -0.5])
    def test_to_polar_scalar_vectorized(self, pa):
        """
        Test that the scalar and vectorized polar coordinates agree in all
        quadrants, including at the ellipse center.
        """
        geometry = EllipseGeometry(10.0, 20.0, 5.0, 0.2, pa * u.rad)
        x = np.array([10.0, 15.0, 5.0, 5.0, 15.0, 10.0, 7.0])
        y = np.array([20.0, 23.0, 23.0, 17.0, 17.0, 25.0, 20.0])
        radius, angle = geometry.to_polar(x, y)
        for i, (xi, yi) in enumerate(zip(x, y, strict=True)):
            radius_i, angle_i = geometry.to_polar(float(xi), float(yi))
            assert_allclose(radius_i, radius[0, i])
            assert_allclose(angle_i, angle[0, i], atol=1e-12)

        assert radius[0, 0] == 0
        dx = x[1:] - 10.0
        dy = y[1:] - 20.0
        assert_allclose(radius[0, 1:], np.hypot(dx, dy))
        expected = np.mod(np.arctan2(dy, dx) - pa, 2 * np.pi)
        assert_allclose(angle[0, 1:], expected, atol=1e-12)
        assert np.all((angle >= 0) & (angle < 2 * np.pi))

    def test_radius(self):
        geometry = EllipseGeometry(0.0, 0.0, 100.0, 0.3, (np.pi / 4) * u.rad,
                                   step=0.2, linear_growth=False)
        r = geometry.radius(0.0)
        assert_allclose(r, 100.0, atol=0.01)

        r = geometry.radius(np.pi / 2)
        assert_allclose(r, 70.0, atol=0.01)


class TestSectorGeometry:
    """
    Test the geometry of the sampling sectors and annulus, and the
    semimajor axis updates.
    """

    @pytest.mark.parametrize(('step', 'linear_growth'),
                             [(0.2, False), (20.0, True)])
    def test_sector(self, step, linear_growth):
        geometry = EllipseGeometry(255.0, 255.0, 100.0, 0.4,
                                   (np.pi / 2) * u.rad, step=step,
                                   linear_growth=linear_growth)

        sma1, sma2 = geometry._bounding_ellipses()
        assert_allclose((sma1, sma2), (90.0, 110.0), atol=0.01)

        # Using an arbitrary angle of 0.5 rad. This is to avoid a polar
        # vector that sits on top of one of the ellipse's axis.
        vertex_x, vertex_y = geometry._initialize_sector_geometry(0.6)
        assert_allclose(geometry._sector_angular_width, 0.0571, atol=0.01)
        assert_allclose(geometry.sector_area, 63.83, atol=0.01)
        assert_allclose(vertex_x, [215.4, 206.6, 213.5, 204.3], atol=0.1)
        assert_allclose(vertex_y, [316.1, 329.7, 312.5, 325.3], atol=0.1)

    @pytest.mark.parametrize(('center', 'angle', 'vertex_x', 'vertex_y'), [
        (0.0, 45.0, [65.21, 79.70, 62.03, 75.81],
         [62.03, 75.81, 65.21, 79.70]),
        (0.0, 0.0, [89.97, 109.97, 89.97, 109.96], [-2.25, -2.75, 2.25, 2.75]),
        (100.0, 45.0, [165.21, 179.70, 162.03, 175.81],
         [162.03, 175.81, 165.21, 179.70]),
        (100.0, 225.0, [34.79, 20.30, 37.97, 24.19],
         [37.97, 24.19, 34.79, 20.30]),
    ])
    def test_sector_vertices(self, center, angle, vertex_x, vertex_y):
        """
        Test the vertices of sectors of a circle with a radius of 100.
        """
        geometry = EllipseGeometry(center, center, 100.0, 0.0, 0.0 * u.rad,
                                   step=0.2, linear_growth=False)
        vertices = geometry._initialize_sector_geometry(np.deg2rad(angle))
        assert_allclose(vertices[0], vertex_x, atol=0.01)
        assert_allclose(vertices[1], vertex_y, atol=0.01)

    @pytest.mark.parametrize('phi', [0.0, 0.05, 1.0, np.pi / 2, np.pi, 4.0,
                                     6.2, 2.0 * np.pi])
    def test_sector_area(self, phi):
        """
        Test the elliptical sector area against a numerical integration,
        including sectors that straddle a polar angle of 0, pi, or 2 pi.
        """
        eps = 0.4
        geometry = EllipseGeometry(100.0, 100.0, 20.0, eps, 0.3 * u.rad,
                                   step=0.1)
        geometry._initialize_sector_geometry(phi)
        sma1, sma2 = geometry._bounding_ellipses()
        phi1, phi2 = geometry._polar_angle_sector_limits()

        def radius_squared(angle, sma):
            q = 1.0 - eps
            return (sma * q)**2 / ((q * np.cos(angle))**2 + np.sin(angle)**2)

        expected = quad(lambda angle: 0.5 * (radius_squared(angle, sma2)
                                             - radius_squared(angle, sma1)),
                        phi1, phi2)[0]
        assert_allclose(geometry.sector_area, expected, rtol=1e-10)

    def test_polar_angle_sector_limits(self):
        geometry = EllipseGeometry(0.0, 0.0, 100.0, 0.3, (np.pi / 4) * u.rad,
                                   step=0.2, linear_growth=False)
        geometry._initialize_sector_geometry(np.pi / 3)
        phi1, phi2 = geometry._polar_angle_sector_limits()
        assert_allclose(phi1, 1.022198, atol=0.0001)
        assert_allclose(phi2, 1.072198, atol=0.0001)

    def test_bounding_ellipses(self):
        geometry = EllipseGeometry(0.0, 0.0, 100.0, 0.3, (np.pi / 4) * u.rad,
                                   step=0.2, linear_growth=False)
        sma1, sma2 = geometry._bounding_ellipses()
        assert_allclose((sma1, sma2), (90.0, 110.0), atol=0.01)

    @pytest.mark.parametrize(('step', 'linear_growth'),
                             [(5.0, True), (2.5, False)])
    def test_bounding_ellipses_large_step(self, step, linear_growth):
        """
        Test that the inner bounding ellipse is not negative if the step is
        larger than twice the semimajor axis length.
        """
        geometry = EllipseGeometry(10.0, 10.0, 2.0, 0.2, 0.0 * u.rad,
                                   step=step, linear_growth=linear_growth)
        sma1, sma2 = geometry._bounding_ellipses()
        assert sma1 == 0.0
        assert_allclose(sma2, 4.5)

    def test_reset_sma(self):
        geometry = EllipseGeometry(0.0, 0.0, 100.0, 0.0, 0.0 * u.rad, step=0.2,
                                   linear_growth=False)
        sma, step = geometry._reset_sma(0.2)
        assert_allclose(sma, 83.33, atol=0.01)
        assert_allclose(step, -0.1666, atol=0.001)

        geometry = EllipseGeometry(0.0, 0.0, 100.0, 0.0, 0.0 * u.rad,
                                   step=20.0, linear_growth=True)
        sma, step = geometry._reset_sma(20.0)
        assert_allclose(sma, 80.0, atol=0.01)
        assert_allclose(step, -20.0, atol=0.01)

    def test_update_sma(self):
        geometry = EllipseGeometry(0.0, 0.0, 100.0, 0.0, 0.0 * u.rad, step=0.2,
                                   linear_growth=False)
        sma = geometry._update_sma(0.2)
        assert_allclose(sma, 120.0, atol=0.01)

        geometry = EllipseGeometry(0.0, 0.0, 100.0, 0.0, 0.0 * u.rad,
                                   step=20.0, linear_growth=True)
        sma = geometry._update_sma(20.0)
        assert_allclose(sma, 120.0, atol=0.01)


class TestFindCenter:
    """
    Test ``EllipseGeometry.find_center``.
    """

    @pytest.mark.parametrize(('x_center', 'y_center'),
                             [(3.0, 50.0), (50.0, 96.0), (6.0, 4.0),
                              (96.0, 97.0)])
    def test_near_edge(self, x_center, y_center):
        """
        Test find_center for a galaxy near the image edges, where the
        centerer box extends beyond the image.
        """
        data = make_test_image(nx=100, ny=100, x_center=x_center,
                               y_center=y_center, sma=10.0, noise=1.0, seed=0)
        geometry = EllipseGeometry(x_center, y_center, 10.0, 0.2, 0.1 * u.rad)
        geometry.find_center(data, verbose=False)
        assert abs(geometry.x_center - x_center) <= 1
        assert abs(geometry.y_center - y_center) <= 1

    def test_nonfinite(self):
        """
        Test that nonfinite values are excluded by find_center.
        """
        data = make_test_image(nx=100, ny=100, x_center=50, y_center=50,
                               sma=10.0, noise=1.0, seed=0)
        geometry = EllipseGeometry(52.0, 48.0, 10.0, 0.2, 0.1 * u.rad)
        geometry.find_center(data, verbose=False)

        data[49, 48] = np.nan
        data[51, 53] = np.inf
        geometry_nan = EllipseGeometry(52.0, 48.0, 10.0, 0.2, 0.1 * u.rad)
        geometry_nan.find_center(data, verbose=False)
        assert geometry_nan.x_center == geometry.x_center
        assert geometry_nan.y_center == geometry.y_center

    def test_masked(self):
        """
        Test that masked pixels are excluded by find_center.
        """
        data = make_test_image(nx=100, ny=100, x_center=50, y_center=50,
                               sma=10.0, noise=1.0, seed=0)
        geometry = EllipseGeometry(52.0, 48.0, 10.0, 0.2, 0.1 * u.rad)
        geometry.find_center(data, verbose=False)

        data[46:49, 54:57] = 1.0e4
        geometry_bad = EllipseGeometry(52.0, 48.0, 10.0, 0.2, 0.1 * u.rad)
        geometry_bad.find_center(data, verbose=False)
        center = (geometry.x_center, geometry.y_center)
        assert (geometry_bad.x_center, geometry_bad.y_center) != center

        mask = np.zeros(data.shape, dtype=bool)
        mask[46:49, 54:57] = True
        geometry_masked = EllipseGeometry(52.0, 48.0, 10.0, 0.2, 0.1 * u.rad)
        geometry_masked.find_center(np.ma.masked_array(data, mask=mask),
                                    verbose=False)
        assert geometry_masked.x_center == geometry.x_center
        assert geometry_masked.y_center == geometry.y_center

    def test_outside_image(self):
        """
        Test that find_center starts from the image center if the initial
        center is outside of the image.
        """
        data = make_test_image(nx=100, ny=100, x_center=50, y_center=50,
                               sma=10.0, noise=1.0, seed=0)
        geometry = EllipseGeometry(-20.0, 150.0, 10.0, 0.2, 0.1 * u.rad)
        geometry.find_center(data, verbose=False)
        assert abs(geometry.x_center - 50) <= 1
        assert abs(geometry.y_center - 50) <= 1

    def test_below_threshold(self):
        """
        Test that the center is not changed if the figure of merit is below
        the threshold.
        """
        data = make_test_image(nx=100, ny=100, x_center=50, y_center=50,
                               sma=10.0, noise=1.0, seed=0)
        geometry = EllipseGeometry(52.0, 48.0, 10.0, 0.2, 0.1 * u.rad)
        with log.log_to_list() as log_list:
            geometry.find_center(data, threshold=1e10)
        assert geometry.x_center == 52.0
        assert geometry.y_center == 48.0
        assert 'below the threshold' in log_list[0].msg

    @pytest.mark.parametrize(('x_center', 'y_center'),
                             [(50.0, 50.0), (50.4, 50.4), (49.6, 50.3),
                              (50.3, 49.6), (49.7, 49.8)])
    def test_nearest_pixel(self, x_center, y_center):
        """
        Test that find_center returns the pixel nearest to the center of
        a symmetric source.
        """
        yy, xx = np.mgrid[0:101, 0:101]
        model = Gaussian2D(100.0, x_center, y_center, 6.0, 5.0, theta=0.4)
        data = model(xx, yy)
        geometry = EllipseGeometry(53.0, 47.0, 10.0, 0.2, 0.1 * u.rad)
        geometry.find_center(data, verbose=False)
        assert geometry.x_center == round(x_center)
        assert geometry.y_center == round(y_center)

    def test_noise(self):
        """
        Test that the centerer does not find an object in an image of pure
        noise with the default threshold, as in the STSDAS ellipse task.
        """
        data = make_noise_image((101, 101), distribution='gaussian', mean=0.0,
                                stddev=1.0, seed=0)
        geometry = EllipseGeometry(50.0, 50.0, 10.0, 0.2, 0.1 * u.rad)
        with log.log_to_list() as log_list:
            geometry.find_center(data)
        assert geometry.x_center == 50.0
        assert geometry.y_center == 50.0
        assert 'below the threshold' in log_list[0].msg

    def test_no_valid_data(self):
        """
        Test that the positions whose circular samples have no valid data
        points are skipped, so that the center is not changed for an image
        without valid data.
        """
        data = np.full((101, 101), np.nan)
        geometry = EllipseGeometry(52.0, 48.0, 10.0, 0.2, 0.1 * u.rad)
        geometry.find_center(data, verbose=False)
        assert geometry.x_center == 52.0
        assert geometry.y_center == 48.0

    def test_flipped(self):
        """
        Test that find_center has no preferred direction.

        The center found in an image that is flipped along both axes must
        be the flipped center, to within 1 pixel. The circular samples
        start at a fixed polar angle, so they are not symmetric under the
        flip, and the noise changes the figure of merit slightly.
        """
        yy, xx = np.mgrid[0:101, 0:101]
        data = Gaussian2D(100.0, 50.0, 50.0, 6.0, 5.0, theta=0.4)(xx, yy)
        data += make_noise_image(data.shape, distribution='gaussian', mean=0.0,
                                 stddev=20.0, seed=9)
        geometry = EllipseGeometry(50.0, 50.0, 10.0, 0.2, 0.1 * u.rad)
        geometry.find_center(data, verbose=False)
        assert abs(geometry.x_center - 50) <= 2
        assert abs(geometry.y_center - 50) <= 2

        geometry_flipped = EllipseGeometry(50.0, 50.0, 10.0, 0.2, 0.1 * u.rad)
        geometry_flipped.find_center(data[::-1, ::-1], verbose=False)
        assert abs(geometry_flipped.x_center - (100 - geometry.x_center)) <= 1
        assert abs(geometry_flipped.y_center - (100 - geometry.y_center)) <= 1

    def test_flat_image(self):
        """
        Test that the center is not changed, without any warnings, if the
        image has no scatter.
        """
        geometry = EllipseGeometry(52.0, 48.0, 10.0, 0.2, 0.1 * u.rad)
        geometry.find_center(np.ones((101, 101)), verbose=False)
        assert geometry.x_center == 52.0
        assert geometry.y_center == 48.0

    def test_negative_threshold(self):
        """
        Test that the center is not changed for a negative threshold if no
        position has a figure of merit.
        """
        geometry = EllipseGeometry(52.0, 48.0, 10.0, 0.2, 0.1 * u.rad)
        geometry.find_center(np.ones((101, 101)), threshold=-1.0,
                             verbose=False)
        assert geometry.x_center == 52.0
        assert geometry.y_center == 48.0
