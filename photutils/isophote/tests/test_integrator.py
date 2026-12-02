# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the integrator module.
"""

import copy
import itertools

import astropy.units as u
import numpy as np
import pytest
from astropy.modeling.models import Gaussian2D
from numpy.testing import assert_allclose, assert_array_equal

import photutils.isophote
from photutils.isophote import integrator
from photutils.isophote.ellipse import Ellipse
from photutils.isophote.geometry import EllipseGeometry
from photutils.isophote.integrator import _INTEGRATORS
from photutils.isophote.sample import EllipseSample
from photutils.isophote.tests.helpers import INTEGRATION_MODES, make_test_image


@pytest.fixture(name='tilted_galaxy_image', scope='module')
def fixture_tilted_galaxy_image():
    """
    Return a read-only, noiseless image of a galaxy with a position
    angle of 45 degrees.
    """
    data = make_test_image(noise=1.0e-12, pa=np.pi / 4, seed=0)
    data.flags.writeable = False
    return data


# The sampled values for each integration mode: the semimajor axis
# length, whether the pixels near 200 are masked, the number of valid
# and total sample points, the mean and standard deviation of the
# sampled intensities, and the sector area.
SAMPLE_VALUES = [
    ('bilinear', 40.0, False, 225, 225, 200.764, 21.548, 2.0),
    ('bilinear', 10.0, False, 57, 57, 1045.415, 143.047, 2.0),
    ('nearest_neighbor', 40.0, False, 225, 225, 200.716, 21.624, 1.0),
    ('mean', 40.0, False, 64, 64, 199.909, 21.268, 12.623),
    ('mean', 5.0, False, 29, 29, 2339.018, 284.734, 2.0),
    ('median', 40.0, False, 64, 64, 199.524, 21.206, 12.623),
    ('bilinear', 40.0, True, 157, 225, 201.525, 25.212, 2.0),
    ('mean', 40.0, True, 51, 64, 199.975, 24.130, 12.623),
]


@pytest.mark.parametrize(('integration_mode', 'sma', 'masked', 'n_valid',
                          'n_total', 'mean', 'std', 'sector_area'),
                         SAMPLE_VALUES)
def test_sample_values(tilted_galaxy_image, integration_mode, sma, masked,
                       n_valid, n_total, mean, std, sector_area):
    """
    Test the sampled values of each integration mode, for unmasked and
    masked data.

    The sample at a semimajor axis length of 5 pixels is too narrow for
    the mean mode, which falls back to the bilinear mode.
    """
    data = tilted_galaxy_image
    if masked:
        data = np.ma.masked_values(data, 200.0, atol=10.0, rtol=0.0)
    sample = EllipseSample(data, sma, integration_mode=integration_mode)
    angles, radii, intensities = sample.extract()

    assert sample.n_valid == n_valid
    assert sample.n_total == n_total
    assert len(angles) == len(radii) == len(intensities) == n_valid
    assert_allclose(np.mean(intensities), mean, rtol=1e-4)
    assert_allclose(np.std(intensities), std, rtol=1e-3)
    assert_allclose(np.max(radii), sma, atol=0.01)
    assert_allclose(np.min(radii), 0.8 * sma, atol=0.01)
    assert_allclose(sample.sector_area, sector_area, rtol=1e-3)


@pytest.mark.parametrize('integration_mode', INTEGRATION_MODES)
def test_masked_and_nonfinite(integration_mode, galaxy_image):
    """
    Test that masked pixels and nonfinite pixels are excluded in the
    same way.
    """
    mask = np.zeros(galaxy_image.shape, dtype=bool)
    mask[230:260, 280:300] = True

    kwargs = {'integration_mode': integration_mode}
    sample = EllipseSample(galaxy_image, 40.0, **kwargs)
    sample.update()
    masked = np.ma.masked_array(galaxy_image, mask=mask)
    sample_masked = EllipseSample(masked, 40.0, **kwargs)
    sample_masked.update()
    data_nan = galaxy_image.copy()
    data_nan[mask] = np.nan
    sample_nan = EllipseSample(data_nan, 40.0, **kwargs)
    sample_nan.update()

    assert sample_masked.n_valid < sample.n_valid
    assert sample_masked.n_total == sample.n_total
    assert_array_equal(sample_masked.extract(), sample_nan.extract())


@pytest.mark.parametrize('integration_mode', INTEGRATION_MODES)
def test_masked_infinite_values(integration_mode):
    """
    Test that infinite values of both signs in masked pixels do not
    change the sample.
    """
    data = make_test_image(nx=128, ny=128, seed=0)
    mask = np.zeros(data.shape, dtype=bool)
    mask[60:70, 80:90] = True
    data_inf = data.copy()
    data_inf[mask] = np.inf
    data_inf[62:66, 82:86] = -np.inf

    kwargs = {'x_center': 64.0, 'y_center': 64.0,
              'integration_mode': integration_mode}
    sample = EllipseSample(np.ma.masked_array(data, mask=mask), 20.0,
                           **kwargs)
    sample_inf = EllipseSample(np.ma.masked_array(data_inf, mask=mask), 20.0,
                               **kwargs)

    assert sample.extract().shape[1] > 0
    assert_array_equal(sample_inf.extract(), sample.extract())


@pytest.mark.parametrize('integration_mode', ['nearest_neighbor', 'bilinear'])
@pytest.mark.parametrize('x_center', [1.0e30, -1.0e30])
def test_very_large_path_coordinates(integration_mode, x_center):
    """
    Test that path points with coordinates too large to be pixel
    indices are skipped like the points outside of the image.
    """
    data = make_test_image(nx=128, ny=128, seed=0)
    sample = EllipseSample(data, 10.0, x_center=x_center, y_center=64.0,
                           integration_mode=integration_mode)
    values = sample.extract()
    assert values.shape == (3, 0)
    assert sample.n_total > 0
    assert sample.n_valid == 0


@pytest.mark.parametrize('integration_mode', ['mean', 'median'])
def test_area_sectors_outside_image(integration_mode):
    """
    Test that the area integrators skip the sectors that are not
    entirely inside the image.
    """
    data = make_test_image(nx=128, ny=128, seed=0)
    kwargs = {'x_center': 100.0, 'y_center': 64.0,
              'integration_mode': integration_mode}
    sample = EllipseSample(data, 40.0, **kwargs)
    angles, _, values = sample.extract()
    assert 0 < sample.n_valid < sample.n_total

    # The sectors that are kept have the same values as in a wider
    # image that contains the whole ellipse.
    data_wide = np.pad(data, ((0, 0), (0, 64)))
    sample_wide = EllipseSample(data_wide, 40.0, **kwargs)
    angles_wide, _, values_wide = sample_wide.extract()
    assert sample_wide.n_total == sample.n_total
    assert sample_wide.n_valid == sample_wide.n_total
    keep = np.isin(angles_wide, angles)
    assert_array_equal(values_wide[keep], values)


@pytest.mark.parametrize(('values', 'expected'),
                         [([3.0, 1.0, 2.0], 2.0),
                          ([4.0, 1.0, 3.0, 2.0], 2.5),
                          ([10.0, 1.0, 2.0, 3.0, 4.0, 100.0], 3.5)])
def test_median_integrator_value(values, expected):
    """
    Test that the median of an even number of pixel values is the
    average of the two middle values, as in the STSDAS ellipse task.
    """
    geometry = EllipseGeometry(10.0, 10.0, 5.0, 0.2, 0.0 * u.rad)
    integrator = _INTEGRATORS['median'](np.zeros((20, 20)), geometry, [], [],
                                        [])
    result = integrator.compute_sample_values(np.array(values),
                                              np.array([len(values)]))
    assert_array_equal(result, [expected])


@pytest.mark.parametrize('dtype', [np.float64, np.float32, np.int32])
@pytest.mark.parametrize(('integration_mode', 'func'),
                         [('mean', lambda values: values.mean(dtype=float)),
                          ('median', np.median)])
def test_area_integrator_sector_values(integration_mode, func, dtype):
    """
    Test that the sample values of several sectors computed at once
    are those of each sector computed separately.

    The mean is computed in double precision for any input dtype.
    """
    rng = np.random.default_rng(0)
    counts = np.array([7, 12, 8, 31, 7])
    values = rng.uniform(0.0, 100.0, counts.sum()).astype(dtype)
    geometry = EllipseGeometry(10.0, 10.0, 5.0, 0.2, 0.0 * u.rad)
    integrator = _INTEGRATORS[integration_mode](np.zeros((20, 20)),
                                                geometry, [], [], [])
    result = integrator.compute_sample_values(values, counts)
    sectors = np.split(values, np.cumsum(counts)[:-1])
    assert_array_equal(result, [func(sector) for sector in sectors])


@pytest.mark.parametrize('value', [np.float32(3.0e38), 1.0e308])
def test_median_integrator_large_values(value):
    """
    Test that the median of an odd number of values near the largest
    float does not overflow.
    """
    values = np.full(7, value)
    geometry = EllipseGeometry(10.0, 10.0, 5.0, 0.2, 0.0 * u.rad)
    integrator = _INTEGRATORS['median'](np.zeros((20, 20)), geometry, [], [],
                                        [])
    result = integrator.compute_sample_values(values, np.array([7]))
    assert_array_equal(result, [value])


def _reference_area_sample(image, geometry, integration_mode):
    """
    Sample an image along an elliptical path one sector at a time.

    This is a direct implementation of the area integration, used as a
    reference. The input geometry is modified.
    """
    data = np.ma.getdata(image)
    mask = np.ma.getmaskarray(image)
    ny, nx = data.shape
    sma1, sma2 = geometry._bounding_ellipses()
    eps_ = 1.0 - geometry.ellipticity
    bilinear = _INTEGRATORS['bilinear'](image, geometry, [], [], [])

    angles = []
    radii = []
    values = []
    sector_areas = []
    n_outside = 0
    n_fallback = 0
    phi = geometry._initial_polar_angle
    radius = geometry._initial_polar_radius
    while phi <= 2.0 * np.pi:
        vertex_x, vertex_y = geometry._initialize_sector_geometry(phi)
        phi1, phi2 = geometry._polar_angle_sector_limits()
        sector_areas.append(geometry.sector_area)
        i1 = int(min(vertex_x)) - 1
        j1 = int(min(vertex_y)) - 1
        i2 = int(max(vertex_x)) + 1
        j2 = int(max(vertex_y)) + 1
        if i1 < 0 or j1 < 0 or i2 >= nx - 1 or j2 >= ny - 1:
            n_outside += 1
        else:
            dx = np.arange(i1, i2) - geometry.x_center
            dy = (np.arange(j1, j2) - geometry.y_center)[:, np.newaxis]
            rp = np.hypot(dx, dy)
            phip = np.mod(np.arctan2(dy, dx) - geometry._orientation_rad,
                          2.0 * np.pi)
            aux = eps_ / np.sqrt((eps_ * np.cos(phip))**2
                                 + np.sin(phip)**2)
            dphi = np.mod(phip - phi1, 2.0 * np.pi)
            inside = ((dphi < phi2 - phi1) & (rp < sma2 * aux)
                      & (rp >= sma1 * aux))
            box_values = data[j1:j2, i1:i2][inside]
            good = (np.isfinite(box_values)
                    & ~mask[j1:j2, i1:i2][inside])
            box_values = box_values[good]
            if box_values.size > 6:
                angles.append(phi)
                radii.append(radius)
                if integration_mode == 'mean':
                    values.append(box_values.mean(dtype=float))
                else:
                    values.append(np.median(box_values))
            else:
                n_fallback += 1
                _, _, point = bilinear.integrate_path(np.array([radius]),
                                                      np.array([phi]))
                if point.size > 0:
                    angles.append(phi)
                    radii.append(radius)
                    values.append(point[0])

        step = geometry._sector_angular_width / 2.0 + phi2 - phi
        phi += min(step, 0.5)
        radius = geometry.radius(phi)

    return angles, radii, values, sector_areas, n_outside, n_fallback


@pytest.mark.parametrize('box_limits', [{}, {'_LARGE_BOX_PIXELS': 0},
                                        {'_CHUNK_PIXELS': 64}])
@pytest.mark.parametrize('integration_mode', ['mean', 'median'])
def test_area_integrator_reference(integration_mode, box_limits,
                                   monkeypatch):
    """
    Test the area integrators against a direct implementation that
    samples one sector at a time.

    The ellipses cross the image edges, and the image has masked and
    nonfinite pixels, so that some sectors are outside of the image and
    some sectors have too few valid pixels and are sampled with bilinear
    interpolation. The sector boxes are processed together, one at a
    time, or in many chunks.
    """
    for name, value in box_limits.items():
        monkeypatch.setattr(integrator, name, value)

    rng = np.random.default_rng(0)
    data = rng.normal(100.0, 10.0, (80, 90))
    data[30:36, 5:12] = np.nan
    mask = np.zeros(data.shape, dtype=bool)
    mask[42:50, 18:30] = True
    image = np.ma.MaskedArray(data, mask=mask)

    n_outside = 0
    n_fallback = 0
    for (x_center, y_center), sma in itertools.product(
            [(15.3, 40.6), (74.7, 66.2)], [4.0, 12.0, 21.0, 30.0]):
        sample = EllipseSample(image, sma, x_center=x_center,
                               y_center=y_center, ellipticity=0.3,
                               orientation=0.4 * u.rad, step=0.5,
                               integration_mode=integration_mode)
        geometry = copy.deepcopy(sample.geometry)
        sample.extract()
        (angles, radii, values, sector_areas, n_outside_,
         n_fallback_) = _reference_area_sample(image, geometry,
                                               integration_mode)
        n_outside += n_outside_
        n_fallback += n_fallback_

        assert_array_equal(sample.angles, angles)
        assert_array_equal(sample.radii, radii)
        assert_array_equal(sample.intensities, values)
        assert sample.n_total == len(sector_areas)
        assert sample.sector_area == np.mean(sector_areas)

    assert n_outside > 0
    assert n_fallback > 0


@pytest.mark.parametrize(('x_center', 'expected_n_values'),
                         [(40.0, 1), (5.0, 0)])
@pytest.mark.parametrize('integration_mode', ['mean', 'median'])
def test_area_integrator_integrate(integration_mode, x_center,
                                   expected_n_values):
    """
    Test that the area integrators sample a single sector like the
    first sector of the elliptical path.

    A sector outside of the image is not sampled, but its area is
    stored. The sector width depends on the previous sector of the
    geometry, so each integrator gets its own copy of the geometry.
    """
    data = make_test_image(nx=80, ny=80, seed=0)
    geometry = EllipseGeometry(x_center, 40.0, 20.0, 0.3, 0.4 * u.rad)
    radius = geometry.radius(2.5)
    angles = []
    radii = []
    intensities = []
    integrator = _INTEGRATORS[integration_mode](data, geometry, angles,
                                                radii, intensities)
    reference = _INTEGRATORS[integration_mode](data, copy.deepcopy(geometry),
                                               [], [], [])
    integrator.integrate(radius, 2.5)
    expected_angles, expected_radii, expected_values, sector_areas = (
        reference.integrate_sectors(radius, 2.5, 2.5))

    assert len(intensities) == expected_n_values
    assert_array_equal(angles, expected_angles)
    assert_array_equal(radii, expected_radii)
    assert_array_equal(intensities, expected_values)
    assert integrator.get_sector_area() == sector_areas[0]
    assert integrator.get_sector_area() == geometry.sector_area


def _sample_point(integration_mode, data, x, y):
    """
    Sample a single image point using the given integrator.
    """
    geometry = EllipseGeometry(x, y, 1.0, 0.0, 0.0 * u.rad)
    intensities = []
    integrator = _INTEGRATORS[integration_mode](data, geometry, [], [],
                                                intensities)
    integrator.integrate(0.0, 0.0)
    return intensities


@pytest.mark.parametrize(('x', 'y', 'expected'),
                         [(0.5, 0.5, [5.0]),
                          (0.0, 0.0, [0.0]),
                          (0.99, 0.99, [9.9]),
                          (-0.01, 0.5, []),
                          (-0.5, 0.5, []),
                          (-0.99, 0.5, []),
                          (0.5, -0.5, [])])
def test_bilinear_edges(x, y, expected):
    """
    Test that the bilinear integrator skips points that lie before
    the first pixel center instead of extrapolating to them.
    """
    data = np.array([[0.0, 10.0], [0.0, 10.0]])
    assert_allclose(_sample_point('bilinear', data, x, y), expected)


@pytest.mark.parametrize(('x', 'y', 'expected'),
                         [(0.0, 1.0, [0.0]),
                          (0.3, 1.0, [0.0]),
                          (0.7, 1.0, [10.0]),
                          (1.7, 1.0, [20.0]),
                          (2.7, 1.0, [30.0]),
                          (3.3, 1.0, [30.0]),
                          (-0.3, 1.0, [0.0]),
                          (-0.7, 1.0, []),
                          (3.7, 1.0, []),
                          (1.0, -0.7, []),
                          (1.0, 3.7, [])])
def test_nearest_neighbor_pixel(x, y, expected):
    """
    Test that the nearest-neighbor integrator samples the pixel whose
    center is nearest to the sample point.

    Pixel centers are at integer coordinates.
    """
    data = np.tile(np.arange(4.0) * 10.0, (4, 1))
    assert_allclose(_sample_point('nearest_neighbor', data, x, y), expected)


@pytest.mark.parametrize('integration_mode', ['nearest_neighbor', 'bilinear'])
def test_fit_center(integration_mode):
    """
    Test that the fitted center of a symmetric source is not offset.
    """
    yy, xx = np.mgrid[0:101, 0:101]
    data = Gaussian2D(100.0, 50.0, 50.0, 12.0, 8.0, theta=0.5)(xx, yy)
    geometry = EllipseGeometry(50.0, 50.0, 10.0, 0.3, 0.5 * u.rad)
    ellipse = Ellipse(data, geometry=geometry)
    isolist = ellipse.fit_image(integration_mode=integration_mode,
                                sma_start=10.0, max_sma=25.0)
    assert_allclose(np.median(isolist.x_center), 50.0, atol=0.05)
    assert_allclose(np.median(isolist.y_center), 50.0, atol=0.05)


@pytest.mark.parametrize('integration_mode', ['mean', 'median'])
def test_area_integrator_full_sectors(integration_mode):
    """
    Test that the area integrators sample whole sectors, including a
    sector that extends past a polar angle of 2 pi.

    The image values are the polar angles of the pixels, so each sector
    value is close to the polar angle of the sector.
    """
    yy, xx = np.mgrid[0:121, 0:121]
    data = np.arctan2(yy - 60.0, xx - 60.0)
    sample = EllipseSample(data, 40.0, x_center=60.0, y_center=60.0,
                           ellipticity=0.2, integration_mode=integration_mode)
    angles, _, values = sample.extract()
    angles = np.angle(np.exp(1j * angles))  # wrap to (-pi, pi]

    # Exclude the sectors at the discontinuity of the image values.
    good = np.abs(angles) < 3.0
    assert np.any(angles[good] < 0.0)
    assert_allclose(values[good], angles[good], atol=0.012)


def test_getattr_unknown_name():
    """
    Test that an unknown name raises an AttributeError from the package
    and the integrator module, which define ``__getattr__``.
    """
    for module in (photutils.isophote, integrator):
        assert not hasattr(module, 'NOT_A_NAME')
        with pytest.raises(AttributeError, match='NOT_A_NAME'):
            module.NOT_A_NAME  # noqa: B018


def test_wildcard_import():
    """
    Test that a wildcard import of the package imports the public API,
    but not the deprecated integrator constants.
    """
    namespace = {}
    exec(  # noqa: S102
        'from photutils.isophote import *', namespace)  # nosec B102
    assert 'Ellipse' in namespace
    assert 'BILINEAR' not in namespace
