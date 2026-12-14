# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the model module.
"""

import copy
import warnings
from concurrent.futures import ThreadPoolExecutor

import astropy.units as u
import numpy as np
import pytest
from astropy.io import fits
from astropy.modeling.models import Gaussian2D
from astropy.stats import SigmaClip
from astropy.utils.data import get_pkg_data_filename
from astropy.utils.exceptions import AstropyUserWarning
from numpy.testing import assert_allclose, assert_array_equal

from photutils.isophote._ellipse_model import build_ellipse_model_c
from photutils.isophote.ellipse import Ellipse
from photutils.isophote.geometry import EllipseGeometry
from photutils.isophote.isophote import IsophoteList
from photutils.isophote.tests.helpers import make_test_image


@pytest.fixture(name='isolist_shared', scope='module')
def fixture_isolist_shared(galaxy_image):
    """
    Return the isophotes fitted to the default simulated galaxy up to a
    semimajor axis length of 40 pixels.

    The list is shared by all tests, so tests must use the ``isolist``
    fixture instead.
    """
    return Ellipse(galaxy_image).fit_image(max_sma=40.0)


@pytest.fixture(name='isolist')
def fixture_isolist(isolist_shared):
    """
    Return a copy of the isophotes fitted to the default simulated
    galaxy up to a semimajor axis length of 40 pixels.
    """
    return copy.deepcopy(isolist_shared)


@pytest.fixture(name='simulated_isolist', scope='module')
def fixture_simulated_isolist():
    """
    Fit isophotes to a simulated galaxy image.

    The fit does not depend on the model-building parameters, so it is
    performed only once and shared across tests.
    """
    data = make_test_image(nx=200, ny=200, i0=10.0, sma=5.0, eps=0.5,
                           pa=np.pi / 3.0, noise=0.05, seed=0)

    geometry = EllipseGeometry(100.0, 100.0, 5.0, 0.5, (np.pi / 3.0) * u.rad)
    ellipse = Ellipse(data, geometry=geometry)

    # Catch warnings that may arise from empty slices. This started
    # to happen on windows with scipy 1.15.0.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        isophote_list = ellipse.fit_image()

    return data, isophote_list


def _model_arrays(n):
    """
    Return the semimajor axis lengths, intensities, ellipticities,
    position angles, and center coordinates of ``n`` concentric
    isophotes for ``build_ellipse_model_c``.
    """
    sma = np.linspace(0.5, 20.0, n)
    return [sma, *(np.full(n, value) for value in (1.0, 0.3, 0.5, 50.0, 50.0))]


class TestMakeModelImage:
    """
    Test the model images made by ``IsophoteList.make_model_image``.
    """

    @pytest.mark.parametrize('sma_interval', [0.05, 0.1])
    def test_simulated_data(self, simulated_isolist, sma_interval):
        data, isophote_list = simulated_isolist
        model = isophote_list.make_model_image(
            data.shape, fill_value=np.mean(data[0:50, 0:50]),
            sma_interval=sma_interval)

        assert data.shape == model.shape

        residual = data - model
        assert np.abs(np.mean(residual)) <= 0.01
        assert np.abs(np.median(residual)) <= 0.01

    def test_integration(self):
        """
        Test that model integration does not stop as soon as the angle reaches
        the edge of the image.
        """
        data = make_test_image(nx=80, ny=110, i0=100.0, sma=60.0, eps=0.5,
                               pa=np.pi / 3.0, noise=0.05, seed=0)
        geometry = EllipseGeometry(40, 55, 5.0, 0.5, (np.pi / 3.0) * u.rad)
        ellipse = Ellipse(data, geometry=geometry)
        isophote_list = ellipse.fit_image()
        model = isophote_list.make_model_image(
            data.shape, fill_value=np.nanmean(data[105:, :5]),
            sma_interval=0.05)
        assert np.nanmean(np.abs(model[100:, 60:] - data[100:, 60:])) < 2

    def test_minimum_radius(self):
        # This test requires a "defective" image that drives the
        # model building algorithm into a corner, where it fails.
        # With the algorithm fixed, it bypasses the failure and
        # succeeds in building the model image.
        filepath = get_pkg_data_filename('data/minimum_radius_test.fits')
        with fits.open(filepath) as hdu:
            data = hdu[0].data
            geometry = EllipseGeometry(50.0, 45, 530.0, 0.1,
                                       np.deg2rad(10.0) * u.rad)
            geometry.find_center(data)
            ellipse = Ellipse(data, geometry=geometry)

            # Sigma clipping of samples with no valid data points does not
            # emit numpy RuntimeWarnings.
            isophote_list = ellipse.fit_image(sma_start=40, min_sma=0,
                                              max_sma=350.0, step=0.4,
                                              sigma_clip=SigmaClip(maxiters=3))

            model = isophote_list.make_model_image(
                data.shape, fill_value=np.mean(data[0:50, 0:50]))

            # It's enough that the algorithm reached this point. The
            # actual accuracy of the modelling is being tested elsewhere.
            assert data.shape == model.shape

    def test_inputs(self, galaxy_image, isolist):
        match = 'isolist must not be empty'
        with pytest.raises(ValueError, match=match):
            IsophoteList([]).make_model_image((10, 10))

        match = 'isolist must contain at least 4 isophotes'
        with pytest.raises(ValueError, match=match):
            isolist[-3:].make_model_image(galaxy_image.shape)
        model = isolist[-4:].make_model_image(galaxy_image.shape)
        assert np.all(np.isfinite(model))
        assert np.max(model) > 0

        match = 'must be sorted by strictly increasing semimajor axis'
        with pytest.raises(ValueError, match=match):
            isolist[::-1].make_model_image(galaxy_image.shape)
        with pytest.raises(ValueError, match=match):
            (isolist + isolist[-1:]).make_model_image(galaxy_image.shape)

    @pytest.mark.parametrize('sma_interval', [0, -0.1, np.nan, np.inf])
    def test_invalid_sma_interval(self, galaxy_image, isolist, sma_interval):
        match = 'sma_interval must be a finite positive number'
        with pytest.raises(ValueError, match=match):
            isolist.make_model_image(galaxy_image.shape,
                                     sma_interval=sma_interval)

    def test_keyword_only(self, galaxy_image, isolist):
        with pytest.raises(TypeError):
            isolist.make_model_image(galaxy_image.shape, 1.0)

    def test_central_pixel(self):
        """
        Test that the model pixel nearest to the center has the intensity of
        the central pixel isophote (sma=0), as in the STSDAS bmodel task.
        """
        data = make_test_image(noise=1.0, seed=0)
        geometry = EllipseGeometry(256.4, 255.7, 20.0, 0.2, 0.0 * u.deg)
        isolist = Ellipse(data, geometry=geometry).fit_image(max_sma=40.0)
        central = isolist[0]
        assert central.sma == 0
        model = isolist.make_model_image(data.shape)
        yc = int(np.floor(central.y_center + 0.5))
        xc = int(np.floor(central.x_center + 0.5))
        assert model[yc, xc] == central.intensity

        # Without the central pixel isophote, the model is interpolated.
        model = isolist[1:].make_model_image(data.shape)
        assert model[yc, xc] != central.intensity

    def test_central_pixel_outside(self, isolist):
        """
        Test a model image whose shape does not contain the center of the
        central pixel isophote.
        """
        assert isolist[0].sma == 0
        model = isolist.make_model_image((100, 100), fill_value=-1.0)
        assert np.all(model == -1.0)

    def test_nonfinite_central_pixel(self):
        """
        Test that isophotes with a nonfinite intensity, such as the central
        pixel of a galaxy with a masked center, are ignored.
        """
        data = make_test_image(nx=200, ny=200, seed=0)
        isolist = Ellipse(data).fit_image(max_sma=30.0)
        expected = isolist.make_model_image(data.shape)

        mask = np.zeros(data.shape, dtype=bool)
        mask[100, 100] = True
        ellipse = Ellipse(np.ma.masked_array(data, mask=mask))
        match = 'Too small sample to warrant a fit'
        with pytest.warns(AstropyUserWarning, match=match):
            isolist = ellipse.fit_image(max_sma=30.0)
        assert isolist[0].sma == 0
        assert np.isnan(isolist[0].intensity)

        model = isolist.make_model_image(data.shape)
        yy, xx = np.mgrid[0:data.shape[0], 0:data.shape[1]]
        radius = np.hypot(xx - 100, yy - 100)
        annulus = (radius > 3) & (radius < 20)
        assert np.all(np.isfinite(model))
        assert_allclose(model[annulus], expected[annulus], rtol=0.01)

        match = 'at least 4 isophotes with a finite intensity'
        with pytest.raises(ValueError, match=match):
            isolist[:4].make_model_image(data.shape)

    def test_outer_isophote(self, galaxy_image, isolist):
        """
        Test that the model extends to the outermost isophote.
        """
        model = isolist.make_model_image(galaxy_image.shape, fill_value=np.nan,
                                         sma_interval=10.0)

        # The fitted isophotes have position angles near 0 or pi, so the
        # major axis is along the x axis.
        sma = isolist[-1].sma
        assert np.isfinite(model[256, 256 + int(sma)])
        assert np.isfinite(model[256, 256 - int(sma)])

    def test_pa_wrap(self):
        """
        Test the model for a galaxy whose position angle is near 0.

        The fitted position angles of neighboring isophotes then jump
        between values near 0 and near pi. The interpolated position angle
        must not sweep through the angles in between.
        """
        data = make_test_image(seed=0)
        isolist = Ellipse(data).fit_image(max_sma=60.0)
        pa = isolist.orientation[isolist.sma > 0].to_value(u.rad)
        assert np.any(pa < 0.1)
        assert np.any(pa > np.pi - 0.1)

        model = isolist.make_model_image(data.shape)
        yy, xx = np.mgrid[0:data.shape[0], 0:data.shape[1]]
        radius = np.hypot(xx - 256, yy - 256)
        annulus = (radius >= 10) & (radius < 30)
        residual = np.abs(model - data)[annulus] / data[annulus]
        assert np.max(residual) < 0.01

    def test_fill(self):
        """
        Test that only the pixels with no contribution from any isophote
        are set to the fill value.
        """
        data = make_test_image(nx=200, ny=200, seed=0)
        isolist = Ellipse(data).fit_image(max_sma=30.0)

        # Model pixels with a zero intensity must not be filled.
        for isophote in isolist:
            isophote.intensity = 0.0
        model = isolist.make_model_image(data.shape, fill_value=np.nan)
        assert model[100, 100] == 0.0
        assert np.isnan(model[0, 0])
        assert np.all(model[np.isfinite(model)] == 0.0)


class TestModelHarmonics:
    """
    Test the upper harmonics in the model images.
    """

    def test_harmonics(self):
        """
        Test that high harmonics are included in make_model_image.
        """
        x_center = y_center = 50
        xsig = 10
        ysig = 5
        eps = ysig / xsig
        theta = np.deg2rad(41)
        m = Gaussian2D(100, x_center, y_center, xsig, ysig, theta)
        yy, xx = np.mgrid[:101, :101]
        data = m(xx, yy)
        yy -= y_center
        xx -= x_center
        dt = np.arctan2(yy, xx) - np.deg2rad(10)
        harm = (0.1 * np.sin(3 * dt)
                + 0.1 * np.cos(3 * dt)
                + 0.6 * np.sin(4 * dt)
                - 0.5 * np.cos(4 * dt))
        harm -= np.min(harm)
        data += 5 * harm

        geometry = EllipseGeometry(x_center=x_center, y_center=y_center,
                                   sma=30, ellipticity=eps,
                                   orientation=theta * u.rad)
        ellipse = Ellipse(data, geometry=geometry)
        isolist = ellipse.fit_image(fix_center=True, fix_ellipticity=True)

        model_image = isolist.make_model_image(data.shape, high_harmonics=True)
        residual = data - model_image

        # The orientation of the innermost isophotes, within about 2 pixels
        # of the center, is poorly defined and depends on rounding, so the
        # central pixels are excluded.
        mask = (model_image > 0) & (np.hypot(xx, yy) > 3)
        assert np.std(residual[mask]) < 0.4

    def test_gradient_sign(self):
        """
        Test that the model harmonics do not depend on the sign of the
        local gradient.

        The isophote harmonics are normalized by the absolute value of the
        gradient, so the model must scale them back with the absolute value
        too.
        """
        data = make_test_image(nx=200, ny=200, seed=0)
        isolist = Ellipse(data).fit_image(max_sma=40.0)
        model = isolist.make_model_image(data.shape, high_harmonics=True)

        for isophote in isolist:
            isophote.gradient = -isophote.gradient
        model_flipped = isolist.make_model_image(data.shape,
                                                 high_harmonics=True)
        assert_allclose(model_flipped, model)

    def test_missing_harmonics(self):
        """
        Test that harmonics that could not be computed are treated as zero
        instead of making the model nonfinite.
        """
        data = make_test_image(nx=200, ny=200, seed=0)
        isolist = Ellipse(data).fit_image(max_sma=40.0)
        isolist[10].a3 = None
        isolist[10].b4 = np.nan
        model = isolist.make_model_image(data.shape, high_harmonics=True)
        assert np.all(np.isfinite(model))

        isolist[10].a3 = 0.0
        isolist[10].b4 = 0.0
        model_zero = isolist.make_model_image(data.shape, high_harmonics=True)
        assert_allclose(model, model_zero)

    def test_nan_gradient(self, galaxy_image, isolist):
        """
        Test that the gradient is not needed without high harmonics.
        """
        expected = isolist.make_model_image(galaxy_image.shape)
        for isophote in isolist:
            isophote.gradient = np.nan
        model = isolist.make_model_image(galaxy_image.shape)
        assert_array_equal(model, expected)

        match = "'gradient'"
        with pytest.raises(ValueError, match=match):
            isolist.make_model_image(galaxy_image.shape, high_harmonics=True)

    def test_table_list_needs_gradient(self, galaxy_image, isolist):
        """
        Test that the high harmonics require the gradients, which a table
        without a gradient column does not have.
        """
        names = ['sma', 'x_center', 'y_center', 'ellipticity', 'orientation',
                 'intensity', 'a3', 'b3', 'a4', 'b4']
        loaded = IsophoteList.from_table(isolist.to_table(columns=names))
        assert_allclose(loaded.make_model_image(galaxy_image.shape),
                        isolist.make_model_image(galaxy_image.shape),
                        rtol=1e-10)
        match = "'gradient'"
        with pytest.raises(ValueError, match=match):
            loaded.make_model_image(galaxy_image.shape, high_harmonics=True)


class TestBuildEllipseModelC:
    """
    Test the Cython kernel that builds the model image.
    """

    def test_threadsafe(self):
        """
        Test that build_ellipse_model_c is thread-safe by running it in
        multiple threads and checking that the results are consistent.
        """
        sma, intens, eps, pa, x_center, y_center = _model_arrays(64)

        def fn():
            return build_ellipse_model_c(100, 100, sma, intens, eps, pa,
                                         x_center, y_center)

        expected = fn()
        n_threads = 8
        n_calls_per_thread = 4

        with ThreadPoolExecutor(max_workers=n_threads) as executor:
            futures = [executor.submit(fn)
                       for _ in range(n_threads * n_calls_per_thread)]
            for future in futures:
                result = future.result()
                assert_array_equal(result[0], expected[0])
                assert_array_equal(result[1], expected[1])

    @pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf, 1.0e30])
    def test_invalid_center(self, value):
        """
        Test that build_ellipse_model_c skips an isophote whose center
        coordinates are nonfinite or too large to be pixel indices.
        """
        sma, intens, eps, pa, x_center, y_center = _model_arrays(16)

        # The reference isophote lies outside of the image.
        x_center[8] = -1000.0
        expected = build_ellipse_model_c(100, 100, sma, intens, eps, pa,
                                         x_center, y_center)

        x_center[8] = value
        result = build_ellipse_model_c(100, 100, sma, intens, eps, pa,
                                       x_center, y_center)
        assert_array_equal(result[0], expected[0])
        assert_array_equal(result[1], expected[1])

        result = build_ellipse_model_c(100, 100, sma, intens, eps, pa,
                                       y_center, x_center)
        assert np.all(np.isfinite(result[0]))
        assert np.all(np.isfinite(result[1]))

    def test_readonly_arrays(self):
        """
        Test that read-only (nonwritable) input arrays are accepted by
        build_ellipse_model_c and give results identical to writable
        arrays.
        """
        arrays = _model_arrays(16)
        expected = build_ellipse_model_c(100, 100, *arrays)

        arrays_ro = []
        for arr in arrays:
            arr_ro = arr.copy()
            arr_ro.setflags(write=False)
            arrays_ro.append(arr_ro)
        result = build_ellipse_model_c(100, 100, *arrays_ro)

        assert_array_equal(result[0], expected[0])
        assert_array_equal(result[1], expected[1])

    def test_noncontiguous_arrays(self):
        """
        Test that noncontiguous (strided) input arrays are accepted by
        build_ellipse_model_c and give results identical to contiguous
        arrays.

        The input arguments are declared as noncontiguous ``double[:]``
        typed memoryviews. This test guards against a regression if they
        were ever changed to C-contiguous ``double[::1]`` memoryviews, which
        would reject strided arrays.
        """
        arrays = _model_arrays(16)
        expected = build_ellipse_model_c(100, 100, *arrays)

        # Build strided (noncontiguous) views by interleaving and slicing.
        arrays_strided = []
        for arr in arrays:
            strided = np.repeat(arr, 2)[::2]
            assert not strided.flags['C_CONTIGUOUS']
            arrays_strided.append(strided)
        result = build_ellipse_model_c(100, 100, *arrays_strided)

        assert_array_equal(result[0], expected[0])
        assert_array_equal(result[1], expected[1])

    @pytest.mark.parametrize('index', range(5))
    def test_length_mismatch(self, index):
        """
        Test that a ValueError is raised if any of the main input arrays
        does not have the same length as finely_spaced_sma.
        """
        n = 16
        sma, *arrays = _model_arrays(n)
        arrays[index] = arrays[index][:-1]
        match = 'All input arrays must be same length'
        with pytest.raises(ValueError, match=match):
            build_ellipse_model_c(100, 100, sma, *arrays)

    @pytest.mark.parametrize('index', range(4))
    def test_harmonic_length_mismatch(self, index):
        """
        Test that a ValueError is raised if any of the harmonic arrays
        does not have the same length as finely_spaced_sma.
        """
        n = 16
        sma, *arrays = _model_arrays(n)
        names = ('a3_array', 'b3_array', 'a4_array', 'b4_array')
        harmonics = {name: np.full(n, 0.01) for name in names}
        harmonics[names[index]] = harmonics[names[index]][:-1]
        match = 'All input arrays must be same length'
        with pytest.raises(ValueError, match=match):
            build_ellipse_model_c(100, 100, sma, *arrays, **harmonics)

    def test_partial_harmonics(self):
        """
        Test that a ValueError is raised if only some of the harmonic
        arrays are input.
        """
        n = 16
        sma, *arrays = _model_arrays(n)
        match = 'Must supply all harmonic arrays if any is not None'
        with pytest.raises(ValueError, match=match):
            build_ellipse_model_c(100, 100, sma, *arrays,
                                  a3_array=np.full(n, 0.01))
