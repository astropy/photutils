# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the isophote module.
"""

import copy
import pickle  # nosec B403
import warnings

import astropy.units as u
import numpy as np
import pytest
from astropy.table import MaskedColumn, QTable, Table
from astropy.utils.masked import Masked
from numpy.testing import assert_allclose, assert_array_equal, assert_equal

from photutils.aperture import EllipticalAperture
from photutils.isophote import isophote as isophote_module
from photutils.isophote.ellipse import Ellipse, _central_isophote
from photutils.isophote.fitter import _EllipseFitter
from photutils.isophote.geometry import EllipseGeometry
from photutils.isophote.isophote import (_ISOPHOTE_PROPERTIES, Isophote,
                                         IsophoteList, _make_property)
from photutils.isophote.sample import EllipseSample
from photutils.isophote.tests.helpers import (DEFAULT_FIX, make_geometry_table,
                                              make_test_image)


def _build_isophote_list(data, sma0, *, n_isophotes=5):
    """
    Build a list of isophotes sampled without fitting, with semimajor
    axis lengths increasing by 1 pixel from ``sma0``.
    """
    isophotes = []
    for k in range(n_isophotes):
        sample = EllipseSample(data, float(k + sma0))
        sample._update(fixed_parameters=DEFAULT_FIX)
        isophotes.append(Isophote(sample, k, valid=True, stop_code=0))
    return IsophoteList(isophotes)


@pytest.fixture(scope='class')
def isophote_lists(request, galaxy_image):
    """
    Build the shared isophote lists on the test class.
    """
    cls = request.cls
    cls.data = galaxy_image
    cls.slen = 5
    cls.isolist_sma10 = _build_isophote_list(galaxy_image, 10.0)
    cls.isolist_sma100 = _build_isophote_list(galaxy_image, 100.0)
    cls.isolist_sma200 = _build_isophote_list(galaxy_image, 200.0)

    # A small fitted image
    data = make_test_image(nx=55, ny=55, x_center=27, y_center=27, sma=10.0,
                           seed=1)
    geometry = EllipseGeometry(27, 27, 5, 0.2, 0 * u.rad)
    cls.small_isolist = Ellipse(data, geometry=geometry).fit_image(
        max_sma=27)


class TestIsophote:
    """
    Test the values of single isophotes.
    """

    def test_fitted_values(self):
        # Low noise image, fitted perfectly by sample
        data = make_test_image(noise=1.0e-10, seed=0)
        sample = EllipseSample(data, 40)
        fitter = _EllipseFitter(sample)
        iso = fitter.fit(maxiters=400)

        assert iso.valid
        assert iso.stop_code in (0, 2)

        # Fitted values
        assert_allclose(iso.intensity, 200.0, atol=1.0)
        assert_allclose(iso.intensity_err, 0.00123, atol=0.00005)
        assert_allclose(iso.pixel_stddev, 0.025, atol=0.005)
        assert_allclose(abs(iso.gradient), 4.225, atol=0.025)

        # Integrals
        assert_allclose(iso.total_flux_ellipse, 1.835e6, atol=0.015e6)
        assert_allclose(iso.total_flux_circle, 2.0235e6, atol=0.0015e6)

        # Deviations from perfect ellipticity. The amplitudes are NaN
        # if the upper harmonic fit failed.
        assert np.isnan(iso.a3) or abs(iso.a3) <= 0.01
        assert np.isnan(iso.b3) or abs(iso.b3) <= 0.01
        assert np.isnan(iso.a4) or abs(iso.a4) <= 0.01
        assert np.isnan(iso.b4) or abs(iso.b4) <= 0.01

    @pytest.mark.parametrize('sma', [-1.0, np.nan])
    def test_invalid_sma(self, sma, galaxy_image):
        """
        Test that an isophote cannot be created from a sample with a
        negative or NaN semimajor axis length.

        The geometry and the sample reject such a length, so it is set on
        the geometry attribute after they are created.
        """
        sample = EllipseSample(galaxy_image, 10.0)
        sample.geometry.sma = sma
        match = 'sma of the sample must be nonnegative'
        with pytest.raises(ValueError, match=match):
            Isophote(sample, 0, valid=False, stop_code=3)

    def test_fix_geometry(self, galaxy_image):
        """
        Test that a sample re-extracted after ``_fix_geometry`` lies on the
        new ellipse.
        """
        geometry1 = EllipseGeometry(256.0, 256.0, 20.0, 0.1, 0.0 * u.rad)
        geometry2 = EllipseGeometry(257.0, 255.0, 20.0, 0.5, 1.0 * u.rad)
        sample1 = EllipseSample(galaxy_image, 20.0, geometry=geometry1)
        sample2 = EllipseSample(galaxy_image, 20.0, geometry=geometry2)
        sample1._update(fixed_parameters=DEFAULT_FIX)
        sample2._update(fixed_parameters=DEFAULT_FIX)
        iso1 = Isophote(sample1, 0, valid=True, stop_code=0)
        iso2 = Isophote(sample2, 0, valid=True, stop_code=0)

        iso1._fix_geometry(iso2)
        sample1._values = None
        sample1._update(fixed_parameters=DEFAULT_FIX)

        angles, radii = sample1.angles, sample1.radii
        assert_allclose(radii, geometry2.radius(angles))
        assert_allclose(sample1.intensities, sample2.intensities)
        assert_allclose(sample1.intensity, sample2.intensity)

    def test_small_flux_box(self, galaxy_image):
        """
        Test the fluxes of an isophote whose enclosing box at the image
        corner is too small to integrate.
        """
        sample = EllipseSample(galaxy_image, 0.2, x_center=0.0, y_center=0.0)
        sample._update(fixed_parameters=DEFAULT_FIX)
        isophote = Isophote(sample, 0, valid=True, stop_code=0)
        assert sample.n_valid > 0
        assert isophote.total_flux_ellipse == 0.0
        assert isophote.total_flux_circle == 0.0
        assert isophote.n_pixels_ellipse == 0
        assert isophote.n_pixels_circle == 0

    def test_fluxes_integer_center(self):
        """
        Test that an integer ellipse center gives the same fluxes as the
        equivalent float center.
        """
        data = np.ones((51, 51))
        npix = []
        for x_center in (25, 25.0):
            geometry = EllipseGeometry(x_center, x_center, 10.0, 0.3,
                                       0.5 * u.rad)
            sample = EllipseSample(data, 10.0, geometry=geometry)
            sample.update()
            isophote = Isophote(sample, 1, valid=True, stop_code=0)
            npix.append((isophote.n_pixels_circle, isophote.n_pixels_ellipse))
        assert npix[0] == npix[1]
        assert_allclose(npix[1][0], np.pi * 10.0**2, rtol=0.02)

    @pytest.mark.parametrize('orientation', [0.0, 30.0, 90.0])
    def test_fluxes_round_ellipse(self, orientation):
        """
        Test that a round ellipse has the same fluxes as the circle for
        any orientation.
        """
        data = make_test_image(seed=1)
        for sma in np.arange(5.0, 100.0, 2.5):
            sample = EllipseSample(data, sma, x_center=256.0, y_center=256.0,
                                   ellipticity=0.0,
                                   orientation=orientation * u.deg)
            sample.update()
            isophote = Isophote(sample, 1, valid=True, stop_code=0)
            assert isophote.n_pixels_ellipse == isophote.n_pixels_circle
            assert (isophote.total_flux_ellipse
                    == isophote.total_flux_circle)

    @pytest.mark.parametrize('orientation', [0.0, 90.0, 180.0, 270.0])
    @pytest.mark.parametrize('sma', [5.0, 8.0])
    def test_fluxes_boundary_pixels(self, sma, orientation):
        """
        Test that the pixels exactly on the ellipse are inside it for
        any orientation.

        The semiminor axis is half the semimajor axis and the center is
        at a pixel, so several pixels are exactly on the ellipse.
        """
        data = make_test_image(seed=1)
        sample = EllipseSample(data, sma, x_center=256.0, y_center=256.0,
                               ellipticity=0.5,
                               orientation=orientation * u.deg)
        sample.update()
        isophote = Isophote(sample, 1, valid=True, stop_code=0)

        # The ellipse equation in integer arithmetic.
        y, x = np.mgrid[0:data.shape[0], 0:data.shape[1]]
        dx = x - 256
        dy = y - 256
        if orientation in (0.0, 180.0):
            in_ellipse = dx**2 + 4 * dy**2 <= sma**2
        else:
            in_ellipse = 4 * dx**2 + dy**2 <= sma**2

        assert isophote.n_pixels_ellipse == np.count_nonzero(in_ellipse)
        assert_allclose(isophote.total_flux_ellipse, data[in_ellipse].sum())

    def test_fluxes_no_valid_pixels(self):
        """
        Test that the fluxes are zero if the ellipse and the circle
        contain no valid pixels.
        """
        y, x = np.mgrid[0:61, 0:61]
        mask = np.hypot(x - 30, y - 30) <= 10.2
        image = np.ma.MaskedArray(np.ones(mask.shape), mask=mask)
        sample = EllipseSample(image, 10.0, x_center=30.0, y_center=30.0,
                               ellipticity=0.0, step=1.0,
                               integration_mode='mean')
        sample.update()
        isophote = Isophote(sample, 1, valid=True, stop_code=0)
        assert sample.n_valid > 0
        for name in ('total_flux_ellipse', 'total_flux_circle',
                     'n_pixels_ellipse', 'n_pixels_circle'):
            value = getattr(isophote, name)
            assert value is not np.ma.masked
            assert value == 0

    @pytest.mark.parametrize('block_pixels', [None, 100, 1])
    def test_fluxes_masked_nonfinite(self, block_pixels, monkeypatch):
        """
        Test the fluxes inside the ellipse and the circle against a
        direct sum over the pixels, excluding masked and nonfinite
        pixels.

        The pixels are summed in one block of rows, in several blocks,
        or one row at a time.
        """
        if block_pixels is not None:
            monkeypatch.setattr(isophote_module, '_FLUX_BLOCK_PIXELS',
                                block_pixels)
        rng = np.random.default_rng(0)
        data = rng.uniform(1.0, 2.0, (61, 71))
        data[30, 35] = np.nan
        data[25, 40] = np.inf
        mask = np.zeros(data.shape, dtype=bool)
        mask[33:36, 28:31] = True
        image = np.ma.MaskedArray(data, mask=mask)

        x_center = 35.3
        y_center = 29.6
        sma = 15.0
        ellipticity = 0.4
        orientation = 0.7
        geometry = EllipseGeometry(x_center, y_center, sma, ellipticity,
                                   orientation * u.rad)
        sample = EllipseSample(image, sma, geometry=geometry)
        sample.update()
        isophote = Isophote(sample, 1, valid=True, stop_code=0)

        y, x = np.mgrid[0:data.shape[0], 0:data.shape[1]]
        dx = x - x_center
        dy = y - y_center
        xr = dx * np.cos(orientation) + dy * np.sin(orientation)
        yr = -dx * np.sin(orientation) + dy * np.cos(orientation)
        smb = sma * (1.0 - ellipticity)
        good = np.isfinite(data) & ~mask
        in_circle = (dx**2 + dy**2 <= sma**2) & good
        ellipse = (xr / sma)**2 + (yr / smb)**2 <= 1.0
        in_ellipse = ellipse & good

        # The masked and nonfinite pixels are inside the ellipse.
        assert np.count_nonzero(ellipse & ~good) == 11

        assert isophote.n_pixels_circle == np.count_nonzero(in_circle)
        assert isophote.n_pixels_ellipse == np.count_nonzero(in_ellipse)
        assert_allclose(isophote.total_flux_circle, data[in_circle].sum())
        assert_allclose(isophote.total_flux_ellipse, data[in_ellipse].sum())

    def test_central_pixel_isophote(self, galaxy_isolist):
        iso = galaxy_isolist[0]
        assert type(iso) is Isophote
        assert iso.sma == 0.0
        assert iso.geometry is iso.sample.geometry
        assert iso.ellipticity == 0.0
        assert iso.orientation == 0.0 * u.deg
        assert iso.geometry.ellipticity == 0.0
        assert iso.geometry.orientation == 0.0 * u.deg
        assert iso.gradient == 0.0
        assert iso.a3 == 0.0

        # The errors are not defined for a single pixel.
        for name in ('intensity_err', 'x_center_err', 'y_center_err',
                     'ellipticity_err', 'orientation_err', 'a3_err', 'b3_err',
                     'a4_err', 'b4_err'):
            assert np.isnan(getattr(iso, name))

    def test_repr(self, galaxy_image):
        """
        Test the repr of an Isophote and the repr and str of an
        IsophoteList.
        """
        geometry = EllipseGeometry(256.0, 256.0, 20.0, 0.2, 0.0 * u.deg)
        isolist = Ellipse(galaxy_image, geometry=geometry).fit_image(
            max_sma=30.0)

        # The floats are rounded to 6 significant digits.
        iso = isolist[3]
        expected = (f'<Isophote(sma={iso.sma:.6g}, '
                    f'intensity={iso.intensity:.6g}, '
                    f'ellipticity={iso.ellipticity:.6g}, '
                    f'orientation={iso.orientation.value:.6g} deg, '
                    f'x_center={iso.x_center:.6g}, '
                    f'y_center={iso.y_center:.6g}, '
                    f'stop_code={iso.stop_code})>')
        assert repr(iso) == expected
        assert str(iso) == str(iso.to_table())

        expected = (f'<IsophoteList(n_isophotes={len(isolist)}, min_sma=0.0, '
                    f'max_sma={isolist.sma[-1]:.6g})>')
        assert repr(isolist) == expected
        assert str(isolist) == str(isolist.to_table())

        assert repr(IsophoteList([])) == '<IsophoteList(n_isophotes=0)>'

    def test_step_attributes(self, galaxy_image):
        """
        Test the read-only step and linear_growth attributes, which are
        the sampling settings used for each isophote.
        """
        geometry = EllipseGeometry(256.0, 256.0, 20.0, 0.2, 0.0 * u.deg)
        ellipse = Ellipse(galaxy_image, geometry=geometry)
        isolist = ellipse.fit_image(max_sma=30.0, step=0.2)
        assert all(iso.step == 0.2 for iso in isolist)
        assert not any(iso.linear_growth for iso in isolist)

        isophote = ellipse.fit_isophote(20.0, step=5.0, linear_growth=True)
        assert isophote.step == 5.0
        assert isophote.linear_growth is True

        isolist = ellipse.measure_isophotes([isophote, geometry])
        assert [iso.step for iso in isolist] == [5.0, 0.1]
        assert [iso.linear_growth for iso in isolist] == [True, False]

        for name in ('step', 'linear_growth'):
            with pytest.raises(AttributeError):
                setattr(isophote, name, 1.0)

    def test_copy_and_pickle_no_warnings(self, galaxy_isolist):
        tbl = galaxy_isolist.to_table(columns=galaxy_isolist.properties)
        table_isolist = IsophoteList.from_table(tbl)
        for iso in (galaxy_isolist[5], table_isolist[5]):
            with warnings.catch_warnings():
                warnings.simplefilter('error')
                clones = (copy.copy(iso), copy.deepcopy(iso),
                          pickle.loads(  # noqa: S301
                              pickle.dumps(iso)))  # nosec B301
            for clone in clones:
                assert clone.intensity == iso.intensity
                assert clone.n_data == iso.n_data
                assert_equal(clone.orientation_err, iso.orientation_err)

    def test_equality_with_non_isophote(self, galaxy_isolist):
        """
        Test that an isophote is not equal to an object that is not an
        isophote, without warnings.
        """
        iso = galaxy_isolist[3]
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            assert (iso == None) is False  # noqa: E711
            assert (iso != 'a') is True
            assert iso != 1.0


class TestIsophoteErrors:
    """
    Test the errors and standard deviations of the isophote values.
    """

    def test_round_orientation_err(self):
        """
        Test that the orientation error of a round isophote is zero.
        """
        data = make_test_image(eps=0.0, seed=0)
        sample = EllipseSample(data, 20.0, ellipticity=0.0)
        sample._update(fixed_parameters=DEFAULT_FIX)
        isophote = Isophote(sample, 0, valid=True, stop_code=0)
        assert isophote.orientation_err == 0.0 * u.deg
        assert np.isfinite(isophote.ellipticity_err)

    def test_sample_standard_deviations(self):
        """
        Test that the rms and the errors derived from it use the sample
        standard deviation (ddof=1), as in the STSDAS ellipse task.

        The sector values of the ``'mean'`` mode do not share pixels,
        so they are independent.
        """
        data = make_test_image(noise=1.0, seed=0)
        sample = EllipseSample(data, 40.0, integration_mode='mean')
        sample.update()
        isophote = Isophote(sample, 1, valid=True, stop_code=0)

        intensities = sample.extract()[2]
        rms = np.std(intensities, ddof=1)
        assert_allclose(isophote.rms, rms)
        assert_allclose(isophote.intensity_err,
                        rms / np.sqrt(len(intensities)))
        assert_allclose(isophote.pixel_stddev,
                        rms * np.sqrt(sample.sector_area))

        # The first gradient sample is taken at a 10% larger semimajor axis
        # length.
        outer = EllipseSample(data, 44.0,
                              integration_mode='mean').extract()[2]
        gradient_err = (np.sqrt(rms**2 / len(intensities)
                                + np.std(outer, ddof=1)**2 / len(outer))
                        / 40.0 / 0.1)
        assert_allclose(isophote.gradient_err, gradient_err)
        assert_allclose(isophote.gradient_err, sample.gradient_err)
        assert_allclose(isophote.gradient_rel_err, sample.gradient_rel_err)

    @staticmethod
    def _mean_pixel_noise(sample, shape):
        """
        Return the noise of the mean of the sample values as the
        contributions of the image pixels, for pixels with independent
        noise of equal variance.

        The pixel weights of the ``'bilinear'`` and
        ``'nearest_neighbor'`` samples are computed here from the
        coordinates of the sample points.
        """
        x, y = sample.coordinates()
        values = sample.intensities
        n_values = len(values)
        pixel_matrix = np.zeros((n_values, *shape))
        rows = np.arange(n_values)
        if sample.integration_mode == 'nearest_neighbor':
            i = np.floor(x + 0.5).astype(int)
            j = np.floor(y + 0.5).astype(int)
            pixel_matrix[rows, j, i] = 1.0
        else:
            i = np.floor(x).astype(int)
            j = np.floor(y).astype(int)
            fx = x - i
            fy = y - j
            pixel_matrix[rows, j, i] = (1.0 - fx) * (1.0 - fy)
            pixel_matrix[rows, j, i + 1] = fx * (1.0 - fy)
            pixel_matrix[rows, j + 1, i] = (1.0 - fx) * fy
            pixel_matrix[rows, j + 1, i + 1] = fx * fy
        pixel_matrix = pixel_matrix.reshape(n_values, -1)

        # The expected sum of the squared deviations from the mean, for
        # pixels with unit variance
        sample_covariance = pixel_matrix @ pixel_matrix.T
        scale = (np.trace(sample_covariance)
                 - np.sum(sample_covariance) / n_values)
        pixel_std = np.sqrt(np.sum((values - np.mean(values))**2) / scale)
        return pixel_std * np.sum(pixel_matrix, axis=0) / n_values

    @pytest.mark.parametrize('mode', ['bilinear', 'nearest_neighbor'])
    @pytest.mark.parametrize('sma', [8.0, 20.0])
    def test_shared_pixel_errors(self, mode, sma):
        """
        Test that the intensity and gradient errors take the pixels
        shared by the sample values into account.

        The gradient sample of the smaller ellipse shares pixels with
        the sample.
        """
        shape = (61, 61)
        rng = np.random.default_rng(0)
        yy, xx = np.mgrid[:shape[0], :shape[1]]
        radius = np.hypot(xx - 30.3, yy - 29.6)
        data = 200.0 * np.exp(-radius / 15.0) + rng.normal(0.0, 1.0, shape)
        sample = EllipseSample(data, sma, x_center=30.3, y_center=29.6,
                               ellipticity=0.2, orientation=0.5 * u.rad,
                               integration_mode=mode)
        sample.update()
        isophote = Isophote(sample, 1, valid=True, stop_code=0)

        noise = self._mean_pixel_noise(sample, shape)
        intensity_err = np.sqrt(np.sum(noise**2))
        assert_allclose(isophote.intensity_err, intensity_err)

        outer = EllipseSample(data, 1.1 * sma, x_center=30.3, y_center=29.6,
                              ellipticity=0.2, orientation=0.5 * u.rad,
                              integration_mode=mode)
        outer.extract()
        outer_noise = self._mean_pixel_noise(outer, shape)
        gradient_err = (np.sqrt(np.sum((outer_noise - noise)**2))
                        / (0.1 * sma))
        assert_allclose(isophote.gradient_err, gradient_err)
        assert_allclose(isophote.gradient_rel_err,
                        gradient_err / abs(isophote.gradient))

        # The errors that treat the sample values as independent are
        # smaller for the bilinear samples, which all share pixels.
        if mode == 'bilinear':
            assert (isophote.intensity_err
                    > 1.1 * isophote.rms / np.sqrt(isophote.n_data))
            if sma == 20.0:
                assert isophote.gradient_err > 1.1 * sample.gradient_err

    @pytest.mark.parametrize('mode', ['bilinear', 'nearest_neighbor',
                                      'mean'])
    def test_rebuilt_isophote_errors(self, mode):
        """
        Test that an isophote built again from the same sample has the
        same errors.

        The values of the gradient sample are released when the first
        isophote is built, and they are extracted again for the second.
        """
        shape = (61, 61)
        rng = np.random.default_rng(0)
        yy, xx = np.mgrid[:shape[0], :shape[1]]
        radius = np.hypot(xx - 30.3, yy - 29.6)
        data = 200.0 * np.exp(-radius / 15.0) + rng.normal(0.0, 1.0, shape)
        sample = EllipseSample(data, 25.0, x_center=30.3, y_center=29.6,
                               ellipticity=0.2, orientation=0.5 * u.rad,
                               integration_mode=mode)
        sample.update()
        names = ('intensity_err', 'gradient_err', 'gradient_rel_err',
                 'a3_err', 'b3_err', 'a4_err', 'b4_err')
        first = Isophote(sample, 1, valid=True, stop_code=0)
        second = Isophote(sample, 1, valid=True, stop_code=0)
        for name in names:
            assert np.isfinite(getattr(first, name))
            assert_equal(getattr(second, name), getattr(first, name))

    def test_not_updated_sample_errors(self):
        """
        Test the errors of an isophote whose sample was extracted but
        not updated.

        The sample has no gradient, so the gradient error and the
        geometry errors are NaN, while the intensity error is measured.
        """
        sample = EllipseSample(make_test_image(seed=0), 40.0)
        sample.extract()
        isophote = Isophote(sample, 0, valid=True, stop_code=0)
        assert isophote.gradient is None
        assert np.isfinite(isophote.intensity_err)
        for name in ('gradient_err', 'gradient_rel_err', 'x_center_err',
                     'y_center_err', 'ellipticity_err', 'orientation_err'):
            assert np.isnan(getattr(isophote, name))

    def test_shared_pixel_errors_monte_carlo(self):
        """
        Test the errors of bilinear samples against the scatter of the
        measured values over noise realizations.
        """
        shape = (61, 61)
        rng = np.random.default_rng(0)
        yy, xx = np.mgrid[:shape[0], :shape[1]]
        radius = np.hypot(xx - 30.3, yy - 29.6)
        model = 200.0 * np.exp(-radius / 15.0)
        geometry = EllipseGeometry(30.3, 29.6, 20.0, 0.0, 0.0 * u.deg)
        names = ('intensity', 'gradient', 'a3', 'b3', 'a4', 'b4')

        n_real = 400
        values = np.empty((n_real, len(names)))
        errors = np.empty((n_real, len(names)))
        for i in range(n_real):
            data = model + rng.normal(0.0, 1.0, shape)
            isophote = Ellipse(data).measure_isophotes([geometry])[0]
            values[i] = [getattr(isophote, name) for name in names]
            errors[i] = [getattr(isophote, f'{name}_err') for name in names]

        # The standard deviation of 400 values has a relative error of
        # 3.5%. Errors that treat the samples as independent give
        # ratios of 1.2 to 1.35.
        ratio = np.std(values, axis=0, ddof=1) / np.mean(errors, axis=0)
        assert_allclose(ratio, 1.0, atol=0.1)

    def test_single_point_standard_deviation(self, galaxy_image):
        """
        Test that the rms of an isophote with a single valid data point
        is NaN, without warnings.
        """
        yy, xx = np.mgrid[0:galaxy_image.shape[0], 0:galaxy_image.shape[1]]
        angle = np.arctan2(yy - 256, xx - 256)
        mask = ~((angle > 0.0) & (angle < 0.13))
        data = np.ma.masked_array(galaxy_image, mask=mask)
        sample = EllipseSample(data, 20.0)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            sample._update(fixed_parameters=DEFAULT_FIX)
            isophote = Isophote(sample, 1, valid=False, stop_code=3)
        assert isophote.n_data == 1
        assert np.isnan(isophote.rms)
        assert np.isnan(isophote.intensity_err)
        assert np.isnan(isophote.pixel_stddev)

    @pytest.mark.parametrize(('width', 'n_data'),
                             [(0.22, 3), (0.3, 4), (0.33, 5), (0.4, 6)])
    def test_few_points_warnings(self, width, n_data, galaxy_image):
        """
        Test that no warnings are emitted for an isophote with as many or
        slightly more data points than harmonic coefficients.

        The warnings are recorded because the errors raised for them by the
        pytest warning filter are caught in the harmonic computations.
        """
        yy, xx = np.mgrid[0:galaxy_image.shape[0], 0:galaxy_image.shape[1]]
        angle = np.arctan2(yy - 256, xx - 256)
        mask = ~((angle > 0.0) & (angle < width))
        data = np.ma.masked_array(galaxy_image, mask=mask)
        sample = EllipseSample(data, 20.0)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter('always')
            sample._update(fixed_parameters=DEFAULT_FIX)
            isophote = Isophote(sample, 1, valid=False, stop_code=3)
        assert len(record) == 0
        assert isophote.n_data == n_data

        # The first and second harmonic fit has 5 coefficients. The third
        # and fourth harmonics are fit to its residuals.
        assert np.isnan(isophote.a3) == (n_data <= 5)
        assert np.isnan(isophote.x_center_err) == (n_data <= 5)

    @pytest.mark.parametrize('width', [0.22, 0.3])
    def test_few_points(self, width, galaxy_image):
        """
        Test an isophote with too few data points to estimate the
        residual variance of the first and second harmonic fit.

        The geometry errors and the upper harmonics, which are fit to the
        residuals of that fit, are NaN.
        """
        yy, xx = np.mgrid[0:galaxy_image.shape[0], 0:galaxy_image.shape[1]]
        angle = np.arctan2(yy - 256, xx - 256)
        mask = ~((angle > 0.0) & (angle < width))
        data = np.ma.masked_array(galaxy_image, mask=mask)
        sample = EllipseSample(data, 20.0)
        sample._update(fixed_parameters=DEFAULT_FIX)
        isophote = Isophote(sample, 1, valid=False, stop_code=3)
        assert 0 < isophote.n_data <= 5
        assert np.isnan(isophote.x_center_err)
        assert np.isnan(isophote.ellipticity_err)
        assert np.isnan(isophote.a3)
        assert np.isnan(isophote.a4_err)

    def test_upper_harmonics_fit_to_residuals(self):
        """
        Test that the upper harmonics are fit to the residuals of the lower
        harmonic fits.

        An ellipse whose center is offset from the galaxy center has a
        large first harmonic. It must not inflate the upper harmonic
        errors, which it did by a factor of about 600 when they were fit
        to the sampled intensities.
        """
        data = make_test_image(noise=1.0e-6, seed=0)
        errors = []
        for dx in (0.0, 3.0):
            geometry = EllipseGeometry(256.0 + dx, 256.0, 40.0, 0.2,
                                       0.0 * u.deg)
            isophote = Ellipse(data, geometry=geometry).fit_isophote(
                40.0, noniterate=True)
            errors.append([isophote.a3_err, isophote.b3_err, isophote.a4_err,
                           isophote.b4_err])
        errors = np.array(errors)
        assert np.all(np.isfinite(errors))
        assert np.all(errors[1] < 100 * errors[0])

    def test_upper_harmonic_fit_failure(self, monkeypatch):
        """
        Test that the upper harmonics and their errors are NaN if their fit
        fails, while the geometry errors are still measured.
        """
        fit = isophote_module._linear_least_squares_fit

        def fail_upper(design, values):
            # The upper harmonic fits have three coefficients.
            if design.shape[1] == 3:
                msg = 'Singular matrix'
                raise np.linalg.LinAlgError(msg)
            return fit(design, values)

        monkeypatch.setattr(isophote_module, '_linear_least_squares_fit',
                            fail_upper)
        sample = EllipseSample(make_test_image(seed=0), 40.0)
        sample._update(fixed_parameters=DEFAULT_FIX)
        isophote = Isophote(sample, 1, valid=True, stop_code=0)
        for name in ('a3', 'b3', 'a4', 'b4', 'a3_err', 'b3_err', 'a4_err',
                     'b4_err'):
            assert np.isnan(getattr(isophote, name))
        assert np.isfinite(isophote.x_center_err)

    def test_lower_harmonic_fit_failure(self, monkeypatch):
        """
        Test that the geometry errors and the upper harmonics are NaN
        if the first and second harmonic fit fails, while the intensity
        error is still measured.
        """
        def fail(*args, **kwargs):  # noqa: ARG001
            msg = 'Singular matrix'
            raise np.linalg.LinAlgError(msg)

        monkeypatch.setattr('photutils.isophote.isophote.'
                            '_first_and_second_harmonic_design', fail)
        sample = EllipseSample(make_test_image(seed=0), 40.0)
        sample._update(fixed_parameters=DEFAULT_FIX)
        isophote = Isophote(sample, 1, valid=True, stop_code=0)
        for name in ('x_center_err', 'y_center_err', 'ellipticity_err',
                     'orientation_err', 'a3', 'b3', 'a4', 'b4', 'a3_err',
                     'b3_err', 'a4_err', 'b4_err'):
            assert np.isnan(getattr(isophote, name))
        assert np.isfinite(isophote.intensity_err)

    def test_unfitted_geometry_errors(self, galaxy_image):
        """
        Test that the geometry errors are NaN for isophotes whose geometry
        was not fitted (stop code 4), while the other errors are measured.
        """
        isolist = Ellipse(galaxy_image).fit_image(max_iterative_sma=20.0,
                                                  max_sma=40.0)
        fitted = (isolist.stop_code == 0) & (isolist.sma > 0)
        unfitted = isolist.stop_code == 4
        assert np.any(fitted)
        assert np.any(unfitted)

        for name in ('x_center_err', 'y_center_err', 'ellipticity_err',
                     'orientation_err'):
            values = getattr(isolist, name)
            assert np.all(np.isfinite(values[fitted]))
            assert np.all(np.isnan(values[unfitted]))
        for name in ('intensity_err', 'a3_err', 'b4_err'):
            assert np.all(np.isfinite(getattr(isolist, name)[unfitted]))

        measured = Ellipse(galaxy_image).measure_isophotes(
            [iso for iso in isolist if iso.stop_code == 0 and iso.sma > 0])
        assert np.all(measured.stop_code == 4)
        assert np.all(np.isnan(measured.ellipticity_err))

    def test_missing_values_are_nan(self, galaxy_isolist):
        for iso in galaxy_isolist:
            for name, *_ in _ISOPHOTE_PROPERTIES:
                assert getattr(iso, name) is not None
        central = galaxy_isolist[0]
        for name in ('rms', 'pixel_stddev', 'sector_area',
                     'gradient_err', 'gradient_rel_err',
                     'total_flux_ellipse', 'n_pixels_circle'):
            assert np.isnan(getattr(central, name))

    @pytest.mark.parametrize('action', ['error', 'ignore'])
    def test_zero_gradient_errors(self, action):
        """
        Test that the geometry errors and the higher-order harmonics
        are NaN if the gradient is zero, independent of the warning
        filters.
        """
        sample = EllipseSample(np.ones((101, 101)), 10.0,
                               integration_mode='nearest_neighbor')
        sample.update()
        assert sample.gradient == 0.0
        with warnings.catch_warnings():
            warnings.simplefilter(action)
            isophote = Isophote(sample, 1, valid=True, stop_code=0)
        for name in ('x_center_err', 'y_center_err', 'ellipticity_err',
                     'a3', 'b3', 'a4', 'b4', 'a3_err', 'b3_err', 'a4_err',
                     'b4_err'):
            assert np.isnan(getattr(isophote, name))
        assert np.isnan(isophote.orientation_err)


@pytest.mark.usefixtures('isophote_lists')
class TestIsophoteList:
    """
    Test the IsophoteList container and its array properties.
    """

    def test_basic_list(self):
        # Make sure it can be indexed as a list.
        result = self.isolist_sma10[:]
        assert isinstance(result[0], Isophote)

        # Make sure the important arrays contain floats, especially the
        # sma array, which is derived from a property in the Isophote
        # class.
        assert isinstance(result.sma, np.ndarray)
        assert isinstance(result.sma[0], float)
        assert isinstance(result.intensity, np.ndarray)
        assert isinstance(result.intensity[0], float)
        assert isinstance(result.rms, np.ndarray)
        assert isinstance(result.intensity_err, np.ndarray)
        assert isinstance(result.pixel_stddev, np.ndarray)
        assert isinstance(result.gradient, np.ndarray)
        assert isinstance(result.gradient_err, np.ndarray)
        assert isinstance(result.gradient_rel_err, np.ndarray)
        assert isinstance(result.sector_area, np.ndarray)
        assert isinstance(result.n_iter, np.ndarray)
        assert isinstance(result.n_data, np.ndarray)
        assert isinstance(result.n_discarded, np.ndarray)
        assert isinstance(result.valid, np.ndarray)
        assert isinstance(result.stop_code, np.ndarray)
        assert isinstance(result.total_flux_circle, np.ndarray)
        assert isinstance(result.total_flux_ellipse, np.ndarray)
        assert isinstance(result.n_pixels_circle, np.ndarray)
        assert isinstance(result.n_pixels_ellipse, np.ndarray)
        assert isinstance(result.a3, np.ndarray)
        assert isinstance(result.a4, np.ndarray)
        assert isinstance(result.b3, np.ndarray)
        assert isinstance(result.b4, np.ndarray)

        # The counts and stop codes are integers and the validity flags
        # are booleans.
        for name in ('n_iter', 'n_data', 'n_discarded', 'stop_code'):
            assert getattr(result, name).dtype.kind == 'i'
        assert result.valid.dtype == bool

        samples = result.sample
        assert isinstance(samples, list)
        assert isinstance(samples[0], EllipseSample)

        iso = result.get_closest(13.6)
        assert isinstance(iso, Isophote)
        assert_allclose(iso.sma, 14.0, atol=1e-6)

    def test_mutators(self):
        isolist = IsophoteList(list(self.isolist_sma10))
        n_isophotes = len(isolist)
        first = isolist[0]
        last = isolist[-1]

        isolist.append(first)
        assert len(isolist) == n_isophotes + 1
        assert isolist[-1] is first

        isolist.insert(0, last)
        assert len(isolist) == n_isophotes + 2
        assert isolist[0] is last

        isolist[1] = last
        assert isolist[1] is last

        del isolist[0]
        assert len(isolist) == n_isophotes + 1
        assert isolist[0] is last

        # The original list is not modified.
        assert len(self.isolist_sma10) == n_isophotes

    def test_extend(self):
        # The extend method shouldn't return anything, and should modify
        # the first list in place.
        inner_list = self.isolist_sma10[:]
        outer_list = self.isolist_sma100[:]
        assert len(inner_list) == self.slen
        assert len(outer_list) == self.slen
        inner_list.extend(outer_list)
        assert len(inner_list) == 2 * self.slen

        # The __iadd__ operator should behave like the extend method.
        inner_list = self.isolist_sma10[:]
        outer_list = self.isolist_sma100[:]
        inner_list += outer_list
        assert len(inner_list) == 2 * self.slen

        # The __add__ operator should create a new IsophoteList instance
        # with the result, and should not modify the operands.
        inner_list = self.isolist_sma10[:]
        outer_list = self.isolist_sma100[:]
        result = inner_list + outer_list
        assert isinstance(result, IsophoteList)
        assert len(inner_list) == self.slen
        assert len(outer_list) == self.slen
        assert len(result) == 2 * self.slen

    def test_slicing(self):
        iso_list = self.isolist_sma10[:]
        assert len(iso_list) == self.slen
        assert len(iso_list[1:-1]) == self.slen - 2
        assert len(iso_list[2:-2]) == self.slen - 4

    def test_combined(self):
        # Combine extend with slicing.
        inner_list = self.isolist_sma10[:]
        outer_list = self.isolist_sma100[:]
        sublist = inner_list[2:-2]
        sublist.extend(outer_list)
        assert len(sublist) == 2 * self.slen - 4

        # Try one more slice.
        even_outer_list = self.isolist_sma200
        sublist.extend(even_outer_list[1:-1])
        assert len(sublist) == 2 * self.slen - 4 + 3

        # Combine __add__ with slicing.
        sublist = inner_list[2:-2]
        result = sublist + outer_list
        assert isinstance(result, IsophoteList)
        assert len(sublist) == self.slen - 4
        assert len(result) == 2 * self.slen - 4

        result = inner_list[2:-2] + outer_list
        assert isinstance(result, IsophoteList)
        assert len(result) == 2 * self.slen - 4

    def test_sort(self):
        inner_list = self.isolist_sma10[:]
        outer_list = self.isolist_sma100[:]
        result = outer_list[2:-2] + inner_list

        assert result[-1].sma < result[0].sma
        result.sort()
        assert result[-1].sma > result[0].sma

    @pytest.mark.parametrize('name', ['intensity_err', 'ellipticity_err',
                                      'orientation_err', 'x_center_err',
                                      'y_center_err', 'gradient_err',
                                      'gradient_rel_err', 'a3_err', 'b3_err',
                                      'a4_err', 'b4_err'])
    def test_error_properties(self, name):
        isolist = self.isolist_sma10
        values = getattr(isolist, name)
        assert values.shape == (len(isolist),)
        assert np.all(np.isfinite(values))
        assert np.all(values >= 0)
        expected = [getattr(iso, name) for iso in isolist]
        if name == 'orientation_err':
            expected = u.Quantity(expected)
        assert_allclose(values, expected)

    def test_isophote_methods(self):
        isophote = self.isolist_sma10[2]
        assert 'sma' in str(isophote)

        table = isophote.to_table()
        assert len(table) == 1
        assert table['sma'][0] == isophote.sma

        x, y = isophote.sampled_coordinates()
        assert len(x) == len(y) == isophote.n_data
        radius = np.hypot(x - isophote.x_center, y - isophote.y_center)
        assert_allclose(radius, isophote.sample.radii)

    def test_central_pixel(self):
        # Test the central pixel isophote.
        geometry = EllipseGeometry(257.0, 258.0, 10.0, 0.2, 0.3 * u.rad)
        cenpix = _central_isophote(self.data, geometry)
        assert type(cenpix) is Isophote
        assert cenpix.x_center == cenpix.sample.geometry.x_center
        assert cenpix.y_center == cenpix.sample.geometry.y_center
        assert cenpix.ellipticity == 0.0
        assert cenpix.orientation == 0.0 * u.deg

        # The intensity is the bilinear interpolation of the image at a
        # fractional center.
        x_center, y_center = 256.3, 255.6
        geometry = EllipseGeometry(x_center, y_center, 10.0, 0.2, 0.3 * u.rad)
        cenpix = _central_isophote(self.data, geometry)
        i, j = int(x_center), int(y_center)
        dx, dy = x_center - i, y_center - j
        expected = ((1 - dx) * (1 - dy) * self.data[j, i]
                    + dx * (1 - dy) * self.data[j, i + 1]
                    + (1 - dx) * dy * self.data[j + 1, i]
                    + dx * dy * self.data[j + 1, i + 1])
        assert cenpix.n_data == 1
        assert_allclose(cenpix.intensity, expected, rtol=1e-12)

    def test_to_aperture(self):
        """
        Test that the aperture of an isophote is the ellipse of its
        geometry, and that the central pixel has no aperture.
        """
        isophote = self.isolist_sma10[-1]
        aperture = isophote.to_aperture()
        assert isinstance(aperture, EllipticalAperture)
        assert_allclose(aperture.positions, (isophote.x_center,
                                             isophote.y_center))
        assert aperture.a == isophote.sma
        assert aperture.b == isophote.sma * (1.0 - isophote.ellipticity)
        assert_allclose(aperture.theta.to_value(u.deg),
                        isophote.orientation.to_value(u.deg))

        geometry = EllipseGeometry(257.0, 258.0, 10.0, 0.2, 0.3 * u.rad)
        cenpix = _central_isophote(self.data, geometry)
        match = 'positive semimajor axis length'
        with pytest.raises(ValueError, match=match):
            cenpix.to_aperture()

    def test_properties_match_definitions(self, galaxy_isolist):
        for name, dtype, _, description in _ISOPHOTE_PROPERTIES:
            values = getattr(galaxy_isolist, name)
            assert len(values) == len(galaxy_isolist)
            assert np.asarray(values).dtype == np.dtype(dtype)
            assert description
            assert getattr(IsophoteList, name).__doc__ == description
        names = [prop[0] for prop in _ISOPHOTE_PROPERTIES]
        assert galaxy_isolist.properties == names

    def test_property_unit_must_be_degrees(self):
        match = "'length' isophote property has the unit m.*'_length_rad'"
        with pytest.raises(ValueError, match=match):
            _make_property('length', float, u.m, 'A length.')

    def test_copy_and_pickle(self, galaxy_isolist):
        for clone in (copy.deepcopy(galaxy_isolist),
                      pickle.loads(  # noqa: S301
                          pickle.dumps(galaxy_isolist))):  # nosec B301
            assert_array_equal(clone.sma, galaxy_isolist.sma)
            assert_array_equal(clone.orientation, galaxy_isolist.orientation)
            assert clone[3].geometry is clone[3].sample.geometry

    def test_orientation_units(self, galaxy_isolist):
        """
        Test that the orientations are angular quantities in degrees.
        """
        assert galaxy_isolist.orientation.unit == u.deg
        assert galaxy_isolist.orientation_err.unit == u.deg
        assert galaxy_isolist[5].orientation.unit == u.deg
        tbl = galaxy_isolist.to_table()
        assert_array_equal(tbl['orientation'], galaxy_isolist.orientation)


@pytest.mark.usefixtures('isophote_lists')
class TestToTable:
    """
    Test ``IsophoteList.to_table`` and the default table columns.
    """

    def test_to_table(self):
        isolist = self.small_isolist

        assert len(isolist.properties) >= 30

        tbl = isolist.to_table()
        assert len(tbl.colnames) == 18

        # The default columns are in the order of the properties, with
        # the center columns before the gradient columns.
        assert tbl.colnames == [name for name in isolist.properties
                                if name in tbl.colnames]
        assert (tbl.colnames.index('y_center_err')
                < tbl.colnames.index('gradient'))

        tbl = isolist.to_table(columns=isolist.properties)
        assert len(tbl.colnames) >= 30

        tbl = isolist.to_table(columns=['sma'])
        assert len(tbl.colnames) == 1

        tbl = isolist.to_table(columns=['total_flux_ellipse',
                                        'total_flux_circle',
                                        'n_pixels_ellipse',
                                        'n_pixels_circle'])
        assert len(tbl.colnames) == 4

    def test_columns(self):
        isolist = self.isolist_sma10
        match = "'main' and 'all' must be input by themselves"
        for columns in (['main', 'sma'], ['sma', 'all']):
            with pytest.raises(ValueError, match=match):
                isolist.to_table(columns=columns)

        columns = ['sma', 'ellipticity', 'intensity_err',
                   'ellipticity_err']
        tbl = isolist.to_table(columns=columns)
        assert tbl.colnames == columns
        assert_allclose(tbl['ellipticity'], isolist.ellipticity)
        assert_allclose(tbl['intensity_err'], isolist.intensity_err)

    @pytest.mark.parametrize('columns', ['invalid', 'append',
                                         ['id', 'n_iter']])
    def test_invalid_column(self, columns):
        isolist = self.small_isolist
        match = 'Invalid column name'
        with pytest.raises(ValueError, match=match):
            isolist.to_table(columns=columns)

    def test_dtypes(self):
        """
        Test that the table columns have a numerical dtype, with NaN for the
        values that are not defined for the central pixel.
        """
        data = make_test_image(nx=200, ny=200, seed=0)
        isolist = Ellipse(data).fit_image(max_sma=20.0)
        assert type(isolist[0]) is Isophote

        for columns in (None, isolist.properties):
            tbl = isolist.to_table(columns=columns)
            for name in tbl.colnames:
                assert tbl[name].dtype.kind in 'fib'
            assert np.isnan(tbl['gradient_err'][0])
            assert np.all(np.isfinite(tbl['gradient_err'][1:]))
        assert tbl['n_data'].dtype.kind == 'i'
        assert tbl['valid'].dtype == bool
        assert np.isnan(tbl['total_flux_ellipse'][0])

        tbl = isolist[0].to_table()
        assert tbl['gradient_rel_err'].dtype.kind == 'f'
        assert np.isnan(tbl['gradient_rel_err'][0])

    def test_default_columns(self, galaxy_isolist):
        # Change a copy because pytest-run-parallel shares the fixture
        # across threads and iterations, and this test first checks
        # the unchanged default columns.
        isolist = copy.deepcopy(galaxy_isolist)
        tbl = isolist.to_table()
        assert tbl.colnames == isolist.default_columns
        isolist.default_columns = ['sma', 'intensity']
        assert isolist.to_table().colnames == ['sma', 'intensity']
        assert isolist[2:5].default_columns == ['sma', 'intensity']
        tbl = isolist.to_table(columns=isolist.properties)
        assert tbl.colnames == isolist.properties

    def test_default_columns_carried_as_copy(self, galaxy_isolist):
        galaxy_isolist.default_columns = ['sma', 'intensity']

        sliced = galaxy_isolist[2:5]
        sliced.default_columns.append('x_center')
        assert galaxy_isolist.default_columns == ['sma', 'intensity']

        added = galaxy_isolist[:3] + galaxy_isolist[3:6]
        assert added.default_columns == ['sma', 'intensity']
        added.default_columns.append('y_center')
        assert galaxy_isolist.default_columns == ['sma', 'intensity']

        assert galaxy_isolist[0].to_table().colnames == list(
            IsophoteList([]).default_columns)

    @pytest.mark.parametrize('columns', [('sma', 'intensity'), 'sma'])
    def test_default_columns_tuple_or_string(self, columns, galaxy_isolist):
        galaxy_isolist.default_columns = columns
        expected = [columns] if isinstance(columns, str) else list(columns)
        assert galaxy_isolist.to_table().colnames == expected
        sliced = galaxy_isolist[2:5]
        assert sliced.default_columns == expected
        assert sliced.to_table().colnames == expected
        added = galaxy_isolist[:3] + galaxy_isolist[3:6]
        assert added.default_columns == expected

    @pytest.mark.parametrize('name', ['main', 'all'])
    def test_default_columns_shortcut_names_invalid(self, galaxy_isolist,
                                                    name):
        galaxy_isolist.default_columns = [name]
        with pytest.raises(ValueError, match='Invalid column name'):
            galaxy_isolist.to_table()


class TestFromTable:
    """
    Test ``IsophoteList.from_table``.
    """

    def test_round_trip(self, galaxy_isolist):
        tbl = galaxy_isolist.to_table(columns=galaxy_isolist.properties)
        result = IsophoteList.from_table(tbl)
        assert len(result) == len(galaxy_isolist)
        for name in galaxy_isolist.properties:
            expected = getattr(galaxy_isolist, name)
            value = getattr(result, name)
            if name in ('orientation', 'orientation_err'):
                assert_allclose(value.to_value(u.deg),
                                expected.to_value(u.deg), rtol=1e-13)
            else:
                assert_array_equal(value, expected)
        assert result.sample == [None] * len(result)

    def test_defaults_and_errors(self, galaxy_isolist):
        names = ['sma', 'x_center', 'y_center', 'ellipticity', 'orientation']
        tbl = galaxy_isolist.to_table(columns=names)
        tbl['extra'] = 1.0
        result = IsophoteList.from_table(tbl, step=0.2)
        assert np.all(np.isnan(result.intensity))
        assert np.all(result.n_data == 0)
        assert np.all(result.stop_code == 0)
        assert np.all(result.valid)
        assert result[3].step == 0.2
        assert result[3].linear_growth is False
        match = 'has no sample'
        with pytest.raises(ValueError, match=match):
            result[3].sampled_coordinates()

        bad = tbl.copy()
        bad.remove_column('ellipticity')
        with pytest.raises(ValueError, match='ellipticity'):
            IsophoteList.from_table(bad)

    def test_unitless_angle(self, tmp_path, galaxy_isolist):
        path = tmp_path / 'isophotes.csv'
        galaxy_isolist.to_table().write(path)
        tbl = QTable.read(path)
        with pytest.raises(ValueError, match=r"'orientation'.*unit"):
            IsophoteList.from_table(tbl)
        tbl['orientation'].unit = u.deg
        with pytest.raises(ValueError, match=r"'orientation_err'.*unit"):
            IsophoteList.from_table(tbl)
        tbl['orientation_err'].unit = u.deg
        result = IsophoteList.from_table(tbl)
        assert_allclose(result.sma, galaxy_isolist.sma)

        tbl['orientation'] = tbl['orientation'].value << u.m
        with pytest.raises(ValueError, match=r"'orientation'.*angular"):
            IsophoteList.from_table(tbl)

    def test_then_measure_and_model(self, galaxy_image):
        ellipse = Ellipse(galaxy_image)
        isolist = ellipse.fit_image()
        loaded = IsophoteList.from_table(isolist.to_table())
        model = loaded.make_model_image(galaxy_image.shape)
        assert_allclose(model, isolist.make_model_image(galaxy_image.shape),
                        rtol=1e-10)
        measured = ellipse.measure_isophotes(loaded)
        assert_allclose(measured.intensity, isolist.intensity, rtol=1e-6)
        assert measured[3].sample is not None

    def test_masked_columns(self, galaxy_isolist):
        names = ['sma', 'x_center', 'y_center', 'ellipticity', 'orientation',
                 'intensity', 'n_data', 'stop_code', 'valid']
        tbl = Table(galaxy_isolist.to_table(columns=names))

        # A masked float entry becomes NaN
        intensity = MaskedColumn(tbl['intensity'].copy())
        intensity.data[2] = -999.0
        intensity[2] = np.ma.masked
        tbl['intensity'] = intensity
        result = IsophoteList.from_table(tbl)
        assert np.isnan(result.intensity[2])
        assert np.isfinite(result.intensity[3])

        # A masked entry elsewhere raises
        for name in ('sma', 'orientation', 'n_data', 'stop_code', 'valid'):
            bad = Table(galaxy_isolist.to_table(columns=names))
            col = MaskedColumn(bad[name].copy())
            col[1] = np.ma.masked
            bad[name] = col
            with pytest.raises(ValueError, match=name):
                IsophoteList.from_table(bad)

    def test_csv_valid_column(self, tmp_path, galaxy_isolist):
        columns = ['sma', 'x_center', 'y_center', 'ellipticity', 'orientation',
                   'valid']
        tbl = galaxy_isolist.to_table(columns=columns)
        tbl['valid'][1] = False
        path = tmp_path / 'isophotes.csv'
        tbl.write(path)
        tbl2 = QTable.read(path)
        tbl2['orientation'].unit = u.deg
        result = IsophoteList.from_table(tbl2)
        assert not result.valid[1]
        assert result.valid[0]

        tbl2['valid'] = ['yes'] * len(tbl2)
        with pytest.raises(ValueError, match='valid'):
            IsophoteList.from_table(tbl2)
        tbl2['valid'] = 1.5
        with pytest.raises(ValueError, match='valid'):
            IsophoteList.from_table(tbl2)

    def test_conflicting_columns(self, galaxy_isolist):
        tbl = QTable(galaxy_isolist.to_table())
        tbl['pa'] = tbl['orientation'] + 10 * u.deg
        with pytest.raises(ValueError, match=r"'pa'.*'orientation'"):
            IsophoteList.from_table(tbl)

        tbl = QTable(galaxy_isolist.to_table())
        tbl['int_err'] = tbl['intensity_err']
        tbl['intens_err'] = 2 * tbl['intensity_err']
        tbl.remove_column('intensity_err')
        with pytest.raises(ValueError, match=r"'int_err'.*'intens_err'"):
            IsophoteList.from_table(tbl)

        tbl = QTable(galaxy_isolist.to_table())
        tbl['nflag'] = tbl['n_discarded']
        tbl['n_flag'] = tbl['n_discarded']
        tbl.remove_column('n_discarded')
        with pytest.raises(ValueError, match=r"'nflag'.*'n_flag'"):
            IsophoteList.from_table(tbl)

        tbl = QTable(galaxy_isolist.to_table())
        tbl['grad_r_error'] = tbl['gradient_rel_err']
        tbl['grad_rerror'] = tbl['gradient_rel_err']
        tbl.remove_column('gradient_rel_err')
        with pytest.raises(ValueError, match=r"'grad_r_error'.*'grad_rerror'"):
            IsophoteList.from_table(tbl)

    def test_masked_quantity_angle_column(self):
        tbl = make_geometry_table()
        mask = [False, True, False, False]
        tbl['orientation_err'] = Masked(tbl['orientation_err'], mask=mask)
        result = IsophoteList.from_table(tbl)
        assert np.isnan(result.orientation_err[1])
        assert_allclose(result.orientation_err[2:], [1.0, 1.0] * u.deg)

        tbl['orientation'] = Masked(tbl['orientation'], mask=mask)
        match = "'orientation' column has masked"
        with pytest.raises(ValueError, match=match):
            IsophoteList.from_table(tbl)

    def test_coerces_dtypes(self, galaxy_isolist):
        names = ['sma', 'x_center', 'y_center', 'ellipticity', 'orientation',
                 'n_data', 'n_discarded', 'n_iter', 'stop_code', 'valid',
                 'n_pixels_ellipse']
        tbl = QTable(galaxy_isolist.to_table(columns=names))
        tbl['n_data'] = tbl['n_data'].astype(float)
        tbl['valid'] = tbl['valid'].astype(int)
        tbl['n_pixels_ellipse'] = np.arange(len(tbl))
        result = IsophoteList.from_table(tbl)
        iso = result[3]
        assert type(iso.n_data) is int
        assert iso.n_data == galaxy_isolist[3].n_data
        assert iso.valid is True
        assert type(iso.n_pixels_ellipse) is float
        assert_array_equal(result.n_data, galaxy_isolist.n_data)
        assert_array_equal(result.valid, galaxy_isolist.valid)

    @pytest.mark.parametrize('name', ['n_data', 'n_discarded', 'n_iter',
                                      'stop_code'])
    @pytest.mark.parametrize('value', [np.nan, 2.5])
    def test_integer_column_invalid(self, name, value, galaxy_isolist):
        names = ['sma', 'x_center', 'y_center', 'ellipticity', 'orientation',
                 name]
        tbl = QTable(galaxy_isolist.to_table(columns=names))
        tbl[name] = tbl[name].astype(float)
        tbl[name][2] = value
        with pytest.raises(ValueError, match=f"'{name}'"):
            IsophoteList.from_table(tbl)

    def test_valid_integer_invalid(self, galaxy_isolist):
        names = ['sma', 'x_center', 'y_center', 'ellipticity', 'orientation',
                 'valid']
        tbl = QTable(galaxy_isolist.to_table(columns=names))
        tbl['valid'] = np.full(len(tbl), 2)
        with pytest.raises(ValueError, match="'valid'"):
            IsophoteList.from_table(tbl)

    @pytest.mark.parametrize(('name', 'value'), [
        ('sma', -1.0), ('sma', np.nan), ('sma', np.inf),
        ('x_center', np.nan), ('x_center', -np.inf),
        ('y_center', np.nan), ('y_center', np.inf),
        ('ellipticity', -0.1), ('ellipticity', 1.0), ('ellipticity', 1.5),
        ('ellipticity', np.nan), ('ellipticity', np.inf),
        ('orientation', np.nan), ('orientation', np.inf),
        ('orientation_err', np.inf), ('orientation_err', -np.inf),
    ])
    def test_invalid_values(self, name, value):
        tbl = make_geometry_table()
        tbl[name][2] = value * tbl[name].unit if tbl[name].unit else value
        with pytest.raises(ValueError, match=rf"'{name}' column.*row 2\b"):
            IsophoteList.from_table(tbl)

    def test_invalid_value_first_row(self):
        tbl = make_geometry_table()
        tbl['sma'][1] = -1.0
        tbl['sma'][3] = -2.0
        with pytest.raises(ValueError, match=r'row 1\b'):
            IsophoteList.from_table(tbl)

    def test_valid_edge_values(self):
        tbl = make_geometry_table()
        tbl['ellipticity'][3] = 0.999
        tbl['orientation'][3] = -400.0 * u.deg
        result = IsophoteList.from_table(tbl)
        assert result.sma[0] == 0.0
        assert result.ellipticity[3] == 0.999
        assert np.isnan(result.orientation_err[0])

    @pytest.mark.parametrize('step', [0.0, -0.1, np.nan, np.inf, None, 'a'])
    def test_invalid_step(self, step):
        tbl = make_geometry_table()
        with pytest.raises(ValueError, match='step'):
            IsophoteList.from_table(tbl, step=step)

    def test_numeric_step_string(self):
        tbl = make_geometry_table()
        result = IsophoteList.from_table(tbl, step='0.2')
        assert result[1].geometry._step == 0.2

    def test_numeric_text_columns(self):
        tbl = make_geometry_table()
        for name in ('sma', 'x_center', 'ellipticity', 'orientation'):
            tbl[name] = np.asarray(tbl[name]).astype(str)
        tbl['orientation'].unit = u.deg
        result = IsophoteList.from_table(Table(tbl))
        assert_array_equal(result.sma, [0.0, 2.0, 4.0, 8.0])
        assert_allclose(result.orientation.to_value(u.deg),
                        [0.0, 10.0, 20.0, 30.0])

    @pytest.mark.parametrize('name', ['sma', 'orientation', 'intensity'])
    def test_non_numeric_column(self, name):
        tbl = Table(make_geometry_table())
        tbl[name] = ['a', 'b', 'c', 'd']
        if name == 'orientation':
            tbl[name].unit = u.deg
        with pytest.raises(ValueError, match=f"'{name}' column must contain"):
            IsophoteList.from_table(tbl)

    @pytest.mark.parametrize('quantity', [False, True])
    @pytest.mark.parametrize('name', ['sma', 'x_center', 'y_center',
                                      'x_center_err', 'y_center_err',
                                      'ellipticity', 'intensity'])
    def test_column_units(self, name, quantity):
        """
        Test the allowed units of the dimensionless and pixel columns of
        a Table (plain columns with a unit) and a QTable (Quantity
        columns).
        """
        tbl = make_geometry_table()
        if name not in tbl.colnames:
            tbl[name] = np.ones(len(tbl))
        values = np.asarray(tbl[name])
        if not quantity:
            tbl = Table(tbl)
        pixel_names = ('sma', 'x_center', 'y_center', 'x_center_err',
                       'y_center_err')

        def set_unit(unit):
            if quantity:
                tbl[name] = values * unit
            else:
                tbl[name].unit = unit

        set_unit(u.dimensionless_unscaled)
        result = IsophoteList.from_table(tbl)
        assert_array_equal(getattr(result, name), values)

        set_unit(u.pix)
        if name in pixel_names:
            result = IsophoteList.from_table(tbl)
            assert_array_equal(getattr(result, name), values)
        else:
            with pytest.raises(ValueError, match=rf"'{name}'.*pix"):
                IsophoteList.from_table(tbl)

        set_unit(u.arcsec)
        with pytest.raises(ValueError, match=rf"'{name}'.*arcsec"):
            IsophoteList.from_table(tbl)

    @pytest.mark.parametrize('table_class', [Table, QTable])
    def test_ecsv_round_trip(self, tmp_path, table_class, galaxy_isolist):
        path = tmp_path / 'isophotes.ecsv'
        galaxy_isolist.to_table(columns=galaxy_isolist.properties).write(path)
        result = IsophoteList.from_table(table_class.read(path))
        assert_array_equal(result.sma, galaxy_isolist.sma)
        assert_array_equal(result.intensity, galaxy_isolist.intensity)
        assert_allclose(result.orientation.to_value(u.deg),
                        galaxy_isolist.orientation.to_value(u.deg), rtol=1e-13)

    def test_equivalent_units(self):
        """
        Test that columns in units equivalent to the allowed units are
        converted.
        """
        tbl = make_geometry_table()
        ellipticity = np.asarray(tbl['ellipticity'])
        sma = np.asarray(tbl['sma'])
        tbl['ellipticity'] = ellipticity * 100.0 * u.percent
        tbl['sma'] = sma * 2.0 * u.Unit(0.5 * u.pix)
        result = IsophoteList.from_table(tbl)
        assert_allclose(result.ellipticity, ellipticity, rtol=1e-14)
        assert_allclose(result.sma, sma, rtol=1e-14)

    def test_float_valid_column(self):
        tbl = make_geometry_table()
        tbl['valid'] = [1.0, 0.0, 1.0, 1.0]
        result = IsophoteList.from_table(tbl)
        assert_array_equal(result.valid, [True, False, True, True])
        assert result[1].valid is False

        tbl['valid'] = [1.0, 0.0, 0.5, 1.0]
        with pytest.raises(ValueError, match="'valid'"):
            IsophoteList.from_table(tbl)
        tbl['valid'] = [1.0, 0.0, np.nan, 1.0]
        with pytest.raises(ValueError, match="'valid'"):
            IsophoteList.from_table(tbl)

    def test_dimensionless_angle_message(self):
        tbl = make_geometry_table()
        tbl['orientation'] = (tbl['orientation'].value
                              * u.dimensionless_unscaled)
        match = ("The 'orientation' column must have an angular unit, not a "
                 'dimensionless unit.')
        with pytest.raises(ValueError, match=match):
            IsophoteList.from_table(tbl)

    def test_not_a_table(self, galaxy_isolist):
        tbl = galaxy_isolist.to_table()
        match = 'astropy Table or QTable is required'
        for value in ({name: tbl[name] for name in tbl.colnames}, tbl[0]):
            with pytest.raises(TypeError, match=match):
                IsophoteList.from_table(value)

    def test_plain_table_and_copies(self, galaxy_isolist):
        tbl = Table(galaxy_isolist.to_table(columns=galaxy_isolist.properties))
        result = IsophoteList.from_table(tbl)
        assert_array_equal(result.intensity, galaxy_isolist.intensity)
        assert_array_equal(result.sample, [None] * len(result))
        unpickled = pickle.loads(  # noqa: S301
            pickle.dumps(result))  # nosec B301
        for clone in (copy.deepcopy(result), unpickled):
            assert_array_equal(clone.sma, result.sma)
            assert_array_equal(clone.intensity, result.intensity)
            assert_allclose(clone.orientation.to_value(u.deg),
                            result.orientation.to_value(u.deg))
        assert copy.deepcopy(result[3]).sample is None

    def test_fit_isophote_with_table_list(self, galaxy_image):
        ellipse = Ellipse(galaxy_image)
        isolist = ellipse.fit_image()
        loaded = IsophoteList.from_table(isolist.to_table())
        iso = ellipse.fit_isophote(30.0, isophote_list=loaded)
        assert iso.sample is not None
