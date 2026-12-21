# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the psf_model and oversample keywords of make_image.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.modeling.models import Const2D, Gaussian2D, Moffat2D
from astropy.nddata import NDData
from astropy.table import QTable
from numpy.testing import assert_allclose, assert_equal
from scipy.special import gammainc, gammaincinv

from photutils.psf import (AiryDiskPSF, CircularGaussianPRF,
                           CircularGaussianPSF, GaussianPRF, GaussianPSF,
                           GriddedPSFModel, ImagePSF, MoffatPRF)
from photutils.simulation import SersicSource, apply_poisson_noise, make_image


def make_image_psf(*, fwhm=2.5, oversampling=4, origin=None):
    """
    Make an ImagePSF of a circular Gaussian ePSF.
    """
    size = 15 * oversampling * 2 + 1
    yy, xx = (np.mgrid[:size, :size] - size // 2) / oversampling
    epsf = CircularGaussianPRF(fwhm=fwhm)(xx, yy)
    if origin is not None:
        # Pad the image so that the origin is not at its center
        epsf = np.pad(epsf, ((0, 40), (0, 0)))
    return ImagePSF(epsf, oversampling=oversampling, origin=origin)


def make_gridded_psf():
    """
    Make a GriddedPSFModel whose PSF is wider at larger x.
    """
    yy, xx = (np.mgrid[:81, :81] - 40) / 4
    data = np.array([CircularGaussianPRF(fwhm=fwhm)(xx, yy)
                     for fwhm in (2.0, 4.0, 2.0, 4.0)])
    meta = {'grid_xypos': [(0, 0), (100, 0), (0, 100), (100, 100)],
            'oversampling': 4}
    return GriddedPSFModel(NDData(data, meta=meta))


def make_reference(source, psf_fwhm, shape, *, step=0.02):
    """
    Make a reference image of a smooth source convolved with a circular
    Gaussian PSF and integrated over the pixels.

    The image is the sum of the PSF images of many point sources, which
    is independent of the make_image algorithm.
    """
    offset = np.arange(-8, 8, step) + step / 2
    yy, xx = np.meshgrid(source.y_0 + offset, source.x_0 + offset,
                         indexing='ij')
    weights = source(xx, yy) * step**2
    prf = CircularGaussianPRF(fwhm=psf_fwhm)
    # The PRF is the product of a function of x and a function of y
    norm = np.sqrt(prf(0, 0))
    px = prf(np.arange(shape[1])[:, None] - xx[0], 0) / norm
    py = prf(0, np.arange(shape[0])[:, None] - yy[:, 0]) / norm
    return py @ weights @ px.T


@pytest.mark.parametrize(('r_eff', 'ellip'), [(0.5, 0.5), (1, 0.7), (4, 0.3)])
@pytest.mark.parametrize('xypos', [(30, 31), (30.5, 30.5), (30.13, 29.72)])
def test_gaussian_source(r_eff, ellip, xypos):
    """
    Test a Gaussian source and PSF, whose convolution is a Gaussian.
    """
    psf_fwhm = 2.5
    sources = QTable({'x': [xypos[0]], 'y': [xypos[1]], 'flux': [100.0],
                      'r_eff': [r_eff], 'ellip': [ellip], 'theta': [30.0]})
    image = make_image((61, 61), SersicSource(n=0.5), sources,
                       psf_model=CircularGaussianPRF(fwhm=psf_fwhm))
    fwhm = 2 * r_eff
    model = GaussianPRF(flux=100, x_0=xypos[0], y_0=xypos[1],
                        x_fwhm=np.hypot(fwhm, psf_fwhm),
                        y_fwhm=np.hypot(fwhm * (1 - ellip), psf_fwhm),
                        theta=30)
    yy, xx = np.mgrid[:61, :61]
    expected = model(xx, yy)
    assert_allclose(image, expected, atol=4e-3 * expected.max())
    assert_allclose(image.sum(), 100, rtol=1e-3)


def test_accuracy_improves_with_oversample():
    """
    Test that the error is inversely proportional to the square of
    oversample.
    """
    sources = QTable({'x': [20.2], 'y': [19.6], 'r_eff': [1.0]})
    errors = []
    expected = CircularGaussianPRF(x_0=20.2, y_0=19.6,
                                   fwhm=np.hypot(2, 2.5))
    yy, xx = np.mgrid[:41, :41]
    expected = expected(xx, yy)
    for oversample in (4, 8, 16):
        image = make_image((41, 41), SersicSource(n=0.5), sources,
                           psf_model=CircularGaussianPRF(fwhm=2.5),
                           oversample=oversample)
        errors.append(np.max(np.abs(image - expected)))
    assert errors[0] / errors[1] > 3
    assert errors[1] / errors[2] > 3


@pytest.mark.parametrize('n', [1, 4])
@pytest.mark.parametrize(('r_eff', 'xypos'), [(0.3, (20.3, 20.4)),
                                              (1.0, (20, 20))])
def test_sersic_source(n, r_eff, xypos):
    """
    Test Sersic sources against an independent reference.
    """
    model = SersicSource(flux=100, x_0=xypos[0], y_0=xypos[1], r_eff=r_eff,
                         n=n, ellip=0.4, theta=50)
    expected = make_reference(model, 2.5, (41, 41))
    sources = QTable({'x': [xypos[0]], 'y': [xypos[1]]})
    image = make_image((41, 41), model, sources, model_shape=16,
                       psf_model=CircularGaussianPRF(fwhm=2.5))
    assert_allclose(image, expected, atol=1e-2 * expected.max())


@pytest.mark.parametrize('psf_model', [CircularGaussianPRF(fwhm=2.5),
                                       MoffatPRF(alpha=2, beta=3),
                                       make_image_psf(),
                                       make_image_psf(origin=(60, 60)),
                                       make_gridded_psf()])
@pytest.mark.parametrize('xypos', [(50, 50), (50.5, 49.5), (49.63, 50.21)])
def test_unresolved_source(psf_model, xypos):
    """
    Test that a source that is much smaller than a pixel is the same as
    a point source at the same position, for each type of PSF model.
    """
    sources = QTable({'x': [xypos[0]], 'y': [xypos[1]], 'flux': [100.0]})
    image = make_image((101, 101), SersicSource(r_eff=1e-3), sources,
                       psf_model=psf_model)
    expected = make_image((101, 101), psf_model, sources)
    assert_allclose(image, expected, atol=2e-4 * expected.max())


def test_varying_psf():
    """
    Test that a PSF model that varies across the image is evaluated at
    the position of each source.
    """
    sources = QTable({'x': [20.0, 80.0], 'y': [50.0, 50.0],
                      'flux': [100.0, 100.0], 'r_eff': [1.0, 1.0]})
    image = make_image((101, 101), SersicSource(), sources,
                       psf_model=make_gridded_psf())
    assert image[50, 20] > 1.3 * image[50, 80]
    assert_allclose(image.sum(), 200, rtol=2e-3)


@pytest.mark.parametrize('psf_model', [None, CircularGaussianPRF(fwhm=3)])
def test_image_edges(psf_model):
    """
    Test that the sources near and outside of the image edges are the
    same as in a larger image.
    """
    pad = 30
    sources = QTable({'x': [-3.2, 0.1, 39.4, 20, 200, 12.3],
                      'y': [10.0, -0.4, 44.2, 50, 10, 20.1],
                      'flux': [100.0, 50, 80, 70, 100, 30],
                      'r_eff': [3.0, 1, 2, 1.5, 1, 2]})
    image = make_image((45, 40), SersicSource(), sources,
                       psf_model=psf_model)
    sources['x'] += pad
    sources['y'] += pad
    padded = make_image((45 + 2 * pad, 40 + 2 * pad), SersicSource(),
                        sources, psf_model=psf_model)
    assert image.sum() > 50
    assert_allclose(image, padded[pad:-pad, pad:-pad], atol=1e-12)


def test_no_negative_values():
    """
    Test that the convolution gives no negative values, which are not
    valid expected counts for Poisson noise.
    """
    sources = QTable({'x': [20.2, 70.0], 'y': [30.1, 40.0],
                      'flux': [1e5, 1e-3], 'r_eff': [1.5, 5.0]})
    image = make_image((81, 91), SersicSource(), sources,
                       psf_model=CircularGaussianPRF(fwhm=2.5))
    assert np.min(image) >= 0
    apply_poisson_noise(image, rng=0)


def test_psf_units():
    """
    Test a source with flux units, and that the flux of the PSF model is
    not used.
    """
    sources = QTable({'x': [20.2], 'y': [19.0], 'flux': [10.0],
                      'theta': [30] * u.deg, 'ellip': [0.5]})
    model = SersicSource(r_eff=2)
    prf = CircularGaussianPRF(fwhm=2.5)
    expected = make_image((41, 41), model, sources, psf_model=prf)
    sources['flux'] <<= u.nJy
    for flux in (1, 5, 3 * u.Jy):
        psf_model = CircularGaussianPRF(flux=flux, x_0=3, fwhm=2.5)
        image = make_image((41, 41), model, sources, psf_model=psf_model)
        assert image.unit == u.nJy
        assert_allclose(image.value, expected)
        # The input PSF model is not changed
        assert psf_model.x_0 == 3


def test_generic_source_model():
    """
    Test a source model that has no flux parameter or bounding box.
    """
    model = Moffat2D(gamma=3, alpha=2.5)
    sources = QTable({'x': [30.0], 'y': [30.0]})
    prf = CircularGaussianPRF(fwhm=2.5)
    match = 'model_shape must be specified'
    with pytest.raises(ValueError, match=match):
        make_image((61, 61), model, sources, psf_model=prf)
    image = make_image((61, 61), model, sources, psf_model=prf,
                       model_shape=41)
    image0 = make_image((61, 61), model, sources, model_shape=41)
    assert image.max() < image0.max()
    assert_allclose(image.sum(), image0.sum(), rtol=1e-3)


@pytest.mark.parametrize('n', [0.5, 1, 2, 4, 6])
@pytest.mark.parametrize('xypos', [(40, 40), (40.5, 40.5), (40.31, 39.86)])
def test_pixel_integration(n, xypos):
    """
    Test that a SersicSource without a PSF is integrated over the
    pixels, so its total flux is between the analytical fluxes in the
    inscribed and circumscribed circles.
    """
    r_eff = 3
    half_width = 30
    sources = QTable({'x': [xypos[0]], 'y': [xypos[1]], 'flux': [100.0]})
    image = make_image((81, 81), SersicSource(r_eff=r_eff, n=n), sources,
                       model_shape=2 * half_width + 1)

    def enclosed(radius):
        b_n = gammaincinv(2 * n, 0.5)
        return 100 * gammainc(2 * n, b_n * (radius / r_eff)**(1 / n))

    assert image.sum() > enclosed(half_width - 1) * (1 - 1e-3)
    assert image.sum() < enclosed(half_width * np.sqrt(2) + 1) * (1 + 1e-3)


@pytest.mark.parametrize('oversample', [1, 4, 5])
def test_oversample_gaussian(oversample):
    """
    Test the pixel integration of a point-sampled model against its
    pixel-integrated version.
    """
    sources = QTable({'x': [20.3, 10.0], 'y': [19.8, 30.0],
                      'flux': [100.0, 50.0]})
    image = make_image((41, 41), CircularGaussianPSF(fwhm=2.0), sources,
                       oversample=oversample)
    expected = make_image((41, 41), CircularGaussianPRF(fwhm=2.0), sources)
    # The pixels near the source centers are integrated accurately for
    # any value of oversample
    assert_allclose(image[19:22, 19:22], expected[19:22, 19:22], rtol=1e-7)
    atol = {1: 1, 4: 0.06, 5: 0.04}[oversample]
    assert_allclose(image, expected, atol=atol)


def test_oversample_default():
    """
    Test that only a SersicSource is integrated over the pixels by
    default.
    """
    sources = QTable({'x': [20.3], 'y': [19.8]})
    kwargs = {'model_shape': 21}
    for model in (Moffat2D(), CircularGaussianPRF(fwhm=2)):
        image = make_image((41, 41), model, sources, **kwargs)
        model.x_0 = 20.3
        model.y_0 = 19.8
        assert image[20, 20] == model(20, 20)
    image = make_image((41, 41), SersicSource(), sources, **kwargs)
    assert_equal(image, make_image((41, 41), SersicSource(), sources,
                                   oversample=5, **kwargs))


@pytest.mark.parametrize('psf_model', [GaussianPSF(), CircularGaussianPSF(),
                                       AiryDiskPSF()])
def test_point_sampled_psf_model(psf_model):
    match = 'is not integrated over the pixels'
    with pytest.raises(TypeError, match=match):
        make_image((21, 21), SersicSource(), QTable({'x': [10], 'y': [10]}),
                   psf_model=psf_model)


@pytest.mark.parametrize('model', [CircularGaussianPRF(), make_image_psf(),
                                   make_gridded_psf()])
def test_pixel_integrated_source_model(model):
    match = 'model is already integrated over the pixels'
    with pytest.raises(TypeError, match=match):
        make_image((21, 21), model, QTable({'x': [10], 'y': [10]}),
                   psf_model=CircularGaussianPRF())


@pytest.mark.parametrize('model', [CircularGaussianPRF(), make_image_psf(),
                                   make_gridded_psf()])
@pytest.mark.parametrize('oversample', [1, 5])
def test_pixel_integrated_oversample(model, oversample):
    """
    Test that a model that is already integrated over the pixels is not
    integrated again.
    """
    match = 'model is already integrated over the pixels'
    with pytest.raises(TypeError, match=match):
        make_image((21, 21), model, QTable({'x': [10], 'y': [10]}),
                   oversample=oversample)


def test_pixel_integrated_subclass():
    """
    Test that a subclass of a pixel-integrated model is recognized for
    any class name.
    """
    class CustomPSF(CircularGaussianPRF):
        pass

    sources = QTable({'x': [10], 'y': [10]})
    image = make_image((21, 21), SersicSource(), sources,
                       psf_model=CustomPSF(fwhm=2.5))
    expected = make_image((21, 21), SersicSource(), sources,
                          psf_model=CircularGaussianPRF(fwhm=2.5))
    assert_equal(image, expected)

    match = 'model is already integrated over the pixels'
    with pytest.raises(TypeError, match=match):
        make_image((21, 21), CustomPSF(), sources,
                   psf_model=CircularGaussianPRF())


def test_psf_inputs():
    shape = (21, 21)
    model = SersicSource()
    prf = CircularGaussianPRF()
    sources = QTable({'x': [10], 'y': [10]})

    match = 'psf_model must be a Model instance'
    with pytest.raises(TypeError, match=match):
        make_image(shape, model, sources, psf_model=2.5)

    match = 'oversample must be an integer'
    with pytest.raises(TypeError, match=match):
        make_image(shape, model, sources, psf_model=prf, oversample=2.5)
    match = 'oversample must be a positive integer'
    with pytest.raises(ValueError, match=match):
        make_image(shape, model, sources, oversample=0)

    # A PSF model must have x, y, and flux parameters and a bounding box
    with pytest.raises(ValueError, match='PSF model'):
        make_image(shape, model, sources, psf_model=Const2D())
    prf.bounding_box = None
    match = 'psf_model must have a bounding box'
    with pytest.raises(ValueError, match=match):
        make_image(shape, model, sources, psf_model=prf)


def test_psf_no_sources():
    """
    Test empty tables and sources that are skipped.
    """
    prf = CircularGaussianPRF(fwhm=2)
    sources = QTable({'x': [np.nan, 1e4], 'y': [5.0, 5.0],
                      'flux': [1.0, 1.0] * u.Jy})
    for table in (sources, sources[:0]):
        image = make_image((11, 12), SersicSource(), table, psf_model=prf)
        assert_equal(image, np.zeros((11, 12)) * u.Jy)


@pytest.mark.parametrize('xypos', [(-12.3, 20.2), (20.2, -12.3),
                                   (-12.3, -11.6)])
def test_source_center_beyond_psf(xypos):
    """
    Test a source whose center is so far outside the image that only
    the light from its outer parts reaches the image.
    """
    model = SersicSource(flux=100, r_eff=6, n=1)
    kwargs = {'psf_model': CircularGaussianPRF(fwhm=1.5), 'model_shape': 61}
    sources = QTable({'x': [xypos[0]], 'y': [xypos[1]]})
    image = make_image((41, 41), model, sources, **kwargs)
    assert image.max() > 0

    # The same source in a larger image that includes its center
    pad = 20
    sources = QTable({'x': [xypos[0] + pad], 'y': [xypos[1] + pad]})
    expected = make_image((41 + pad, 41 + pad), model, sources, **kwargs)
    assert_allclose(image, expected[pad:, pad:], atol=1e-12)


def test_fixed_psf_bounding_box():
    """
    Test a PSF model with a bounding box that was set by the user.
    """
    prf = CircularGaussianPRF(fwhm=2)
    prf.bounding_box = ((-8, 8), (-8, 8))
    sources = QTable({'x': [40.0], 'y': [40.0], 'flux': [100.0]})
    image = make_image((81, 81), SersicSource(r_eff=1), sources,
                       psf_model=prf)
    assert_allclose(image.sum(), 100, rtol=1e-3)


def test_gaussian2d_source():
    """
    Test a source model whose position parameters have other names.
    """
    sources = QTable({'x': [20.3], 'y': [19.8]})
    image = make_image((41, 41), Gaussian2D(x_stddev=2, y_stddev=2),
                       sources, psf_model=CircularGaussianPRF(fwhm=2.5))
    fwhm = np.hypot(2 * 2 * np.sqrt(2 * np.log(2)), 2.5)
    model = CircularGaussianPRF(flux=2 * np.pi * 4, x_0=20.3, y_0=19.8,
                                fwhm=fwhm)
    yy, xx = np.mgrid[:41, :41]
    expected = model(xx, yy)
    assert_allclose(image, expected, atol=4e-3 * expected.max())
