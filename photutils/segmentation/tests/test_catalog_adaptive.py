# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the adaptive moments properties of SourceCatalog.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.convolution import convolve
from astropy.coordinates import SkyCoord
from astropy.stats import gaussian_fwhm_to_sigma
from numpy.testing import assert_allclose, assert_array_equal

from photutils.aperture import EllipticalAperture
from photutils.aperture._segmentation import SEG_METHOD_CODES
from photutils.segmentation import SourceCatalog, detect_sources
from photutils.segmentation._batch_catalog import (
    batch_adaptive_flux, batch_adaptive_masked_fraction,
    batch_adaptive_moments)
from photutils.segmentation.catalog import (_ADAPTIVE_MAX_ITER,
                                            _ADAPTIVE_MAX_ITER_LIMIT,
                                            _ADAPTIVE_MAX_MOMENT,
                                            _ADAPTIVE_MAX_SHIFT)
from photutils.segmentation.tests._batch_scene import (make_batch_scene,
                                                       make_catalog,
                                                       make_gaussian_image)
from photutils.segmentation.utils import make_2dgaussian_kernel
from photutils.simulation import make_gwcs, make_wcs
from photutils.tests.helpers import (make_100gaussians_image,
                                     make_100gaussians_sources)
from photutils.utils._moments import adaptive_moments_errors
from photutils.utils._optional_deps import HAS_GWCS, HAS_MATPLOTLIB

PROPERTY_NAMES = (
    'centroid_adaptive', 'x_centroid_adaptive', 'y_centroid_adaptive',
    'centroid_adaptive_err', 'x_centroid_adaptive_err',
    'y_centroid_adaptive_err', 'centroid_adaptive_err_covariance',
    'centroid_adaptive_err_covariance_xy',
    'cutout_centroid_adaptive', 'covariance_adaptive', 'sigma_adaptive',
    'semimajor_axis_adaptive', 'semiminor_axis_adaptive',
    'orientation_adaptive', 'e1_adaptive', 'e2_adaptive', 'flux_adaptive',
    'flux_adaptive_err', 'rho4_adaptive', 'adaptive_status',
    'masked_fraction_adaptive', 'n_iter_adaptive')

# The properties that are forced measurements on the catalog's own
# data when a detection catalog is input
FORCED_NAMES = ('flux_adaptive', 'flux_adaptive_err',
                'masked_fraction_adaptive')


def _value(array):
    return getattr(array, 'value', array)


def _gaussian_image(cov, *, shape=(61, 61), center=(30.3, 29.6),
                    flux=1.0e4, pedestal=0.0):
    return make_gaussian_image(shape, *center, cov, flux) + pedestal


def _single_source_catalog(data, **kwargs):
    segm = detect_sources(data, 0.01 * data.max(), n_pixels=10)
    return SourceCatalog(data, segm, **kwargs)


@pytest.fixture(scope='module')
def scene():
    return make_batch_scene()


def _driver_values(cat):
    """
    Compute every property value directly from the three drivers.
    """
    arrays = cat._get_batch_arrays()
    x_cen = cat.x_centroid
    y_cen = cat.y_centroid
    sigma0 = np.sqrt(cat.semimajor_axis.value * cat.semiminor_axis.value)
    sigma0[~np.isfinite(sigma0) | (sigma0 <= 0)] = 2.0
    skip = (~np.isfinite(x_cen) | ~np.isfinite(y_cen)).astype(np.uint8)
    local_bkg = np.zeros(cat.n_labels)
    seg_method = SEG_METHOD_CODES[cat.aperture_mask_method]
    labels = np.ascontiguousarray(cat.labels, dtype=np.intp)
    fit, status, n_iter = batch_adaptive_moments(
        arrays['data'], mask=arrays['mask'], segm=arrays['segm'],
        labels=labels, xcen0=x_cen, ycen0=y_cen, sigma0=sigma0,
        local_bkg=local_bkg, skip=skip, seg_method=seg_method,
        max_iter=_ADAPTIVE_MAX_ITER, max_shift=_ADAPTIVE_MAX_SHIFT,
        max_moment=_ADAPTIVE_MAX_MOMENT)
    flux = batch_adaptive_flux(
        arrays['data'], error=arrays['error'], mask=arrays['mask'],
        segm=arrays['segm'],
        labels=labels, xcen=np.ascontiguousarray(fit[:, 0]),
        ycen=np.ascontiguousarray(fit[:, 1]),
        mxx=np.ascontiguousarray(fit[:, 2]),
        myy=np.ascontiguousarray(fit[:, 3]),
        mxy=np.ascontiguousarray(fit[:, 4]), xmirror=x_cen,
        ymirror=y_cen, local_bkg=local_bkg, seg_method=seg_method)
    masked_fraction = batch_adaptive_masked_fraction(
        arrays['data'], mask=arrays['mask'], segm=arrays['segm'],
        labels=labels, xcen=np.ascontiguousarray(fit[:, 0]),
        ycen=np.ascontiguousarray(fit[:, 1]),
        mxx=np.ascontiguousarray(fit[:, 2]),
        myy=np.ascontiguousarray(fit[:, 3]),
        mxy=np.ascontiguousarray(fit[:, 4]), xmirror=x_cen,
        ymirror=y_cen, seg_method=seg_method)
    mxx, myy, mxy = fit[:, 2], fit[:, 3], fit[:, 4]
    cov = np.empty((len(fit), 2, 2))
    cov[:, 0, 0] = mxx
    cov[:, 1, 1] = myy
    cov[:, 0, 1] = cov[:, 1, 0] = mxy
    flux_var, param_cov = adaptive_moments_errors(flux[:, 2:17],
                                                  flux[:, 17:32], cov)
    with np.errstate(invalid='ignore'):
        centroid_err = np.sqrt(np.transpose((param_cov[:, 0, 0],
                                             param_cov[:, 1, 1])))
        flux_err = np.sqrt(flux_var)
    half_trace = 0.5 * (mxx + myy)
    radius = np.sqrt(0.25 * (mxx - myy)**2 + mxy**2)
    origin = np.transpose((cat.bbox_xmin, cat.bbox_ymin))
    return {
        'centroid_adaptive': fit[:, 0:2],
        'x_centroid_adaptive': fit[:, 0],
        'y_centroid_adaptive': fit[:, 1],
        'centroid_adaptive_err': centroid_err,
        'x_centroid_adaptive_err': centroid_err[:, 0],
        'y_centroid_adaptive_err': centroid_err[:, 1],
        'centroid_adaptive_err_covariance': param_cov[:, :2, :2],
        'centroid_adaptive_err_covariance_xy': param_cov[:, 0, 1],
        'cutout_centroid_adaptive': fit[:, 0:2] - origin,
        'covariance_adaptive': cov,
        'sigma_adaptive': (mxx * myy - mxy**2)**0.25,
        'semimajor_axis_adaptive': np.sqrt(half_trace + radius),
        'semiminor_axis_adaptive': np.sqrt(half_trace - radius),
        'orientation_adaptive': np.rad2deg(
            0.5 * np.arctan2(2 * mxy, mxx - myy)),
        'e1_adaptive': (mxx - myy) / (mxx + myy),
        'e2_adaptive': 2 * mxy / (mxx + myy),
        'flux_adaptive': flux[:, 0],
        'flux_adaptive_err': flux_err,
        'rho4_adaptive': fit[:, 5],
        'adaptive_status': status,
        'masked_fraction_adaptive': masked_fraction,
        'n_iter_adaptive': n_iter,
    }


@pytest.mark.parametrize('method', ['correct', 'mask', 'none'])
def test_catalog_adaptive_matches_driver(scene, method):
    cat = make_catalog(scene, aperture_mask_method=method)
    expected = _driver_values(cat)
    assert set(expected) == set(PROPERTY_NAMES)
    assert np.any(np.isfinite(expected['sigma_adaptive']))
    assert np.any(np.isfinite(expected['flux_adaptive_err']))
    assert np.any(np.isfinite(expected['centroid_adaptive_err']))
    for name in PROPERTY_NAMES:
        value = _value(getattr(cat, name))
        if name == 'orientation_adaptive':
            # The isophotal helper maps the (-90, 90] range
            assert_allclose(value, expected[name], rtol=0, atol=1e-10,
                            equal_nan=True)
        elif name in ('sigma_adaptive', 'semimajor_axis_adaptive',
                      'semiminor_axis_adaptive'):
            assert_allclose(value, expected[name], rtol=1e-13, atol=0,
                            equal_nan=True)
        else:
            assert_allclose(value, expected[name], rtol=0, atol=0,
                            equal_nan=True, err_msg=name)


def test_catalog_adaptive_mask_method(scene):
    """
    Test that ``aperture_mask_method`` changes the adaptive moments and
    flux of the sources with neighbors, and only of those sources.

    The sources with labels 3 and 4 are a close pair, so each has
    pixels of the other in its weight window. The weight windows of
    the other sources hold no neighbor pixels.
    """
    cats = [make_catalog(scene, aperture_mask_method=method)
            for method in ('correct', 'mask', 'none')]
    has_neighbor = np.isin(cats[0].labels, (3, 4))
    for name in ('covariance_adaptive', 'centroid_adaptive',
                 'flux_adaptive'):
        values = [_value(getattr(cat, name)).reshape(cat.n_labels, -1)
                  for cat in cats]
        for value in values:
            assert np.all(np.isfinite(value))
        for i, j in ((0, 1), (0, 2), (1, 2)):
            differs = np.any(values[i] != values[j], axis=1)
            assert_array_equal(differs, has_neighbor, err_msg=name)


def test_catalog_adaptive_accuracy():
    data = make_100gaussians_image() - 5.0
    kernel = make_2dgaussian_kernel(3.0, size=5)
    segm = detect_sources(convolve(data, kernel), 6.0, n_pixels=10)
    cat = SourceCatalog(data, segm)

    truth = make_100gaussians_sources()
    tx = np.array(truth['x'])
    ty = np.array(truth['y'])
    sx = np.array(truth['x_fwhm']) * gaussian_fwhm_to_sigma
    sy = np.array(truth['y_fwhm']) * gaussian_fwhm_to_sigma
    theta = np.radians(truth['theta'])
    cos2 = np.cos(theta)**2
    sin2 = np.sin(theta)**2
    # The sources are integrated over the pixels, which adds the variance
    # of a pixel (1/12) along each axis
    mxx = sx**2 * cos2 + sy**2 * sin2 + 1 / 12
    myy = sx**2 * sin2 + sy**2 * cos2 + 1 / 12
    mxy = (sx**2 - sy**2) * np.sin(theta) * np.cos(theta)
    true_sigma = (mxx * myy - mxy**2)**0.25
    true_e1 = (mxx - myy) / (mxx + myy)
    true_e2 = 2 * mxy / (mxx + myy)

    ratios = []
    delta_e = []
    for i in range(cat.n_labels):
        dist = np.hypot(tx - cat.x_centroid[i], ty - cat.y_centroid[i])
        j = np.argmin(dist)
        others = np.hypot(tx - tx[j], ty - ty[j])
        others[j] = np.inf
        # Use only matched sources with no other true source nearby
        if dist[j] > 2.0 or others.min() < 20.0:
            continue
        if cat.adaptive_status[i] != 0:
            continue
        ratios.append(cat.sigma_adaptive[i].value / true_sigma[j])
        delta_e.append(np.hypot(cat.e1_adaptive[i] - true_e1[j],
                                cat.e2_adaptive[i] - true_e2[j]))
    assert len(ratios) > 30
    assert abs(np.median(ratios) - 1.0) < 0.01
    assert np.median(np.abs(delta_e)) < 0.06


def test_catalog_adaptive_vs_isophotal():
    cov = np.array([[9.0, 2.0], [2.0, 5.0]])
    data = _gaussian_image(cov, shape=(81, 81), center=(40.2, 40.7))
    segm = detect_sources(data, 1e-4, n_pixels=10)
    cat = SourceCatalog(data, segm)
    assert cat.n_labels == 1
    assert cat.segment_flux > 0.999 * 1.0e4
    assert_allclose(cat.orientation_adaptive.value, cat.orientation.value,
                    atol=0.5)
    assert_allclose(cat.semimajor_axis_adaptive.value,
                    cat.semimajor_axis.value, rtol=0.01)
    assert_allclose(cat.semiminor_axis_adaptive.value,
                    cat.semiminor_axis.value, rtol=0.01)


def test_catalog_adaptive_edge_status():
    """
    Test that a converged fit whose window extends past the image edge
    has status 1 with finite properties.
    """
    cov = np.eye(2) * 4.0
    interior = _single_source_catalog(_gaussian_image(cov))
    edge = _single_source_catalog(_gaussian_image(cov, center=(3.0, 30.0)))
    assert interior.adaptive_status == 0
    assert edge.adaptive_status == 1
    assert np.isfinite(edge.sigma_adaptive)
    assert np.isfinite(edge.flux_adaptive)


def _check_sky_centroid_adaptive(wcs):
    """
    Check the sky coordinates of the adaptive moments centroids for a
    catalog with one converged fit and one skipped fit.
    """
    cov = np.eye(2) * 4.0
    data = (_gaussian_image(cov, shape=(61, 81), center=(30.3, 29.6))
            + _gaussian_image(cov, shape=(61, 81), center=(60.2, 20.1)))
    segm = detect_sources(data, 0.01 * data.max(), n_pixels=10)
    assert segm.n_labels == 2
    cat = SourceCatalog(data, segm, mask=segm.data == 2, wcs=wcs)
    assert_array_equal(cat.adaptive_status, (0, 7))

    sky = cat.sky_centroid_adaptive
    assert isinstance(sky, SkyCoord)
    assert sky.shape == (2,)
    expected = wcs.pixel_to_world(*cat.centroid_adaptive[0])
    assert sky[0].separation(expected).arcsec < 1e-6
    assert sky[0].separation(cat.sky_centroid[0]).arcsec > 0
    assert np.isnan(sky[1].ra)
    assert np.isnan(sky[1].dec)

    scalar = cat[0].sky_centroid_adaptive
    assert scalar.isscalar
    assert scalar.separation(expected).arcsec < 1e-6

    # A detection catalog supplies the coordinates
    cat2 = SourceCatalog(2 * data, segm, detection_catalog=cat)
    assert cat2.sky_centroid_adaptive is sky

    tbl = cat.to_table(columns=['label', 'sky_centroid_adaptive'])
    assert isinstance(tbl['sky_centroid_adaptive'], SkyCoord)


def test_sky_centroid_adaptive():
    _check_sky_centroid_adaptive(make_wcs((61, 81), position_angle=60 * u.deg))


@pytest.mark.skipif(not HAS_GWCS, reason='gwcs is required')
def test_sky_centroid_adaptive_gwcs():
    wcs = make_gwcs((61, 81), position_angle=60 * u.deg)
    _check_sky_centroid_adaptive(wcs)


def test_sky_centroid_adaptive_no_wcs(scene):
    cat = make_catalog(scene)
    assert cat.wcs is None
    sky = cat.sky_centroid_adaptive
    assert len(sky) == cat.n_labels
    assert all(value is None for value in sky)
    assert cat[1].sky_centroid_adaptive is None


def _check_sky_orientation_adaptive(wcs):
    """
    Check the sky position angles of the adaptive moments Gaussians for
    a catalog with one converged fit and one skipped fit.

    The expected position angle is that of a short step from the
    adaptive centroid along the major axis, mapped to the sky.
    """
    cov = [[9.0, 3.0], [3.0, 4.0]]
    data = (_gaussian_image(cov, shape=(61, 81), center=(30.3, 29.6))
            + _gaussian_image(cov, shape=(61, 81), center=(60.2, 20.1)))
    segm = detect_sources(data, 0.01 * data.max(), n_pixels=10)
    assert segm.n_labels == 2
    cat = SourceCatalog(data, segm, mask=segm.data == 2, wcs=wcs)
    assert_array_equal(cat.adaptive_status, (0, 7))

    sky_orient = cat.sky_orientation_adaptive
    assert sky_orient.unit == u.deg
    assert sky_orient.shape == (2,)
    assert np.isnan(sky_orient[1])

    xcen, ycen = cat.centroid_adaptive[0]
    theta = cat.orientation_adaptive[0].to_value(u.rad)
    step = 1.0e-3
    start = wcs.pixel_to_world(xcen, ycen)
    end = wcs.pixel_to_world(xcen + step * np.cos(theta),
                             ycen + step * np.sin(theta))
    expected = start.position_angle(end).wrap_at(90 * u.deg)
    if expected <= -90 * u.deg:
        expected += 180 * u.deg
    assert -90 < sky_orient[0].value <= 90
    assert_allclose(sky_orient[0].value, expected.to_value(u.deg),
                    atol=1e-4)

    assert_allclose(cat[0].sky_orientation_adaptive, sky_orient[0])

    # A detection catalog supplies the position angles
    cat2 = SourceCatalog(2 * data, segm, detection_catalog=cat)
    assert cat2.sky_orientation_adaptive is sky_orient


def test_sky_orientation_adaptive():
    wcs = make_wcs((61, 81), position_angle=60 * u.deg)
    _check_sky_orientation_adaptive(wcs)


@pytest.mark.skipif(not HAS_GWCS, reason='gwcs is required')
def test_sky_orientation_adaptive_gwcs():
    wcs = make_gwcs((61, 81), position_angle=60 * u.deg)
    _check_sky_orientation_adaptive(wcs)


def test_sky_orientation_adaptive_no_wcs(scene):
    cat = make_catalog(scene)
    sky_orient = cat.sky_orientation_adaptive
    assert len(sky_orient) == cat.n_labels
    assert all(value is None for value in sky_orient)
    assert cat[1].sky_orientation_adaptive is None


def test_catalog_adaptive_slicing(scene):
    cat = make_catalog(scene)
    for name in PROPERTY_NAMES:
        getattr(cat, name)
    sliced = cat[1:4]
    fresh = make_catalog(scene)[1:4]
    for name in PROPERTY_NAMES:
        assert_allclose(_value(getattr(sliced, name)),
                        _value(getattr(fresh, name)), rtol=0, atol=0,
                        equal_nan=True, err_msg=name)

    scalar = cat[3]
    assert scalar.isscalar
    for name in PROPERTY_NAMES:
        assert_allclose(_value(getattr(scalar, name)),
                        _value(getattr(cat, name))[3], rtol=0, atol=0,
                        equal_nan=True, err_msg=name)

    fresh_scalar = make_catalog(scene)[3]
    for name in PROPERTY_NAMES:
        assert_allclose(_value(getattr(fresh_scalar, name)),
                        _value(getattr(cat, name))[3], rtol=0, atol=0,
                        equal_nan=True, err_msg=name)
    assert np.ndim(scalar.sigma_adaptive.value) == 0

    # The status and iteration count are first read on the sliced
    # catalog, after the parent cached only the fit. The sliced catalog
    # keeps the kernel output of the parent, so it does not refit.
    parent = make_catalog(scene)
    assert parent.sigma_adaptive is not None
    for index in (slice(2, 6), [5, 2], 3):
        sliced = parent[index]
        assert '_adaptive_moments_batch' in sliced.__dict__
        assert_array_equal(sliced.adaptive_status,
                           cat.adaptive_status[index])
        assert_array_equal(sliced.n_iter_adaptive,
                           cat.n_iter_adaptive[index])
        assert_array_equal(sliced.rho4_adaptive, cat.rho4_adaptive[index])


def test_catalog_adaptive_n_threads(scene):
    cat = make_catalog(scene)
    for n_threads in (2, 4):
        threaded = SourceCatalog(scene['data'], scene['segm'],
                                 error=scene['error'], mask=scene['mask'],
                                 n_threads=n_threads)
        for name in PROPERTY_NAMES:
            assert_allclose(_value(getattr(threaded, name)),
                            _value(getattr(cat, name)), rtol=0, atol=0,
                            equal_nan=True, err_msg=name)


def test_catalog_adaptive_n_threads_detcat(scene):
    """
    Test that the threaded properties of a catalog with a detection
    catalog match the single-threaded ones.
    """
    mask = scene['mask'].copy()
    mask[98:101, 99:102] = True

    def make(n_threads):
        cat_det = SourceCatalog(scene['data'], scene['segm'],
                                mask=scene['mask'], n_threads=n_threads)
        return SourceCatalog(2 * scene['data'], scene['segm'],
                             error=scene['error'], mask=mask,
                             detection_catalog=cat_det,
                             n_threads=n_threads)

    cat = make(1)
    threaded = make(4)
    assert np.any(np.isfinite(cat.flux_adaptive_err))
    for name in PROPERTY_NAMES:
        assert_allclose(_value(getattr(threaded, name)),
                        _value(getattr(cat, name)), rtol=0, atol=0,
                        equal_nan=True, err_msg=name)


def test_catalog_adaptive_detcat(scene):
    data = scene['data']
    segm = scene['segm']
    cat_det = SourceCatalog(data, segm, mask=scene['mask'])
    cat = SourceCatalog(2 * data, segm, mask=scene['mask'],
                        detection_catalog=cat_det)
    fit_names = [name for name in PROPERTY_NAMES
                 if name not in FORCED_NAMES]
    for name in fit_names:
        assert_allclose(_value(getattr(cat, name)),
                        _value(getattr(cat_det, name)), rtol=0, atol=0,
                        equal_nan=True, err_msg=name)
    assert np.any(np.isfinite(cat_det.flux_adaptive))
    assert_allclose(cat.flux_adaptive, 2 * cat_det.flux_adaptive,
                    rtol=1e-12, equal_nan=True)
    # The catalogs have the same mask
    assert_array_equal(cat.masked_fraction_adaptive,
                       cat_det.masked_fraction_adaptive)


def test_catalog_adaptive_detcat_own_mask():
    """
    Test that the forced measurements use the mask and error of the
    catalog, with the fit of the detection catalog.
    """
    cov = np.eye(2) * 9.0
    data = _gaussian_image(cov)
    segm = detect_sources(data, 0.01 * data.max(), n_pixels=10)
    cat_det = SourceCatalog(data, segm)
    mask = np.zeros(data.shape, dtype=bool)
    mask[:, 28:33] = True
    error = np.full(data.shape, 2.0)
    cat = SourceCatalog(data, segm, error=error, mask=mask,
                        detection_catalog=cat_det)

    assert_array_equal(cat.adaptive_status, 0)
    assert_array_equal(cat.covariance_adaptive, cat_det.covariance_adaptive)
    assert cat_det.masked_fraction_adaptive[0] == 0.0
    assert 0.1 < cat.masked_fraction_adaptive[0] < 0.5
    assert cat.flux_adaptive[0] < 0.5 * cat_det.flux_adaptive[0]
    assert np.isnan(cat_det.flux_adaptive_err[0])
    assert 0.0 < cat.flux_adaptive_err[0] < np.inf

    # A source that is completely masked in this catalog still has the
    # aperture of the detection catalog fit
    cat = SourceCatalog(data, segm, mask=segm.data != 0,
                        detection_catalog=cat_det)
    assert_array_equal(cat.adaptive_status, 0)
    aperture = cat.make_adaptive_apertures()[0]
    aperture_det = cat_det.make_adaptive_apertures()[0]
    assert isinstance(aperture, EllipticalAperture)
    assert_allclose(aperture.positions, aperture_det.positions)
    assert aperture.a == aperture_det.a
    assert np.isnan(cat.flux_adaptive[0])
    assert cat.masked_fraction_adaptive[0] > 0.3


def test_catalog_adaptive_detcat_masked_window():
    """
    Test the forced measurements of a source whose weight window is
    completely masked in this catalog, but whose segment is not.

    The source is a compact core on a broad halo, so the segment is
    much larger than the weight window of the fit. No pixel
    contributes to the forced flux, so the flux and its error are NaN.
    """
    yy, xx = np.mgrid[0:121, 0:121]
    r2 = (xx - 60.0)**2 + (yy - 60.0)**2
    data = 1000.0 * np.exp(-r2 / 4.5) + 2.0 * np.exp(-r2 / 450.0)
    segm = detect_sources(data, 0.5, n_pixels=5)
    cat_det = SourceCatalog(data, segm)
    assert_array_equal(cat_det.adaptive_status, 0)

    mask = r2 <= 100.0
    assert not np.all(mask[segm.data != 0])
    error = np.full(data.shape, 0.3)
    cat = SourceCatalog(data, segm, error=error, mask=mask,
                        detection_catalog=cat_det)
    assert_array_equal(cat.adaptive_status, 0)
    assert cat.masked_fraction_adaptive[0] == 1.0
    assert np.isnan(cat.flux_adaptive[0])
    assert np.isnan(cat.flux_adaptive_err[0])
    assert isinstance(cat.make_adaptive_apertures()[0], EllipticalAperture)


def test_catalog_adaptive_not_converged():
    """
    Test that a fit that does not converge has status 2 and NaN
    properties.

    The source has a softened power-law profile with an exponent near
    1. The weighted moments of such a profile are nearly proportional
    to the moments of the weight, so each iteration changes the size by
    only a small factor. The fit would need about 800 iterations to
    converge, which is twice the limit.
    """
    yy, xx = np.mgrid[0:301, 0:301]
    data = ((xx - 150)**2 + (yy - 150)**2 + 0.25) ** -0.50625
    segm = detect_sources(data, 0.2, n_pixels=5)
    cat = SourceCatalog(data, segm)
    assert cat.n_labels == 1
    assert_array_equal(cat.adaptive_status, 2)
    assert_array_equal(cat.n_iter_adaptive, 400)
    for name in PROPERTY_NAMES:
        if name in ('adaptive_status', 'n_iter_adaptive'):
            continue
        assert np.all(np.isnan(_value(getattr(cat, name)))), name
    assert cat.make_adaptive_apertures() == [None]


def _elongated_source():
    """
    Make a Gaussian source with standard deviations of 95 and 9.5
    pixels along the x and y axes.

    Its second moment along x is 9025 pixels**2, which is larger than
    the default limit of 8000.
    """
    cov = np.diag([95.0**2, 9.5**2])
    data = _gaussian_image(cov, shape=(140, 1300), center=(650.3, 70.2),
                           flux=1.0e6)
    segm = detect_sources(data, 0.02 * data.max(), n_pixels=10)
    return data, segm


def test_catalog_adaptive_limit_defaults(scene):
    cat = make_catalog(scene)
    assert cat.adaptive_max_iter == _ADAPTIVE_MAX_ITER == 400
    assert cat.adaptive_max_shift == _ADAPTIVE_MAX_SHIFT == 15.0
    assert cat.adaptive_max_moment == _ADAPTIVE_MAX_MOMENT == 8000.0

    # The limits are recorded in the catalog and table metadata
    for meta in (cat.meta, cat.to_table().meta):
        assert meta['adaptive_max_iter'] == 400
        assert meta['adaptive_max_shift'] == 15.0
        assert meta['adaptive_max_moment'] == 8000.0


def test_catalog_adaptive_max_moment():
    """
    Test that a source larger than the default second moment limit is
    fit when the limit is raised.
    """
    data, segm = _elongated_source()
    cat = SourceCatalog(data, segm)
    assert_array_equal(cat.adaptive_status, 4)
    assert np.all(np.isnan(cat.sigma_adaptive.value))

    cat = SourceCatalog(data, segm, adaptive_max_moment=1.0e4)
    assert cat.adaptive_max_moment == 1.0e4
    assert_array_equal(cat.adaptive_status, 0)
    assert_allclose(cat.semimajor_axis_adaptive.value, 95.0, rtol=1e-5)
    assert_allclose(cat.semiminor_axis_adaptive.value, 9.5, rtol=1e-5)
    assert_allclose(cat.flux_adaptive, 1.0e6, rtol=1e-5)


def test_catalog_adaptive_max_iter():
    """
    Test that the fit stops at the input number of iterations.

    The elongated source needs more than 300 iterations to converge
    from the circular starting weight.
    """
    data, segm = _elongated_source()
    cat = SourceCatalog(data, segm, adaptive_max_moment=1.0e4)
    assert_array_equal(cat.adaptive_status, 0)
    n_iter = int(cat.n_iter_adaptive[0])
    assert 300 < n_iter <= 400

    cat = SourceCatalog(data, segm, adaptive_max_moment=1.0e4,
                        adaptive_max_iter=50)
    assert cat.adaptive_max_iter == 50
    assert_array_equal(cat.adaptive_status, 2)
    assert_array_equal(cat.n_iter_adaptive, 50)

    cat = SourceCatalog(data, segm, adaptive_max_moment=1.0e4,
                        adaptive_max_iter=np.int64(n_iter))
    assert_array_equal(cat.adaptive_status, 0)
    assert_array_equal(cat.n_iter_adaptive, n_iter)


def test_catalog_adaptive_max_shift():
    """
    Test that the fit fails when its center moves farther than the
    input limit.

    The source is a Gaussian with a fainter and smaller Gaussian next
    to it, so the center of the fit is not at the isophotal centroid.
    """
    shape = (101, 101)
    data = (_gaussian_image(np.eye(2) * 16.0, shape=shape,
                            center=(50.3, 49.6))
            + _gaussian_image(np.eye(2) * 4.0, shape=shape,
                              center=(57.3, 49.6), flux=3.0e3))
    segm = detect_sources(data, 0.01 * data.max(), n_pixels=10)
    cat = SourceCatalog(data, segm)
    assert cat.n_labels == 1
    assert_array_equal(cat.adaptive_status, 0)
    drift = np.max(np.abs(cat.centroid_adaptive - cat.centroid))
    assert 0.2 < drift < 15.0

    cat = SourceCatalog(data, segm, adaptive_max_shift=0.5 * drift)
    assert_array_equal(cat.adaptive_status, 3)
    for max_shift in (2.0 * drift, np.inf):
        cat = SourceCatalog(data, segm, adaptive_max_shift=max_shift)
        assert cat.adaptive_max_shift == max_shift
        assert_array_equal(cat.adaptive_status, 0)


@pytest.mark.parametrize(('name', 'value', 'match'), [
    ('adaptive_max_iter', 0,
     r'must be an integer in the range \[1, 2147483647\]'),
    ('adaptive_max_iter', -3,
     r'must be an integer in the range \[1, 2147483647\]'),
    ('adaptive_max_iter', 2**31,
     r'must be an integer in the range \[1, 2147483647\]'),
    ('adaptive_max_shift', 0.0, 'must be a positive number'),
    ('adaptive_max_shift', -15.0, 'must be a positive number'),
    ('adaptive_max_shift', np.nan, 'must be a positive number'),
    ('adaptive_max_moment', 0.0, 'must be a finite positive number'),
    ('adaptive_max_moment', np.inf, 'must be a finite positive number'),
    ('adaptive_max_moment', np.nan, 'must be a finite positive number'),
])
def test_catalog_adaptive_limits_invalid(scene, name, value, match):
    with pytest.raises(ValueError, match=f'{name} {match}'):
        SourceCatalog(scene['data'], scene['segm'], **{name: value})


@pytest.mark.parametrize(('name', 'value'), [
    ('adaptive_max_shift', '15'),
    ('adaptive_max_shift', True),
    ('adaptive_max_shift', 15.0 * u.pix),
    ('adaptive_max_shift', (15.0, 15.0)),
    ('adaptive_max_moment', None),
    ('adaptive_max_moment', 8000j),
])
def test_catalog_adaptive_limits_type(scene, name, value):
    with pytest.raises(TypeError, match=f'{name} must be a real number'):
        SourceCatalog(scene['data'], scene['segm'], **{name: value})


@pytest.mark.parametrize('value', [400.0, True, np.True_, None])
def test_catalog_adaptive_max_iter_type(scene, value):
    match = 'adaptive_max_iter must be an integer'
    with pytest.raises(TypeError, match=match):
        SourceCatalog(scene['data'], scene['segm'], adaptive_max_iter=value)


def test_catalog_adaptive_max_iter_limit():
    """
    Test that the largest valid ``adaptive_max_iter`` is accepted by
    the kernel, which takes it as a C int.
    """
    assert _ADAPTIVE_MAX_ITER_LIMIT == 2**31 - 1
    cat = _single_source_catalog(_gaussian_image(np.eye(2) * 9.0),
                                 adaptive_max_iter=_ADAPTIVE_MAX_ITER_LIMIT)
    assert cat.adaptive_max_iter == _ADAPTIVE_MAX_ITER_LIMIT
    assert_array_equal(cat.adaptive_status, 0)


def test_catalog_adaptive_limits_detcat_and_slicing(scene):
    """
    Test that the limits are those of the detection catalog, if input,
    and that a sliced catalog keeps them.
    """
    limits = {'adaptive_max_iter': 5, 'adaptive_max_shift': 3.0,
              'adaptive_max_moment': 50.0}
    cat_det = SourceCatalog(scene['data'], scene['segm'], **limits)
    cat = SourceCatalog(2 * scene['data'], scene['segm'],
                        detection_catalog=cat_det, adaptive_max_iter=9)
    for obj in (cat_det, cat, cat[1:4], cat[2], cat_det[[0, 3]]):
        for name, value in limits.items():
            assert getattr(obj, name) == value

        if not obj.isscalar:
            tbl = obj.to_table(columns=['label', 'sigma_adaptive'])
            for name, value in limits.items():
                assert obj.meta[name] == value
                assert tbl.meta[name] == value

    # The fits stop at the limit of the detection catalog
    assert np.any(cat_det.adaptive_status == 2)
    assert cat_det.n_iter_adaptive.max() == 5
    assert_array_equal(cat.adaptive_status, cat_det.adaptive_status)
    assert_array_equal(cat[1:4].n_iter_adaptive,
                       cat_det.n_iter_adaptive[1:4])


def test_catalog_flux_adaptive_err():
    """
    Test the flux error of a well-sampled Gaussian with a constant
    error.

    With the weight held fixed, the error is ``2 * error * sqrt(pi) *
    sigma_adaptive``. The response of the fitted weight to the noise
    makes the error sqrt(2) times larger. The centroid error variance
    along ``x`` is ``8 * pi * error**2 * sqrt(det(M)) * Mxx /
    flux**2``.
    """
    cov = np.array([[9.0, 2.0], [2.0, 5.0]])
    data = _gaussian_image(cov)
    segm = detect_sources(data, 0.01 * data.max(), n_pixels=10)
    cat = SourceCatalog(data, segm)
    assert np.all(np.isnan(cat.flux_adaptive_err))

    error = np.full(data.shape, 0.7)
    cat = SourceCatalog(data, segm, error=error)
    fixed = 2.0 * 0.7 * np.sqrt(np.pi) * cat.sigma_adaptive.value
    assert_allclose(cat.flux_adaptive_err, np.sqrt(2.0) * fixed, rtol=1e-6)
    fit_cov = cat.covariance_adaptive[0].value
    var = (8.0 * np.pi * 0.7**2 * np.sqrt(np.linalg.det(fit_cov))
           * np.diag(fit_cov) / cat.flux_adaptive[0]**2)
    assert_allclose(cat.centroid_adaptive_err[0], np.sqrt(var), rtol=1e-6)

    # With a detection catalog, the weight is held fixed
    cat_det = SourceCatalog(data, segm)
    cat2 = SourceCatalog(data, segm, error=error, detection_catalog=cat_det)
    assert_allclose(cat2.flux_adaptive_err, fixed, rtol=1e-6)

    cat = SourceCatalog(data * u.Jy, segm, error=error * u.Jy)
    assert cat.flux_adaptive_err.unit == u.Jy
    assert_allclose(cat.flux_adaptive_err.value, np.sqrt(2.0) * fixed,
                    rtol=1e-6)
    scalar = cat[0]
    assert scalar.flux_adaptive_err.unit == u.Jy
    assert np.ndim(scalar.flux_adaptive_err.value) == 0


def test_catalog_centroid_adaptive_err_covariance():
    """
    Test the centroid error covariance of a well-sampled, tilted
    Gaussian with a constant error.

    The covariance is ``8 * pi * error**2 * sqrt(det(M)) * M /
    flux**2``, so its off-diagonal element is nonzero.
    """
    cov = np.array([[9.0, 2.0], [2.0, 5.0]])
    data = _gaussian_image(cov)
    segm = detect_sources(data, 0.01 * data.max(), n_pixels=10)
    cat = SourceCatalog(data, segm)
    assert np.all(np.isnan(cat.centroid_adaptive_err_covariance))
    assert np.all(np.isnan(cat.centroid_adaptive_err_covariance_xy))

    cat = SourceCatalog(data, segm, error=np.full(data.shape, 0.7))
    fit_cov = cat.covariance_adaptive[0].value
    expected = (8.0 * np.pi * 0.7**2 * np.sqrt(np.linalg.det(fit_cov))
                * fit_cov / cat.flux_adaptive[0]**2)
    err_cov = cat.centroid_adaptive_err_covariance
    assert err_cov.shape == (1, 2, 2)
    assert_allclose(err_cov[0], expected, rtol=1e-6)
    assert_allclose(np.diagonal(err_cov, axis1=1, axis2=2),
                    cat.centroid_adaptive_err**2)
    assert_allclose(cat.centroid_adaptive_err_covariance_xy,
                    err_cov[:, 0, 1])
    assert cat.centroid_adaptive_err_covariance_xy[0] > 0

    single = cat[0]
    assert single.centroid_adaptive_err_covariance.shape == (2, 2)
    assert (single.centroid_adaptive_err_covariance_xy
            == err_cov[0, 0, 1])

    columns = ['label', 'centroid_adaptive_err_covariance_xy']
    tbl = cat.to_table(columns=columns)
    assert tbl.colnames == columns
    assert_allclose(tbl['centroid_adaptive_err_covariance_xy'],
                    err_cov[:, 0, 1])


def test_catalog_centroid_adaptive_err(scene):
    cat = make_catalog(scene)
    err = cat.centroid_adaptive_err
    assert err.shape == (cat.n_labels, 2)
    # The scene has a nonfinite error inside one source, which gives
    # NaN errors, as for flux_adaptive_err
    good = np.isfinite(cat.flux_adaptive_err)
    assert np.count_nonzero(good) == cat.n_labels - 1
    assert np.all(err[good] > 0)
    assert np.all(np.isnan(err[~good]))
    assert_array_equal(cat.x_centroid_adaptive_err, err[:, 0])
    assert_array_equal(cat.y_centroid_adaptive_err, err[:, 1])
    assert_allclose(cat[1].centroid_adaptive_err, err[1])

    # The errors scale with the input error
    cat2 = SourceCatalog(scene['data'], scene['segm'], mask=scene['mask'],
                         error=2.0 * scene['error'])
    assert_allclose(cat2.centroid_adaptive_err, 2.0 * err, rtol=1e-12)

    # No error input
    cat3 = make_catalog(scene, with_error=False)
    assert np.all(np.isnan(cat3.centroid_adaptive_err))

    # A detection catalog supplies the errors
    cat4 = SourceCatalog(2.0 * scene['data'], scene['segm'],
                         error=3.0 * scene['error'], detection_catalog=cat)
    assert cat4.centroid_adaptive_err is err
    assert (cat4.centroid_adaptive_err_covariance
            is cat.centroid_adaptive_err_covariance)
    assert (cat4.centroid_adaptive_err_covariance_xy
            is cat.centroid_adaptive_err_covariance_xy)


def _check_sky_centroid_adaptive_err(wcs, scene):
    """
    Check the sky errors of the adaptive moments centroids against the
    transport of their pixel error covariance.
    """
    cat = SourceCatalog(scene['data'], scene['segm'], mask=scene['mask'],
                        error=scene['error'], wcs=wcs)
    sky_err = cat.sky_centroid_adaptive_err
    assert sky_err.unit == u.arcsec
    assert sky_err.shape == (cat.n_labels, 2)
    sky_cov = cat.sky_centroid_adaptive_err_covariance
    assert sky_cov.unit == u.arcsec**2
    expected = cat._sky_covariance(cat.centroid_adaptive_err_covariance,
                                   cat.centroid_adaptive)
    assert_allclose(sky_cov, expected)
    assert_allclose(sky_err**2, np.diagonal(sky_cov, axis1=1, axis2=2))
    assert_array_equal(cat.sky_centroid_adaptive_err_covariance_lon_lat,
                       sky_cov[:, 0, 1])
    good = np.isfinite(cat.flux_adaptive_err)
    assert np.all(sky_err[good] > 0)
    assert_array_equal(cat.sky_centroid_adaptive_lon_err, sky_err[:, 0])
    assert_array_equal(cat.sky_centroid_adaptive_lat_err, sky_err[:, 1])

    # A detection catalog supplies the errors
    cat2 = SourceCatalog(2.0 * scene['data'], scene['segm'],
                         detection_catalog=cat)
    assert cat2.sky_centroid_adaptive_err is sky_err
    assert cat2.sky_centroid_adaptive_err_covariance is sky_cov
    assert (cat2.sky_centroid_adaptive_err_covariance_lon_lat
            is cat.sky_centroid_adaptive_err_covariance_lon_lat)

    # No error input gives NaN sky covariances
    cat3 = SourceCatalog(scene['data'], scene['segm'], mask=scene['mask'],
                         wcs=wcs)
    for name in ('sky_centroid_adaptive_err_covariance',
                 'sky_centroid_adaptive_err_covariance_lon_lat'):
        value = getattr(cat3, name)
        assert value.unit == u.arcsec**2
        assert np.all(np.isnan(value))


def test_sky_centroid_adaptive_err(scene):
    wcs = make_wcs(scene['data'].shape, position_angle=60 * u.deg)
    _check_sky_centroid_adaptive_err(wcs, scene)


@pytest.mark.skipif(not HAS_GWCS, reason='gwcs is required')
def test_sky_centroid_adaptive_err_gwcs(scene):
    wcs = make_gwcs(scene['data'].shape, position_angle=60 * u.deg)
    _check_sky_centroid_adaptive_err(wcs, scene)


def test_sky_centroid_adaptive_err_no_wcs(scene):
    cat = make_catalog(scene)
    for name in ('sky_centroid_adaptive_err', 'sky_centroid_adaptive_lon_err',
                 'sky_centroid_adaptive_lat_err',
                 'sky_centroid_adaptive_err_covariance',
                 'sky_centroid_adaptive_err_covariance_lon_lat'):
        values = getattr(cat, name)
        assert len(values) == cat.n_labels
        assert all(value is None for value in values)
    assert cat[1].sky_centroid_adaptive_err is None


def test_catalog_adaptive_local_bkg():
    cov = np.array([[4.0, 0.0], [0.0, 4.0]])
    shape = (81, 81)
    center = (40.0, 40.0)
    clean = _gaussian_image(cov, shape=shape, center=center, flux=1000.0)
    data = clean + 10.0
    segm = detect_sources(clean, 2.0, n_pixels=10)
    ref = SourceCatalog(clean, segm).sigma_adaptive.value
    with_bkg = SourceCatalog(data, segm, local_bkg_width=10)
    no_bkg = SourceCatalog(data, segm, local_bkg_width=0)
    assert_allclose(with_bkg.sigma_adaptive.value, ref, rtol=0.01)
    assert np.all(np.abs(no_bkg.sigma_adaptive.value / ref - 1) > 0.05)


def test_catalog_nan_local_bkg():
    cov = np.array([[4.0, 0.0], [0.0, 4.0]])
    data = _gaussian_image(cov, shape=(81, 81), center=(40.0, 40.0))
    segm = detect_sources(data, 0.3, n_pixels=10)
    cat_det = SourceCatalog(data, segm, local_bkg_width=5)

    # A fully masked source has a NaN local background and a NaN
    # centroid, so the fit is skipped
    mask = segm.data != 0
    cat = SourceCatalog(data, segm, mask=mask, local_bkg_width=5)
    assert np.all(np.isnan(cat._local_background))
    assert_array_equal(cat.adaptive_status, 7)
    assert np.all(np.isnan(cat.sigma_adaptive.value))
    assert np.all(np.isnan(cat.flux_adaptive))

    # The detection catalog fit is finite, but the forced flux uses
    # the NaN local background of this catalog
    cat = SourceCatalog(data, segm, mask=mask, local_bkg_width=5,
                        detection_catalog=cat_det)
    assert_array_equal(cat.adaptive_status, 0)
    assert np.all(np.isfinite(cat.sigma_adaptive.value))
    assert np.all(np.isnan(cat.flux_adaptive))


def test_catalog_units_detcat_local_bkg(scene):
    data = scene['data']
    segm = scene['segm']
    cat_det = SourceCatalog(data, segm, local_bkg_width=5)
    cat = SourceCatalog(data * u.Jy, segm, detection_catalog=cat_det,
                        local_bkg_width=5)
    assert cat.flux_adaptive.unit == u.Jy
    assert cat.sigma_adaptive.unit == u.pix
    assert cat.orientation_adaptive.unit == u.deg
    assert cat.covariance_adaptive.unit == u.pix**2
    assert cat.semimajor_axis_adaptive.unit == u.pix
    assert np.any(np.isfinite(cat.flux_adaptive.value))
    scalar = cat[3]
    assert scalar.isscalar
    assert scalar.flux_adaptive.unit == u.Jy
    assert_allclose(scalar.flux_adaptive.value, cat.flux_adaptive[3].value)


def test_catalog_adaptive_detcat_local_bkg(scene):
    """
    Test the forced flux with a local background and a detection
    catalog.

    The data are the detection data scaled by 2 with a constant
    pedestal added. The local background of the catalog removes the
    pedestal, so the forced flux is twice the flux of the detection
    catalog.
    """
    data = scene['data']
    segm = scene['segm']
    cat_det = SourceCatalog(data, segm, local_bkg_width=5)
    flux_det = cat_det.flux_adaptive
    assert np.all(np.isfinite(flux_det))

    cat = SourceCatalog(2 * data + 7, segm, detection_catalog=cat_det,
                        local_bkg_width=5)
    assert_allclose(cat.flux_adaptive, 2 * flux_det, rtol=1e-10)

    # Without the local background, the pedestal is part of the flux
    cat = SourceCatalog(2 * data + 7, segm, detection_catalog=cat_det)
    assert np.all(cat.flux_adaptive > 2.5 * flux_det)


def test_adaptive_not_triggered_by_defaults(scene):
    cat = make_catalog(scene)
    cat.to_table()
    assert cat.flags is not None
    assert '_adaptive_moments_batch' not in cat.__dict__
    assert '_adaptive_moments_results' not in cat.__dict__
    assert '_adaptive_flux_results' not in cat.__dict__
    assert not set(PROPERTY_NAMES) & set(cat.default_columns)


def test_adaptive_to_table(scene):
    cat = make_catalog(scene)
    tbl = cat.to_table(columns=['label', 'sigma_adaptive', 'e1_adaptive',
                                'flux_adaptive', 'adaptive_status'])
    assert tbl.colnames == ['label', 'sigma_adaptive', 'e1_adaptive',
                            'flux_adaptive', 'adaptive_status']
    assert tbl['sigma_adaptive'].unit == u.pix
    assert tbl['e1_adaptive'].unit is None
    assert tbl['flux_adaptive'].unit is None
    assert tbl['adaptive_status'].dtype.kind == 'i'
    assert_allclose(tbl['sigma_adaptive'].value, cat.sigma_adaptive.value,
                    equal_nan=True)


def _check_adaptive_aperture(aperture, cat, index, scale):
    assert isinstance(aperture, EllipticalAperture)
    assert_allclose(aperture.positions, cat.centroid_adaptive[index])
    assert_allclose(aperture.a,
                    scale * cat.semimajor_axis_adaptive[index].value)
    assert_allclose(aperture.b,
                    scale * cat.semiminor_axis_adaptive[index].value)
    assert_allclose(u.Quantity(aperture.theta, u.rad).to_value(u.deg),
                    cat.orientation_adaptive[index].value)


def test_make_adaptive_apertures(scene):
    cat = make_catalog(scene)
    apertures = cat.make_adaptive_apertures()
    assert len(apertures) == cat.n_labels
    for i, aperture in enumerate(apertures):
        _check_adaptive_aperture(aperture, cat, i, 1.0)

    apertures = cat.make_adaptive_apertures(scale=2.5)
    for i, aperture in enumerate(apertures):
        _check_adaptive_aperture(aperture, cat, i, 2.5)

    scalar = cat[3]
    aperture = scalar.make_adaptive_apertures(scale=2.0)
    _check_adaptive_aperture(aperture, cat, 3, 2.0)


def test_make_adaptive_apertures_failed_fit():
    cov = np.array([[4.0, 0.0], [0.0, 4.0]])
    data = _gaussian_image(cov, shape=(81, 81), center=(40.0, 40.0))
    segm = detect_sources(data, 0.3, n_pixels=10)
    cat = SourceCatalog(data, segm, mask=segm.data != 0)
    assert_array_equal(cat.adaptive_status, 7)
    assert cat.make_adaptive_apertures() == [None]


def test_make_adaptive_apertures_detcat(scene):
    data = scene['data']
    segm = scene['segm']
    cat_det = SourceCatalog(data, segm, mask=scene['mask'])
    cat = SourceCatalog(2 * data, segm, mask=scene['mask'],
                        detection_catalog=cat_det)
    for aperture, aperture_det in zip(cat.make_adaptive_apertures(),
                                      cat_det.make_adaptive_apertures(),
                                      strict=True):
        assert aperture.positions.tolist() == aperture_det.positions.tolist()
        assert aperture.a == aperture_det.a
        assert aperture.b == aperture_det.b


@pytest.mark.parametrize(('scale', 'error', 'match'), [
    (0.0, ValueError, 'scale must be a finite positive number'),
    (-1.0, ValueError, 'scale must be a finite positive number'),
    (np.nan, ValueError, 'scale must be a finite positive number'),
    (np.inf, ValueError, 'scale must be a finite positive number'),
    (np.array([1.0, 2.0]), TypeError, 'scale must be a real number'),
    ('a', TypeError, 'scale must be a real number'),
    (None, TypeError, 'scale must be a real number'),
    (True, TypeError, 'scale must be a real number'),
    (np.complex128(2 + 3j), TypeError, 'scale must be a real number'),
    (2.0 * u.pix, TypeError, 'scale must be a real number'),
    (2.0 * u.dimensionless_unscaled, TypeError,
     'scale must be a real number'),
])
def test_make_adaptive_apertures_invalid_scale(scene, scale, error, match):
    cat = make_catalog(scene)
    with pytest.raises(error, match=match):
        cat.make_adaptive_apertures(scale=scale)
    with pytest.raises(error, match=match):
        cat.plot_adaptive_apertures(scale=scale)


@pytest.mark.parametrize('scale', [2, 2.0, np.float32(2.0), np.int64(2),
                                   np.array(2.0)])
def test_make_adaptive_apertures_scale_types(scene, scale):
    cat = make_catalog(scene)[1]
    aperture = cat.make_adaptive_apertures(scale=scale)
    assert_allclose(aperture.a, 2.0 * cat.semimajor_axis_adaptive.value)


def test_adaptive_apertures_keyword_only(scene):
    cat = make_catalog(scene)
    with pytest.raises(TypeError):
        cat.make_adaptive_apertures(2.0)
    with pytest.raises(TypeError):
        cat.plot_adaptive_apertures(2.0)


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
def test_plot_adaptive_apertures_origin(scene):
    """
    Test that plot_adaptive_apertures shifts the apertures by -origin.
    """
    origin = (10.5, -3.0)
    cat = make_catalog(scene)[3]
    patch = cat.plot_adaptive_apertures()
    patch_shifted = cat.plot_adaptive_apertures(origin=origin)
    assert_allclose(patch_shifted.center, np.array(patch.center) - origin)


@pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
def test_plot_adaptive_apertures(scene):
    # matplotlib is an optional dependency
    from matplotlib.patches import Patch

    cat = make_catalog(scene)
    patches = cat.plot_adaptive_apertures(scale=2.0, color='red')
    assert isinstance(patches, list)
    assert len(patches) == cat.n_labels
    for patch in patches:
        assert isinstance(patch, Patch)

    patch = cat[3].plot_adaptive_apertures()
    assert isinstance(patch, Patch)

    # Failed fits are not plotted
    cov = np.array([[4.0, 0.0], [0.0, 4.0]])
    data = _gaussian_image(cov, shape=(81, 81), center=(40.0, 40.0))
    segm = detect_sources(data, 0.3, n_pixels=10)
    failed = SourceCatalog(data, segm, mask=segm.data != 0)
    assert failed.plot_adaptive_apertures() == []


def test_masked_fraction_adaptive():
    cov = np.eye(2) * 4.0
    interior = _single_source_catalog(_gaussian_image(cov))
    assert_array_equal(interior.masked_fraction_adaptive, 0.0)

    # A source whose 3-sigma ellipse extends past the image edge
    edge = _single_source_catalog(_gaussian_image(cov, center=(3.0, 30.0)))
    assert edge.adaptive_status == 1
    assert 0.0 < edge.masked_fraction_adaptive[0] < 1.0

    # Masked pixels inside the 3-sigma ellipse
    data = _gaussian_image(cov)
    mask = np.zeros(data.shape, dtype=bool)
    mask[:, 26:29] = True
    masked = _single_source_catalog(data, mask=mask)
    assert masked.adaptive_status == 0
    assert 0.0 < masked.masked_fraction_adaptive[0] < 1.0

    # A failed fit
    segm = detect_sources(data, 0.3, n_pixels=10)
    failed = SourceCatalog(data, segm, mask=segm.data != 0)
    assert np.all(np.isnan(failed.masked_fraction_adaptive))


def test_n_iter_adaptive(scene):
    cat = make_catalog(scene)
    n_iter = cat.n_iter_adaptive
    assert n_iter.dtype.kind == 'i'
    converged = cat.adaptive_status <= 1
    assert np.all(n_iter[converged] > 0)
    assert np.all(n_iter <= 400)

    cov = np.eye(2) * 4.0
    data = _gaussian_image(cov)
    segm = detect_sources(data, 0.3, n_pixels=10)
    skipped = SourceCatalog(data, segm, mask=segm.data != 0)
    assert_array_equal(skipped.adaptive_status, 7)
    assert_array_equal(skipped.n_iter_adaptive, 0)
