# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the batch adaptive-moments Cython drivers.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from numpy.testing import assert_allclose

from photutils.aperture._segmentation import SEG_METHOD_CODES
from photutils.segmentation._batch_catalog import (
    batch_adaptive_flux, batch_adaptive_masked_fraction,
    batch_adaptive_moments)
from photutils.segmentation.catalog import (_ADAPTIVE_MAX_ITER,
                                            _ADAPTIVE_MAX_MOMENT,
                                            _ADAPTIVE_MAX_SHIFT)
from photutils.segmentation.tests._batch_scene import (make_batch_scene,
                                                       make_catalog,
                                                       make_gaussian_image)
from photutils.utils._moments import (ADAPTIVE_MONOMIALS,
                                      adaptive_moments_errors)

# GalSim 2.8.5 galsim.hsm.FindAdaptiveMom results for the images made by
# _make_reference_image, with guess_sig=3.0 and the guess centroid
# (31.7, 32.4) on a galsim.Image with xmin=0 and ymin=0. GalSim stores
# sigma, e1, e2, and amp as float32. The n_iter values are GalSim's
# moments_n_iter.
GALSIM_REFERENCE = {
    'gauss': {
        'centroid': (31.699999999999992, 32.4),
        'sigma': 2.530439615249634,
        'e1': 0.2857142984867096,
        'e2': 0.2857142984867096,
        'amp': 1000.0,
        'rho4': 2.000000000052365,
        'n_iter': 6,
    },
    'exponential': {
        'centroid': (31.699325156249106, 32.398964241004414),
        'sigma': 2.260683298110962,
        'e1': 0.23492027819156647,
        'e2': 0.40774208307266235,
        'amp': 950.9765625,
        'rho4': 2.3426181814446214,
        'n_iter': 15,
    },
    'noisy': {
        'centroid': (31.701998535185346, 32.41610244807543),
        'sigma': 2.5276496410369873,
        'e1': 0.28374019265174866,
        'e2': 0.2883770167827606,
        'amp': 999.5748291015625,
        'rho4': 1.975001747160958,
        'n_iter': 7,
    },
}


def _make_reference_image(name):
    """
    Make the GalSim reference images.

    ``GALSIM_REFERENCE`` was made by running GalSim 2.8.5
    ``galsim.hsm.FindAdaptiveMom`` on these images, wrapped as
    ``galsim.Image(array, xmin=0, ymin=0)``, with ``guess_sig=3.0``,
    ``guess_centroid=galsim.PositionD(31.7, 32.4)``, and the default
    ``HSMParams``.
    """
    xcen, ycen = 31.7, 32.4
    if name == 'exponential':
        yy, xx = np.mgrid[0:64, 0:64].astype(float)
        dx = xx - xcen
        dy = yy - ycen
        theta = np.deg2rad(30.0)
        q = 0.6
        u = dx * np.cos(theta) + dy * np.sin(theta)
        v = -dx * np.sin(theta) + dy * np.cos(theta)
        r = np.sqrt(u**2 + (v / q) ** 2)
        return 50.0 * np.exp(-r / 2.5)

    data = make_gaussian_image((64, 64), xcen, ycen,
                               [[9.0, 2.0], [2.0, 5.0]], 1000.0)
    if name == 'noisy':
        data = data + np.random.default_rng(42).normal(0, 0.5, (64, 64))
    return data


def _stack(result):
    """
    Stack the (moments, status, n_iter) outputs of
    batch_adaptive_moments into rows of ``(x, y, mxx, myy, mxy, rho4,
    status, n_iter)``.
    """
    return np.column_stack(result)


def _fit(data, *, segm=None, mask=None, labels=(1,), xcen0, ycen0,
         sigma0, local_bkg=0.0, seg_method=0,
         max_iter=_ADAPTIVE_MAX_ITER, max_shift=_ADAPTIVE_MAX_SHIFT,
         max_moment=_ADAPTIVE_MAX_MOMENT):
    """
    Run batch_adaptive_moments with C-contiguous inputs and return the
    stacked rows (see _stack).
    """
    data = np.ascontiguousarray(data)
    if segm is None:
        segm = np.ones(data.shape, dtype=np.intp)
    if mask is None:
        mask = np.zeros(data.shape, dtype=np.uint8)
    labels = np.ascontiguousarray(np.atleast_1d(labels), dtype=np.intp)
    n_sources = len(labels)

    def per_source(value):
        return np.ascontiguousarray(
            np.broadcast_to(np.asarray(value, dtype=float), n_sources))

    return _stack(batch_adaptive_moments(
        data, mask=np.ascontiguousarray(mask, dtype=np.uint8),
        segm=np.ascontiguousarray(segm, dtype=np.intp), labels=labels,
        xcen0=per_source(xcen0), ycen0=per_source(ycen0),
        sigma0=per_source(sigma0), local_bkg=per_source(local_bkg),
        skip=np.zeros(n_sources, dtype=np.uint8), seg_method=seg_method,
        max_iter=max_iter, max_shift=max_shift, max_moment=max_moment))


def _forced(data, row, *, error=None, mask=None, segm=None, mirror=None,
            local_bkg=0.0, seg_method=0):
    """
    Run batch_adaptive_flux for one source with the (x, y, mxx, myy,
    mxy) of a fit row and return its row of the flux, the flux error
    with the weight held fixed, and the 30 error sums.

    The mirror center is the fit center unless ``mirror`` is input.
    """
    data = np.ascontiguousarray(data)
    if mask is None:
        mask = np.zeros(data.shape, dtype=np.uint8)
    if segm is None:
        segm = np.ones(data.shape, dtype=np.intp)
    if mirror is None:
        mirror = row[:2]

    def one(value):
        return np.array([value], dtype=float)

    return batch_adaptive_flux(
        data, error=error, mask=mask,
        segm=np.ascontiguousarray(segm, dtype=np.intp),
        labels=np.array([1], dtype=np.intp), xcen=one(row[0]),
        ycen=one(row[1]), mxx=one(row[2]), myy=one(row[3]),
        mxy=one(row[4]), xmirror=one(mirror[0]), ymirror=one(mirror[1]),
        local_bkg=one(local_bkg), seg_method=seg_method)[0]


def _flux_and_err(data, row, **kwargs):
    """
    Return the flux of _forced and its error with the weight held
    fixed, ``2 * sqrt(sum((W * error)**2))``.
    """
    return _forced(data, row, **kwargs)[:2]


def _flux(data, row, **kwargs):
    """
    Return the scalar flux of _flux_and_err.
    """
    return _flux_and_err(data, row, **kwargs)[0]


def _e1e2(row):
    mxx, myy, mxy = row[2], row[3], row[4]
    return (mxx - myy) / (mxx + myy), 2 * mxy / (mxx + myy)


@pytest.mark.parametrize('name', ['gauss', 'exponential', 'noisy'])
def test_galsim_reference(name):
    ref = GALSIM_REFERENCE[name]
    row = _fit(_make_reference_image(name), xcen0=31.7, ycen0=32.4,
               sigma0=3.0)[0]
    x, y, mxx, myy, mxy, rho4, status, n_iter = row
    assert status == 0
    assert n_iter == ref['n_iter']
    assert_allclose((x, y), ref['centroid'], atol=1e-5)
    assert_allclose((mxx * myy - mxy**2) ** 0.25, ref['sigma'], rtol=1e-5)
    assert_allclose((mxx - myy) / (mxx + myy), ref['e1'], atol=1e-5)
    assert_allclose(2 * mxy / (mxx + myy), ref['e2'], atol=1e-5)
    assert_allclose(rho4, ref['rho4'], rtol=1e-5)
    flux = _flux(_make_reference_image(name), row)
    assert_allclose(flux, ref['amp'], rtol=1e-5)


def test_gaussian_recovery():
    """
    Test that a noiseless Gaussian recovers its covariance, center,
    rho4, and flux.
    """
    xcen, ycen = 30.3, 33.6
    data = make_gaussian_image((64, 64), xcen, ycen,
                               [[16.0, 3.0], [3.0, 9.0]], 500.0)
    row = _fit(data, xcen0=31.0, ycen0=33.0, sigma0=3.0)[0]
    assert row[6] == 0
    assert_allclose(row[2:5], (16.0, 9.0, 3.0), rtol=1e-4)
    assert_allclose(row[0:2], (xcen, ycen), atol=1e-5)
    assert_allclose(row[5], 2.0, atol=1e-3)
    assert_allclose(_flux(data, row), 500.0, rtol=1e-4)


def test_rotation():
    """
    Test that rotating the source rotates the distortion.

    The sources are centered on a pixel so that the 90 degree rotation
    is exact on the pixel grid.
    """
    shape = (64, 64)
    cov = np.array([[12.0, 2.5], [2.5, 6.0]])
    rot90 = np.array([[0.0, -1.0], [1.0, 0.0]])
    rows = [_fit(make_gaussian_image(shape, 32.0, 32.0, c, 100.0),
                 xcen0=32.0, ycen0=32.0, sigma0=3.0)[0]
            for c in (cov, rot90 @ cov @ rot90.T)]
    assert rows[0][6] == 0
    assert rows[1][6] == 0
    e1, e2 = _e1e2(rows[0])
    e1_rot, e2_rot = _e1e2(rows[1])
    assert abs(e2) > 0.05
    assert_allclose((e1_rot, e2_rot), (-e1, -e2), atol=1e-8)

    cov = np.diag([12.0, 6.0])
    angle = np.deg2rad(45.0)
    rot45 = np.array([[np.cos(angle), -np.sin(angle)],
                      [np.sin(angle), np.cos(angle)]])
    rows = [_fit(make_gaussian_image(shape, 32.0, 32.0, c, 100.0),
                 xcen0=32.0, ycen0=32.0, sigma0=3.0)[0]
            for c in (cov, rot45 @ cov @ rot45.T)]
    e1, e2 = _e1e2(rows[0])
    e1_rot, e2_rot = _e1e2(rows[1])
    assert_allclose(e2, 0.0, atol=1e-6)
    assert_allclose(e1_rot, 0.0, atol=1e-6)
    assert_allclose(abs(e2_rot), abs(e1), atol=1e-6)


def _status_case(case):
    """
    Build the inputs of a test_status_codes case.

    The ``delta`` case is a single bright pixel at the starting center.
    The weighted covariance is then zero, so every iteration shrinks
    ``M`` by the maximum step until it becomes singular (status 6).

    The ``drift`` case starts far from a compact source with a wide
    weight. Each iteration moves the center toward the source by the
    maximum step, so the total drift exceeds 15 pixels before the fit
    converges (status 3).

    The ``huge`` case is a flat image. The weighted covariance of a
    flat image is about ``M``, so every iteration grows ``M`` by the
    maximum step until it exceeds 8000 pixels**2 (status 4). The image
    is large enough that the window is never clipped.

    The ``clipped`` case is a source 3 pixels from the left image edge.
    The fit converges, but the weight window extends past the edge
    (status 1).
    """
    gauss = _make_reference_image('gauss')
    kwargs = {'xcen0': 31.7, 'ycen0': 32.4, 'sigma0': 3.0}
    delta = np.zeros((64, 64))
    delta[32, 32] = 100.0
    cases = {
        'converged': lambda: (gauss, kwargs),
        'not_converged': lambda: (gauss, {'xcen0': 28.0, 'ycen0': 35.0,
                                          'sigma0': 1.5, 'max_iter': 3}),
        'skipped': lambda: (gauss, {**kwargs, 'xcen0': np.nan}),
        'all_masked': lambda: (gauss, {**kwargs, 'mask': np.ones(
            gauss.shape, np.uint8)}),
        'negative': lambda: (-gauss, kwargs),
        'delta': lambda: (delta, {'xcen0': 32.0, 'ycen0': 32.0,
                                  'sigma0': 2.0}),
        'drift': lambda: (make_gaussian_image((128, 128), 10.0, 10.0,
                                              np.eye(2) * 4.0, 100.0),
                          {'xcen0': 60.0, 'ycen0': 60.0, 'sigma0': 20.0}),
        'huge': lambda: (np.ones((1000, 1000)),
                         {'xcen0': 500.0, 'ycen0': 500.0, 'sigma0': 50.0}),
        'clipped': lambda: (make_gaussian_image((64, 64), 3.0, 32.0,
                                                np.eye(2) * 4.0, 100.0),
                            {'xcen0': 3.0, 'ycen0': 32.0, 'sigma0': 2.0}),
    }
    return cases[case]()


@pytest.mark.parametrize(('case', 'expected'),
                         [('converged', 0), ('clipped', 1),
                          ('not_converged', 2), ('drift', 3), ('huge', 4),
                          ('all_masked', 5), ('negative', 5), ('delta', 6),
                          ('skipped', 7)])
def test_status_codes(case, expected):
    data, kwargs = _status_case(case)
    row = _fit(data, **kwargs)[0]
    assert row[6] == expected
    if expected in (0, 1):
        assert np.all(np.isfinite(row[:6]))
        assert row[7] > 0
    else:
        assert np.all(np.isnan(row[:6]))
    if expected == 2:
        assert row[7] == 3
    if expected == 7:
        assert row[7] == 0


def test_fit_limits():
    """
    Test that the iteration, centroid drift, and second moment limits
    are those input.

    The fit starts 3.7 pixels from the source in ``x``, with a second
    moment of 2.25 pixels**2, and converges to second moments of up to
    9 pixels**2.
    """
    data = _make_reference_image('gauss')
    kwargs = {'xcen0': 28.0, 'ycen0': 35.0, 'sigma0': 1.5}
    row = _fit(data, **kwargs)[0]
    assert row[6] == 0
    assert row[7] > 3
    assert abs(row[0] - 28.0) > 3.0
    assert row[2] > 8.0

    assert _fit(data, max_iter=3, **kwargs)[0][6] == 2
    assert _fit(data, max_shift=3.0, **kwargs)[0][6] == 3
    assert _fit(data, max_moment=8.0, **kwargs)[0][6] == 4
    for name, value in (('max_iter', int(row[7])), ('max_shift', 4.0),
                        ('max_moment', 10.0)):
        assert _fit(data, **{name: value}, **kwargs)[0][6] == 0


def test_output_arrays():
    """
    Test the shapes and dtypes of the three output arrays, with one
    fitted and one skipped source.
    """
    data = _make_reference_image('gauss')
    moments, status, n_iter = batch_adaptive_moments(
        data, mask=np.zeros(data.shape, dtype=np.uint8),
        segm=np.ones(data.shape, dtype=np.intp),
        labels=np.array([1, 1], dtype=np.intp),
        xcen0=np.array([31.7, 31.7]), ycen0=np.array([32.4, 32.4]),
        sigma0=np.array([3.0, 3.0]), local_bkg=np.array([0.0, 0.0]),
        skip=np.array([0, 1], dtype=np.uint8), seg_method=0,
        max_iter=_ADAPTIVE_MAX_ITER, max_shift=_ADAPTIVE_MAX_SHIFT,
        max_moment=_ADAPTIVE_MAX_MOMENT)
    assert moments.shape == (2, 6)
    assert moments.dtype == np.float64
    assert status.shape == (2,)
    assert status.dtype == np.intp
    assert n_iter.shape == (2,)
    assert n_iter.dtype == np.intp
    assert np.all(np.isfinite(moments[0]))
    assert np.all(np.isnan(moments[1]))
    assert status.tolist() == [0, 7]
    assert n_iter.tolist() == [GALSIM_REFERENCE['gauss']['n_iter'], 0]


def test_neighbor_methods():
    """
    Test the neighbor handling with two sources 12 pixels apart.

    The target is a circular Gaussian centered on a pixel, so it is
    symmetric about the rounded center used by the ``'correct'``
    mirror. The mirrored neighbor pixels then hold the target's own
    values, and the fit matches that of an isolated target.
    """
    shape = (64, 64)
    target = make_gaussian_image(shape, 26.0, 32.0, np.eye(2) * 4.0, 100.0)
    neighbor = make_gaussian_image(shape, 38.0, 32.0, np.eye(2) * 4.0, 100.0)
    segm = np.ones(shape, dtype=np.intp)
    segm[:, 32:] = 2
    kwargs = {'segm': segm, 'labels': (1,), 'xcen0': 26.0,
              'ycen0': 32.0, 'sigma0': 2.0}
    data = target + neighbor
    rows = {method: _fit(data, seg_method=method, **kwargs)[0]
            for method in (0, 1, 4)}
    for row in rows.values():
        assert row[6] == 0
    assert not np.allclose(rows[0][:6], rows[1][:6], rtol=1e-6)

    isolated = _fit(target, xcen0=26.0, ycen0=32.0, sigma0=2.0)[0]
    assert_allclose(rows[4][2:5], isolated[2:5], rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize('seg_method', [0, 1, 4])
def test_edge_sources(seg_method):
    """
    Test that the weight window is clipped at the image edge.

    A source at x=1 with sigma=2 converges with status 1, and the
    clipped window biases the center inward and the second moment low. The
    neighbor label boundary at x=20 lies outside the window, so all
    seg_methods give the same row.
    """
    data = make_gaussian_image((64, 64), 1.0, 30.0, np.eye(2) * 4.0, 100.0)
    segm = np.ones(data.shape, dtype=np.intp)
    segm[:, 20:] = 2
    row = _fit(data, segm=segm, xcen0=1.0, ycen0=30.0, sigma0=2.0,
               seg_method=seg_method)[0]
    assert row[6] == 1
    assert row[0] > 1.0
    assert row[2] < 4.0


def test_edge_source_neighbor_boundary():
    """
    Test a neighbor label boundary inside the window of an edge source.

    The label boundary at x=4 lies inside the weight window, so the
    ``'none'`` and ``'correct'`` methods differ.
    """
    data = make_gaussian_image((64, 64), 1.0, 30.0, np.eye(2) * 4.0, 100.0)
    segm = np.ones(data.shape, dtype=np.intp)
    segm[:, 4:] = 2
    kwargs = {'segm': segm, 'xcen0': 1.0, 'ycen0': 30.0, 'sigma0': 2.0}
    row0 = _fit(data, seg_method=0, **kwargs)[0]
    row4 = _fit(data, seg_method=4, **kwargs)[0]
    assert not np.allclose(row0[:6], row4[:6], rtol=1e-6, equal_nan=True)


def _opposite_neighbors_scene():
    """
    Make a source with a neighbor on each side, whose segments start
    about 2.7 pixels from its center.

    A neighbor pixel is then replaced by a pixel of the source, or it
    is excluded because its mirror pixel belongs to the other
    neighbor. The pixels that are excluded depend on the mirror
    center. The source is centered 0.01 pixels below a pixel edge
    in ``y``.

    Returns the data, the segmentation array, and the ``(x, y)`` center
    and sigma of the source.
    """
    shape = (41, 41)
    xcen, ycen, sigma = 20.0, 20.49, 1.5
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    data = make_gaussian_image(shape, xcen, ycen, np.eye(2) * sigma**2, 1000.0)
    segm = np.ones(shape, dtype=np.intp)
    neighbors = ((2, 6.0, 190.0, 2.7), (3, 5.5, 10.0, 2.75))
    for label, distance, angle, boundary in neighbors:
        ux = np.cos(np.deg2rad(angle))
        uy = np.sin(np.deg2rad(angle))
        data += make_gaussian_image(shape, xcen + distance * ux,
                                    ycen + distance * uy, np.eye(2) * 4.0,
                                    1300.0)
        segm[(xx - xcen) * ux + (yy - ycen) * uy > boundary] = label
    return data, segm, (xcen, ycen), sigma


def test_correct_method_mirror_center():
    """
    Test that the ``'correct'`` method mirrors the neighbor pixels
    across the starting center and not across the moving center of the
    weight.

    For this source, the fit with the mirror row at ``y=20`` settles
    above ``y=20.5``, and the fit with the mirror row at ``y=21``
    settles below it. A mirror center that followed the center of the
    weight would therefore switch between the two rows without
    converging, for any number of iterations. With the mirror center
    held at the starting center, the fit converges.
    """
    data, segm, (xcen, ycen), sigma = _opposite_neighbors_scene()
    kwargs = {'segm': segm, 'sigma0': sigma}
    row = _fit(data, xcen0=xcen, ycen0=ycen, seg_method=4, **kwargs)[0]
    assert row[6] == 0
    assert row[7] < 50
    assert row[1] > 20.5

    # The fit depends on the mirror center, so starting in the next
    # pixel row gives a different fit, which settles below y=20.5
    row_up = _fit(data, xcen0=xcen, ycen0=ycen + 0.02, seg_method=4,
                  **kwargs)[0]
    assert row_up[6] == 0
    assert row_up[1] < 20.5
    assert abs(row_up[1] - row[1]) > 0.005

    # The 'mask' method has no mirror center, so the two starting
    # centers give the same fit
    rows = [_fit(data, xcen0=xcen, ycen0=ycen + dy, seg_method=1,
                 **kwargs)[0] for dy in (0.0, 0.02)]
    assert rows[0][6] == 0
    assert_allclose(rows[1][:6], rows[0][:6], rtol=1e-5)


def test_forced_mirror_center():
    """
    Test that the forced flux and the masked fraction use the input
    mirror center with the ``'correct'`` method, and only with it.
    """
    data, segm, (xcen, ycen), sigma = _opposite_neighbors_scene()
    row = _fit(data, segm=segm, xcen0=xcen, ycen0=ycen, sigma0=sigma,
               seg_method=4)[0]
    assert row[6] == 0
    mirrors = ((xcen, ycen), (xcen + 2.0, ycen))
    for seg_method in (0, 1, 4):
        fluxes = [_flux(data, row, segm=segm, mirror=mirror,
                        seg_method=seg_method) for mirror in mirrors]
        fractions = [_masked_fraction(data, row, segm=segm, mirror=mirror,
                                      seg_method=seg_method)
                     for mirror in mirrors]
        assert np.all(np.isfinite(fluxes))
        if seg_method == 4:
            assert fluxes[0] != fluxes[1]
            assert fractions[0] != fractions[1]
        else:
            assert fluxes[0] == fluxes[1]
            assert fractions[0] == fractions[1]


@pytest.mark.parametrize('side', ['lower', 'upper'])
def test_forced_mirror_center_off_image(side):
    """
    Test that a mirror center that rounds to a pixel off the image
    replaces no neighbor pixel.

    The neighbor pixels lie in the image column nearest to the mirror
    center. A mirror center within half a pixel of that column rounds
    to it, so the neighbor pixels are replaced. A mirror center farther
    out rounds to a pixel off the image, so the ``'correct'`` method
    excludes the neighbor pixels, as the ``'mask'`` method does.
    """
    nx = 21
    data = np.random.default_rng(0).uniform(1.0, 2.0, (21, nx))
    segm = np.ones(data.shape, dtype=np.intp)
    if side == 'lower':
        column = 0
        on_image = -0.4
        off_image = (-0.6, -1.0, -5.0, -1.0e6)
    else:
        column = nx - 1
        on_image = nx - 0.6
        off_image = (nx - 0.4, float(nx), nx + 5.0, 1.0e6)
    segm[12:, column] = 2
    row = [abs(column - 1.0), 10.0, 4.0, 4.0, 0.0]

    def measure(xmirror, method):
        kwargs = {'segm': segm, 'mirror': (xmirror, 10.0),
                  'seg_method': SEG_METHOD_CODES[method]}
        return (_flux(data, row, **kwargs),
                _masked_fraction(data, row, **kwargs))

    masked = measure(on_image, 'mask')
    corrected = measure(on_image, 'correct')
    assert corrected[0] != masked[0]
    assert corrected[1] < masked[1]
    for xmirror in off_image:
        assert measure(xmirror, 'correct') == masked


def test_local_bkg_nan():
    data = _make_reference_image('gauss')
    row = _fit(data, xcen0=31.7, ycen0=32.4, sigma0=3.0,
               local_bkg=np.nan)[0]
    assert row[6] == 5
    assert np.all(np.isnan(row[:6]))


def test_local_bkg():
    data = _make_reference_image('gauss')
    kwargs = {'xcen0': 31.7, 'ycen0': 32.4, 'sigma0': 3.0}
    row = _fit(data, **kwargs)[0]
    row_bkg = _fit(data + 2.0, local_bkg=2.0, **kwargs)[0]
    assert_allclose(row_bkg, row, rtol=1e-10)
    assert_allclose(_flux(data + 2.0, row_bkg, local_bkg=2.0),
                    _flux(data, row), rtol=1e-10)


def test_float32():
    data = _make_reference_image('noisy')
    kwargs = {'xcen0': 31.7, 'ycen0': 32.4, 'sigma0': 3.0}
    row64 = _fit(data, **kwargs)[0]
    row32 = _fit(data.astype(np.float32), **kwargs)[0]
    assert row32[6] == row64[6]
    assert_allclose(row32[:6], row64[:6], rtol=1e-5)


@pytest.fixture(scope='module')
def scene():
    return make_batch_scene()


def _scene_inputs(cat):
    """
    Build the batch_adaptive_moments inputs for a catalog.
    """
    arrays = cat._get_batch_arrays()
    xcen0 = np.atleast_1d(cat.x_centroid).astype(np.float64)
    ycen0 = np.atleast_1d(cat.y_centroid).astype(np.float64)
    sigma0 = np.sqrt(np.atleast_1d(cat.semimajor_axis.value)
                     * np.atleast_1d(cat.semiminor_axis.value))
    sigma0[~np.isfinite(sigma0) | (sigma0 <= 0)] = 2.0
    n_sources = len(xcen0)
    skip = (~np.isfinite(xcen0) | ~np.isfinite(ycen0)).astype(np.uint8)
    return {'data': arrays['data'], 'error': arrays['error'],
            'mask': arrays['mask'], 'segm': arrays['segm'],
            'labels': np.ascontiguousarray(cat.labels, dtype=np.intp),
            'xcen0': xcen0, 'ycen0': ycen0, 'sigma0': sigma0,
            'local_bkg': np.zeros(n_sources), 'skip': skip}


def _call_fit(inp, *, seg_method=4):
    return _stack(batch_adaptive_moments(
        inp['data'], mask=inp['mask'], segm=inp['segm'],
        labels=inp['labels'], xcen0=inp['xcen0'], ycen0=inp['ycen0'],
        sigma0=inp['sigma0'], local_bkg=inp['local_bkg'],
        skip=inp['skip'], seg_method=seg_method,
        max_iter=_ADAPTIVE_MAX_ITER, max_shift=_ADAPTIVE_MAX_SHIFT,
        max_moment=_ADAPTIVE_MAX_MOMENT))


def _call_flux(inp, fit, *, seg_method=4):
    return batch_adaptive_flux(
        inp['data'], error=inp['error'], mask=inp['mask'],
        segm=inp['segm'],
        labels=inp['labels'], xcen=np.ascontiguousarray(fit[:, 0]),
        ycen=np.ascontiguousarray(fit[:, 1]),
        mxx=np.ascontiguousarray(fit[:, 2]),
        myy=np.ascontiguousarray(fit[:, 3]),
        mxy=np.ascontiguousarray(fit[:, 4]), xmirror=inp['xcen0'],
        ymirror=inp['ycen0'], local_bkg=inp['local_bkg'],
        seg_method=seg_method)


def test_thread_safety(scene):
    cat = make_catalog(scene)
    inp = _scene_inputs(cat)

    def run():
        fit = _call_fit(inp)
        return fit, _call_flux(inp, fit)

    expected_fit, expected_flux = run()
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda _: run(), range(16)))
    for fit, flux in results:
        assert_allclose(fit, expected_fit, rtol=0, atol=0, equal_nan=True)
        assert_allclose(flux, expected_flux, rtol=0, atol=0,
                        equal_nan=True)


@pytest.mark.parametrize('name', ['xcen0', 'ycen0', 'sigma0', 'local_bkg',
                                  'skip'])
def test_length_guard(scene, name):
    cat = make_catalog(scene)
    inp = _scene_inputs(cat)
    inp[name] = np.ascontiguousarray(inp[name][:-1])
    match = f'{name} must have the same length as labels'
    with pytest.raises(ValueError, match=match):
        _call_fit(inp)


@pytest.mark.parametrize('name', ['mask', 'segm', 'error'])
def test_flux_shape_guard(scene, name):
    cat = make_catalog(scene)
    inp = _scene_inputs(cat)
    fit = _call_fit(inp)
    inp[name] = np.ascontiguousarray(inp[name][:-1])
    match = f'{name} must have the same shape as data'
    with pytest.raises(ValueError, match=match):
        _call_flux(inp, fit)


@pytest.mark.parametrize('name', ['mask', 'segm'])
def test_shape_guard(scene, name):
    cat = make_catalog(scene)
    inp = _scene_inputs(cat)
    inp[name] = np.ascontiguousarray(inp[name][:-1])
    match = f'{name} must have the same shape as data'
    with pytest.raises(ValueError, match=match):
        _call_fit(inp)


@pytest.mark.parametrize('name', ['xcen', 'ycen', 'mxx', 'myy', 'mxy',
                                  'xmirror', 'ymirror', 'local_bkg'])
def test_flux_length_guard(name):
    data = _make_reference_image('gauss')
    kwargs = {key: np.array([1.0])
              for key in ('xcen', 'ycen', 'mxx', 'myy', 'mxy', 'xmirror',
                          'ymirror', 'local_bkg')}
    kwargs[name] = np.array([1.0, 2.0])
    match = f'{name} must have the same length as labels'
    with pytest.raises(ValueError, match=match):
        batch_adaptive_flux(
            data, error=None, mask=np.zeros(data.shape, dtype=np.uint8),
            segm=np.ones(data.shape, dtype=np.intp),
            labels=np.array([1], dtype=np.intp), seg_method=0, **kwargs)


def test_forced_flux_matches_fit():
    data = _make_reference_image('gauss')
    row = _fit(data, xcen0=31.7, ycen0=32.4, sigma0=3.0)[0]
    assert_allclose(_flux(data, row), 1000.0, rtol=1e-5)


def test_forced_flux_negative():
    data = _make_reference_image('gauss')
    row = _fit(data, xcen0=31.7, ycen0=32.4, sigma0=3.0)[0]
    flux = _flux(-data, row)
    assert np.isfinite(flux)
    assert_allclose(flux, -_flux(data, row), rtol=1e-12)


def test_forced_flux_nan():
    data = _make_reference_image('gauss')
    row = _fit(data, xcen0=31.7, ycen0=32.4, sigma0=3.0)[0].copy()
    assert np.isnan(_flux(data, row, mirror=(np.nan, 32.0)))
    assert np.isnan(_flux(data, row, mirror=(32.0, np.inf)))
    row[2] = np.nan
    assert np.isnan(_flux(data, row))


def test_forced_flux_not_positive_definite():
    data = _make_reference_image('gauss')
    row = np.array([31.7, 32.4, 1.0, 1.0, 2.0])
    assert np.isnan(_flux(data, row))


def test_forced_flux_no_pixels():
    data = _make_reference_image('gauss')
    row = _fit(data, xcen0=31.7, ycen0=32.4, sigma0=3.0)[0]
    # The fit and the unmasked flux are finite, so the NaN values below
    # come only from the mask
    assert np.all(np.isfinite(row))
    assert np.isfinite(_flux(data, row))
    mask = np.ones(data.shape, dtype=np.uint8)
    flux, flux_err = _flux_and_err(data, row, mask=mask)
    assert np.isnan(flux)
    assert np.isnan(flux_err)
    flux, flux_err = _flux_and_err(data, row, mask=mask,
                                   error=np.ones(data.shape))
    assert np.isnan(flux)
    assert np.isnan(flux_err)


def _reference_flux_err(error, row, bad):
    """
    Compute ``2 * sqrt(sum((W * error)**2))`` by brute force over the
    pixels inside the weight window that are not flagged in ``bad``.
    """
    x, y, mxx, myy, mxy = row[:5]
    det = mxx * myy - mxy**2
    yy, xx = np.mgrid[0:error.shape[0], 0:error.shape[1]]
    dx = xx - x
    dy = yy - y
    rho2 = (myy * dx * dx - 2.0 * mxy * dx * dy + mxx * dy * dy) / det
    inside = (rho2 <= -2.0 * np.log(1.0e-7)) & ~bad
    weight = np.exp(-0.5 * rho2[inside])
    return 2.0 * np.sqrt(np.sum((weight * error[inside])**2))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_forced_flux_error(dtype):
    data = _make_reference_image('noisy').astype(dtype)
    row = _fit(data, xcen0=31.7, ycen0=32.4, sigma0=3.0)[0]
    rng = np.random.default_rng(5)
    error = rng.uniform(0.3, 0.7, data.shape).astype(dtype)
    mask = np.zeros(data.shape, dtype=np.uint8)
    mask[30:34, 27:30] = 1

    flux, flux_err = _flux_and_err(data, row, error=error, mask=mask)
    assert flux == _flux(data, row, mask=mask)
    expected = _reference_flux_err(error.astype(float), row, mask != 0)
    assert_allclose(flux_err, expected, rtol=1e-12)

    # For a constant error on a well-sampled Gaussian weight, the flux
    # error is twice the error times sqrt(pi) times the fourth root of
    # the determinant of M
    flux_err = _flux_and_err(data, row,
                             error=np.full(data.shape, 0.5, dtype=dtype))[1]
    sigma = (row[2] * row[3] - row[4]**2)**0.25
    assert_allclose(flux_err, 2.0 * 0.5 * np.sqrt(np.pi) * sigma, rtol=1e-6)


def test_forced_flux_error_none_and_nan():
    data = _make_reference_image('gauss')
    row = _fit(data, xcen0=31.7, ycen0=32.4, sigma0=3.0)[0].copy()
    flux, flux_err = _flux_and_err(data, row)
    assert np.isfinite(flux)
    assert np.isnan(flux_err)

    # A nonfinite error inside the window gives a NaN flux error
    error = np.ones(data.shape)
    error[32, 32] = np.nan
    flux, flux_err = _flux_and_err(data, row, error=error)
    assert np.isfinite(flux)
    assert np.isnan(flux_err)

    # Nonfinite or not positive-definite moments give NaN for both
    for bad_row in ([31.7, 32.4, np.nan, 5.0, 0.0],
                    [31.7, 32.4, 1.0, 1.0, 2.0]):
        flux, flux_err = _flux_and_err(data, bad_row,
                                       error=np.ones(data.shape))
        assert np.isnan(flux)
        assert np.isnan(flux_err)


def _reference_error_sums(data, error, row, bad):
    """
    Compute the sums of ``W * data`` and ``(W * error)**2`` times the
    monomials of ADAPTIVE_MONOMIALS by brute force over the pixels
    inside the weight window that are not flagged in ``bad``.
    """
    x, y, mxx, myy, mxy = row[:5]
    det = mxx * myy - mxy**2
    yy, xx = np.mgrid[0:data.shape[0], 0:data.shape[1]]
    dx = xx - x
    dy = yy - y
    rho2 = (myy * dx * dx - 2.0 * mxy * dx * dy + mxx * dy * dy) / det
    inside = (rho2 <= -2.0 * np.log(1.0e-7)) & ~bad
    weight = np.exp(-0.5 * rho2[inside])
    dx = dx[inside]
    dy = dy[inside]
    monomials = np.array([dx**p * dy**q for p, q in ADAPTIVE_MONOMIALS])
    wi_sums = np.sum(weight * data[inside] * monomials, axis=1)
    ew_sums = np.sum((weight * error[inside])**2 * monomials, axis=1)
    return wi_sums, ew_sums


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_forced_error_sums(dtype):
    data = _make_reference_image('noisy').astype(dtype)
    row = _fit(data, xcen0=31.7, ycen0=32.4, sigma0=3.0)[0]
    rng = np.random.default_rng(5)
    error = rng.uniform(0.3, 0.7, data.shape).astype(dtype)
    mask = np.zeros(data.shape, dtype=np.uint8)
    mask[30:34, 27:30] = 1

    result = _forced(data, row, error=error, mask=mask)
    assert result.shape == (32,)
    assert result[0] == _flux(data, row, mask=mask)
    wi_sums, ew_sums = _reference_error_sums(
        data.astype(float), error.astype(float), row, mask != 0)
    assert_allclose(result[2:17], wi_sums, rtol=1e-10, atol=1e-9)
    assert_allclose(result[17:32], ew_sums, rtol=1e-10)
    assert_allclose(result[0], 2.0 * result[2], rtol=1e-12)
    assert_allclose(result[1], 2.0 * np.sqrt(result[17]), rtol=1e-12)


def test_forced_error_sums_nan():
    data = _make_reference_image('gauss')
    row = _fit(data, xcen0=31.7, ycen0=32.4, sigma0=3.0)[0]
    error = np.ones(data.shape)
    assert np.all(np.isfinite(_forced(data, row, error=error)))

    # No error array
    result = _forced(data, row)
    assert np.isfinite(result[0])
    assert np.all(np.isnan(result[1:]))

    # Nonfinite moments
    result = _forced(data, [31.7, 32.4, np.nan, 5.0, 0.0], error=error)
    assert np.all(np.isnan(result))


@pytest.mark.parametrize('name', ['gauss', 'exponential'])
def test_adaptive_errors_monte_carlo(name):
    """
    Test that the errors propagated from the error sums match the
    scatter of the fitted centroids and fluxes over noise
    realizations, for a Gaussian and a non-Gaussian source.

    The weight of each flux is the fit to the same noisy data. With
    400 realizations, a standard deviation is measured to about 3.5
    percent.
    """
    model = _make_reference_image(name)
    model = 20.0 * model / model.max()
    rng = np.random.default_rng(7)
    error = np.ones(model.shape)
    values = []
    reported = []
    for _ in range(400):
        data = model + rng.normal(0.0, 1.0, model.shape)
        row = _fit(data, xcen0=31.7, ycen0=32.4, sigma0=3.0)[0]
        if row[6] not in (0, 1):
            continue
        result = _forced(data, row, error=error)
        cov = np.array([[[row[2], row[4]], [row[4], row[3]]]])
        flux_var, param_cov = adaptive_moments_errors(
            result[np.newaxis, 2:17], result[np.newaxis, 17:32], cov)
        values.append((row[0], row[1], result[0]))
        reported.append((param_cov[0, 0, 0], param_cov[0, 1, 1],
                         flux_var[0]))
    values = np.array(values)
    assert len(values) > 390
    ratio = values.std(axis=0, ddof=1) / np.sqrt(np.mean(reported, axis=0))
    assert_allclose(ratio, 1.0, atol=0.12)


@pytest.mark.parametrize('method', ['none', 'mask', 'correct'])
def test_batch_scene(scene, method):
    cat = make_catalog(scene, aperture_mask_method=method)
    inp = _scene_inputs(cat)
    # Every scene source converges, so make two of the fits fail
    inp['xcen0'][0] = np.nan  # skipped (status 7)
    inp['sigma0'][1] = 0.0  # singular covariance (status 6)
    seg_method = SEG_METHOD_CODES[method]
    fit = _call_fit(inp, seg_method=seg_method)
    flux = _call_flux(inp, fit, seg_method=seg_method)
    assert fit.shape == (len(inp['labels']), 8)
    assert flux.shape == (len(inp['labels']), 32)

    status = fit[:, 6]
    assert status[0] == 7
    assert status[1] == 6
    assert np.all(status[2:] <= 1)
    good = status <= 1
    assert np.any(good)
    assert np.all(np.isfinite(fit[good, :6]))
    assert np.all(np.isfinite(flux[good, 0]))
    assert np.all(np.isnan(fit[~good, :6]))
    assert np.all(np.isnan(flux[~good]))


def _masked_fraction(data, row, *, mask=None, segm=None, labels=(1,),
                     mirror=None, seg_method=0):
    """
    Run batch_adaptive_masked_fraction for one source with the (x, y,
    mxx, myy, mxy) of a fit row and return the scalar fraction.

    The mirror center is the fit center unless ``mirror`` is input.
    """
    data = np.ascontiguousarray(data)
    if segm is None:
        segm = np.ones(data.shape, dtype=np.intp)
    if mask is None:
        mask = np.zeros(data.shape, dtype=np.uint8)
    if mirror is None:
        mirror = row[:2]

    def one(value):
        return np.array([value], dtype=float)

    return batch_adaptive_masked_fraction(
        data, mask=np.ascontiguousarray(mask, dtype=np.uint8),
        segm=np.ascontiguousarray(segm, dtype=np.intp),
        labels=np.array(labels, dtype=np.intp), xcen=one(row[0]),
        ycen=one(row[1]), mxx=one(row[2]), myy=one(row[3]),
        mxy=one(row[4]), xmirror=one(mirror[0]), ymirror=one(mirror[1]),
        seg_method=seg_method)[0]


def _reference_masked_fraction(shape, row, bad):
    """
    Count the pixel centers inside the 3-sigma ellipse of a fit row
    by brute force and return the fraction that are off the image or
    flagged in ``bad``.
    """
    x, y, mxx, myy, mxy = row[:5]
    det = mxx * myy - mxy**2
    hx = 3.0 * np.sqrt(mxx)
    hy = 3.0 * np.sqrt(myy)
    xs = np.arange(int(np.floor(x - hx)) - 1, int(np.ceil(x + hx)) + 2)
    ys = np.arange(int(np.floor(y - hy)) - 1, int(np.ceil(y + hy)) + 2)
    xx, yy = np.meshgrid(xs, ys)
    dx = xx - x
    dy = yy - y
    rho2 = (myy * dx * dx - 2.0 * mxy * dx * dy + mxx * dy * dy) / det
    inside = rho2 <= 9.0
    on_image = ((xx >= 0) & (xx < shape[1]) & (yy >= 0)
                & (yy < shape[0]))
    good = np.zeros(inside.shape, dtype=bool)
    good[on_image] = ~bad[yy[on_image], xx[on_image]]
    return 1.0 - (inside & good).sum() / inside.sum()


def test_masked_fraction_unmasked():
    data = _make_reference_image('gauss')
    row = _fit(data, xcen0=31.7, ycen0=32.4, sigma0=3.0)[0]
    assert _masked_fraction(data, row) == 0.0


@pytest.mark.parametrize('case', ['mask', 'edge', 'neighbor_mask',
                                  'neighbor_none'])
def test_masked_fraction_matches_reference(case):
    data = _make_reference_image('gauss')
    row = _fit(data, xcen0=31.7, ycen0=32.4, sigma0=3.0)[0].copy()
    mask = np.zeros(data.shape, dtype=bool)
    segm = np.ones(data.shape, dtype=np.intp)
    seg_method = 0
    bad = np.zeros(data.shape, dtype=bool)
    if case == 'mask':
        mask[:, 25:30] = True
        bad = mask
    elif case == 'edge':
        row[0] = 3.3
    elif case in ('neighbor_mask', 'neighbor_none'):
        segm[36:, :] = 2
        if case == 'neighbor_mask':
            seg_method = SEG_METHOD_CODES['mask']
            bad = segm == 2

    fraction = _masked_fraction(data, row, mask=mask, segm=segm,
                                seg_method=seg_method)
    expected = _reference_masked_fraction(data.shape, row, bad)
    assert_allclose(fraction, expected, rtol=0, atol=1e-12)
    if case == 'neighbor_none':
        assert fraction == 0.0
    else:
        assert fraction > 0.0


def test_masked_fraction_correct_method():
    """
    Test that neighbor pixels replaced by their mirrored values count as
    usable with the ``'correct'`` method.

    The neighbor rows lie on one side of the center and every mirror
    pixel is available, so the fit and the flux use all of the pixels
    inside the ellipse, including those on its rim.
    """
    data = _make_reference_image('gauss')
    row = _fit(data, xcen0=31.7, ycen0=32.4, sigma0=3.0)[0]
    segm = np.ones(data.shape, dtype=np.intp)
    segm[38:, :] = 2
    masked = _masked_fraction(data, row, segm=segm,
                              seg_method=SEG_METHOD_CODES['mask'])
    corrected = _masked_fraction(data, row, segm=segm,
                                 seg_method=SEG_METHOD_CODES['correct'])
    assert masked > 0.0
    assert corrected == 0.0


def _unmirrored_neighbors(row, mask, segm, *, mirror=None, label=1):
    """
    Find the neighbor pixels that the ``'correct'`` method cannot
    replace for a fit row, by brute force.

    A neighbor pixel is replaced by the pixel mirrored across the
    rounded mirror center, which is the fit center unless ``mirror``
    is input. The mirror pixel must lie in the bounding box of the fit
    window, clipped to the image, and must be neither masked nor a
    neighbor pixel.
    """
    x, y, mxx, myy = row[:4]
    ny, nx = segm.shape
    rho2_max = -2.0 * np.log(1.0e-7)
    hx = np.sqrt(rho2_max * mxx)
    hy = np.sqrt(rho2_max * myy)
    ix0 = max(0, int(np.ceil(x - hx)))
    ix1 = min(nx, int(np.floor(x + hx)) + 1)
    iy0 = max(0, int(np.ceil(y - hy)))
    iy1 = min(ny, int(np.floor(y + hy)) + 1)
    if mirror is None:
        mirror = (x, y)
    ccx = int(mirror[0] + 0.5)
    ccy = int(mirror[1] + 0.5)

    neighbor = (segm != 0) & (segm != label)
    bad = np.zeros(segm.shape, dtype=bool)
    for iy, ix in np.argwhere(neighbor):
        xm = 2 * ccx - ix
        ym = 2 * ccy - iy
        bad[iy, ix] = not (ix0 <= xm < ix1 and iy0 <= ym < iy1
                           and not neighbor[ym, xm] and not mask[ym, xm])
    return bad


@pytest.mark.parametrize('case', ['rim_pixel', 'masked_mirror',
                                  'neighbor_mirror', 'edge_mirror',
                                  'offset_mirror'])
def test_masked_fraction_correct_matches_reference(case):
    """
    Test the masked fraction with the ``'correct'`` method against a
    brute-force count.

    The neighbor pixels that count as unusable must be exactly the
    pixels that the fit and the flux do not replace. This includes a
    neighbor pixel on the rim of the ellipse, whose mirror pixel lies
    outside the bounding box of the ellipse but inside the fit window.
    In the ``offset_mirror`` case, the mirror center is 3 pixels from
    the center of the ellipse.
    """
    shape = (81, 81)
    row = [30.4, 40.0, 9.0, 9.0, 0.0]
    mirror = None
    mask = np.zeros(shape, dtype=bool)
    segm = np.ones(shape, dtype=np.intp)
    if case == 'rim_pixel':
        segm[40, 39] = 2
    elif case == 'masked_mirror':
        segm[44:, :] = 2
        mask[30:34, 26:31] = True
    elif case == 'neighbor_mirror':
        segm[44:, :] = 2
        segm[34:36, 28:32] = 3
    elif case == 'edge_mirror':
        row[0] = 3.3
        segm[:, 5:] = 2
    elif case == 'offset_mirror':
        mirror = (33.4, 38.0)
        segm[44:, :] = 2
        segm[20:33, :] = 3

    fraction = _masked_fraction(np.ones(shape), row, mask=mask, segm=segm,
                                mirror=mirror,
                                seg_method=SEG_METHOD_CODES['correct'])
    bad = mask | _unmirrored_neighbors(row, mask, segm, mirror=mirror)
    expected = _reference_masked_fraction(shape, row, bad)
    assert_allclose(fraction, expected, rtol=0, atol=1e-12)
    if case == 'rim_pixel':
        assert fraction == 0.0
    else:
        assert fraction > 0.0


def test_masked_fraction_nonfinite():
    data = _make_reference_image('gauss')
    row = [31.7, 32.4, 9.0, 5.0, 0.0]
    assert np.isfinite(_masked_fraction(data, row))
    assert np.isnan(_masked_fraction(data, row, mirror=(np.nan, 32.0)))
    assert np.isnan(_masked_fraction(data, row, mirror=(32.0, np.inf)))
    row = [31.7, 32.4, np.nan, 5.0, 0.0]
    assert np.isnan(_masked_fraction(data, row))
    row = [31.7, 32.4, 1.0, 1.0, 2.0]  # not positive definite
    assert np.isnan(_masked_fraction(data, row))


@pytest.mark.parametrize('name', ['xcen', 'ycen', 'mxx', 'myy', 'mxy',
                                  'xmirror', 'ymirror'])
def test_masked_fraction_length_guard(name):
    data = _make_reference_image('gauss')
    kwargs = {key: np.array([1.0])
              for key in ('xcen', 'ycen', 'mxx', 'myy', 'mxy', 'xmirror',
                          'ymirror')}
    kwargs[name] = np.array([1.0, 2.0])
    match = f'{name} must have the same length as labels'
    with pytest.raises(ValueError, match=match):
        batch_adaptive_masked_fraction(
            data, mask=np.zeros(data.shape, dtype=np.uint8),
            segm=np.ones(data.shape, dtype=np.intp),
            labels=np.array([1], dtype=np.intp), seg_method=0, **kwargs)
