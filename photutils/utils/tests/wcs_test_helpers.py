# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
WCS builders and wrappers shared by the utils and aperture tests.

The pytest fixtures that use these live in the utils ``conftest.py``.
The helpers are kept in a plain module so that test files can import
them without importing a ``conftest.py``, which pytest also loads as a
plugin.
"""

import warnings

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io.fits import Header
from astropy.wcs import WCS
from astropy.wcs.wcsapi import SlicedLowLevelWCS

# WCS test constants
WCS_CENTER = SkyCoord(100 * u.deg, 30 * u.deg)
WCS_CDELT_ARCSEC = 0.1

# Before astropy 8.1 (astropy PR 19862), concurrent transforms with one
# shared SIP WCS can differ at the rtol=1e-12 level that some tests
# check, so those tests run single-threaded with pytest-run-parallel.
# Remove these markers when the minimum required astropy version is 8.1
# or later.
SIP_THREAD_UNSAFE = pytest.mark.thread_unsafe(
    reason='astropy SIP WCS transforms are not thread-safe')

# An indirect ``wcs`` parameter that names the shared SIP WCS fixture
SIP_WCS_PARAM = pytest.param('sip_wcs', marks=SIP_THREAD_UNSAFE)


def make_simple_wcs(skycoord, resolution, size, *, rotation_deg=0.0):
    """
    Create a simple TAN WCS with optional rotation.

    Parameters
    ----------
    skycoord : `~astropy.coordinates.SkyCoord`
        The center sky coordinate (CRVAL).

    resolution : `~astropy.units.Quantity`
        The pixel scale (CDELT) as an angular quantity.

    size : int
        Number of pixels along each axis.

    rotation_deg : float, optional
        Rotation angle in degrees (default: 0).

    Returns
    -------
    wcs : `~astropy.wcs.WCS`
        The WCS object.
    """
    cdelt_deg = resolution.to_value(u.deg)
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [size / 2 + 0.5, size / 2 + 0.5]
    wcs.wcs.crval = [skycoord.ra.deg, skycoord.dec.deg]
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']

    if rotation_deg == 0.0:
        wcs.wcs.cdelt = [-cdelt_deg, cdelt_deg]
    else:
        angle_rad = np.radians(rotation_deg)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        wcs.wcs.cd = [[-cdelt_deg * cos_a, cdelt_deg * sin_a],
                      [cdelt_deg * sin_a, cdelt_deg * cos_a]]

    return wcs


def make_sip_wcs(*, shape=(20, 20), center=WCS_CENTER, coeffs=None):
    """
    Build a TAN-SIP WCS with the standard test pixel scale.

    Parameters
    ----------
    shape : tuple of int, optional
        The ``(ny, nx)`` image shape. CRPIX is at the image center.

    center : `~astropy.coordinates.SkyCoord`, optional
        The sky position of CRPIX.

    coeffs : dict, optional
        The SIP coefficients, e.g., ``{'A_2_0': 1e-6, 'B_0_2': 1e-6}``.
        The polynomial orders are set from the highest given indices.

    Returns
    -------
    wcs : `~astropy.wcs.WCS`
        The WCS object with SIP distortion.
    """
    header = Header()
    header['NAXIS'] = 2
    header['NAXIS1'] = shape[1]
    header['NAXIS2'] = shape[0]
    header['CRPIX1'] = shape[1] / 2 + 0.5
    header['CRPIX2'] = shape[0] / 2 + 0.5
    header['CRVAL1'] = center.ra.deg
    header['CRVAL2'] = center.dec.deg
    header['CTYPE1'] = 'RA---TAN-SIP'
    header['CTYPE2'] = 'DEC--TAN-SIP'
    cdelt = WCS_CDELT_ARCSEC / 3600.0
    header['CD1_1'] = -cdelt
    header['CD1_2'] = 0.0
    header['CD2_1'] = 0.0
    header['CD2_2'] = cdelt

    coeffs = coeffs or {}
    for prefix in ('A', 'B'):
        orders = [int(key[2]) + int(key[4]) for key in coeffs
                  if key.startswith(prefix)]
        header[f'{prefix}_ORDER'] = max(orders, default=2)
    for key, value in coeffs.items():
        header[key] = value

    return WCS(header)


def make_noncelestial_wcs():
    """
    Build a 2D WCS with a frequency axis and a Stokes axis.

    Returns
    -------
    wcs : `~astropy.wcs.WCS`
        The WCS object, which has no celestial axes.
    """
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['FREQ', 'STOKES']
    return wcs


def make_cube_wcs():
    """
    Build a 3D WCS with two celestial axes and a frequency axis.

    Returns
    -------
    wcs : `~astropy.wcs.WCS`
        The WCS object, which has three pixel dimensions.
    """
    wcs = WCS(naxis=3)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN', 'FREQ']
    return wcs


def make_coupled_cube_slice_wcs():
    """
    Build a WCS with two pixel dimensions and three world axes.

    It is a slice of a cube whose frequency axis also depends on a
    celestial pixel axis, so the slice keeps the frequency world axis.

    Returns
    -------
    wcs : `~astropy.wcs.wcsapi.SlicedLowLevelWCS`
        The low-level WCS object, which has celestial longitude,
        celestial latitude, and frequency world axes.
    """
    wcs = make_cube_wcs()
    wcs.wcs.crval = [WCS_CENTER.ra.deg, WCS_CENTER.dec.deg, 1.0e9]
    wcs.wcs.crpix = [10.0, 10.0, 1.0]
    wcs.wcs.cdelt = [-1.0e-4, 1.0e-4, 1.0e6]
    pc = np.eye(3)
    pc[2, 0] = 0.1
    wcs.wcs.pc = pc
    return SlicedLowLevelWCS(wcs, 0)


def make_noncelestial_gwcs():
    """
    Build a 2D gwcs object that maps the pixel axes to non-celestial
    world axes.

    The test that calls it is skipped if gwcs cannot be imported.

    Returns
    -------
    wcs : `gwcs.wcs.WCS`
        The gwcs object, which has no celestial axes.
    """
    gwcs = pytest.importorskip('gwcs', exc_type=ImportError)
    from astropy.modeling.models import Shift
    from gwcs.coordinate_frames import Frame2D

    detector = Frame2D(name='detector', axes_order=(0, 1),
                       unit=(u.pix, u.pix))
    focal = Frame2D(name='focal', axes_order=(0, 1),
                    unit=(u.arcsec, u.arcsec))
    return gwcs.WCS([(detector, Shift(1.0) & Shift(2.0)), (focal, None)])


def make_frameless_gwcs():
    """
    Build a 2D gwcs object whose coordinate frames are given only by
    name, so that it cannot describe its world axes.

    The test that calls it is skipped if gwcs cannot be imported.

    Returns
    -------
    wcs : `gwcs.wcs.WCS`
        The gwcs object, whose output frame cannot describe its world
        axes.
    """
    gwcs = pytest.importorskip('gwcs', exc_type=ImportError)
    from astropy.modeling.models import Shift

    # Frames given by name are deprecated in gwcs 1.0.4 and later, but
    # such a gwcs can still be input, so it is still tested.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            'ignore', category=DeprecationWarning,
            message='The use of strings in place of a proper CoordinateFrame')
        return gwcs.WCS(forward_transform=Shift(1.0) & Shift(2.0),
                        input_frame='detector', output_frame='world')


_NON_CELESTIAL_MATCH = 'exactly one celestial longitude axis'

# Before astropy 8.1 (astropy PR 19862), the first concurrent calls to
# the world axis methods of one shared WCS with a spectral axis can
# fail with an unrelated error, so the tests of that WCS run
# single-threaded with pytest-run-parallel. Remove this marker when the
# minimum required astropy version is 8.1 or later.
_SPECTRAL_THREAD_UNSAFE = pytest.mark.thread_unsafe(
    reason='astropy spectral WCS world axis methods are not thread-safe')

# Functions that build the invalid WCS objects that an NDData object
# accepts as its ``wcs``, with the error type and message that each
# object must raise. The ``bad_wcs`` fixture calls the function, so the
# parameter must be indirect. The objects are then built only by the
# tests that use them, and gwcs is not imported when the tests are
# collected.
INVALID_NDDATA_WCS_PARAMS = [
    pytest.param(make_noncelestial_wcs, ValueError, _NON_CELESTIAL_MATCH,
                 marks=_SPECTRAL_THREAD_UNSAFE, id='non_celestial'),
    pytest.param(make_cube_wcs, ValueError, 'exactly two pixel dimensions',
                 id='cube'),
    pytest.param(make_noncelestial_gwcs, ValueError, _NON_CELESTIAL_MATCH,
                 id='non_celestial_gwcs'),
    pytest.param(make_frameless_gwcs, ValueError, _NON_CELESTIAL_MATCH,
                 id='frameless_gwcs'),
]

# The same for all the invalid ``wcs`` inputs
INVALID_WCS_PARAMS = [
    pytest.param(lambda: 'not a wcs', TypeError,
                 'astropy shared interface for WCS', id='non_wcs'),
    *INVALID_NDDATA_WCS_PARAMS,
]


class CountingWCS:
    """
    Wrapper that counts the calls to the WCS transform methods.

    Parameters
    ----------
    real_wcs : WCS object
        The WCS that performs the transforms.
    """

    def __init__(self, real_wcs):
        self._wcs = real_wcs
        self.n_pixel_to_world = 0
        self.n_pixel_to_world_values = 0
        self.n_world_to_pixel = 0

    @property
    def pixel_n_dim(self):
        """
        The number of pixel dimensions of the wrapped WCS.
        """
        return self._wcs.pixel_n_dim

    @property
    def world_n_dim(self):
        """
        The number of world axes of the wrapped WCS.
        """
        return self._wcs.world_n_dim

    @property
    def world_axis_units(self):
        """
        The world axis units of the wrapped WCS.
        """
        return self._wcs.world_axis_units

    @property
    def world_axis_object_components(self):
        """
        The world axis object components of the wrapped WCS.
        """
        return self._wcs.world_axis_object_components

    @property
    def world_axis_object_classes(self):
        """
        The world axis object classes of the wrapped WCS.
        """
        return self._wcs.world_axis_object_classes

    def pixel_to_world(self, *args, **kwargs):
        """
        Count and forward a high-level pixel-to-world call.

        Parameters
        ----------
        *args, **kwargs
            Passed to the wrapped WCS.

        Returns
        -------
        result : object
            The result of the wrapped WCS call.
        """
        self.n_pixel_to_world += 1
        return self._wcs.pixel_to_world(*args, **kwargs)

    def pixel_to_world_values(self, *args, **kwargs):
        """
        Count and forward a low-level pixel-to-world call.

        Parameters
        ----------
        *args, **kwargs
            Passed to the wrapped WCS.

        Returns
        -------
        result : object
            The result of the wrapped WCS call.
        """
        self.n_pixel_to_world_values += 1
        return self._wcs.pixel_to_world_values(*args, **kwargs)

    def world_to_pixel(self, *args, **kwargs):
        """
        Count and forward a high-level world-to-pixel call.

        Parameters
        ----------
        *args, **kwargs
            Passed to the wrapped WCS.

        Returns
        -------
        result : object
            The result of the wrapped WCS call.
        """
        self.n_world_to_pixel += 1
        return self._wcs.world_to_pixel(*args, **kwargs)
