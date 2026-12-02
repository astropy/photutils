# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the deprecated names, keywords, and positional arguments of
the isophote subpackage.

The deprecations are removed in version 4.0, together with this file.
The attribution tests also check that each deprecation warning is
attributed to the file of the caller.
"""

import copy
import re
import sys

import astropy.units as u
import numpy as np
import pytest
from astropy.stats import SigmaClip
from astropy.table import QTable, Table
from numpy.testing import assert_allclose, assert_array_equal, assert_equal

import photutils.isophote
from photutils.isophote import (Ellipse, EllipseFitter, EllipseGeometry,
                                EllipseSample, build_ellipse_model, harmonics,
                                integrator)
from photutils.isophote.fitter import _EllipseFitter
from photutils.isophote.isophote import Isophote, IsophoteList
from photutils.isophote.tests.helpers import (DEFAULT_FIX, make_geometry,
                                              make_geometry_table,
                                              make_outlier_image,
                                              make_test_image,
                                              record_deprecation_warnings)
from photutils.utils.exceptions import PhotutilsDeprecationWarning

# The position angle of the tilted galaxy
PA = np.deg2rad(10.0)

# Numbers without units, as Python and NumPy floats and integers
NUMBERS = [0.5, 1, np.float32(0.5), np.float64(0.5), np.int64(1)]
NUMBER_IDS = ['float', 'int', 'float32', 'float64', 'int64']


@pytest.fixture(name='data', scope='module')
def fixture_data():
    """
    Return a small read-only image of a simulated galaxy.
    """
    data = make_test_image(nx=128, ny=128, sma=10.0, seed=0)
    data.flags.writeable = False
    return data


@pytest.fixture(name='isolist', scope='module')
def fixture_isolist(data):
    """
    Return a few isophotes fitted to the small image.
    """
    ellipse = Ellipse(data)
    return ellipse.fit_image(sma_start=10.0, max_sma=15.0)


def _make_geometry():
    """
    Return a geometry centered on the galaxy of the small image.
    """
    return EllipseGeometry(x_center=64.0, y_center=64.0, sma=10.0,
                           ellipticity=0.2, orientation=(np.pi / 2) * u.rad)


def _assert_attributed(func, *, n_warnings, match=()):
    """
    Assert that ``func`` emits ``n_warnings`` deprecation warnings and
    that each one is attributed to this file.

    Each regular expression in ``match`` must match the message of at
    least one of the warnings.
    """
    records, _ = record_deprecation_warnings(func)
    assert len(records) == n_warnings
    for record in records:
        assert record.filename == __file__, str(record.message)
    messages = [str(record.message) for record in records]
    for pattern in match:
        assert any(re.search(pattern, message) for message in messages), (
            pattern, messages)


# The warning for the deprecated fixed_parameters argument of
# EllipseSample.update
FIXED_PARAMETERS_MESSAGE = "'fixed_parameters' was deprecated in version 3.2"

# The renamed keywords of each callable, as {old name: new name}, and
# base keywords that use the new names
GEOMETRY_KWARGS = {'x_center': 64.0, 'y_center': 64.0, 'sma': 10.0,
                   'ellipticity': 0.2, 'orientation': 0.5 * u.rad}
GEOMETRY_RENAMES = {'x0': 'x_center', 'y0': 'y_center',
                    'eps': 'ellipticity', 'pa': 'orientation'}

# The deprecated fit-setting keywords of EllipseGeometry, with the
# keywords of the Ellipse fit methods that replace them and a value
# that is not the default
GEOMETRY_FIT_SETTINGS = {'astep': ('step', 0.2),
                         'linear_growth': ('linear_growth', True),
                         'fix_center': ('fix_center', True),
                         'fix_pa': ('fix_orientation', True),
                         'fix_eps': ('fix_ellipticity', True)}

SAMPLE_KWARGS = {'x_center': 64.0, 'y_center': 64.0, 'step': 0.1,
                 'ellipticity': 0.2, 'orientation': 0.5 * u.rad,
                 'integration_mode': 'bilinear'}
SAMPLE_RENAMES = {'x0': 'x_center', 'y0': 'y_center', 'astep': 'step',
                  'eps': 'ellipticity', 'position_angle': 'orientation',
                  'integrmode': 'integration_mode'}

# The deprecated sigma-clipping keywords, which are replaced by the
# sigma_clip keyword
LEGACY_CLIP_KEYWORDS = ['sclip', 'n_clip', 'nclip']

FIT_IMAGE_KWARGS = {'sma_start': 10.0, 'min_sma': 8.0, 'max_sma': 12.0,
                    'convergence': 0.05, 'miniters': 10, 'maxiters': 50,
                    'min_valid_fraction': 0.7, 'max_gradient_rel_err': 0.5,
                    'integration_mode': 'bilinear', 'linear_growth': False,
                    'max_iterative_sma': 100.0, 'fix_orientation': False,
                    'fix_ellipticity': False}
FIT_IMAGE_RENAMES = {'sma0': 'sma_start', 'minsma': 'min_sma',
                     'maxsma': 'max_sma', 'conver': 'convergence',
                     'minit': 'miniters', 'maxit': 'maxiters',
                     'fflag': 'min_valid_fraction',
                     'maxgerr': 'max_gradient_rel_err',
                     'integrmode': 'integration_mode',
                     'linear': 'linear_growth',
                     'maxrit': 'max_iterative_sma',
                     'fix_pa': 'fix_orientation',
                     'fix_eps': 'fix_ellipticity'}

# The values of the new fit_image keywords that change the fit of the
# default simulated galaxy, so that a shim that dropped an old keyword
# would fail
FIT_IMAGE_CHANGED = {'sma_start': 20.0, 'min_sma': 5.0, 'max_sma': 60.0,
                     'convergence': 0.1, 'miniters': 5, 'maxiters': 5,
                     'min_valid_fraction': 0.5,
                     'max_gradient_rel_err': 0.001,
                     'integration_mode': 'mean', 'linear_growth': True,
                     'max_iterative_sma': 20.0, 'fix_orientation': True,
                     'fix_ellipticity': True}

FIT_ISOPHOTE_KWARGS = {'convergence': 0.05, 'miniters': 10,
                       'maxiters': 50, 'min_valid_fraction': 0.7,
                       'integration_mode': 'bilinear',
                       'linear_growth': False, 'max_iterative_sma': 100.0}
FIT_ISOPHOTE_RENAMES = {'conver': 'convergence', 'minit': 'miniters',
                        'maxit': 'maxiters', 'fflag': 'min_valid_fraction',
                        'integrmode': 'integration_mode',
                        'linear': 'linear_growth',
                        'maxrit': 'max_iterative_sma'}

# The values of the new fit_isophote keywords that change the fit of an
# isophote of the default simulated galaxy
FIT_ISOPHOTE_CHANGED = {'convergence': 1.0e-4, 'miniters': 5, 'maxiters': 5,
                        'min_valid_fraction': 0.5,
                        'integration_mode': 'mean', 'linear_growth': True,
                        'max_iterative_sma': 20.0}

FITTER_KWARGS = {'convergence': 0.05, 'miniters': 10, 'maxiters': 50,
                 'min_valid_fraction': 0.7}
FITTER_RENAMES = {'conver': 'convergence', 'minit': 'miniters',
                  'maxit': 'maxiters', 'fflag': 'min_valid_fraction'}

# The values of the new fitter keywords that change the fit of an
# isophote of the default simulated galaxy
FITTER_CHANGED = {'convergence': 1.0e-6, 'miniters': 5, 'maxiters': 5,
                  'min_valid_fraction': 0.5}


def _renamed(kwargs, old, new):
    """
    Return ``kwargs`` with ``new`` replaced by ``old``.
    """
    kwargs = dict(kwargs)
    kwargs[old] = kwargs.pop(new)
    return kwargs


def _isophote_list_values(isolist):
    """
    Return the values that tell whether two isophote lists differ.
    """
    return [isolist.sma, isolist.intensity, isolist.ellipticity,
            isolist.orientation.value, isolist.x_center, isolist.y_center,
            isolist.n_iter, isolist.stop_code]


def _isophote_lists_equal(isolist1, isolist2):
    """
    Return whether two isophote lists have the same values.
    """
    return len(isolist1) == len(isolist2) and all(
        np.array_equal(values1, values2, equal_nan=True)
        for values1, values2 in zip(_isophote_list_values(isolist1),
                                    _isophote_list_values(isolist2),
                                    strict=True))


def _isophotes_equal(isophote1, isophote2):
    """
    Return whether two isophotes have the same values.
    """
    values1, values2 = (
        np.array([isophote.sma, isophote.intensity, isophote.ellipticity,
                  isophote.orientation.value, isophote.x_center,
                  isophote.y_center, isophote.n_iter, isophote.stop_code])
        for isophote in (isophote1, isophote2))
    return np.array_equal(values1, values2, equal_nan=True)


# The deprecated sigma-clipping keywords
LEGACY_CLIP_KWARGS = [{'sclip': 2.5, 'n_clip': 3},
                      {'sclip': 2.5, 'nclip': 3}]


def _legacy_sigma_clip():
    """
    Return the sigma clipping equivalent to ``LEGACY_CLIP_KWARGS``.
    """
    return SigmaClip(sigma=2.5, maxiters=3, cenfunc='mean', stdfunc='std')


# The renamed IsophoteList attributes
RENAMED = {'intens': 'intensity', 'int_err': 'intensity_err',
           'eps': 'ellipticity', 'ellip_err': 'ellipticity_err',
           'grad': 'gradient', 'pix_stddev': 'pixel_stddev',
           'sarea': 'sector_area', 'n_flag': 'n_discarded',
           'nflag': 'n_discarded', 'x0': 'x_center', 'y0': 'y_center',
           'x0_err': 'x_center_err', 'y0_err': 'y_center_err'}


# The deprecated Isophote attribute names that were plain instance
# attributes, with their new names and deprecation versions.
SETTABLE_RENAMED = {
    'intens': ('intensity', '3.2'),
    'int_err': ('intensity_err', '3.2'),
    'grad': ('gradient', '3.2'),
    'pix_stddev': ('pixel_stddev', '3.2'),
    'sarea': ('sector_area', '3.2'),
    'n_flag': ('n_discarded', '3.2'),
    'ellip_err': ('ellipticity_err', '3.2'),
    'x0_err': ('x_center_err', '3.2'),
    'y0_err': ('y_center_err', '3.2'),
    'tflux_e': ('total_flux_ellipse', '3.2'),
    'tflux_c': ('total_flux_circle', '3.2'),
    'npix_e': ('n_pixels_ellipse', '3.2'),
    'npix_c': ('n_pixels_circle', '3.2'),
    'grad_error': ('gradient_err', '3.0'),
    'grad_r_error': ('gradient_rel_err', '3.0'),
    'niter': ('n_iter', '3.0'),
    'ndata': ('n_data', '3.0'),
    'nflag': ('n_discarded', '3.0'),
}


def _make_isophote(galaxy_image):
    """
    Return an isophote sampled without fitting.
    """
    sample = EllipseSample(galaxy_image, 20.0)
    sample._update(fixed_parameters=DEFAULT_FIX)
    return Isophote(sample, 0, valid=True, stop_code=0)


# The ways of using a deprecated integrator constant

def _from_package_import():
    from photutils.isophote import MEAN
    return MEAN


def _from_module_import():
    from photutils.isophote.integrator import MEAN
    return MEAN


def _attribute_access():
    return photutils.isophote.MEAN


# The ways of preventing the inspection of the caller

def _no_frame_inspection(monkeypatch):
    monkeypatch.delattr(sys, '_getframe')


def _shallow_call_stack(monkeypatch):
    def get_frame(depth=0):  # noqa: ARG001
        msg = 'call stack is not deep enough'
        raise ValueError(msg)

    monkeypatch.setattr(sys, '_getframe', get_frame)


class TestEllipseGeometry:
    number_message = 'orientation as a number without units'

    @pytest.mark.parametrize(('old', 'new'), GEOMETRY_RENAMES.items())
    def test_old_keyword(self, old, new):
        kwargs = _renamed(GEOMETRY_KWARGS, old, new)
        _assert_attributed(lambda: EllipseGeometry(**kwargs), n_warnings=1)

    @pytest.mark.parametrize('old', GEOMETRY_FIT_SETTINGS)
    def test_fit_setting_keyword(self, old):
        new, value = GEOMETRY_FIT_SETTINGS[old]
        match = (f"The '{old}' keyword of EllipseGeometry was deprecated "
                 'in version 3.2 and will be removed in version 4.0.*'
                 f"Use the '{new}' keyword of Ellipse.fit_image or "
                 'Ellipse.fit_isophote instead')
        _assert_attributed(
            lambda: EllipseGeometry(**GEOMETRY_KWARGS, **{old: value}),
            n_warnings=1, match=[match])

    @pytest.mark.parametrize('old', GEOMETRY_FIT_SETTINGS)
    def test_fit_setting_keyword_result(self, old):
        new, value = GEOMETRY_FIT_SETTINGS[old]
        with pytest.warns(PhotutilsDeprecationWarning, match=f"'{old}'"):
            geometry = EllipseGeometry(**GEOMETRY_KWARGS, **{old: value})
        expected = make_geometry(64.0, 64.0, 10.0, 0.2, 0.5 * u.rad,
                                 **{new: value})
        assert geometry._step == expected._step
        assert geometry._linear_growth == expected._linear_growth
        assert_array_equal(geometry._fix, expected._fix)
        assert (geometry._sector_angular_width
                == expected._sector_angular_width)

    def test_positional(self):
        _assert_attributed(
            lambda: EllipseGeometry(64.0, 64.0, 10.0, 0.2, 0.5 * u.rad,
                                    0.1),
            n_warnings=1, match=["'astep' keyword of EllipseGeometry"])

    def test_all_positional(self):
        settings = (5.0, True, True, False, True)
        records, geometry = record_deprecation_warnings(
            lambda: EllipseGeometry(64.0, 64.0, 10.0, 0.2, 0.5 * u.rad,
                                    *settings))
        messages = [str(record.message) for record in records]
        assert len(messages) == 5
        for old in GEOMETRY_FIT_SETTINGS:
            assert sum(f"'{old}' keyword" in msg for msg in messages) == 1
        assert geometry._step == 5.0
        assert geometry._linear_growth
        assert_array_equal(geometry._fix, [True, True, False, True])

    def test_invalid_arguments(self):
        match = 'takes at most 10 positional arguments but 11 were given'
        settings = (0.1, False, False, False, False, 1)
        with pytest.raises(TypeError, match=match):
            EllipseGeometry(64.0, 64.0, 10.0, 0.2, 0.5 * u.rad, *settings)
        match = "got multiple values for argument 'astep'"
        with pytest.raises(TypeError, match=match):
            EllipseGeometry(64.0, 64.0, 10.0, 0.2, 0.5 * u.rad, 0.1,
                            astep=0.2)
        match = 'cannot specify both "x0" and "x_center"'
        with (pytest.warns(PhotutilsDeprecationWarning),
              pytest.raises(TypeError, match=match)):
            EllipseGeometry(x0=64.0, x_center=64.0, y_center=64.0, sma=10.0,
                            ellipticity=0.2, orientation=0.5 * u.rad)

    def test_fit_settings_used_by_fit(self, galaxy_image):
        """
        Test that the fit methods use the deprecated fit settings of
        the input geometry unless the corresponding keywords are set.
        """
        with pytest.warns(PhotutilsDeprecationWarning):
            geometry = EllipseGeometry(256.0, 256.0, 20.0, 0.2, 0.5 * u.rad,
                                       astep=3.0, linear_growth=True,
                                       fix_center=True)
        ellipse = Ellipse(galaxy_image, geometry=geometry)
        isolist = ellipse.fit_image(max_sma=30.0)
        assert_allclose(np.diff(isolist.sma[-3:]), 3.0)
        assert np.all(isolist.x_center == 256.0)
        isophote = ellipse.fit_isophote(20.0)
        assert isophote.sample.geometry._step == 3.0
        assert isophote.x_center == 256.0

        isolist = ellipse.fit_image(max_sma=30.0, step=2.0,
                                    fix_ellipticity=True)
        assert_allclose(np.diff(isolist.sma[-3:]), 2.0)
        assert np.any(isolist.x_center[isolist.sma > 0] != 256.0)
        isophote = ellipse.fit_isophote(20.0, step=2.0, linear_growth=False)
        assert isophote.sample.geometry._step == 2.0
        assert not isophote.sample.geometry._linear_growth
        assert geometry._step == 3.0

    def test_positional_and_old_keyword(self):
        _assert_attributed(
            lambda: EllipseGeometry(64.0, 64.0, 10.0, 0.2, 0.5 * u.rad,
                                    0.1, fix_pa=False),
            n_warnings=2)

    def test_orientation_number(self):
        _assert_attributed(
            lambda: EllipseGeometry(64.0, 64.0, 10.0, 0.2, 0.5),
            n_warnings=1)

    def test_orientation_number_and_old_keyword(self):
        _assert_attributed(
            lambda: EllipseGeometry(64.0, 64.0, 10.0, 0.2, 0.5,
                                    fix_pa=False),
            n_warnings=2)

    def test_orientation_number_and_positional(self):
        _assert_attributed(
            lambda: EllipseGeometry(64.0, 64.0, 10.0, 0.2, 0.5, 0.1),
            n_warnings=2)

    def test_orientation_number_positional_and_old_keyword(self):
        _assert_attributed(
            lambda: EllipseGeometry(64.0, 64.0, 10.0, 0.2, 0.5, 0.1,
                                    fix_pa=False),
            n_warnings=3)

    def test_find_center_positional(self, data):
        geometry = _make_geometry()
        _assert_attributed(lambda: geometry.find_center(data, 0.1),
                           n_warnings=1,
                           match=["'threshold' positionally to 'find_center'"])

    def test_keywords_no_warning(self, data):
        def use_keywords():
            geometry = EllipseGeometry(64.0, 64.0, 10.0, 0.2, 0.5 * u.rad)
            geometry.find_center(data, threshold=0.5)

        records, _ = record_deprecation_warnings(use_keywords)
        assert records == []

    @pytest.mark.parametrize('value', NUMBERS, ids=NUMBER_IDS)
    def test_positional_number(self, value):
        records, geometry = record_deprecation_warnings(
            lambda: EllipseGeometry(50.0, 50.0, 10.0, 0.3, value))
        assert len(records) == 1
        message = str(records[0].message)
        assert self.number_message in message
        assert 'deprecated in version 3.2' in message
        assert 'removed in version 4.0' in message
        assert 'interpreted as radians' in message
        assert records[0].filename == __file__
        expected = EllipseGeometry(50.0, 50.0, 10.0, 0.3, value * u.rad)
        assert geometry._orientation_rad == expected._orientation_rad

    def test_positional_number_with_positional_defaults(self):
        records, geometry = record_deprecation_warnings(
            lambda: EllipseGeometry(50.0, 50.0, 10.0, 0.3, 0.5, 0.2))
        assert len(records) == 2
        messages = [str(record.message) for record in records]
        assert sum(self.number_message in msg for msg in messages) == 1
        assert sum("'astep' keyword" in msg for msg in messages) == 1
        assert all(record.filename == __file__ for record in records)
        assert geometry._orientation_rad == 0.5
        assert geometry._step == 0.2

    @pytest.mark.parametrize('value', [0.5, np.pi / 7])
    def test_positional_number_bit_identical(self, value):
        with pytest.warns(PhotutilsDeprecationWarning,
                          match=self.number_message):
            geometry = EllipseGeometry(50.0, 50.0, 10.0, 0.3, value)
        expected = EllipseGeometry(50.0, 50.0, 10.0, 0.3, value * u.rad)
        assert geometry._orientation_rad == expected._orientation_rad
        assert geometry._orientation_rad == value

    def test_pa_keyword_number(self):
        records, geometry = record_deprecation_warnings(
            lambda: EllipseGeometry(50.0, 50.0, 10.0, 0.3, pa=0.5))
        assert len(records) == 1
        assert "'pa' was deprecated" in str(records[0].message)
        assert records[0].filename == __file__
        assert geometry._orientation_rad == 0.5

    def test_pa_keyword_quantity(self):
        records, geometry = record_deprecation_warnings(
            lambda: EllipseGeometry(50.0, 50.0, 10.0, 0.3,
                                    pa=30.0 * u.deg))
        assert len(records) == 1
        assert "'pa' was deprecated" in str(records[0].message)
        assert records[0].filename == __file__
        assert_allclose(geometry._orientation_rad, np.pi / 6)

    @pytest.mark.parametrize(('args', 'kwargs'),
                             [((0.5 * u.rad,), {'pa': 0.5}),
                              ((), {'orientation': 0.5 * u.rad, 'pa': 0.5})])
    def test_pa_and_orientation(self, args, kwargs):
        match = 'cannot specify both "pa" and "orientation"'
        with (pytest.warns(PhotutilsDeprecationWarning, match="'pa'"),
              pytest.raises(TypeError, match=match)):
            EllipseGeometry(50.0, 50.0, 10.0, 0.3, *args, **kwargs)

    def test_pa_attribute(self):
        geometry = EllipseGeometry(50.0, 50.0, 10.0, 0.3, 0.5 * u.rad)
        with pytest.warns(PhotutilsDeprecationWarning,
                          match="'pa' attribute") as record:
            geometry.pa = 0.7
        assert len(record) == 1
        assert record[0].filename == __file__
        assert geometry._orientation_rad == 0.7
        with pytest.warns(PhotutilsDeprecationWarning,
                          match="'pa' attribute") as record:
            value = geometry.pa
        assert len(record) == 1
        assert record[0].filename == __file__
        assert isinstance(value, float)
        assert value == 0.7

    def test_pa_non_angular_unit(self):
        with (pytest.warns(PhotutilsDeprecationWarning, match="'pa'"),
              pytest.raises(u.UnitsError)):
            EllipseGeometry(50.0, 50.0, 10.0, 0.3, pa=30.0 * u.m)

    def test_old_names(self):
        with pytest.warns(PhotutilsDeprecationWarning, match="'eps'"):
            geometry = EllipseGeometry(50.0, 50.0, 10.0, eps=0.3,
                                       orientation=0.5 * u.rad)
        with pytest.warns(PhotutilsDeprecationWarning, match="'pa'"):
            geometry = EllipseGeometry(50.0, 50.0, 10.0, 0.3, pa=30.0 * u.deg)
        assert_allclose(geometry._orientation_rad, np.pi / 6)
        with pytest.warns(PhotutilsDeprecationWarning, match="'pa'"):
            geometry = EllipseGeometry(50.0, 50.0, 10.0, 0.3, pa=0.5)
        with pytest.warns(PhotutilsDeprecationWarning, match="'pa'"):
            assert geometry.pa == 0.5
        with pytest.warns(PhotutilsDeprecationWarning, match="'pa'"):
            geometry.pa = 0.7
        assert_allclose(geometry.orientation.to_value(u.rad), 0.7)
        with pytest.warns(PhotutilsDeprecationWarning, match="'eps'"):
            geometry.eps = 0.1
        assert geometry.ellipticity == 0.1

    @pytest.mark.parametrize(('name', 'private_name', 'value'),
                             [('astep', '_step', 0.2),
                              ('linear_growth', '_linear_growth', True)])
    def test_fit_setting_attributes(self, name, private_name, value):
        geometry = EllipseGeometry(50.0, 50.0, 10.0, 0.3, 0.5 * u.rad)
        match = (f"The '{name}' attribute of EllipseGeometry was "
                 'deprecated in version 3.2')
        with pytest.warns(PhotutilsDeprecationWarning,
                          match=match) as record:
            setattr(geometry, name, value)
        assert record[0].filename == __file__
        assert getattr(geometry, private_name) == value
        with pytest.warns(PhotutilsDeprecationWarning,
                          match=match) as record:
            assert getattr(geometry, name) == value
        assert record[0].filename == __file__
        assert name not in vars(geometry)

    @pytest.mark.parametrize(('old', 'new'),
                             [('x0', 'x_center'), ('y0', 'y_center')])
    def test_center_attributes(self, old, new):
        geometry = EllipseGeometry(50.0, 60.0, 10.0, 0.3, 0.5 * u.rad)
        match = f"'{old}' attribute was deprecated in version 3.2"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            assert getattr(geometry, old) == getattr(geometry, new)
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            setattr(geometry, old, 55.0)
        assert getattr(geometry, new) == 55.0
        assert old not in vars(geometry)

    @pytest.mark.parametrize(('name', 'args'),
                             [('bounding_ellipses', ()),
                              ('polar_angle_sector_limits', ()),
                              ('update_sma', (0.2,)),
                              ('reset_sma', (0.2,)),
                              ('initialize_sector_geometry', (0.1,))])
    def test_old_methods(self, name, args):
        # The sector initialization changes the geometry, so use two
        # identical instances.
        geometry = EllipseGeometry(50.0, 50.0, 10.0, 0.3, 0.5 * u.rad)
        geometry2 = copy.deepcopy(geometry)
        geometry._initialize_sector_geometry(0.1)
        geometry2._initialize_sector_geometry(0.1)
        expected = getattr(geometry, f'_{name}')(*args)
        match = f"The 'EllipseGeometry.{name}' method was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            result = getattr(geometry2, name)(*args)
        assert_allclose(result, expected)

    @pytest.mark.parametrize('name', ['sector_angular_width',
                                      'initial_polar_angle',
                                      'initial_polar_radius'])
    def test_sector_attributes(self, name):
        geometry = EllipseGeometry(50.0, 50.0, 10.0, 0.3, 0.5 * u.rad)
        match = (f"The '{name}' attribute was deprecated in version 3.2. It "
                 'is internal to the fitter and has no replacement. It will '
                 'be removed in version 4.0.')
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            value = getattr(geometry, name)
        assert record[0].filename == __file__
        assert value == getattr(geometry, f'_{name}')
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            setattr(geometry, name, 0.1)
        assert record[0].filename == __file__
        assert getattr(geometry, f'_{name}') == 0.1
        assert "'_" not in getattr(EllipseGeometry, name).__doc__

    @pytest.mark.parametrize('name', ['sector_angular_width',
                                      'initial_polar_angle',
                                      'initial_polar_radius'])
    def test_sector_attributes_zero_sma(self, name):
        """
        Test the deprecated sector attributes of a geometry with sma = 0.

        The sector attributes are not defined for the central pixel. A
        lookup emits the same single deprecation warning, at the caller
        line, as for sma > 0, and then raises an `AttributeError` that
        names the public attribute, not the private one.
        """
        geometry = EllipseGeometry(50.0, 50.0, 0.0, 0.3, 0.5 * u.rad)
        match = f"The '{name}' attribute was deprecated in version 3.2"
        with (pytest.warns(PhotutilsDeprecationWarning, match=match) as record,
              pytest.raises(AttributeError,
                            match=f"has no attribute '{name}'") as excinfo):
            getattr(geometry, name)
        assert f"'_{name}'" not in str(excinfo.value)
        assert len(record) == 1
        assert record[0].filename == __file__

    def test_fix_attribute(self):
        geometry = make_geometry(50.0, 50.0, 10.0, 0.3, 0.5 * u.rad,
                                 fix_orientation=True)
        match = ("The 'fix' attribute of EllipseGeometry was deprecated in "
                 'version 3.2 and will be removed in version 4.0.*Use the '
                 "'fix_center', 'fix_orientation', and 'fix_ellipticity' "
                 'keywords of Ellipse.fit_image or Ellipse.fit_isophote '
                 'instead.')
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            assert_array_equal(geometry.fix, [False, False, True, False])
        assert record[0].filename == __file__
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            geometry.fix = np.array([True, True, False, True])
        assert record[0].filename == __file__
        assert "'_fix'" not in EllipseGeometry.fix.__doc__
        assert_array_equal(geometry._fix, [True, True, False, True])


class TestEllipseSample:
    @pytest.mark.parametrize(('old', 'new'), SAMPLE_RENAMES.items())
    def test_old_keyword(self, data, old, new):
        kwargs = _renamed(SAMPLE_KWARGS, old, new)
        _assert_attributed(lambda: EllipseSample(data, 10.0, **kwargs),
                           n_warnings=1)

    @pytest.mark.parametrize('old', LEGACY_CLIP_KEYWORDS)
    def test_removed_keyword(self, data, old):
        _assert_attributed(lambda: EllipseSample(data, 10.0, **{old: 1}),
                           n_warnings=1, match=[f"'{old}'"])

    def test_positional(self, data):
        _assert_attributed(lambda: EllipseSample(data, 10.0, 64.0, 64.0),
                           n_warnings=1,
                           match=[("'x_center' and 'y_center' "
                                   "positionally to '__init__'")])

    def test_positional_and_old_keyword(self, data):
        _assert_attributed(
            lambda: EllipseSample(data, 10.0, 64.0, 64.0, eps=0.2),
            n_warnings=2)

    @pytest.mark.parametrize('sma', [10.0, 0.0])
    def test_update_old_keyword(self, data, sma):
        sample = EllipseSample(data, sma)
        fixed = np.zeros(4, dtype=bool)
        _assert_attributed(lambda: sample.update(fixed_parameters=fixed),
                           n_warnings=1, match=[FIXED_PARAMETERS_MESSAGE])
        assert sample.n_valid > 0

    @pytest.mark.parametrize('sma', [10.0, 0.0])
    def test_update_positional(self, data, sma):
        sample = EllipseSample(data, sma)
        fixed = np.zeros(4, dtype=bool)
        # The argument itself is deprecated, so passing it positionally
        # emits only the warning for the argument.
        _assert_attributed(lambda: sample.update(fixed), n_warnings=1,
                           match=[FIXED_PARAMETERS_MESSAGE])
        assert sample.n_valid > 0

    def test_keywords_no_warning(self, data):
        records, _ = record_deprecation_warnings(
            lambda: EllipseSample(data, 10.0, x_center=64.0,
                                  y_center=64.0).update())
        assert records == []

    def test_values_attribute(self, galaxy_image):
        sample = EllipseSample(galaxy_image, 40.0)
        sample.update()
        first = sample.intensities
        with pytest.warns(PhotutilsDeprecationWarning, match="'values'"):
            assert_array_equal(sample.values[2], first)
        with pytest.warns(PhotutilsDeprecationWarning, match="'values'"):
            sample.values = None
        assert sample.intensities is None
        sample.extract()
        assert_array_equal(sample.intensities, first)

    @pytest.mark.parametrize(('old', 'new', 'value'),
                             [('x0', 'x_center', 250.0),
                              ('y0', 'y_center', 250.0),
                              ('astep', 'step', 0.2),
                              ('eps', 'ellipticity', 0.3),
                              ('position_angle', 'orientation', 0.5 * u.rad),
                              ('integrmode', 'integration_mode', 'mean')])
    def test_old_keyword_result(self, old, new, value, galaxy_image):
        with pytest.warns(PhotutilsDeprecationWarning, match=f"'{old}'"):
            old_sample = EllipseSample(galaxy_image, 40.0, **{old: value})
        new_sample = EllipseSample(galaxy_image, 40.0, **{new: value})
        assert_array_equal(old_sample.extract(), new_sample.extract())

    @pytest.mark.parametrize('kwargs', [{'sclip': 2.0, 'n_clip': 3},
                                        {'sclip': 2.0, 'nclip': 3},
                                        {'n_clip': 3}])
    def test_clip_keywords_result(self, kwargs):
        """
        Test that the deprecated sigma-clipping keywords give the same
        sample as the equivalent ``sigma_clip``.
        """
        data = make_outlier_image()
        sigma_clip = SigmaClip(sigma=kwargs.get('sclip', 3.0), maxiters=3,
                               cenfunc='mean', stdfunc='std')
        new_sample = EllipseSample(data, 40.0, sigma_clip=sigma_clip)
        match = "Use argument 'sigma_clip' instead"
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            old_sample = EllipseSample(data, 40.0, **kwargs)
        assert len(record) == len(kwargs)
        assert_array_equal(old_sample.extract(), new_sample.extract())
        assert old_sample.n_valid < old_sample.n_total

    def test_sclip_without_iterations(self, galaxy_image):
        """
        Test that the deprecated ``sclip`` keyword alone does not clip,
        because the number of clipping iterations was zero by default.
        """
        with pytest.warns(PhotutilsDeprecationWarning, match="'sclip'"):
            sample = EllipseSample(galaxy_image, 40.0, sclip=2.0)
        assert sample.sigma_clip is None

    def test_clip_keywords_with_sigma_clip(self, galaxy_image):
        match = 'sigma_clip cannot be used with the deprecated'
        with (pytest.warns(PhotutilsDeprecationWarning, match="'n_clip'"),
              pytest.raises(ValueError, match=match)):
            EllipseSample(galaxy_image, 40.0, sigma_clip=SigmaClip(), n_clip=3)

    def test_position_angle_number(self, galaxy_image):
        records, sample = record_deprecation_warnings(
            lambda: EllipseSample(galaxy_image, 40.0, position_angle=0.5))
        assert len(records) == 1
        assert "'position_angle' was deprecated" in str(records[0].message)
        assert records[0].filename == __file__
        assert sample.geometry._orientation_rad == 0.5

    def test_position_angle_quantity(self, galaxy_image):
        records, sample = record_deprecation_warnings(
            lambda: EllipseSample(galaxy_image, 40.0,
                                  position_angle=30.0 * u.deg))
        assert len(records) == 1
        assert "'position_angle' was deprecated" in str(records[0].message)
        assert records[0].filename == __file__
        assert_allclose(sample.geometry._orientation_rad, np.pi / 6)

    def test_positional_number(self, galaxy_image):
        records, sample = record_deprecation_warnings(
            lambda: EllipseSample(galaxy_image, 40.0, 256.0, 256.0, 0.1, 0.2,
                                  0.5))
        assert len(records) == 1
        assert 'positionally' in str(records[0].message)
        assert records[0].filename == __file__
        assert sample.geometry._orientation_rad == 0.5

    @pytest.mark.parametrize(('old', 'new'),
                             [('mean', 'intensity'),
                              ('actual_points', 'n_valid'),
                              ('total_points', 'n_total'),
                              ('integrmode', 'integration_mode')])
    def test_old_attributes(self, old, new, galaxy_image):
        sample = EllipseSample(galaxy_image, 40.0)
        sample.update()
        with pytest.warns(PhotutilsDeprecationWarning, match=f"'{old}'"):
            assert getattr(sample, old) == getattr(sample, new)
        with pytest.warns(PhotutilsDeprecationWarning, match=f"'{old}'"):
            setattr(sample, old, getattr(sample, new))

    @pytest.mark.parametrize(('name', 'value', 'default'),
                             [('sclip', 2.0, 3.0), ('n_clip', 3, 0),
                              ('nclip', 3, 0)])
    def test_clip_attributes(self, name, value, default, galaxy_image):
        """
        Test that the deprecated sigma-clipping attributes give the values
        of the ``sigma_clip`` attribute.
        """
        match = f"The '{name}' attribute was deprecated.*Use 'sigma_clip'"
        sample = EllipseSample(galaxy_image, 40.0,
                               sigma_clip=SigmaClip(sigma=2.0, maxiters=3))
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            assert getattr(sample, name) == value

        sample = EllipseSample(galaxy_image, 40.0)
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            assert getattr(sample, name) == default

    def test_clip_attributes_set(self, galaxy_image):
        """
        Test that setting the deprecated sigma-clipping attributes sets the
        ``sigma_clip`` attribute.
        """
        sample = EllipseSample(galaxy_image, 40.0)
        with pytest.warns(PhotutilsDeprecationWarning, match="'n_clip'"):
            sample.n_clip = 3
        assert sample.sigma_clip.sigma == 3.0
        assert sample.sigma_clip.maxiters == 3

        with pytest.warns(PhotutilsDeprecationWarning, match="'sclip'"):
            sample.sclip = 2.0
        assert sample.sigma_clip.sigma == 2.0
        assert sample.sigma_clip.maxiters == 3

        with pytest.warns(PhotutilsDeprecationWarning, match="'nclip'"):
            sample.nclip = 0
        assert sample.sigma_clip is None

    def test_clip_attributes_set_sclip_first(self, galaxy_image):
        """
        Test that a ``sclip`` value set without sigma clipping is used when
        ``n_clip`` is set later.
        """
        sample = EllipseSample(galaxy_image, 40.0)
        with pytest.warns(PhotutilsDeprecationWarning, match="'sclip'"):
            sample.sclip = 2.5
        assert sample.sigma_clip is None
        with pytest.warns(PhotutilsDeprecationWarning, match="'sclip'"):
            assert sample.sclip == 2.5

        with pytest.warns(PhotutilsDeprecationWarning, match="'n_clip'"):
            sample.n_clip = 3
        assert sample.sigma_clip.sigma == 2.5
        assert sample.sigma_clip.maxiters == 3

    def test_clip_attributes_keep_settings(self, galaxy_image):
        """
        Test that setting the deprecated sigma-clipping attributes keeps the
        other settings of the ``sigma_clip`` attribute.
        """
        sigma_clip = SigmaClip(sigma_lower=2.0, sigma_upper=4.0, maxiters=3,
                               cenfunc='median', stdfunc='mad_std')
        sample = EllipseSample(galaxy_image, 40.0, sigma_clip=sigma_clip)
        with pytest.warns(PhotutilsDeprecationWarning, match="'n_clip'"):
            sample.n_clip = 5
        assert sample.sigma_clip.maxiters == 5
        assert sample.sigma_clip.sigma_lower == 2.0
        assert sample.sigma_clip.sigma_upper == 4.0
        assert sample.sigma_clip.cenfunc == 'median'
        assert sample.sigma_clip.stdfunc == 'mad_std'

        # A new sigma value replaces the lower and upper values.
        with pytest.warns(PhotutilsDeprecationWarning, match="'sclip'"):
            sample.sclip = 2.5
        assert sample.sigma_clip.sigma_lower == 2.5
        assert sample.sigma_clip.sigma_upper == 2.5
        assert sample.sigma_clip.maxiters == 5
        assert sample.sigma_clip.cenfunc == 'median'


class TestEllipse:
    def test_init_old_keyword(self, data):
        _assert_attributed(lambda: Ellipse(data, threshold=0.1),
                           n_warnings=1)

    def test_init_positional(self, data):
        geometry = _make_geometry()
        _assert_attributed(lambda: Ellipse(data, geometry), n_warnings=1,
                           match=["'geometry' positionally to '__init__'"])

    def test_init_positional_and_old_keyword(self, data):
        geometry = _make_geometry()
        _assert_attributed(lambda: Ellipse(data, geometry, threshold=0.1),
                           n_warnings=2)

    @pytest.mark.parametrize(('old', 'new'), FIT_IMAGE_RENAMES.items())
    def test_fit_image_old_keyword(self, data, old, new):
        ellipse = Ellipse(data)
        kwargs = _renamed(FIT_IMAGE_KWARGS, old, new)
        _assert_attributed(lambda: ellipse.fit_image(**kwargs),
                           n_warnings=1)

    @pytest.mark.parametrize('old', LEGACY_CLIP_KEYWORDS)
    def test_fit_image_removed_keyword(self, data, old):
        ellipse = Ellipse(data)
        _assert_attributed(
            lambda: ellipse.fit_image(max_sma=12.0, **{old: 1}),
            n_warnings=1, match=[f"'{old}'"])

    def test_fit_image_positional(self, data):
        ellipse = Ellipse(data)
        _assert_attributed(lambda: ellipse.fit_image(10.0, 8.0, 12.0),
                           n_warnings=1,
                           match=["positionally to 'fit_image'"])

    def test_fit_image_positional_and_old_keyword(self, data):
        ellipse = Ellipse(data)
        _assert_attributed(lambda: ellipse.fit_image(10.0, 8.0, maxsma=12.0),
                           n_warnings=2)

    @pytest.mark.parametrize(('old', 'new'), FIT_ISOPHOTE_RENAMES.items())
    def test_fit_isophote_old_keyword(self, data, old, new):
        ellipse = Ellipse(data)
        kwargs = _renamed(FIT_ISOPHOTE_KWARGS, old, new)
        _assert_attributed(lambda: ellipse.fit_isophote(10.0, **kwargs),
                           n_warnings=1)

    @pytest.mark.parametrize('old', ['maxgerr', 'going_inwards',
                                     *LEGACY_CLIP_KEYWORDS])
    def test_fit_isophote_removed_keyword(self, data, old):
        ellipse = Ellipse(data)
        _assert_attributed(lambda: ellipse.fit_isophote(10.0, **{old: 1}),
                           n_warnings=1, match=[f"'{old}'"])

    def test_fit_isophote_positional(self, data):
        ellipse = Ellipse(data)
        _assert_attributed(lambda: ellipse.fit_isophote(10.0, 0.1),
                           n_warnings=1,
                           match=["'step' positionally to 'fit_isophote'"])

    def test_fit_isophote_positional_and_old_keyword(self, data):
        ellipse = Ellipse(data)
        _assert_attributed(lambda: ellipse.fit_isophote(10.0, 0.1, nclip=0),
                           n_warnings=2)

    def test_keywords_no_warning(self, data):
        def use_keywords():
            ellipse = Ellipse(data, geometry=_make_geometry())
            ellipse.fit_image(sma_start=10.0, max_sma=15.0)
            ellipse.fit_isophote(10.0, step=0.1)

        records, _ = record_deprecation_warnings(use_keywords)
        assert records == []

    def test_threshold(self, galaxy_image):
        geometry = EllipseGeometry(250.0, 260.0, 10.0, 0.2, 0.0 * u.rad)
        match = "'threshold' was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            ellipse = Ellipse(galaxy_image, geometry=geometry, threshold=0.1)

        match = "The 'Ellipse.set_threshold' method was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            ellipse.set_threshold(0.1)

        # The object centerer is not run.
        assert geometry.x_center == 250.0
        assert geometry.y_center == 260.0

    @pytest.mark.parametrize(('old', 'new'), FIT_IMAGE_RENAMES.items())
    def test_fit_image_old_keyword_result(self, galaxy_image, old, new):
        ellipse = Ellipse(galaxy_image)
        value = FIT_IMAGE_CHANGED[new]
        # A max_sma of 30 limits the runtime. The minimum valid fraction
        # changes only the outer isophotes, near the image edges. A linear
        # step of 0.1 pixels would fit thousands of isophotes.
        extra = {'max_sma': {}, 'min_valid_fraction': {},
                 'linear_growth': {'step': 5.0, 'max_sma': 30.0}}.get(
                     new, {'max_sma': 30.0})
        expected = ellipse.fit_image(**{new: value}, **extra)
        # The value must change the result, so that a shim that dropped
        # the keyword would fail.
        assert not _isophote_lists_equal(expected, ellipse.fit_image(**extra))
        with pytest.warns(PhotutilsDeprecationWarning, match=f"'{old}'"):
            result = ellipse.fit_image(**{old: value}, **extra)
        assert _isophote_lists_equal(result, expected)
        with (pytest.warns(PhotutilsDeprecationWarning, match=f"'{old}'"),
              pytest.raises(TypeError)):
            ellipse.fit_image(**{old: value, new: value}, **extra)

    @pytest.mark.parametrize(('old', 'new'), FIT_ISOPHOTE_RENAMES.items())
    def test_fit_isophote_old_keyword_result(self, galaxy_image, old, new):
        value = FIT_ISOPHOTE_CHANGED[new]
        geometry = EllipseGeometry(256.0, 256.0, 10.0, 0.2, 0.0 * u.deg)
        ellipse = Ellipse(galaxy_image, geometry=geometry)
        # The minimum valid fraction has an effect only when data points
        # are discarded. Linear growth with the default step narrows the
        # sampling annulus. In the 'bilinear' mode, this only shifts the
        # starting angle of the path slightly. The 'mean' mode falls back to
        # the 'bilinear' mode for the narrow annulus, which changes the
        # result clearly.
        sigma_clip = SigmaClip(sigma=1.0, maxiters=1, cenfunc='mean',
                               stdfunc='std')
        extra = {'min_valid_fraction': {'sigma_clip': sigma_clip},
                 'linear_growth': {'integration_mode': 'mean'}}.get(new, {})
        expected = ellipse.fit_isophote(40.0, **{new: value}, **extra)
        # The value must change the result, so that a shim that dropped
        # the keyword would fail.
        default = ellipse.fit_isophote(40.0, **extra)
        assert not _isophotes_equal(expected, default)
        with pytest.warns(PhotutilsDeprecationWarning, match=f"'{old}'"):
            result = ellipse.fit_isophote(40.0, **{old: value}, **extra)
        assert _isophotes_equal(result, expected)
        with (pytest.warns(PhotutilsDeprecationWarning, match=f"'{old}'"),
              pytest.raises(TypeError)):
            ellipse.fit_isophote(40.0, **{old: value, new: value}, **extra)

    @pytest.mark.parametrize('kwargs', LEGACY_CLIP_KWARGS)
    def test_fit_image_clip_keywords_result(self, galaxy_image, kwargs):
        ellipse = Ellipse(galaxy_image)
        expected = ellipse.fit_image(max_sma=60.0,
                                     sigma_clip=_legacy_sigma_clip())
        # The clipping must change the result, so that a shim that dropped
        # the keywords would fail.
        assert not _isophote_lists_equal(expected,
                                         ellipse.fit_image(max_sma=60.0))
        match = "Use argument 'sigma_clip' instead"
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            result = ellipse.fit_image(max_sma=60.0, **kwargs)
        assert len(record) == 2
        assert _isophote_lists_equal(result, expected)

    @pytest.mark.parametrize('kwargs', LEGACY_CLIP_KWARGS)
    def test_fit_isophote_clip_keywords_result(self, galaxy_image,
                                               kwargs):
        ellipse = Ellipse(galaxy_image)
        expected = ellipse.fit_isophote(40.0, sigma_clip=_legacy_sigma_clip())
        assert not _isophotes_equal(expected, ellipse.fit_isophote(40.0))
        match = "Use argument 'sigma_clip' instead"
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            result = ellipse.fit_isophote(40.0, **kwargs)
        assert len(record) == 2
        assert _isophotes_equal(result, expected)

    def test_fit_image_positional_clip_values(self, galaxy_image):
        """
        Test that the deprecated sigma-clipping values keep their
        positions in the argument list.
        """
        ellipse = Ellipse(galaxy_image)
        expected = ellipse.fit_image(max_sma=60.0,
                                     sigma_clip=_legacy_sigma_clip())
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            result = ellipse.fit_image(None, 0.0, 60.0, 0.1, 0.05, 10, 50, 0.7,
                                       0.5, 2.5, 3)
        messages = sorted(str(item.message) for item in record)
        assert len(messages) == 3
        assert messages[0].startswith("'n_clip' was deprecated")
        assert messages[1].startswith("'sclip' was deprecated")
        assert 'positional' in messages[2]
        assert _isophote_lists_equal(result, expected)

    @pytest.mark.parametrize('method', ['fit_image', 'fit_isophote'])
    def test_clip_keywords_with_sigma_clip(self, galaxy_image, method):
        ellipse = Ellipse(galaxy_image)
        args = (40.0,) if method == 'fit_isophote' else ()
        match = 'sigma_clip cannot be used with the deprecated'
        with (pytest.warns(PhotutilsDeprecationWarning, match="'n_clip'"),
              pytest.raises(ValueError, match=match)):
            getattr(ellipse, method)(*args, sigma_clip=SigmaClip(), n_clip=3)

    def test_fit_image_positional_order_unchanged(self, galaxy_image):
        ellipse = Ellipse(galaxy_image)
        expected = ellipse.fit_image(sma_start=20.0, min_sma=5.0,
                                     max_sma=60.0)
        with pytest.warns(PhotutilsDeprecationWarning, match='positional'):
            result = ellipse.fit_image(20.0, 5.0, 60.0)
        assert_array_equal(result.sma, expected.sma)

    def test_measure_isophotes_has_no_shims(self, galaxy_image,
                                            galaxy_isolist):
        ellipse = Ellipse(galaxy_image)
        for old in ('sclip', 'n_clip', 'integrmode'):
            with pytest.raises(TypeError):
                ellipse.measure_isophotes(galaxy_isolist, **{old: 3.0})
        result = ellipse.measure_isophotes(galaxy_isolist,
                                           sigma_clip=SigmaClip(),
                                           integration_mode='mean')
        assert len(result) == len(galaxy_isolist)


class TestEllipseFitter:
    @pytest.mark.parametrize(('old', 'new'), FITTER_RENAMES.items())
    def test_old_keyword(self, data, old, new):
        kwargs = _renamed(FITTER_KWARGS, old, new)
        sample = EllipseSample(data, 10.0)
        sample.update()
        _assert_attributed(lambda: EllipseFitter(sample).fit(**kwargs),
                           n_warnings=2)

    @pytest.mark.parametrize('old', ['maxgerr', 'going_inwards'])
    def test_removed_keyword(self, data, old):
        sample = EllipseSample(data, 10.0)
        sample.update()
        _assert_attributed(lambda: EllipseFitter(sample).fit(**{old: 1}),
                           n_warnings=2,
                           match=['EllipseFitter was deprecated', f"'{old}'"])

    @pytest.mark.parametrize(('old', 'new'), FITTER_RENAMES.items())
    def test_old_keyword_result(self, galaxy_image, old, new):
        """
        Test that the renamed fit keywords give the same result as the new
        names.

        The ellipse with a semimajor axis length of 300 pixels extends
        beyond the image, so the minimum valid fraction changes its fit.
        """
        value = FITTER_CHANGED[new]
        sma = 300.0 if new == 'min_valid_fraction' else 40.0

        def fit(**kwargs):
            sample = EllipseSample(galaxy_image, sma, ellipticity=0.3)
            isophote = _EllipseFitter(sample).fit(**kwargs)
            return (isophote.intensity, isophote.ellipticity, isophote.n_iter,
                    isophote.stop_code)

        expected = fit(**{new: value})
        # The value must change the result, so that a shim that dropped
        # the keyword would fail.
        assert expected != fit()
        with pytest.warns(PhotutilsDeprecationWarning, match=f"'{old}'"):
            result = fit(**{old: value})
        assert result == expected
        with (pytest.warns(PhotutilsDeprecationWarning, match=f"'{old}'"),
              pytest.raises(TypeError)):
            fit(**{old: value, new: value})

    def test_class(self, galaxy_image):
        sample = EllipseSample(galaxy_image, 40.0)
        match = 'EllipseFitter.*Ellipse.fit_isophote'
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            fitter = EllipseFitter(sample)
        assert fitter.fit().valid


class TestBuildEllipseModel:
    def test_positional(self, isolist):
        _assert_attributed(
            lambda: build_ellipse_model((128, 128), isolist, 0.0),
            n_warnings=2,
            match=["The 'build_ellipse_model' function was deprecated",
                   "'fill' positionally to 'build_ellipse_model'"])

    def test_keyword_no_positional_warning(self, isolist):
        match = "The 'build_ellipse_model' function was deprecated"
        records, _ = record_deprecation_warnings(
            lambda: build_ellipse_model((128, 128), isolist, fill=0.0))
        assert len(records) == 1
        assert match in str(records[0].message)

    def test_matches_make_model_image(self, galaxy_image, galaxy_isolist):
        """
        Test that the deprecated function gives the same image as the
        method.
        """
        data = galaxy_image
        isolist = galaxy_isolist
        match = "The 'build_ellipse_model' function was deprecated"
        for kwargs in ({}, {'high_harmonics': True}, {'sma_interval': 0.37}):
            model = isolist.make_model_image(data.shape, fill_value=1.0,
                                             **kwargs)
            with pytest.warns(PhotutilsDeprecationWarning, match=match):
                old = build_ellipse_model(data.shape, isolist, fill=1.0,
                                          **kwargs)
            assert_array_equal(model, old)


class TestIsophoteList:
    def test_to_table_positional(self, isolist):
        _assert_attributed(lambda: isolist.to_table(['sma']),
                           n_warnings=1,
                           match=["'columns' positionally to 'to_table'"])

    def test_to_table_old_column_name(self, galaxy_isolist):
        """
        Test that an old column name gives a column with the new name.
        """
        match = "'eps' attribute was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            tbl = galaxy_isolist.to_table(columns=['eps'])
        assert tbl.colnames == ['ellipticity']

    def test_to_table_old_column_warns_once(self, galaxy_isolist):
        match = "'niter' attribute was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning,
                          match=match) as record:
            tbl = galaxy_isolist.to_table(columns=['sma', 'niter'])
        assert len(record) == 1
        assert record[0].filename == __file__
        assert tbl.colnames == ['sma', 'n_iter']

    def test_niter_attribute(self, galaxy_isolist):
        match = "'niter' attribute was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            n_iter = galaxy_isolist.niter
        assert_allclose(n_iter, galaxy_isolist.n_iter)

    @pytest.mark.parametrize(('old_name', 'new_name'),
                             [('tflux_e', 'total_flux_ellipse'),
                              ('tflux_c', 'total_flux_circle'),
                              ('npix_e', 'n_pixels_ellipse'),
                              ('npix_c', 'n_pixels_circle')])
    def test_flux_attributes(self, galaxy_isolist, old_name, new_name):
        isolist = galaxy_isolist
        isophote = isolist[2]
        match = f"'{old_name}' attribute was deprecated in version 3.2"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            value = getattr(isophote, old_name)
        assert value == getattr(isophote, new_name)
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            values = getattr(isolist, old_name)
        assert_allclose(values, getattr(isolist, new_name))

        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            tbl = isolist.to_table(columns=[old_name])
        assert tbl.colnames == [new_name]

        tbl = isolist.to_table(columns=isolist.properties)
        assert new_name in tbl.colnames
        assert old_name not in tbl.colnames
        match = f"'{old_name}' was deprecated in version 3.2"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            column = tbl[old_name]
        assert_allclose(column, tbl[new_name])

    def test_version_3_0_column(self, galaxy_isolist):
        tbl = galaxy_isolist.to_table(
            columns=galaxy_isolist.properties)
        match = "'niter' was deprecated in version 3.0"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            _ = tbl['niter']

    def test_grad_error_column(self, galaxy_isolist):
        """
        Regression test to ensure that deprecated column names are still
        accepted by ``to_table``, not rejected by the new column-name
        validation.
        """
        isolist = galaxy_isolist
        match = "'grad_error' attribute was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            tbl = isolist.to_table(columns=['grad_error'])
        assert tbl.colnames == ['gradient_err']

    def test_grad_rerror_column(self, galaxy_isolist):
        """
        Regression test for the deprecated ``grad_rerror`` column name,
        which was removed by mistake in version 3.1.
        """
        isolist = galaxy_isolist
        tbl = isolist.to_table(columns=isolist.properties)
        assert 'grad_rerror' not in tbl.colnames

        match = "'grad_rerror' was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as rec:
            values = tbl['grad_rerror']
        assert len(rec) == 1
        assert_equal(values, tbl['gradient_rel_err'])

        match = "'grad_rerror' column was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as rec:
            tbl2 = isolist.to_table(columns=['grad_rerror'])
        assert len(rec) == 1
        assert tbl2.colnames == ['gradient_rel_err']
        assert_equal(tbl2['gradient_rel_err'], isolist.gradient_rel_err)

    @pytest.mark.parametrize(('old', 'new'), RENAMED.items())
    def test_old_attributes(self, galaxy_isolist, old, new):
        since = '3.0' if old == 'nflag' else '3.2'
        match = f"'{old}' attribute was deprecated in version {since}"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            old_values = getattr(galaxy_isolist, old)
        assert_array_equal(old_values, getattr(galaxy_isolist, new))
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            assert_equal(getattr(galaxy_isolist[5], old),
                         getattr(galaxy_isolist[5], new))

    def test_old_table_column(self, galaxy_isolist):
        tbl = galaxy_isolist.to_table(columns=galaxy_isolist.properties)
        with pytest.warns(PhotutilsDeprecationWarning, match='intens_err'):
            assert_array_equal(tbl['intens_err'], galaxy_isolist.intensity_err)

    def test_pa_attributes(self, galaxy_isolist):
        isolist = galaxy_isolist
        with pytest.warns(PhotutilsDeprecationWarning, match="'pa'"):
            pa = isolist.pa
        assert not isinstance(pa, u.Quantity)
        assert_allclose(pa, isolist.orientation.to_value(u.rad))
        with pytest.warns(PhotutilsDeprecationWarning, match="'pa_err'"):
            assert_allclose(isolist.pa_err,
                            isolist.orientation_err.to_value(u.rad))
        tbl = isolist.to_table()
        with pytest.warns(PhotutilsDeprecationWarning, match="'pa'"):
            assert_array_equal(tbl['pa'], isolist.orientation)

    @pytest.mark.parametrize('name', ['main', 'all'])
    def test_to_table_shortcuts(self, galaxy_isolist, name):
        with pytest.warns(PhotutilsDeprecationWarning, match=name) as record:
            tbl = galaxy_isolist.to_table(columns=name)
        assert len(record) == 1
        assert record[0].filename == __file__
        expected = (galaxy_isolist.default_columns if name == 'main'
                    else galaxy_isolist.properties)
        assert tbl.colnames == expected

    def test_get_names(self):
        isolist = IsophoteList([])
        match = "The 'IsophoteList.get_names' method was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            assert isolist.get_names() == isolist.properties
        assert record[0].filename == __file__

    def test_from_table_copy_old_attribute(self, galaxy_isolist):
        """
        Test an old attribute name of a copied isophote from a table.
        """
        tbl = Table(galaxy_isolist.to_table(columns=galaxy_isolist.properties))
        result = IsophoteList.from_table(tbl)
        iso = copy.deepcopy(result[3])
        assert iso.sample is None
        with pytest.warns(PhotutilsDeprecationWarning, match='intens'):
            assert iso.intens == result[3].intensity

    def test_from_table_old_column_names(self, galaxy_isolist):
        tbl = QTable(galaxy_isolist.to_table())
        tbl.rename_column('intensity', 'intens')
        tbl.rename_column('orientation', 'pa')
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            result = IsophoteList.from_table(tbl)
        assert len(record) == 2
        assert_array_equal(result.intensity, galaxy_isolist.intensity)
        assert_allclose(result.orientation.to_value(u.deg),
                        galaxy_isolist.orientation.to_value(u.deg))

    def test_center_table_columns(self, galaxy_isolist):
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            tbl = galaxy_isolist.to_table(columns=['sma', 'x0', 'y0_err'])
        assert len(record) == 2
        assert "'x0' attribute" in str(record[0].message)
        assert "'y0_err' attribute" in str(record[1].message)
        assert tbl.colnames == ['sma', 'x_center', 'y_center_err']

        tbl = QTable(galaxy_isolist.to_table())
        tbl.rename_column('x_center', 'x0')
        tbl.rename_column('y_center', 'y0')
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            result = IsophoteList.from_table(tbl)
        assert len(record) == 2
        assert_array_equal(result.x_center, galaxy_isolist.x_center)
        assert_array_equal(result.y_center, galaxy_isolist.y_center)

    def test_from_table_invalid_value_old_name(self):
        tbl = make_geometry_table()
        tbl.rename_column('ellipticity', 'eps')
        tbl['eps'][3] = 1.0
        with (pytest.warns(PhotutilsDeprecationWarning, match="'eps'"),
              pytest.raises(ValueError, match=r"'eps' column.*row 3\b")):
            IsophoteList.from_table(tbl)


class TestIsophote:
    def test_niter_attribute(self, galaxy_isolist):
        isophote = galaxy_isolist[2]
        match = "'niter' attribute was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            n_iter = isophote.niter
        assert n_iter == isophote.n_iter

    def test_pa_attributes(self, galaxy_isolist):
        isolist = galaxy_isolist
        iso = isolist[20]
        assert np.isfinite(iso.orientation_err)
        with pytest.warns(PhotutilsDeprecationWarning, match="'pa'"):
            pa = iso.pa
        assert pa == iso.geometry._orientation_rad
        assert not isinstance(pa, u.Quantity)
        with pytest.warns(PhotutilsDeprecationWarning, match="'pa_err'"):
            pa_err = iso.pa_err
        assert not isinstance(pa_err, u.Quantity)
        assert_allclose(pa_err, iso.orientation_err.to_value(u.rad))

        match = "'pa_err' attribute was deprecated in version 3.2"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            tbl = isolist.to_table(columns=['sma', 'pa_err'])
        assert tbl.colnames == ['sma', 'orientation_err']
        assert tbl['orientation_err'].unit == u.deg

    @pytest.mark.parametrize(('old', 'new', 'since'),
                             [(old, *value)
                              for old, value in SETTABLE_RENAMED.items()])
    def test_old_attribute_assignment(self, galaxy_image, old, new,
                                      since):
        iso = _make_isophote(galaxy_image)
        match = f"'{old}' attribute was deprecated in version {since}"
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            setattr(iso, old, 7)
        assert record[0].filename == __file__
        assert getattr(iso, new) == 7
        assert old not in vars(iso)
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            assert getattr(iso, old) == 7
        assert record[0].filename == __file__

    def test_old_attribute_assignment_changes_list(self, galaxy_isolist):
        expected = galaxy_isolist[5].intensity - 50.0
        with pytest.warns(PhotutilsDeprecationWarning, match="'intens'"):
            galaxy_isolist[5].intens = expected
        assert galaxy_isolist.intensity[5] == expected

    def test_pa_err_assignment(self, galaxy_image):
        iso = _make_isophote(galaxy_image)
        match = "'pa_err' attribute was deprecated in version 3.2"
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            iso.pa_err = np.pi / 4
        assert record[0].filename == __file__
        assert_allclose(iso.orientation_err.to_value(u.deg), 45.0)
        assert 'pa_err' not in vars(iso)

        for name in ('pa', 'eps', 'x0', 'y0'):
            with pytest.raises(AttributeError):
                setattr(iso, name, 0.5)
            assert name not in vars(iso)
        match = "'eps'"
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            assert iso.eps == iso.ellipticity
        assert record[0].filename == __file__
        with pytest.warns(PhotutilsDeprecationWarning, match="'pa'") as record:
            assert iso.pa == iso.geometry._orientation_rad
        assert record[0].filename == __file__

    @pytest.mark.filterwarnings('ignore::photutils.utils.exceptions.'
                                'PhotutilsDeprecationWarning')
    def test_comparisons(self, galaxy_image):
        """
        Test the deprecated comparisons of isophotes by semimajor axis
        length.
        """
        sma1 = 40.0
        sma2 = 100.0
        k = 5
        sample0 = EllipseSample(galaxy_image, sma1 + k)
        sample1 = EllipseSample(galaxy_image, sma1 + k)
        sample2 = EllipseSample(galaxy_image, sma2 + k)
        sample0._update(fixed_parameters=DEFAULT_FIX)
        sample1._update(fixed_parameters=DEFAULT_FIX)
        sample2._update(fixed_parameters=DEFAULT_FIX)
        iso0 = Isophote(sample0, k, valid=True, stop_code=0)
        iso1 = Isophote(sample1, k, valid=True, stop_code=0)
        iso2 = Isophote(sample2, k, valid=True, stop_code=0)

        assert iso1 < iso2
        assert iso2 > iso1
        assert iso1 <= iso2
        assert iso2 >= iso1
        assert iso1 != iso2
        assert iso0 == iso1

        # Objects without a semimajor axis length cannot be ordered and
        # are never equal to an isophote.
        match = 'not supported between instances'
        for other in (sample1, None, 1.0):
            with pytest.raises(TypeError, match=match):
                assert iso1 < other
            with pytest.raises(TypeError, match=match):
                assert iso1 > other
            with pytest.raises(TypeError, match=match):
                assert iso1 <= other
            with pytest.raises(TypeError, match=match):
                assert iso1 >= other
            assert iso1 != other
            assert not iso1 == other  # noqa: SIM201

    def test_comparisons_warn(self, galaxy_isolist):
        match = 'omparing isophotes'
        for compare in (lambda a, b: a < b, lambda a, b: a > b,
                        lambda a, b: a <= b, lambda a, b: a >= b,
                        lambda a, b: a == b):
            with pytest.warns(PhotutilsDeprecationWarning, match=match):
                compare(galaxy_isolist[1], galaxy_isolist[2])

    def test_fix_geometry_method(self, galaxy_image):
        sample = EllipseSample(galaxy_image, 20.0)
        sample._update(fixed_parameters=DEFAULT_FIX)
        iso = Isophote(sample, 0, valid=True, stop_code=0)
        match = "The 'Isophote.fix_geometry' method was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            iso.fix_geometry(iso)


class TestHarmonicFunctions:
    def test_functions(self):
        phi = np.linspace(0.0, 2.0 * np.pi, 20, endpoint=False)
        coeffs = np.array([1.0, 0.1, 0.2, 0.3, 0.4])
        match = "The 'first_and_second_harmonic_function' function was"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            values = harmonics.first_and_second_harmonic_function(phi, coeffs)
        match = "The 'fit_first_and_second_harmonics' function was"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            fit_coeffs, _ = harmonics.fit_first_and_second_harmonics(phi,
                                                                     values)
        assert_allclose(fit_coeffs, coeffs, atol=1.0e-10)
        match = "The 'fit_upper_harmonic' function was"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            fit_coeffs, _ = harmonics.fit_upper_harmonic(phi, values, 3)
        assert fit_coeffs.shape == (3,)


class TestIntegratorConstants:
    @pytest.mark.parametrize('name', ['BILINEAR', 'NEAREST_NEIGHBOR', 'MEAN',
                                      'MEDIAN', 'INTEGRATORS'])
    def test_constants(self, name):
        assert name not in integrator.__all__
        assert name not in vars(photutils.isophote)
        with pytest.warns(PhotutilsDeprecationWarning, match=name):
            value = getattr(photutils.isophote, name)
        with pytest.warns(PhotutilsDeprecationWarning, match=name):
            assert getattr(integrator, name) == value

    @pytest.mark.parametrize('func', [_from_package_import,
                                      _from_module_import,
                                      _attribute_access])
    def test_warns_once(self, func):
        """
        Test that each way of using a deprecated constant emits exactly one
        warning at the line of the caller, even when repeated warnings are
        shown.
        """
        records, _ = record_deprecation_warnings(func)
        assert len(records) == 1
        assert 'MEAN was deprecated' in str(records[0].message)
        assert records[0].filename == __file__

    def test_silent_uses(self):
        def uses():
            namespace = {}
            exec(  # noqa: S102
                'from photutils.isophote import *', namespace)  # nosec B102
            dir(photutils.isophote)
            dir(integrator)
            assert not hasattr(photutils.isophote, 'nonexistent')
            assert not hasattr(integrator, 'nonexistent')

        records, _ = record_deprecation_warnings(uses)
        assert records == []

    @pytest.mark.parametrize('patch', [_no_frame_inspection,
                                       _shallow_call_stack])
    def test_without_import_probe(self, monkeypatch, patch):
        """
        Test that a deprecated constant still warns if the caller cannot be
        inspected, e.g., on a Python implementation without
        ``sys._getframe``.
        """
        patch(monkeypatch)
        with pytest.warns(PhotutilsDeprecationWarning, match='MEAN'):
            assert photutils.isophote.MEAN == 'mean'
