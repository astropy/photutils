# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Base classes for aperture tests.

The shape-specific test modules (e.g., ``test_circle``, ``test_ellipse``,
``test_rectangle``) define one class per aperture class. Each of those
classes sets the ``aperture`` attribute (a multiposition aperture) and
the ``copy_param``/``copy_value`` pair naming a parameter to change, and
inherits the tests that apply to every aperture of that kind from the
base classes here.
"""

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.tests.helper import assert_quantity_allclose
from numpy.testing import assert_allclose, assert_equal

from photutils.utils._optional_deps import HAS_MATPLOTLIB


class BaseTestApertureParams:
    index = 2
    slc = slice(0, 2)
    expected_slc_len = 2


class BaseTestAperture(BaseTestApertureParams):
    """
    Tests that apply to every aperture, pixel or sky.
    """

    # The name and new value of an aperture parameter to change in
    # test_copy_eq
    copy_param = None
    copy_value = None

    def test_index(self):
        aper = self.aperture[self.index]
        assert isinstance(aper, self.aperture.__class__)
        assert aper.isscalar
        expected_positions = self.aperture.positions[self.index]

        for param in aper._params:
            if param == 'positions':
                if isinstance(expected_positions, SkyCoord):
                    assert_quantity_allclose(aper.positions.ra,
                                             expected_positions.ra)
                    assert_quantity_allclose(aper.positions.dec,
                                             expected_positions.dec)
                else:
                    assert_equal(getattr(aper, param), expected_positions)
            else:
                assert (getattr(aper, param)
                        == getattr(self.aperture, param))

    def test_slice(self):
        aper = self.aperture[self.slc]
        assert isinstance(aper, self.aperture.__class__)
        assert len(aper) == self.expected_slc_len
        expected_positions = self.aperture.positions[self.slc]

        for param in aper._params:
            if param == 'positions':
                if isinstance(expected_positions, SkyCoord):
                    assert_quantity_allclose(aper.positions.ra,
                                             expected_positions.ra)
                    assert_quantity_allclose(aper.positions.dec,
                                             expected_positions.dec)
                else:
                    assert_equal(getattr(aper, param), expected_positions)
            else:
                assert (getattr(aper, param)
                        == getattr(self.aperture, param))

    def test_copy_eq(self):
        """
        Test that a copy compares equal until one of its parameters is
        changed.
        """
        aper = self.aperture.copy()
        assert aper == self.aperture
        setattr(aper, self.copy_param, self.copy_value)
        assert aper != self.aperture


class BaseTestPlotOrigin:
    """
    Tests of the ``origin`` keyword of the ``plot`` method.

    These tests are separate from `BaseTestPixelAperture` so that the
    polygon aperture tests, which do not use that class, can include
    them.
    """

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_plot_origin(self):
        """
        Test that plot shifts the patches by -origin.
        """
        origin = (3.5, -2.25)
        patches = self.aperture.plot()
        shifted = self.aperture.plot(origin=origin)
        for patch, patch_shifted in zip(patches, shifted, strict=True):
            verts = patch.get_patch_transform().transform(
                patch.get_path().vertices)
            verts_shifted = patch_shifted.get_patch_transform().transform(
                patch_shifted.get_path().vertices)
            assert_allclose(verts_shifted, verts - origin, atol=1e-12)

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_plot_invalid_origin(self):
        match = 'origin must contain exactly two values'
        with pytest.raises(ValueError, match=match):
            self.aperture.plot(origin=(1, 2, 3))
        match = 'origin must contain only finite values'
        with pytest.raises(ValueError, match=match):
            self.aperture.plot(origin=(np.nan, 0))
        match = 'origin must contain real numbers'
        with pytest.raises(TypeError, match=match):
            self.aperture.plot(origin=(1, 2) * u.pix)


class BaseTestPixelAperture(BaseTestAperture, BaseTestPlotOrigin):
    """
    Tests that apply to every pixel aperture.
    """

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_plot(self):
        self.aperture.plot()

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_plot_returns_patches(self):
        """
        Test that plot returns a list of patches usable in a legend.
        """
        # matplotlib is an optional dependency
        from matplotlib import pyplot as plt
        from matplotlib.patches import Patch

        patches = self.aperture.plot()
        assert isinstance(patches, list)
        for patch in patches:
            assert isinstance(patch, Patch)

        _, ax = plt.subplots()
        ax.legend(patches, list(range(len(patches))))

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_plot_scalar_returns_list(self):
        """
        Test that plot returns a list containing a single patch for a
        scalar aperture.
        """
        # matplotlib is an optional dependency
        from matplotlib.patches import Patch

        patches = self.aperture[0].plot()
        assert isinstance(patches, list)
        assert len(patches) == 1
        assert isinstance(patches[0], Patch)

    @pytest.mark.skipif(not HAS_MATPLOTLIB, reason='matplotlib is required')
    def test_to_patch_nonscalar(self):
        """
        Test that _to_patch returns a list for nonscalar apertures.
        """
        patches = self.aperture._to_patch()
        assert isinstance(patches, list)


class BaseTestRotatedPixelAperture(BaseTestPixelAperture):
    """
    Tests that apply to every pixel aperture with a rotation angle.
    """

    def test_theta(self):
        """
        Test that a theta input as a float is stored as a Quantity in
        radians.
        """
        assert isinstance(self.aperture.theta, u.Quantity)
        assert self.aperture.theta.unit == u.rad


class BaseTestAnnulusMutation:
    """
    Tests for the inner/outer parameter ordering invariants of annulus
    apertures, mixed into the annulus test classes.
    """

    def test_ordered_pairs_mutation(self):
        """
        Test that reassigning a parameter of an inner/outer pair to a
        value violating the ordering invariant raises a ValueError and
        leaves the aperture unchanged.
        """
        aper = self.aperture.copy()
        for inner, outer in aper._ordered_pairs:
            inner_value = getattr(aper, inner)
            outer_value = getattr(aper, outer)
            match = f'{outer!r} must be greater than {inner!r}'
            with pytest.raises(ValueError, match=match):
                setattr(aper, inner, outer_value)
            with pytest.raises(ValueError, match=match):
                setattr(aper, inner, outer_value * 2)
            with pytest.raises(ValueError, match=match):
                setattr(aper, outer, inner_value / 2)
            assert getattr(aper, inner) == inner_value
            assert getattr(aper, outer) == outer_value

    def test_ordered_pairs_valid_mutation(self):
        """
        Test that reassigning inner/outer pair parameters to values
        satisfying the ordering invariant works.
        """
        aper = self.aperture.copy()
        for inner, outer in aper._ordered_pairs:
            new_outer = getattr(aper, outer) * 2
            new_inner = getattr(aper, inner) * 1.5
            setattr(aper, outer, new_outer)
            setattr(aper, inner, new_inner)
            assert getattr(aper, inner) == new_inner
            assert getattr(aper, outer) == new_outer
