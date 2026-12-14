# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the parameters module.
"""

from astropy.stats import SigmaClip

from photutils.utils._parameters import (SigmaClipSentinelDefault,
                                         create_default_sigmaclip)


class TestSigmaClipSentinelDefault:
    """
    Tests for SigmaClipSentinelDefault.
    """

    def test_repr(self):
        sentinel = SigmaClipSentinelDefault(sigma=3.0, maxiters=10)
        result = repr(sentinel)
        assert 'SigmaClip' in result
        assert '3.0' in result
        assert '10' in result

    def test_custom_params(self):
        sentinel = SigmaClipSentinelDefault(sigma=2.0, maxiters=5)
        assert sentinel.sigma == 2.0
        assert sentinel.maxiters == 5


class TestCreateDefaultSigmaClip:
    """
    Tests for create_default_sigmaclip.
    """

    def test_defaults(self):
        sc = create_default_sigmaclip()
        assert isinstance(sc, SigmaClip)
        assert sc.sigma == 3.0
        assert sc.maxiters == 10

    def test_custom(self):
        sc = create_default_sigmaclip(sigma=2.5, maxiters=5)
        assert isinstance(sc, SigmaClip)
        assert sc.sigma == 2.5
        assert sc.maxiters == 5
