# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Custom warning classes.
"""

from astropy.utils.exceptions import (AstropyDeprecationWarning,
                                      AstropyUserWarning)

__all__ = ['DeblendWarning', 'NoDetectionsWarning',
           'PhotutilsDeprecationWarning']


class NoDetectionsWarning(AstropyUserWarning):
    """
    A warning class to indicate no sources were detected.
    """


class DeblendWarning(AstropyUserWarning):
    """
    A warning class to indicate issues encountered while deblending
    sources.
    """


class PhotutilsDeprecationWarning(AstropyDeprecationWarning):
    """
    A warning class to indicate deprecated Photutils features.

    This is a subclass of
    `~astropy.utils.exceptions.AstropyDeprecationWarning`, so existing
    warning filters for that class continue to match. The class name
    identifies Photutils as the source of the warning.

    Like `~astropy.utils.exceptions.AstropyDeprecationWarning`,
    this class is deliberately not a subclass of the built-in
    `DeprecationWarning`. Python's default warning filters hide
    `DeprecationWarning` unless it is triggered by code in ``__main__``.
    Photutils deprecation warnings are raised from within Photutils
    itself, so as a `DeprecationWarning` they would be hidden from most
    users. Inheriting from `Warning` instead keeps them visible by
    default.

    As a consequence, filters and test helpers that match
    `DeprecationWarning` (e.g., ``pytest.warns(DeprecationWarning)``
    or ``warnings.simplefilter('ignore', DeprecationWarning)``) do
    not match this warning. Use `PhotutilsDeprecationWarning` or
    `~astropy.utils.exceptions.AstropyDeprecationWarning` instead.
    """
