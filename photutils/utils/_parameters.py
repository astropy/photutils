# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for the default sigma-clipping parameters.
"""

from astropy.stats import SigmaClip


class SigmaClipSentinelDefault:
    """
    A sentinel object to indicate the default value for sigma_clip.

    Parameters
    ----------
    sigma : float, optional
        The number of standard deviations for the clipping limit.

    maxiters : int, optional
        The maximum number of sigma-clipping iterations.
    """

    def __init__(self, *, sigma=3.0, maxiters=10):
        self.sigma = sigma
        self.maxiters = maxiters

    def __repr__(self):
        return (f'<default: SigmaClip(sigma={self.sigma}, '
                f'maxiters={self.maxiters})>')


def create_default_sigmaclip(*, sigma=3.0, maxiters=10):
    """
    Return a new, default SigmaClip instance.

    Parameters
    ----------
    sigma : float, optional
        The number of standard deviations for the clipping limit.

    maxiters : int, optional
        The maximum number of sigma-clipping iterations.

    Returns
    -------
    result : `~astropy.stats.SigmaClip`
        A new `~astropy.stats.SigmaClip` instance.
    """
    return SigmaClip(sigma=sigma, maxiters=maxiters)
