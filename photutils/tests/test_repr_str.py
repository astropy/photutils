# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests that the repr and str of the photutils classes are consistent.
"""

import functools

import astropy.units as u
import numpy as np
import pytest

from photutils.aperture import ApertureMask, BoundingBox
from photutils.background import (Background2D, BiweightLocationBackground,
                                  BiweightScaleBackgroundRMS, LocalBackground,
                                  MADStdBackgroundRMS, MeanBackground,
                                  MedianBackground, MMMBackground,
                                  ModeEstimatorBackground,
                                  SExtractorBackground, StdBackgroundRMS)
from photutils.centroids import CentroidQuadratic
from photutils.detection import DAOStarFinder, IRAFStarFinder, StarFinder
from photutils.isophote import Ellipse, EllipseGeometry
from photutils.psf import (CircularGaussianPRF, EPSFBuilder,
                           IterativePSFPhotometry, PSFPhotometry,
                           SourceGrouper)
from photutils.psf_matching import (CosineBellWindow, HanningWindow,
                                    SplitCosineBellWindow, TopHatWindow,
                                    TukeyWindow)
from photutils.segmentation import SourceFinder
from photutils.simulation import (LogNormal, LogUniform, Normal, PowerLaw,
                                  Uniform)
from photutils.utils import ImageDepth, ShepardIDWInterpolator
from photutils.utils._repr import get_public_path


def make_instances():
    """
    Make an instance of each class whose repr shows its constructor
    parameters.
    """
    data = np.ones((40, 50))
    psf_model = CircularGaussianPRF(fwhm=2.0)
    finder = DAOStarFinder(threshold=5.0, fwhm=3.0)
    median = functools.partial(np.median)
    return [
        ApertureMask(np.ones((3, 4)), BoundingBox(0, 4, 0, 3)),
        Background2D(data, 10),
        BiweightLocationBackground(),
        BiweightScaleBackgroundRMS(),
        LocalBackground(5, 10),
        pytest.param(LocalBackground(5, 10, bkg_estimator=median),
                     id='LocalBackground-partial'),
        MADStdBackgroundRMS(),
        MeanBackground(),
        MedianBackground(),
        MMMBackground(),
        ModeEstimatorBackground(),
        SExtractorBackground(),
        StdBackgroundRMS(),
        CentroidQuadratic(),
        finder,
        IRAFStarFinder(threshold=5.0, fwhm=3.0),
        StarFinder(threshold=5.0, kernel=np.ones((5, 5))),
        Ellipse(data,
                geometry=EllipseGeometry(25, 20, 5, 0.2, 0.0 * u.deg)),
        EPSFBuilder(progress_bar=False),
        IterativePSFPhotometry(psf_model, (5, 5), finder=finder,
                               aperture_radius=3),
        PSFPhotometry(psf_model, (5, 5)),
        SourceGrouper(min_separation=5),
        SplitCosineBellWindow(alpha=0.4, beta=0.3),
        TukeyWindow(alpha=0.5),
        HanningWindow(),
        CosineBellWindow(alpha=0.3),
        TopHatWindow(beta=0.4),
        SourceFinder(n_pixels=5),
        LogNormal(2.0, 0.3),
        LogUniform(1.0, 10.0),
        Normal(3.0, 0.5, lower=2.0),
        PowerLaw(1.0, 10.0, index=-2.5),
        Uniform(1.0, 2.0),
        ImageDepth(3, n_apertures=10),
        ShepardIDWInterpolator(np.zeros((20, 2)), np.arange(20.0)),
        pytest.param(ShepardIDWInterpolator(
            np.zeros((2, 2)), np.ma.array([1.0, 2.0], mask=[False, True])),
            id='ShepardIDWInterpolator-masked'),
    ]


@pytest.mark.parametrize('instance', make_instances(),
                         ids=lambda instance: instance.__class__.__name__)
def test_str_matches_repr(instance):
    """
    Test that the str has the public class path as its header and one
    line for each parameter of the one-line repr.
    """
    cls = instance.__class__
    repr_str = repr(instance)
    assert repr_str.startswith(f'{cls.__name__}(')
    assert '\n' not in repr_str

    # A misspelled parameter name would be shown as unset
    str_str = str(instance)
    assert '<unset>' not in repr_str
    assert '<unset>' not in str_str

    lines = str_str.split('\n')
    assert lines[0] == f'<{get_public_path(cls)}>'
    for line in lines[1:]:
        name, value = line.split(': ', maxsplit=1)
        assert f'{name}={value}' in repr_str
