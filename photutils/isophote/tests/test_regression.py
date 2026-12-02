# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Regression tests of the Ellipse algorithm against results obtained by
the stsdas$analysis/isophote task 'ellipse'.

The stsdas task was run on simulated images and its results were
stored in tables. These tests run the Ellipse algorithm on the same
images and compare the fitted isophotes with the tables.

The images are made with ``make_test_image`` using a position angle of
45 degrees. They are identical to the images used with the stsdas task,
except for the noise realization. The standard deviation of the noise
is 1e-12 or 1e-6, so it does not affect the comparison.

Only the bilinear integration mode is compared. The original 'ellipse'
task has a bug that creates erroneous output tables for the mean and
median modes.
"""

from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.table import Table

from photutils.isophote.ellipse import Ellipse
from photutils.isophote.tests.helpers import make_test_image

# The standard deviation of the noise in each simulated image
NOISE = {'synth_highsnr': 1.0e-12, 'synth': 1.0e-6}


def _make_image(name):
    """
    Make the simulated image used to create the stsdas table.
    """
    return make_test_image(noise=NOISE[name], pa=np.pi / 4, seed=0)


@pytest.mark.parametrize('name', ['synth_highsnr', 'synth'])
def test_regression(name):
    """
    Compare the fitted isophotes with the results of the SPP code.

    Every matched isophote must agree with the SPP results. The limits
    are looser for the inner isophotes (sma <= 3 pixels), which sample
    only a few pixels.
    """
    path = Path(__file__).parent / 'data' / f'{name}_table.fits'
    table = Table.read(path)
    isolist = Ellipse(_make_image(name)).fit_image()

    # The fit must extend about as far as the SPP results.
    assert abs(len(isolist) - len(table)) <= 2

    # Match the isophotes by semimajor axis length. The table values
    # have a limited precision. The central pixel is not compared.
    table_sma = np.array(table['SMA'])
    index = np.argmin(np.abs(isolist.sma[:, np.newaxis] - table_sma),
                      axis=0)
    matched = np.isclose(isolist.sma[index], table_sma, rtol=1e-3)
    assert np.count_nonzero(matched) >= min(len(isolist), len(table)) - 2

    # The limits are for the relative intensity, the ellipticity, the
    # position angle in degrees, and the center in pixels.
    regions = {'inner': ((table_sma > 0) & (table_sma <= 3),
                         (0.005, 0.005, 1.0, 0.01)),
               'outer': (table_sma > 3, (0.001, 0.001, 0.2, 0.01))}
    for region, (in_region, limits) in regions.items():
        mask = matched & in_region
        assert np.count_nonzero(mask) > 10, region
        idx = index[mask]
        ref = {colname: np.asarray(table[colname][mask], dtype=float)
               for colname in ('INTENS', 'ELLIP', 'PA', 'X0', 'Y0')}

        intens_diff = isolist.intensity[idx] / ref['INTENS'] - 1.0
        eps_diff = isolist.ellipticity[idx] - ref['ELLIP']
        # The SPP position angle is measured from the y axis. The
        # difference is wrapped into the range [-90, 90) degrees.
        pa_ref = ref['PA'] + 90.0
        pa_diff = ((isolist.orientation[idx].to_value(u.deg) - pa_ref
                    + 90.0) % 180.0 - 90.0)
        center_diff = np.hypot(isolist.x_center[idx] + 1 - ref['X0'],
                               isolist.y_center[idx] + 1 - ref['Y0'])

        assert np.max(np.abs(intens_diff)) < limits[0], region
        assert np.max(np.abs(eps_diff)) < limits[1], region
        assert np.max(np.abs(pa_diff)) < limits[2], region
        assert np.max(center_diff) < limits[3], region
