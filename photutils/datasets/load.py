# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tools for loading example datasets, from both within photutils and
remote servers.
"""

from urllib.error import HTTPError, URLError

from astropy.io import fits
from astropy.table import Table
from astropy.utils.data import download_file, get_pkg_data_filename

from photutils.utils._deprecation import deprecated
from photutils.utils._validation import validate_choice

__all__ = [
    'get_path',
    'load_irac_psf',
    'load_simulated_hst_star_image',
    'load_spitzer_catalog',
    'load_spitzer_image',
    'load_star_image',
]


def _get_path(filename, *, location='local', cache=True, show_progress=False):
    """
    Get the local path for a given file.

    Parameters
    ----------
    filename : str
        File name in the local or remote data folder.

    location : {'local', 'remote', 'photutils-datasets'}, optional
        File location. ``'local'`` means bundled with ``photutils``.
        If the file is not bundled, the astropy data server is tried.
        ``'remote'`` means the astropy data server (or the
        photutils-datasets repo as a backup) or the Astropy cache
        on your machine. ``'photutils-datasets'`` means the
        photutils-datasets repo or the Astropy cache on your machine.
        The default is ``'local'``.

    cache : bool, optional
        Whether to cache the contents of remote URLs. Default is `True`.

    show_progress : bool, optional
        Whether to display a progress bar during the download (default
        is `False`). The progress bar is displayed only when outputting
        to a terminal.

    Returns
    -------
    path : str
        The local path of the file.
    """
    datasets_url = ('https://github.com/astropy/photutils-datasets/raw/'
                    f'main/data/{filename}')

    validate_choice(location, 'location',
                    ('local', 'remote', 'photutils-datasets'))
    if location == 'local':
        path = get_pkg_data_filename('data/' + filename)
    elif location == 'remote':
        url = f'http://data.astropy.org/photometry/{filename}'

        # Try the primary astropy data URL first and fall back to
        # the photutils-datasets repo. The result is cached under the
        # primary URL regardless of which source was used. If the file
        # is already in the cache, download_file returns the local path
        # without any network access.
        try:
            path = download_file(url, cache=cache,
                                 show_progress=show_progress)
        except (URLError, TimeoutError) as exc:
            # An HTTPError holds the open server response. Python emits
            # a ResourceWarning if the error is discarded without
            # closing the response.
            if isinstance(exc, HTTPError):
                exc.close()
            path = download_file(url, cache=cache, sources=[datasets_url],
                                 show_progress=show_progress)
    else:
        path = download_file(datasets_url, cache=cache,
                             show_progress=show_progress)

    return path


@deprecated(since='3.0', until='4.0')
def get_path(filename, location='local', cache=True, show_progress=False):
    """
    Get the local path for a given file.

    Parameters
    ----------
    filename : str
        File name in the local or remote data folder.

    location : {'local', 'remote', 'photutils-datasets'}, optional
        File location. ``'local'`` means bundled with ``photutils``.
        If the file is not bundled, the astropy data server is tried.
        ``'remote'`` means the astropy data server (or the
        photutils-datasets repo as a backup) or the Astropy cache
        on your machine. ``'photutils-datasets'`` means the
        photutils-datasets repo or the Astropy cache on your machine.
        The default is ``'local'``.

    cache : bool, optional
        Whether to cache the contents of remote URLs. Default is `True`.

    show_progress : bool, optional
        Whether to display a progress bar during the download (default
        is `False`). The progress bar is displayed only when outputting
        to a terminal.

    Returns
    -------
    path : str
        The local path of the file.
    """
    return _get_path(filename, location=location, cache=cache,
                     show_progress=show_progress)


def _load_fits_as_imagehdu(path):
    """
    Load a FITS file and return its primary HDU data and header wrapped
    in an `~astropy.io.fits.ImageHDU`.

    Parameters
    ----------
    path : str
        The local path to the FITS file.

    Returns
    -------
    hdu : `~astropy.io.fits.ImageHDU`
        The primary HDU data and header as an ImageHDU.
    """
    with fits.open(path) as hdulist:
        data = hdulist[0].data
        header = hdulist[0].header
    return fits.ImageHDU(data, header)


@deprecated(since='3.0', until='4.0')
def load_spitzer_image(show_progress=False):
    """
    Load a 4.5 micron Spitzer image.

    The catalog for this image is returned by ``load_spitzer_catalog``.

    Parameters
    ----------
    show_progress : bool, optional
        Whether to display a progress bar during the download (default
        is `False`).

    Returns
    -------
    hdu : `~astropy.io.fits.ImageHDU`
        The 4.5 micron Spitzer image in a FITS image HDU.
    """
    path = _get_path('spitzer_example_image.fits', location='remote',
                     show_progress=show_progress)
    return _load_fits_as_imagehdu(path)


@deprecated(since='3.0', until='4.0')
def load_spitzer_catalog(show_progress=False):
    """
    Load a 4.5 micron Spitzer catalog.

    The image from which this catalog was derived is returned by
    ``load_spitzer_image``.

    Parameters
    ----------
    show_progress : bool, optional
        Whether to display a progress bar during the download (default
        is `False`).

    Returns
    -------
    catalog : `~astropy.table.Table`
        The catalog of sources, with Galactic coordinates, 4.5 micron
        fluxes, and magnitudes in the four IRAC channels.
    """
    path = _get_path('spitzer_example_catalog.xml', location='remote',
                     show_progress=show_progress)
    return Table.read(path)


@deprecated(since='3.1', until='4.0')
def load_irac_psf(channel, show_progress=False):
    """
    Load a Spitzer IRAC PSF image.

    Parameters
    ----------
    channel : {1, 2, 3, 4}
        The IRAC channel number:

        * Channel 1:  3.6 microns
        * Channel 2:  4.5 microns
        * Channel 3:  5.8 microns
        * Channel 4:  8.0 microns

    show_progress : bool, optional
        Whether to display a progress bar during the download (default
        is `False`).

    Returns
    -------
    hdu : `~astropy.io.fits.ImageHDU`
        The IRAC PSF in a FITS image HDU. The PSF is oversampled by a
        factor of 4 relative to the detector pixels and is normalized
        to a sum of 1.

    Raises
    ------
    ValueError
        If ``channel`` is not 1, 2, 3, or 4.
    """
    channel = int(channel)
    if channel < 1 or channel > 4:
        msg = 'channel must be 1, 2, 3, or 4'
        raise ValueError(msg)

    filepath = f'irac_ch{channel}_flight.fits'
    path = _get_path(filepath, location='remote', show_progress=show_progress)
    return _load_fits_as_imagehdu(path)


@deprecated(since='3.0', until='4.0')
def load_star_image(show_progress=False):
    """
    Load an optical image of stars.

    This is an image of M67 from photographic data obtained as part of
    the National Geographic Society - Palomar Observatory Sky Survey
    (NGS-POSS). The image was digitized from the POSS-I Red plates as
    part of the Digitized Sky Survey produced at the Space Telescope
    Science Institute.

    Parameters
    ----------
    show_progress : bool, optional
        Whether to display a progress bar during the download (default
        is `False`).

    Returns
    -------
    hdu : `~astropy.io.fits.ImageHDU`
        The M67 image in a FITS image HDU.
    """
    path = _get_path('M6707HH.fits', location='remote',
                     show_progress=show_progress)
    return _load_fits_as_imagehdu(path)


@deprecated(since='3.1', until='4.0')
def load_simulated_hst_star_image(show_progress=False):
    """
    Load a simulated HST WFC3/IR F160W image of stars.

    The simulated image does not contain any background or noise.

    Parameters
    ----------
    show_progress : bool, optional
        Whether to display a progress bar during the download (default
        is `False`).

    Returns
    -------
    hdu : `~astropy.io.fits.ImageHDU`
        A FITS image HDU containing the simulated HST star image.
    """
    path = _get_path('hst_wfc3ir_f160w_simulated_starfield.fits',
                     location='photutils-datasets',
                     show_progress=show_progress)
    return _load_fits_as_imagehdu(path)
