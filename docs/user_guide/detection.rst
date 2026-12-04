.. _source_detection:

Point-like Source Detection (`photutils.detection`)
===================================================

Introduction
------------

One generally needs to identify astronomical sources in the data before
performing photometry or other measurements. The `photutils.detection`
subpackage provides tools to detect point-like (stellar) sources in an
image. This subpackage also provides tools to find local peaks in an
image that are above a specified threshold value.

For general-use source detection and extraction of both point-like
and extended sources, please see :ref:`Image Segmentation
<image_segmentation>`.


Detecting Stars
---------------

Photutils includes two widely used tools for detecting stars in an
image, `DAOFIND`_ and IRAF's `starfind`_, plus a third tool that allows
input of a custom user-defined kernel.

:class:`~photutils.detection.DAOStarFinder` implements
the `DAOFIND`_ algorithm (`Stetson 1987, PASP 99, 191
<https://ui.adsabs.harvard.edu/abs/1987PASP...99..191S/abstract>`_).
It searches images for local density maxima that have a peak amplitude
above a specified threshold (applied to a convolved image) and with
size and shape similar to a defined 2D Gaussian kernel. To match the
original DAOFIND algorithm, the input ``threshold`` is internally scaled
by a factor derived from the convolution kernel. To apply the threshold
exactly as given (e.g., when supplying a spatial background-RMS map),
set ``scale_threshold=False``. The class also computes roundness and
sharpness statistics for detected sources, with configurable lower and
upper bounds.

:class:`~photutils.detection.IRAFStarFinder` is a class that
implements IRAF's `starfind`_ algorithm. It is fundamentally
similar to :class:`~photutils.detection.DAOStarFinder`, but
:class:`~photutils.detection.IRAFStarFinder` always uses a circular
Gaussian kernel whereas :class:`~photutils.detection.DAOStarFinder`
can use an elliptical Gaussian kernel. Another difference is that
:class:`~photutils.detection.IRAFStarFinder` calculates the objects'
centroid, roundness, and sharpness using image moments.

:class:`~photutils.detection.StarFinder` is a class similar to
:class:`~photutils.detection.IRAFStarFinder`, but which allows input
of a custom user-defined kernel as a 2D array. This allows for more
generalization beyond simple Gaussian kernels.

The usage of :class:`~photutils.detection.IRAFStarFinder` and
:class:`~photutils.detection.StarFinder` follows the same pattern
as :class:`~photutils.detection.DAOStarFinder` shown below. Replace
the class name and adjust the parameters (e.g., ``fwhm`` and
``kernel``) as needed. Note that the ``scale_threshold`` parameter
is specific to :class:`~photutils.detection.DAOStarFinder`.
Note also that each class returns different output columns. For
example, :class:`~photutils.detection.DAOStarFinder` includes
``roundness1``, ``roundness2``, and ``daofind_mag`` columns, while
:class:`~photutils.detection.IRAFStarFinder` includes ``fwhm`` and
``orientation`` columns. See each class's API documentation for the full
list of output columns.

As an example, let's simulate an image of 500 stars with
:func:`~photutils.psf.make_psf_model_image` and add Gaussian noise.
The stars are Moffat profiles integrated over the pixels
(:class:`~photutils.psf.MoffatPRF`) with a FWHM of about 1.5 pixels.
We will then estimate the background and background noise using
sigma-clipped statistics. The light from the stars, including their
faint wings, biases these statistics upward, so we first mask the
stars with :func:`~photutils.background.make_morans_i_mask`::

    >>> import numpy as np
    >>> from astropy.stats import sigma_clipped_stats
    >>> from photutils.background import make_morans_i_mask
    >>> from photutils.datasets import make_noise_image
    >>> from photutils.psf import MoffatPRF, make_psf_model_image
    >>> psf_model = MoffatPRF(alpha=1.33, beta=2.5)
    >>> data, _ = make_psf_model_image((1000, 1000), psf_model, 500,
    ...                                flux=(1000, 10000), min_separation=25,
    ...                                border_size=0, seed=0)
    >>> data += make_noise_image(data.shape, distribution='gaussian',
    ...                          mean=10.0, stddev=5.0, seed=0)
    >>> source_mask = make_morans_i_mask(data)
    >>> mean, median, std = sigma_clipped_stats(data, sigma=3.0,
    ...                                         mask=source_mask)
    >>> print(np.array((mean, median, std)))
    [10.01245295 10.01371934  4.93155215]

The background in this simulated image is constant, so a single
masked sigma-clipped median is sufficient. For images with a spatially
varying background, use `~photutils.background.Background2D` instead
(see :ref:`background`).

Now we will subtract the background and use an instance of
:class:`~photutils.detection.DAOStarFinder` to find the stars in the
image, using a Gaussian kernel with a FWHM of 2.5 pixels, that have
peaks approximately 5 times the background standard deviation above the
background (i.e., the threshold is ``5 * std``). The stars in the image
are undersampled, so we will slightly relax the ``sharpness_range`` to
allow for a wider range of values.

First, we create the star finder. Calling it on the data returns an
astropy `~astropy.table.QTable` containing the results of the star
finder::

    >>> from photutils.detection import DAOStarFinder
    >>> threshold = 5.0 * std
    >>> daofind = DAOStarFinder(threshold, fwhm=2.5,
    ...                         sharpness_range=(0.2, 1.5))

By default, :class:`~photutils.detection.DAOStarFinder` internally
scales the input threshold by a factor derived from the convolution
kernel to match the original `DAOFIND`_ algorithm. To apply
the threshold exactly as given (e.g., when supplying a spatial
background-RMS map), set ``scale_threshold=False``::

    >>> daofind_unscaled = DAOStarFinder(threshold, fwhm=2.5,
    ...                                  sharpness_range=(0.2, 1.5),
    ...                                  scale_threshold=False)

Running the finder on the background-subtracted data::

    >>> sources = daofind(data - median)
    >>> for col in sources.colnames:
    ...     if col not in ('id', 'n_pixels'):
    ...         sources[col].info.format = '%.2f'  # for consistent table output
    >>> sources.pprint(max_lines=12, max_width=76)
     id x_centroid y_centroid sharpness ...   peak    flux   mag  daofind_mag
    --- ---------- ---------- --------- ... ------- ------- ----- -----------
      1     560.81       0.37      0.89 ... 1590.69 4975.10 -9.24       -4.30
      2     438.33       2.23      0.73 ...  337.53 1455.44 -7.91       -2.69
      3     586.31       1.53      0.69 ... 1516.02 7135.32 -9.63       -4.33
      4      32.52       3.97      0.72 ... 1003.72 4391.33 -9.11       -3.88
    ...        ...        ...       ... ...     ...     ...   ...         ...
    497       0.52     991.15      0.83 ...  973.05 3416.44 -8.83       -3.80
    498     127.41     993.49      0.66 ...  278.58 1375.88 -7.85       -2.51
    499     488.85     996.92      0.78 ... 1569.73 6068.49 -9.46       -4.34
    500     258.27     998.86      0.95 ...  591.01 1614.58 -8.02       -3.19
    Length = 500 rows

Let's plot the image and mark the location of detected sources:

.. plot::

    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.stats import sigma_clipped_stats
    from astropy.visualization import simple_norm
    from photutils.aperture import CircularAperture
    from photutils.background import make_morans_i_mask
    from photutils.datasets import make_noise_image
    from photutils.detection import DAOStarFinder
    from photutils.psf import MoffatPRF, make_psf_model_image

    psf_model = MoffatPRF(alpha=1.33, beta=2.5)
    data, _ = make_psf_model_image((1000, 1000), psf_model, 500,
                                   flux=(1000, 10000), min_separation=25,
                                   border_size=0, seed=0)
    data += make_noise_image(data.shape, distribution='gaussian', mean=10.0,
                             stddev=5.0, seed=0)
    source_mask = make_morans_i_mask(data)
    mean, median, std = sigma_clipped_stats(data, sigma=3.0,
                                            mask=source_mask)
    threshold = 5.0 * std
    daofind = DAOStarFinder(threshold, fwhm=2.5, sharpness_range=(0.2, 1.5))
    sources = daofind(data - median)
    positions = np.transpose((sources['x_centroid'], sources['y_centroid']))
    apertures = CircularAperture(positions, r=10.0)
    norm = simple_norm(data, 'sqrt', percent=99)
    fig, ax = plt.subplots()
    axim = ax.imshow(data, norm=norm, origin='lower')
    patches = apertures.plot(ax=ax, color='red')


Masking Regions
^^^^^^^^^^^^^^^

Regions of the input image can be masked by using the ``mask``
keyword with the :class:`~photutils.detection.DAOStarFinder`,
:class:`~photutils.detection.IRAFStarFinder`, or
:class:`~photutils.detection.StarFinder` instance. This simple example
uses :class:`~photutils.detection.DAOStarFinder` and masks two
rectangular regions. No sources will be detected in the masked regions::

    >>> from photutils.detection import DAOStarFinder
    >>> daofind = DAOStarFinder(threshold, fwhm=2.5,
    ...                         sharpness_range=(0.2, 1.5))
    >>> mask = np.zeros(data.shape, dtype=bool)
    >>> mask[650:851, 600:851] = True
    >>> mask[250:451, 150:551] = True
    >>> sources = daofind(data - median, mask=mask)

.. plot::

    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.stats import sigma_clipped_stats
    from astropy.visualization import simple_norm
    from photutils.aperture import CircularAperture, RectangularAperture
    from photutils.background import make_morans_i_mask
    from photutils.datasets import make_noise_image
    from photutils.detection import DAOStarFinder
    from photutils.psf import MoffatPRF, make_psf_model_image

    psf_model = MoffatPRF(alpha=1.33, beta=2.5)
    data, _ = make_psf_model_image((1000, 1000), psf_model, 500,
                                   flux=(1000, 10000), min_separation=25,
                                   border_size=0, seed=0)
    data += make_noise_image(data.shape, distribution='gaussian', mean=10.0,
                             stddev=5.0, seed=0)
    source_mask = make_morans_i_mask(data)
    mean, median, std = sigma_clipped_stats(data, sigma=3.0,
                                            mask=source_mask)
    threshold = 5.0 * std
    daofind = DAOStarFinder(threshold, fwhm=2.5, sharpness_range=(0.2, 1.5))
    mask = np.zeros(data.shape, dtype=bool)
    mask[650:851, 600:851] = True
    mask[250:451, 150:551] = True
    sources = daofind(data - median, mask=mask)
    positions = np.transpose((sources['x_centroid'], sources['y_centroid']))
    apertures = CircularAperture(positions, r=10.0)
    fig, ax = plt.subplots()
    norm = simple_norm(data, 'sqrt', percent=99)
    axim = ax.imshow(data, norm=norm, origin='lower')
    ax.set_title('Star finder with a mask to exclude regions')
    p1 = apertures.plot(ax=ax, color='red')
    rect1 = RectangularAperture((725, 750), 250, 200, theta=0)
    rect2 = RectangularAperture((350, 350), 400, 200, theta=0)
    p2 = rect1.plot(ax=ax, color='white', ls='dashed')
    p3 = rect2.plot(ax=ax, color='white', ls='dashed')


Local Peak Detection
--------------------

Photutils also includes a :func:`~photutils.detection.find_peaks`
function to find local peaks in an image that are above a specified
threshold value. Peaks are the local maxima above a specified threshold
that are separated by a specified minimum number of pixels, defined by a
box size or a local footprint.

The returned pixel coordinates for the peaks are always integer-valued
(i.e., no centroiding is performed, only the peak pixel is identified).
However, a centroiding function can be input via the ``centroid_func``
keyword to :func:`~photutils.detection.find_peaks` to also compute
centroid coordinates with subpixel precision.

The ``box_size`` parameter also effectively imposes a minimum separation
between detected peaks, since only one peak can be found within each box
of that size. Specifically, two peaks must be separated by at least
``box_size // 2 + 1`` pixels along at least one axis. For example, with
a ``box_size`` of 11, two peaks must be at least 6 pixels apart along
the x- or y-axis.

As a simple example, let's find the local peaks in the image above that
are 5 sigma above the background using a box size of 11 pixels::

    >>> from photutils.detection import find_peaks
    >>> threshold = median + (5.0 * std)
    >>> tbl = find_peaks(data, threshold, box_size=11)
    >>> tbl['peak_value'].info.format = '%.8g'
    >>> print(tbl)
     id x_peak y_peak peak_value
    --- ------ ------ ----------
      1    561      0  1600.7024
      2    438      2  347.54612
      3    586      2  1526.0359
      4     33      4  1013.7295
      5    383      4  623.91355
    ...    ...    ...        ...
    496    307    990  2056.8864
    497      0    991  983.06594
    498    127    993  288.59612
    499    489    997  1579.7473
    500    258    999  601.01992
    Length = 500 rows

Let's plot the location of the detected peaks in the image:

.. plot::

    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.stats import sigma_clipped_stats
    from astropy.visualization import simple_norm
    from photutils.aperture import CircularAperture
    from photutils.background import make_morans_i_mask
    from photutils.datasets import make_noise_image
    from photutils.detection import find_peaks
    from photutils.psf import MoffatPRF, make_psf_model_image

    psf_model = MoffatPRF(alpha=1.33, beta=2.5)
    data, _ = make_psf_model_image((1000, 1000), psf_model, 500,
                                   flux=(1000, 10000), min_separation=25,
                                   border_size=0, seed=0)
    data += make_noise_image(data.shape, distribution='gaussian', mean=10.0,
                             stddev=5.0, seed=0)
    source_mask = make_morans_i_mask(data)
    mean, median, std = sigma_clipped_stats(data, sigma=3.0,
                                            mask=source_mask)
    threshold = median + (5.0 * std)
    tbl = find_peaks(data, threshold, box_size=11)
    positions = np.transpose((tbl['x_peak'], tbl['y_peak']))
    apertures = CircularAperture(positions, r=10.0)
    fig, ax = plt.subplots()
    norm = simple_norm(data, 'sqrt', percent=99)
    axim = ax.imshow(data, norm=norm, origin='lower')
    patches = apertures.plot(color='red')


API Reference
-------------

:doc:`../reference/detection_api`


.. _DAOFIND: https://iraf.readthedocs.io/en/latest/tasks/noao/digiphot/apphot/daofind.html
.. _starfind: https://iraf.readthedocs.io/en/latest/tasks/images/imcoords/starfind.html
