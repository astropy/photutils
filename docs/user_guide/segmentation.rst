.. _image_segmentation:


Image Segmentation (`photutils.segmentation`)
=============================================

Introduction
------------

Photutils includes general-use functions to detect sources (both
point-like and extended) in an image using a process called `image
segmentation <https://en.wikipedia.org/wiki/Image_segmentation>`_. After
detecting sources using image segmentation, we can then measure their
photometry, centroids, and shape properties.


Source Extraction Using Image Segmentation
------------------------------------------

Image segmentation is a process of assigning a label to every pixel
in an image such that pixels with the same label are part of the same
source. Detected sources must have a minimum number of connected pixels
that are each greater than a specified threshold value in an image. The
threshold level is usually defined as some multiple of the background
noise (sigma level) above the background. The image is usually filtered
before thresholding to smooth the noise and maximize the detectability
of objects with a shape similar to the filter kernel.

Let's start by making a synthetic image provided by the
:ref:`photutils.simulation <simulation>` module::

    >>> from photutils.psf import CircularGaussianPRF
    >>> from photutils.simulation import make_galaxy_image, make_gaussian_noise
    >>> psf_model = CircularGaussianPRF(fwhm=2.5)
    >>> data, _ = make_galaxy_image((300, 500), psf_model, 100, rng=0)
    >>> data += 5.0 + make_gaussian_noise(data.shape, sigma=2.0, rng=1)

Next, we need to subtract the background from the image. In this
example, we'll use the :class:`~photutils.background.Background2D` class
to produce a background and background noise image::

    >>> from photutils.background import Background2D, MedianBackground
    >>> bkg_estimator = MedianBackground()
    >>> bkg = Background2D(data, (50, 50), filter_size=(3, 3),
    ...                    bkg_estimator=bkg_estimator)
    >>> data -= bkg.background  # subtract the background

After subtracting the background, we need to define the detection
threshold. In this example, we'll define a 2D detection threshold image
using the background RMS image. We set the threshold at the 1.2-sigma (per
pixel) noise level::

    >>> threshold = 1.2 * bkg.background_rms

Next, let's convolve the data with a 2D Gaussian kernel with a FWHM of 3
pixels::

    >>> from astropy.convolution import convolve
    >>> from photutils.segmentation import make_2dgaussian_kernel
    >>> kernel = make_2dgaussian_kernel(3.0, size=5)  # FWHM = 3.0
    >>> convolved_data = convolve(data, kernel)

Now we are ready to detect the sources in the background-subtracted
convolved image. Let's find sources that have at least 5 connected pixels that
are each greater than the corresponding pixel-wise ``threshold`` level
defined above (i.e., 1.2 sigma per pixel above the background noise).

Note that by default "connected pixels" means "8-connected" pixels,
where pixels touch along their edges or corners. One can also use
"4-connected" pixels that touch only along their edges by setting
``connectivity=4``::

    >>> from photutils.segmentation import detect_sources
    >>> segment_map = detect_sources(convolved_data, threshold, n_pixels=5)
    >>> print(segment_map)
    <photutils.segmentation.SegmentationImage>
    shape: (300, 500)
    n_labels: 95
    labels: [ 1  2  3  4  5 ... 91 92 93 94 95]

The result is a :class:`~photutils.segmentation.SegmentationImage`
object with the same shape as the data, where detected sources are
labeled by different positive integer values. Background pixels
(nonsources) always have a value of zero. Because the segmentation
image is generated using image thresholding, the source segments
represent the isophotal footprints of each source.

Let's plot both the background-subtracted image and the segmentation
image showing the detected sources:

.. doctest-skip::

    >>> import numpy as np
    >>> import matplotlib.pyplot as plt
    >>> from astropy.visualization import simple_norm
    >>> norm = simple_norm(data, 'sqrt', percent=99.5)
    >>> fig, (ax1, ax2) = plt.subplots(nrows=2, figsize=(10, 12.5))
    >>> ax1.imshow(data, norm=norm, origin='lower')
    >>> ax1.set_title('Background-subtracted Data')
    >>> segment_map.imshow(ax=ax2)
    >>> ax2.set_title('Segmentation Image')

.. plot::

    import matplotlib.pyplot as plt
    from astropy.convolution import convolve
    from astropy.visualization import simple_norm
    from photutils.background import Background2D, MedianBackground
    from photutils.segmentation import (detect_sources,
                                        make_2dgaussian_kernel)
    from photutils.psf import CircularGaussianPRF
    from photutils.simulation import make_galaxy_image, make_gaussian_noise

    psf_model = CircularGaussianPRF(fwhm=2.5)
    data, _ = make_galaxy_image((300, 500), psf_model, 100, rng=0)
    data += 5.0 + make_gaussian_noise(data.shape, sigma=2.0, rng=1)

    bkg_estimator = MedianBackground()
    bkg = Background2D(data, (50, 50), filter_size=(3, 3),
                       bkg_estimator=bkg_estimator)
    data -= bkg.background  # subtract the background

    threshold = 1.2 * bkg.background_rms

    kernel = make_2dgaussian_kernel(3.0, size=5)
    convolved_data = convolve(data, kernel)

    segment_map = detect_sources(convolved_data, threshold, n_pixels=5)

    fig, (ax1, ax2) = plt.subplots(nrows=2, figsize=(10, 12.5))
    norm = simple_norm(data, 'sqrt', percent=99.5)
    ax1.imshow(data, norm=norm, origin='lower')
    ax1.set_title('Background-subtracted Data')
    segment_map.imshow(ax=ax2)
    ax2.set_title('Segmentation Image')
    fig.tight_layout()


Source Deblending
-----------------

In the example above, overlapping sources are detected as
single sources. Separating those sources requires a deblending
procedure, such as a multithresholding technique. Photutils
provides a :func:`~photutils.segmentation.deblend_sources`
function that deblends sources using a combination
of multithresholding and `watershed segmentation
<https://en.wikipedia.org/wiki/Watershed_(image_processing)>`_. Note
that in order to deblend sources, they must be separated enough that
there is a saddle point between them.

The amount of deblending can be controlled with the two
:func:`~photutils.segmentation.deblend_sources` keywords ``n_levels``
and ``contrast``. ``n_levels`` is the number of multithresholding
levels to use. ``contrast`` is the fraction of the total source flux
that a local peak must have to be considered as a separate object.

The ``contrast_method`` keyword selects the flux to which the
``contrast`` fraction refers. With the ``'basin'`` method, it is the
total flux in the source's watershed basin, i.e., everything the
watershed assigns to the source, including its share of any surrounding
envelope. Basins below the contrast are removed iteratively and their
territory is reflooded. With the ``'saddle'`` method, it is only the
flux the source holds above the saddle level where it separates from its
neighbors. This is the significance criterion that `SourceExtractor`_
applies with its ``DEBLEND_MINCONT`` parameter, although the two codes
space their threshold levels differently (SourceExtractor between
the detection threshold and the peak, photutils between the source
minimum and maximum) and assign the remaining pixels differently
(SourceExtractor with a profile model, photutils with a watershed). The
saddle flux measures the significance of the peak itself, independently
of how much envelope territory the source would inherit, which makes
it stricter for faint peaks sitting on bright envelopes. Because
it excludes the flux below the saddle, the same ``contrast`` value
selects sources differently between the two methods. The saddle method
is evaluated once during marker construction and needs only a single
watershed pass, so it is never slower than the basin method and is
substantially faster when many below-contrast basins would otherwise
be removed one at a time. The default of `None` currently resolves to
``'basin'``. The default may change to ``'saddle'`` in version 4.0.

Here's a simple example of source deblending::

    >>> from photutils.segmentation import deblend_sources
    >>> segment_map2 = deblend_sources(convolved_data, segment_map,
    ...                                n_pixels=5, n_levels=32, contrast=0.001)

where ``segment_map`` is the
:class:`~photutils.segmentation.SegmentationImage` that was
generated by :func:`~photutils.segmentation.detect_sources`. Note
that the ``convolved_data`` and ``n_pixels`` input values should
match those used in :func:`~photutils.segmentation.detect_sources`
to generate ``segment_map``. The result is a new
:class:`~photutils.segmentation.SegmentationImage` object containing the
deblended segmentation image:

.. plot::

    import matplotlib.pyplot as plt
    from astropy.convolution import convolve
    from photutils.background import Background2D, MedianBackground
    from photutils.segmentation import (deblend_sources, detect_sources,
                                        make_2dgaussian_kernel)
    from photutils.psf import CircularGaussianPRF
    from photutils.simulation import make_galaxy_image, make_gaussian_noise

    psf_model = CircularGaussianPRF(fwhm=2.5)
    data, _ = make_galaxy_image((300, 500), psf_model, 100, rng=0)
    data += 5.0 + make_gaussian_noise(data.shape, sigma=2.0, rng=1)

    bkg_estimator = MedianBackground()
    bkg = Background2D(data, (50, 50), filter_size=(3, 3),
                       bkg_estimator=bkg_estimator)
    data -= bkg.background  # subtract the background

    threshold = 1.2 * bkg.background_rms

    kernel = make_2dgaussian_kernel(3.0, size=5)
    convolved_data = convolve(data, kernel)

    n_pixels = 5
    segment_map = detect_sources(convolved_data, threshold, n_pixels=n_pixels)
    deblended_segment_map = deblend_sources(convolved_data, segment_map,
                                            n_pixels=n_pixels)

    fig, ax = plt.subplots(figsize=(10, 6.5))
    deblended_segment_map.imshow(ax=ax)
    ax.set_title('Deblended Segmentation Image')
    fig.tight_layout()

Let's plot one of the deblended sources:

.. plot::

    import matplotlib.pyplot as plt
    from astropy.convolution import convolve
    from photutils.background import Background2D, MedianBackground
    from photutils.segmentation import (deblend_sources, detect_sources,
                                        make_2dgaussian_kernel)
    from photutils.psf import CircularGaussianPRF
    from photutils.simulation import make_galaxy_image, make_gaussian_noise

    psf_model = CircularGaussianPRF(fwhm=2.5)
    data, _ = make_galaxy_image((300, 500), psf_model, 100, rng=0)
    data += 5.0 + make_gaussian_noise(data.shape, sigma=2.0, rng=1)

    bkg_estimator = MedianBackground()
    bkg = Background2D(data, (50, 50), filter_size=(3, 3),
                       bkg_estimator=bkg_estimator)
    data -= bkg.background  # subtract the background

    threshold = 1.2 * bkg.background_rms

    kernel = make_2dgaussian_kernel(3.0, size=5)
    convolved_data = convolve(data, kernel)

    n_pixels = 5
    segment_map = detect_sources(convolved_data, threshold, n_pixels=n_pixels)
    deblended_segment_map = deblend_sources(convolved_data, segment_map,
                                            n_pixels=n_pixels)

    fig, (ax1, ax2, ax3) = plt.subplots(ncols=3, figsize=(10, 4))
    slc = (slice(165, 195), slice(395, 425))
    ax1.imshow(data[slc], origin='lower')
    ax1.set_title('Background-subtracted Data')

    segm_cutout = segment_map[slc]
    segm_cutout.imshow(ax=ax2, cmap=segment_map.cmap)
    ax2.set_title('Original Segment')

    deblended_segm_cutout = deblended_segment_map[slc]
    deblended_segm_cutout.imshow(ax=ax3, cmap=deblended_segment_map.cmap)
    ax3.set_title('Deblended Segments')
    fig.tight_layout()


SourceFinder
------------

The :class:`~photutils.segmentation.SourceFinder` class
is a convenience class that combines the functionality
of `~photutils.segmentation.detect_sources` and
`~photutils.segmentation.deblend_sources`. After defining the object
with the desired detection and deblending parameters, you call it with
the background-subtracted (convolved) image and threshold::

    >>> from photutils.segmentation import SourceFinder
    >>> finder = SourceFinder(n_pixels=5)
    >>> segment_map = finder(convolved_data, threshold)
    >>> print(segment_map)
    <photutils.segmentation.SegmentationImage>
    shape: (300, 500)
    n_labels: 99
    labels: [ 1  2  3  4  5 ... 95 96 97 98 99]


Modifying a Segmentation Image
------------------------------

The :class:`~photutils.segmentation.SegmentationImage` object provides
several methods that can be used to modify itself (e.g.,
combining labels, removing labels, removing border segments) prior to
measuring source photometry and other source properties, including:

* :meth:`~photutils.segmentation.SegmentationImage.relabel_consecutive`:
  Reassign the label numbers consecutively, such that there are no
  missing label numbers.

* :meth:`~photutils.segmentation.SegmentationImage.reassign_labels`:
  Reassign one or more label numbers.

* :meth:`~photutils.segmentation.SegmentationImage.keep_labels`:
  Keep only the specified labels.

* :meth:`~photutils.segmentation.SegmentationImage.remove_labels`:
  Remove one or more labels.

* :meth:`~photutils.segmentation.SegmentationImage.remove_border_labels`:
  Remove labeled segments near the image border.

* :meth:`~photutils.segmentation.SegmentationImage.remove_masked_labels`:
  Remove labeled segments located within a masked region.

Here's a simple example of removing border labels and relabeling the
result::

    >>> segment_map3 = segment_map.copy()
    >>> segment_map3.remove_border_labels(border=10, relabel=True)
    >>> print(segment_map3)
    <photutils.segmentation.SegmentationImage>
    shape: (300, 500)
    n_labels: 80
    labels: [ 1  2  3  4  5 ... 76 77 78 79 80]


Source Masks
------------

The :meth:`~photutils.segmentation.SegmentationImage.make_source_mask`
method can be used to create a boolean source mask from a segmentation
image. The source mask can be used, for example, to mask sources
when estimating the background level. The source mask can optionally
be dilated using the ``size`` or ``footprint`` keyword to mask a
larger area around each source. Dilating the source mask is useful for
excluding the faint wings of sources when estimating the background::

    >>> mask = segment_map.make_source_mask()
    >>> dilated_mask = segment_map.make_source_mask(size=11)

A circular footprint can also be used to dilate the source mask::

    >>> from photutils.utils import circular_footprint
    >>> footprint = circular_footprint(radius=5)
    >>> dilated_mask2 = segment_map.make_source_mask(footprint=footprint)

Note that using a square footprint (via the ``size`` keyword) is much
faster than using other shapes (e.g., a circular footprint).


Polygons and Regions
--------------------

The :class:`~photutils.segmentation.SegmentationImage` class
provides several methods for converting source segments into
polygon representations and `regions`_ objects. These are useful
for visualization and for exporting source segments to other tools.
Note that these methods require the `rasterio`_, `shapely`_, and/or
`regions`_ optional packages.

The :attr:`~photutils.segmentation.SegmentationImage.polygons` property
returns a list of `Shapely`_ polygon objects representing each source
segment:

.. doctest-requires:: rasterio, shapely

    >>> polygons = segment_map.polygons

The :meth:`~photutils.segmentation.SegmentationImage.to_patches` method
returns a list of `~matplotlib.patches.PathPatch` objects for the source
segments, which can be overlaid on plots:

.. doctest-requires:: matplotlib, rasterio, shapely

    >>> patches = segment_map.to_patches(edgecolor='white', lw=1.5)

For convenience, the
:meth:`~photutils.segmentation.SegmentationImage.plot_patches` method
will plot these patches directly on an existing matplotlib axes:

.. doctest-skip::

    >>> patches = segment_map.plot_patches(edgecolor='white', lw=1.5)

For working with individual labels, the
:meth:`~photutils.segmentation.SegmentationImage.get_polygon`,
:meth:`~photutils.segmentation.SegmentationImage.get_polygons`,
:meth:`~photutils.segmentation.SegmentationImage.get_patch`,
:meth:`~photutils.segmentation.SegmentationImage.get_patches`,
:meth:`~photutils.segmentation.SegmentationImage.get_region`, and
:meth:`~photutils.segmentation.SegmentationImage.get_regions` methods
are significantly faster than the bulk properties when only a subset of
labels is needed:

.. doctest-requires:: matplotlib, rasterio, regions, shapely

    >>> polygon = segment_map.get_polygon(1)
    >>> patch = segment_map.get_patch(1, edgecolor='red', lw=2)
    >>> region = segment_map.get_region(1)

Here's an example showing the source polygons overlaid on both the
segmentation image and the science image:

.. plot::

    import matplotlib.pyplot as plt
    from astropy.convolution import convolve
    from astropy.visualization import simple_norm
    from photutils.background import Background2D, MedianBackground
    from photutils.segmentation import SourceFinder, make_2dgaussian_kernel
    from photutils.psf import CircularGaussianPRF
    from photutils.simulation import make_galaxy_image, make_gaussian_noise

    psf_model = CircularGaussianPRF(fwhm=2.5)
    data, _ = make_galaxy_image((300, 500), psf_model, 100, rng=0)
    data += 5.0 + make_gaussian_noise(data.shape, sigma=2.0, rng=1)

    bkg_estimator = MedianBackground()
    bkg = Background2D(data, (50, 50), filter_size=(3, 3),
                       bkg_estimator=bkg_estimator)
    data -= bkg.background

    threshold = 1.2 * bkg.background_rms

    kernel = make_2dgaussian_kernel(3.0, size=5)
    convolved_data = convolve(data, kernel)

    finder = SourceFinder(n_pixels=5)
    segment_map = finder(convolved_data, threshold)

    fig, (ax1, ax2) = plt.subplots(nrows=2, figsize=(10, 12.5))
    segment_map.imshow(ax=ax1)
    ax1.set_title('Segmentation Image')
    segment_map.plot_patches(ax=ax1, edgecolor='white', lw=1.5)
    norm = simple_norm(data, 'sqrt', percent=99.5)
    ax2.imshow(data, norm=norm, origin='lower')
    ax2.set_title('Background-subtracted Data')
    segment_map.plot_patches(ax=ax2, edgecolor='white', lw=1.5)
    fig.tight_layout()

To convert the source segments to `regions`_
`~regions.PolygonPixelRegion` objects, use the
:meth:`~photutils.segmentation.SegmentationImage.to_regions` method:

.. doctest-requires:: rasterio, regions, shapely

    >>> regions = segment_map.to_regions()


.. _rasterio: https://rasterio.readthedocs.io/en/stable/
.. _shapely: https://shapely.readthedocs.io/en/stable/
.. _regions: https://astropy-regions.readthedocs.io/en/stable/


Segment Objects
---------------

The :class:`~photutils.segmentation.SegmentationImage` class provides
:class:`~photutils.segmentation.Segment` objects that encapsulate
individual labeled regions. Each `~photutils.segmentation.Segment`
contains the label number, bounding-box slices, bounding box, area, and
(optionally) the Shapely polygon outline.

The :attr:`~photutils.segmentation.SegmentationImage.segments` property
returns a list of `~photutils.segmentation.Segment` objects for all
labels::

    >>> segments = segment_map.segments
    >>> segments[0]
    <Segment(label=1, area=15)>
    >>> print(segments[0])
    <photutils.segmentation.Segment>
    label: 1
    slices: (slice(0, 4, None), slice(72, 76, None))
    area: 15

For working with individual labels, the
:meth:`~photutils.segmentation.SegmentationImage.get_segment` and
:meth:`~photutils.segmentation.SegmentationImage.get_segments` methods
are significantly faster than the bulk ``segments`` property when only a
subset of labels is needed::

    >>> segment = segment_map.get_segment(1)
    >>> print(segment.label, segment.area)
    1 15

    >>> segments = segment_map.get_segments([1, 5, 10])
    >>> [int(segment.label) for segment in segments]
    [1, 5, 10]

A `~photutils.segmentation.Segment` can provide cutout arrays
of the segment data and of arbitrary data arrays via its
:attr:`~photutils.segmentation.Segment.data` property and
:meth:`~photutils.segmentation.Segment.make_cutout` method::

    >>> segment = segment_map.get_segment(1)
    >>> segment_cutout = segment.data  # labeled region, others set to 0
    >>> data_cutout = segment.make_cutout(data)  # science data cutout


Photometry, Centroids, and Shape Properties
-------------------------------------------

The :class:`~photutils.segmentation.SourceCatalog` class is the primary
tool for measuring the photometry, centroids, and shape/morphological
properties of sources defined in a segmentation image. In its most
basic form, it takes as input the (background-subtracted) image and
the segmentation image. Usually the convolved image is also input,
from which the source centroids and shape/morphological properties are
measured (if not input, the unconvolved image is used instead).

Let's continue our example from above and measure the properties of the
detected sources::

    >>> from photutils.segmentation import SourceCatalog
    >>> cat = SourceCatalog(data, segment_map, convolved_data=convolved_data)
    >>> print(cat)
    <photutils.segmentation.SourceCatalog>
    n_labels: 99
    labels: [ 1  2  3  4  5 ... 95 96 97 98 99]

The source properties can be accessed using
`~photutils.segmentation.SourceCatalog` attributes or
output to an Astropy `~astropy.table.QTable` using the
:meth:`~photutils.segmentation.SourceCatalog.to_table` method. Please
see :class:`~photutils.segmentation.SourceCatalog` for the many
properties that can be calculated for each source. More properties are
likely to be added in the future.

Here we'll use the
:meth:`~photutils.segmentation.SourceCatalog.to_table` method to
generate a `~astropy.table.QTable` of source properties. Each row in the
table represents a source. The columns represent the calculated source
properties. The ``label`` column corresponds to the label value in the
input segmentation image. Note that only a small subset of the source
properties are shown below::

    >>> tbl = cat.to_table()
    >>> tbl['x_centroid'].info.format = '.2f'  # optional format
    >>> tbl['y_centroid'].info.format = '.2f'
    >>> tbl['kron_flux'].info.format = '.2f'
    >>> print(tbl)
    label x_centroid y_centroid sky_centroid ... kron_flux kron_flux_err flags
                                             ...
    ----- ---------- ---------- ------------ ... --------- ------------- ------
        1      73.62       1.44         None ...     93.93           nan  10256
        2     393.08       2.65         None ...    142.02           nan   8208
        3      16.34       4.30         None ...    384.79           nan  10240
        4       1.32       7.84         None ...    163.01           nan  10256
        5     113.01      12.36         None ...    278.30           nan   2048
        6     437.67      23.15         None ...  14167.34           nan   2048
        7      25.60      17.65         None ...    387.71           nan      0
        8     210.92      19.45         None ...    438.84           nan   2048
        9     342.12      36.77         None ...    293.85           nan   2048
      ...        ...        ...          ... ...       ...           ...    ...
       90     490.14     294.32         None ...    175.91           nan   2048
       91     463.06     297.45         None ...    459.21           nan  10256
       92     271.24      11.81         None ...    208.94           nan 133152
       93     270.28      19.41         None ...    224.54           nan 131104
       94     360.30     167.65         None ...    451.56           nan 133152
       95     363.88     172.87         None ...    102.32           nan 131104
       96     410.55     176.46         None ...    576.80           nan 395296
       97     407.37     183.65         None ...    199.73           nan 393248
       98     466.04     272.03         None ...    737.91           nan 131104
       99     474.27     277.53         None ...   4454.12           nan 133152
    Length = 99 rows

The error columns are NaN because we did not input an error array (see
the :ref:`photutils-segmentation_errors` section below).

Let's plot the calculated elliptical Kron apertures (based on the shapes
of each source) on the data:

.. doctest-skip::

    >>> import numpy as np
    >>> import matplotlib.pyplot as plt
    >>> from astropy.visualization import simple_norm
    >>> norm = simple_norm(data, 'sqrt', percent=99.5)
    >>> fig, (ax1, ax2) = plt.subplots(nrows=2, figsize=(10, 12.5))
    >>> ax1.imshow(data, norm=norm, origin='lower')
    >>> ax1.set_title('Data')
    >>> segment_map.imshow(ax=ax2)
    >>> ax2.set_title('Segmentation Image')
    >>> cat.plot_kron_apertures(ax=ax1, color='white', lw=1.5)
    >>> cat.plot_kron_apertures(ax=ax2, color='white', lw=1.5)

.. plot::

    import matplotlib.pyplot as plt
    from astropy.convolution import convolve
    from astropy.visualization import simple_norm
    from photutils.background import Background2D, MedianBackground
    from photutils.segmentation import (SourceCatalog, SourceFinder,
                                        make_2dgaussian_kernel)
    from photutils.psf import CircularGaussianPRF
    from photutils.simulation import make_galaxy_image, make_gaussian_noise

    psf_model = CircularGaussianPRF(fwhm=2.5)
    data, _ = make_galaxy_image((300, 500), psf_model, 100, rng=0)
    data += 5.0 + make_gaussian_noise(data.shape, sigma=2.0, rng=1)

    bkg_estimator = MedianBackground()
    bkg = Background2D(data, (50, 50), filter_size=(3, 3),
                       bkg_estimator=bkg_estimator)
    data -= bkg.background  # subtract the background

    threshold = 1.2 * bkg.background_rms

    kernel = make_2dgaussian_kernel(3.0, size=5)
    convolved_data = convolve(data, kernel)

    n_pixels = 5
    finder = SourceFinder(n_pixels=n_pixels)
    segment_map = finder(convolved_data, threshold)

    cat = SourceCatalog(data, segment_map, convolved_data=convolved_data)
    fig, (ax1, ax2) = plt.subplots(nrows=2, figsize=(10, 12.5))
    norm = simple_norm(data, 'sqrt', percent=99.5)
    ax1.imshow(data, norm=norm, origin='lower')
    ax1.set_title('Data with Kron apertures')
    segment_map.imshow(ax=ax2)
    ax2.set_title('Segmentation Image with Kron apertures')
    cat.plot_kron_apertures(ax=ax1, color='white', lw=1.5)
    cat.plot_kron_apertures(ax=ax2, color='white', lw=1.5)
    fig.tight_layout()


We can also create a `~photutils.segmentation.SourceCatalog` object
containing only a specific subset of sources, defined by their
label numbers in the segmentation image::

    >>> cat = SourceCatalog(data, segment_map, convolved_data=convolved_data)
    >>> labels = [1, 5, 20, 50, 75, 80]
    >>> cat_subset = cat.select_labels(labels)
    >>> tbl2 = cat_subset.to_table()
    >>> tbl2['x_centroid'].info.format = '.2f'  # optional format
    >>> tbl2['y_centroid'].info.format = '.2f'
    >>> tbl2['kron_flux'].info.format = '.2f'
    >>> print(tbl2)
    label x_centroid y_centroid sky_centroid ... kron_flux kron_flux_err flags
                                             ...
    ----- ---------- ---------- ------------ ... --------- ------------- -----
        1      73.62       1.44         None ...     93.93           nan 10256
        5     113.01      12.36         None ...    278.30           nan  2048
       20     307.15      77.24         None ...    764.31           nan  2048
       50     323.17     167.72         None ...    130.22           nan     0
       75     114.79     259.04         None ...    332.59           nan  2048
       80     444.71     272.50         None ...    233.31           nan  2048

By default, the :meth:`~photutils.segmentation.SourceCatalog.to_table`
method includes only a small subset of source properties. The output table
properties can be customized in the `~astropy.table.QTable` using the
``columns`` keyword::

    >>> cat = SourceCatalog(data, segment_map, convolved_data=convolved_data)
    >>> labels = [1, 5, 20, 50, 75, 80]
    >>> cat_subset = cat.select_labels(labels)
    >>> columns = ['label', 'x_centroid', 'y_centroid', 'area', 'segment_flux']
    >>> tbl3 = cat_subset.to_table(columns=columns)
    >>> tbl3['x_centroid'].info.format = '.4f'  # optional format
    >>> tbl3['y_centroid'].info.format = '.4f'
    >>> tbl3['segment_flux'].info.format = '.4f'
    >>> print(tbl3)
    label x_centroid y_centroid area segment_flux
                                pix2
    ----- ---------- ---------- ---- ------------
        1    73.6215     1.4361 15.0      84.8460
        5   113.0052    12.3614 37.0     240.8019
       20   307.1502    77.2402 79.0     712.8259
       50   323.1659   167.7187 18.0      89.0790
       75   114.7870   259.0359 41.0     311.0699
       80   444.7104   272.4957 31.0     226.8892

A `~astropy.wcs.WCS` transformation can also be input to
:class:`~photutils.segmentation.SourceCatalog` via the ``wcs`` keyword,
in which case the sky coordinates of the source centroids can be
calculated.


Background Properties
^^^^^^^^^^^^^^^^^^^^^

Like with :func:`~photutils.aperture.aperture_photometry`, the ``data``
array that is input to :class:`~photutils.segmentation.SourceCatalog`
should be background subtracted. If you input the background image
that was subtracted from the data into the ``background`` keyword
of :class:`~photutils.segmentation.SourceCatalog`, the background
properties for each source will also be calculated::

    >>> cat = SourceCatalog(data, segment_map, background=bkg.background)
    >>> labels = [1, 5, 20, 50, 75, 80]
    >>> cat_subset = cat.select_labels(labels)
    >>> columns = ['label', 'background_centroid', 'background_mean',
    ...            'background_sum']
    >>> tbl4 = cat_subset.to_table(columns=columns)
    >>> tbl4['background_centroid'].info.format = '{:.10f}'  # optional format
    >>> tbl4['background_mean'].info.format = '{:.10f}'
    >>> tbl4['background_sum'].info.format = '{:.10f}'
    >>> print(tbl4)
    label background_centroid background_mean background_sum
    ----- ------------------- --------------- --------------
        1        5.0319535246    5.0319644670  75.4794670048
        5        5.0352687393    5.0352584750 186.3045635757
       20        5.0154144076    5.0154986939 396.2243968177
       50        5.0375391874    5.0374890203  90.6748023646
       75        5.0493556755    5.0493655695 207.0239883491
       80        5.1133084693    5.1133266526 158.5131262296

.. _photutils-segmentation_errors:

Photometric Errors
^^^^^^^^^^^^^^^^^^

The ``error`` array input to
:class:`~photutils.segmentation.SourceCatalog` must be a *total* error
array, i.e., the background-only error plus Poisson noise due to
individual sources. The :func:`~photutils.utils.calc_total_error`
function can be used to calculate the total error array from a
background-only error array and an effective gain.

The ``effective_gain``, which is the ratio of counts (electrons or
photons) to the units of the data, is used to include the Poisson noise
from the sources. ``effective_gain`` can either be a scalar value or a
2D image with the same shape as the ``data``. A 2D effective gain image
is useful for mosaic images that have variable depths (i.e., exposure
times) across the field. For example, one should use an exposure-time
map as the ``effective_gain`` for a variable depth mosaic image in
count-rate units.

Let's assume our synthetic data is in units of electrons per
second. In that case, the ``effective_gain`` should be the
exposure time (here we set it to 500 seconds). Here we use
:func:`~photutils.utils.calc_total_error` to calculate the total error
and input it into the :class:`~photutils.segmentation.SourceCatalog`
class. When a total ``error`` is input, the
`~photutils.segmentation.SourceCatalog.segment_flux_err` and
`~photutils.segmentation.SourceCatalog.kron_flux_err` properties are
calculated. `~photutils.segmentation.SourceCatalog.segment_flux`
and `~photutils.segmentation.SourceCatalog.segment_flux_err` are the
instrumental flux and propagated flux error within the source segments::

    >>> from photutils.utils import calc_total_error
    >>> effective_gain = 500.0
    >>> error = calc_total_error(data, bkg.background_rms, effective_gain)
    >>> cat = SourceCatalog(data, segment_map, error=error)
    >>> labels = [1, 5, 20, 50, 75, 80]
    >>> cat_subset = cat.select_labels(labels)  # select a subset of objects
    >>> columns = ['label', 'x_centroid', 'y_centroid', 'segment_flux',
    ...            'segment_flux_err']
    >>> tbl5 = cat_subset.to_table(columns=columns)
    >>> tbl5['x_centroid'].info.format = '{:.4f}'  # optional format
    >>> tbl5['y_centroid'].info.format = '{:.4f}'
    >>> tbl5['segment_flux'].info.format = '{:.4f}'
    >>> tbl5['segment_flux_err'].info.format = '{:.4f}'
    >>> for col in tbl5.colnames:
    ...     tbl5[col].info.format = '%.8g'  # for consistent table output
    >>> print(tbl5)
    label x_centroid y_centroid segment_flux segment_flux_err
    ----- ---------- ---------- ------------ ----------------
        1  73.717477  1.4127076    84.845977        7.6428978
        5  112.99756  12.354732    240.80188        12.022087
       20  307.10213  77.222274    712.82595        17.827866
       50  323.18299  167.73914    89.079024        8.4531136
       75  114.81229  259.03354    311.06992        12.754732
       80  444.64852   272.5992    226.88921        11.422187

The 1-sigma centroid position errors are also calculated
when a total ``error`` is input, via the
`~photutils.segmentation.SourceCatalog.centroid_err`,
`~photutils.segmentation.SourceCatalog.centroid_win_err`, and
`~photutils.segmentation.SourceCatalog.centroid_quad_err`
properties and their per-axis
`~photutils.segmentation.SourceCatalog.x_centroid_err`,
`~photutils.segmentation.SourceCatalog.y_centroid_err`,
`~photutils.segmentation.SourceCatalog.x_centroid_win_err`,
`~photutils.segmentation.SourceCatalog.y_centroid_win_err`,
`~photutils.segmentation.SourceCatalog.x_centroid_quad_err`, and
`~photutils.segmentation.SourceCatalog.y_centroid_quad_err`
equivalents::

    >>> columns = ['label', 'x_centroid', 'x_centroid_err', 'y_centroid',
    ...            'y_centroid_err']
    >>> tbl6 = cat_subset.to_table(columns=columns)
    >>> for col in tbl6.colnames:
    ...     tbl6[col].info.format = '%.8g'  # for consistent table output
    >>> print(tbl6)
    label x_centroid x_centroid_err y_centroid y_centroid_err
    ----- ---------- -------------- ---------- --------------
        1  73.717477    0.098101264  1.4127076    0.097564158
        5  112.99756    0.085274531  12.354732    0.076381766
       20  307.10213     0.05556165  77.222274    0.065137954
       50  323.18299     0.10696742  167.73914     0.10798691
       75  114.81229    0.071409763  259.03354    0.060256394
       80  444.64852    0.079021472   272.5992    0.079980725

When a ``wcs`` is also input, the corresponding sky
position errors are available in arcsec via the
`~photutils.segmentation.SourceCatalog.sky_centroid_err`,
`~photutils.segmentation.SourceCatalog.sky_centroid_lon_err`, and
`~photutils.segmentation.SourceCatalog.sky_centroid_lat_err` properties
(and their ``_win``, ``_quad``, and ``_adaptive`` variants). The errors
are along the longitude and latitude directions of the celestial
frame of the ``wcs`` (e.g., Right Ascension and Declination for an
equatorial frame or Galactic longitude and latitude for a Galactic
frame). The longitude errors are expressed as great-circle angles
(i.e., they include the cos(lat) factor).

The x and y errors of a centroid are correlated for an elongated
source whose axes are not aligned with the pixel grid. The full pixel
error covariance matrices of the centroid positions are available via
the `~photutils.segmentation.SourceCatalog.centroid_err_covariance`
property and their x-y covariance terms via the
`~photutils.segmentation.SourceCatalog.centroid_err_covariance_xy`
property. When a ``wcs`` is input, the sky error covariance matrices,
in arcsec squared with rows and columns ordered (longitude, latitude),
are available via the
`~photutils.segmentation.SourceCatalog.sky_centroid_err_covariance`
property and their longitude-latitude covariance terms via the
`~photutils.segmentation.SourceCatalog.sky_centroid_err_covariance_lon_lat`
property. These properties also have ``_win``, ``_quad``, and
``_adaptive`` variants.

A ``wcs`` also enables the
`~photutils.segmentation.SourceCatalog.sky_orientation`
property, the position angle on the sky of the source major
axis measured from North toward East. It transports the pixel
`~photutils.segmentation.SourceCatalog.covariance` matrix through the
local WCS Jacobian, so it accounts for the WCS rotation, parity, and
distortion.


Pixel Masking
^^^^^^^^^^^^^

Pixels can be completely ignored/excluded (e.g., bad pixels) when
measuring the source properties by providing a boolean mask image
via the ``mask`` keyword (`True` pixel values are masked) to the
:class:`~photutils.segmentation.SourceCatalog` class. Note that
nonfinite ``data`` values (NaN and inf) are automatically masked.


Filtering
^^^^^^^^^

`SourceExtractor`_'s centroid and morphological parameters are
always calculated from a convolved, or filtered, "detection" image
(``convolved_data``), i.e., the image used to define the segmentation
image. The usual downside of the filtering is the sources will be
made more circular than they actually are. If you wish to reproduce
`SourceExtractor`_ centroid and morphology results, then input the
``convolved_data``. If ``convolved_data`` is `None`, then the unfiltered
``data`` will be used for the source centroid and morphological
parameters. Note that photometry is *always* performed on the unfiltered
``data``.


Dual-Image Mode (Detection Catalog)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In many astronomical workflows, source detection and deblending
are performed on one image (e.g., a deep detection image or
coadd) while photometry is measured on a different image (e.g.,
a single-band image). The ``detection_catalog`` keyword of
:class:`~photutils.segmentation.SourceCatalog` enables this dual-image
mode.

When ``detection_catalog`` is input, the source centroids and
morphological/shape properties are taken from the detection
catalog, while photometry is measured on the input ``data``. The
:attr:`~photutils.segmentation.SourceCatalog.gini` coefficient
describes the distribution of the pixel values, so it is also
measured on the input ``data``. The
:attr:`~photutils.segmentation.SourceCatalog.area` is that of the
detection catalog, while
:attr:`~photutils.segmentation.SourceCatalog.segment_flux_area` is
the unmasked area in the input ``data``. For
circular-aperture and Kron photometry, the aperture centers are based on
the centroids from the detection catalog. For Kron photometry, the Kron
apertures are based on the shape properties from the detection catalog.
The ``wcs``, ``aperture_mask_method``, ``kron_params``,
``adaptive_max_iter``, ``adaptive_max_shift``, and
``adaptive_max_moment`` keywords are inherited from the
``detection_catalog`` and are therefore ignored when
``detection_catalog`` is input. Note that the segmentation image
used to create the detection catalog must be the same one input to the
measurement catalog::

    >>> det_cat = SourceCatalog(data, segment_map,
    ...                         convolved_data=convolved_data)
    >>> measurement_cat = SourceCatalog(data, segment_map,
    ...                                 detection_catalog=det_cat)

In this example, ``measurement_cat`` uses the centroids and shape
properties (and Kron apertures) from ``det_cat`` while measuring
photometry on ``data``.


.. _photutils-segmentation-adaptive-moments:

Adaptive Moments
^^^^^^^^^^^^^^^^

The adaptive moments of a source are the centroid, size, and shape of
the elliptical Gaussian weight that best matches the source. They
are measured by iteration with the method of `Bernstein & Jarvis
(2002, AJ, 123, 583)
<https://scixplorer.org/abs/2002AJ....123..583B/abstract>`_ and
`Hirata & Seljak (2003, MNRAS, 343, 459)
<https://scixplorer.org/abs/2003MNRAS.343..459H/abstract>`_. At each
step, the pixel values are weighted by the current elliptical Gaussian,
and the weighted centroid and second moments define the next Gaussian.
The iteration stops when the Gaussian no longer changes.

The adaptive properties are:

* `~photutils.segmentation.SourceCatalog.centroid_adaptive`
* `~photutils.segmentation.SourceCatalog.x_centroid_adaptive`
* `~photutils.segmentation.SourceCatalog.y_centroid_adaptive`
* `~photutils.segmentation.SourceCatalog.centroid_adaptive_err`
* `~photutils.segmentation.SourceCatalog.x_centroid_adaptive_err`
* `~photutils.segmentation.SourceCatalog.y_centroid_adaptive_err`
* `~photutils.segmentation.SourceCatalog.centroid_adaptive_err_covariance`
* `~photutils.segmentation.SourceCatalog.centroid_adaptive_err_covariance_xy`
* `~photutils.segmentation.SourceCatalog.cutout_centroid_adaptive`
* `~photutils.segmentation.SourceCatalog.sky_centroid_adaptive`
* `~photutils.segmentation.SourceCatalog.sky_centroid_adaptive_err`
* `~photutils.segmentation.SourceCatalog.sky_centroid_adaptive_lon_err`
* `~photutils.segmentation.SourceCatalog.sky_centroid_adaptive_lat_err`
* `~photutils.segmentation.SourceCatalog.sky_centroid_adaptive_err_covariance`
* `~photutils.segmentation.SourceCatalog.sky_centroid_adaptive_err_covariance_lon_lat`
* `~photutils.segmentation.SourceCatalog.covariance_adaptive`
* `~photutils.segmentation.SourceCatalog.sigma_adaptive`
* `~photutils.segmentation.SourceCatalog.semimajor_axis_adaptive`
* `~photutils.segmentation.SourceCatalog.semiminor_axis_adaptive`
* `~photutils.segmentation.SourceCatalog.orientation_adaptive`
* `~photutils.segmentation.SourceCatalog.sky_orientation_adaptive`
* `~photutils.segmentation.SourceCatalog.e1_adaptive`
* `~photutils.segmentation.SourceCatalog.e2_adaptive`
* `~photutils.segmentation.SourceCatalog.flux_adaptive`
* `~photutils.segmentation.SourceCatalog.flux_adaptive_err`
* `~photutils.segmentation.SourceCatalog.rho4_adaptive`
* `~photutils.segmentation.SourceCatalog.masked_fraction_adaptive`
* `~photutils.segmentation.SourceCatalog.n_iter_adaptive`

These properties differ from the isophotal shape properties, such as
`~photutils.segmentation.SourceCatalog.covariance` and
`~photutils.segmentation.SourceCatalog.semimajor_axis`. The isophotal
moments are measured with a flat weight inside the segment, so they
depend on the detection threshold and are truncated at the segment
edge. The adaptive weight falls off smoothly, so it does not depend on
the segment edge, and it is matched to the shape of each source, which
gives less biased and less noisy sizes and shapes. The adaptive moments
are also measured on the unconvolved ``data``, so the detection kernel
is not blended into the shape. Use them when you need a shape that is
stable against the detection settings, for example as input to
moment-based PSF corrections for weak lensing.

For a source that is not Gaussian, the adaptive moments describe
the Gaussian that best matches the core of the source. The size
`~photutils.segmentation.SourceCatalog.sigma_adaptive` is then
not the FWHM divided by 2.355 or the half-light radius divided by
1.177, and `~photutils.segmentation.SourceCatalog.flux_adaptive`
is less than the total flux. The ratios of
`~photutils.segmentation.SourceCatalog.sigma_adaptive`
to the FWHM and to the half-light radius, and of
`~photutils.segmentation.SourceCatalog.flux_adaptive` to the total
flux, depend only on the profile. They are the same for all sources
with the same profile, such as stars that share a PSF. A non-Gaussian
profile does not bias the adaptive shape if all the isophotes of the
source are ellipses with the same center, axis ratio, and orientation.
The adaptive ellipticity and orientation are then those of the
isophotes. See `~photutils.segmentation.SourceCatalog.sigma_adaptive`
and `~photutils.segmentation.SourceCatalog.flux_adaptive` for typical
values.

The adaptive properties are not default table columns. Here we
use the deblended segmentation image (``segment_map``) made with
`~photutils.segmentation.SourceFinder` above. We measure the first three
sources whose fits converged with a status of 0::

    >>> import numpy as np
    >>> adaptive_cat = SourceCatalog(data, segment_map,
    ...                              convolved_data=convolved_data)
    >>> converged = adaptive_cat.labels[adaptive_cat.adaptive_status == 0]
    >>> converged_cat = adaptive_cat.select_labels(converged[:3])
    >>> print(converged_cat.labels)
    [5 6 7]
    >>> print(np.round(converged_cat.sigma_adaptive.value, 2))
    [1.35 2.99 1.5 ]
    >>> print(np.round(converged_cat.e1_adaptive, 2))
    [-0.08  0.17  0.12]
    >>> print(np.round(converged_cat.e2_adaptive, 2))
    [ 0.21 -0.14 -0.05]
    >>> print(converged_cat.adaptive_status)
    [0 0 0]

Check `~photutils.segmentation.SourceCatalog.adaptive_status` before
using the results. A status of 0 means that the fit converged, and a
status of 1 means that it converged but its weight window extends past
the image edge. The other codes mean that the fit failed, and the
adaptive properties are then NaN. The
`~photutils.segmentation.SourceCatalog.masked_fraction_adaptive`
property identifies converged fits that are biased by the image edge or
by masked pixels. The fit needs a well-sampled source, with a FWHM
larger than about 2 pixels. Very large sources can need larger values
of the ``adaptive_max_iter``, ``adaptive_max_shift``, and
``adaptive_max_moment`` keywords of
`~photutils.segmentation.SourceCatalog`. See
`~photutils.segmentation.SourceCatalog.covariance_adaptive` for
details about the algorithm and its limits.

The `~photutils.segmentation.SourceCatalog.flux_adaptive` property is
the flux of the best-fit Gaussian. It is a forced measurement, like the
Kron flux. With a ``detection_catalog``, it is measured in the input
``data`` with the weight of the detection catalog, which gives
consistent fluxes across bands.

The ellipse of the fitted Gaussian of each source is available as an
`~photutils.aperture.EllipticalAperture` from
`~photutils.segmentation.SourceCatalog.make_adaptive_apertures` and
can be plotted with
`~photutils.segmentation.SourceCatalog.plot_adaptive_apertures`. Here
we compare the 3-sigma ellipses of the converged fits (status 0 and 1)
with the Kron apertures, which have similar sizes for a Gaussian
source:

.. doctest-skip::

    >>> import matplotlib.pyplot as plt
    >>> from astropy.visualization import simple_norm
    >>> good = adaptive_cat.adaptive_status <= 1
    >>> fit_cat = adaptive_cat.select_labels(adaptive_cat.labels[good])
    >>> norm = simple_norm(data, 'sqrt', percent=99.5)
    >>> fig, ax = plt.subplots(figsize=(10, 6.5))
    >>> ax.imshow(data, norm=norm, origin='lower')
    >>> kron = fit_cat.plot_kron_apertures(ax=ax, color='white', lw=1.5)
    >>> adaptive = fit_cat.plot_adaptive_apertures(ax=ax, scale=3.0,
    ...                                            color='C1', lw=1.5)
    >>> ax.legend(handles=[kron[0], adaptive[0]],
    ...           labels=['Kron aperture', 'Adaptive 3-sigma ellipse'],
    ...           loc='upper left', bbox_to_anchor=(0.06, 1.0))

.. plot::

    import matplotlib.pyplot as plt
    from astropy.convolution import convolve
    from astropy.visualization import simple_norm
    from photutils.background import Background2D, MedianBackground
    from photutils.psf import CircularGaussianPRF
    from photutils.simulation import make_galaxy_image, make_gaussian_noise
    from photutils.segmentation import (SourceCatalog, SourceFinder,
                                        make_2dgaussian_kernel)

    psf_model = CircularGaussianPRF(fwhm=2.5)
    data, _ = make_galaxy_image((300, 500), psf_model, 100, rng=0)
    data += 5.0 + make_gaussian_noise(data.shape, sigma=2.0, rng=1)
    bkg_estimator = MedianBackground()
    bkg = Background2D(data, (50, 50), filter_size=(3, 3),
                       bkg_estimator=bkg_estimator)
    data -= bkg.background  # subtract the background
    threshold = 1.2 * bkg.background_rms
    kernel = make_2dgaussian_kernel(3.0, size=5)
    convolved_data = convolve(data, kernel)
    finder = SourceFinder(n_pixels=5)
    segment_map = finder(convolved_data, threshold)
    adaptive_cat = SourceCatalog(data, segment_map,
                                 convolved_data=convolved_data)
    good = adaptive_cat.adaptive_status <= 1
    fit_cat = adaptive_cat.select_labels(adaptive_cat.labels[good])
    norm = simple_norm(data, 'sqrt', percent=99.5)

    fig, (ax1, ax2) = plt.subplots(nrows=2, figsize=(10, 13))
    for ax in (ax1, ax2):
        ax.imshow(data, norm=norm, origin='lower')
        kron = fit_cat.plot_kron_apertures(ax=ax, color='white', lw=1.5)
        adaptive = fit_cat.plot_adaptive_apertures(ax=ax, scale=3.0,
                                                   color='C1', lw=1.5)
    ax1.legend(handles=[kron[0], adaptive[0]],
               labels=['Kron aperture', 'Adaptive 3-sigma ellipse'],
               loc='upper left', bbox_to_anchor=(0.06, 1.0))
    ax1.set_title('Kron apertures and adaptive moments ellipses')
    ax2.set_xlim(150, 330)
    ax2.set_ylim(80, 200)
    ax2.set_title('Zoomed view')
    fig.tight_layout()


Quality Flags
-------------

`~photutils.segmentation.SourceCatalog` provides per-source bitwise
quality flags via its ``flags`` attribute (also included in the default
table columns). The flags combine deblending provenance recorded by
:func:`~photutils.segmentation.deblend_sources` (e.g., whether a source
was produced by deblending, or whether its deblending mode fell back
to another mode) with measurement-time conditions: the source touches
an image boundary, masked or nonfinite pixels within the segment,
undefined or degenerate shape properties, too few local background
pixels, and Kron-aperture issues (``kron_``-prefixed flags). Accessing
``flags`` computes the flagged quantities (moments, covariance, local
background, and Kron photometry) if they have not already been
computed. The results are cached and shared with the corresponding
source properties. The windowed and quadratic centroid fallbacks are
reported by the
`~photutils.segmentation.SourceCatalog.centroid_win_fallback` and
`~photutils.segmentation.SourceCatalog.centroid_quad_fallback`
properties instead of by flags. Flags that describe the same
condition as an `~photutils.aperture.ApertureStats` flag, with the
source segment as the region, use the same flag name. However, the
bit values are package-specific, so always decode flag values with
:func:`~photutils.segmentation.decode_segmentation_flags`. The
:meth:`~photutils.segmentation.SourceCatalog.decode_flags` convenience
method decodes the catalog's own flag values into a dictionary keyed by
source label::

    >>> import numpy as np
    >>> from astropy.modeling.models import Gaussian2D
    >>> from photutils.segmentation import SourceCatalog, detect_sources
    >>> yy, xx = np.mgrid[0:51, 0:51]
    >>> data = (Gaussian2D(100, 25, 25, 3, 3)(xx, yy)
    ...         + Gaussian2D(100, 2, 40, 3, 3)(xx, yy))
    >>> segm = detect_sources(data, 10, 5)
    >>> cat = SourceCatalog(data, segm)
    >>> for label, names in cat.decode_flags().items():
    ...     print(label, names)
    1 []
    2 ['edge_touch', 'kron_partial_overlap']

The ``kron_minimum_radius`` flag (bit value 2048) is commonly set and
does not indicate a problem with the measurement. It marks sources
whose measured unscaled Kron radius was below the minimum value
(``kron_params[1]``, 1.4 by default), so that the minimum was used
to define the Kron aperture. The unscaled Kron radius of a Gaussian
source is about 1.25, so compact sources are routinely flagged. For
these sources, `~photutils.segmentation.SourceCatalog.kron_radius`
is the minimum value and the Kron aperture remains
an ellipse. The measured value is available in
`~photutils.segmentation.SourceCatalog.kron_radius_measured`.
The flag is also set where the minimum circular aperture
(``kron_params[2]``) was used instead of the Kron ellipse, in which case
`~photutils.segmentation.SourceCatalog.kron_radius` is zero.


Memory Usage
------------

Most `~photutils.segmentation.SourceCatalog` properties are calculated
for all sources at once in compiled code. That code reads the input
``data``, ``error``, ``background``, and ``convolved_data`` arrays and
the segmentation image directly, without making copies, when:

* the image arrays are C-contiguous, have native byte order, and are
  all ``float32`` or all ``float64``, and

* the segmentation array is C-contiguous ``int32`` or `numpy.intp`
  with native byte order (e.g., as returned by
  :func:`~photutils.segmentation.detect_sources`).

All calculations are performed in ``float64`` regardless of the input
dtype, so ``float32`` inputs give the same results as the same values
input as ``float64`` (to within floating-point rounding), while using
half the memory. For a 4088 x 4088 ``float32`` image with ``error``
and ``convolved_data`` arrays and about 4600 sources, the catalog then
holds about 50 MB of working memory (a 1 byte per pixel mask and the
per-source results).

If the image arrays have different dtypes from each other (e.g.,
``float32`` data with a ``float64`` error array), or another dtype such
as an integer dtype, they are converted to ``float64`` working copies
that need 8 bytes per pixel each. The copies are created the first time
they are needed and are cached for the lifetime of the catalog, so
that they are shared by all of the source properties. The simplest way
to avoid the copies is to input all of the image arrays with the same
dtype.

Note that arrays read from a FITS file with `astropy.io.fits` have
big-endian byte order (e.g., a ``>f4`` dtype for ``float32`` data),
which the compiled code does not read directly. Big-endian image
arrays are converted to native byte-order working copies of the
same dtype (4 bytes per pixel for ``float32`` and 8 bytes per pixel
for ``float64``), and a big-endian ``int32`` segmentation array is
converted to a native ``int32`` copy. Arithmetic on the arrays (e.g.,
subtracting a background) returns native byte-order arrays, but
:func:`~astropy.convolution.convolve` preserves the input byte order.
Also, some operations return ``float64`` arrays for ``float32`` input
(e.g., :func:`~astropy.convolution.convolve_fft`), which then causes
all of the image arrays to be converted to ``float64`` copies. To avoid
all of these copies, convert the image arrays to native byte order once
before using them, keeping their dtype (``np.float32`` for ``float32``
FITS data and ``np.float64`` for ``float64`` FITS data):

.. doctest-skip::

    >>> from astropy.io import fits
    >>> data = fits.getdata('image.fits').astype(np.float32)
    >>> error = fits.getdata('error.fits').astype(np.float32)
    >>> convolved_data = convolve(data, kernel)  # native float32

If memory is a concern and the copies cannot be avoided, call the
:meth:`~photutils.segmentation.SourceCatalog.release_cache` method after
calculating the properties that you need::

    >>> cat = SourceCatalog(data, segm)
    >>> tbl = cat.to_table()
    >>> cat.release_cache()

This is useful when the catalog object stays alive while other
memory-intensive work is performed. It is not needed for a catalog
that is about to be deleted or go out of scope, because the cache is
freed along with the catalog. Source properties that were already
calculated are unaffected, and the working arrays are recreated on
demand if another property is later requested. For that reason, avoid
calling the method between property calculations. A catalog input as the
``detection_catalog`` has its own cache.


API Reference
-------------

:doc:`../reference/segmentation_api`


.. _SourceExtractor:  https://sextractor.readthedocs.io/en/latest/
